//! PEFT adapters on the synthetic Nano and Flash checkpoints. Tests without a `gpu_` prefix only
//! touch files.

use super::super::decode_graph::DecodeGraphs;
use super::super::weights::{
    self, BlockFfnWeights, DenseMode, DenseWeight, MixerWeights, Target, f32_to_bf16, match_adapter, open_adapter,
};
use super::*;
use m3tis_format::safetensors::SafetensorsIndex;
use std::collections::BTreeMap;
use std::fs;

/// Every fixture module that takes LoRA, grouped by how the engine stacks them.
const STACKS: [&[&str]; 15] = [
    &["layers.0.attention.wq", "layers.0.attention.wk", "layers.0.attention.wv"],
    &["layers.0.attention.wo_gate"],
    &["layers.0.attention.wo"],
    &["layers.1.ffn.ffn.w1"],
    &["layers.1.ffn.ffn.w2"],
    &["layers.2.attention.wq"],
    &["layers.2.attention.wo"],
    &["layers.2.routed_expert_down_proj"],
    &["layers.2.routed_expert_up_proj"],
    &["layers.2.shared_experts.w1"],
    &["layers.2.shared_experts.w2"],
    &["layers.4.attention.wq", "layers.4.attention.wk", "layers.4.attention.wv"],
    &["layers.4.attention.wo_gate"],
    &["layers.4.attention.wo"],
    &["output"],
];

/// Every fixture module that takes a whole BF16 matrix.
const FULL: [&str; 7] = [
    "layers.0.attention.w_decay",
    "layers.0.attention.w_beta",
    "layers.2.attention.wk",
    "layers.2.attention.wv",
    "layers.2.gate",
    "layers.4.attention.w_decay",
    "layers.4.attention.w_beta",
];

const MAX_RANK: usize = 32;

/// An F32 tensor whose values are exact in BF16: name, shape, values.
type Tensor = (String, Vec<usize>, Vec<f32>);

fn modules() -> Vec<&'static str> {
    STACKS.concat()
}

fn random(rng: &mut Lcg, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| f32::from_bits((rng.next_f32() * scale).to_bits() & 0xffff_0000)).collect()
}

/// `[n, k]` of a checkpoint module.
fn shape(ckpt: &SafetensorsIndex, module: &str) -> [usize; 2] {
    ckpt.get(&format!("{module}.weight")).unwrap().shape[..].try_into().unwrap()
}

fn pair(module: &str, [n, k]: [usize; 2], rank: usize, b_scale: f32, rng: &mut Lcg) -> [Tensor; 2] {
    [
        (format!("base_model.model.{module}.lora_A.weight"), vec![rank, k], random(rng, rank * k, 0.1)),
        (format!("base_model.model.{module}.lora_B.weight"), vec![n, rank], random(rng, n * rank, b_scale)),
    ]
}

/// One LoRA pair per module, with ranks 32, 4 and 16 in turn.
fn pairs(ckpt: &Path, modules: &[&str], b_scale: f32, seed: u64) -> Vec<Tensor> {
    let (index, mut rng) = (SafetensorsIndex::open_dir(ckpt).unwrap(), Lcg(seed));
    modules
        .iter()
        .enumerate()
        .flat_map(|(i, m)| pair(m, shape(&index, m), [MAX_RANK, 4, 16][i % 3], b_scale, &mut rng))
        .collect()
}

/// A random replacement for each module of [`FULL`], in the PEFT spellings in turn.
fn overrides(ckpt: &Path, seed: u64) -> Vec<Tensor> {
    let (index, mut rng) = (SafetensorsIndex::open_dir(ckpt).unwrap(), Lcg(seed));
    FULL.iter()
        .enumerate()
        .map(|(i, m)| {
            let [n, k] = shape(&index, m);
            let wrapper = ["", ".modules_to_save", ".modules_to_save.default"][i % 3];
            (format!("base_model.model.{m}{wrapper}.weight"), vec![n, k], random(&mut rng, n * k, 0.07))
        })
        .collect()
}

/// Writes a PEFT adapter in which every pair has `alpha / r = 2`.
fn write_adapter(dir: &Path, tensors: &[Tensor]) -> PathBuf {
    fs::create_dir_all(dir).unwrap();
    let ranks: Vec<(&str, usize)> = tensors
        .iter()
        .filter_map(|(name, shape, _)| {
            Some((name.strip_prefix("base_model.model.")?.strip_suffix(".lora_A.weight")?, shape[0]))
        })
        .collect();
    let map = |mul: usize| ranks.iter().map(|(m, r)| format!(r#""{m}":{}"#, r * mul)).collect::<Vec<_>>().join(",");
    let config = format!(
        r#"{{"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{{{}}},"alpha_pattern":{{{}}}}}"#,
        map(1),
        map(2)
    );
    fs::write(dir.join("adapter_config.json"), config).unwrap();
    let (mut header, mut data) = (Vec::new(), Vec::new());
    for (name, shape, vals) in tensors {
        let start = data.len();
        data.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
        header.push(format!(
            r#""{name}":{{"dtype":"F32","shape":{shape:?},"data_offsets":[{start},{}]}}"#,
            data.len()
        ));
    }
    let header = format!("{{{}}}", header.join(","));
    let file = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &data].concat();
    fs::write(dir.join("adapter_model.safetensors"), file).unwrap();
    dir.to_owned()
}

fn read_bf16(ckpt: &SafetensorsIndex, module: &str) -> Vec<f32> {
    let raw = ckpt.read_vec(&format!("{module}.weight")).unwrap();
    raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect()
}

/// A copy of the checkpoint `ckpt` with BF16 weights replaced, as `(module, FP32 values)`.
fn edited_ckpt(ckpt: &Path, out: &Path, edits: &[(String, Vec<f32>)]) -> PathBuf {
    fs::create_dir_all(out).unwrap();
    fs::copy(ckpt.join("params.json"), out.join("params.json")).unwrap();
    let index = SafetensorsIndex::open_dir(ckpt).unwrap();
    let mut raw = fs::read(ckpt.join("consolidated.safetensors")).unwrap();
    for (module, vals) in edits {
        let loc = index.get(&format!("{module}.weight")).unwrap();
        assert_eq!((loc.dtype.as_str(), loc.nbytes), ("BF16", vals.len() * 2), "{module}");
        let at = loc.file_offset as usize;
        for (cell, &v) in raw[at..at + loc.nbytes].chunks_exact_mut(2).zip(vals) {
            cell.copy_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
    }
    fs::write(out.join("consolidated.safetensors"), raw).unwrap();
    out.to_owned()
}

/// The module and `(A, B)` tensors of each pair written by [`pairs`].
fn split_pairs(tensors: &[Tensor]) -> impl Iterator<Item = (&str, &Tensor, &Tensor)> {
    tensors.chunks_exact(2).map(|ab| {
        let module = ab[0].0.strip_prefix("base_model.model.").unwrap().strip_suffix(".lora_A.weight").unwrap();
        (module, &ab[0], &ab[1])
    })
}

/// `W + 2 B A` in FP32 for each pair.
fn merged(ckpt: &Path, tensors: &[Tensor]) -> Vec<(String, Vec<f32>)> {
    let index = SafetensorsIndex::open_dir(ckpt).unwrap();
    split_pairs(tensors)
        .map(|(module, (_, a_shape, a), (_, _, b))| {
            let [rank, k] = a_shape[..] else { unreachable!() };
            let mut w = read_bf16(&index, module);
            for (row, b) in w.chunks_exact_mut(k).zip(b.chunks_exact(rank)) {
                for (a, &b) in a.chunks_exact(k).zip(b) {
                    row.iter_mut().zip(a).for_each(|(w, &a)| *w += 2.0 * b * a);
                }
            }
            (module.to_owned(), w)
        })
        .collect()
}

/// The modules replaced by [`overrides`], with their values.
fn replaced(tensors: &[Tensor]) -> Vec<(String, Vec<f32>)> {
    assert_eq!(tensors.len(), FULL.len());
    FULL.iter().zip(tensors).map(|(m, (_, _, vals))| ((*m).to_owned(), vals.clone())).collect()
}

/// Adapters that must not load: what is wrong, the tensors, and part of the error. `n_live` is a
/// router row count that leaves pruned experts out.
fn bad_adapters(ckpt: &Path, n_live: usize) -> Vec<(&'static str, Vec<Tensor>, &'static str)> {
    let index = SafetensorsIndex::open_dir(ckpt).unwrap();
    let mut rng = Lcg(5);
    let [experts, d] = shape(&index, "layers.2.gate");
    assert!(n_live < experts);
    let mut lora = |module: &str, n: usize, k: usize| pair(module, [n, k], 4, 0.1, &mut rng).to_vec();
    let full = |tensor: &str, n: usize, k: usize| -> Vec<Tensor> {
        vec![(format!("base_model.model.{tensor}"), vec![n, k], vec![0.5; n * k])]
    };
    let unmatched = "unmatched target module";
    let gate_rows = "one row per checkpoint expert, in checkpoint order, pruned experts included";
    let mut bad_b = lora("layers.0.attention.wq", 256, d);
    bad_b[1] = (bad_b[1].0.clone(), vec![256, 3], vec![0.0; 256 * 3]);
    let mut out = vec![
        ("unknown module", lora("layers.0.attention.wz", 256, d), "layers.0.attention.wz"),
        ("GDP module on a DSA layer", lora("layers.2.attention.wo_gate", 128, d), unmatched),
        ("layer out of range", full("layers.9.gate.weight", experts, d), unmatched),
        ("MTP LoRA", lora("mtp_layers.0.attention.wq", 512, d), "mtp_layers.0.attention.wq"),
        ("MTP router", full("mtp_layers.0.gate.weight", experts, d), "mtp_layers.0.gate"),
        ("MTP input projection", lora("mtp_linear", d, 2 * d), "mtp_linear"),
        ("HF layer prefix", lora("model.layers.0.attention.wq", 256, d), "model.layers.0.attention.wq"),
        ("HF router prefix", full("model.layers.2.gate.weight", experts, d), "model.layers.2.gate"),
        ("LoRA on the router", lora("layers.2.gate", experts, d), unmatched),
        ("LoRA on DSA wk", lora("layers.2.attention.wk", 256, d), unmatched),
        ("whole LoRA module", full("layers.0.attention.wq.weight", 256, d), unmatched),
        ("DSA indexer", full("layers.2.attention.indexer.wk.weight", 128, d), unmatched),
        ("router biases as a module", full("layers.2.router_biases.weight", experts, 1), unmatched),
        ("router biases", full("layers.2.router_biases", experts, 1), "unrecognized tensor"),
        ("router without its pruned rows", full("layers.2.gate.weight", n_live, d), gate_rows),
        ("router with a row too many", full("layers.2.gate.weight", experts + 1, d), gate_rows),
        ("transposed router", full("layers.2.gate.weight", d, experts), gate_rows),
        ("short DSA wk", full("layers.2.attention.wk.weight", 128, d), "needs [256, 256]"),
        ("w_beta with one row per head", full("layers.0.attention.w_beta.weight", 2, d), "needs [6, 256]"),
        ("too few LoRA outputs", lora("layers.0.attention.wk", 256, d), "mismatch for layers.0.attention.wk"),
        ("wrong LoRA input", lora("layers.2.shared_experts.w1", 256, d / 2), "LoRA shape mismatch"),
        ("A and B disagree on the rank", bad_b, "LoRA rank mismatch"),
        (
            "one router in two spellings",
            [
                full("layers.2.gate.weight", experts, d),
                full("layers.2.gate.modules_to_save.default.weight", experts, d),
            ]
            .concat(),
            "both target module 'layers.2.gate'",
        ),
        (
            "LoRA and a whole matrix on one module",
            [lora("layers.0.attention.wo", d, 128), full("layers.0.attention.wo.weight", d, 128)].concat(),
            "both target module 'layers.0.attention.wo'",
        ),
    ];
    // The rest of each adapter is fine.
    for (_, tensors, _) in &mut out {
        tensors.extend(lora("layers.4.attention.wo", d, 128));
    }
    out
}

fn with_fan_in_fan_out(adapter: &Path) {
    let path = adapter.join("adapter_config.json");
    let config = fs::read_to_string(&path).unwrap();
    fs::write(path, config.replacen('{', r#"{"fan_in_fan_out":true,"#, 1)).unwrap();
}

/// What `attach_adapter` offers an adapter, taken from the checkpoint's own shapes.
fn fixture_targets(ckpt: &Path) -> (Vec<Vec<Target>>, Vec<Target>) {
    let index = SafetensorsIndex::open_dir(ckpt).unwrap();
    let target = |m: &&str| (format!("{m}.weight"), shape(&index, m));
    (STACKS.iter().map(|s| s.iter().map(target).collect()).collect(), FULL.iter().map(target).collect())
}

#[test]
fn mistral5_lora_adapter_matches_every_target() {
    for flash in [false, true] {
        let dir = temp_dir("lora_match");
        let (ckpt, _) = write_synthetic_mistral5(&dir, flash);
        let tensors = [pairs(&ckpt, &modules(), 0.1, 1), overrides(&ckpt, 2)].concat();
        let adapter = open_adapter(&write_adapter(&dir.join("peft"), &tensors)).unwrap();
        let (dense, full) = fixture_targets(&ckpt);
        let found = match_adapter(&adapter, &dense, &full).unwrap();
        assert_eq!(found.max_rank, MAX_RANK);
        for ((stack, pairs), names) in dense.iter().zip(&found.lora).zip(STACKS) {
            let mut col = 0;
            assert_eq!(pairs.len(), names.len());
            for ((pair, col_off), ((_, [n, k]), name)) in pairs.iter().zip(stack.iter().zip(names)) {
                assert_eq!((pair.module_key.as_str(), *col_off), (*name, col));
                assert_eq!((pair.out_features, pair.in_features, pair.scale), (*n, *k, 2.0));
                col += n;
            }
        }
        // GDP q, k and v share one weight, so their columns follow each other.
        assert_eq!(found.lora[0].iter().map(|(_, c)| *c).collect::<Vec<_>>(), [0, 256, 1024]);
        for (ov, name) in found.full.iter().zip(FULL) {
            assert_eq!(ov.unwrap().module_key, name);
        }

        // One module in the middle of a stack keeps its column, and nothing else is touched.
        let one = write_adapter(&dir.join("one"), &pairs(&ckpt, &["layers.4.attention.wk"], 0.1, 3));
        let adapter = open_adapter(&one).unwrap();
        let found = match_adapter(&adapter, &dense, &full).unwrap();
        for (i, pairs) in found.lora.iter().enumerate() {
            assert_eq!(pairs.iter().map(|(_, c)| *c).collect::<Vec<_>>(), if i == 11 { vec![256] } else { vec![] });
        }
        assert!(found.full.iter().all(Option::is_none));
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn mistral5_lora_bad_adapters_are_rejected() {
    let dir = temp_dir("lora_bad");
    let (ckpt, _) = write_synthetic_mistral5(&dir, false);
    let (dense, full) = fixture_targets(&ckpt);
    let load = |path: &Path| -> Result<()> { match_adapter(&open_adapter(path)?, &dense, &full).map(|_| ()) };
    for (i, (what, tensors, want)) in bad_adapters(&ckpt, 5).into_iter().enumerate() {
        let err = load(&write_adapter(&dir.join(format!("bad{i}")), &tensors)).expect_err(what).to_string();
        assert!(err.contains(want), "{what}: {err}");
    }

    let good = write_adapter(&dir.join("good"), &pairs(&ckpt, &["layers.0.attention.wo"], 0.1, 1));
    load(&good).unwrap();
    with_fan_in_fan_out(&good);
    let err = load(&good).expect_err("fan_in_fan_out").to_string();
    assert!(err.contains("fan_in_fan_out"), "{err}");

    let rank0 = |factor: &str, shape: [usize; 2]| -> Tensor {
        (format!("base_model.model.layers.0.attention.wo.{factor}.weight"), shape.to_vec(), vec![])
    };
    let empty = write_adapter(&dir.join("rank0"), &[rank0("lora_A", [0, 128]), rank0("lora_B", [256, 0])]);
    let err = load(&empty).expect_err("rank 0").to_string();
    assert!(err.contains("rank 0"), "{err}");
    fs::remove_dir_all(dir).unwrap();
}

fn prompt() -> Vec<i32> {
    (0..44).map(|i| (i * 37 + 13) % 240 + 1).collect()
}

/// `layer_major` picks between the two prefill paths for prompts longer than 8 tokens.
fn opts(q4: bool, layer_major: bool, lora: Option<&Path>) -> LoadOptions {
    let base = switch_opts(256., 128.);
    LoadOptions {
        pack_dense_q4: q4,
        pack_head_q4: q4,
        prefill_batch: if layer_major { 32 } else { base.max_chunk_rows },
        lora_dir: lora.map(Path::to_owned),
        ..base
    }
}

/// Loads without dropping dead FFN rows, as an adapter does.
fn load(ctx: &Arc<CudaContext>, ckpt: &Path, pack: &Path, opts: &LoadOptions) -> Mistral5Engine {
    let eng = Mistral5Engine::load_inner(ctx, ckpt, pack, opts, 0).unwrap();
    assert_eq!(eng.weights.dense_mode, if opts.pack_dense_q4 { DenseMode::Q4 } else { DenseMode::Bf16 });
    assert_eq!(eng.weights.adapter_digest.is_some(), opts.lora_dir.is_some());
    eng
}

/// Every weight that takes LoRA, in the order of [`STACKS`].
fn dense_weights(eng: &Mistral5Engine) -> Vec<&DenseWeight> {
    let mut out = Vec::new();
    for block in &eng.weights.blocks {
        match &block.mixer {
            MixerWeights::Gdp(g) => out.extend([&g.wqkv, &g.wo_gate, &g.wo]),
            MixerWeights::Dsa(s) => out.extend([&s.wq, &s.wo]),
        }
        match &block.ffn {
            BlockFfnWeights::None => {}
            BlockFfnWeights::Dense { ffn, .. } => out.extend([&ffn.w1, &ffn.w2]),
            BlockFfnWeights::Moe { moe, .. } => {
                out.extend([&moe.down_proj, &moe.up_proj, &moe.shared_w1, &moe.shared_w2])
            }
        }
    }
    out.push(&eng.weights.head.0);
    assert_eq!(out.len(), STACKS.len());
    out
}

/// LoRA pairs attached to the engine.
fn attached(eng: &Mistral5Engine) -> usize {
    dense_weights(eng)
        .into_iter()
        .map(|w| match w {
            DenseWeight::Lora { base, parts, .. } => {
                assert!(!matches!(**base, DenseWeight::Lora { .. }), "LoRA attached twice");
                parts.len()
            }
            _ => 0,
        })
        .sum()
}

fn read<T: Clone + Default>(eng: &Mistral5Engine, buf: &DeviceBuf, len: usize) -> Vec<T> {
    let mut out = vec![T::default(); len];
    unsafe { eng.stream.dtoh_async(out.as_mut_ptr().cast(), buf.ptr(), len * size_of::<T>()).unwrap() };
    eng.stream.synchronize().unwrap();
    out
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter().map(|v| v.to_bits()).eq(b.iter().map(|v| v.to_bits()))
}

fn rms_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

/// Everything the engine computes for [`prompt`], bit for bit.
#[derive(PartialEq)]
struct Run {
    /// Verify logits of decode steps with one to four rows.
    logits: Vec<u32>,
    /// After the prefill and after those steps.
    states: Vec<(usize, Option<usize>, Vec<u8>)>,
    /// Plain greedy decoding, MTP drafts, and n-gram lookup drafts.
    gens: [Generation; 3],
}

/// Prefills [`prompt`], then decodes `steps`. Returns the logits and both states.
fn decode_steps(eng: &mut Mistral5Engine, steps: &[&[i32]]) -> (Vec<u32>, Vec<(usize, Option<usize>, Vec<u8>)>) {
    eng.state.reset(&eng.stream).unwrap();
    eng.forward_prefill(&prompt(), &[]).unwrap();
    let mut states = vec![dump_state_bytes(eng)];
    let mut logits = Vec::new();
    for tokens in steps {
        eng.forward_decode_rows(tokens, tokens.len() > 1).unwrap();
        logits.extend(verify_logit_bits(eng, tokens.len()));
        eng.state.pos += tokens.len();
    }
    states.push(dump_state_bytes(eng));
    (logits, states)
}

fn run(eng: &mut Mistral5Engine, layer_major: bool, graphs: bool) -> Run {
    if !graphs {
        eng.decode_graphs = DecodeGraphs::disabled();
    }
    // Each row count twice: the first captures its graphs, the second replays them.
    let (logits, states) =
        decode_steps(eng, &[&[7], &[9], &[1, 7, 13, 21], &[5, 19, 3, 20], &[4, 8], &[2, 6], &[2, 6, 11], &[3, 5, 8]]);
    assert_eq!(eng.decode_graphs.captured() > 0, graphs);
    assert_eq!(eng.layer_major_batches > 0, layer_major);
    let prompt = prompt();
    let greedy = switch_request(&prompt);
    let gens = [(GenerateRequest { max_drafts: 0, ..greedy }, false), (greedy, false), (greedy, true)]
        .map(|(req, lookup)| generate_observed(eng, &req, lookup).0);
    Run { logits, states, gens }
}

fn assert_same_run(got: &Run, want: &Run, what: &str) {
    assert!(got.states[0] == want.states[0], "{what}: prefill state differs");
    assert!(got.logits == want.logits, "{what}: decode logits differ");
    assert!(got.states[1] == want.states[1], "{what}: decode state differs");
    for (i, (a, b)) in got.gens.iter().zip(&want.gens).enumerate() {
        assert_eq!(a.tokens, b.tokens, "{what}: generation {i}");
        assert!(a == b, "{what}: generation {i}: rounds {:?} vs {:?}, or its state", a.rounds, b.rounds);
    }
}

/// An adapter whose B is zero runs every side-branch and changes no bit, whichever prefill path,
/// graph mode or decoder runs.
#[test]
fn gpu_mistral5_lora_zero_b_changes_no_bits() {
    let ctx = CudaContext::new(0).unwrap();
    for flash in [false, true] {
        let (dir, ckpt, pack) = switch_fixture("lora_zero", flash);
        let tensors = pairs(&ckpt, &modules(), 0.0, 1);
        let peft = write_adapter(&dir.join("peft"), &tensors);
        // BF16 factors, plus the FP32 scratch for one chunk.
        let factors: usize = tensors.iter().map(|(_, _, vals)| vals.len() * 2).sum();
        let vram = factors + switch_opts(256., 128.).max_chunk_rows * MAX_RANK * 4;
        for q4 in [true, false] {
            for (layer_major, graphs) in [(false, true), (true, true), (false, false), (true, false)] {
                let what = format!("flash={flash} q4={q4} layer_major={layer_major} graphs={graphs}");
                let go = |lora: Option<&Path>| {
                    let mut eng = load(&ctx, &ckpt, &pack, &opts(q4, layer_major, lora));
                    assert_eq!(attached(&eng), if lora.is_some() { modules().len() } else { 0 }, "{what}");
                    (run(&mut eng, layer_major, graphs), eng.weights.dense_vram_bytes)
                };
                let ((plain, plain_vram), (zero, zero_vram)) = (go(None), go(Some(&peft)));
                assert_same_run(&zero, &plain, &what);
                assert_eq!(zero_vram - plain_vram, vram, "{what}");
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

/// `project` returns the base output plus `2 B (A x)` for every module, at any row count, and a
/// batch larger than the scratch gives the bits of an unsplit one.
#[test]
fn gpu_mistral5_lora_projections_match_fp64() {
    let ctx = CudaContext::new(0).unwrap();
    let dir = temp_dir("lora_project");
    let (ckpt, pack) = write_synthetic_mistral5(&dir, false);
    let index = SafetensorsIndex::open_dir(&ckpt).unwrap();
    let all = pairs(&ckpt, &modules(), 0.2, 11);
    // The second adapter leaves the columns around `wk` alone.
    let middle = pairs(&ckpt, &["layers.0.attention.wk"], 0.2, 12);
    for (i, tensors) in [all, middle].iter().enumerate() {
        let peft = write_adapter(&dir.join(format!("peft{i}")), tensors);
        let pairs: BTreeMap<_, _> = split_pairs(tensors).map(|(m, a, b)| (m, (a, b))).collect();
        for q4 in [false, true] {
            let eng = load(&ctx, &ckpt, &pack, &opts(q4, false, Some(&peft)));
            let mut rng = Lcg(99);
            for (names, weight) in STACKS.iter().zip(dense_weights(&eng)) {
                let DenseWeight::Lora { base, parts, mid } = weight else {
                    assert!(names.iter().all(|m| !pairs.contains_key(m)), "{names:?} lost its LoRA");
                    continue;
                };
                assert_eq!(mid.len(), eng.chunk_rows * MAX_RANK * 4);
                let (n, k) = (weight.n(), weight.k());
                if let DenseWeight::Bf16 { buf, .. } = &**base {
                    let want: Vec<u16> =
                        names.iter().flat_map(|m| read_bf16(&index, m)).map(f32_to_bf16).collect();
                    assert!(read::<u16>(&eng, buf, n * k) == want, "{names:?}: base weight changed");
                }
                let head = names[0] == "output";
                for rows in [1, 5, eng.chunk_rows, 20] {
                    let what = format!("{names:?} q4={q4} rows={rows}");
                    let x = random(&mut rng, rows * k, 1.0);
                    let bits: Vec<u16> = x.iter().map(|&v| f32_to_bf16(v)).collect();
                    let d_x = ctx.alloc_device(bits.len() * 2).unwrap();
                    unsafe { eng.stream.htod_async(d_x.ptr(), bits.as_ptr().cast(), bits.len() * 2).unwrap() };
                    // `roomy` runs the LoRA parts on top of `w`, with that scratch.
                    let project = |w: &DenseWeight, roomy: Option<&DeviceBuf>| -> Vec<f32> {
                        let out = ctx.alloc_device(rows * n * 4).unwrap();
                        w.project(&eng.stream, &eng.linear, d_x.ptr(), k, out.ptr(), n, rows, head).unwrap();
                        for (mid, p) in roomy.iter().flat_map(|mid| parts.iter().map(move |p| (mid, p))) {
                            p.add_to(&eng.linear, &eng.stream, mid, d_x.ptr(), k, out.ptr(), n, rows, head).unwrap();
                        }
                        if head {
                            read(&eng, &out, rows * n)
                        } else {
                            let bits = read::<u16>(&eng, &out, rows * n);
                            bits.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect()
                        }
                    };
                    let (plain, got) = (project(base, None), project(weight, None));
                    let roomy = ctx.alloc_device(rows * MAX_RANK * 4).unwrap();
                    assert!(same_bits(&got, &project(base, Some(&roomy))), "{what}: splitting rows changed bits");

                    let (mut col, mut largest) = (0, 0f64);
                    for m in *names {
                        let [n_m, _] = shape(&index, m);
                        let pair = pairs.get(m);
                        for (row, x) in x.chunks_exact(k).enumerate() {
                            let dot = |a: &[f32]| a.iter().zip(x).map(|(&a, &x)| a as f64 * x as f64).sum::<f64>();
                            let mid: Vec<f64> =
                                pair.map_or(Vec::new(), |((_, _, a), _)| a.chunks_exact(k).map(dot).collect());
                            for c in 0..n_m {
                                let at = row * n + col + c;
                                let Some((_, (_, _, b))) = pair else {
                                    assert_eq!(got[at].to_bits(), plain[at].to_bits(), "{what}: {m} has no LoRA");
                                    continue;
                                };
                                let b = &b[c * mid.len()..][..mid.len()];
                                let delta = 2.0 * b.iter().zip(&mid).map(|(&b, &m)| b as f64 * m).sum::<f64>();
                                largest = largest.max(delta.abs());
                                // Half a unit in the last place of BF16, and FP32 accumulation.
                                let want = plain[at] as f64 + delta;
                                let err = (got[at] as f64 - want).abs();
                                assert!(err <= want.abs() / 250.0 + 1e-4, "{what}: {m}[{c}] is {} not {want}", got[at]);
                            }
                        }
                        col += n_m;
                    }
                    assert_eq!(col, n);
                    assert!(largest > 0.1, "{what}: the LoRA is too small to test, {largest}");
                }
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

/// The side-branch agrees with a checkpoint that has `W + 2 B A` merged in, for each part of the
/// trunk on its own and for all of it.
#[test]
fn gpu_mistral5_lora_matches_merged_checkpoint() {
    let ctx = CudaContext::new(0).unwrap();
    let all = modules();
    let part = |prefixes: &[&str]| -> Vec<&'static str> {
        all.iter().copied().filter(|m| prefixes.iter().any(|p| m.starts_with(p))).collect()
    };
    let parts = [
        ("GDP", part(&["layers.0.", "layers.4."])),
        ("DSA", part(&["layers.2.attention."])),
        ("dense FFN", part(&["layers.1."])),
        ("MoE", part(&["layers.2.routed", "layers.2.shared"])),
        ("head", part(&["output"])),
        ("all", all.clone()),
    ];
    assert_eq!(parts[..5].iter().map(|p| p.1.len()).sum::<usize>(), all.len());
    for flash in [false, true] {
        let dir = temp_dir("lora_merged");
        // Every expert is always picked, and four tokens are within the DSA top-k, so rounding
        // cannot flip a discrete choice.
        let (ckpt, pack) = write_synthetic_mistral5_with_experts(&dir, flash, 16, 16);
        let mut rng = Lcg(3);
        let prompts: Vec<Vec<i32>> =
            (0..16).map(|_| (0..4).map(|_| (rng.next_f32().abs() * 250.0) as i32 + 1).collect()).collect();
        let logits = |ckpt: &Path, q4: bool, lora: Option<&Path>| -> Vec<f32> {
            let mut eng = load(&ctx, ckpt, &pack, &opts(q4, false, lora));
            assert!(eng.cfg.dsa_topk >= 4 && eng.cfg.num_experts_per_tok == eng.cfg.num_experts);
            let out: Vec<f32> = prompts.iter().flat_map(|p| eng.prefill_logits(p).unwrap()).collect();
            assert!(out.iter().all(|v| v.is_finite()));
            out
        };
        let (plain, plain_q4) = (logits(&ckpt, false, None), logits(&ckpt, true, None));
        for (i, (what, modules)) in parts.iter().enumerate() {
            // B is large enough for the delta to outweigh the frozen weight (GDP's conv1d +
            // q_scale + o_norm + write_logit attenuates ~100x on the tiny synthetic fixture, so
            // it needs a larger delta to rise above 1 BF16 ULP of the residual stream and Q4 error).
            let b_scale = if *what == "GDP" { 8.0 } else { 1.0 };
            let tensors = pairs(&ckpt, modules, b_scale, 20 + i as u64);
            let peft = write_adapter(&dir.join(format!("peft{i}")), &tensors);
            let merged = edited_ckpt(&ckpt, &dir.join(format!("merged{i}")), &merged(&ckpt, &tensors));
            let merged = logits(&merged, false, None);
            let side = logits(&ckpt, false, Some(&peft));
            let (apart, effect) = (rms_diff(&side, &merged), rms_diff(&side, &plain));
            // Q4 keeps its own error in the frozen part, so it is measured against that.
            let side_q4 = logits(&ckpt, true, Some(&peft));
            let (apart_q4, effect_q4) = (rms_diff(&side_q4, &merged), rms_diff(&side_q4, &plain_q4));
            println!(
                "flash={flash} {what}: BF16 {apart:.5} from merged, effect {effect:.5}; \
                 Q4 {apart_q4:.5}, effect {effect_q4:.5}"
            );
            assert!(apart * 10.0 < effect, "flash={flash} {what}: {apart} from merged, effect {effect}");
            assert!(apart_q4 * 3.0 < effect_q4, "flash={flash} {what} Q4: {apart_q4} from merged, effect {effect_q4}");
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

/// Bits of the weights [`FULL`] replaces, then of the same MTP weights.
fn override_bits(eng: &Mistral5Engine) -> [Vec<Vec<u16>>; 2] {
    let bits = |buf: &DeviceBuf| read::<u16>(eng, buf, buf.len() / 2);
    let mut trunk = Vec::new();
    for block in &eng.weights.blocks {
        match &block.mixer {
            MixerWeights::Gdp(g) => trunk.push(bits(&g.w_decay_beta)),
            MixerWeights::Dsa(s) => trunk.extend([bits(&s.wk), bits(&s.wv)]),
        }
        if let BlockFfnWeights::Moe { moe, .. } = &block.ffn {
            trunk.push(bits(&moe.gate));
        }
    }
    let mtp = &eng.weights.mtp.as_ref().unwrap().layers[0];
    [trunk, vec![bits(&mtp.dsa.wk), bits(&mtp.dsa.wv), bits(&mtp.moe.as_ref().unwrap().gate)]]
}

/// Whole router, DSA and GDP decay matrices from an adapter give the bits of a checkpoint that has
/// them, alone and next to LoRA, on a pack with pruned experts.
#[test]
fn gpu_mistral5_lora_full_overrides_match_replaced_checkpoint() {
    let ctx = CudaContext::new(0).unwrap();
    for flash in [false, true] {
        let (dir, ckpt, pack) = switch_fixture("lora_full", flash);
        let (lora, full) = (pairs(&ckpt, &modules(), 0.2, 31), overrides(&ckpt, 32));
        let edited = edited_ckpt(&ckpt, &dir.join("edited"), &replaced(&full));
        let only_full = write_adapter(&dir.join("full"), &full);
        let only_lora = write_adapter(&dir.join("lora"), &lora);
        let both = write_adapter(&dir.join("both"), &[lora, full].concat());
        for (q4, layer_major) in [(true, true), (true, false), (false, true)] {
            let go = |ckpt: &Path, lora: Option<&Path>| {
                let mut eng = load(&ctx, ckpt, &pack, &opts(q4, layer_major, lora));
                (override_bits(&eng), run(&mut eng, layer_major, true))
            };
            let plain = go(&ckpt, None);
            for (adapter, base) in [(&only_full, None), (&both, Some(only_lora.as_path()))] {
                let what = format!("flash={flash} q4={q4} layer_major={layer_major} lora={}", base.is_some());
                let (got, want) = (go(&ckpt, Some(adapter)), go(&edited, base));
                assert!(got.0 == want.0, "{what}: weights differ from the replaced checkpoint");
                assert_eq!(got.0[0].len(), 5);
                assert!(got.0[0].iter().zip(&plain.0[0]).all(|(a, b)| a != b), "{what}: a weight was not replaced");
                assert!(got.0[1] == plain.0[1], "{what}: the MTP drafter changed");
                assert_same_run(&got.1, &want.1, &what);
                assert!(got.1.logits != plain.1.logits, "{what}: no effect on the logits");
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

/// With a random adapter, speculative decoding still emits the greedy tokens, and neither graphs
/// nor the prefill path change a bit.
#[test]
fn gpu_mistral5_lora_speculative_decode_matches_greedy() {
    let ctx = CudaContext::new(0).unwrap();
    let mut rounds = 0;
    for flash in [false, true] {
        let (dir, ckpt, pack) = switch_fixture("lora_spec", flash);
        let tensors = [pairs(&ckpt, &modules(), 0.2, 41), overrides(&ckpt, 42)].concat();
        let peft = write_adapter(&dir.join("peft"), &tensors);
        let go = |q4: bool, layer_major: bool, graphs: bool| {
            let mut eng = load(&ctx, &ckpt, &pack, &opts(q4, layer_major, Some(&peft)));
            let run = run(&mut eng, layer_major, graphs);
            // One verify pass over four tokens against four passes over one.
            let together = decode_steps(&mut eng, &[&[1, 7, 13, 21]]);
            let apart = decode_steps(&mut eng, &[&[1], &[7], &[13], &[21]]);
            (run, together, apart)
        };
        let want = go(true, true, true);
        for (layer_major, graphs) in [(true, true), (true, false), (false, true), (false, false)] {
            let what = format!("flash={flash} layer_major={layer_major} graphs={graphs}");
            let (run, together, apart) = go(true, layer_major, graphs);
            let [greedy, mtp, lookup] = &run.gens;
            for (name, spec) in [("MTP", mtp), ("lookup", lookup)] {
                assert_eq!(spec.tokens, greedy.tokens, "{what}: {name}");
                assert!(spec.state == greedy.state, "{what}: {name} state differs");
            }
            rounds += mtp.rounds[0];
            assert!(together.0 == apart.0, "{what}: verify logits differ from serial ones");
            assert!(together.1 == apart.1, "{what}: verify state differs from the serial one");
            assert_same_run(&run, &want.0, &what);
        }
        // `linear_bf16` itself rounds one row and several rows differently from 1,024 outputs up,
        // LoRA or not, so BF16 decoders only agree with themselves.
        for layer_major in [true, false] {
            let what = format!("flash={flash} bf16 layer_major={layer_major}");
            assert_same_run(&go(false, layer_major, true).0, &go(false, layer_major, false).0, &what);
        }
        fs::remove_dir_all(dir).unwrap();
    }
    assert!(rounds >= 8, "only {rounds} MTP rounds ran");
}

/// Adapter runs share one cached copy of the unpruned base weights, a warm load gives the bits of a
/// cold one, and no two adapters share a saved prefix.
#[test]
fn gpu_mistral5_lora_weight_and_prefix_caches() {
    use std::os::unix::fs::MetadataExt;

    let ctx = CudaContext::new(0).unwrap();
    for (flash, q4) in [(false, true), (true, true), (false, false), (true, false)] {
        let dir = temp_dir("lora_cache");
        let (src, pack) = write_synthetic_mistral5(&dir, flash);
        // Half of the neurons are dead, so a load without an adapter drops them.
        let index = SafetensorsIndex::open_dir(&src).unwrap();
        let dead = ["layers.1.ffn.ffn.w1", "layers.2.shared_experts.w1"].map(|m| {
            let mut w = read_bf16(&index, m);
            let half = w.len() / 2;
            w[half..].fill(0.0);
            (m.to_owned(), w)
        });
        let ckpt = edited_ckpt(&src, &dir.join("ckpt"), &dead);
        let adapter = |name: &str, seed: u64| {
            let tensors = [pairs(&ckpt, &modules(), 0.2, seed), overrides(&ckpt, seed + 1)].concat();
            write_adapter(&dir.join(name), &tensors)
        };
        // The same modules and shapes, so only the values tell the adapters apart.
        let (a, b) = (adapter("a", 51), adapter("b", 61));
        let setups = [("base", None), ("a", Some(a.as_path())), ("b", Some(b.as_path()))];

        let (weights_dir, prefixes) = (dir.join("weights"), dir.join("prefixes"));
        let entries = || -> BTreeMap<String, u64> {
            let Ok(files) = fs::read_dir(&weights_dir) else { return BTreeMap::new() };
            files
                .map(|f| f.unwrap())
                .map(|f| (f.file_name().into_string().unwrap(), f.metadata().unwrap().ino()))
                .filter(|(name, _)| name.ends_with(".m3tiswgt"))
                .collect()
        };
        let prompt = prompt();
        let go = |lora: Option<&Path>, cached: bool| {
            let mut opts = LoadOptions { prefix_cache_slots: 1, ..opts(q4, false, lora) };
            if cached {
                opts.weight_cache_dir = Some(weights_dir.clone());
                opts.prefix_cache_dir = Some(prefixes.clone());
            }
            // Asks for dead-row pruning, as `Mistral5Engine::load` does.
            let mut eng =
                Mistral5Engine::load_inner(&ctx, &ckpt, &pack, &opts, weights::DEFAULT_PRUNE_DENSE_EXP).unwrap();
            assert_eq!(attached(&eng), if lora.is_some() { modules().len() } else { 0 });
            let widths: Vec<usize> = [3, 9].map(|i| dense_weights(&eng)[i].n()).to_vec();
            assert_eq!(widths, if lora.is_some() { [512, 256] } else { [256, 128] });
            assert_eq!(eng.weights.prune_dense_exp == 0, lora.is_some());
            let out = eng.generate_stream(&switch_request(&prompt), &mut |_| true).unwrap();
            let logits = eng.prefill_logits(&prompt).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            (logits, out.generated_tokens, out.prefix_from_disk)
        };
        let what = |name: &str| format!("flash={flash} q4={q4} {name}");

        let truth = setups.map(|(_, lora)| go(lora, false));
        for i in 0..setups.len() {
            assert!(truth[..i].iter().all(|t| !same_bits(&t.0, &truth[i].0)), "{}: no effect", what(setups[i].0));
        }
        // The adapters share an entry that no plain load uses.
        for (i, (name, lora)) in setups.into_iter().enumerate() {
            let (logits, tokens, from_disk) = go(lora, true);
            assert_eq!(entries().len(), [1, 2, 2][i], "{}", what(name));
            assert!(same_bits(&logits, &truth[i].0), "{}: first cached load", what(name));
            assert_eq!(tokens, truth[i].1, "{}", what(name));
            assert!(!from_disk, "{}: restored another setup's prefix", what(name));
        }
        let saved = entries();
        for (i, (name, lora)) in setups.into_iter().enumerate() {
            let (logits, tokens, from_disk) = go(lora, true);
            assert!(same_bits(&logits, &truth[i].0), "{}: warm load", what(name));
            assert_eq!(tokens, truth[i].1, "{}", what(name));
            assert!(from_disk, "{}: missed its own prefix", what(name));
        }
        // Rebuilding a rejected entry would have replaced its file.
        assert!(entries() == saved, "flash={flash} q4={q4}: a warm load missed the weight cache");
        fs::remove_dir_all(dir).unwrap();
    }
}

/// Bad adapters stop the load with an error that names the problem, and leave the context usable.
#[test]
fn gpu_mistral5_lora_bad_adapters_fail_to_load() {
    let ctx = CudaContext::new(0).unwrap();
    for flash in [false, true] {
        let (dir, ckpt, pack) = switch_fixture("lora_errors", flash);
        // The fixture prunes every expert with `k % 11 == 5`.
        let n_live = (0..512).filter(|k| k % 11 != 5).count();
        let fail = |what: &str, peft: &Path, want: &str| {
            let err = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts(true, false, Some(peft)));
            let err = err.err().unwrap_or_else(|| panic!("flash={flash}: {what} loaded")).to_string();
            assert!(err.contains(want), "flash={flash} {what}: {err}");
        };
        let (what, tensors, want) = bad_adapters(&ckpt, n_live)
            .into_iter()
            .find(|(w, _, _)| *w == "router without its pruned rows")
            .unwrap();
        fail(what, &write_adapter(&dir.join("bad_router"), &tensors), want);
        let good = write_adapter(&dir.join("good"), &pairs(&ckpt, &modules(), 0.1, 71));
        assert_eq!(attached(&load(&ctx, &ckpt, &pack, &opts(true, false, Some(&good)))), modules().len());
        with_fan_in_fan_out(&good);
        fail("fan_in_fan_out", &good, "fan_in_fan_out");
        fs::remove_dir_all(dir).unwrap();
    }
}
