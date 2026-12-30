mod attention_control;
use super::{D, HD, Prompt, first_bit_difference, greedy, load_model, metrics, read, route_overlap};
use crate::qwen4_exp::*;
use std::path::PathBuf;

const SAMPLES: [usize; 3] = [2051, 4096, 6143];

// All 32 final FP32 logit rows from the original 64-row engine at aeb2022.
const STOCK_TAIL_SHA256: [&str; 5] = [
    "f10c45b29f8bcac28d9fdca90c99d2304abf0a01e8c84248f519a84c4d519de0",
    "36ff4a3ea1e1d9f3d2d60dadfee46e21c1526bb4c5c3bf401efb4744dcf8d3e1",
    "2ba8bd02950ebd71f3073f69ae80ae15ed7730c654b7d13a4e02a2a3ae556040",
    "a904b674d021e02ab3042817bbe5eda2b009d8d7802fcca2c50ae13faa8f724e",
    "ce2c9e23b8d62cd03a43a4694211101ba2c172f3016ceaccd2783524be6c8e1f",
];

// Branch from a completed prefix without recomputing its 48 layers.
fn fork_state(model: &Qwen4ExpModel, state: &Qwen4ExpState) -> Result<Qwen4ExpState> {
    let mut copy = model.new_state(state.max_ctx)?;
    let n = state.position;
    copy.position = n;
    copy.history = state.history;
    let transfer = |src: &DeviceBuf, dst: &DeviceBuf, bytes| {
        model.dev.s.dtod_async(dst.ptr(), src.ptr(), bytes)
    };
    transfer(&state.ple_conv, &copy.ple_conv, state.ple_conv.len())?;
    for (src, dst) in state.mixers.iter().zip(&copy.mixers) {
        match (src, dst) {
            (
                MixerState::Gdn { conv, recurrent },
                MixerState::Gdn {
                    conv: c,
                    recurrent: r,
                },
            ) => {
                transfer(conv, c, conv.len())?;
                transfer(recurrent, r, recurrent.len())?;
            }
            (
                MixerState::Attn {
                    kv,
                    index: Some(idx),
                    ..
                },
                MixerState::Attn {
                    kv: other,
                    index: Some(j),
                    ..
                },
            ) => {
                transfer(&kv.hot_k, &other.hot_k, n * 512 * 2)?;
                transfer(&kv.hot_v, &other.hot_v, n * 512 * 2)?;
                transfer(&idx.raw, &j.raw, n * 128 * 2)?;
                transfer(&idx.pooled, &j.pooled, (n / 4) * 128 * 2)?;
            }
            _ => panic!("expected a long-context state"),
        }
    }
    Ok(copy)
}

fn reference_ids(path: &Path, shape: &[usize]) -> Result<Vec<i32>> {
    let array = read(path, "<i4", 4)?;
    assert_eq!(array.shape, shape);
    Ok(array
        .bytes
        .chunks_exact(4)
        .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
        .collect())
}

struct AgentOracle {
    routes: Vec<i16>,
    block_dir: PathBuf,
    overlap: usize,
    sampled: [[usize; 3]; 12],
}

impl AgentOracle {
    fn observe(
        &mut self,
        device: &Device,
        state: &Qwen4ExpState,
        layer: usize,
        start: usize,
        ids: &[i32],
    ) -> Result<()> {
        let length = self.routes.len() / 480;
        let offset = (layer * length + start) * 10;
        self.overlap += route_overlap(ids, &self.routes[offset..offset + ids.len()]);
        if let MixerState::Attn {
            index: Some(index), ..
        } = &state.mixers[layer]
        {
            for (sample, pos) in SAMPLES.into_iter().enumerate() {
                if !(start..start + ids.len() / 10).contains(&pos) {
                    continue;
                }
                let reference = reference_ids(
                    &self
                        .block_dir
                        .join(format!("blocks_m{:03}_p{pos}.npy", layer + 3)),
                    &[512],
                )?;
                let selected = device.read::<i32>(&index.selected)?;
                let row = &selected[(pos - start) * 512..][..512];
                assert!(row.windows(2).all(|pair| pair[0] < pair[1]));
                assert!(row[0] >= 0 && row[511] < ((pos + 1) / 4) as i32);
                self.sampled[layer / 4][sample] = reference
                    .iter()
                    .filter(|id| row.binary_search(id).is_ok())
                    .count();
            }
        }
        Ok(())
    }
}

/// Expert-cache budget for the layer-major half of `unit4_agent_prefill`. Set
/// `QWEN4_PARITY_VRAM_GIB` when other processes hold VRAM; residency changes only
/// which experts are copied in, not the arithmetic the bit-exact checks compare.
fn parity_vram_gib(default: f64) -> f64 {
    std::env::var("QWEN4_PARITY_VRAM_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn prompt_index() -> Result<usize> {
    let i: usize = std::env::var("M3TIS_QWEN4_PROMPT")?.parse()?;
    assert!(i < 5);
    Ok(i)
}

// Apply the same single-row LM head used by generation, then reduce a chunk on device.
fn chunk_winners(
    model: &Qwen4ExpModel,
    x: &DeviceBuf,
    part_val: &DeviceBuf,
    part_idx: &DeviceBuf,
    argmax: &DeviceBuf,
) -> Result<(Vec<i32>, DeviceBuf)> {
    let d = &model.dev;
    let mixed = d.mix(x, &model.final_site, CHUNK)?.0;
    let logits = d.ctx.alloc_device(CHUNK * VOCAB * 4)?;
    for row in 0..CHUNK {
        // Use the production single-row head at every position.
        d.dense.linear_exl3_typed(
            &d.s,
            &d.ds,
            mixed.at(row * D * 4),
            D,
            InputDType::F32,
            &model.head,
            logits.at(row * VOCAB * 4),
            VOCAB,
            1,
            InputDType::F32,
        )?;
    }
    d.q.argmax_f32(
        &d.s,
        logits.ptr(),
        part_val.ptr(),
        part_idx.ptr(),
        argmax.ptr(),
        CHUNK,
        VOCAB,
    )?;
    Ok((d.read::<i32>(argmax)?, logits))
}

#[test]
#[ignore = "one 6144-token agent prompt, RTX 3090, checkpoint, pack and supplemental QSA oracle"]
fn unit4_agent_prefill() -> Result<()> {
    let i = prompt_index()?;
    let prompt = Prompt::fixture("agent", i);
    let tokens = prompt.tokens();
    let n = tokens.len();
    assert_eq!(n, 6144);
    let dir = prompt
        .0
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join(format!("unit4/run{i}/p0"));
    let frozen = prompt.argmax(n);
    assert_eq!(reference_ids(&dir.join("tokens.npy"), &[n])?, tokens);
    assert_eq!(
        reference_ids(&dir.join("argmax.npy"), &[n])?,
        frozen,
        "the rerun must reproduce the frozen winners to qualify its gaps"
    );
    let top = read(&dir.join("top2_scores.npy"), "<f4", 4)?;
    assert_eq!(top.shape, [n, 2]);
    let gaps: Vec<_> = top
        .bytes
        .chunks_exact(8)
        .map(|v| {
            f32::from_le_bytes(v[..4].try_into().unwrap())
                - f32::from_le_bytes(v[4..].try_into().unwrap())
        })
        .collect();
    let mut oracle = AgentOracle {
        routes: prompt.routes(n),
        block_dir: dir.clone(),
        overlap: 0,
        sampled: [[0; 3]; 12],
    };
    let (mut model, _) = load_model(48)?;
    let mut state = model.new_state(n)?;
    let prefix = n - CHUNK;
    let mut decode = None;
    let part_val = model.dev.ctx.alloc_device(CHUNK * 32 * 4)?;
    let part_idx = model.dev.ctx.alloc_device(CHUNK * 32 * 4)?;
    let argmax = model.dev.ctx.alloc_device(CHUNK * 4)?;
    let mut winners = Vec::with_capacity(n);
    let mut tail = Vec::new();
    let mut tail_routes = Vec::new();
    let mut tail_blocks = Vec::new();
    for part in tokens.chunks_exact(CHUNK) {
        let start = state.position;
        if start == prefix {
            decode = Some(fork_state(&model, &state)?);
        }
        let mut routes = Vec::with_capacity(48);
        let x = model.forward_with_routes(&mut state, part, |_, ids| routes.push(ids.to_vec()))?;
        let d = &model.dev;
        for (layer, ids) in routes.iter().enumerate() {
            oracle.observe(d, &state, layer, start, ids)?;
            if state.position == n {
                tail_routes.push(ids[(CHUNK - 8) * 10..].to_vec());
                if let MixerState::Attn {
                    index: Some(idx), ..
                } = &state.mixers[layer]
                {
                    let selected = d.read::<i32>(&idx.selected)?;
                    tail_blocks.push(selected[(CHUNK - 8) * 512..].to_vec());
                }
            }
        }
        let (ids, logits) = chunk_winners(&model, &x, &part_val, &part_idx, &argmax)?;
        winners.extend(ids);
        if state.position == n {
            tail = d.read::<f32>(&logits)?.split_off((CHUNK - 32) * VOCAB);
        }
        if state.position.is_multiple_of(1024) {
            eprintln!("prefilled {} tokens", state.position);
        }
    }
    let (abs, rel, cos) = metrics(&tail, &prompt.logits_tail(n));
    let clear = gaps.iter().filter(|&&g| g > 4.).count();
    let correct = winners.iter().zip(&frozen).filter(|(a, b)| a == b).count();
    let clear_matches = (0..n)
        .filter(|&p| gaps[p] > 4. && winners[p] == frozen[p])
        .count();
    println!(
        "agent/p{i} greedy={correct}/{n} routes={}/{} clear={clear_matches}/{clear} tail_max={abs:.6} tail_rel={rel:.8} tail_cos={cos:.8}",
        oracle.overlap,
        n * 480
    );
    let clear_misses: Vec<_> = (0..n)
        .filter(|&p| gaps[p] > 4. && winners[p] != frozen[p])
        .collect();
    println!("agent/p{i} clear misses (zero-based positions) {clear_misses:?}");
    for (l, counts) in oracle.sampled.iter().enumerate() {
        println!("agent/p{i} layer={} blocks={counts:?}/512", 4 * l + 3);
    }
    assert!(oracle.sampled.iter().flatten().all(|&v| v > 0));
    for p in n - 8..n {
        println!("prefill p{i} pos={p} winner={}", winners[p]);
    }
    let mut decode = decode.unwrap();
    model.forward(&mut decode, &tokens[prefix..n - 8])?;
    let mut eight = fork_state(&model, &decode)?;
    let eight_logits = super::chunk_logits(&mut model, &mut eight, &tokens[n - 8..])?;
    let mut bad_decode = Vec::new();
    for p in n - 8..n {
        let row = p - (n - 8);
        let mut first_route_flip = None;
        let x = model.forward_with_routes(&mut decode, &tokens[p..=p], |layer, ids| {
            let big = &tail_routes[layer][row * 10..][..10];
            if first_route_flip.is_none() && !ids.iter().all(|id| big.contains(id)) {
                first_route_flip = Some(layer);
            }
        })?;
        let scores = model.last_logits(&x, 1)?;
        assert_eq!(
            first_bit_difference(&scores, &eight_logits[row * VOCAB..][..VOCAB]),
            None,
            "eight-token vs single-token state carry at {p}"
        );
        let id = greedy(&scores);
        if id != winners[p] {
            let mut first_block_flip = None;
            for (j, layer) in (3..48).step_by(4).enumerate() {
                let MixerState::Attn {
                    index: Some(idx), ..
                } = &decode.mixers[layer]
                else {
                    unreachable!()
                };
                let selected = model.dev.read::<i32>(&idx.selected)?;
                if selected[..512] != tail_blocks[j][row * 512..][..512] {
                    first_block_flip = Some(layer);
                    break;
                }
            }
            let prefill = &tail[(32 - 8 + row) * VOCAB..][..VOCAB];
            let a = id as usize;
            let b = winners[p] as usize;
            println!(
                "p{i} pos={p} first different expert set {first_route_flip:?}, first different QSA set {first_block_flip:?}"
            );
            println!(
                "p{i} pos={p} logits for IDs {a}, {b}: decode {}, {} prefill {}, {}",
                scores[a], scores[b], prefill[a], prefill[b]
            );
        }
        println!(
            "decode p{i} pos={p} got={id} prefill={} ref={} gap={:.5}",
            winners[p], frozen[p], gaps[p]
        );
        if gaps[p] > 1. && (id != winners[p] || id != frozen[p]) {
            bad_decode.push(p);
        }
    }
    println!("p{i} all eight singleton logit rows match one eight-row call bit for bit");
    drop((state, decode, eight, model, part_val, part_idx, argmax));
    let opts = LoadOptions {
        max_ctx: n, prefill_batch: PREFILL_BATCH,
        vram_gib: Some(parity_vram_gib(14.1)), ram_gib: 22., prewarm_vram: true, prewarm_ram: true,
        ..Default::default()
    };
    let (mut model, _) = super::load_model_with(48, opts)?;
    assert!((0..48).all(|layer| model.moe.pool.can_lease_layer(layer)));
    let part_val = model.dev.ctx.alloc_device(CHUNK * 32 * 4)?;
    let part_idx = model.dev.ctx.alloc_device(CHUNK * 32 * 4)?;
    let argmax = model.dev.ctx.alloc_device(CHUNK * 4)?;
    // Exercise the server's layer-major batches on the same rows as the independent
    // tile-major oracle above. Compare the complete vocabulary, including close ties.
    let mut batched = model.new_state(n)?;
    for part in tokens.chunks(PREFILL_BATCH) {
        let x = model.prefill_batch(&mut batched, part)?;
        if batched.position == n {
            let (_, logits) = chunk_winners(&model, &x, &part_val, &part_idx, &argmax)?;
            let logits = model.dev.read::<f32>(&logits)?;
            assert_eq!(
                first_bit_difference(&tail, &logits[(CHUNK - 32) * VOCAB..]),
                None,
                "agent/p{i}: layer-major final 32 logit rows differ from the tile-major oracle"
            );
            let bytes: Vec<u8> = tail.iter().flat_map(|value| value.to_le_bytes()).collect();
            let hash = m3tis_format::image::sha256_bytes(&bytes);
            let hex: String = hash.iter().map(|byte| format!("{byte:02x}")).collect();
            assert_eq!(hex, STOCK_TAIL_SHA256[i], "agent/p{i} stock 32-row logit tail");
            println!("p{i} all 32 final layer-major logit rows match tile-major and aeb2022 bit for bit");
        }
    }
    assert!(
        bad_decode.is_empty(),
        "decode misses with gap >1: {bad_decode:?}"
    );
    // exllamav3 is not stable to this bar either: with only its MoE batching changed (64-row
    // control, unit4/moe64-p{i}) it clears 99.5% on p0 and p2 only. Gate the engine against that
    // control, separately below and above the dense/sparse switch (docs/qwen4_exp_unit4.md).
    let control = reference_ids(
        &dir.parent()
            .unwrap()
            .parent()
            .unwrap()
            .join(format!("moe64-p{i}/p0/argmax.npy")),
        &[n],
    )?;
    let mut engine_total = 0;
    let mut control_total = 0;
    for (name, range) in [("dense", 0..2051), ("sparse", 2051..n)] {
        let (mut engine_only, mut control_only) = (0usize, 0usize);
        for p in range.filter(|&p| gaps[p] > 4.) {
            let engine_miss = winners[p] != frozen[p];
            let control_miss = control[p] != frozen[p];
            engine_total += engine_miss as usize;
            control_total += control_miss as usize;
            engine_only += (engine_miss && !control_miss) as usize;
            control_only += (control_miss && !engine_miss) as usize;
        }
        let limit = 2. * ((engine_only + control_only) as f64).sqrt() + 2.;
        println!("agent/p{i} {name} clear misses engine-only={engine_only} control-only={control_only} limit={limit:.1}");
        assert!(
            (engine_only as f64) - (control_only as f64) <= limit,
            "{name}: engine-only clear misses {engine_only} exceed control-only {control_only} by more than {limit:.1}"
        );
    }
    println!("agent/p{i} clear misses engine={engine_total} control={control_total}");
    assert!(
        engine_total <= control_total + 10,
        "clear misses {engine_total} vs exllamav3 control {control_total}"
    );
    Ok(())
}

#[test]
#[ignore = "RTX 3090, Flash-Next checkpoint and agent/p0"]
fn unit4_state_carry_exact() -> Result<()> {
    let tokens = Prompt::fixture("agent", 0).tokens();
    let (mut model, _) = load_model(48)?;
    let mut whole = model.new_state(2072)?;
    for part in tokens[..2016].chunks(CHUNK) {
        model.forward(&mut whole, part)?;
    }
    let mut split = fork_state(&model, &whole)?;
    let full = super::chunk_logits(&mut model, &mut whole, &tokens[2016..2064])?;
    let mut parts = super::chunk_logits(&mut model, &mut split, &tokens[2016..2051])?;
    parts.extend(super::chunk_logits(
        &mut model,
        &mut split,
        &tokens[2051..2064],
    )?);
    assert_eq!(
        first_bit_difference(&full, &parts),
        None,
        "split at the dense boundary"
    );
    let tail = super::chunk_logits(&mut model, &mut whole, &tokens[2064..2072])?;
    let mut singles = Vec::new();
    for token in &tokens[2064..2072] {
        singles.extend(super::chunk_logits(
            &mut model,
            &mut split,
            std::slice::from_ref(token),
        )?);
    }
    assert_eq!(
        first_bit_difference(&tail, &singles),
        None,
        "sparse one-token steps"
    );
    // Reorder the first 2,064 rows by layer. The last 16 rows cross the sparse threshold.
    let mut batched = model.new_state(2072)?;
    let last = model.prefill_batch(&mut batched, &tokens[..2064])?;
    let mixed = model.dev.mix(&last, &model.final_site, 16)?.0;
    for row in 0..16 {
        let logits = model.logits_row(&mixed, row)?;
        assert_eq!(
            first_bit_difference(&logits, &full[(32 + row) * VOCAB..][..VOCAB]),
            None,
            "layer-major prefill row {}", 2048 + row
        );
    }
    let continued = super::chunk_logits(&mut model, &mut batched, &tokens[2064..2072])?;
    assert_eq!(first_bit_difference(&continued, &tail), None, "layer-major state carry");
    println!("bit-exact logits for 48 rows split at 2051 and 8 sparse decode steps");
    Ok(())
}

#[test]
#[ignore = "RTX 3090, Flash-Next checkpoint and agent/p0"]
fn unit4_state_carry_exact_wide() -> Result<()> {
    let tokens = Prompt::fixture("agent", 0).tokens();
    let opts = LoadOptions {
        max_ctx: 1024,
        prefill_batch: PREFILL_BATCH,
        vram_gib: Some(3.5),
        ram_gib: 3.5,
        ..Default::default()
    };
    let (mut model, _) = super::load_model_with(48, opts)?;
    assert!(model.dev.ds.max_rows >= 256);
    assert!((0..48).all(|i| model.moe.pool.can_lease_layer(i)));
    for rows in [256, 455, 520] {
        let mut tiled = model.new_state(1024)?;
        let mut wide = model.new_state(1024)?;
        let hidden = model.prefill_batch(&mut wide, &tokens[..rows])?;
        let mut expected = Vec::new();
        for part in tokens[..rows].chunks(CHUNK) {
            let x = model.forward(&mut tiled, part)?;
            if tiled.position == rows { expected = model.dev.read::<f32>(&x)?; }
        }
        let actual = model.dev.read::<f32>(&hidden)?;
        assert_eq!(first_bit_difference(&actual, &expected), None, "wide prefill tail at {rows}");
        let tail = &tokens[rows..rows + 8];
        let a = super::chunk_logits(&mut model, &mut wide, tail)?;
        let b = super::chunk_logits(&mut model, &mut tiled, tail)?;
        assert_eq!(first_bit_difference(&a, &b), None, "wide state carry at {rows}");
    }
    Ok(())
}

#[test]
#[ignore = "requires single-prompt --qsa-replay dump and Flash-Next checkpoint"]
fn unit4_isolated_attention() -> Result<()> {
    let dir = PathBuf::from(
        std::env::var_os("M3TIS_QWEN4_REPLAY")
            .ok_or("set M3TIS_QWEN4_REPLAY to the supplemental p0 directory")?,
    );
    let (model, _) = load_model(48)?;
    let n = 6144;
    let mut state = model.new_state(n)?;
    for layer in (3..48).step_by(4) {
        let module = layer + 3;
        let inputs = read(&dir.join(format!("attn_in_m{module:03}.npy")), "<f2", 2)?;
        assert_eq!(inputs.shape, [n, D]);
        let outputs = read(&dir.join(format!("attn_out_m{module:03}.npy")), "<f4", 4)?;
        assert_eq!(outputs.shape, [SAMPLES.len(), D]);
        for (chunk, bytes) in inputs.bytes.chunks_exact(CHUNK * D * 2).enumerate() {
            let x: Vec<_> = bytes
                .chunks_exact(2)
                .map(|b| {
                    m3tis_format::exl3_ref::f16_to_f32(u16::from_le_bytes(b.try_into().unwrap()))
                })
                .collect();
            let x = model.dev.upload(&x)?;
            let start = chunk * CHUNK;
            let y = model.dev.mixer(
                &x,
                &model.layers[layer].mixer,
                &mut state.mixers[layer],
                CHUNK,
                start,
                None,
            )?;
            for (j, pos) in SAMPLES.into_iter().enumerate() {
                if !(start..start + CHUNK).contains(&pos) {
                    continue;
                }
                let wanted: Vec<_> = outputs.bytes[j * D * 4..][..D * 4]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                let actual = model.dev.read::<f32>(&y)?;
                let (_, rel, cos) = metrics(&actual[(pos - start) * D..][..D], &wanted);
                let MixerState::Attn {
                    index: Some(idx), ..
                } = &state.mixers[layer]
                else {
                    unreachable!()
                };
                let ids = model.dev.read::<i32>(&idx.selected)?;
                let selection = &ids[(pos - start) * 512..][..512];
                let reference =
                    reference_ids(&dir.join(format!("blocks_m{module:03}_p{pos}.npy")), &[512])?;
                let overlap = reference
                    .iter()
                    .filter(|id| selection.binary_search(id).is_ok())
                    .count();
                println!(
                    "isolated layer={layer} pos={pos} blocks={overlap}/512 rel={rel:.8} cos={cos:.8}"
                );
                assert!(
                    overlap >= 510,
                    "isolated layer {layer} position {pos} selected {overlap}/512"
                );
                assert!(
                    cos > 0.99 && rel < 0.1,
                    "frozen-input attention layer {layer} position {pos}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the Flash-Next checkpoint, expert pack, and tier-plan pools"]
fn unit5_prefill_writeback_payload() -> Result<()> {
    use std::os::unix::fs::FileExt;

    let opts = LoadOptions {
        max_ctx: 2048,
        prefill_batch: PREFILL_BATCH,
        vram_gib: Some(14.1),
        ram_gib: 22.,
        prewarm_vram: true,
        prewarm_ram: true,
        ..Default::default()
    };
    let (mut model, _) = super::load_model_with(48, opts)?;
    let tokens = Prompt::fixture("agent", 0).tokens();
    let pool = &model.moe.pool;
    let device_only: Vec<_> = (0..pool.catalog.entries.len())
        .filter(|&key| pool.vram_cache.peek(key).is_some() && pool.ram_cache.peek(key).is_none())
        .collect();
    // Reopen the same inode without O_DIRECT so the reference reader can use ordinary slices.
    let pack = std::fs::File::open(format!("/proc/self/fd/{}", pool.pack_fd()))?;
    let mut state = model.new_state(2048)?;
    let _ = model.prefill_batch(&mut state, &tokens[..2048])?;
    model.dev.s.synchronize()?;
    let pool = &model.moe.pool;
    pool.copy_stream.synchronize()?;
    assert!(pool.layer_writeback_bytes > 0);
    let mut reference = Vec::new();
    let mut checked = [0usize; 2];
    for key in device_only {
        let Some((pointers, _)) = pool.ram_expert_ptrs(key) else { continue };
        let entry = &pool.catalog.entries[key];
        for (component, pointer) in entry.components.iter().zip(pointers) {
            reference.resize(component.len, 0);
            pack.read_exact_at(&mut reference, component.offset)?;
            // Every DMA above is fenced and the pool stays immutably borrowed.
            let bytes = unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), component.len) };
            assert!(bytes == reference, "incorrect host trellis for expert {key}");
        }
        checked[usize::from(entry.components[0].k2 == 6)] += 1;
    }
    assert!(checked.iter().all(|&n| n > 16), "expected ring reuse at both packed widths: {checked:?}");
    println!("compared all three trellises for {checked:?} formerly device-only experts against the pack");
    Ok(())
}

// The default INT8 sites with tensor-core HC and sparse-attention prefill, teacher forced
// on agent/p0 against `qwen4_kl dump` of the exact build. Unit tests otherwise run FP16 and
// never reach these kernels. Over the reference's 2,048 prefill rows the INT8 build scores
// top-1 0.89-0.90 and mean KL 0.11-0.13; the bounds take the INT8 agent floor (0.87) and a
// KL a broken kernel cannot meet.
#[test]
#[ignore = "RTX 3090, Flash-Next checkpoint, agent/p0 and QWEN4_KL_REF=<qwen4_kl dump dir>; run alone"]
fn unit5_int8_tc_prefill_reference() -> Result<()> {
    // SAFETY: run as the only test (`--ignored --exact`); nothing else reads the environment yet.
    unsafe { std::env::set_var("M3TIS_QWEN4_EXACT", "0") };
    assert!(hc_int8() && hc_tc() && attn_tc(), "tensor-core prefill paths are off");
    let dir = PathBuf::from(std::env::var_os("QWEN4_KL_REF").ok_or("set QWEN4_KL_REF to a qwen4_kl dump")?);
    let bytes = std::fs::read(dir.join("p0.bin"))?;
    let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    let n = word(0) as usize;
    let tokens: Vec<i32> = (1..=n).map(|i| word(i) as i32).collect();
    assert_eq!(tokens, Prompt::fixture("agent", 0).tokens()[..n], "reference prompt");
    // Each record: position, decode flag, then 128 (token, log-probability) pairs.
    const TOP: usize = 128;
    let record = |r: usize| n + 2 + r * (2 + 2 * TOP);
    let prefill: Vec<usize> = (0..word(n + 1) as usize).filter(|&r| word(record(r) + 1) == 0).collect();
    let split = prefill.iter().map(|&r| word(record(r)) as usize).max().unwrap() + 1;
    let opts = LoadOptions {
        vram_gib: Some(11.),
        ram_gib: 22.,
        max_ctx: 8192,
        max_chunk_rows: 256,
        prefill_batch: PREFILL_BATCH,
        prewarm_vram: true,
        prewarm_ram: true,
        ..Default::default()
    };
    let (mut model, _) = super::load_model_with(48, opts)?;
    let mut state = model.new_state(8192)?;
    let tiles = model.prefill_streams(&mut state, &tokens[..split])?;
    let mut by_pos = std::collections::HashMap::new();
    for &r in &prefill {
        by_pos.insert(word(record(r)) as usize, record(r) + 2);
    }
    let (mut agree, mut kl_sum, mut start) = (0usize, 0f64, 0usize);
    for x in &tiles {
        let rows = x.len() / (HD * 4);
        let (mixed, _) = model.dev.mix(x, &model.final_site, rows)?;
        for row in 0..rows {
            let Some(&top) = by_pos.get(&(start + row)) else { continue };
            let scores = model.device_logits_row(&mixed, row)?;
            let logits = model.dev.read::<f32>(&scores)?;
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = max + logits.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
            let (mut kl, mut mass_p, mut mass_q) = (0f64, 0f64, 0f64);
            for k in 0..TOP {
                let (id, lp) = (word(top + 2 * k) as usize, f32::from_bits(word(top + 2 * k + 1)) as f64);
                let lq = logits[id] as f64 - lse;
                kl += lp.exp() * (lp - lq);
                mass_p += lp.exp();
                mass_q += lq.exp();
            }
            // The tail beyond the reference's top 128 is one lumped outcome, as in qwen4_kl.
            let (tail_p, tail_q) = ((1. - mass_p).max(0.), (1. - mass_q).max(1e-300));
            if tail_p > 0. { kl += tail_p * (tail_p.ln() - tail_q.ln()); }
            kl_sum += kl.max(0.);
            agree += usize::from(greedy(&logits) as u32 == word(top));
        }
        start += rows;
    }
    let (top1, mean_kl) = (agree as f64 / prefill.len() as f64, kl_sum / prefill.len() as f64);
    println!("INT8 tensor-core prefill on agent/p0: {} rows, top-1 {top1:.4}, mean KL {mean_kl:.4}", prefill.len());
    assert!(top1 >= 0.87 && mean_kl <= 0.15, "top-1 {top1:.4} mean KL {mean_kl:.4}");
    Ok(())
}
