mod long;
use m3tis_format::exl3_ref::f16_to_f32;
use std::{
    fs,
    path::{Path, PathBuf},
};

const D: usize = 2560;
const HD: usize = 4 * D;

struct Array {
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

// NumPy v1, little-endian C-order numeric arrays emitted by qwen4_exp_reference.py.
fn read(path: &Path, dtype: &str, width: usize) -> Result<Array, String> {
    let err = || format!("invalid {dtype} NumPy array: {}", path.display());
    let file = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if file.get(..8) != Some(b"\x93NUMPY\x01\x00") {
        return Err(err());
    }
    let n = file.get(8..10).ok_or_else(err)?;
    let start = 10 + u16::from_le_bytes([n[0], n[1]]) as usize;
    let header = std::str::from_utf8(file.get(10..start).ok_or_else(err)?).map_err(|_| err())?;
    if !header.contains(&format!("'descr': '{dtype}'"))
        || !header.contains("'fortran_order': False")
    {
        return Err(err());
    }
    let dims = header
        .split_once("'shape': (")
        .and_then(|(_, s)| s.split_once(')'))
        .ok_or_else(err)?
        .0;
    let shape: Vec<usize> = dims
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|_| err())?;
    if shape.iter().try_fold(width, |a, &b| a.checked_mul(b)) != Some(file.len() - start) {
        return Err(err());
    }
    Ok(Array {
        shape,
        bytes: file[start..].to_vec(),
    })
}

pub(super) struct Prompt(pub PathBuf);
impl Prompt {
    pub fn smoke(idx: usize) -> Self {
        Self::fixture("smoke2", idx)
    }
    pub fn tokens(&self) -> Vec<i32> {
        let a = read(&self.0.join("tokens.npy"), "<i4", 4).unwrap();
        assert_eq!(a.shape.len(), 1);
        a.bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    pub fn module(&self, idx: usize, rows: usize) -> Vec<f32> {
        let a = read(&self.0.join(format!("m{idx:03}.npy")), "<f2", 2).unwrap();
        if idx == 0 || idx == 51 {
            assert_eq!(a.shape, [1, rows, 2560]);
        } else {
            assert_eq!(a.shape, [1, rows, 4, 2560]);
        }
        a.bytes
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    }
    pub fn routes(&self, rows: usize) -> Vec<i16> {
        let a = read(&self.0.join("experts.npy"), "<i2", 2).unwrap();
        assert_eq!(a.shape, [48, rows, 10]);
        a.bytes
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect()
    }
}

pub(super) fn metrics(actual: &[f32], expected: &[f32]) -> (f64, f64, f64) {
    assert_eq!(actual.len(), expected.len());
    let (mut peak, mut diff, mut norm, mut norm_ref, mut dot) = (0f64, 0., 0., 0., 0.);
    for (&a, &b) in actual.iter().zip(expected) {
        let (a, b) = (a as f64, b as f64);
        assert!(a.is_finite() && b.is_finite());
        peak = peak.max((a - b).abs());
        diff += (a - b).powi(2);
        norm += a * a;
        norm_ref += b * b;
        dot += a * b;
    }
    (
        peak,
        (diff / norm_ref).sqrt(),
        dot / (norm * norm_ref).sqrt(),
    )
}

#[test]
#[ignore = "requires local smoke2 activation dumps"]
fn smoke2_reference_layout() {
    for i in 0..3 {
        let p = Prompt::smoke(i);
        let rows = p.tokens().len();
        let emb = p.module(0, rows);
        let expanded: Vec<_> = emb
            .chunks_exact(2560)
            .flat_map(|row| row.iter().copied().cycle().take(4 * 2560))
            .collect();
        let (peak, rel, cos) = metrics(&expanded, &p.module(1, rows));
        assert!(peak == 0. && rel == 0. && (cos - 1.).abs() < 1e-12);
        for m in 2..=6 {
            assert!(p.module(m, rows).iter().all(|v| v.is_finite()));
        }
        assert!(p.routes(rows).iter().all(|v| (0..512).contains(v)));
    }
}

#[test]
#[ignore = "requires RTX 3090, Flash-Next checkpoint, PK3 pack and smoke2"]
fn smoke2_trunk() -> super::Result<()> {
    use super::*;
    let (mut model, opts) = load_model(4)?;
    for i in 0..3 {
        let p = Prompt::smoke(i);
        let tokens = p.tokens();
        let r = tokens.len();
        let ref_routes = p.routes(r);
        let mut st = model.new_state(r)?;
        for module in 0..=6 {
            let mut routes = None;
            let result = if module == 0 {
                model.embedding(&tokens)?
            } else {
                let input = model.dev.upload(&p.module(module - 1, r))?;
                match module {
                    1 => model.expand(&input, r)?,
                    3 => {
                        model.apply_ple(&input, &tokens, &mut st)?;
                        input
                    }
                    _ => {
                        let layer = if module == 2 { 0 } else { module - 3 };
                        let picked = model.block(&input, &mut st, layer, 0, r, 0)?;
                        let reference = &ref_routes[layer * r * 10..(layer + 1) * r * 10];
                        let overlap = route_overlap(&picked, reference);
                        assert!(
                            overlap * 100 >= r * 10 * 99,
                            "p{i} layer {layer} routing {overlap}"
                        );
                        routes = Some(overlap);
                        input
                    }
                }
            };
            let (abs, rel, cos) = metrics(&model.dev.read::<f32>(&result)?, &p.module(module, r));
            println!(
                "p{i} m{module} max={abs:.8} rel={rel:.8} cos={cos:.8} routes={routes:?}/{}",
                r * 10
            );
            assert!(cos > 0.99998 && rel < 0.006);
        }
        let mut state = model.new_state(r)?;
        let full = model.forward(&mut state, &tokens)?;
        let got = model.dev.read::<f32>(&full)?;
        let (_, rel, cos) = metrics(&got, &p.module(6, r));
        println!("p{i} trunk end-to-end rel={rel:.8} cos={cos:.8}");
        assert!(rel < 0.03);
        let mut state = model.new_state(r)?;
        model.forward(&mut state, &tokens[..r - 1])?;
        let last = model.forward(&mut state, &tokens[r - 1..])?;
        let (_, rel, cos) = metrics(&model.dev.read::<f32>(&last)?, &got[(r - 1) * HD..]);
        println!("p{i} decode vs prefill rel={rel:.8} cos={cos:.8}");
        assert!(rel < 0.015);
        let streams = model.dev.upload(&p.module(50, r))?;
        let (mixed, _) = model.dev.mix(&streams, &model.final_site, r)?;
        let (peak, rel, cos) = metrics(&model.dev.read::<f32>(&mixed)?, &p.module(51, r));
        println!("p{i} final mixer max={peak:.8} rel={rel:.8} cos={cos:.8}");
        assert!(rel < 0.005);
        let head_in = model.dev.upload(&p.module(51, r))?;
        let logits = model.dev.exl(
            head_in.ptr(),
            InputDType::F32,
            &model.head,
            r,
            InputDType::F32,
        )?;
        let actual = model.dev.read::<f32>(&logits)?;
        let tail = read(&p.0.join("logits_tail.npy"), "<f4", 4).unwrap();
        assert_eq!(tail.shape, [r.min(32), VOCAB]);
        let expected: Vec<_> = tail
            .bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let (peak, rel, cos) = metrics(&actual[actual.len() - expected.len()..], &expected);
        let ids = read(&p.0.join("argmax.npy"), "<i4", 4).unwrap();
        assert_eq!(ids.shape, [r]);
        let mut correct = 0;
        for (index, (v, bytes)) in actual
            .chunks_exact(VOCAB)
            .zip(ids.bytes.chunks_exact(4))
            .enumerate()
        {
            let predicted = crate::qwen35_moe::sample_next_token(v, 0., 1., &mut 1);
            let reference = i32::from_le_bytes(bytes.try_into().unwrap());
            correct += usize::from(predicted == reference);
            if index + 1 == r {
                assert_eq!(predicted, reference);
            }
        }
        println!(
            "p{i} isolated head tail max={peak:.8} rel={rel:.8} cos={cos:.8} argmax={correct}/{r}"
        );
        assert!(rel < 0.015);
        assert_eq!(correct, r);
    }
    // Independent exllamav3 compute_ngram_ids plus buffered reads for these ids.
    // Five rows straddle a 4 KiB boundary; EOS resets the next token's history.
    let mut history = [248044; 2];
    let probe = [89, 123, 248044, 89, 123, 89, 123, 789, 456];
    let bytes = model.store.gather(&probe, &mut history)?;
    let digest = bytes.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    assert_eq!(digest, 0x11e7bd1997243098);
    let mut history = [248044; 2];
    let mut split = Vec::new();
    for part in probe.chunks(3) {
        split.extend(model.store.gather(part, &mut history)?);
    }
    assert_eq!(split, bytes);

    // Exercise streaming/cancellation on the four real blocks available in this build.
    let mut engine = Qwen4ExpEngine::from_model(model, &opts, Instant::now())?;
    let tokens = Prompt::smoke(0).tokens();
    let req = GenerateRequest {
        prompt_tokens: &tokens,
        vision_spans: &[],
        max_tokens: 2,
        max_drafts: 0,
        conf_threshold: 0.,
        temperature: 0.,
        top_p: 1.,
        min_p: 0.,
        seed: 42,
        fwd_opts: Default::default(),
    };
    let mut emitted = Vec::new();
    let result = engine.generate_stream(&req, &mut |id| {
        emitted.push(id);
        true
    })?;
    assert_eq!(result.generated_tokens, emitted);
    assert_eq!(emitted.len(), 2);
    assert_eq!(result.decode_steps, 1);
    let cancelled = engine.generate_stream(&req, &mut |_| false)?;
    assert_eq!(cancelled.generated_tokens, emitted[..1]);
    assert_eq!(cancelled.finish_reason, "stop");
    Ok(())
}

fn load_model(depth: usize) -> super::Result<(super::Qwen4ExpModel, super::LoadOptions)> {
    use super::*;
    let opts = LoadOptions {
        vram_gib: Some(1.8),
        ram_gib: 2.,
        ..Default::default()
    };
    load_model_with(depth, opts)
}

pub(super) fn load_model_with(depth: usize, opts: super::LoadOptions) -> super::Result<(super::Qwen4ExpModel, super::LoadOptions)> {
    use super::*;
    let dir = PathBuf::from(std::env::var_os("M3TIS_QWEN4_DIR").unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").unwrap())
            .join("models/Qwen3.8-Flash-Next-exl3-2.68bpw")
            .into_os_string()
    }));
    let ctx = CudaContext::new(0)?;
    let (model, _, _, _) = Qwen4ExpModel::load(&ctx, &dir, &dir.join("experts.m3tis"), &opts, Some(depth))?;
    Ok((model, opts))
}

fn route_overlap(picked: &[i32], expected: &[i16]) -> usize {
    assert_eq!(picked.len(), expected.len());
    assert_eq!(picked.len() % 10, 0);
    picked
        .chunks_exact(10)
        .zip(expected.chunks_exact(10))
        .map(|(a, b)| {
            for j in 0..10 {
                assert!((0..512).contains(&a[j]) && !a[..j].contains(&a[j]));
                assert!((0..512).contains(&b[j]) && !b[..j].contains(&b[j]));
            }
            a.iter().filter(|&&id| b.contains(&(id as i16))).count()
        })
        .sum()
}

fn head_rows(
    model: &super::Qwen4ExpModel,
    mixed: &super::DeviceBuf,
    rows: usize,
) -> super::Result<Vec<f32>> {
    let d = &model.dev;
    d.read(&*d.exl(
        mixed.ptr(),
        super::InputDType::F32,
        &model.head,
        rows,
        super::InputDType::F32,
    )?)
}

impl Prompt {
    // Optional full head or top-two dumps live outside the frozen reference tree. The small
    // top-two files are committed under testdata/; M3TIS_QWEN4_EXTRA points at larger local dumps.
    fn extra(&self, name: &str) -> PathBuf {
        let suite = self.0.parent().unwrap().file_name().unwrap();
        let prompt = self.0.file_name().unwrap();
        if let Some(root) = std::env::var_os("M3TIS_QWEN4_EXTRA") {
            let path = PathBuf::from(root).join(suite).join(prompt).join(name);
            if path.is_file() {
                return path;
            }
        }
        let committed = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("testdata/qwen4_exp")
            .join(suite)
            .join(prompt)
            .join(name);
        if committed.is_file() {
            committed
        } else {
            self.0.join(name)
        }
    }
    fn logits_tail(&self, rows: usize) -> Vec<f32> {
        let a = read(&self.0.join("logits_tail.npy"), "<f4", 4).unwrap();
        assert_eq!(a.shape, [rows.min(32), super::VOCAB]);
        a.bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    fn argmax(&self, rows: usize) -> Vec<i32> {
        let a = read(&self.0.join("argmax.npy"), "<i4", 4).unwrap();
        assert_eq!(a.shape, [rows]);
        a.bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
}

fn greedy(scores: &[f32]) -> i32 {
    crate::qwen35_moe::sample_next_token(scores, 0., 1., &mut 1)
}

#[test]
#[ignore = "requires RTX 3090, Flash-Next checkpoint, PK3 pack and smoke2"]
fn smoke2_all_modules() -> super::Result<()> {
    use super::*;
    let (mut model, _) = load_model(48)?;
    let mut failures = Vec::new();
    for i in 0..3 {
        let p = Prompt::smoke(i);
        let tokens = p.tokens();
        let r = tokens.len();
        let routes = p.routes(r);
        let mut st = model.new_state(r)?;
        for module in 0..=52 {
            let mut overlap = None;
            let actual = if module == 0 {
                model.dev.read(&model.embedding(&tokens)?)?
            } else {
                let x = model.dev.upload(&p.module(module - 1, r))?;
                match module {
                    1 => model.dev.read(&model.expand(&x, r)?)?,
                    3 => {
                        model.apply_ple(&x, &tokens, &mut st)?;
                        model.dev.read(&x)?
                    }
                    51 => model
                        .dev
                        .read(&model.dev.mix(&x, &model.final_site, r)?.0)?,
                    52 => head_rows(&model, &x, r)?,
                    _ => {
                        let layer = if module == 2 { 0 } else { module - 3 };
                        let picked = model.block(&x, &mut st, layer, 0, r, 0)?;
                        overlap = Some(route_overlap(
                            &picked,
                            &routes[layer * r * 10..(layer + 1) * r * 10],
                        ));
                        model.dev.read(&x)?
                    }
                }
            };
            let expected = if module == 52 {
                assert_eq!(
                    actual.chunks_exact(VOCAB).map(greedy).collect::<Vec<_>>(),
                    p.argmax(r)
                );
                let full = p.extra("m052.npy");
                if full.is_file() {
                    let a = read(&full, "<f4", 4)?;
                    assert_eq!(a.shape, [r, VOCAB]);
                    a.bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect()
                } else {
                    p.logits_tail(r)
                }
            } else {
                p.module(module, r)
            };
            let (abs, rel, cos) = metrics(&actual[actual.len() - expected.len()..], &expected);
            println!(
                "module p{i} m{module} max={abs:.8} rel={rel:.8} cos={cos:.8} overlap={overlap:?}/{}",
                r * 10
            );
            if rel > 0.01 || overlap.is_some_and(|n| n * 100 < r * 10 * 99) {
                failures.push((i, module, rel, overlap));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
    Ok(())
}

impl Prompt {
    fn fixture(suite: &str, index: usize) -> Self {
        Self(
            PathBuf::from(std::env::var_os("HOME").unwrap())
                .join(format!(".cache/m3tis/reference/qwen4_exp/{suite}/p{index}")),
        )
    }
}

fn top_two(logits: &[f32]) -> (usize, usize) {
    let (mut best, mut second) = (0, 1);
    if logits[1] > logits[0] {
        (best, second) = (1, 0);
    }
    for i in 2..logits.len() {
        if logits[i] > logits[best] {
            (best, second) = (i, best);
        } else if logits[i] > logits[second] {
            second = i;
        }
    }
    (best, second)
}

fn prefill_logits(
    model: &mut super::Qwen4ExpModel,
    tokens: &[i32],
    chunk: usize,
    routes: &[i16],
) -> super::Result<(Vec<f32>, [usize; 48])> {
    use super::*;
    let mut st = model.new_state(tokens.len())?;
    let mut logits = Vec::with_capacity(tokens.len() * VOCAB);
    let mut overlap = [0; 48];
    for part in tokens.chunks(chunk) {
        let start = st.position;
        let x = model.forward_with_routes(&mut st, part, |layer, ids| {
            let offset = (layer * tokens.len() + start) * 10;
            overlap[layer] += route_overlap(ids, &routes[offset..offset + ids.len()]);
        })?;
        let (mixed, _) = model.dev.mix(&x, &model.final_site, part.len())?;
        for row in 0..part.len() {
            logits.extend(model.logits_row(&mixed, row)?);
        }
    }
    Ok((logits, overlap))
}

#[test]
#[ignore = "requires RTX 3090, Flash-Next checkpoint, PK3 pack, smoke2 and assist"]
fn unit3_chained_prefill() -> super::Result<()> {
    use super::*;
    let (model, opts) = load_model(48)?;
    let mut engine = Qwen4ExpEngine::from_model(model, &opts, Instant::now())?;
    let mut positions = 0;
    let mut matches = 0;
    let mut expert_matches = 0;
    for suite in ["smoke2", "assist"] {
        for i in 0..3 {
            let p = Prompt::fixture(suite, i);
            let tokens = p.tokens();
            let r = tokens.len();
            let (actual, per_layer) =
                prefill_logits(&mut engine.model, &tokens, engine.chunk.min(CHUNK), &p.routes(r))?;
            let overlap: usize = per_layer.iter().sum();
            println!("chained routes {suite}/p{i} per_layer={per_layer:?}");
            let expected = p.logits_tail(r);
            let tail_start = r - r.min(32);
            let (abs, rel, cos) = metrics(&actual[tail_start * VOCAB..], &expected);
            let mut correct = 0;
            for (pos, (scores, reference)) in
                actual.chunks_exact(VOCAB).zip(p.argmax(r)).enumerate()
            {
                let id = greedy(scores);
                if id == reference {
                    correct += 1;
                } else {
                    let margin = if pos >= tail_start {
                        let j = pos - tail_start;
                        let row = &expected[j * VOCAB..(j + 1) * VOCAB];
                        let (first, second) = top_two(row);
                        Some((row[first] - row[second], row[first] - row[id as usize]))
                    } else if p.extra("top2_ids.npy").is_file() {
                        let scores = read(&p.extra("top2_scores.npy"), "<f4", 4)?;
                        let candidates = read(&p.extra("top2_ids.npy"), "<i4", 4)?;
                        assert_eq!(scores.shape, [r, 2]);
                        assert_eq!(candidates.shape, [r, 2]);
                        let offset = pos * 8;
                        let pair: Vec<_> = scores.bytes[offset..offset + 8]
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                            .collect();
                        let ids: Vec<_> = candidates.bytes[offset..offset + 8]
                            .chunks_exact(4)
                            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                            .collect();
                        assert!(
                            ids.contains(&reference) && ids.contains(&id),
                            "outside reference top two {ids:?}"
                        );
                        Some((pair[0] - pair[1], pair[0] - pair[1]))
                    } else {
                        None
                    };
                    println!(
                        "miss {suite}/p{i} pos={pos} got={id} ref={reference} margin_regret={margin:?}"
                    );
                    {
                        let (gap, regret) = margin.expect("generate --top2 and set M3TIS_QWEN4_EXTRA to check a miss outside the frozen tail");
                        assert!(
                            regret <= gap && gap <= 0.2,
                            "mismatch outside a close top two at {suite}/p{i}:{pos}"
                        );
                    }
                }
            }
            println!(
                "prefill {suite}/p{i} argmax={correct}/{r} routes={overlap}/{} max={abs:.8} rel={rel:.8} cos={cos:.8}",
                r * 480
            );
            assert!(cos > 0.995 && rel < 0.1);
            matches += correct;
            expert_matches += overlap;
            positions += r;
        }
    }
    assert!(
        matches * 100 >= positions * 98,
        "greedy {matches}/{positions}"
    );
    assert!(
        expert_matches * 100 >= positions * 480 * 99,
        "routes {expert_matches}/{}",
        positions * 480
    );
    Ok(())
}

#[test]
#[ignore = "requires RTX 3090, Flash-Next checkpoint, PK3 pack, smoke2 and assist"]
fn unit3_decode_tail() -> super::Result<()> {
    use super::*;
    let (model, opts) = load_model(48)?;
    let mut engine = Qwen4ExpEngine::from_model(model, &opts, Instant::now())?;
    for suite in ["smoke2", "assist"] {
        for i in 0..3 {
            let p = Prompt::fixture(suite, i);
            let tokens = p.tokens();
            let r = tokens.len();
            let (prefill, _) =
                prefill_logits(&mut engine.model, &tokens, engine.chunk.min(CHUNK), &p.routes(r))?;
            let expected = p.logits_tail(r);
            let ids = p.argmax(r);
            engine.reset()?;
            let end = r - 8;
            for part in tokens[..end].chunks(engine.chunk.min(CHUNK)) {
                engine.model.forward(&mut engine.state, part)?;
            }
            for pos in end..r {
                let x = engine
                    .model
                    .forward(&mut engine.state, &tokens[pos..=pos])?;
                let actual = engine.model.last_logits(&x, 1)?;
                let all = &prefill[pos * VOCAB..(pos + 1) * VOCAB];
                let offset = (pos + r.min(32) - r) * VOCAB;
                let reference = &expected[offset..offset + VOCAB];
                let (abs, rel, cos) = metrics(&actual, all);
                let (ref_abs, ref_rel, ref_cos) = metrics(&actual, reference);
                let id = greedy(&actual);
                let pre = greedy(all);
                println!(
                    "decode {suite}/p{i} pos={pos} got={id} pre={pre} ref={} max={abs:.8} rel={rel:.8} cos={cos:.8} refmax={ref_abs:.8} refrel={ref_rel:.8} refcos={ref_cos:.8}",
                    ids[pos]
                );
                assert!(cos > 0.99 && ref_cos > 0.99);
                assert_eq!(
                    id, pre,
                    "decode changed prefill choice at {suite}/p{i}:{pos}"
                );
                assert_eq!(
                    id, ids[pos],
                    "decode disagreed with reference at {suite}/p{i}:{pos}"
                );
            }
        }
    }
    Ok(())
}

fn chunk_logits(
    model: &mut super::Qwen4ExpModel,
    st: &mut super::Qwen4ExpState,
    part: &[i32],
) -> super::Result<Vec<f32>> {
    let x = model.forward(st, part)?;
    let (mixed, _) = model.dev.mix(&x, &model.final_site, part.len())?;
    let mut out = Vec::with_capacity(part.len() * super::VOCAB);
    for row in 0..part.len() {
        out.extend(model.logits_row(&mixed, row)?);
    }
    Ok(out)
}

fn first_bit_difference(a: &[f32], b: &[f32]) -> Option<usize> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits())
}

// State carried across a chunk boundary must not change a single bit: splitting a >8-row prefill
// into two >8-row chunks, or replacing an 8-row chunk by eight 1-token decode steps, runs the same
// kernels on the same rows. Catches KV position, PLE conv, n-gram history and GDN state slips that
// the cosine bars in unit3_decode_tail can absorb.
#[test]
#[ignore = "requires RTX 3090, Flash-Next checkpoint, PK3 pack, smoke2 and assist"]
fn unit3_state_carry_exact() -> super::Result<()> {
    let (mut model, _) = load_model(48)?;
    for (suite, i) in [("smoke2", 2), ("assist", 0)] {
        let tokens = Prompt::fixture(suite, i).tokens();
        let r = tokens.len();
        let end = r - 8;
        let mid = end / 2;
        assert!(mid > 8 && end - mid > 8 && end <= 64, "{suite}/p{i}: need two >8-row chunks");

        let mut st = model.new_state(r)?;
        let whole = chunk_logits(&mut model, &mut st, &tokens[..end])?;
        let tail = chunk_logits(&mut model, &mut st, &tokens[end..])?;

        let mut st = model.new_state(r)?;
        let mut split = chunk_logits(&mut model, &mut st, &tokens[..mid])?;
        split.extend(chunk_logits(&mut model, &mut st, &tokens[mid..end])?);
        let mut steps = Vec::with_capacity(8 * super::VOCAB);
        for pos in end..r {
            steps.extend(chunk_logits(&mut model, &mut st, &tokens[pos..=pos])?);
        }

        let row = |at: Option<usize>| at.map(|j| j / super::VOCAB);
        assert_eq!(
            row(first_bit_difference(&whole, &split)),
            None,
            "{suite}/p{i}: two-chunk prefill differs from one chunk (row)"
        );
        assert_eq!(
            row(first_bit_difference(&tail, &steps)),
            None,
            "{suite}/p{i}: 1-token decode differs from an 8-row chunk (row after {end})"
        );
        println!("state carry {suite}/p{i}: bit-exact over {end} prefill rows and 8 decode steps");
    }
    Ok(())
}

// SHA-256 of the complete little-endian FP32 sampler input on sm_86 at aeb2022.
// The long case crosses the dense-to-sparse boundary. Each row after the first
// is the result of feeding the previous greedy choice back to the model.
#[test]
#[ignore = "requires RTX 3090 and the Flash-Next checkpoint and pack"]
fn unit5_frozen_logits() -> super::Result<()> {
    check_frozen_logits(1.8, 2., false)
}

#[test]
#[ignore = "requires RTX 3090, the Flash-Next checkpoint and the tier-plan pools"]
fn unit5_tier_frozen_logits() -> super::Result<()> {
    check_frozen_logits(14.1, 22., true)
}

fn check_frozen_logits(vram_gib: f64, ram_gib: f64, prewarm: bool) -> super::Result<()> {
    use super::*;
    let opts = LoadOptions {
        vram_gib: Some(vram_gib), ram_gib, prewarm_vram: prewarm, prewarm_ram: prewarm,
        max_ctx: 8192, prefill_batch: PREFILL_BATCH, ..Default::default()
    };
    let (model, opts) = load_model_with(48, opts)?;
    let mut engine = Qwen4ExpEngine::from_model(model, &opts, Instant::now())?;
    for (suite, rows, expected) in [
        ("smoke2", 28, [
            "e7c926096c40fa8ea0a36ff3a82d507324de8534dc8c9878a61b97d405ba73d9",
            "b19c8839f90a5ba2d7bbf857f8fed34225f8ac0eebd588fc43f4728811d18324",
            "b3829a71d46f1e3e9682dab3d2d770604caef4acba7768088f9859a3dad5de5c",
            "a953d0859c342bb74661a9e6930793efba13758dbfff969bfd88dc093352e642",
        ]),
        ("agent", 2059, [
            "c0248a9cd3fa5dc91983f7d58b4340845520020a6333f799b6a94d0da8630927",
            "07a9250e60f828827dbab4ec81b1a03e5174cd6c5b22c81ccd2fcd361f5a37ab",
            "f5f340798ed19353bbbde51285a2e7c9f53011dfb9bf13e8e582bb770c93c296",
            "7260d06ae750d45260c46eafccee86f93b607663cb4b6206413c215f3940566f",
        ]),
    ] {
        engine.reset()?;
        let tokens = Prompt::fixture(suite, 0).tokens();
        let mut logits = Vec::new();
        for part in tokens[..rows].chunks(engine.chunk) {
            let x = engine.model.prefill_batch(&mut engine.state, part)?;
            if engine.state.position == rows {
                logits = engine.model.last_logits(&x, (part.len() - 1) % CHUNK + 1)?;
            }
        }
        for (step, want) in expected.iter().enumerate() {
            assert_eq!(logits.len(), VOCAB);
            let bytes: Vec<u8> = logits.iter().flat_map(|s| s.to_le_bytes()).collect();
            if let Some(dir) = std::env::var_os("M3TIS_QWEN4_LOGIT_DIR") {
                fs::write(Path::new(&dir).join(format!("{suite}-{rows}-{step}.bin")), &bytes)?;
            }
            let hash = m3tis_format::image::sha256_bytes(&bytes);
            let hex: String = hash.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(hex, *want, "{suite}/p0 step {step}");
            if step + 1 < expected.len() {
                logits = engine.decode_logits(greedy(&logits) as i32)?;
            }
        }
    }
    Ok(())
}
