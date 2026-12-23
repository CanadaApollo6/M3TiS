use super::*;

const N: usize = 32_768;
const D: usize = 128;

#[test]
fn threshold_and_q4_workspace() {
    let config = DosaConfig::default();
    assert_eq!(config.threshold(1), 24_576);
    assert_eq!(config.threshold(2), 24_576);
    assert_eq!(config.threshold(4), 12_288);
    assert_eq!(config.threshold(128), 12_288);
    for ratio in [1, 2, 4, 128] {
        assert_eq!(
            DosaConfig {
                min_keys: 123,
                ..config
            }
            .threshold(ratio),
            123
        );
    }
    assert_eq!(scratch_bytes(0), 0);
    for rows in [1, 3, 4, 5, 8, 17, 32, 128] {
        assert_eq!(scratch_bytes(rows), rows.div_ceil(4).min(8) * GROUP_BYTES);
        let budget = if rows <= 8 { 2 } else { 32 };
        assert!(scratch_bytes(rows) < budget * 1024 * 1024);
    }
}

fn bits(x: f64) -> u16 {
    let u = (x as f32).to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}
fn bf(x: f64) -> f64 {
    f32::from_bits(u32::from(bits(x)) << 16) as f64
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

struct Data {
    keys: Vec<f64>,
    q: Vec<f64>,
    w: Vec<f64>,
    heads: usize,
}

impl Data {
    // Two signed directions, noisy clusters, truncated Pareto magnitudes,
    // varying head gates and signed weights. Inject sinks, local peaks and needles.
    fn new(n: usize, rows: usize, heads: usize) -> Self {
        let mut state = 0x51a7_8af3u32;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / 4294967296.
        };
        let sign = |d, bit| if d & bit == 0 { 1. } else { -1. };
        let mut keys = Vec::with_capacity(n * D);
        for j in 0..n {
            let a = if j == 2 || j + 15 == n || j % 4093 == 17 {
                20.
            } else {
                sign(j, 2) / (rand() + 0.006).sqrt()
            };
            let b = sign(j, 1) * (0.4 + rand());
            for d in 0..D {
                keys.push(bf(
                    (a * sign(d, 1) + b * sign(d, 2) + 1.5 * (rand() - 0.5)) / 16.
                ));
            }
        }
        let mut q = Vec::new();
        let mut w = Vec::new();
        for r in 0..rows {
            for h in 0..heads {
                let a = if h % 5 == 0 { -0.35 } else { 0.35 + rand() };
                let b = sign(h, 1) * rand() + 0.05 * (r % 4) as f64;
                w.push(bf(
                    (if h % 7 == 0 { -0.5 } else { 1. }) * (0.4 + rand()) / heads as f64
                ));
                for d in 0..D {
                    q.push(bf((a * sign(d, 1) + b * sign(d, 2) + rand() - 0.5) / 8.));
                }
            }
        }
        Self { keys, q, w, heads }
    }
    fn key(&self, j: usize) -> &[f64] {
        &self.keys[j * D..][..D]
    }
    fn query(&self, r: usize, h: usize) -> &[f64] {
        &self.q[(r * self.heads + h) * D..][..D]
    }
    fn score(&self, r: usize, j: usize) -> f64 {
        (0..self.heads)
            .map(|h| self.w[r * self.heads + h] * dot(self.query(r, h), self.key(j)).max(0.))
            .sum()
    }
}

fn topk(mut pairs: Vec<(f64, usize)>, k: usize) -> Vec<usize> {
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    pairs[..k].iter().map(|&(_, j)| j).collect()
}

fn recall(scores: &[f64], selected: &[usize]) -> (f64, f64) {
    let exact = topk(
        scores.iter().enumerate().map(|(j, &s)| (s, j)).collect(),
        selected.len(),
    );
    let mut seen = vec![false; scores.len()];
    for &j in selected {
        assert!(!seen[j]);
        seen[j] = true;
    }
    let hits = exact.iter().filter(|&&j| seen[j]).count();
    let mass = |j: usize| scores[j].max(0.);
    let found: f64 = exact.iter().filter(|&&j| seen[j]).map(|&j| mass(j)).sum();
    let total: f64 = exact.iter().map(|&j| mass(j)).sum();
    (hits as f64 / selected.len() as f64, found / total)
}

use crate::{
    deepseek_v4_ops as ds, ernie55_ops as er,
    glm_ops::GlmOpsKernels,
    tests::{read, upload},
};

fn bfbuf(ctx: &Arc<CudaContext>, s: &Stream, x: &[f64]) -> DeviceBuf {
    upload(ctx, s, &x.iter().copied().map(bits).collect::<Vec<_>>())
}

fn close(got: f32, expected: f64) {
    assert!(
        got as f64 == expected
            || (expected.is_finite()
                && (got as f64 - expected).abs() <= 1e-5 * (1. + expected.abs())),
        "GPU {got} reference {expected}"
    );
}

#[test]
#[ignore = "requires an idle sm_86 GPU"]
fn gpu_q4_ernie55() {
    let ctx = CudaContext::new(0).unwrap();
    let s = ctx.stream().unwrap();
    let op = er::Ernie55Ops::load(&ctx).unwrap();
    let (width, split) = (197, 67);
    for rows in [1, 3, 4, 8, 17] {
        let d = Data::new(width, rows, 64);
        let q = bfbuf(&ctx, &s, &d.q);
        let prefix = bfbuf(&ctx, &s, &d.keys[..split * D]);
        let suffix = bfbuf(&ctx, &s, &d.keys[split * D..]);
        let cache = er::KvCache::split(
            er::Bf16::new(&prefix).unwrap(),
            er::Bf16::new(&suffix).unwrap(),
        );
        let pos = (0..rows)
            .map(|r| match r % 5 {
                1 => -2,
                2 => 15,
                3 => 144,
                _ => 201,
            })
            .collect::<Vec<i32>>();
        let p = upload(&ctx, &s, &pos);
        for heads in [8, 64] {
            let ids = (0..rows * 8)
                .map(|i| match i % 8 {
                    0 => -1,
                    7 => 64,
                    _ => (i * 11 % 64) as i32,
                })
                .collect::<Vec<_>>();
            let id = upload(&ctx, &s, &ids);
            let weights = d.w[..rows * heads]
                .iter()
                .map(|&v| v as f32)
                .collect::<Vec<_>>();
            let w = upload(&ctx, &s, &weights);
            let scores = upload(&ctx, &s, &vec![42f32; rows * width]);
            op.indexer_score(
                &s,
                er::Bf16::new(&q).unwrap(),
                cache,
                er::F32::new(&w).unwrap(),
                (heads == 8).then(|| er::I32::new(&id).unwrap()),
                er::I32::new(&p).unwrap(),
                er::F32::new(&scores).unwrap(),
                rows as _,
                11,
                7,
            )
            .unwrap();
            let got = read::<f32>(&s, &scores);
            for r in 0..rows {
                let hist = (pos[r].clamp(-1, width as i32 - 1) + 1 - 7).max(0) as usize;
                for j in 0..width {
                    if hist <= 11 || j >= hist {
                        assert_eq!(got[r * width + j], 42.);
                        continue;
                    }
                    let mut score = 0.;
                    for i in 0..heads {
                        let h = if heads == 8 {
                            ids[r * 8 + i] as usize
                        } else {
                            i
                        };
                        if h < 64 {
                            score += weights[r * heads + i] as f64
                                * dot(d.query(r, h), d.key(j)).max(0.);
                        }
                    }
                    close(got[r * width + j], score / (128f64.sqrt() * 8.));
                }
            }
        }
    }
}

#[test]
#[ignore = "requires an idle sm_86 GPU"]
fn gpu_q4_glm53() {
    let ctx = CudaContext::new(0).unwrap();
    let s = ctx.stream().unwrap();
    let op = GlmOpsKernels::load(&ctx).unwrap();
    let (width, ring, start) = (99, 47, 278);
    for rows in [1, 4, 7, 16] {
        let d = Data::new(ring, rows, 32);
        let q = bfbuf(&ctx, &s, &d.q);
        let keys = bfbuf(&ctx, &s, &d.keys);
        let w = bfbuf(&ctx, &s, &d.w);
        let ctrl = upload(&ctx, &s, &[start as i32, 0, 0]);
        let scores = ctx.alloc_device(rows * width * 4).unwrap();
        op.dsa_score_pools_ctrl(
            &s,
            q.ptr(),
            w.ptr(),
            keys.ptr(),
            scores.ptr(),
            0,
            width,
            ring,
            32,
            0.125,
            0.25,
            rows,
            ctrl.ptr(),
        )
        .unwrap();
        let got = read::<f32>(&s, &scores);
        for r in 0..rows {
            for j in 0..width {
                let expected = if j < (start + r + 1) / 4 {
                    d.score(r, j % ring) / 32.
                } else {
                    f64::NEG_INFINITY
                };
                close(got[r * width + j], expected);
            }
        }
    }
}

#[test]
#[ignore = "requires an idle sm_86 GPU"]
fn gpu_q4_deepseek_v4() {
    let ctx = CudaContext::new(0).unwrap();
    let s = ctx.stream().unwrap();
    let op = ds::DeepseekV4Ops::load(&ctx).unwrap();
    let width = 139;
    for rows in [1, 4, 5, 16] {
        for heads in [32, 64] {
            let d = Data::new(width, rows, heads);
            let q = bfbuf(&ctx, &s, &d.q);
            let keys = bfbuf(&ctx, &s, &d.keys);
            let w = bfbuf(&ctx, &s, &d.w);
            let positions = (0..rows)
                .map(|r| match r % 4 {
                    0 => 291,
                    1 => -1,
                    2 => 80,
                    _ => 209,
                })
                .collect::<Vec<i32>>();
            let pos = upload(&ctx, &s, &positions);
            let mask = (0..rows * width)
                .map(|i| u8::from(i % 3 == 0))
                .collect::<Vec<_>>();
            let m = upload(&ctx, &s, &mask);
            for masked in [false, true] {
                let scores = ctx.alloc_device(rows * width * 4).unwrap();
                op.idx_score(
                    &s,
                    ds::Bf16::new(&q).unwrap(),
                    ds::Bf16::new(&keys).unwrap(),
                    ds::Bf16::new(&w).unwrap(),
                    ds::I32::new(&pos).unwrap(),
                    masked.then(|| ds::Bytes::new(&m).unwrap()),
                    ds::F32::new(&scores).unwrap(),
                    rows as _,
                    heads as _,
                    width as _,
                    2,
                )
                .unwrap();
                let got = read::<f32>(&s, &scores);
                for r in 0..rows {
                    for j in 0..width {
                        let i = r * width + j;
                        let expected =
                            if j < ((positions[r] + 1) / 2) as usize && (!masked || mask[i] != 0) {
                                d.score(r, j) / ((128 * heads) as f64).sqrt()
                            } else {
                                f64::NEG_INFINITY
                            };
                        close(got[i], expected);
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires an idle sm_86 GPU"]
fn gpu_recall_rerank_and_overflow() {
    let ctx = CudaContext::new(0).unwrap();
    let s = ctx.stream().unwrap();
    let native = ds::DeepseekV4Ops::load(&ctx).unwrap();
    for (heads, k) in [(32, 512), (64, 2048)] {
        for rows in [4, 8] {
            let data = Data::new(N, rows, heads);
            let q = bfbuf(&ctx, &s, &data.q);
            let keys = bfbuf(&ctx, &s, &data.keys);
            let weights = bfbuf(&ctx, &s, &data.w);
            let pos = (N - rows..N).map(|j| j as i32).collect::<Vec<_>>();
            let positions = upload(&ctx, &s, &pos);
            let scores = ctx.alloc_device(rows * N * 4).unwrap();
            let indices = ctx.alloc_device(rows * k * 4).unwrap();
            let q = ds::Bf16::new(&q).unwrap();
            let keys = ds::Bf16::new(&keys).unwrap();
            let w = ds::Bf16::new(&weights).unwrap();
            let p = ds::I32::new(&positions).unwrap();
            let scratch = ds::F32::new(&scores).unwrap();
            let out = ds::I32::new(&indices).unwrap();
            native
                .idx_score(
                    &s, q, keys, w, p, None, scratch, rows as _, heads as _, N as _, 1,
                )
                .unwrap();
            native
                .idx_topk(&s, scratch, p, out, rows as _, N as _, 1, k as _, 0)
                .unwrap();
            let full = read::<f32>(&s, &scores);
            let exact = read::<i32>(&s, &indices);
            for overflow in [false, true] {
                let op = DosaPlusOps::load(
                    &ctx,
                    DosaConfig {
                        seed_recent: if overflow { N as u32 } else { 2048 },
                        ..Default::default()
                    },
                )
                .unwrap();
                s.memset_d32_async(indices.ptr(), u32::MAX, rows * k)
                    .unwrap();
                s.begin_capture().unwrap();
                native
                    .idx_dosa(
                        &op, &s, q, keys, w, p, scratch, out, rows as _, heads as _, N as _, 1,
                        k as _,
                    )
                    .unwrap();
                let graph = s.end_capture_instantiate().unwrap();
                graph.launch(&s).unwrap();
                let meta = read::<i32>(&s, &op.workspace);
                let selected = read::<i32>(&s, &indices);
                let rerank = read::<f32>(&s, &scores);
                for r in 0..rows {
                    let group = &meta[(r / 4) * (GROUP_BYTES / 4)..];
                    let count = group[0] as usize;
                    assert_eq!(group[1], if overflow { 4 } else { 0 });
                    if overflow {
                        assert_eq!(count, CAP as usize);
                        assert_eq!(selected, exact);
                        assert_eq!(rerank, full);
                        continue;
                    }
                    assert!((k..CAP as usize).contains(&count));
                    // count, flags, visible[4], theta[4] precede the candidate IDs.
                    let ids = &group[10..10 + count];
                    let mut sorted = ids.to_vec();
                    sorted.sort_unstable();
                    sorted.dedup();
                    assert_eq!(sorted.len(), count);
                    for (i, &j) in ids.iter().enumerate() {
                        let a = rerank[r * N + i];
                        let b = full[r * N + j as usize];
                        assert!(a == b || (a - b).abs() <= 1e-5, "row={r} j={j} {a} {b}");
                    }
                    let row = &selected[r * k..][..k];
                    assert!(row.windows(2).all(|v| v[0] < v[1]));
                    let top = row.iter().map(|&j| j as usize).collect::<Vec<_>>();
                    let reference = full[r * N..][..=pos[r] as usize]
                        .iter()
                        .map(|&x| f64::from(x))
                        .collect::<Vec<_>>();
                    let (set, mass) = recall(&reference, &top);
                    assert!(set >= 0.995 && mass >= 0.998, "row={r} {set} {mass}");
                }
                if !overflow {
                    // Replay the same launch shapes across the history threshold.
                    s.memset_d32_async(positions.ptr(), 99, rows).unwrap();
                    graph.launch(&s).unwrap();
                    let meta = read::<i32>(&s, &op.workspace);
                    let result = read::<i32>(&s, &indices);
                    for r in 0..rows {
                        assert_eq!(meta[(r / 4) * (GROUP_BYTES / 4) + 1], 1);
                        for i in 0..k {
                            assert_eq!(result[r * k + i], if i < 100 { i as i32 } else { -1 });
                        }
                    }
                    unsafe {
                        s.htod_async(positions.ptr(), pos.as_ptr().cast(), rows * 4)
                            .unwrap();
                    }
                    s.synchronize().unwrap();
                } else {
                    // All-zero probes must bypass the screen. All exact scores
                    // tie, so the first K positions must win for every row.
                    s.memset_d32_async(weights.ptr(), 0, weights.len() / 4)
                        .unwrap();
                    graph.launch(&s).unwrap();
                    let meta = read::<i32>(&s, &op.workspace);
                    let result = read::<i32>(&s, &indices);
                    for r in 0..rows {
                        assert_eq!(meta[(r / 4) * (GROUP_BYTES / 4) + 1], 2);
                        for i in 0..k {
                            assert_eq!(result[r * k + i], i as i32);
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires an idle sm_86 GPU"]
fn gpu_split_ring_and_branch_tails() {
    let ctx = CudaContext::new(0).unwrap();
    let s = ctx.stream().unwrap();
    let (n, rows) = (3313, 37);
    // Include all visible keys to isolate layout, tie-breaking and tail semantics.
    let op = DosaPlusOps::load(
        &ctx,
        DosaConfig {
            min_keys: 512,
            seed_recent: n as u32,
            ..Default::default()
        },
    )
    .unwrap();
    let scores = ctx.alloc_device(n * rows * 4).unwrap();
    let lens = ctx.alloc_device(rows * 4).unwrap();
    let d = Data::new(n, rows, 64);
    let q = bfbuf(&ctx, &s, &d.q);
    let w = upload(&ctx, &s, &d.w.iter().map(|&v| v as f32).collect::<Vec<_>>());
    let prefix = bfbuf(&ctx, &s, &d.keys[..1111 * D]);
    let suffix = bfbuf(&ctx, &s, &d.keys[1111 * D..]);
    let cache = er::KvCache::split(
        er::Bf16::new(&prefix).unwrap(),
        er::Bf16::new(&suffix).unwrap(),
    );
    let pos = upload(
        &ctx,
        &s,
        &(n - rows..n).map(|p| p as i32).collect::<Vec<_>>(),
    );
    let out = ctx.alloc_device(rows * 2176 * 4).unwrap();
    let ernie = er::Ernie55Ops::load(&ctx).unwrap();
    let q = er::Bf16::new(&q).unwrap();
    let w = er::F32::new(&w).unwrap();
    let p = er::I32::new(&pos).unwrap();
    let sc = er::F32::new(&scores).unwrap();
    let idx = er::I32::new(&out).unwrap();
    let len = er::I32::new(&lens).unwrap();
    ernie
        .indexer_score_topk(&s, q, cache, w, None, p, sc, idx, len, rows as _, 2048, 128)
        .unwrap();
    let expected = read::<i32>(&s, &out);
    s.memset_d32_async(out.ptr(), 0, out.len() / 4).unwrap();
    ernie
        .indexer_dosa(&op, &s, q, cache, w, p, sc, idx, len, rows as _, 2048, 128)
        .unwrap();
    assert_eq!(read::<i32>(&s, &out), expected);
    assert_eq!(read::<i32>(&s, &lens), vec![2176; rows]);
    let meta = read::<i32>(&s, &op.workspace);
    assert_eq!((meta[1], meta[GROUP_BYTES / 4 + 1]), (0, 0));

    let glm = GlmOpsKernels::load(&ctx).unwrap();
    let ring = 1709;
    let d = Data::new(ring, rows, 32);
    let q = bfbuf(&ctx, &s, &d.q);
    let w = bfbuf(&ctx, &s, &d.w);
    let keys = bfbuf(&ctx, &s, &d.keys);
    let ctrl = upload(&ctx, &s, &[(n * 4 - rows) as i32, 2, 34]);
    glm.dsa_score_pools_ctrl(
        &s,
        q.ptr(),
        w.ptr(),
        keys.ptr(),
        scores.ptr(),
        0,
        n,
        ring,
        32,
        0.125,
        0.25,
        rows,
        ctrl.ptr(),
    )
    .unwrap();
    glm.dsa_select_tokens_ctrl(
        &s,
        scores.ptr(),
        out.ptr(),
        lens.ptr(),
        0,
        n,
        512,
        2064,
        rows,
        0,
        0,
        ctrl.ptr(),
    )
    .unwrap();
    let expected = read::<i32>(&s, &out);
    let counts = read::<i32>(&s, &lens);
    s.memset_d32_async(out.ptr(), 0, out.len() / 4).unwrap();
    unsafe {
        op.glm(
            &s,
            q.ptr(),
            w.ptr(),
            keys.ptr(),
            scores.ptr(),
            out.ptr(),
            lens.ptr(),
            0,
            n,
            ring,
            2064,
            rows,
            0,
            0,
            ctrl.ptr(),
            0.125,
            0.25,
        )
        .unwrap();
    }
    let got = read::<i32>(&s, &out);
    assert_eq!(read::<i32>(&s, &lens), counts);
    for (r, &cnt) in counts.iter().enumerate() {
        let range = r * 2064..r * 2064 + cnt as usize;
        assert_eq!(got[range.clone()], expected[range]);
    }
    let meta = read::<i32>(&s, &op.workspace);
    assert_eq!((meta[1], meta[GROUP_BYTES / 4 + 1]), (0, 0));
}
