use super::*;
use m3tis_format::exl3_ref::{bf16_round, f32_to_bf16};
use m3tis_format::mxfp4::quantize_e2m1_rne;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }

    fn input(&mut self, n: usize) -> Vec<u16> {
        (0..n)
            .map(|_| f32_to_bf16((self.next() as i8 as f32) / 512.))
            .collect()
    }

    fn matrix(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0; n / 2 + n / 32];
        for chunk in v[..n / 2].chunks_exact_mut(4) {
            chunk.copy_from_slice(&self.next().to_le_bytes());
        }
        for scale in &mut v[n / 2..] {
            *scale = 118 + (self.next() % 4) as u8;
        }
        v
    }

    fn expert(&mut self, lat: usize, inter: usize, mode: Activation) -> [Vec<u8>; 3] {
        let n = lat * inter;
        let first = if matches!(mode, Activation::SwiGlu { .. }) {
            n
        } else {
            n / 2
        };
        [self.matrix(first), self.matrix(first), self.matrix(n)]
    }
}

fn job(w: &[Vec<u8>; 3], inter: usize, rows: usize, slot: usize) -> CpuMxfp4ExpertJob {
    let mut j = CpuMxfp4ExpertJob {
        first: w[0].as_ptr(),
        second: w[1].as_ptr(),
        down: w[2].as_ptr(),
        inter: inter as u32,
        num_rows: rows as u32,
        ..Default::default()
    };
    for r in 0..rows {
        j.row_idx[r] = (rows - 1 - r) as u32;
        j.out_slot[r] = (slot + r) as u32;
    }
    j
}

// m3tis-format exposes the encoder only. Decode independently in FP64 and
// check the codebook against that encoder (the sign bit of zero is immaterial).
const E2M1: [f64; 16] = [
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
];

fn gemv(w: &[u8], x: &[f64], mode: Activation) -> Vec<f64> {
    let (bytes, scales) = w.split_at(w.len() / 17 * 16);
    bytes
        .chunks_exact(x.len() / 2)
        .enumerate()
        .map(|(i, data)| {
            let mut dot = 0.;
            for (b, block) in data.chunks_exact(16).enumerate() {
                let e = scales[i * (x.len() / 32) + b];
                let s = match (mode, e) {
                    (Activation::SwiGlu { .. }, 255) => 0.,
                    (Activation::SwiGlu { .. }, _) => 2f64.powi(e as i32 - 127),
                    _ => f32::from_bits((e as u32) << 23) as f64,
                };
                for (p, &v) in block.iter().enumerate() {
                    let k = b * 32 + 2 * p;
                    dot += x[k] * (E2M1[(v & 15) as usize] * s);
                    dot += x[k + 1] * (E2M1[(v >> 4) as usize] * s);
                }
            }
            dot
        })
        .collect()
}

fn reference(w: &[Vec<u8>; 3], x: &[u16], mode: Activation) -> Vec<f64> {
    weighted_reference(w, x, mode, 1.)
}

fn weighted_reference(w: &[Vec<u8>; 3], x: &[u16], mode: Activation, weight: f32) -> Vec<f64> {
    let x: Vec<_> = x
        .iter()
        .map(|&b| f32::from_bits((b as u32) << 16) as f64)
        .collect();
    let mut a = gemv(&w[0], &x, mode);
    let b = gemv(&w[1], &x, mode);
    match mode {
        Activation::Mistral5ClampedRelu2 { clamp_scale } => {
            let c = clamp_scale as f64;
            a.extend(b);
            for v in &mut a {
                let r = bf16_round((c * (*v / c).tanh()) as f32).max(0.);
                *v = bf16_round(r * r) as f64;
            }
        }
        Activation::SwiGlu {
            limit,
            qat_fp8_block,
        } => {
            for (v, u) in a.iter_mut().zip(b) {
                let (mut g, mut u) = (bf16_round(*v as f32), bf16_round(u as f32));
                if limit > 0. {
                    g = g.min(limit);
                    u = u.clamp(-limit, limit);
                }
                let sigmoid = 1. / (1. + (-g).exp());
                *v = bf16_round((g * sigmoid) * u * weight) as f64;
            }
            if qat_fp8_block != 0 {
                for block in a.chunks_exact_mut(qat_fp8_block) {
                    let max = block.iter().map(|v| v.abs()).fold(1e-4_f64, f64::max);
                    let scale = 2f64.powi((max / 448.).log2().ceil() as i32);
                    for v in block {
                        // E4M3 has three fraction bits and a minimum normal exponent of -6.
                        let x = (*v / scale).clamp(-448., 448.);
                        let step = 2f64.powi(x.abs().log2().floor().max(-6.) as i32 - 3);
                        *v =
                            bf16_round(((x / step).round_ties_even() * step * scale) as f32) as f64;
                    }
                }
            }
        }
    }
    gemv(&w[2], &a, mode)
}

const DS: Activation = Activation::SwiGlu {
    limit: 10.,
    qat_fp8_block: 0,
};
const M5: Activation = Activation::Mistral5ClampedRelu2 { clamp_scale: 16. };

#[test]
fn ragged_matches_fp64() {
    for (code, &v) in E2M1.iter().enumerate() {
        assert_eq!(
            quantize_e2m1_rne(v as f32),
            if code == 8 { 0 } else { code as u8 }
        );
    }
    let mut engine = CpuMxfp4Engine::new(4);
    let mut rng = Rng(19281);
    let widths = [256, 512, 1024, 2048, 7168];
    for mode in [M5, DS] {
        for lat in [1536, 4096] {
            let x = rng.input(4 * lat);
            let weights = widths.map(|n| rng.expert(lat, n, mode));
            let mut worst = 0f64;
            let mut min_cos = 1f64;
            // Reference vectors are reusable across the three batch shapes.
            let expected = weights.each_ref().map(|w| {
                x.chunks_exact(lat)
                    .map(|row| reference(w, row, mode))
                    .collect::<Vec<_>>()
            });
            for rows in [1, 2, 4] {
                let jobs: Vec<_> = widths
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| job(&weights[i], n, rows, i * (rows + 1)))
                    .collect();
                let mut y = vec![f32::NAN; jobs.len() * (rows + 1) * lat];
                unsafe { engine.submit_async(&x, lat, mode, &jobs, &mut y) }.wait_async();
                for (i, j) in jobs.iter().enumerate() {
                    for r in 0..rows {
                        let start = j.out_slot[r] as usize * lat;
                        let want = &expected[i][j.row_idx[r] as usize];
                        let (mut ab, mut aa, mut bb) = (0., 0., 0.);
                        for (&actual, &b) in y[start..start + lat].iter().zip(want) {
                            let a = actual as f64;
                            assert!(a.is_finite());
                            worst = worst.max((a - b).abs());
                            aa += a * a;
                            bb += b * b;
                            ab += a * b;
                        }
                        let cos = ab / (aa * bb).sqrt();
                        assert!(
                            cos > 0.999999,
                            "{mode:?} {lat} {} {rows} cos={cos}",
                            j.inter
                        );
                        min_cos = min_cos.min(cos);
                    }
                    let hole = (i * (rows + 1) + rows) * lat;
                    assert!(y[hole..hole + lat].iter().all(|v| v.is_nan()));
                }
            }
            eprintln!("{mode:?} lat={lat} max_abs={worst:.8e} min_cos={min_cos:.12}");
            assert!(worst < 1e-3);
        }
    }
}

#[test]
fn extreme_scales_and_eight_routes() {
    let mut engine = CpuMxfp4Engine::new(2);
    let mut rng = Rng(1);
    for mode in [M5, DS] {
        for e in [0u8, 1, 127, 134, 254, 255] {
            if e == 255 && matches!(mode, Activation::Mistral5ClampedRelu2 { .. }) {
                continue;
            }
            let mut w = rng.expert(32, 32, mode);
            for (p, component) in w.iter_mut().enumerate() {
                let n = component.len() / 17;
                component[..n * 16].fill(0);
                component[n * 16..].fill(if p == 2 { 127 } else { e });
                for row in component[..n * 16].chunks_exact_mut(16) {
                    row[0] = 2;
                }
            }
            // Pair large exponents with small nonzero inputs and vice versa.
            let x = vec![f32_to_bf16(2f32.powi(127 - e.clamp(1, 254) as i32)); 8 * 32];
            let jobs = [job(&w, 32, 8, 0)];
            let mut out = [f32::NAN; 8 * 32];
            std::thread::sleep(std::time::Duration::from_millis(2));
            // Drop is the error-path join.
            drop(unsafe { engine.submit_async(&x, 32, mode, &jobs, &mut out) });
            let expected = reference(&w, &x[..32], mode);
            for (a, b) in out.iter().zip(expected.iter().cycle()) {
                assert!((*a as f64 - b).abs() < 1e-6, "{mode:?} e={e} {a} != {b}");
            }
        }
    }
}

#[test]
fn interleaved_slots_across_back_to_back_batches() {
    let mut rng = Rng(815);
    let mut engine = CpuMxfp4Engine::new(0);
    let x = rng.input(4 * 96);
    let a = rng.expert(96, 32, M5);
    let b = rng.expert(96, 160, M5);
    let mut jobs = [job(&a, 32, 1, 2), job(&b, 160, 3, 0)];
    jobs[0].row_idx[0] = 3;
    jobs[1].out_slot[..3].copy_from_slice(&[1, 3, 0]);
    let expected = [
        reference(&b, &x[..96], M5),
        reference(&b, &x[192..288], M5),
        reference(&a, &x[288..], M5),
        reference(&b, &x[96..192], M5),
    ];
    for i in 0..512 {
        let mut y = [f32::NAN; 4 * 96];
        let n = 1 + i % 2;
        let batch = unsafe { engine.submit_async(&x, 96, M5, &jobs[..n], &mut y) };
        if i % 3 == 0 {
            drop(batch);
        } else {
            batch.wait_async();
        }
        for (slot, row) in y.chunks_exact(96).enumerate() {
            if n == 1 && slot != 2 {
                assert!(row.iter().all(|v| v.is_nan()));
            } else {
                for (&got, &want) in row.iter().zip(&expected[slot]) {
                    assert!((got as f64 - want).abs() < 1e-5);
                }
            }
        }
    }
}

#[test]
#[ignore = "allocates a cold 1 GiB MXFP4 working set"]
fn cold_bandwidth() {
    const LAT: usize = 1536;
    const EXPERTS: usize = 27;
    const LAYERS: usize = 7;
    const PASSES: usize = 3;
    let mut rng = Rng(39021);
    let x = rng.input(LAT);
    let widths: Vec<_> = (0..EXPERTS * LAYERS)
        .map(|i| 2048 + (i * 5 % 13) * 256)
        .collect();
    let weights: Vec<_> = widths.iter().map(|&n| rng.expert(LAT, n, M5)).collect();
    let bytes: usize = weights.iter().flatten().map(Vec::len).sum();
    assert!(bytes >= 1 << 30);
    let jobs: Vec<_> = widths
        .iter()
        .enumerate()
        .map(|(i, &n)| job(&weights[i], n, 1, i % EXPERTS))
        .collect();
    eprintln!(
        "bytes={bytes} layers={LAYERS} experts/layer={EXPERTS} measured passes/trial={PASSES}"
    );
    let mut oracle = Vec::new();
    let mut results = [8, 12, 14, 16].map(|t| (t, Vec::<f64>::new(), Vec::new()));
    for trial in 0..5 {
        for idx in 0..results.len() {
            let (threads, times, submits) = &mut results[(idx + trial) % 4];
            let mut engine = CpuMxfp4Engine::new(*threads);
            assert_eq!(engine.num_threads(), *threads);
            let mut out = vec![f32::NAN; LAT * jobs.len()];
            for pass in 0..=PASSES {
                out.fill(f32::NAN);
                let t = Instant::now();
                for (layer, y) in jobs
                    .chunks_exact(EXPERTS)
                    .zip(out.chunks_exact_mut(EXPERTS * LAT))
                {
                    let start = Instant::now();
                    let batch = unsafe { engine.submit_async(&x, LAT, M5, layer, y) };
                    let elapsed = start.elapsed();
                    batch.wait_async();
                    if pass != 0 {
                        submits.push(elapsed.as_nanos());
                    }
                }
                let secs = t.elapsed().as_secs_f64();
                if pass == 1 {
                    times.push(0.);
                }
                if pass != 0 {
                    *times.last_mut().unwrap() += secs / PASSES as f64;
                }
                if oracle.is_empty() {
                    assert!(out.chunks_exact(LAT).all(
                        |row| row.iter().all(|v| v.is_finite()) && row.iter().any(|&v| v != 0.)
                    ));
                    oracle = out.clone();
                }
                assert_eq!(out, oracle);
            }
            let secs = *times.last().unwrap();
            eprintln!(
                "trial={} threads={threads} {:.3} GB/s {:.4} ms/layer",
                trial + 1,
                bytes as f64 / secs / 1e9,
                secs * 1e3 / LAYERS as f64
            );
        }
    }
    for (threads, mut times, mut submits) in results {
        times.sort_by(f64::total_cmp);
        submits.sort_unstable();
        let gb = |s: f64| bytes as f64 / s / 1e9;
        eprintln!(
            "{threads} threads: {:.3} GB/s [{:.3}, {:.3}] {:.4} ms/layer submit p50/p95={}/{} ns",
            gb(times[2]),
            gb(times[4]),
            gb(times[0]),
            times[2] * 1e3 / LAYERS as f64,
            submits[submits.len() / 2],
            submits[submits.len() * 95 / 100]
        );
    }
}

#[test]
fn promotions_count_toward_pcie_share_but_are_never_candidates() {
    let mut misses = [
        Miss {
            key: 1,
            rows: 1,
            bytes: 4,
        },
        Miss {
            key: 2,
            rows: 1,
            bytes: 8,
        },
        Miss {
            key: 3,
            rows: 2,
            bytes: 4,
        },
    ];
    let budget = Budget {
        max_rows: 1,
        share: 0.5,
    };
    assert_eq!(budget.select(&mut misses, 0), [2]);
    assert_eq!(budget.select(&mut misses, 8), [2, 1]);
    assert_eq!(budget.select(&mut misses, 128), [2, 1]);
    assert!(budget.select(&mut [], 128).is_empty());
}

#[test]
fn budget_uses_singletons_then_widest_fit_before_rounding_up() {
    let mut misses = [
        Miss {
            key: 1,
            rows: 2,
            bytes: 16,
        },
        Miss {
            key: 2,
            rows: 1,
            bytes: 4,
        },
        Miss {
            key: 3,
            rows: 1,
            bytes: 8,
        },
        Miss {
            key: 4,
            rows: 1,
            bytes: 2,
        },
    ];
    let pick = |misses: &mut [Miss], bytes: f64| {
        Budget {
            max_rows: 2,
            share: bytes / 30.,
        }
        .select(misses, 0)
    };
    assert_eq!(pick(&mut misses, 10.), [3, 4]);
    assert_eq!(pick(&mut misses, 23.), [3, 2, 4, 1]);
    let mut group: Vec<_> = (0..27)
        .map(|key| Miss {
            key,
            rows: if key < 6 { 2 } else { 1 },
            bytes: 4096,
        })
        .collect();
    assert!(Budget { max_rows: 1, share: 0. }.select(&mut group, 0).is_empty());
    assert_eq!(
        Budget { max_rows: 1, share: 0.6 }.select(&mut group, 0),
        (6..22).collect::<Vec<_>>()
    );
    assert_eq!(
        Budget { max_rows: 1, share: 1. }.select(&mut group, 0),
        (6..27).collect::<Vec<_>>()
    );
    let high = Budget { max_rows: 2, share: 0.9 }.select(&mut group, 0);
    assert_eq!(high.len(), 24);
    assert_eq!(high.iter().filter(|&&key| key < 6).count(), 3);
}

#[test]
fn deepseek_weighted_ragged_qat_matches_scalar() {
    let mut engine = CpuMxfp4Engine::new(4);
    let mut rng = Rng(67542);
    for h in [4096, 5120] {
        let widths = [32, 256, 2304];
        let slabs = widths.map(|width| rng.expert(h, width, DS));
        let x: Vec<_> = (0..MAX_ROWS * h)
            .map(|_| f32_to_bf16((rng.next() as i8 as f32) / 8.))
            .collect();
        // Both projections cross both clamp bounds. Inputs and scales are
        // dyadic so the scalar FP64 dots are exact through the BF16 boundary.
        let row: Vec<_> = x[..h]
            .iter()
            .map(|&v| f32::from_bits((v as u32) << 16) as f64)
            .collect();
        for w in &slabs[1][..2] {
            let dots = gemv(w, &row, DS);
            assert!(dots.iter().any(|&v| v > 10.) && dots.iter().any(|&v| v < -10.));
        }
        for (rows, limit, qat_fp8_block) in [
            (1, 0., 0),
            (1, 6.25, 32),
            (8, 10., 0),
            (8, 10., 32),
            (8, 10., 128),
        ] {
            let mode = Activation::SwiGlu {
                limit,
                qat_fp8_block,
            };
            let jobs: Vec<_> = widths
                .iter()
                .enumerate()
                .filter(|(_, width)| **width >= qat_fp8_block)
                .map(|(i, &width)| {
                    let mut j = job(&slabs[i], width, rows, i * rows);
                    j.weight = std::array::from_fn(|r| (i + 2 * r + 1) as f32 / 13.);
                    j
                })
                .collect();
            let mut out = vec![f32::NAN; rows * h * widths.len()];
            unsafe { engine.submit_async(&x, h, mode, &jobs, &mut out) }.wait_async();
            for j in &jobs {
                let i = j.out_slot[0] as usize / rows;
                for r in 0..rows {
                    let offset = j.row_idx[r] as usize * h;
                    let expected =
                        weighted_reference(&slabs[i], &x[offset..offset + h], mode, j.weight[r]);
                    let start = j.out_slot[r] as usize * h;
                    let mut worst = 0f64;
                    let mut peak = 0f64;
                    for (&actual, want) in out[start..start + h].iter().zip(expected) {
                        assert!(actual.is_finite());
                        peak = peak.max(want.abs());
                        worst = worst.max((actual as f64 - want).abs());
                    }
                    assert!(
                        peak > 0. && worst <= peak * 2e-6,
                        "{mode:?} h={h} width={} r={r}: {worst} / {peak}",
                        j.inter
                    );
                }
            }
        }
    }
}

// A single unit weight in each packed row, with a uniform UE8M0 scale.
fn unit_rows(n: usize, k: usize, column: impl Fn(usize) -> usize) -> Vec<u8> {
    let mut slab = vec![0; n * k / 32 * 17];
    slab[n * k / 2..].fill(127);
    for i in 0..n {
        let col = column(i);
        slab[(i * k + col) / 2] = 2 << (4 * (col % 2));
    }
    slab
}

#[test]
fn deepseek_down_scale_bytes() {
    let (h, inter) = (512, 32);
    let mut x = vec![0; h];
    x[8] = f32_to_bf16(1.);
    let gate = unit_rows(inter, h, |_| 8);
    let mut down = unit_rows(h, inter, |_| 0);
    down[h * inter / 2..][..4].copy_from_slice(&[0, 1, 254, 255]);
    let w = [gate, unit_rows(inter, h, |_| 8), down];
    let jobs = [job(&w, inter, 1, 0)];
    let mut out = vec![f32::NAN; h];
    let mut engine = CpuMxfp4Engine::new(2);
    unsafe { engine.submit_async(&x, h, DS, &jobs, &mut out) }.wait_async();
    let mid = bf16_round(1. / (1. + (-1f32).exp()));
    assert_eq!(
        &out[..5],
        &[
            mid * 2f32.powi(-127),
            mid * 2f32.powi(-126),
            mid * 2f32.powi(127),
            0.,
            mid
        ]
    );
}

#[test]
fn deepseek_fp8_ties_and_block_boundaries() {
    let n = 128;
    let w = [
        unit_rows(n, n, |_| 127),
        unit_rows(n, n, |i| i.min(126)),
        unit_rows(n, n, |i| i),
    ];
    let jobs = [job(&w, n, 1, 0)];
    let mut x = vec![0; n];
    // SiLU(32) rounds to 32. The first block has unit scale, making
    // 1/1024 and 3/1024 halfway cases between adjacent E4M3 subnormals.
    x[127] = f32_to_bf16(32.);
    for (i, v) in [448., 1.0625, 1.1875, 1. / 1024., -3. / 1024.]
        .into_iter()
        .enumerate()
    {
        x[i] = f32_to_bf16(v / 32.);
    }
    x[32] = x[3];
    x[64] = x[3];
    let mut engine = CpuMxfp4Engine::new(2);
    for block in [32, 64, 128] {
        let mode = Activation::SwiGlu {
            limit: 0.,
            qat_fp8_block: block,
        };
        let mut out = vec![f32::NAN; n];
        unsafe { engine.submit_async(&x, n, mode, &jobs, &mut out) }.wait_async();
        assert_eq!(&out[..5], &[448., 1., 1.25, 0., -2. / 512.]);
        assert_eq!(out[32], if block == 32 { 1. / 1024. } else { 0. });
        assert_eq!(out[64], if block < 128 { 1. / 1024. } else { 0. });
    }
}
