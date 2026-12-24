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
        let first = if matches!(mode, Activation::SwiGlu) {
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

fn gemv(w: &[u8], x: &[f64]) -> Vec<f64> {
    let (bytes, scales) = w.split_at(w.len() / 17 * 16);
    bytes
        .chunks_exact(x.len() / 2)
        .enumerate()
        .map(|(i, data)| {
            let mut dot = 0.;
            for (b, block) in data.chunks_exact(16).enumerate() {
                let e = scales[i * (x.len() / 32) + b];
                let s = f32::from_bits((e as u32) << 23) as f64;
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
    let x: Vec<_> = x
        .iter()
        .map(|&b| f32::from_bits((b as u32) << 16) as f64)
        .collect();
    let mut a = gemv(&w[0], &x);
    let b = gemv(&w[1], &x);
    match mode {
        Activation::Mistral5ClampedRelu2 { clamp_scale } => {
            let c = clamp_scale as f64;
            a.extend(b);
            for v in &mut a {
                let r = bf16_round((c * (*v / c).tanh()) as f32).max(0.);
                *v = bf16_round(r * r) as f64;
            }
        }
        Activation::SwiGlu => {
            for (v, u) in a.iter_mut().zip(b) {
                *v = *v / (1. + (-*v).exp()) * u;
            }
        }
    }
    gemv(&w[2], &a)
}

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
    for mode in [M5, Activation::SwiGlu] {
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
    for mode in [M5, Activation::SwiGlu] {
        for e in [0u8, 1, 127, 134, 254] {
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
            let x = vec![f32_to_bf16(2f32.powi(127 - e.max(1) as i32)); 8 * 32];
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
