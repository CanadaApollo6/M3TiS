use super::*;
use m3tis_format::mxfp4::quantize_mxfp4_block;

fn bf(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}
fn f(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}
fn act(x: f32) -> f32 {
    let r = f(bf(16. * (x / 16.).tanh())).max(0.);
    f(bf(r * r))
}
fn unpack(n: &[u8], s: &[u8]) -> Vec<f64> {
    (0..n.len() * 2)
        .map(|i| {
            let q = (n[i / 2] >> (4 * (i % 2))) & 15;
            let v = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(q & 7) as usize];
            let sc = f32::from_bits((s[i / 32] as u32) << 23);
            (if q >= 8 { -v } else { v }) * sc as f64
        })
        .collect()
}
fn pack(x: &[f64]) -> (Vec<u8>, Vec<u8>) {
    let (mut n, mut s) = (Vec::new(), Vec::new());
    for b in x.chunks_exact(32) {
        let (codes, sc) = quantize_mxfp4_block(&std::array::from_fn(|i| b[i] as f32)).unwrap();
        n.extend(codes);
        s.push(sc);
    }
    (n, s)
}

#[test]
fn mxfp4_exact_and_bf16_activation() -> Result<()> {
    let gpu = ReapPpSolver::new(&CudaContext::new(0)?)?;
    let mut x = vec![0f32; 32];
    for e in [1, 2, 25, 100, 127, 177, 252] {
        let sc = f32::from_bits(e << 23);
        let mut block = vec![6. * sc; 32];
        for (i, v) in [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.]
            .into_iter()
            .enumerate()
        {
            block[4 * i..4 * i + 4].copy_from_slice(&[
                v * sc,
                -v * sc,
                v.next_up() * sc,
                v.next_down() * sc,
            ]);
        }
        x.extend(block);
    }
    x.extend([f32::from_bits(1); 32]);
    x.extend([f32::from_bits(0x7fffff); 32]);
    x.extend([f32::MAX; 32]);
    let (n, s) = pack(&x.iter().copied().map(f64::from).collect::<Vec<_>>());
    let packed = gpu.quant(&gpu.upload(&x)?, x.len() / 32, 32, None)?;
    assert_eq!(packed, (n.clone(), s.clone()));
    let dec = gpu.dequant(&n, &s)?;
    let actual = gpu.download::<f32>(&dec, x.len())?;
    assert_eq!(
        actual,
        unpack(&n, &s).iter().map(|&v| v as f32).collect::<Vec<_>>()
    );
    assert_eq!(gpu.quant(&dec, x.len() / 32, 32, None)?, packed);
    assert!(
        gpu.quant(&gpu.upload(&[f32::NAN; 32])?, 1, 32, None)
            .is_err()
    );
    let x: Vec<_> = (-2048..2048).map(|i| i as f32 / 32.).collect();
    let g: Vec<_> = (0..128).map(|i| (i % 11) as f32 / 11.).collect();
    let d = gpu.upload(&x)?;
    gpu.activate(&d, &g, 32, 16.)?;
    let vals = gpu.download::<f32>(&d, x.len())?;
    for (i, &v) in x.iter().enumerate() {
        assert_eq!(vals[i], act(v) * g[i / 32], "at {v}");
    }
    Ok(())
}

// Independent FP64 row-major reference, including explicit triangular substitutions.
fn chol(mut a: Vec<f64>, k: usize, lambda: f64) -> Vec<f64> {
    for i in 0..k {
        a[i * k + i] += lambda;
        for j in 0..=i {
            let mut v = a[i * k + j];
            for t in 0..j {
                v -= a[i * k + t] * a[j * k + t];
            }
            a[i * k + j] = if i == j {
                assert!(v > 0.);
                v.sqrt()
            } else {
                v / a[j * k + j]
            };
        }
    }
    a
}
fn solve(l: &[f64], x: &mut [f64]) {
    let k = x.len();
    for i in 0..k {
        for j in 0..i {
            x[i] -= l[i * k + j] * x[j];
        }
        x[i] /= l[i * k + i];
    }
    for i in (0..k).rev() {
        for j in i + 1..k {
            x[i] -= l[j * k + i] * x[j];
        }
        x[i] /= l[i * k + i];
    }
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}
fn sq(x: &[f64]) -> f64 {
    dot(x, x)
}
fn project(z: &[f64], w: &[f64], k: usize) -> Vec<f64> {
    z.chunks_exact(k)
        .flat_map(|row| w.chunks_exact(k).map(move |col| dot(row, col)))
        .collect()
}
fn gather(a: &[f64], h: usize, perm: &[usize]) -> Vec<f64> {
    a.chunks_exact(h)
        .flat_map(|row| perm.iter().map(move |&j| row[j]))
        .collect()
}
fn diff_sq(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum()
}

fn refit(
    z: &[f64],
    y: &[f64],
    mut w: Vec<f64>,
    k: usize,
    opts: &RefitOptions,
) -> (Vec<f64>, Vec<f64>) {
    let lat = w.len() / k;
    let mut gram = vec![0.; k * k];
    let mut rhs = vec![0.; k * lat];
    for (x, t) in z.chunks_exact(k).zip(y.chunks_exact(lat)) {
        for i in 0..k {
            for j in 0..k {
                gram[i * k + j] += x[i] * x[j];
            }
        }
        for (d, row) in w.chunks_exact(k).enumerate() {
            let r = t[d] - dot(row, x);
            for j in 0..k {
                rhs[d * k + j] += r * x[j];
            }
        }
    }
    let mean = gram.iter().step_by(k + 1).sum::<f64>() / k as f64;
    let lower = chol(gram.clone(), k, (mean * opts.alpha).max(1e-8));
    for (row, delta) in w.chunks_exact_mut(k).zip(rhs.chunks_exact_mut(k)) {
        solve(&lower, delta);
        for j in 0..k {
            row[j] += delta[j];
        }
    }
    let rtn = w.clone();
    let l = chol(gram, k, (mean * opts.gptq_damp).max(1e-8));
    let mut inv = vec![0.; k * k];
    for (j, col) in inv.chunks_exact_mut(k).enumerate() {
        col[j] = 1.;
        solve(&l, col);
    }
    let ut = chol(inv, k, 0.);
    for i in (0..k).step_by(128) {
        let end = k.min(i + 128);
        let mut gain = vec![0.; k * k];
        for j in end..k {
            for t in (i..end).rev() {
                let mut a = ut[j * k + t];
                for r in t + 1..end {
                    a -= ut[r * k + t] * gain[r * k + j];
                }
                gain[t * k + j] = a / ut[t * k + t];
            }
        }
        for row in w.chunks_exact_mut(k) {
            let (n, s) = pack(&row[i..end]);
            let q = unpack(&n, &s);
            for j in end..k {
                for t in i..end {
                    row[j] += (q[t - i] - row[t]) * gain[t * k + j];
                }
            }
        }
    }
    (w, rtn)
}
#[test]
fn curves_refit_and_block128_vs_fp64() -> Result<()> {
    let gpu = ReapPpSolver::new(&CudaContext::new(0)?)?;
    let (h, k, lat) = (320, 288, 32);
    let mut seed = 123u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 56) as u8
    };
    let n1: Vec<_> = (0..h * lat / 2).map(|_| random()).collect();
    let n2: Vec<_> = (0..h * lat / 2).map(|_| random()).collect();
    let s = vec![123u8; h * lat / 32];
    let w1 = unpack(&n1, &s);
    let w2 = unpack(&n2, &s);
    for (m, rank_deficient, damp) in [(91, false, 0.5), (353, false, 0.15), (97, true, 0.25)] {
        let mut x: Vec<u16> = (0..m * lat)
            .map(|_| bf((random() as i32 % 15 - 7) as f32 / 4.))
            .collect();
        if rank_deficient {
            for i in 8 * lat..x.len() {
                x[i] = x[i % (8 * lat)];
            }
        }
        let g: Vec<f32> = (0..m).map(|i| ((i % 7) + 1) as f32 / 8.).collect();
        let input = ExpertInput {
            lat,
            hidden: h,
            w1_nib: &n1,
            w1_sc: &s,
            w2_nib: &n2,
            w2_sc: &s,
            x_bf16: &x,
            g_f32: &g,
            clamp_scale: 16.,
        };
        let mut z = project(
            &x.iter().map(|&v| f(v) as f64).collect::<Vec<_>>(),
            &w1,
            lat,
        );
        for (i, v) in z.iter_mut().enumerate() {
            *v = (act(*v as f32) * g[i / h]) as f64;
        }
        let y = project(&z, &w2, h);
        let norm = |a: &[f64], j| {
            a.iter()
                .skip(j)
                .step_by(h)
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt()
        };
        let scores: Vec<_> = (0..h)
            .map(|j| (norm(&z, j) + 1e-9 * sq(&w1[j * lat..(j + 1) * lat]).sqrt()) * norm(&w2, j))
            .collect();
        let mut perm: Vec<_> = (0..h).collect();
        perm.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let widths = [64, 160, k, h];
        let curve = gpu.score_expert_curves(input, &widths)?;
        let near =
            |a: f64, b: f64| assert!((a - b).abs() <= (1e-4 * b).max(1e-9), "{m}: {a} vs {b}");
        near(curve.y_sq, sq(&y));
        near(
            curve.reap_score,
            y.chunks_exact(lat).map(|r| sq(r).sqrt()).sum(),
        );
        for (i, &width) in widths.iter().enumerate() {
            let pred = project(
                &gather(&z, h, &perm[..width]),
                &gather(&w2, h, &perm[..width]),
                width,
            );
            near(curve.err_del[i], diff_sq(&pred, &y));
        }
        for opts in [
            RefitOptions {
                do_chol: false,
                ..Default::default()
            },
            RefitOptions {
                min_cal_toks: m + 1,
                ..Default::default()
            },
            RefitOptions {
                max_refit_width: k - 32,
                ..Default::default()
            },
        ] {
            let (idx, n, sc, applied) = gpu.prune_and_refit_expert(input, k, &opts)?;
            let mut expected = perm[..k].to_vec();
            expected.sort_unstable();
            assert!(!applied);
            assert_eq!(idx, expected);
            assert_eq!((n, sc), pack(&gather(&w2, h, &expected)));
        }
        let opts = RefitOptions {
            gptq_damp: damp,
            ..Default::default()
        };
        let (idx, n, sc, applied) = gpu.prune_and_refit_expert(input, k, &opts)?;
        assert!(applied);
        assert_eq!(idx, &perm[..k]);
        let zs = gather(&z, h, &idx);
        let (expected, rtn) = refit(&zs, &y, gather(&w2, h, &idx), k, &opts);
        let (en, es) = pack(&expected);
        let actual = unpack(&n, &sc);
        let reference = unpack(&en, &es);
        let relative = diff_sq(&actual, &reference) / sq(&reference);
        assert!(relative < 1e-4, "m={m} relative squared W error {relative}");
        let (rn, rs) = pack(&rtn);
        let err = |w: &[f64]| diff_sq(&project(&zs, w, k), &y);
        let baseline = err(&unpack(&rn, &rs));
        eprintln!(
            "m={m}, rank deficient={rank_deficient}, GPTQ {}, ActOrder RTN {baseline}, relative squared error {relative}",
            err(&actual)
        );
        if !rank_deficient {
            assert!(err(&actual) < baseline);
        }
        let (idx, n, sc, applied) = gpu.prune_and_refit_expert(
            input,
            k,
            &RefitOptions {
                do_gptq: false,
                ..opts
            },
        )?;
        assert!(applied && idx.is_sorted());
        let zs = gather(&z, h, &idx);
        let (_, rtn) = refit(&zs, &y, gather(&w2, h, &idx), k, &opts);
        let (rn, rs) = pack(&rtn);
        assert!(diff_sq(&unpack(&n, &sc), &unpack(&rn, &rs)) / sq(&rtn) < 1e-4);
    }
    // Duplicate, nonzero columns with a ridge below the FP32 ULP force a
    // positive potrf info. Recompute in FP64 without perturbing equal W2 rows.
    let repeated = vec![0x22u8; h * lat / 2];
    let singular = ExpertInput {
        lat,
        hidden: h,
        w1_nib: &repeated,
        w1_sc: &s,
        w2_nib: &repeated,
        w2_sc: &s,
        x_bf16: &[0x3f80; 32 * 32],
        g_f32: &[1.; 32],
        clamp_scale: 16.,
    };
    let ridge = RefitOptions {
        alpha: 0.,
        gptq_damp: 0.,
        ..Default::default()
    };
    let (idx, n, sc, applied) = gpu.prune_and_refit_expert(singular, k, &ridge)?;
    assert!(applied && idx.is_sorted());
    assert!(unpack(&n, &sc).iter().all(|v| v.is_finite() && *v > 0.));
    let cold = ExpertInput {
        x_bf16: &[],
        g_f32: &[],
        ..singular
    };
    let (idx, _, _, applied) = gpu.prune_and_refit_expert(cold, k, &ridge)?;
    assert!(!applied);
    assert_eq!(idx, (0..k).collect::<Vec<_>>());
    assert_eq!(gpu.score_expert_curves(cold, &[k, h])?.err_del, [0., 0.]);
    // Degenerate Gram goes through the FP64 retry, with deterministic static ties.
    let zero = vec![0; h * lat / 2];
    let input = ExpertInput {
        lat,
        hidden: h,
        w1_nib: &zero,
        w1_sc: &s,
        w2_nib: &n2,
        w2_sc: &s,
        x_bf16: &[0; 32 * 32],
        g_f32: &[1.; 32],
        clamp_scale: 16.,
    };
    let (idx, n, sc, applied) = gpu.prune_and_refit_expert(input, k, &RefitOptions::default())?;
    assert!(applied);
    assert_eq!(idx, (0..k).collect::<Vec<_>>());
    assert_eq!((n, sc), pack(&gather(&w2, h, &idx)));
    Ok(())
}
