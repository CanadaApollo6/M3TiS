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

// Independent, exhaustive per-group search for the weighted FP4 reference.
fn weighted_block(row: &[f64], diag: &[f64], mx8: bool) -> Vec<f64> {
    if mx8 {
        return round_mx(row, true);
    }
    let peak = row.iter().map(|&v| (v as f32).abs()).fold(0., f32::max);
    let base = ((peak.to_bits() >> 23) as i32 - 2).clamp(1, 254);
    let mut best = (f64::INFINITY, Vec::new());
    for offset in [0, -1, 1] {
        let scale = f32::from_bits(((base + offset).clamp(1, 254) as u32) << 23);
        let q = row
            .iter()
            .map(|&value| {
                let code = m3tis_format::mxfp4::quantize_e2m1_rne(value as f32 / scale);
                let v = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(code & 7) as usize] * f64::from(scale);
                if code & 8 == 0 { v } else { -v }
            })
            .collect::<Vec<_>>();
        let cost = q
            .iter()
            .zip(row)
            .zip(diag)
            .map(|((&v, &x), &d)| d * (v - x).powi(2))
            .sum::<f64>();
        if cost < best.0 {
            best = (cost, q);
        }
    }
    best.1
}

fn refit_reference(
    z: &[f64],
    y: &[f64],
    mut w: Vec<f64>,
    k: usize,
    opts: &RefitOptions,
    mx8: bool,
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
    let lower = chol(gram.clone(), k, (mean * opts.alpha.unwrap()).max(1e-8));
    for (row, delta) in w.chunks_exact_mut(k).zip(rhs.chunks_exact_mut(k)) {
        solve(&lower, delta);
        for j in 0..k {
            row[j] += delta[j];
        }
    }
    let diag: Vec<_> = gram.iter().step_by(k + 1).copied().collect();
    let mut rtn = w.clone();
    for row in rtn.chunks_exact_mut(k) {
        for (group, d) in row.chunks_exact_mut(32).zip(diag.chunks_exact(32)) {
            group.copy_from_slice(&weighted_block(group, d, mx8));
        }
    }
    let l = chol(gram, k, (mean * opts.gptq_damp).max(1e-8));
    let mut inv = vec![0.; k * k];
    for (j, col) in inv.chunks_exact_mut(k).enumerate() {
        col[j] = 1.;
        solve(&l, col);
    }
    let ut = chol(inv, k, 0.);
    for i in (0..k).step_by(32) {
        let end = k.min(i + 32);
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
            let q = weighted_block(&row[i..end], &diag[i..end], mx8);
            for j in end..k {
                for t in i..end {
                    row[j] += (q[t - i] - row[t]) * gain[t * k + j];
                }
            }
            row[i..end].copy_from_slice(&q);
        }
    }
    (w, rtn)
}
// The packed reference must beat the actual sorted RTN slice, including
// regrouping, and pass the Frobenius guard before its ActOrder may be used.
fn check_refit(
    z: &[f64],
    w: &[f64],
    h: usize,
    order: &[usize],
    opts: &RefitOptions,
    mx8: bool,
    packed: &(Vec<usize>, Vec<u8>, Vec<u8>, bool),
) {
    let (keep, n, sc, applied) = packed;
    let k = keep.len();
    let y = project(z, w, h);
    let mut sorted = order[..k].to_vec();
    sorted.sort_unstable();
    let slice = round_mx(&gather(w, h, &sorted), mx8);
    let slice_loss = diff_sq(&project(&gather(z, h, &sorted), &slice, k), &y);
    let indices = if opts.do_gptq { &order[..k] } else { &sorted };
    let zs = gather(z, h, indices);
    let (gptq, rtn) = refit_reference(&zs, &y, gather(w, h, indices), k, opts, mx8);
    let reference = if opts.do_gptq { gptq } else { rtn };
    let ref_loss = diff_sq(&project(&zs, &reference, k), &y);
    let accept = ref_loss < slice_loss && sq(&reference) <= 1.35_f64.powi(2) * sq(&slice);
    assert_eq!(*applied, accept, "slice={slice_loss}, reference={ref_loss}");
    let actual = if mx8 { unpack8(n, sc) } else { unpack(n, sc) };
    if accept {
        assert_eq!(keep, indices);
        assert!(diff_sq(&actual, &reference) < 1e-4 * sq(&reference));
        assert!(diff_sq(&project(&zs, &actual, k), &y) < slice_loss);
    } else {
        assert_eq!(keep, &sorted);
        assert_eq!(actual, slice);
    }
}

#[test]
fn curves_refit_and_block32_vs_fp64() -> Result<()> {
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
        let curve = gpu.score_curves(
            ExpertBatch::Mistral(input),
            &widths,
            &RefitOptions {
                do_chol: false,
                ..Default::default()
            },
        )?;
        let fitted = gpu.score_expert_curves(input, &widths)?;
        for (&loss, &deleted) in fitted.err_del.iter().zip(&curve.err_del) {
            assert!(loss <= deleted && (deleted == 0. || loss > 0.));
        }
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
                min_cal_toks: (m + 1) as f64,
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
        for do_gptq in [true, false] {
            let opts = RefitOptions {
                alpha: Some(0.5),
                gptq_damp: damp,
                do_gptq,
                ..Default::default()
            };
            let packed = gpu.prune_and_refit_expert(input, k, &opts)?;
            check_refit(&z, &w2, h, &perm, &opts, false, &packed);
        }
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
        alpha: Some(0.),
        gptq_damp: 0.,
        ..Default::default()
    };
    let retried = gpu.pack_expert(
        ExpertBatch::Mistral(singular),
        k,
        false,
        &ridge,
        Rows::default(),
        false,
    )?;
    assert!(retried.fp64_retries > 0 && retried.keep.is_sorted());
    assert!(
        unpack(&retried.data, &retried.scales)
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
    );
    let cold = ExpertInput {
        x_bf16: &[],
        g_f32: &[],
        ..singular
    };
    let (idx, _, _, applied) = gpu.prune_and_refit_expert(cold, k, &ridge)?;
    assert!(!applied);
    assert_eq!(idx, (0..k).collect::<Vec<_>>());
    assert_eq!(gpu.score_expert_curves(cold, &[k, h])?.err_del, [0., 0.]);
    // The all-zero Gram ties the slice, so the packed candidate must be rejected.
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
    assert!(!applied);
    assert_eq!(idx, (0..k).collect::<Vec<_>>());
    assert_eq!((n, sc), pack(&gather(&w2, h, &idx)));
    Ok(())
}

#[test]
fn ernie55_solver_input_validation_cpu() {
    let nib = [0u8; 32 * 96 / 2];
    let sc = [127; 96];
    let input = ErnieExpertInput {
        lat: 32,
        inter: 96,
        w_gate_nib: &nib,
        w_gate_sc: &sc,
        w_up_nib: &nib,
        w_up_sc: &sc,
        w_down_nib: &nib,
        w_down_sc: &sc,
        x_bf16: &[0; 32],
        g_f32: &[1.],
        beta: 4.,
        linear_beta: 25.,
    };
    input.validate(&[32, 96]).unwrap();
    for widths in [&[][..], &[0], &[48], &[128]] {
        assert!(input.validate(widths).is_err());
    }
    for malformed in [
        ErnieExpertInput {
            w_gate_sc: &[255; 96],
            ..input
        },
        ErnieExpertInput {
            w_up_nib: &nib[1..],
            ..input
        },
        ErnieExpertInput {
            w_down_sc: &sc[1..],
            ..input
        },
        ErnieExpertInput { beta: 0., ..input },
        ErnieExpertInput {
            linear_beta: f32::INFINITY,
            ..input
        },
        ErnieExpertInput {
            g_f32: &[f32::NAN],
            ..input
        },
        ErnieExpertInput {
            x_bf16: &[0; 31],
            ..input
        },
        ErnieExpertInput {
            x_bf16: &[0x7fc0; 32],
            ..input
        },
    ] {
        assert!(malformed.validate(&[32]).is_err());
    }
}

// Route-weighted SiTU and the static prior, independently evaluated in FP64.
// Round once at the same BF16 boundary as the inference intermediate.
fn ernie_reference(input: ErnieExpertInput<'_>) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
    let (lat, h) = (input.lat, input.inter);
    let x: Vec<_> = input.x_bf16.iter().map(|&x| f(x) as f64).collect();
    let gate = unpack(input.w_gate_nib, input.w_gate_sc);
    let up = unpack(input.w_up_nib, input.w_up_sc);
    let down = unpack(input.w_down_nib, input.w_down_sc);
    let (b, l) = (input.beta as f64, input.linear_beta as f64);
    let z: Vec<_> = project(&x, &gate, lat)
        .into_iter()
        .zip(project(&x, &up, lat))
        .enumerate()
        .map(|(i, (g, u))| {
            let s = b * (g / b).tanh() / (1. + (-g).exp()) * (l * (u / l).tanh());
            f(bf(s as f32)) as f64 * input.g_f32[i / h] as f64
        })
        .collect();
    let perm = gated_order(lat, h, &gate, &up, &down, &z);
    (z, down, perm)
}

fn gated_order(
    lat: usize,
    h: usize,
    gate: &[f64],
    up: &[f64],
    down: &[f64],
    z: &[f64],
) -> Vec<usize> {
    let norm = |a: &[f64], j| {
        a.iter()
            .skip(j)
            .step_by(h)
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt()
    };
    let scores: Vec<_> = (0..h)
        .map(|j| {
            let row = j * lat..(j + 1) * lat;
            let prior = (sq(&gate[row.clone()]) + sq(&up[row])).sqrt() * norm(down, j);
            if z.is_empty() {
                prior
            } else {
                norm(z, j) * norm(down, j) + 1e-9 * prior
            }
        })
        .collect();
    let mut perm: Vec<_> = (0..h).collect();
    perm.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    perm
}

fn ernie_fixture<T>(test: impl FnOnce(ErnieExpertInput<'_>) -> T) -> T {
    let (lat, h, m) = (32, 224, 91);
    let mut seed = 123u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 56) as u8
    };
    let [gate, up, down] =
        std::array::from_fn(|_| (0..h * lat / 2).map(|_| random()).collect::<Vec<_>>());
    let x: Vec<_> = (0..m * lat)
        .map(|_| bf((i32::from(random()) % 15 - 7) as f32 / 4.))
        .collect();
    let g: Vec<_> = (0..m).map(|i| (i % 8) as f32 / 8.).collect();
    let input = ErnieExpertInput {
        lat,
        inter: h,
        w_gate_nib: &gate,
        w_gate_sc: &[123; 224],
        w_up_nib: &up,
        w_up_sc: &[125; 224],
        w_down_nib: &down,
        w_down_sc: &[122; 224],
        x_bf16: &x,
        g_f32: &g,
        beta: 4.,
        linear_beta: 25.,
    };
    test(input)
}

#[test]
fn ernie55_situ_curves_refit_and_block32_vs_fp64() -> Result<()> {
    let gpu = ReapPpSolver::new(&CudaContext::new(0)?)?;
    ernie_fixture(|input| {
        let (lat, h, k) = (input.lat, input.inter, 160);
        let opts = RefitOptions {
            alpha: Some(0.5),
            gptq_damp: 0.25,
            ..Default::default()
        };
        let (z, w, perm) = ernie_reference(input);
        assert!(z[..h].iter().all(|&a| a == 0.));
        assert!(!perm[..k].is_sorted());
        let y = project(&z, &w, h);
        let widths = [32, 96, k, h];
        let curves = gpu.score_curves(
            ExpertBatch::Ernie(input),
            &widths,
            &RefitOptions {
                do_chol: false,
                ..Default::default()
            },
        )?;
        let near = |a: f64, b: f64| assert!((a - b).abs() <= (b * 1e-4).max(1e-9), "{a} vs {b}");
        near(curves.y_sq, sq(&y));
        near(
            curves.reap_score,
            y.chunks_exact(lat).map(|r| sq(r).sqrt()).sum(),
        );
        for (&width, err) in widths.iter().zip(curves.err_del) {
            let keep = &perm[..width];
            let pred = project(&gather(&z, h, keep), &gather(&w, h, keep), width);
            near(err, diff_sq(&pred, &y));
        }
        for do_gptq in [true, false] {
            let opts = RefitOptions { do_gptq, ..opts };
            let packed = gpu.prune_and_refit_ernie_expert(input, k, &opts)?;
            check_refit(&z, &w, h, &perm, &opts, false, &packed);
        }
        let (idx, n, s, applied) = gpu.prune_and_refit_ernie_expert(input, h, &opts)?;
        assert!(!applied);
        assert_eq!(idx, (0..h).collect::<Vec<_>>());
        assert_eq!(n, input.w_down_nib);
        assert_eq!(s, input.w_down_sc);

        let zero = vec![0; input.w_down_nib.len()];
        for cold in [
            ErnieExpertInput {
                x_bf16: &[],
                g_f32: &[],
                ..input
            },
            ErnieExpertInput {
                x_bf16: &[],
                g_f32: &[],
                w_down_nib: &zero,
                ..input
            },
        ] {
            let (_, w, mut expected) = ernie_reference(cold);
            expected.truncate(96);
            expected.sort_unstable();
            let (idx, n, s, applied) = gpu.prune_and_refit_ernie_expert(cold, 96, &opts)?;
            assert!(!applied);
            assert_eq!(idx, expected);
            assert_eq!((n, s), pack(&gather(&w, h, &idx)));
            assert_eq!(
                gpu.score_ernie_expert_curves(cold, &widths)?.err_del,
                [0.; 4]
            );
        }
        Ok(())
    })
}

// Independent E4M3 reference. Search the finite codebook, preferring even ties.
fn e4m3(q: u8) -> f64 {
    let mag = q & 127;
    let x = match mag {
        127 => 0.,
        0..8 => f64::from(mag) / 512.,
        _ => f64::from(8 + (mag & 7)) * 2f64.powi(i32::from(mag >> 3) - 10),
    };
    if q >= 128 { -x } else { x }
}

fn unpack8(codes: &[u8], sc: &[u8]) -> Vec<f64> {
    codes
        .iter()
        .enumerate()
        .map(|(i, &q)| e4m3(q) * 2f64.powi(i32::from(sc[i / 32]) - 127))
        .collect()
}

fn pack8(x: &[f64]) -> (Vec<u8>, Vec<u8>) {
    let levels: Vec<_> = (0..127).map(e4m3).collect();
    let mut data = vec![];
    let mut scales = vec![];
    for row in x.chunks_exact(32) {
        let max = row.iter().map(|v| (*v as f32).abs()).fold(0f32, f32::max);
        let exp = if max == 0. {
            -127
        } else {
            (f64::from(max).log2().floor() as i32 - 8).max(-127)
        };
        scales.push((exp + 127) as u8);
        for &v in row {
            let a = f64::from((v as f32).abs()) / 2f64.powi(exp);
            let hi = levels.partition_point(|&x| x < a).clamp(1, 126);
            let mid = (levels[hi - 1] + levels[hi]) / 2.;
            let mag = if a > mid || (a == mid && hi % 2 == 0) {
                hi
            } else {
                hi - 1
            };
            data.push(mag as u8 | if v.is_sign_negative() { 128 } else { 0 });
        }
    }
    (data, scales)
}

fn round_mx(x: &[f64], mx8: bool) -> Vec<f64> {
    if mx8 {
        let (n, s) = pack8(x);
        unpack8(&n, &s)
    } else {
        let (n, s) = pack(x);
        unpack(&n, &s)
    }
}

fn deepseek_fixture<T>(test: impl FnOnce(DeepseekExpertInput<'_>) -> T) -> T {
    ernie_fixture(|src| {
        let convert = |n, s| pack8(&unpack(n, s));
        let (gate, gs) = convert(src.w_gate_nib, src.w_gate_sc);
        let (up, us) = convert(src.w_up_nib, src.w_up_sc);
        let (down, ds) = convert(src.w_down_nib, src.w_down_sc);
        test(DeepseekExpertInput {
            h: src.lat,
            inter: src.inter,
            in_mxfp8: true,
            w_gate_data: &gate,
            w_gate_sc: &gs,
            w_up_data: &up,
            w_up_sc: &us,
            w_down_data: &down,
            w_down_sc: &ds,
            x_bf16: src.x_bf16,
            g_f32: src.g_f32,
            limit: 1.25,
        })
    })
}

fn deepseek_reference(input: DeepseekExpertInput<'_>) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
    let (d, h) = (input.h, input.inter);
    let x: Vec<_> = input.x_bf16.iter().map(|&v| f(v) as f64).collect();
    let gate = unpack8(input.w_gate_data, input.w_gate_sc);
    let up = unpack8(input.w_up_data, input.w_up_sc);
    let down = unpack8(input.w_down_data, input.w_down_sc);
    let lim = input.limit as f64;
    let z: Vec<_> = project(&x, &gate, d)
        .into_iter()
        .zip(project(&x, &up, d))
        .enumerate()
        .map(|(i, (g, u))| {
            let mut g = f(bf(g as f32)) as f64;
            let mut u = f(bf(u as f32)) as f64;
            if lim > 0. {
                g = g.min(lim);
                u = u.clamp(-lim, lim);
            }
            f(bf(
                (g / (1. + (-g).exp()) * u * input.g_f32[i / h] as f64) as f32
            )) as f64
        })
        .collect();
    let order = gated_order(d, h, &gate, &up, &down, &z);
    (z, down, order)
}

fn mx8_boundaries() -> Vec<f64> {
    let mut v = vec![0.; 96];
    v[..10].copy_from_slice(&[
        448.,
        -511.,
        1.0625,
        -1.1875,
        0.5 / 512.,
        1.5 / 512.,
        7.5 / 512.,
        -0.,
        0.015625,
        256.,
    ]);
    v[32] = 2f64.powi(-127);
    v
}

#[test]
fn deepseek_mxfp8_rounding_validation_and_reference_cpu() {
    assert_eq!(
        unpack8(&[0x7f, 0xff, 0x7e, 0xfe], &[127]),
        [0., 0., 448., -448.]
    );
    let (data, sc) = pack8(&mx8_boundaries());
    assert_eq!(sc, [127, 0, 0]);
    assert_eq!(data[..10], [126, 254, 56, 186, 0, 2, 8, 128, 8, 120]);
    assert_eq!(data[32], 56);
    deepseek_fixture(|x| {
        x.validate(&[32, 160, 224]).unwrap();
        for bad in [
            DeepseekExpertInput {
                in_mxfp8: false,
                ..x
            },
            DeepseekExpertInput {
                w_down_sc: &[255; 224],
                ..x
            },
            DeepseekExpertInput {
                w_gate_data: &[],
                ..x
            },
            DeepseekExpertInput {
                limit: f32::NAN,
                ..x
            },
            DeepseekExpertInput { h: usize::MAX, ..x },
            DeepseekExpertInput { x_bf16: &[], ..x },
        ] {
            assert!(bad.validate(&[32]).is_err());
        }
        for k in [0, 33, 256] {
            assert!(x.validate(&[k]).is_err());
        }
    });
}

#[test]
#[ignore = "requires CUDA"]
fn deepseek_swiglu_mxfp8_to_mxfp4_and_mxfp8_vs_fp64() -> Result<()> {
    let gpu = ReapPpSolver::new(&CudaContext::new(0)?)?;
    let bytes: Vec<_> = (0..=255).collect();
    let dec = gpu.dequant_mx(&bytes, &[127; 8], true)?;
    assert_eq!(
        gpu.download::<f32>(&dec, 256)?
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>(),
        unpack8(&bytes, &[127; 8])
    );
    let x = mx8_boundaries();
    let buf = gpu.upload(&x.iter().map(|v| *v as f32).collect::<Vec<_>>())?;
    assert_eq!(gpu.quant_mx(&buf, 3, 32, None, true)?, pack8(&x));
    assert!(
        gpu.quant_mx(&gpu.upload(&[f32::INFINITY; 32])?, 1, 32, None, true)
            .is_err()
    );
    deepseek_fixture(|input| {
        let (d, h, k) = (input.h, input.inter, 160);
        let (z, w, order) = deepseek_reference(input);
        let y = project(&z, &w, h);
        let widths = [32, 96, k, h];
        let curves = gpu.score_curves(
            ExpertBatch::Deepseek(input),
            &widths,
            &RefitOptions {
                do_chol: false,
                ..Default::default()
            },
        )?;
        // The fixture starts with exactly representable FP4 values. Exercise
        // the native FP4 path against the same projections and routes.
        let (gate4, gs4) = pack(&unpack8(input.w_gate_data, input.w_gate_sc));
        let (up4, us4) = pack(&unpack8(input.w_up_data, input.w_up_sc));
        let (down4, ds4) = pack(&w);
        let native = DeepseekExpertInput {
            in_mxfp8: false,
            w_gate_data: &gate4,
            w_gate_sc: &gs4,
            w_up_data: &up4,
            w_up_sc: &us4,
            w_down_data: &down4,
            w_down_sc: &ds4,
            ..input
        };
        let fp4_curves = gpu.score_curves(
            ExpertBatch::Deepseek(native),
            &widths,
            &RefitOptions {
                do_chol: false,
                ..Default::default()
            },
        )?;
        assert_eq!(fp4_curves.y_sq, curves.y_sq);
        assert_eq!(fp4_curves.reap_score, curves.reap_score);
        assert_eq!(fp4_curves.err_del, curves.err_del);
        let near = |a: f64, b: f64| assert!((a - b).abs() <= (b * 1e-4).max(1e-9), "{a} vs {b}");
        near(curves.y_sq, sq(&y));
        near(
            curves.reap_score,
            y.chunks_exact(d).map(|r| sq(r).sqrt()).sum(),
        );
        for (&width, err) in widths.iter().zip(curves.err_del) {
            let ids = &order[..width];
            near(
                err,
                diff_sq(
                    &y,
                    &project(&gather(&z, h, ids), &gather(&w, h, ids), width),
                ),
            );
        }
        let opts = RefitOptions {
            alpha: Some(0.5),
            ..Default::default()
        };
        for mx8 in [true, false] {
            let packed = gpu.prune_and_refit_deepseek_expert(input, k, mx8, &opts)?;
            check_refit(&z, &w, h, &order, &opts, mx8, &packed);
            if !mx8 {
                let native_out = gpu.prune_and_refit_deepseek_expert(native, k, false, &opts)?;
                assert_eq!(native_out, packed);
            }
            let (_, n, s, applied) = gpu.prune_and_refit_deepseek_expert(input, h, mx8, &opts)?;
            assert!(!applied);
            if mx8 {
                assert_eq!(n, input.w_down_data);
                assert_eq!(s, input.w_down_sc);
            } else {
                assert_eq!((n, s), pack(&w));
            }
        }
        let gate = unpack8(input.w_gate_data, input.w_gate_sc);
        let rows = &order[..k];
        let gathered: Vec<_> = rows
            .iter()
            .flat_map(|&i| gate[i * d..(i + 1) * d].iter().copied())
            .collect();
        let (mut n, s) = pack(&gathered);
        n.extend(s);
        assert_eq!(
            gpu.requant_mxfp8_rows_to_mxfp4(input.w_gate_data, input.w_gate_sc, rows, d)?,
            n
        );
        let cold = DeepseekExpertInput {
            x_bf16: &[],
            g_f32: &[],
            ..input
        };
        let (_, _, mut prior) = deepseek_reference(cold);
        prior.truncate(k);
        prior.sort_unstable();
        let (keep, n, s, applied) = gpu.prune_and_refit_deepseek_expert(cold, k, false, &opts)?;
        assert!(!applied);
        assert_eq!(keep, prior);
        assert_eq!((n, s), pack(&gather(&w, h, &keep)));
        Ok(())
    })
}

#[test]
#[ignore = "requires CUDA"]
fn streamed_gram_dual_primal_and_isolated_holdout() -> Result<()> {
    let solver = ReapPpSolver::new(&CudaContext::new(0)?)?;
    let (lat, h, k) = (32, 96, 64);
    let nib = vec![0x22; lat * h / 2];
    let scales = vec![124; lat * h / 32];
    let g = vec![1.; stream::TILE + 17];
    let x = vec![bf(0.25); lat * g.len()];
    let batch = |m| {
        ExpertBatch::Mistral(ExpertInput {
            lat,
            hidden: h,
            w1_nib: &nib,
            w1_sc: &scales,
            w2_nib: &nib,
            w2_sc: &scales,
            g_f32: &g[..m],
            x_bf16: &x[..m * lat],
            clamp_scale: 16.,
        })
    };
    let opts = RefitOptions {
        alpha: Some(0.08),
        ..Default::default()
    };
    for m in [32, g.len()] {
        let curve = solver.score_curves(batch(m), &[k, h], &opts)?;
        assert_eq!(curve.err_del[1], 0.);
        assert!(curve.y_sq > 0. && curve.err_del[0] > 0.);
        let ratio = curve.err_del[0] / curve.y_sq;
        // With identical features the regularized objective has a scalar solution.
        let expected = ((h - k) as f64 / h as f64).powi(2) * 0.08 / (k as f64 + 0.08);
        assert!((ratio - expected).abs() < 1e-6);
    }
    let mut candidate = None;
    for gate in [1., 32.] {
        let other = Rows {
            x: &x[..lat],
            g: &[gate],
        };
        let pack = solver.pack_expert(batch(32), k, false, &opts, other, true)?;
        assert_eq!(pack.holdout.eval_rows, 1);
        assert!(pack.holdout.y_sq > 0. && pack.holdout.slice_err_sq > 0.);
        let this = (pack.keep, pack.data, pack.scales, pack.decision);
        if let Some(prev) = candidate {
            assert_eq!(prev, this);
        }
        candidate = Some(this);
    }
    // Production validation with >= min_cal_toks effective samples tunes ridge cleanly.
    let validation = batch(32).rows();
    let tuned = solver.pack_expert(batch(32), k, false, &RefitOptions::default(), validation, false)?;
    let fixed = solver.pack_expert(batch(32), k, false, &opts, validation, false)?;
    assert_eq!(tuned.keep.len(), k);
    assert_eq!(fixed.keep.len(), k);
    Ok(())
}
