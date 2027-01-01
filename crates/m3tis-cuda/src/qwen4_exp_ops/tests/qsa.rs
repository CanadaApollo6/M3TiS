use super::*;
use crate::exl3::{Codebook, InputDType};
use crate::exl3_dense::{Exl3DenseKernels, Exl3DenseScratch, Exl3Weight};
use m3tis_format::exl3_ref::{Exl3Codebook, reference_exl3_matvec_cb};

#[test]
fn index_projection_fp16_matches_cpu() {
    let Ok(ctx) = CudaContext::new(0) else { return };
    let stream = ctx.stream().unwrap();
    let (k, n, k2) = (2560, 640, 6);
    let mut seed = 518u32;
    let trellis: Vec<u8> = (0..k * n * k2 / 16)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        })
        .collect();
    let suh = vec![0x3400u16; k];
    let svh = vec![0x3400u16; n];
    let x: Vec<f32> = (0..k)
        .map(|i| ((i * 13 % 157) as f32 - 78.) / 128.)
        .collect();
    let expected = reference_exl3_matvec_cb(&x, &trellis, k2, &suh, &svh, k, n, Exl3Codebook::Mul1);
    let w = Exl3Weight {
        trellis: upload(&ctx, &stream, &trellis),
        suh: upload(&ctx, &stream, &suh),
        svh: upload(&ctx, &stream, &svh),
        k,
        n,
        k2: k2 as i32,
        cb: Codebook::Mul1,
    };
    let scratch = Exl3DenseScratch::alloc(&ctx, 9, k).unwrap();
    let dense = Exl3DenseKernels::load(&ctx).unwrap();
    for rows in [1, 9] {
        let input = upload(&ctx, &stream, &x.repeat(rows));
        let output = ctx.alloc_device(rows * n * 2).unwrap();
        dense
            .linear_exl3_typed(
                &stream,
                &scratch,
                input.ptr(),
                k,
                InputDType::F32,
                &w,
                output.ptr(),
                n,
                rows,
                InputDType::F16,
            )
            .unwrap();
        let actual = read::<u16>(&stream, &output);
        for row in actual.chunks_exact(n) {
            let diff: f32 = row
                .iter()
                .zip(&expected)
                .map(|(&a, b)| (f16_to_f32(a) - b).powi(2))
                .sum();
            let norm: f32 = expected.iter().map(|x| x * x).sum();
            assert!((diff / norm).sqrt() < 0.005);
        }
    }
}

fn half_data(i: usize) -> u16 {
    let z = (i as u32)
        .wrapping_mul(2654435761)
        .rotate_left(13)
        .wrapping_mul(2246822519);
    ((z >> 16) as u16 & 0x83ff) | 0x3800
}

#[test]
fn index_pool_norm_rope_across_partial_block() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen4ExpOps::load(&c).unwrap();
    let weights: Vec<f32> = (0..128).map(|i| (i as f32 - 64.) / 128.).collect();
    let qw = upload(&c, &s, &weights);
    let kw = upload(&c, &s, &weights.iter().rev().copied().collect::<Vec<_>>());
    let data: Vec<u16> = (0..9 * 640).map(half_data).collect();
    let projection = upload(&c, &s, &data);
    let q = c.alloc_device(9 * 512 * 2).unwrap();
    let raw = c.alloc_device(9 * 128 * 2).unwrap();
    let pooled = upload(&c, &s, &vec![0x7e00u16; 3 * 128]);
    for (pos, rows) in [(0, 3), (3, 1), (4, 5)] {
        op.index_update(
            &s,
            projection.at(pos * 640 * 2),
            qw.ptr(),
            kw.ptr(),
            q.at(pos * 512 * 2),
            raw.ptr(),
            pooled.ptr(),
            pos,
            rows,
        )
        .unwrap();
        assert!(
            read::<u16>(&s, &pooled)[(pos + rows) / 4 * 128..]
                .iter()
                .all(|&v| v == 0x7e00)
        );
    }
    let check = |values: &[f32], w: &[f32], pos: usize, out: &[u16]| {
        let rms = (values.iter().map(|x| x * x).sum::<f32>() / 128. + 1e-6).sqrt();
        let norm: Vec<_> = values
            .iter()
            .zip(w)
            .map(|(x, w)| x / rms * (1. + w))
            .collect();
        for d in 0..128 {
            let (sn, cs) = (pos as f32 * 1e7f32.powf(-((d % 32) as f32) / 32.)).sin_cos();
            let expected = match d {
                0..32 => norm[d] * cs - norm[d + 32] * sn,
                32..64 => norm[d] * cs + norm[d - 32] * sn,
                _ => norm[d],
            };
            assert!((f16_to_f32(out[d]) - expected).abs() < 0.004);
        }
    };
    let raw_host = read::<u16>(&s, &raw);
    let q_host = read::<u16>(&s, &q);
    for t in 0..9 {
        assert_eq!(
            raw_host[t * 128..(t + 1) * 128],
            data[t * 640 + 512..(t + 1) * 640]
        );
        for h in 0..4 {
            let values: Vec<_> = data[t * 640 + h * 128..][..128]
                .iter()
                .copied()
                .map(f16_to_f32)
                .collect();
            check(&values, &weights, t, &q_host[(t * 4 + h) * 128..]);
        }
    }
    let pool_host = read::<u16>(&s, &pooled);
    for b in 0..2 {
        let mean: Vec<_> = (0..128)
            .map(|d| {
                (0..4)
                    .map(|j| f16_to_f32(raw_host[(b * 4 + j) * 128 + d]))
                    .sum::<f32>()
                    / 4.
            })
            .collect();
        check(
            &mean,
            &weights.iter().rev().copied().collect::<Vec<_>>(),
            b * 4,
            &pool_host[b * 128..],
        );
    }
}

#[test]
fn index_rope_rounds_after_rotation() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen4ExpOps::load(&c).unwrap();
    let ones = upload(&c, &s, &vec![0x3c00u16; 2 * 640]);
    let weights = upload(&c, &s, &[0f32; 128]);
    let queries = c.alloc_device(2 * 512 * 2).unwrap();
    let raw = c.alloc_device(2 * 128 * 2).unwrap();
    op.index_update(
        &s,
        ones.ptr(),
        weights.ptr(),
        weights.ptr(),
        queries.ptr(),
        raw.ptr(),
        0,
        0,
        2,
    )
    .unwrap();
    // Query one, dimension zero: fp16(cos(1) - sin(1)). Rounding sin and cos first loses two ULPs.
    assert_eq!(read::<u16>(&s, &queries)[512], 0xb4d2);
}

// Index RoPE near the 32,768 ceiling against an fp64 oracle that keeps exllamav3's fp32 semantics
// (fp32 inverse frequency, fp32 position product). A 1-ulp frequency error grows with position.
#[test]
fn index_rope_frequencies_hold_at_long_positions() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen4ExpOps::load(&c).unwrap();
    let (pos, rows) = (32_704, 64);
    let ones = upload(&c, &s, &vec![0x3c00u16; rows * 640]);
    let weights = upload(&c, &s, &[0f32; 128]);
    let queries = c.alloc_device(rows * 512 * 2).unwrap();
    let raw = c.alloc_device((pos + rows) * 128 * 2).unwrap();
    let pooled = c.alloc_device((pos + rows) / 4 * 128 * 2).unwrap();
    op.index_update(
        &s,
        ones.ptr(),
        weights.ptr(),
        weights.ptr(),
        queries.ptr(),
        raw.ptr(),
        pooled.ptr(),
        pos,
        rows,
    )
    .unwrap();
    let q = read::<u16>(&s, &queries);
    let mut worst = 0f64;
    for r in 0..rows {
        for d in 0..64 {
            let j = d % 32;
            let freq = 1f32 / 1e7f32.powf(j as f32 / 32.);
            let angle = ((pos + r) as f32 * freq) as f64;
            let exact = angle.cos() + if d < 32 { -angle.sin() } else { angle.sin() };
            // fp16 spacing at this magnitude, floored at 1/16 so near-zero values don't dominate.
            let ulp = 2f64.powi(exact.abs().max(0.0625).log2().floor() as i32 - 10);
            let err = (f16_to_f32(q[r * 512 + d]) as f64 - exact).abs() / ulp;
            worst = worst.max(err);
        }
    }
    println!("index RoPE worst error {worst:.4} fp16 ulp");
    assert!(worst < 0.6, "index RoPE off by {worst:.4} ulp at positions {pos}..{}", pos + rows);
}

#[test]
fn scores_selection_causal_and_tied() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen4ExpOps::load(&c).unwrap();
    let pos = 32_762;
    let rows = 6;
    let blocks = (pos + rows) / 4;
    let mut q: Vec<_> = (0..rows * 512).map(half_data).collect();
    q[..512].fill(0);
    let k: Vec<_> = (0..blocks * 128).map(|i| half_data(i + 117)).collect();
    let qd = upload(&c, &s, &q);
    let kd = upload(&c, &s, &k);
    let scores = c.alloc_device(rows * blocks * 4).unwrap();
    let ids = c.alloc_device(rows * 512 * 4).unwrap();
    op.index_update(&s, 0, 0, 0, 0, 0, 0, 0, 0).unwrap();
    op.index_select(&s, 0, 0, 0, 0, 0, 0).unwrap();
    op.index_select(&s, qd.ptr(), kd.ptr(), scores.ptr(), ids.ptr(), 0, 3)
        .unwrap();
    assert!(read::<i32>(&s, &ids)[..3 * 512].iter().all(|&id| id == -1));
    op.index_select(&s, qd.ptr(), kd.ptr(), scores.ptr(), ids.ptr(), pos, rows)
        .unwrap();
    let actual = read::<f32>(&s, &scores);
    let selected = read::<i32>(&s, &ids);
    for r in 0..rows {
        let mut cpu = Vec::new();
        for b in 0..(pos + r + 1) / 4 {
            let mut score = 0.;
            for h in 0..4 {
                let dot = (0..128)
                    .map(|d| {
                        f16_to_f32(q[(r * 4 + h) * 128 + d]) as f64
                            * f16_to_f32(k[b * 128 + d]) as f64
                    })
                    .sum::<f64>();
                score += dot.max(0.) / 128f64.sqrt();
            }
            assert!((f64::from(actual[r * blocks + b]) - score).abs() < 1e-5);
            cpu.push((b as i32, score));
        }
        cpu.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut want: Vec<_> = cpu[..512].iter().map(|v| v.0).collect();
        want.sort_unstable();
        assert_eq!(selected[r * 512..(r + 1) * 512], want);
    }
}

#[test]
fn sparse_gqa_matches_cpu_with_partial_tail() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen35Ops::load_fp16_attention(&c).unwrap();
    let (pos, rows) = (2051, 4);
    let cap = pos + rows;
    let q: Vec<_> = (0..rows * 24 * 256).map(half_data).collect();
    let gate: Vec<_> = (0..rows * 24 * 512).map(|i| half_data(i + 71)).collect();
    let k: Vec<_> = (0..cap * 512).map(|i| half_data(i + 17)).collect();
    let v: Vec<_> = (0..cap * 512)
        .map(|i| {
            if i / 512 < 16 || i / 512 >= pos {
                0x4800u16
            } else {
                half_data(i + 523)
            }
        })
        .collect();
    let ids: Vec<i32> = (0..rows)
        .flat_map(|r| (0..513).filter(move |&b| b != r as i32))
        .collect();
    let qd = upload(&c, &s, &q);
    let gd = upload(&c, &s, &gate);
    let kd = upload(&c, &s, &k);
    let vd = upload(&c, &s, &v);
    let id = upload(&c, &s, &ids);
    let out = c.alloc_device(q.len() * 2).unwrap();
    op.sparse_gqa(
        &s,
        qd.ptr(),
        gd.ptr(),
        kd.ptr(),
        vd.ptr(),
        out.ptr(),
        id.ptr(),
        rows,
        pos,
        cap,
    )
    .unwrap();
    let actual = read::<u16>(&s, &out);
    let parallel = c.alloc_device(out.len()).unwrap();
    let scores = c.alloc_device(rows * 24 * 2052 * 12).unwrap();
    op.sparse_gqa_parallel(
        &s, qd.ptr(), gd.ptr(), kd.ptr(), vd.ptr(), parallel.ptr(), id.ptr(),
        scores.ptr(), rows, pos, cap,
    ).unwrap();
    assert_eq!(actual, read::<u16>(&s, &parallel));

    // Exercise both KV heads and the GQA grouping boundary.
    for r in 0..rows {
        for h in [0, 11, 12, 23] {
            let mut den = 0.;
            let mut numerator = [0.; 3];
            for t in 0..=pos + r {
                if t / 4 == r {
                    continue;
                }
                let base = (t * 2 + h / 12) * 256;
                let dot = (0..256)
                    .map(|d| {
                        f16_to_f32(q[(r * 24 + h) * 256 + d]) as f64
                            * f16_to_f32(k[base + d]) as f64
                    })
                    .sum::<f64>();
                let weight = (dot / 16.).exp();
                den += weight;
                for (i, d) in [0, 71, 255].into_iter().enumerate() {
                    numerator[i] += weight * f16_to_f32(v[base + d]) as f64;
                }
            }
            for (i, d) in [0, 71, 255].into_iter().enumerate() {
                let round_half = |v: f64| {
                    let step = 2f64.powi((v.abs().log2().floor() as i32 - 10).max(-24));
                    (v / step).round_ties_even() * step
                };
                let gate_value = f16_to_f32(gate[(r * 24 + h) * 512 + 256 + d]);
                let e = round_half((-f64::from(gate_value)).exp());
                let sigmoid = round_half(1.0 / round_half(1.0 + e));
                let want = round_half(round_half(numerator[i] / den) * sigmoid);
                let got = f64::from(f16_to_f32(actual[(r * 24 + h) * 256 + d]));
                assert!(
                    (got - want).abs() < 1e-4,
                    "row {r} head {h} dim {d}: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn sparse_attention_uses_reference_fp16_sigmoid() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen35Ops::load_fp16_attention(&c).unwrap();
    let q = upload(&c, &s, &vec![0u16; 24 * 256]);
    let mut gate = vec![0u16; 24 * 512];
    // -12, -1, -0.75, -0.5, 0.5, 0.75, 1 and 12 in the interleaved gate of head zero.
    gate[256..264].copy_from_slice(&[
        0xca00, 0xbc00, 0xba00, 0xb800, 0x3800, 0x3a00, 0x3c00, 0x4a00,
    ]);
    let gate = upload(&c, &s, &gate);
    let cap = 2052;
    let k = upload(&c, &s, &vec![0u16; cap * 512]);
    let v = upload(&c, &s, &vec![0x3c00u16; cap * 512]);
    let ids = upload(&c, &s, &(0i32..512).collect::<Vec<_>>());
    let out = c.alloc_device(24 * 256 * 2).unwrap();
    // Constant V leaves every channel at exactly one before gating.
    op.sparse_gqa(
        &s,
        q.ptr(),
        gate.ptr(),
        k.ptr(),
        v.ptr(),
        out.ptr(),
        ids.ptr(),
        1,
        2051,
        cap,
    )
    .unwrap();
    assert_eq!(
        read::<u16>(&s, &out)[..8],
        [0, 13389, 13602, 13835, 14587, 14703, 14809, 15360]
    );
    op.sparse_gqa(
        &s,
        q.ptr(),
        gate.ptr(),
        k.ptr(),
        v.ptr(),
        out.ptr(),
        ids.ptr(),
        1,
        2050,
        cap,
    )
    .unwrap();
    // A dense row in a chunk crossing the boundary retains the unit-3 arithmetic.
    assert_eq!(
        read::<u16>(&s, &out)[..8],
        [103, 13390, 13602, 13834, 14587, 14703, 14809, 15360]
    );
}

#[test]
fn attention_rope_at_the_context_ceiling() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen35Ops::load_fp16_attention(&c).unwrap();
    let qg = upload(&c, &s, &vec![0x3c00u16; 512]);
    let k = upload(&c, &s, &[0x3c00u16; 256]);
    let weights = upload(&c, &s, &[0u16; 256]);
    let qout = c.alloc_device(512).unwrap();
    let kout = c.alloc_device(512).unwrap();
    let vout = c.alloc_device(512).unwrap();
    op.qkv_prep_rope_kv(
        &s,
        qg.ptr(),
        k.ptr(),
        k.ptr(),
        weights.ptr(),
        weights.ptr(),
        qout.ptr(),
        kout.ptr(),
        vout.ptr(),
        1,
        1,
        1,
        64,
        32_767,
        1,
        1e7,
        1e-6,
    )
    .unwrap();
    // Exllamav3's model RoPE on an all-ones, half-precision head.
    let expected = [
        14940i16, -17052, -16994, 15693, -17087, -17420, 15605, -17205, 15197, 14769, 15782,
        -17208, -16986, -17251, -17624, 15073, 13014, 15382, -19852, -16987, -17829, -21379, 13893,
        14651, 14950, 15120, 15218, 15275, 15309, 15329, 15342, 15349,
    ];
    assert_eq!(read::<i16>(&s, &qout)[..32], expected);
    assert_eq!(read::<i16>(&s, &kout)[..32], expected);
}

#[test]
fn index_select_preserves_stable_ties_at_dispatch_boundaries() {
    let Ok(ctx) = CudaContext::new(0) else { return };
    let stream = ctx.stream().unwrap();
    let ops = Qwen4ExpOps::load(&ctx).unwrap();
    // Rows straddle a four-token block boundary. Even rows tie every key, odd rows rank
    // recurring positive scores, including a large cutoff tie. Two and eight rows take the
    // radix selects; twelve rows still take the compact and chunked sorts (prefill tiles).
    for rows in [2usize, 8, 12] {
        let mut queries = vec![0u16; rows * 512];
        for r in (1..rows).step_by(2) {
            queries[r * 512] = 0x3c00;
        }
        let queries = upload(&ctx, &stream, &queries);
        for capacity in [512, 513, 1024, 1025, 2048, 2049, 4096, 4097, 8192, 65_536] {
            let score_rank = |block: usize| (block * 11) % 31 + 32 * usize::from(block >= 65_000);
            let mut keys = vec![0u16; capacity * 128];
            for block in 0..capacity {
                keys[block * 128] = 0x3800 + score_rank(block) as u16;
            }
            let keys = upload(&ctx, &stream, &keys);
            let scores = ctx.alloc_device(rows * capacity * 4).unwrap();
            let ids = ctx.alloc_device(rows * 512 * 4).unwrap();
            let position = capacity * 4 - rows;
            ops.index_select(&stream, queries.ptr(), keys.ptr(), scores.ptr(), ids.ptr(), position, rows)
                .unwrap();
            let selected = read::<i32>(&stream, &ids);
            for r in 0..rows {
                let visible = (position + r + 1) / 4;
                let mut ranked: Vec<usize> = (0..visible).collect();
                if r % 2 == 1 {
                    ranked.sort_by_key(|&i| (std::cmp::Reverse(score_rank(i)), i));
                }
                ranked.truncate(512);
                ranked.sort_unstable();
                let mut expected: Vec<i32> = ranked.into_iter().map(|i| i as i32).collect();
                expected.resize(512, -1);
                assert_eq!(&selected[r * 512..][..512], expected.as_slice(),
                    "rows {rows}, capacity {capacity}, row {r}");
            }
        }
    }
}

#[test]
fn radix_select_matches_stable_order() {
    let Ok(ctx) = CudaContext::new(0) else { return };
    let stream = ctx.stream().unwrap();
    let ops = Qwen4ExpOps::load(&ctx).unwrap();
    // Query kind 0 ties every key at zero, 1 ranks 31 recurring scores (a large tie at the
    // cutoff), 2 gives nearly distinct scores with some exact repeats. Row r of a launch
    // with kinds starting at k uses kind (k + r) % 3.
    let mut kinds = vec![0u16; 3 * 512];
    kinds[512] = 0x3c00;
    for (d, q) in kinds[1024..1024 + 128].iter_mut().enumerate() {
        *q = half_data(d + 5);
    }
    let control = ctx.alloc_device(4).unwrap();
    for capacity in [513, 1024, 1025, 2048, 2049, 4096, 4097, 8192] {
        let mut keys = vec![0u16; capacity * 128];
        for block in 0..capacity {
            keys[block * 128] = 0x3800 + ((block * 11) % 31) as u16;
            for d in 1..128 {
                keys[block * 128 + d] = half_data(block * 7 % 997 * 128 + d);
            }
        }
        let keys = upload(&ctx, &stream, &keys);
        for rows in 1..=4 {
            let scores = ctx.alloc_device(rows * capacity * 4).unwrap();
            let ids = ctx.alloc_device(rows * 512 * 4).unwrap();
            // The decode graph captures the largest position and reads the live one from
            // `control`, so also select fewer visible blocks than the kernel holds. With
            // several rows the last row sees `visible` blocks and the first row one fewer.
            for visible in [capacity, capacity - 1, capacity * 3 / 4 + 1, 513] {
                let live = (visible * 4 - rows) as i32;
                unsafe { stream.htod_async(control.ptr(), (&raw const live).cast(), 4).unwrap() };
                for k in 0..3 {
                    let queries: Vec<u16> =
                        (0..rows).flat_map(|r| kinds[(k + r) % 3 * 512..][..512].to_vec()).collect();
                    let queries = upload(&ctx, &stream, &queries);
                    ops.index_select_ctrl(&stream, queries.ptr(), keys.ptr(), scores.ptr(), ids.ptr(),
                        capacity * 4 - rows, rows, control.ptr()).unwrap();
                    let got = read::<i32>(&stream, &ids);
                    let all = read::<f32>(&stream, &scores);
                    for r in 0..rows {
                        let seen = (live as usize + r + 1) / 4;
                        let bits: Vec<u32> = all[r * capacity..][..seen].iter().map(|s| s.to_bits()).collect();
                        let mut ranked: Vec<usize> = (0..seen).collect();
                        ranked.sort_by_key(|&i| (std::cmp::Reverse(bits[i]), i));
                        ranked.truncate(512);
                        ranked.sort_unstable();
                        let mut expected: Vec<i32> = ranked.into_iter().map(|i| i as i32).collect();
                        expected.resize(512, -1);
                        assert_eq!(got[r * 512..][..512], expected[..],
                                   "capacity {capacity}, rows {rows}, row {r}, visible {seen}, kind {}", (k + r) % 3);
                    }
                }
            }
        }
    }
}

/// One to eight rows: the radix selects against the sorting selects they replace, from the
/// shortest sparse context to 32K, with the live position both captured and read from `control`.
#[test]
fn radix_select_matches_sorts_one_to_eight_rows() {
    let Ok(ctx) = CudaContext::new(0) else { return };
    let stream = ctx.stream().unwrap();
    let ops = Qwen4ExpOps::load(&ctx).unwrap();
    let control = ctx.alloc_device(4).unwrap();
    // Rows alternate between nearly distinct scores and 31 recurring ones (large cutoff ties).
    let queries: Vec<u16> = (0..8usize)
        .flat_map(|r| (0..512).map(move |d| match (r % 2, d) {
            (0, 0..128) => half_data(d + 5 + 131 * r),
            (1, 0) => 0x3c00,
            _ => 0,
        }))
        .collect();
    let queries = upload(&ctx, &stream, &queries);
    for capacity in [513usize, 1024, 1025, 1536, 2048, 2049, 3072, 4096, 4097, 6144, 8192] {
        let mut keys = vec![0u16; capacity * 128];
        for block in 0..capacity {
            keys[block * 128] = 0x3800 + ((block * 11) % 31) as u16;
            for d in 1..128 {
                keys[block * 128 + d] = half_data(block * 7 % 997 * 128 + d);
            }
        }
        let keys = upload(&ctx, &stream, &keys);
        for rows in 1..=8usize {
            let position = capacity * 4 - rows;
            for live in [None, Some(position), Some((capacity * 3 / 4 + 1).max(513) * 4 - rows), Some(100)] {
                let live_ptr = live.map_or(0, |p| {
                    let p = p as i32;
                    unsafe { stream.htod_async(control.ptr(), (&raw const p).cast(), 4).unwrap() };
                    stream.synchronize().unwrap();
                    control.ptr()
                });
                let select = |radix: bool| {
                    let scores = ctx.alloc_device(rows * capacity * 4).unwrap();
                    let ids = ctx.alloc_device(rows * 512 * 4).unwrap();
                    stream.memset_d32_async(scores.ptr(), 0x7fc0_0000, rows * capacity).unwrap();
                    stream.memset_d32_async(ids.ptr(), 0x5a5a_5a5a, rows * 512).unwrap();
                    ops.index_select_with(&stream, queries.ptr(), keys.ptr(), scores.ptr(), ids.ptr(), position,
                        rows, live_ptr, radix).unwrap();
                    (read::<i32>(&stream, &ids), read::<u32>(&stream, &scores))
                };
                let ((ids, scores), (want_ids, want_scores)) = (select(true), select(false));
                let diffs = ids.iter().zip(&want_ids).filter(|(a, b)| a != b).count()
                    + scores.iter().zip(&want_scores).filter(|(a, b)| a != b).count();
                assert_eq!(diffs, 0, "capacity {capacity}, rows {rows}, live {live:?}");
            }
        }
    }
}

#[test]
fn streaming_is_limited_to_supported_graphs() {
    for rows in 1..=8 {
        for blocks in [8193, 16384, 32768, 65536, 98304] {
            assert!(stream_index(blocks, rows, 1, true));
        }
        assert!(!stream_index(8192, rows, 1, true));
        assert!(!stream_index(98305, rows, 1, true));
        assert!(!stream_index(98304, rows, 1, false));
        assert!(!stream_index(98304, rows, 0, true));
    }
    assert!(!stream_index(98304, 0, 1, true));
    assert!(!stream_index(98304, 9, 1, true));
}

#[test]
#[ignore = "requires physical graph replay on CUDA"]
fn streaming_all_scores_and_ids_match_sort_and_cpu() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let s = ctx.stream()?;
    let op = Qwen4ExpOps::load(&ctx)?;
    let ctrl = ctx.alloc_device(4)?;
    const MAX: usize = 98304;
    let mut k = vec![0u16; MAX * 128];
    for (i, block) in k.chunks_exact_mut(128).enumerate() {
        block[0] = 0x3800 + (i % 17) as u16;
        block[1] = 0x3800 + (i / 128) as u16;
        block[2] = 0x3800 + u16::from(i % 257 == 0);
        for j in 4..128 {
            block[j] = half_data((i % 997) * 128 + j);
        }
    }
    let keys = upload(&ctx, &s, &k);
    let mut q = [0u16; 8 * 512];
    for r in 0..8 {
        // Row zero ties all 98304 keys. Row one favors IDs well above 65535.
        if r == 4 {
            for j in 4..128 {
                q[r * 512 + j] = half_data(j + 5);
            }
        } else {
            q[r * 512 + [3, 1, 0, 2, 3, 0, 1, 2][r]] = 0x3c00;
        }
    }
    let queries = upload(&ctx, &s, &q);
    for rows in 1..=8 {
        for capacity in [MAX, 32769, 8193] {
            let scores = ctx.alloc_device(rows * capacity * 4)?;
            let ids = ctx.alloc_device(rows * 512 * 4)?;
            let capture = |radix| -> Result<_> {
                s.begin_capture()?;
                op.index_select_with(
                    &s,
                    queries.ptr(),
                    keys.ptr(),
                    scores.ptr(),
                    ids.ptr(),
                    capacity * 4 - rows,
                    rows,
                    ctrl.ptr(),
                    radix,
                )?;
                s.end_capture_instantiate()
            };
            let reference = capture(false)?;
            let stream = capture(true)?;
            let run = |graph: &crate::CudaGraphExec, poison| -> Result<_> {
                s.memset_d32_async(scores.ptr(), 0x7fc0_0000, rows * capacity)?;
                s.memset_d32_async(ids.ptr(), poison, rows * 512)?;
                graph.launch(&s)?;
                Ok((read::<u32>(&s, &scores), read::<i32>(&s, &ids)))
            };
            // Move backwards as well as forwards: a partial verify commit can
            // replay the same graph with a lower position and stale score tail.
            for end in [capacity * 4, 2047, 2048, 2052, 8195, 8196, 16387, 16388,
                        32771, 32772, 32775, 65536, 131072, 262144, 262148, 32769] {
                if end > capacity * 4 {
                    continue;
                }
                s.memset_d32_async(ctrl.ptr(), (end - rows) as u32, 1)?;
                let (bits, got) = run(&stream, 0xaaaaaaaa)?;
                let (old, want) = run(&reference, 0x55555555)?;
                assert!(old == bits && got == want, "rows={rows} cap={capacity} end={end}");
                for r in 0..rows {
                    let n = (end - rows + r + 1) / 4;
                    let row = &bits[r * capacity..(r + 1) * capacity];
                    assert!(row[..n].iter().all(|&x| f32::from_bits(x).is_finite()));
                    assert!(row[n..].iter().all(|&x| x == 0x7fc0_0000));
                    let mut rank: Vec<i32> = (0..n as i32).collect();
                    if n > 512 {
                        rank.select_nth_unstable_by_key(512, |&i| (std::cmp::Reverse(row[i as usize]), i));
                        rank.truncate(512);
                        rank.sort_unstable();
                    }
                    rank.resize(512, -1);
                    assert_eq!(&got[r * 512..(r + 1) * 512], rank, "rows={rows} r={r} end={end}");
                }
            }
        }
    }
    Ok(())
}

/// Eight-row select, sorts against radix, at the 6K, 12K, 24K and 32K contexts.
#[test]
#[ignore = "GPU microbenchmark of the index select"]
fn index_select_rows_bench() {
    let ctx = CudaContext::new(0).expect("CUDA device 0");
    let stream = ctx.stream().unwrap();
    let ops = Qwen4ExpOps::load(&ctx).unwrap();
    for rows in [5usize, 8] {
        let queries: Vec<u16> = (0..rows * 512).map(|d| half_data(d + 5)).collect();
        let queries = upload(&ctx, &stream, &queries);
        for capacity in [1536usize, 3072, 6144, 8192] {
            let keys: Vec<u16> = (0..capacity * 128).map(|i| half_data(i * 3 + 1)).collect();
            let keys = upload(&ctx, &stream, &keys);
            let scores = ctx.alloc_device(rows * capacity * 4).unwrap();
            let ids = ctx.alloc_device(rows * 512 * 4).unwrap();
            let time = |radix: bool| {
                let run = || {
                    for _ in 0..200 {
                        ops.index_select_with(&stream, queries.ptr(), keys.ptr(), scores.ptr(), ids.ptr(),
                            capacity * 4 - rows, rows, 0, radix).unwrap();
                    }
                    stream.synchronize().unwrap();
                };
                run();
                let mut us: Vec<f64> = (0..9).map(|_| {
                    let t = std::time::Instant::now();
                    run();
                    t.elapsed().as_secs_f64() * 1e6 / 200.0
                }).collect();
                us.sort_by(f64::total_cmp);
                us[4]
            };
            println!("index select rows={rows} context={}: sorts {:.1} us, radix {:.1} us (scores kernel included)",
                capacity * 4, time(false), time(true));
        }
    }
}

/// Launch timing for the index select (run under nsys).
#[test]
#[ignore]
fn index_select_bench() {
    // SELECT_BENCH_ROWS, _CAPACITY and _LIVE pick the shape (default: one row, capacity 2048, live 6143).
    let env = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let (rows, capacity, live) =
        (env("SELECT_BENCH_ROWS", 1), env("SELECT_BENCH_CAPACITY", 2048), env("SELECT_BENCH_LIVE", 6143) as i32);
    let Ok(ctx) = CudaContext::new(0) else { return };
    let stream = ctx.stream().unwrap();
    let ops = Qwen4ExpOps::load(&ctx).unwrap();
    let queries: Vec<u16> = (0..rows * 512).map(|d| half_data(d + 5)).collect();
    let queries = upload(&ctx, &stream, &queries);
    let keys: Vec<u16> = (0..capacity * 128).map(|i| half_data(i * 3 + 1)).collect();
    let keys = upload(&ctx, &stream, &keys);
    let scores = ctx.alloc_device(rows * capacity * 4).unwrap();
    let ids = ctx.alloc_device(rows * 512 * 4).unwrap();
    let control = ctx.alloc_device(4).unwrap();
    unsafe { stream.htod_async(control.ptr(), (&raw const live).cast(), 4).unwrap() };
    for _ in 0..500 {
        ops.index_select_ctrl(&stream, queries.ptr(), keys.ptr(), scores.ptr(), ids.ptr(), capacity * 4 - rows, rows,
                              control.ptr())
            .unwrap();
    }
    stream.synchronize().unwrap();
}
