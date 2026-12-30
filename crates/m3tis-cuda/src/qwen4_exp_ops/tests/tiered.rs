use super::*;
use crate::tiered_kv::{ColdKvFormat, TieredKvConfig, TieredKvKernels, TieredKvLayer};

// A signed Walsh basis vector rotates to one nonzero coefficient. Its amplitude is a multiple
// of the format's quantization denominator (15 for WhtQ4, 63 for KVarN2Nested) so the archive
// scale is an exact FP16 power of two and the fixture encodes within FP16 precision.
fn element(token: usize, head: usize, d: usize, value: bool, fmt: ColdKvFormat) -> u16 {
    let mut h = (d as u32 + 1).wrapping_mul(0x9e3779b1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    let band = token / 83 + 3 * head + 7 * usize::from(value);
    let negative = (h ^ ((band & d).count_ones()) ^ (band / 5) as u32) & 1;
    let amps = if fmt == ColdKvFormat::KVarN2Nested {
        // 63/256, 63/128, 63/64, 63/32 (exact multiples of 63 in FP16)
        [0x33e0, 0x37e0, 0x3be0, 0x3fe0]
    } else {
        // 15/64, 15/32, 15/16, 15/8 (exact multiples of 15 in FP16)
        [0x3380, 0x3780, 0x3b80, 0x3f80]
    };
    ((negative as u16) << 15) | amps[band % 4]
}

fn parity(nh: usize, fmt: ColdKvFormat) {
    let ctx = CudaContext::new(0).unwrap();
    let s = ctx.stream().unwrap();
    let ops = Qwen35Ops::load_fp16_attention_heads(&ctx, nh).unwrap();
    let tc = Qwen4ExpOps::load_for_dim(&ctx, if nh == 24 { 2560 } else { 2048 }).unwrap();
    let kernels = TieredKvKernels::load(&ctx).unwrap();
    let cfg = TieredKvConfig::tiered(fmt, 128, 2048).with_fp16();
    let mut kv = TieredKvLayer::alloc(&ctx, cfg, 4096, 2, 256, 32).unwrap();
    let initial = kv.f16_view().unwrap();
    let mut q = vec![0u16; 16 * nh * 256];
    for (i, head) in q.chunks_exact_mut(256).enumerate() {
        let sign = if i % 2 == 0 { 0 } else { 0x8000 };
        for (d, bits) in [(0, 0x4800), (39, 0xc400), (142, 0x4400), (251, 0xc000)] {
            head[d] = bits ^ sign;
        }
    }
    let q = upload(&ctx, &s, &q);
    let gate = upload(&ctx, &s, &vec![0u16; 16 * nh * 512]);
    let out = ctx.alloc_device(16 * nh * 256 * 2).unwrap();
    let uniform = ctx.alloc_device(out.len()).unwrap();
    let scratch = ctx.alloc_device(ops.q4_flash_scratch_bytes_for(8)).unwrap();
    let control = ctx.alloc_device(16).unwrap();

    let mut written = 0;
    for pos in [48usize, 2096, 2864] {
        let end = pos + 16;
        while written < end {
            let slot = written % kv.hot_cap;
            let n = (end - written).min(32).min(kv.hot_cap - slot);
            for (value, buf) in [(false, &kv.hot_k), (true, &kv.hot_v)] {
                let data: Vec<_> = (0..n * 512)
                    .map(|i| element(written + i / 512, i / 256 % 2, i % 256, value, fmt))
                    .collect();
                unsafe {
                    s.htod_async(buf.at(slot * 1024), data.as_ptr().cast(), data.len() * 2)
                        .unwrap();
                }
                s.synchronize().unwrap();
            }
            kv.on_kv_written(&kernels, &s, written, n).unwrap();
            written += n;
            kv.maybe_evict(&kernels, &s, written).unwrap();
        }
        let view = kv.f16_view().unwrap();
        assert_eq!(view.cold_end > 0, pos >= 2304);
        let ctrl = [pos as i32, kv.cold_len() as i32, view.cold_end, view.n_sink];
        unsafe {
            s.htod_async(control.ptr(), ctrl.as_ptr().cast(), 16)
                .unwrap();
        }
        let selected: Vec<i32> = (0..16)
            .flat_map(|r| (0..512).map(move |i| (i * ((pos + r + 1) / 4 - 1) / 511) as i32))
            .collect();
        let blocks = upload(&ctx, &s, &selected);
        let slots = upload(&ctx, &s, &[1i32, 0]);
        let lengths = upload(&ctx, &s, &[pos as i32 + 1, pos as i32 + 2]);
        // Two branches choose different suffix tokens, including a wrap past hot_cap.
        let branch = |value| {
            upload(
                &ctx,
                &s,
                &(0..4 * 512)
                    .map(|i| {
                        element(
                            pos + 83 * (i / 1024 + 1) + i / 512 % 2,
                            i / 256 % 2,
                            i % 256,
                            value,
                            fmt,
                        )
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let bk = branch(false);
        let bv = branch(true);
        for path in ["flash", "shared", "scalar", "tc"] {
            let rows = match path {
                "flash" | "shared" => 2,
                "scalar" => 10,
                _ => 16,
            };
            let qp = q.ptr();
            let gp = gate.ptr();
            let bp = blocks.ptr();
            let op = out.ptr();
            let up = uniform.ptr();
            let (k, v, cap) = (kv.hot_k_ptr(), kv.hot_v_ptr(), kv.hot_cap);
            let pre = view.cold_end == 0;
            // Keep the launch-time view at its initial frontier. Graph replay supplies the new one.
            match path {
                "flash" => {
                    ops.q4_flash_decode_tiered(
                        &s,
                        qp,
                        gp,
                        initial,
                        op,
                        bp,
                        scratch.ptr(),
                        rows,
                        0,
                        control.ptr(),
                    )
                    .unwrap();
                    if pre {
                        ops.q4_flash_decode(
                            &s,
                            qp,
                            gp,
                            k,
                            v,
                            up,
                            bp,
                            scratch.ptr(),
                            rows,
                            pos,
                            cap,
                            0,
                        )
                        .unwrap();
                    }
                }
                "shared" => {
                    ops.q4_flash_decode_shared_tiered(
                        &s,
                        qp,
                        gp,
                        view,
                        bk.ptr(),
                        bv.ptr(),
                        op,
                        bp,
                        scratch.ptr(),
                        slots.ptr(),
                        lengths.ptr(),
                        rows,
                        pos,
                        2,
                    )
                    .unwrap();
                    if pre {
                        ops.q4_flash_decode_shared(
                            &s,
                            qp,
                            gp,
                            k,
                            v,
                            bk.ptr(),
                            bv.ptr(),
                            up,
                            bp,
                            scratch.ptr(),
                            slots.ptr(),
                            lengths.ptr(),
                            rows,
                            pos,
                            2,
                            cap,
                        )
                        .unwrap();
                    }
                }
                "scalar" => {
                    ops.sparse_gqa_tiered(&s, qp, gp, initial, op, bp, rows, 0, control.ptr())
                        .unwrap();
                    if pre {
                        ops.sparse_gqa(&s, qp, gp, k, v, up, bp, rows, pos, cap)
                            .unwrap();
                    }
                }
                _ => {
                    tc.sparse_prefill_tc_tiered(
                        &s,
                        qp,
                        gp,
                        initial,
                        op,
                        bp,
                        rows,
                        0,
                        control.ptr(),
                    )
                    .unwrap();
                    if pre {
                        tc.sparse_prefill_tc(&s, qp, gp, k, v, up, bp, rows, pos, cap)
                            .unwrap();
                    }
                }
            }
            let got = read::<u16>(&s, &out);
            if pre {
                assert_eq!(
                    &got[..rows * nh * 256],
                    &read::<u16>(&s, &uniform)[..rows * nh * 256],
                    "{path}"
                );
            }
            for row in 0..rows {
                let length = pos + row + 1;
                for head in 0..nh {
                    let kh = head / (nh / 2);
                    let sign = if (row * nh + head) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    // K/V are constant within each 83-token band. Group equal terms
                    // so the FP64 reference can cover every output channel.
                    let mut counts = vec![0usize; (length + 166) / 83 + 1];
                    for i in 0..length.min(2048 + length % 4) {
                        let mut token = if length <= 2051 {
                            i
                        } else if i < 2048 {
                            4 * selected[row * 512 + i / 4] as usize + i % 4
                        } else {
                            length / 4 * 4 + i - 2048
                        };
                        if path == "shared" && token >= pos {
                            token += 83 * (2 - row);
                        }
                        counts[token / 83] += 1;
                    }
                    let mut total = 0.0;
                    let mut acc = [0.0; 256];
                    for (band, count) in counts.into_iter().enumerate() {
                        if count == 0 {
                            continue;
                        }
                        let token = band * 83;
                        let score: f64 = [(0, 8.), (39, -4.), (142, 4.), (251, -2.)]
                            .iter()
                            .map(|&(d, q)| q * f64::from(f16_to_f32(element(token, kh, d, false, fmt))))
                            .sum();
                        let weight = count as f64 * (sign * score / 16.).exp();
                        total += weight;
                        for (d, sum) in acc.iter_mut().enumerate() {
                            *sum += weight * f64::from(f16_to_f32(element(token, kh, d, true, fmt)));
                        }
                    }
                    for (d, sum) in acc.into_iter().enumerate() {
                        let expected = sum / total * 0.5;
                        let actual = f16_to_f32(got[(row * nh + head) * 256 + d]) as f64;
                        assert!(
                            (expected - actual).abs() < 0.0006,
                            "{path} {fmt:?} nh={nh} pos={pos} row={row} head={head} d={d}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn expanded_q4_prefill_matches_tiered_through_evictions() {
    let Ok(ctx) = CudaContext::new(0) else { return };
    let s = ctx.stream().unwrap();
    let tc = Qwen4ExpOps::load_for_dim(&ctx, 2048).unwrap();
    let kernels = TieredKvKernels::load(&ctx).unwrap();
    let cfg = TieredKvConfig::tiered(ColdKvFormat::WhtQ4, 64, 2048).with_fp16();
    let mut kv = TieredKvLayer::alloc(&ctx, cfg, 8192, 2, 256, 128).unwrap();
    let storage = ctx.alloc_device(8192 * 2048).unwrap();
    let mut expanded = Q4PrefillKv::new(&storage);
    let mut seed = 42u32;
    let mut random = |n| (0..n).map(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 16) as u16 & 0x83ff) | 0x3800
    }).collect::<Vec<_>>();
    let q = upload(&ctx, &s, &random(128 * 4096));
    let gate = upload(&ctx, &s, &random(128 * 8192));
    let out = ctx.alloc_device(128 * 8192).unwrap();
    // Include the first eviction, multiple hot-ring wraps and a fresh layer workspace.
    let mut pos = 0;
    while pos < 8192 {
        let rows = (8192 - pos).min(kv.next_eviction_boundary(pos).unwrap() - pos).min(128);
        for plane in [&kv.hot_k, &kv.hot_v] {
            let data = random(rows * 512);
            let slot = pos % kv.hot_cap;
            let n = rows.min(kv.hot_cap - slot);
            unsafe {
                s.htod_async(plane.at(slot * 1024), data.as_ptr().cast(), n * 1024).unwrap();
                if n < rows {
                    s.htod_async(plane.ptr(), data[n * 512..].as_ptr().cast(), (rows - n) * 1024).unwrap();
                }
            }
            s.synchronize().unwrap();
        }
        let view = kv.f16_view().unwrap();
        if view.cold_end > 0 {
            if pos == 4160 {
                s.memset_d32_async(storage.ptr(), 0xffff_ffff, storage.len() / 4).unwrap();
                expanded = Q4PrefillKv::new(&storage);
            }
            let ids: Vec<_> = (0..rows).flat_map(|r| {
                (0..512).map(move |i| (i * ((pos + r + 1) / 4 - 1) / 511) as i32)
            }).collect();
            let blocks = upload(&ctx, &s, &ids);
            tc.sparse_prefill_tc_tiered(&s, q.ptr(), gate.ptr(), view, out.ptr(), blocks.ptr(), rows, pos, 0).unwrap();
            let want = read::<u16>(&s, &out);
            s.memset_d32_async(out.ptr(), 0xffff_ffff, rows * 2048).unwrap();
            tc.sparse_prefill_tc_expanded(&s, q.ptr(), gate.ptr(), view, out.ptr(), blocks.ptr(), rows, pos, &mut expanded).unwrap();
            assert!(read::<u16>(&s, &out)[..rows * 4096] == want[..rows * 4096], "pos={pos}");
        }
        kv.on_kv_written(&kernels, &s, pos, rows).unwrap();
        pos += rows;
        kv.maybe_evict(&kernels, &s, pos).unwrap();
    }
    assert!(expanded.cold_end > 4096);
}

#[test]
fn fp16_tiered_q4_h24() {
    parity(24, ColdKvFormat::WhtQ4);
}
#[test]
fn fp16_tiered_q4_h16() {
    parity(16, ColdKvFormat::WhtQ4);
}
#[test]
fn fp16_tiered_int8_h24() {
    parity(24, ColdKvFormat::Int8);
}
#[test]
fn fp16_tiered_int8_h16() {
    parity(16, ColdKvFormat::Int8);
}
#[test]
fn fp16_tiered_kvarn2_h24() {
    parity(24, ColdKvFormat::KVarN2Nested);
}
#[test]
fn fp16_tiered_kvarn2_h16() {
    parity(16, ColdKvFormat::KVarN2Nested);
}

#[test]
fn fp16_tiered_kvarn2_extreme_boundary_stays_finite() {
    // Regression: finite FP16 inputs near +/-65504 (e.g. 65472 and 17) must stay strictly finite
    // across scalar, flash, shared, and Tensor Core paths for both nh=16 and nh=24.
    let ctx = CudaContext::new(0).unwrap();
    let s = ctx.stream().unwrap();
    let kernels = TieredKvKernels::load(&ctx).unwrap();
    let cfg = TieredKvConfig::tiered(ColdKvFormat::KVarN2Nested, 0, 256).with_fp16();
    for nh in [16usize, 24] {
        let ops = Qwen35Ops::load_fp16_attention_heads(&ctx, nh).unwrap();
        let tc = Qwen4ExpOps::load_for_dim(&ctx, if nh == 24 { 2560 } else { 2048 }).unwrap();
        let mut kv = TieredKvLayer::alloc(&ctx, cfg, 1024, 2, 256, 32).unwrap();
        let total = 512usize; // cold_end = 256
        let mut v_row = vec![0u16; 512];
        // Place FP16 (65472 = 0x7bfe, 17 = 0x4c40) on channels 1 & 2 of each KV head so
        // un-clamped RHT inverse quantization error overflows FP16 (>65504 -> Inf/NaN).
        v_row[1] = 0x7bfe;
        v_row[2] = 0x4c40;
        v_row[257] = 0x7bfe;
        v_row[258] = 0x4c40;
        let k_zero = vec![0u16; 512];
        let mut written = 0;
        while written < total {
            let slot = written % kv.hot_cap;
            let v_src = if written == 0 { &v_row } else { &k_zero };
            unsafe {
                s.htod_async(kv.hot_k.at(slot * 1024), k_zero.as_ptr().cast(), 1024).unwrap();
                s.htod_async(kv.hot_v.at(slot * 1024), v_src.as_ptr().cast(), 1024).unwrap();
            }
            s.synchronize().unwrap();
            kv.on_kv_written(&kernels, &s, written, 1).unwrap();
            written += 1;
            kv.maybe_evict(&kernels, &s, written).unwrap();
        }
        assert!(kv.cold_end() > 0);
        let view = kv.f16_view().unwrap();
        let q = upload(&ctx, &s, &vec![0u16; 16 * nh * 256]);
        let gate = upload(&ctx, &s, &vec![0u16; 16 * nh * 512]);
        let out = ctx.alloc_device(16 * nh * 256 * 2).unwrap();
        let scratch = ctx.alloc_device(ops.q4_flash_scratch_bytes_for(8)).unwrap();
        let blocks = upload(&ctx, &s, &vec![0i32; 16 * 512]);

        ops.sparse_gqa_tiered(&s, q.ptr(), gate.ptr(), view, out.ptr(), blocks.ptr(), 2, total - 2, 0).unwrap();
        let scalar_out = read::<u16>(&s, &out);
        assert!(scalar_out[..2 * nh * 256].iter().all(|&b| f16_to_f32(b).is_finite()), "scalar non-finite nh={nh}");

        ops.q4_flash_decode_tiered(&s, q.ptr(), gate.ptr(), view, out.ptr(), blocks.ptr(), scratch.ptr(), 2, total - 2, 0).unwrap();
        let flash_out = read::<u16>(&s, &out);
        assert!(flash_out[..2 * nh * 256].iter().all(|&b| f16_to_f32(b).is_finite()), "flash non-finite nh={nh}");

        let bk = upload(&ctx, &s, &vec![0u16; 4 * 512]);
        let bv = upload(&ctx, &s, &vec![0u16; 4 * 512]);
        let slots = upload(&ctx, &s, &[1i32, 0]);
        let lengths = upload(&ctx, &s, &[total as i32 - 1, total as i32]);
        ops.q4_flash_decode_shared_tiered(
            &s, q.ptr(), gate.ptr(), view, bk.ptr(), bv.ptr(),
            out.ptr(), blocks.ptr(), scratch.ptr(), slots.ptr(), lengths.ptr(), 2, total - 2, 2,
        ).unwrap();
        let shared_out = read::<u16>(&s, &out);
        assert!(shared_out[..2 * nh * 256].iter().all(|&b| f16_to_f32(b).is_finite()), "shared non-finite nh={nh}");

        tc.sparse_prefill_tc_tiered(&s, q.ptr(), gate.ptr(), view, out.ptr(), blocks.ptr(), 16, total - 16, 0).unwrap();
        let tc_out = read::<u16>(&s, &out);
        assert!(tc_out.iter().all(|&b| f16_to_f32(b).is_finite()), "tc non-finite nh={nh}");
    }
}
