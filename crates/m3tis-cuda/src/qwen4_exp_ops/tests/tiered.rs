use super::*;
use crate::tiered_kv::{ColdKvFormat, TieredKvConfig, TieredKvKernels, TieredKvLayer};

// A signed Walsh basis vector rotates to one nonzero coefficient. Its amplitude is
// a multiple of 15 so both archive formats can encode the fixture within FP16 precision.
fn element(token: usize, head: usize, d: usize, value: bool) -> u16 {
    let mut h = (d as u32 + 1).wrapping_mul(0x9e3779b1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    let band = token / 83 + 3 * head + 7 * usize::from(value);
    let negative = (h ^ ((band & d).count_ones()) ^ (band / 5) as u32) & 1;
    ((negative as u16) << 15) | [0x3380, 0x3780, 0x3b80, 0x3f80][band % 4]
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
                    .map(|i| element(written + i / 512, i / 256 % 2, i % 256, value))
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
                            .map(|&(d, q)| q * f64::from(f16_to_f32(element(token, kh, d, false))))
                            .sum();
                        let weight = count as f64 * (sign * score / 16.).exp();
                        total += weight;
                        for (d, sum) in acc.iter_mut().enumerate() {
                            *sum += weight * f64::from(f16_to_f32(element(token, kh, d, true)));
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
