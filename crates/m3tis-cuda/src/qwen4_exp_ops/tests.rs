mod tiered;
mod qsa;
use super::*;
use crate::{DeviceBuf, qwen35_ops::Qwen35Ops};
use m3tis_format::exl3_ref::{f16_to_f32, f32_to_bf16};

fn upload<T: Copy>(ctx: &Arc<CudaContext>, s: &Stream, x: &[T]) -> DeviceBuf {
    let b = ctx.alloc_device(std::mem::size_of_val(x)).unwrap();
    unsafe {
        s.htod_async(b.ptr(), x.as_ptr().cast(), b.len()).unwrap();
    }
    s.synchronize().unwrap();
    b
}
fn read<T: Copy + Default>(s: &Stream, b: &DeviceBuf) -> Vec<T> {
    let mut x = vec![T::default(); b.len() / std::mem::size_of::<T>()];
    unsafe {
        s.dtoh_async(x.as_mut_ptr().cast(), b.ptr(), b.len())
            .unwrap();
    }
    s.synchronize().unwrap();
    x
}
fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol, "{i}: {a} vs {b}");
    }
}
fn sig(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

#[test]
fn tiled_projections_match_singletons_bitwise() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen4ExpOps::load(&c).unwrap();
    for (inputs, outputs, rows) in [(1024, 320, 4), (320, 512, 16), (320, 259, 9)] {
    let xs: Vec<_> = (0..rows * inputs).map(|i| ((i * 47 % 173) as f32 - 86.) / 59.).collect();
    let ws: Vec<u16> = (0..inputs * outputs)
        .map(|i| (0x3400 + (i * 29 % 1024) as u16) | ((i % 2) as u16) << 15)
        .collect();
    let x = upload(&c, &s, &xs);
    let w = upload(&c, &s, &ws);
    let batch = c.alloc_device(rows * outputs * 4).unwrap();
    let one = c.alloc_device(batch.len()).unwrap();
    for mode in [Projection::Plain, Projection::HcDown, Projection::HcInject] {
        op.linear(&s, x.ptr(), w.ptr(), batch.ptr(), inputs, outputs, rows, mode).unwrap();
        for r in 0..rows {
            op.linear(&s, x.ptr() + (4 * r * inputs) as u64, w.ptr(),
                      one.ptr() + (4 * r * outputs) as u64, inputs, outputs, 1, mode).unwrap();
        }
        assert_eq!(read::<u32>(&s, &batch), read::<u32>(&s, &one));
    }
    }
}

#[test]
fn grouped_norm_projections_mix_and_apply() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen4ExpOps::load(&c).unwrap();
    let d = 13;
    let rows = 3;
    let ch = 4 * d;
    let n = rows * ch;
    let x: Vec<_> = (0..rows * d).map(|i| (i as f32 - 12.) / 16.).collect();
    let xd = upload(&c, &s, &x);
    let streams = c.alloc_device(n * 4).unwrap();
    op.expand(&s, xd.ptr(), streams.ptr(), d, n).unwrap();
    let h: Vec<_> = x.chunks_exact(d).flat_map(|v| v.repeat(4)).collect();
    close(&read(&s, &streams), &h, 0.);
    let w: Vec<_> = (0..ch)
        .map(|i| if i % 3 == 0 { 0xb800u16 } else { 0x3400 })
        .collect();
    let wd = upload(
        &c,
        &s,
        &w.iter().copied().map(f16_to_f32).collect::<Vec<_>>(),
    );
    let norm = c.alloc_device(n * 4).unwrap();
    op.norm(&s, streams.ptr(), wd.ptr(), norm.ptr(), d, rows * 4)
        .unwrap();
    let mut norm_ref = vec![];
    for (g, v) in h.chunks_exact(d).enumerate() {
        let rms = (v.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6).sqrt();
        for (j, v) in v.iter().enumerate() {
            norm_ref.push(v / rms * (1. + f16_to_f32(w[g % 4 * d + j])));
        }
    }
    close(&read(&s, &norm), &norm_ref, 1e-5);
    let a = upload(&c, &s, &vec![0x3400u16; ch * 4]);
    let y = c.alloc_device(rows * 4 * 4).unwrap();
    for mode in [Projection::Plain, Projection::HcDown, Projection::HcInject] {
        op.linear(&s, norm.ptr(), a.ptr(), y.ptr(), ch, 4, rows, mode)
            .unwrap();
        let expected: Vec<_> = norm_ref
            .chunks_exact(ch)
            .flat_map(|v| {
                let z = v.iter().sum::<f32>() * 0.25;
                [match mode {
                    Projection::Plain => z,
                    Projection::Ple => unreachable!(),
                    Projection::HcDown => z * 0.25 * sig(z * 0.25),
                    Projection::HcInject => 2. * sig(z * 0.25),
                }; 4]
            })
            .collect();
        close(&read(&s, &y), &expected, 2e-5);
    }
    let out = c.alloc_device(rows * d * 4).unwrap();
    op.mix(&s, norm.ptr(), streams.ptr(), out.ptr(), d, rows * d)
        .unwrap();
    let mixed: Vec<_> = (0..rows * d)
        .map(|i| {
            (0..4)
                .map(|j| {
                    let k = i / d * ch + j * d + i % d;
                    norm_ref[k] * sig(h[k]) * 0.25
                })
                .sum()
        })
        .collect();
    let actual = read::<f32>(&s, &out);
    close(&actual, &mixed, 0.001);
    let post = read::<f32>(&s, &y);
    op.apply(&s, streams.ptr(), y.ptr(), out.ptr(), d, n)
        .unwrap();
    let expected: Vec<_> = (0..n)
        .map(|i| h[i] + post[i / d] * actual[i / ch * d + i % d])
        .collect();
    close(&read(&s, &streams), &expected, 2e-6);
}

#[test]
fn ple_gate_and_dilated_history() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen4ExpOps::load(&c).unwrap();
    let d = 4;
    let rows = 12;
    let ch = 4 * d;
    let n = ch * rows;
    let q: Vec<_> = (0..n)
        .map(|i| if i / d % 2 == 0 { 1f32 } else { -1. })
        .collect();
    let qd = upload(&c, &s, &q);
    let kd = upload(&c, &s, &vec![0.5f32; n]);
    let value = upload(&c, &s, &vec![0.25f32; rows * d]);
    let gated = c.alloc_device(n * 4).unwrap();
    op.ple_gate(
        &s,
        qd.ptr(),
        kd.ptr(),
        value.ptr(),
        gated.ptr(),
        d,
        rows * 4,
    )
    .unwrap();
    let expected: Vec<_> = q.iter().map(|&v| sig(v) * 0.25).collect();
    close(&read(&s, &gated), &expected, 1e-6);
    let streams = upload(&c, &s, &vec![0f32; n]);
    let state = upload(&c, &s, &vec![0u16; ch * 9]);
    let w = upload(&c, &s, &vec![0x3400u16; ch * 4]);
    for (r, t) in [(0, 5), (5, 7)] {
        op.ple_conv(
            &s,
            streams.at(r * ch * 4),
            gated.at(r * ch * 4),
            qd.at(r * ch * 4),
            w.ptr(),
            state.ptr(),
            ch,
            t,
        )
        .unwrap();
    }
    let ys: Vec<_> = (0..n)
        .map(|i| {
            let v = q[i] * (1 + (i / ch / 3).min(3)) as f32 * 0.25;
            expected[i] + v * sig(v)
        })
        .collect();
    close(&read(&s, &streams), &ys, 0.0004);
}

#[test]
fn ngram_mul1_ring_and_sigmoid_gdn_norm() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen4ExpOps::load(&c).unwrap();
    let mut packed = vec![0u16; 16 * 81];
    let mut bias = vec![0u16; 2560];
    let mut expected = vec![];
    for (h, row) in packed.chunks_exact_mut(81).enumerate() {
        row[0] = 0x3c00;
        let syms: Vec<_> = (0..160).map(|j| (j * 17 + h) as u8).collect();
        for (word, b) in row[1..].iter_mut().zip(syms.chunks_exact(2)) {
            *word = u16::from_le_bytes([b[0], b[1]]);
        }
        for i in 0..160 {
            let t = u16::from_le_bytes([syms[i], syms[(i + 159) % 160]]) as u32;
            let sum: u32 = t
                .wrapping_mul(0x83dcd12d)
                .to_le_bytes()
                .into_iter()
                .map(u32::from)
                .sum();
            let code = (1024 + sum) as f32 * f16_to_f32(0x1eee) + f16_to_f32(0xc931);
            bias[h * 160 + i] = if h % 2 == 0 { 0x3400 } else { 0xb800 };
            expected.push(code + f16_to_f32(bias[h * 160 + i]));
        }
    }
    let p = upload(&c, &s, &packed);
    let b = upload(&c, &s, &bias);
    let o = c.alloc_device(2560 * 2).unwrap();
    op.ngram(&s, p.ptr(), b.ptr(), o.ptr(), 16).unwrap();
    close(
        &read::<u16>(&s, &o)
            .into_iter()
            .map(f16_to_f32)
            .collect::<Vec<_>>(),
        &expected,
        0.0025,
    );
    let q = Qwen35Ops::load(&c).unwrap();
    let x = upload(&c, &s, &[2f32; 128]);
    let z = upload(&c, &s, &[f32_to_bf16(-1.); 128]);
    let w = upload(&c, &s, &[f32_to_bf16(0.5); 128]);
    let dst = c.alloc_device(256).unwrap();
    q.rmsnorm_gated_mode(
        &s,
        x.ptr(),
        z.ptr(),
        w.ptr(),
        dst.ptr(),
        1,
        1,
        128,
        1e-6,
        true,
    )
    .unwrap();
    assert_eq!(
        read::<u16>(&s, &dst),
        vec![f32_to_bf16(0.5 * sig(-1.)); 128]
    );
}

#[test]
fn qwen4_moe_d2048_kernels_match_reference() {
    let Ok(c) = CudaContext::new(0) else { return };
    let s = c.stream().unwrap();
    let op = Qwen4ExpOps::load_for_dim(&c, 2048).unwrap();
    let q = Qwen35Ops::load_fp16_attention_heads(&c, 16).unwrap();

    // 1. N-gram 128-dim ring decode (16 heads * 128 = 2048).
    let mut packed = vec![0u16; 16 * 65];
    let mut bias = vec![0u16; 2048];
    let mut expected_ng = vec![];
    for (h, row) in packed.chunks_exact_mut(65).enumerate() {
        row[0] = 0x3c00;
        let syms: Vec<_> = (0..128).map(|j| (j * 19 + h) as u8).collect();
        for (word, b) in row[1..].iter_mut().zip(syms.chunks_exact(2)) {
            *word = u16::from_le_bytes([b[0], b[1]]);
        }
        for i in 0..128 {
            let t = u16::from_le_bytes([syms[i], syms[(i + 127) % 128]]) as u32;
            let sum: u32 = t
                .wrapping_mul(0x83dcd12d)
                .to_le_bytes()
                .into_iter()
                .map(u32::from)
                .sum();
            let code = (1024 + sum) as f32 * f16_to_f32(0x1eee) + f16_to_f32(0xc931);
            bias[h * 128 + i] = if h % 2 == 0 { 0x3400 } else { 0xb800 };
            expected_ng.push(code + f16_to_f32(bias[h * 128 + i]));
        }
    }
    let d_p = upload(&c, &s, &packed);
    let d_b = upload(&c, &s, &bias);
    let d_o = c.alloc_device(2048 * 2).unwrap();
    op.ngram(&s, d_p.ptr(), d_b.ptr(), d_o.ptr(), 16).unwrap();
    close(
        &read::<u16>(&s, &d_o).into_iter().map(f16_to_f32).collect::<Vec<_>>(),
        &expected_ng,
        0.0025,
    );

    // 2. INT8 HC down + up_mix (D=2048, HD=8192, R=256) vs dequantized FP16 reference (singleton + 2-row + TC).
    let (d, hd, r_dim) = (2048usize, 8192usize, 256usize);
    let x_h: Vec<f32> = (0..2 * hd).map(|i| ((i * 37 % 199) as f32 - 99.) / 80.).collect();
    let nw_h: Vec<f32> = (0..hd).map(|i| ((i * 13 % 53) as f32 - 26.) / 100.).collect();
    let down_h: Vec<u16> = (0..r_dim * hd)
        .map(|i| (0x3000 + (i * 23 % 1024) as u16) | ((i % 2) as u16) << 15)
        .collect();
    let up_h: Vec<u16> = (0..hd * r_dim)
        .map(|i| (0x3000 + (i * 31 % 1024) as u16) | ((i % 3 == 0) as u16) << 15)
        .collect();
    let inj_h: Vec<u16> = (0..4 * hd)
        .map(|i| (0x3000 + (i * 17 % 512) as u16) | ((i % 2) as u16) << 15)
        .collect();
    let d_x = upload(&c, &s, &x_h);
    let d_nw = upload(&c, &s, &nw_h);
    let d_down_f16 = upload(&c, &s, &down_h);
    let d_up_f16 = upload(&c, &s, &up_h);
    let d_inj = upload(&c, &s, &inj_h);
    op.pack_projection(&s, &d_inj).unwrap();

    let d_down_q = c.alloc_device(r_dim * hd).unwrap();
    let d_down_s = c.alloc_device(r_dim * hd / 64 * 2).unwrap();
    let d_up_q = c.alloc_device(hd * r_dim).unwrap();
    let d_up_s = c.alloc_device(hd * r_dim / 64 * 2).unwrap();
    op.hc8_quantize(&s, d_down_f16.ptr(), d_down_q.ptr(), d_down_s.ptr(), r_dim, hd, false).unwrap();
    op.hc8_quantize(&s, d_up_f16.ptr(), d_up_q.ptr(), d_up_s.ptr(), hd, r_dim, true).unwrap();

    // Expand back to FP16 to compare HC8 fused singleton/multi-row against exact FP16 hc_down + up_mix.
    let d_down_exp = c.alloc_device(r_dim * hd * 2).unwrap();
    let d_up_exp = c.alloc_device(hd * r_dim * 2).unwrap();
    op.hc8_dequant(&s, d_down_q.ptr(), d_down_s.ptr(), d_down_exp.ptr(), r_dim, hd, 2).unwrap();
    op.hc8_dequant(&s, d_up_q.ptr(), d_up_s.ptr(), d_up_exp.ptr(), hd, r_dim, 1).unwrap();

    let d_nf = c.alloc_device(2 * hd * 4).unwrap();
    op.norm(&s, d_x.ptr(), d_nw.ptr(), d_nf.ptr(), d, 8).unwrap();
    let d_low_ref = c.alloc_device(2 * r_dim * 4).unwrap();
    let d_post_ref = c.alloc_device(2 * 4 * 4).unwrap();
    op.hc_down(&s, d_nf.ptr(), d_down_exp.ptr(), d_inj.ptr(), d_low_ref.ptr(), d_post_ref.ptr(), 2).unwrap();
    let d_mix_ref = c.alloc_device(d * 4).unwrap();
    op.up_mix(&s, d_low_ref.ptr(), d_up_exp.ptr(), d_nf.ptr(), d_mix_ref.ptr(), d).unwrap();

    // HC8 fused 2-row vs 1-row (row 0 must be bitwise identical between 1-row and 2-row, and match FP16 ref).
    let d_part = c.alloc_device(2 * 4 * r_dim * 4).unwrap();
    let d_isum = c.alloc_device(2 * 32 * 4).unwrap();
    let d_inv = c.alloc_device(2 * 4 * 4).unwrap();
    let d_mix_hc8_2 = c.alloc_device(2 * d * 4).unwrap();
    let d_post_hc8_2 = c.alloc_device(2 * 4 * 4).unwrap();
    op.hc8_norm_down(&s, d_x.ptr(), d_nw.ptr(), d_down_q.ptr(), d_down_s.ptr(), d_inj.ptr(),
                     d_part.ptr(), d_isum.ptr(), d_inv.ptr(), None, None, 2).unwrap();
    op.hc8_norm_up_mix(&s, d_part.ptr(), d_up_q.ptr(), d_up_s.ptr(), d_x.ptr(), d_nw.ptr(),
                       d_inv.ptr(), d_mix_hc8_2.ptr(), d_isum.ptr(), d_post_hc8_2.ptr(), None, None, 2).unwrap();

    let d_mix_hc8_1 = c.alloc_device(d * 4).unwrap();
    let d_post_hc8_1 = c.alloc_device(4 * 4).unwrap();
    op.hc8_norm_down(&s, d_x.ptr(), d_nw.ptr(), d_down_q.ptr(), d_down_s.ptr(), d_inj.ptr(),
                     d_part.ptr(), d_isum.ptr(), d_inv.ptr(), None, None, 1).unwrap();
    op.hc8_norm_up_mix(&s, d_part.ptr(), d_up_q.ptr(), d_up_s.ptr(), d_x.ptr(), d_nw.ptr(),
                       d_inv.ptr(), d_mix_hc8_1.ptr(), d_isum.ptr(), d_post_hc8_1.ptr(), None, None, 1).unwrap();
    assert_eq!(read::<u32>(&s, &d_mix_hc8_1), read::<u32>(&s, &d_mix_hc8_2)[..d]);
    assert_eq!(read::<u32>(&s, &d_post_hc8_1), read::<u32>(&s, &d_post_hc8_2)[..4]);
    close(&read::<f32>(&s, &d_mix_hc8_1), &read::<f32>(&s, &d_mix_ref), 1e-3);
    close(&read::<f32>(&s, &d_post_hc8_1), &read::<f32>(&s, &d_post_ref)[..4], 1e-4);

    // 3. Fused 1-row E=256 K=8 router (`m3tis_qwen4_route_one_e256`) matches `linear` + `softmax_topk` bitwise!
    let rx: Vec<f32> = (0..d).map(|i| ((i * 53 % 197) as f32 - 98.) / 64.).collect();
    let rw: Vec<u16> = (0..256 * d)
        .map(|i| (0x3200 + (i * 17 % 1024) as u16) | ((i % 2) as u16) << 15)
        .collect();
    let d_rx = upload(&c, &s, &rx);
    let d_rw = upload(&c, &s, &rw);
    let d_logits_ref = c.alloc_device(256 * 4).unwrap();
    let d_picks_ref = c.alloc_device(8 * 4).unwrap();
    let d_wts_ref = c.alloc_device(8 * 4).unwrap();
    op.linear(&s, d_rx.ptr(), d_rw.ptr(), d_logits_ref.ptr(), d, 256, 1, Projection::Plain).unwrap();
    q.softmax_topk_missing(&s, d_logits_ref.ptr(), d_picks_ref.ptr(), d_wts_ref.ptr(), 1, 256, 8, None).unwrap();

    let map_h: Vec<i32> = (0..256).map(|e| e + 10).collect();
    let d_map = upload(&c, &s, &map_h);
    let d_counter = upload(&c, &s, &[0u32]);
    let d_logits_f = c.alloc_device(256 * 4).unwrap();
    let d_picks_f = c.alloc_device(8 * 4).unwrap();
    let d_wts_f = c.alloc_device(8 * 4).unwrap();
    let d_mapped = c.alloc_device(8 * 4).unwrap();
    let d_uids = c.alloc_device(8 * 4).unwrap();
    let d_ucount = c.alloc_device(4).unwrap();
    let d_members = c.alloc_device(8 * 4).unwrap();
    // Zero-sync resident mode: row = 0, missing = 0, groups populated directly!
    q.q4_route_one(
        &s, d_rx.ptr(), d_rw.ptr(), d_logits_f.ptr(), d_picks_f.ptr(), d_wts_f.ptr(),
        d_map.ptr(), 0, d_counter.ptr(),
        Some((0, [d_mapped.ptr(), d_uids.ptr(), d_ucount.ptr(), d_members.ptr()])),
        0,
    ).unwrap();
    assert_eq!(read::<i32>(&s, &d_picks_f), read::<i32>(&s, &d_picks_ref));
    assert_eq!(read::<u32>(&s, &d_wts_f), read::<u32>(&s, &d_wts_ref));
    let picks_h = read::<i32>(&s, &d_picks_f);
    assert_eq!(read::<i32>(&s, &d_ucount), vec![8]);
    assert_eq!(read::<i32>(&s, &d_mapped), picks_h.iter().map(|&e| e + 10).collect::<Vec<_>>());
    assert_eq!(read::<i32>(&s, &d_uids), picks_h.iter().map(|&e| e + 10).collect::<Vec<_>>());
    assert_eq!(read::<i32>(&s, &d_members), (0..8).collect::<Vec<i32>>());

    // 4. 16-head Q4 flash decode vs gqa_attend_gated!
    let (pos, cap, nh_q, nh_kv) = (127usize, 256usize, 16usize, 2usize);
    let q_h: Vec<u16> = (0..nh_q * 256).map(|i| (0x3400 + (i * 19 % 512) as u16) | ((i % 2) as u16) << 15).collect();
    let g_h: Vec<u16> = (0..nh_q * 512).map(|i| (0x3400 + (i * 11 % 512) as u16) | ((i % 3 == 0) as u16) << 15).collect();
    let k_h: Vec<u16> = (0..cap * nh_kv * 256).map(|i| (0x3200 + (i * 23 % 512) as u16) | ((i % 2) as u16) << 15).collect();
    let v_h: Vec<u16> = (0..cap * nh_kv * 256).map(|i| (0x3200 + (i * 29 % 512) as u16) | ((i % 2) as u16) << 15).collect();
    let d_q = upload(&c, &s, &q_h);
    let d_g = upload(&c, &s, &g_h);
    let d_k = upload(&c, &s, &k_h);
    let d_v = upload(&c, &s, &v_h);
    let d_out_ref = c.alloc_device(nh_q * 256 * 2).unwrap();
    let d_out_fl = c.alloc_device(nh_q * 256 * 2).unwrap();
    let d_sc = c.alloc_device(q.q4_flash_scratch_bytes_for(1)).unwrap();
    q.gqa_attend_gated(&s, d_q.ptr(), d_g.ptr(), d_k.ptr(), d_v.ptr(), d_out_ref.ptr(), 1, nh_q, nh_kv, pos, cap, 1. / 16.).unwrap();
    q.q4_flash_decode(&s, d_q.ptr(), d_g.ptr(), d_k.ptr(), d_v.ptr(), d_out_fl.ptr(), 0, d_sc.ptr(), 1, pos, cap, 0).unwrap();
    let out_ref_f: Vec<f32> = read::<u16>(&s, &d_out_ref).into_iter().map(f16_to_f32).collect();
    let out_fl_f: Vec<f32> = read::<u16>(&s, &d_out_fl).into_iter().map(f16_to_f32).collect();
    close(&out_fl_f, &out_ref_f, 2e-3);

    // 5. DFlash2 tap_copy_bf16 (modes 0=direct, 1=4-stream mean, 2=stream0, 3=4-stream sum)
    let (t_rows, t_d, n_taps) = (3usize, 16usize, 4usize);
    let src_4: Vec<f32> = (0..t_rows * 4 * t_d)
        .map(|i| ((i as i32 % 17) - 8) as f32 * 0.25)
        .collect();
    let src_1: Vec<f32> = (0..t_rows * t_d)
        .map(|i| ((i as i32 % 13) - 6) as f32 * 0.5)
        .collect();
    let d_src4 = upload(&c, &s, &src_4);
    let d_src1 = upload(&c, &s, &src_1);
    let d_taps = c.alloc_device(t_rows * n_taps * t_d * 2).unwrap();
    s.memset_d32_async(d_taps.ptr(), 0, t_rows * n_taps * t_d / 2).unwrap();
    op.tap_copy_bf16(&s, d_src1.ptr(), d_taps.ptr(), t_rows, t_d, n_taps, 0, 0).unwrap();
    op.tap_copy_bf16(&s, d_src4.ptr(), d_taps.ptr(), t_rows, t_d, n_taps, 1, 1).unwrap();
    op.tap_copy_bf16(&s, d_src4.ptr(), d_taps.ptr(), t_rows, t_d, n_taps, 2, 2).unwrap();
    op.tap_copy_bf16(&s, d_src4.ptr(), d_taps.ptr(), t_rows, t_d, n_taps, 3, 3).unwrap();
    let got_bf16 = read::<u16>(&s, &d_taps);
    let bf16_to_f32 = |u: u16| f32::from_bits((u as u32) << 16);
    for r in 0..t_rows {
        for col in 0..t_d {
            let base4 = r * 4 * t_d + col;
            let s0 = src_4[base4];
            let sum = s0 + src_4[base4 + t_d] + src_4[base4 + 2 * t_d] + src_4[base4 + 3 * t_d];
            let want = [src_1[r * t_d + col], 0.25 * sum, s0, sum];
            for (slot, &w) in want.iter().enumerate() {
                let g = bf16_to_f32(got_bf16[(r * n_taps + slot) * t_d + col]);
                assert!(
                    (g - w).abs() <= 1e-2,
                    "tap_copy_bf16 mismatch r={r} slot={slot} col={col}: got={g} want={w}"
                );
            }
        }
    }
}
