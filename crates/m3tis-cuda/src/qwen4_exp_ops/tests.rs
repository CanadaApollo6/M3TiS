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
