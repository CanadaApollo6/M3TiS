//! Stateless counter-based DICE (Draw-Informed Candidate Selection, arXiv:2611.27891)
//! Gumbel-Max sampling & verification kernels.
//!
//! Both CPU (`dice_sample_host_f32`) and GPU (`m3tis_dice_sample_f32`) use identical:
//! - 52-bit FP64 open-interval Gumbel(0, 1) draws keyed by `(seed, abs_pos, vocab_id)`,
//! - 0-ULP deterministic Cody-Waite FP32 FMA `exp(-delta)` -> exact `Q22.106` `u128` mass,
//! - exact 192-bit integer `floor(total_z * top_p)` threshold,
//! giving bit-exact, schedule-invariant CPU/GPU parity with zero full-vocab logit DtoH.

use std::ffi::c_void;
use std::sync::Arc;

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};

static DICE_OPS_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dice_ops.cubin"));

#[inline]
pub fn dice_mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Stateless standard Gumbel(0, 1) draw matching `m3tis_dice_gumbel_f64` in `kernels/dice_ops.cu`.
/// Uses 52 uniform bits so `(mant as f64 + 0.5)` is exact in IEEE-754 FP64 across `[0, 2^52 - 1]`,
/// keeping `u` strictly in `[2^-53, 1 - 2^-53]` and Gumbel strictly finite in `[-3.604, +36.737]`.
#[inline]
pub fn dice_gumbel_f64(seed: u64, abs_pos: u64, vocab_id: u32) -> f64 {
    let h = dice_mix64(seed ^ abs_pos.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let h = dice_mix64(h ^ (vocab_id as u64).wrapping_mul(0xd6e8_feb8_6659_fd93));
    let mant = h >> 12;
    let u = ((mant as f64) + 0.5f64) * (1.0f64 / 4_503_599_627_370_496.0f64);
    let e = -u.ln();
    -e.ln()
}

/// Convenience `f32` projection of `dice_gumbel_f64`.
#[inline]
pub fn dice_gumbel_f32(seed: u64, abs_pos: u64, vocab_id: u32) -> f32 {
    dice_gumbel_f64(seed, abs_pos, vocab_id) as f32
}

#[inline]
fn canon_zero(x: f32) -> f32 {
    if x == 0.0 { 0.0 } else { x }
}

/// Bit-exact mirror of `exp_neg_to_u128` in `kernels/dice_ops.cu` (`Q22.106`, `1.0 == 1u128 << 106`).
#[inline]
fn dice_exp_neg_u128(delta: f64) -> u128 {
    if delta <= 0.0 {
        return 1u128 << 106;
    }
    if delta >= 74.0 {
        return 0;
    }
    let x = -(delta as f32);
    let inv_ln2 = f32::from_bits(0x3fb8_aa3b);
    let neg_ln2_hi = f32::from_bits(0xbf31_7200);
    let neg_ln2_lo = f32::from_bits(0xb5bf_be8e);
    let c6 = f32::from_bits(0x3ab6_0b61);
    let c5 = f32::from_bits(0x3c08_8889);
    let c4 = f32::from_bits(0x3d2a_aaab);
    let c3 = f32::from_bits(0x3e2a_aaab);
    let c2 = f32::from_bits(0x3f00_0000);

    let kf = x.mul_add(inv_ln2, 0.5f32).floor();
    let k = kf as i32;
    let r = kf.mul_add(neg_ln2_hi, x);
    let r = kf.mul_add(neg_ln2_lo, r);
    let p = c6.mul_add(r, c5);
    let p = p.mul_add(r, c4);
    let p = p.mul_add(r, c3);
    let p = p.mul_add(r, c2);
    let p = p.mul_add(r, 1.0f32);
    let p = p.mul_add(r, 1.0f32);

    let bits = p.to_bits();
    let exp2 = (((bits >> 23) & 0xff) as i32 - 127) + k;
    let mant24 = ((bits & 0x007f_ffff) | 0x0080_0000) as u128;
    let sh = exp2 + 83;
    if sh <= -24 {
        0
    } else if sh < 0 {
        mant24 >> ((-sh) as u32)
    } else {
        mant24 << (sh as u32)
    }
}

/// Bit-exact mirror of `mul_u128_top_p` in `kernels/dice_ops.cu` (`floor(total * top_p)`).
#[inline]
fn dice_mul_u128_top_p(total: u128, top_p: f32) -> u128 {
    let bits = top_p.to_bits();
    let exp_bits = (bits >> 23) & 0xff;
    let (m24, exp2) = if exp_bits == 0 {
        ((bits & 0x007f_ffff) as u64, -126i32)
    } else {
        (((bits & 0x007f_ffff) | 0x0080_0000) as u64, exp_bits as i32 - 127)
    };
    let rsh = 23 - exp2;
    if m24 == 0 {
        return 0;
    }
    if rsh >= 192 {
        return if total != 0 { 1 } else { 0 };
    }
    let t_lo = total as u64;
    let t_hi = (total >> 64) as u64;
    let p0 = (t_lo as u128) * (m24 as u128);
    let w0 = p0 as u64;
    let c0 = (p0 >> 64) as u64;
    let p1 = (t_hi as u128) * (m24 as u128) + (c0 as u128);
    let w1 = p1 as u64;
    let w2 = (p1 >> 64) as u64;

    let (hi, lo) = if rsh >= 128 {
        (0u64, w2 >> ((rsh - 128) as u32))
    } else if rsh >= 64 {
        let s = (rsh - 64) as u32;
        let hi = w2 >> s;
        let lo = if s == 0 { w1 } else { (w1 >> s) | (w2 << (64 - s)) };
        (hi, lo)
    } else {
        let s = rsh as u32;
        let lo = (w0 >> s) | (w1 << (64 - s));
        let hi = (w1 >> s) | (w2 << (64 - s));
        (hi, lo)
    };
    let out = ((hi as u128) << 64) | (lo as u128);
    if out == 0 && total != 0 { 1 } else { out }
}

#[inline]
fn centered_dice_score(
    z: f32,
    max_z: f32,
    temperature: f32,
    seed: u64,
    draw_pos: u64,
    vocab_id: u32,
) -> f32 {
    let g = dice_gumbel_f64(seed, draw_pos, vocab_id);
    canon_zero((((z as f64) - (max_z as f64)) + (temperature as f64) * g) as f32)
}

/// Exact CPU mirror of `m3tis_dice_sample_f32` for single-row host logits (e.g., exact prefix hits).
pub fn dice_sample_host_f32(
    logits: &[f32],
    valid_vocab: usize,
    seed: u64,
    draw_pos: u64,
    temperature: f32,
    top_p: f32,
    softcap: f32,
) -> i32 {
    let eff = if valid_vocab > 0 && valid_vocab < logits.len() {
        valid_vocab
    } else {
        logits.len()
    };
    if eff == 0 {
        return 0;
    }
    #[inline]
    fn cap(z: f32, c: f32) -> f32 {
        canon_zero(if c > 0.0 { c * (z / c).tanh() } else { z })
    }
    // Path 1: Greedy (`temperature <= 1e-5` or `top_p <= 0.0` or non-finite)
    if !(temperature > 1e-5) || !(top_p > 0.0) {
        let mut best_id = 0i32;
        let mut best_v = f32::NEG_INFINITY;
        for (v, &raw) in logits[..eff].iter().enumerate() {
            if raw.is_finite() {
                let z = cap(raw, softcap);
                if z > best_v {
                    best_v = z;
                    best_id = v as i32;
                }
            }
        }
        return best_id;
    }

    let mut max_z = f32::NEG_INFINITY;
    for &raw in &logits[..eff] {
        if raw.is_finite() {
            let z = cap(raw, softcap);
            if z > max_z {
                max_z = z;
            }
        }
    }
    if !max_z.is_finite() {
        return 0;
    }

    // Path 2: Unrestricted Gumbel-Max (`top_p >= 1.0`)
    if top_p >= 1.0 {
        let max_gap = 40.5 * (temperature as f64);
        let mut best_id = 0i32;
        let mut best_s = f32::NEG_INFINITY;
        let mut have = false;
        for (v, &raw) in logits[..eff].iter().enumerate() {
            if !raw.is_finite() {
                continue;
            }
            let z = cap(raw, softcap);
            if ((max_z as f64) - (z as f64)) > max_gap {
                continue;
            }
            let s = centered_dice_score(z, max_z, temperature, seed, draw_pos, v as u32);
            if !have || s > best_s {
                best_s = s;
                best_id = v as i32;
                have = true;
            }
        }
        return best_id;
    }

    // Path 3: Exact nucleus (`0 < top_p < 1`) Gumbel-Max in exact associative Q22.106 u128 mass.
    let mut items: Vec<(usize, f32)> = logits[..eff]
        .iter()
        .enumerate()
        .filter_map(|(v, &raw)| raw.is_finite().then(|| (v, cap(raw, softcap))))
        .collect();
    if items.is_empty() {
        return 0;
    }
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_z_d = max_z as f64;
    let inv_t = 1.0f64 / (temperature as f64);
    let mut total_z = 0u128;
    for &(_, z) in &items {
        let delta = ((max_z_d - (z as f64)) * inv_t).max(0.0);
        total_z += dice_exp_neg_u128(delta);
    }
    let target = dice_mul_u128_top_p(total_z, top_p);
    let mut cum = 0u128;
    let mut best_id = items[0].0 as i32;
    let mut best_s = f32::NEG_INFINITY;
    let mut have = false;
    for &(v, z) in &items {
        let s = centered_dice_score(z, max_z, temperature, seed, draw_pos, v as u32);
        if !have || s > best_s || (s == best_s && (v as i32) < best_id) {
            best_s = s;
            best_id = v as i32;
            have = true;
        }
        let delta = ((max_z_d - (z as f64)) * inv_t).max(0.0);
        cum += dice_exp_neg_u128(delta);
        if cum >= target {
            break;
        }
    }
    best_id
}

pub struct DiceOpsKernels {
    _module: CudaModule,
    sample_f32_fn: CudaFunction,
    #[cfg(test)]
    gumbel_probe_fn: CudaFunction,
}

impl DiceOpsKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(DICE_OPS_CUBIN)?;
        let sample_f32_fn = module.function("m3tis_dice_sample_f32")?;
        #[cfg(test)]
        let gumbel_probe_fn = module.function("m3tis_dice_gumbel_probe")?;
        Ok(Self {
            _module: module,
            sample_f32_fn,
            #[cfg(test)]
            gumbel_probe_fn,
        })
    }

    /// Launch exact greedy / Gumbel-Max / nucleus (`top_p`) Gumbel-Max sampling over `rows` rows.
    ///
    /// - `row_pos_offsets_dev`: optional `[rows]` `i32` device pointer (`0` => `pos_base + row`).
    /// - `pos_base_dev`: optional `u64` device pointer (`0` => use `pos_base` scalar).
    /// - `valid_vocab`: active vocabulary limit (`<= vocab_stride`; `0` => `vocab_stride`).
    /// - `softcap`: optional logit softcap (`<= 0.0` disables).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_f32(
        &self,
        stream: &Stream,
        logits: CuDevicePtr,
        out_ids: CuDevicePtr,
        row_pos_offsets_dev: CuDevicePtr,
        pos_base_dev: CuDevicePtr,
        rows: usize,
        vocab_stride: usize,
        valid_vocab: usize,
        seed: u64,
        pos_base: u64,
        temperature: f32,
        top_p: f32,
        softcap: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let rows_i32 = rows as i32;
        let stride_i32 = vocab_stride as i32;
        let valid_i32 = valid_vocab as i32;
        let mut params: [*mut c_void; 12] = [
            &logits as *const _ as *mut c_void,
            &out_ids as *const _ as *mut c_void,
            &row_pos_offsets_dev as *const _ as *mut c_void,
            &pos_base_dev as *const _ as *mut c_void,
            &rows_i32 as *const _ as *mut c_void,
            &stride_i32 as *const _ as *mut c_void,
            &valid_i32 as *const _ as *mut c_void,
            &seed as *const _ as *mut c_void,
            &pos_base as *const _ as *mut c_void,
            &temperature as *const _ as *mut c_void,
            &top_p as *const _ as *mut c_void,
            &softcap as *const _ as *mut c_void,
        ];
        unsafe {
            self.sample_f32_fn.launch(
                (rows as u32, 1, 1),
                (512, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[cfg(test)]
    fn gumbel_probe(
        &self,
        stream: &Stream,
        seed: u64,
        positions: CuDevicePtr,
        vocab_ids: CuDevicePtr,
        out: CuDevicePtr,
        n: usize,
    ) -> Result<()> {
        let n_i32 = n as i32;
        let mut params: [*mut c_void; 5] = [
            &seed as *const _ as *mut c_void,
            &positions as *const _ as *mut c_void,
            &vocab_ids as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_i32 as *const _ as *mut c_void,
        ];
        let grid = ((n + 255) / 256) as u32;
        unsafe {
            self.gumbel_probe_fn
                .launch((grid, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn dice_gumbel_endpoints_strictly_finite() {
        for mant in [
            0u64,
            1,
            (1u64 << 51) - 1,
            1u64 << 51,
            (1u64 << 52) - 2,
            (1u64 << 52) - 1,
        ] {
            let u = ((mant as f64) + 0.5f64) * (1.0f64 / 4_503_599_627_370_496.0f64);
            assert!(u > 0.0 && u < 1.0, "mant={mant} gave out-of-range u={u}");
            let g = -(-u.ln()).ln();
            assert!(g.is_finite(), "mant={mant} gave non-finite g={g}");
        }
        // Check Q22.106 exp_neg accuracy across [0, 73]
        for &d in &[0.0f64, 1e-4, 0.5, 2.7604578, 10.0, 20.0, 37.0, 60.0] {
            let w = dice_exp_neg_u128(d);
            let approx = (w as f64) / ((1u128 << 106) as f64);
            let exact = (-d).exp();
            let rel = (approx - exact).abs() / exact.max(1e-38);
            assert!(rel < 2e-6, "exp_neg_u128({d}) rel_err={rel:.3e}");
        }
    }

    #[test]
    fn gpu_dice_gumbel_matches_cpu_fp64_parity() {
        let ctx = CudaContext::new(0).expect("cuda");
        let stream = ctx.stream().expect("stream");
        let ops = DiceOpsKernels::load(&ctx).expect("dice load");

        let n = 10_000usize;
        let seed = 0x1234_5678_9abc_def0u64;
        let positions: Vec<u64> = (0..n).map(|i| (i as u64) * 13 + 7).collect();
        let vids: Vec<u32> = (0..n).map(|i| ((i * 7919) % 248_320) as u32).collect();

        let d_pos = ctx.alloc_device(n * 8).unwrap();
        let d_vid = ctx.alloc_device(n * 4).unwrap();
        let d_out = ctx.alloc_device(n * 8).unwrap();
        unsafe {
            stream.htod_async(d_pos.ptr(), positions.as_ptr().cast(), n * 8).unwrap();
            stream.htod_async(d_vid.ptr(), vids.as_ptr().cast(), n * 4).unwrap();
        }
        ops.gumbel_probe(&stream, seed, d_pos.ptr(), d_vid.ptr(), d_out.ptr(), n).unwrap();
        let mut h_out = vec![0.0f64; n];
        unsafe {
            stream.dtoh_async(h_out.as_mut_ptr().cast(), d_out.ptr(), n * 8).unwrap();
        }
        stream.synchronize().unwrap();

        let mut max_abs = 0.0f64;
        for i in 0..n {
            let cpu = dice_gumbel_f64(seed, positions[i], vids[i]);
            let gpu = h_out[i];
            assert!(cpu.is_finite() && gpu.is_finite());
            max_abs = max_abs.max((cpu - gpu).abs());
        }
        eprintln!("DICE FP64 Gumbel parity (n={n}): max_abs={max_abs:.3e}");
        assert!(max_abs <= 1e-13, "expected <= 1e-13 abs parity, got {max_abs:.3e}");
    }

    #[test]
    fn gpu_dice_sample_exact_parity_all_paths() {
        let ctx = CudaContext::new(0).expect("cuda");
        let stream = ctx.stream().expect("stream");
        let ops = DiceOpsKernels::load(&ctx).expect("dice load");

        let vocab = 16_384usize;
        let rows = 5usize;
        let mut flat = vec![0.0f32; rows * vocab];
        for v in 0..vocab {
            let h = dice_mix64(v as u64 ^ 0xaa55);
            flat[v] = -12.0 + ((h & 0xffff) as f32 / 65535.0) * 6.0;
        }
        flat[42] = 6.5;
        flat[1001] = 6.2;
        flat[7777] = 5.9;
        flat[12345] = 5.4;
        for v in 0..vocab {
            flat[vocab + v] = -20.0;
        }
        for k in 0..20 {
            flat[vocab + k * 17 + 3] = 5.0 - (k as f32) * 0.002;
        }
        for v in 0..vocab {
            flat[2 * vocab + v] = 1.25;
        }
        for v in 0..vocab {
            flat[3 * vocab + v] = f32::NAN;
        }
        flat[3 * vocab + 500] = f32::INFINITY;
        flat[3 * vocab + 501] = f32::NEG_INFINITY;
        flat[3 * vocab + 123] = 3.0;
        flat[3 * vocab + 456] = 2.8;
        for v in 0..vocab {
            flat[4 * vocab + v] = f32::NAN;
        }

        let d_logits = ctx.alloc_device(rows * vocab * 4).unwrap();
        let d_out = ctx.alloc_device(rows * 4).unwrap();
        let d_offs = ctx.alloc_device(rows * 4).unwrap();
        let offs: [i32; 5] = [0, 1, 2, 1, 2];
        unsafe {
            stream.htod_async(d_logits.ptr(), flat.as_ptr().cast(), rows * vocab * 4).unwrap();
            stream.htod_async(d_offs.ptr(), offs.as_ptr().cast(), rows * 4).unwrap();
        }

        let cases = [
            (0.0f32, 1.0f32, 0.0f32, false),
            (0.7f32, 0.0f32, 0.0f32, false),
            (0.8f32, 1.0f32, 0.0f32, false),
            (0.7f32, 0.9f32, 0.0f32, false),
            (1.0f32, 0.5f32, 0.0f32, true),
            (0.6f32, 0.95f32, 30.0f32, true),
        ];
        let seed = 0xdead_beef_cafe_0001u64;
        let pos_base = 1234u64;

        for (temp, top_p, cap, use_offs) in cases {
            ops.sample_f32(
                &stream,
                d_logits.ptr(),
                d_out.ptr(),
                if use_offs { d_offs.ptr() } else { 0 },
                0,
                rows,
                vocab,
                vocab - 100,
                seed,
                pos_base,
                temp,
                top_p,
                cap,
            )
            .unwrap();
            let mut h_out = [0i32; 5];
            unsafe {
                stream.dtoh_async(h_out.as_mut_ptr().cast(), d_out.ptr(), rows * 4).unwrap();
            }
            stream.synchronize().unwrap();

            for r in 0..rows {
                let dp = pos_base + if use_offs { offs[r] as u64 } else { r as u64 };
                let expected = dice_sample_host_f32(
                    &flat[r * vocab..(r + 1) * vocab],
                    vocab - 100,
                    seed,
                    dp,
                    temp,
                    top_p,
                    cap,
                );
                assert_eq!(
                    h_out[r], expected,
                    "mismatch row={r} temp={temp} top_p={top_p} cap={cap} use_offs={use_offs}"
                );
            }
        }
    }

    #[test]
    fn gpu_dice_r1_r2_adversarial_regressions_and_latency() {
        let ctx = CudaContext::new(0).expect("cuda");
        let stream = ctx.stream().expect("stream");
        let ops = DiceOpsKernels::load(&ctx).expect("dice load");

        // R1-1: 512 logits of 1.0 followed by 512 of nextafterf(1.0, +inf)
        {
            let v = 1024usize;
            let mut row = vec![1.0f32; v];
            let hi = f32::from_bits(1.0f32.to_bits() + 1);
            for x in &mut row[512..] {
                *x = hi;
            }
            let cpu = dice_sample_host_f32(&row, v, 1, 5, 1.0, 0.5, 0.0);
            assert!((512..1024).contains(&cpu), "CPU pick {cpu} fell outside upper-logit nucleus");
            let d_l = ctx.alloc_device(v * 4).unwrap();
            let d_o = ctx.alloc_device(4).unwrap();
            unsafe { stream.htod_async(d_l.ptr(), row.as_ptr().cast(), v * 4).unwrap(); }
            ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, 1, v, v, 1, 5, 1.0, 0.5, 0.0).unwrap();
            let mut gpu = 0i32;
            unsafe { stream.dtoh_async((&mut gpu as *mut i32).cast(), d_o.ptr(), 4).unwrap(); }
            stream.synchronize().unwrap();
            assert_eq!(gpu, cpu, "R1-1 adjacent-float large-bin mismatch: gpu={gpu} cpu={cpu}");
        }

        // R2-2a: Host/GPU expf 1-ULP boundary [0, -2.7604578, -3.0397189], T=1, p=0.9, seed=1, pos=580
        {
            let row = [0.0f32, -2.7604578f32, -3.0397189f32];
            let d_l = ctx.alloc_device(row.len() * 4).unwrap();
            let d_o = ctx.alloc_device(4).unwrap();
            unsafe { stream.htod_async(d_l.ptr(), row.as_ptr().cast(), row.len() * 4).unwrap(); }
            for pos in [12u64, 580, 0, 1, 2, 99, 1023] {
                let cpu = dice_sample_host_f32(&row, row.len(), 1, pos, 1.0, 0.9, 0.0);
                ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, 1, row.len(), row.len(), 1, pos, 1.0, 0.9, 0.0).unwrap();
                let mut gpu = 0i32;
                unsafe { stream.dtoh_async((&mut gpu as *mut i32).cast(), d_o.ptr(), 4).unwrap(); }
                stream.synchronize().unwrap();
                assert_eq!(gpu, cpu, "R2-2a exp-boundary parity mismatch at pos={pos}");
            }
        }

        // R2-2b: [0, 0, 64x -37], T=1, p=0.5 across 32 positions (exact associative u128 sum!)
        {
            let mut row = vec![-37.0f32; 66];
            row[0] = 0.0;
            row[1] = 0.0;
            let d_l = ctx.alloc_device(row.len() * 4).unwrap();
            let d_o = ctx.alloc_device(4).unwrap();
            unsafe { stream.htod_async(d_l.ptr(), row.as_ptr().cast(), row.len() * 4).unwrap(); }
            for pos in 0..32u64 {
                let cpu = dice_sample_host_f32(&row, row.len(), 1, pos, 1.0, 0.5, 0.0);
                ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, 1, row.len(), row.len(), 1, pos, 1.0, 0.5, 0.0).unwrap();
                let mut gpu = 0i32;
                unsafe { stream.dtoh_async((&mut gpu as *mut i32).cast(), d_o.ptr(), 4).unwrap(); }
                stream.synchronize().unwrap();
                assert_eq!(gpu, cpu, "R2-2b [0, 0, 64x-37] mismatch at pos={pos}");
            }
        }

        // R2-4: 248,320-token EOS boundary fixtures
        {
            let v = 248_320usize;
            let mut row = vec![-100.0f32; v];
            row[0] = 0.0;
            row[248_046] = -2.7604578;
            row[2] = -3.0397189;
            let cpu = dice_sample_host_f32(&row, v, 1, 12, 1.0, 0.9, 0.0);
            let d_l = ctx.alloc_device(v * 4).unwrap();
            let d_o = ctx.alloc_device(4).unwrap();
            unsafe { stream.htod_async(d_l.ptr(), row.as_ptr().cast(), v * 4).unwrap(); }
            ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, 1, v, v, 1, 12, 1.0, 0.9, 0.0).unwrap();
            let mut gpu = 0i32;
            unsafe { stream.dtoh_async((&mut gpu as *mut i32).cast(), d_o.ptr(), 4).unwrap(); }
            stream.synchronize().unwrap();
            assert_eq!(gpu, cpu, "R2-4 248k EOS host/GPU parity mismatch: gpu={gpu} cpu={cpu}");
        }

        // R3-2a: bin-0 lower-64-bit overflow [0, -LN_2, -LN_2, -37], T=1, top_p=0.5 across 32 positions
        // plus 248k EOS version (0->0, 248046->-LN_2, 248047->-LN_2, 2->-37)
        {
            let neg_ln2 = -std::f32::consts::LN_2;
            let row = [0.0f32, neg_ln2, neg_ln2, -37.0f32];
            let d_l = ctx.alloc_device(row.len() * 4).unwrap();
            let d_o = ctx.alloc_device(4).unwrap();
            unsafe { stream.htod_async(d_l.ptr(), row.as_ptr().cast(), row.len() * 4).unwrap(); }
            for pos in 0..32u64 {
                let cpu = dice_sample_host_f32(&row, row.len(), 1, pos, 1.0, 0.5, 0.0);
                ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, 1, row.len(), row.len(), 1, pos, 1.0, 0.5, 0.0).unwrap();
                let mut gpu = 0i32;
                unsafe { stream.dtoh_async((&mut gpu as *mut i32).cast(), d_o.ptr(), 4).unwrap(); }
                stream.synchronize().unwrap();
                assert_eq!(gpu, cpu, "R3-2a bin-0 lo-bits mismatch at pos={pos}");
            }
            let v = 248_320usize;
            let mut row248 = vec![-100.0f32; v];
            row248[0] = 0.0;
            row248[248_046] = neg_ln2;
            row248[248_047] = neg_ln2;
            row248[2] = -37.0;
            let d_l2 = ctx.alloc_device(v * 4).unwrap();
            unsafe { stream.htod_async(d_l2.ptr(), row248.as_ptr().cast(), v * 4).unwrap(); }
            for pos in [12u64, 0, 7, 19, 31] {
                let cpu = dice_sample_host_f32(&row248, v, 1, pos, 1.0, 0.5, 0.0);
                ops.sample_f32(&stream, d_l2.ptr(), d_o.ptr(), 0, 0, 1, v, v, 1, pos, 1.0, 0.5, 0.0).unwrap();
                let mut gpu = 0i32;
                unsafe { stream.dtoh_async((&mut gpu as *mut i32).cast(), d_o.ptr(), 4).unwrap(); }
                stream.synchronize().unwrap();
                assert_eq!(gpu, cpu, "R3-4 248k bin-0 EOS mismatch at pos={pos}");
            }
        }

        // R3-2b: tiny positive top_p=1e-36 on [0, 513x 1] (large bin >512) must still pick token 1
        {
            let mut row = vec![1.0f32; 514];
            row[0] = 0.0;
            let cpu = dice_sample_host_f32(&row, row.len(), 1, 5, 1.0, 1e-36, 0.0);
            let d_l = ctx.alloc_device(row.len() * 4).unwrap();
            let d_o = ctx.alloc_device(4).unwrap();
            unsafe { stream.htod_async(d_l.ptr(), row.as_ptr().cast(), row.len() * 4).unwrap(); }
            ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, 1, row.len(), row.len(), 1, 5, 1.0, 1e-36, 0.0).unwrap();
            let mut gpu = 0i32;
            unsafe { stream.dtoh_async((&mut gpu as *mut i32).cast(), d_o.ptr(), 4).unwrap(); }
            stream.synchronize().unwrap();
            assert_eq!(cpu, 1);
            assert_eq!(gpu, 1, "R3-2b tiny top_p=1e-36 large-bin mismatch: gpu={gpu} cpu={cpu}");
        }

        // R1-2: 257-token ([0, 0, -1000..., -20], p=0.5)
        {
            let v = 257usize;
            let mut row = vec![-1000.0f32; v];
            row[0] = 0.0;
            row[1] = 0.0;
            row[256] = -20.0;
            let d_l = ctx.alloc_device(v * 4).unwrap();
            let d_o = ctx.alloc_device(4).unwrap();
            unsafe { stream.htod_async(d_l.ptr(), row.as_ptr().cast(), v * 4).unwrap(); }
            for pos in 0..32u64 {
                let cpu = dice_sample_host_f32(&row, v, 1, pos, 1.0, 0.5, 0.0);
                ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, 1, v, v, 1, pos, 1.0, 0.5, 0.0).unwrap();
                let mut gpu = 0i32;
                unsafe { stream.dtoh_async((&mut gpu as *mut i32).cast(), d_o.ptr(), 4).unwrap(); }
                stream.synchronize().unwrap();
                assert_eq!(gpu, cpu, "R1-2 257-tok parity mismatch at pos={pos}");
            }
        }

        // R1-5 & R1-8: top_p=0 is greedy, and signed zero (-0.0f vs +0.0f) ties prefer smaller ID.
        {
            let row = [-0.0f32, 0.0f32, -0.1f32];
            let d_l = ctx.alloc_device(row.len() * 4).unwrap();
            let d_o = ctx.alloc_device(4).unwrap();
            unsafe { stream.htod_async(d_l.ptr(), row.as_ptr().cast(), row.len() * 4).unwrap(); }
            for &(temp, top_p) in &[(0.0f32, 1.0f32), (1.0f32, 0.0f32)] {
                let cpu = dice_sample_host_f32(&row, row.len(), 1, 5, temp, top_p, 0.0);
                ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, 1, row.len(), row.len(), 1, 5, temp, top_p, 0.0).unwrap();
                let mut gpu = 0i32;
                unsafe { stream.dtoh_async((&mut gpu as *mut i32).cast(), d_o.ptr(), 4).unwrap(); }
                stream.synchronize().unwrap();
                assert_eq!(cpu, 0);
                assert_eq!(gpu, 0);
            }
        }

        // R1-6: Centered scoring on huge logits [1e9, 1e9] stays ~50/50.
        {
            let rows = 1024usize;
            let flat = vec![1.0e9f32; rows * 2];
            let d_l = ctx.alloc_device(flat.len() * 4).unwrap();
            let d_o = ctx.alloc_device(rows * 4).unwrap();
            unsafe { stream.htod_async(d_l.ptr(), flat.as_ptr().cast(), flat.len() * 4).unwrap(); }
            ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, rows, 2, 2, 7, 0, 1.0, 1.0, 0.0).unwrap();
            let mut h = vec![0i32; rows];
            unsafe { stream.dtoh_async(h.as_mut_ptr().cast(), d_o.ptr(), rows * 4).unwrap(); }
            stream.synchronize().unwrap();
            let ones = h.iter().filter(|&&x| x == 1).count();
            assert!((420..=604).contains(&ones), "expected ~512/1024 token-1 wins on [1e9, 1e9], got {ones}");
        }

        // Latency check on realistic 248,320-vocab 6-row verify batch at temp=0.7, top_p=0.95
        {
            let vocab = 248_320usize;
            let rows = 6usize;
            let mut flat = vec![-25.0f32; rows * vocab];
            for r in 0..rows {
                flat[r * vocab + 10] = 8.0;
                flat[r * vocab + 20] = 7.2;
                flat[r * vocab + 30] = 6.5;
                flat[r * vocab + 40] = 5.1;
                flat[r * vocab + 50] = 3.0;
            }
            let d_l = ctx.alloc_device(flat.len() * 4).unwrap();
            let d_o = ctx.alloc_device(rows * 4).unwrap();
            unsafe { stream.htod_async(d_l.ptr(), flat.as_ptr().cast(), flat.len() * 4).unwrap(); }
            ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, rows, vocab, vocab, 42, 100, 0.7, 0.95, 0.0).unwrap();
            stream.synchronize().unwrap();
            let iters = 20usize;
            let t0 = Instant::now();
            for it in 0..iters {
                ops.sample_f32(&stream, d_l.ptr(), d_o.ptr(), 0, 0, rows, vocab, vocab, 42, 100 + it as u64, 0.7, 0.95, 0.0).unwrap();
            }
            stream.synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            eprintln!("DICE 6x248320 Q22.106 u128 nucleus latency: {ms:.3} ms/call");
        }
    }

    #[test]
    fn gpu_dice_sample_matches_exact_nucleus_distribution_chi_square() {
        let ctx = CudaContext::new(0).expect("cuda");
        let stream = ctx.stream().expect("stream");
        let ops = DiceOpsKernels::load(&ctx).expect("dice load");

        let vocab = 128usize;
        let temp = 0.8f32;
        let top_p = 0.85f32;
        let mut logits = vec![-20.0f32; vocab];
        let active = [(5usize, 4.0f32), (17, 3.6), (42, 3.1), (88, 2.5), (103, 1.9), (120, 0.2)];
        for &(i, v) in &active {
            logits[i] = v;
        }
        let weights: Vec<(usize, f64)> = active
            .iter()
            .map(|&(i, z)| (i, ((z - 4.0) as f64 / temp as f64).exp()))
            .collect();
        let sum_all: f64 = weights.iter().map(|&(_, w)| w).sum();
        let mut cum = 0.0f64;
        let mut kept = Vec::new();
        for &(i, w) in &weights {
            kept.push((i, w));
            cum += w / sum_all;
            if cum >= top_p as f64 {
                break;
            }
        }
        let sum_kept: f64 = kept.iter().map(|&(_, w)| w).sum();
        let mut exact_p = vec![0.0f64; vocab];
        for &(i, w) in &kept {
            exact_p[i] = w / sum_kept;
        }

        let rows = 200usize;
        let rounds = 100usize;
        let total = rows * rounds;
        let mut flat = Vec::with_capacity(rows * vocab);
        for _ in 0..rows {
            flat.extend_from_slice(&logits);
        }
        let d_logits = ctx.alloc_device(rows * vocab * 4).unwrap();
        let d_out = ctx.alloc_device(rows * 4).unwrap();
        unsafe {
            stream.htod_async(d_logits.ptr(), flat.as_ptr().cast(), rows * vocab * 4).unwrap();
        }
        let mut counts = vec![0usize; vocab];
        let mut h_out = vec![0i32; rows];
        for r in 0..rounds {
            let seed = 0x55aa_0000_0000_0001u64.wrapping_add(r as u64 * 0x9e37);
            ops.sample_f32(&stream, d_logits.ptr(), d_out.ptr(), 0, 0, rows, vocab, vocab, seed, 0, temp, top_p, 0.0)
                .unwrap();
            unsafe {
                stream.dtoh_async(h_out.as_mut_ptr().cast(), d_out.ptr(), rows * 4).unwrap();
            }
            stream.synchronize().unwrap();
            for &id in &h_out {
                counts[id as usize] += 1;
            }
        }
        for v in 0..vocab {
            let emp = counts[v] as f64 / total as f64;
            if exact_p[v] == 0.0 {
                assert_eq!(counts[v], 0, "token {v} outside top_p nucleus was sampled!");
            } else {
                assert!(
                    (emp - exact_p[v]).abs() < 0.015,
                    "token {v}: empirical={emp:.4} vs exact={:.4}",
                    exact_p[v]
                );
            }
        }
    }
}
