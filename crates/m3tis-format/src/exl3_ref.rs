//! CPU reference for EXL3 tile decoding, FWHT128 and expert activations.
//!
//! exllamav3 packs each 16x16 tile as a ring of `4*k2` little-endian u32s, MSB first per word.
//! At Q2.5, 40 i16s make 20 u32s. The 256 weights append 2, 3, 2, 3, ... bits (mask 0xAAAA).
//! Position `p` ends at bit `end = floor((p+1)*k2/2)`. Its state is ring bits `[end-16,end)`.
//! For `p=8*lane+j`, row is `2*(lane%4)+(j&1)+8*((j>>1)&1)`, col is `lane/4+8*(j>>2)`.
//! The codebook maps that unsigned 16-bit state to the weight in the rotated basis.

pub const HAD_SCALE: f64 = 0.08838834764831845; // 1 / sqrt(128)

/// IEEE-754 binary16 -> f32 exact conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3FF;
        let f_exp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (f << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (frac << 13))
    }
}

/// Round-to-nearest-even f32 -> bf16 -> f32.
#[inline]
pub fn bf16_round(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let u = x.to_bits();
    let lsb = (u >> 16) & 1;
    let rounded = u.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    (bf16_round(x).to_bits() >> 16) as u16
}

/// Convert a slice to bfloat16 using the same rounding and NaN payload rules as [`f32_to_bf16`].
///
/// # Panics
/// Panics if the source and destination lengths differ.
#[inline]
pub fn f32_slice_to_bf16(src: &[f32], dst: &mut [u16]) {
    crate::zero_kernels::f32_to_bf16_rne(src, dst);
}

/// Supported EXL3 procedural codebooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exl3Codebook {
    Mcg = 1,
    Mul1 = 2,
}

/// Round f32 to IEEE-754 binary16 and convert back to f32.
#[inline]
pub fn f32_to_f16_round(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x7F_FFFF;
    let h: u16 = if exp > 15 {
        (sign << 15) | 0x7C00
    } else if exp < -24 {
        sign << 15
    } else if exp < -14 {
        let shift = (-14 - exp) as u32;
        let mant = 0x80_0000 | frac;
        let shifted = mant >> (13 + shift);
        let rem = mant & ((1u32 << (13 + shift)) - 1);
        let half = 1u32 << (12 + shift);
        let round_up = rem > half || (rem == half && (shifted & 1) != 0);
        (sign << 15) | ((shifted + u32::from(round_up)) as u16)
    } else {
        let h_exp = ((exp + 15) as u16) << 10;
        let shifted = frac >> 13;
        let rem = frac & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (shifted & 1) != 0);
        let combined = ((h_exp as u32) | shifted) + u32::from(round_up);
        (sign << 15) | (combined as u16)
    };
    f16_to_f32(h)
}

/// Exact MCG codebook decode for one 16-bit trellis state (matches `decode2_mcg` in exl3_moe.cu).
#[inline]
pub fn decode_mcg_state(state: u32) -> f32 {
    let x = (state.wrapping_mul(0xCBAC1FEDu32) & 0x8FFF8FFFu32) ^ 0x3B603B60u32;
    let lo = f16_to_f32((x & 0xFFFF) as u16);
    let hi = f16_to_f32((x >> 16) as u16);
    lo + hi
}

/// Exact MUL1 codebook decode for one 16-bit trellis state (matches `decode2_mul1` in exl3_moe.cu).
#[inline]
pub fn decode_mul1_state(state: u32) -> f32 {
    let x = state.wrapping_mul(0x83DCD12Du32);
    let bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF);
    // 0x6400..0x67FF in IEEE-754 fp16 represents exact integers 1024.0..2047.0.
    let s_f16 = f16_to_f32((0x6400u32 + bsum) as u16);
    let k_inv = f16_to_f32(0x1EEEu16);
    let k_bias = f16_to_f32(0xC931u16);
    f32_to_f16_round(s_f16 * k_inv + k_bias)
}

#[inline]
pub fn decode_exl3_state(state: u32, cb: Exl3Codebook) -> f32 {
    match cb {
        Exl3Codebook::Mcg => decode_mcg_state(state),
        Exl3Codebook::Mul1 => decode_mul1_state(state),
    }
}

/// Unpack one 16x16 EXL3 tile (`4 * k2` u32 words) into row-major `[16][16]` f32 (`W[k, n]`).
pub fn decode_exl3_tile_16x16(tile_words: &[u32], k2: usize, cb: Exl3Codebook) -> [f32; 256] {
    assert!((2..=16).contains(&k2));
    let tw = 4 * k2;
    assert_eq!(tile_words.len(), tw);
    let total_bits = tw * 32;
    let mut out = [0.0f32; 256];
    for lane in 0..32usize {
        for j in 0..8usize {
            let p = 8 * lane + j;
            let end = (p + 1) * k2 / 2;
            let start = (end + total_bits - 16) % total_bits;
            let word = start / 32;
            let pair = (u64::from(tile_words[word]) << 32) | u64::from(tile_words[(word + 1) % tw]);
            let state = ((pair >> (48 - start % 32)) & 0xffff) as u32;
            let row = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
            let col = (lane >> 2) + 8 * (j >> 2);
            out[row * 16 + col] = decode_exl3_state(state, cb);
        }
    }
    out
}

pub fn decode_mcg_tile_16x16(tile_words: &[u32], k2: usize) -> [f32; 256] {
    decode_exl3_tile_16x16(tile_words, k2, Exl3Codebook::Mcg)
}

/// Exact 128-point Walsh-Hadamard transform scaled by `1/sqrt(128)` matching GPU `fwht128`.
pub fn fwht128_scaled(data: &mut [f64]) {
    assert_eq!(data.len() % 128, 0);
    for blk in data.chunks_exact_mut(128) {
        // Local 4-element butterfly per lane (matches GPU thread-local butterfly)
        for lane in 0..32 {
            let base = lane * 4;
            let a = blk[base] + blk[base + 1];
            let b = blk[base] - blk[base + 1];
            let c = blk[base + 2] + blk[base + 3];
            let d = blk[base + 2] - blk[base + 3];
            blk[base] = a + c;
            blk[base + 1] = b + d;
            blk[base + 2] = a - c;
            blk[base + 3] = b - d;
        }
        // Warp shuffle butterfly across 32 lanes (masks 1, 2, 4, 8, 16)
        for m in [1usize, 2, 4, 8, 16] {
            for lane in 0..32 {
                if (lane & m) == 0 {
                    let other = lane | m;
                    for j in 0..4 {
                        let u = blk[lane * 4 + j];
                        let v = blk[other * 4 + j];
                        blk[lane * 4 + j] = u + v;
                        blk[other * 4 + j] = u - v;
                    }
                }
            }
        }
        for v in blk.iter_mut() {
            *v *= HAD_SCALE;
        }
    }
}

/// Reference EXL3 matvec (`y[N] = fwht128((fwht128(x * suh)) @ W_q) * svh`) in FP64.
#[allow(clippy::too_many_arguments)]
pub fn reference_exl3_matvec_cb(
    x: &[f32],         // [K]
    trellis: &[u8],    // [K/16, N/16, 4*k2] u32 little-endian
    k2: usize,         // 2 * bits
    suh_f16: &[u16],   // [K]
    svh_f16: &[u16],   // [N]
    k_dim: usize,
    n_dim: usize,
    cb: Exl3Codebook,
) -> Vec<f32> {
    let kt = k_dim / 16;
    let nt = n_dim / 16;
    let tw = 4 * k2;
    assert_eq!(trellis.len(), kt * nt * tw * 4);

    let mut xh: Vec<f64> = (0..k_dim)
        .map(|i| (x[i] as f64) * (f16_to_f32(suh_f16[i]) as f64))
        .collect();
    fwht128_scaled(&mut xh);

    let mut z = vec![0.0f64; n_dim];
    let mut tile_u32 = vec![0u32; tw];
    for ki in 0..kt {
        for ni in 0..nt {
            let off = (ki * nt + ni) * tw * 4;
            for w in 0..tw {
                tile_u32[w] = u32::from_le_bytes(trellis[off + w * 4..off + w * 4 + 4].try_into().unwrap());
            }
            let mat = decode_exl3_tile_16x16(&tile_u32, k2, cb);
            for r in 0..16 {
                let xv = xh[ki * 16 + r];
                for c in 0..16 {
                    z[ni * 16 + c] += xv * (mat[r * 16 + c] as f64);
                }
            }
        }
    }
    fwht128_scaled(&mut z);
    (0..n_dim)
        .map(|j| (z[j] * (f16_to_f32(svh_f16[j]) as f64)) as f32)
        .collect()
}

pub fn reference_exl3_matvec(
    x: &[f32],
    trellis: &[u8],
    k2: usize,
    suh_f16: &[u16],
    svh_f16: &[u16],
    k_dim: usize,
    n_dim: usize,
) -> Vec<f32> {
    reference_exl3_matvec_cb(x, trellis, k2, suh_f16, svh_f16, k_dim, n_dim, Exl3Codebook::Mcg)
}

/// Two-matrix ReLU² expert. Mask padding before the down projection mixes each FWHT block.
/// When compacting whole blocks, zero `svh_u[logical_inter..inter]` before slicing.
/// This keeps a retained tail inert even when the new logical width includes the padding.
#[allow(clippy::too_many_arguments)]
pub fn reference_exl3_relu2_expert_cb(
    x: &[f32],
    up_t: &[u8],
    down_t: &[u8],
    k2_u: usize,
    k2_d: usize,
    suh_u: &[u16],
    svh_u: &[u16],
    suh_d: &[u16],
    svh_d: &[u16],
    dims: usize,
    inter: usize,
    logical_inter: Option<usize>,
    cb: Exl3Codebook,
) -> Vec<f32> {
    let logical = logical_inter.unwrap_or(inter);
    assert!((1..=inter).contains(&logical));
    let mut act = reference_exl3_matvec_cb(x, up_t, k2_u, suh_u, svh_u, dims, inter, cb);
    for v in &mut act[..logical] {
        let u = v.max(0.0);
        *v = u * u;
    }
    act[logical..].fill(0.0);
    reference_exl3_matvec_cb(&act, down_t, k2_d, suh_d, svh_d, inter, dims, cb)
}

/// Reference complete EXL3 SwiGLU expert MLP (`down(swiglu(gate(x), up(x)))`) for any codebook.
#[allow(clippy::too_many_arguments)]
pub fn reference_exl3_expert_mlp_cb(
    x: &[f32],
    gate_t: &[u8],
    up_t: &[u8],
    down_t: &[u8],
    k2_g: usize,
    k2_u: usize,
    k2_d: usize,
    suh_g: &[u16],
    suh_u: &[u16],
    svh_g: &[u16],
    svh_u: &[u16],
    suh_d: &[u16],
    svh_d: &[u16],
    dims: usize,
    inter: usize,
    limit: f32,
    cb: Exl3Codebook,
) -> Vec<f32> {
    let g = reference_exl3_matvec_cb(x, gate_t, k2_g, suh_g, svh_g, dims, inter, cb);
    let u = reference_exl3_matvec_cb(x, up_t, k2_u, suh_u, svh_u, dims, inter, cb);
    let mut act = vec![0.0f32; inter];
    for i in 0..inter {
        let mut gg = bf16_round(g[i]);
        let mut uu = bf16_round(u[i]);
        if limit > 0.0 {
            if gg > limit {
                gg = limit;
            }
            if uu > limit {
                uu = limit;
            } else if uu < -limit {
                uu = -limit;
            }
        }
        let silu = bf16_round(gg / (1.0 + (-gg).exp()));
        act[i] = bf16_round(silu * uu);
    }
    reference_exl3_matvec_cb(&act, down_t, k2_d, suh_d, svh_d, inter, dims, cb)
}

#[allow(clippy::too_many_arguments)]
pub fn reference_exl3_expert_mlp(
    x: &[f32],
    gate_t: &[u8],
    up_t: &[u8],
    down_t: &[u8],
    k2_g: usize,
    k2_u: usize,
    k2_d: usize,
    suh_g: &[u16],
    suh_u: &[u16],
    svh_g: &[u16],
    svh_u: &[u16],
    suh_d: &[u16],
    svh_d: &[u16],
    dims: usize,
    inter: usize,
    limit: f32,
) -> Vec<f32> {
    reference_exl3_expert_mlp_cb(
        x,
        gate_t,
        up_t,
        down_t,
        k2_g,
        k2_u,
        k2_d,
        suh_g,
        suh_u,
        svh_g,
        svh_u,
        suh_d,
        svh_d,
        dims,
        inter,
        limit,
        Exl3Codebook::Mcg,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "generate FP16 fixtures with tools/exl3_expert_reference.py"]
    fn qwen_expert_tiles_match_exllamav3_fp16() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/exl3-reference");
        let (k, n) = (2560, 640);
        for (layer, k2) in [(4, 5), (0, 6)] {
            let packed = std::fs::read(dir.join(format!("layer{layer}.trellis"))).unwrap();
            let expected = std::fs::read(dir.join(format!("layer{layer}.weight.f16"))).unwrap();
            assert_eq!(packed.len(), k * n * k2 / 16);
            assert_eq!(expected.len(), k * n * 2);
            for (t, bytes) in packed.chunks_exact(16 * k2).enumerate() {
                let words: Vec<_> = bytes
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect();
                let tile = decode_exl3_tile_16x16(&words, k2, Exl3Codebook::Mul1);
                for (i, weight) in tile.into_iter().enumerate() {
                    let row = t / (n / 16) * 16 + i / 16;
                    let col = t % (n / 16) * 16 + i % 16;
                    let off = (row * n + col) * 2;
                    let bits = u16::from_le_bytes(expected[off..off + 2].try_into().unwrap());
                    assert_eq!(
                        weight.to_bits(), f16_to_f32(bits).to_bits(),
                        "layer {layer} [{row},{col}]"
                    );
                }
            }
        }
    }
}

/// Copy whole groups of eight tile rows (down) or columns (gate/up).
pub fn slice_exl3_trellis_blocks(
    src: &[u8],
    dims: usize,
    orig_inter: usize,
    k2: usize,
    mask: u32,
    down: bool,
) -> Vec<u8> {
    assert!(
        dims > 0 && dims % 16 == 0 && orig_inter > 0 && orig_inter % 128 == 0 && orig_inter <= 4096
    );
    assert!(u64::from(mask) >> (orig_inter / 128) == 0 && (2..=16).contains(&k2));
    assert_eq!(src.len(), dims / 16 * orig_inter * k2);
    let block = if down { 8 * dims * k2 } else { 128 * k2 };
    let mut dst = Vec::with_capacity(dims * 8 * k2 * mask.count_ones() as usize);
    for row in src.chunks_exact(block * (orig_inter / 128)) {
        for (b, bytes) in row.chunks_exact(block).enumerate() {
            if mask & (1 << b) != 0 {
                dst.extend_from_slice(bytes);
            }
        }
    }
    dst
}

pub fn slice_exl3_scale_blocks(src_f16_bytes: &[u8], orig_inter: usize, mask: u32) -> Vec<u8> {
    let mut dst = vec![0; mask.count_ones() as usize * 256];
    copy_exl3_scale_blocks(src_f16_bytes, orig_inter, mask, &mut dst);
    dst
}

pub fn copy_exl3_scale_blocks(src: &[u8], orig_inter: usize, mask: u32, dst: &mut [u8]) {
    assert!(
        orig_inter % 128 == 0 && orig_inter <= 4096 && u64::from(mask) >> (orig_inter / 128) == 0
    );
    assert_eq!(src.len(), orig_inter * 2);
    assert_eq!(dst.len(), mask.count_ones() as usize * 256);
    let mut out = dst.chunks_exact_mut(256);
    for (b, bytes) in src.chunks_exact(256).enumerate() {
        if mask & (1 << b) != 0 {
            out.next().unwrap().copy_from_slice(bytes);
        }
    }
}

#[test]
fn exl3_ref_exact_block_slicing() {
    let mut seed = 123456789u32;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let d = 256;
    for (n, mask) in [(640, 0b10101u32), (512, 0b1010)] {
        for k2 in [4, 5, 6, 8] {
            let [g, u, w] = std::array::from_fn(|_| {
                (0..d * n / 16 * k2)
                    .map(|_| rand() as u8)
                    .collect::<Vec<_>>()
            });
            let scales: [Vec<u16>; 6] = [d, d, n, n, n, d].map(|len| {
                (0..len)
                    .map(|_| 0x3000 | (rand() as u16 & 0x83ff))
                    .collect()
            });
            let x: Vec<_> = (0..d)
                .map(|_| rand() as i32 as f32 / i32::MAX as f32)
                .collect();
            let kept = mask.count_ones() as usize * 128;
            let mut full = scales.clone();
            let mut slim = scales.clone();
            for i in 2..=4 {
                for (b, block) in full[i].chunks_exact_mut(128).enumerate() {
                    if mask & (1 << b) == 0 {
                        block.fill(0);
                    }
                }
                let raw: Vec<_> = scales[i].iter().flat_map(|v| v.to_le_bytes()).collect();
                slim[i] = slice_exl3_scale_blocks(&raw, n, mask)
                    .chunks_exact(2)
                    .map(|v| u16::from_le_bytes([v[0], v[1]]))
                    .collect();
            }
            for cb in [Exl3Codebook::Mcg, Exl3Codebook::Mul1] {
                let run = |g: &[u8], u: &[u8], w: &[u8], s: &[Vec<u16>; 6], inter| {
                    reference_exl3_expert_mlp_cb(
                        &x, g, u, w, k2, k2, k2, &s[0], &s[1], &s[2], &s[3], &s[4], &s[5], d,
                        inter, 0., cb,
                    )
                };
                let expected = run(&g, &u, &w, &full, n);
                let got = run(
                    &slice_exl3_trellis_blocks(&g, d, n, k2, mask, false),
                    &slice_exl3_trellis_blocks(&u, d, n, k2, mask, false),
                    &slice_exl3_trellis_blocks(&w, d, n, k2, mask, true),
                    &slim,
                    kept,
                );
                assert_eq!(got, expected, "n={n} k2={k2} cb={cb:?}");
                assert!(got.iter().any(|&v| v != 0.));
            }
        }
    }
}

#[test]
fn exl3_ref_exact_block_slicing_relu2_and_situ() {
    use Exl3Codebook::{Mcg, Mul1};

    fn situ(g: f32, u: f32) -> f32 {
        let gc = 4.0 * (g / 4.0).tanh();
        let uc = 25.0 * (u / 25.0).tanh();
        let sigmoid = 1.0 / (1.0 + (-g).exp());
        (gc * sigmoid) * uc
    }
    // A capped sigmoid would leave a much larger negative tail.
    assert!((situ(-12.0, 50.0) + 0.00058939).abs() < 1e-6);

    let mut seed = 123456789u32;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let d = 128;
    for (cb, n, logical, widths, masks) in [
        (Mul1, 1920, 1856, &[4, 5, 6, 7, 8, 10][..], &[0x4000u32, 0x5555, 0x2aaa, 0x3fff][..]),
        (Mcg, 2304, 2304, &[4, 6][..], &[0x20001, 0x0aaaa, 0x1555b][..]),
    ] {
        for &k2 in widths {
            let [gate, up, down] = std::array::from_fn(|_| {
                (0..d * n / 16 * k2).map(|_| rand() as u8).collect::<Vec<_>>()
            });
            let x: Vec<_> = (0..d).map(|_| rand() as i32 as f32 / i32::MAX as f32).collect();
            let [sg, su, vg, mut vu, sd, vd] = [d, d, n, n, n, d].map(|len| {
                (0..len).map(|_| 0x3800 | (rand() as u16 & 0x83ff)).collect::<Vec<_>>()
            });
            // Keep nonzero source padding to test logical_inter independently of the sliced scales.
            let u = reference_exl3_matvec_cb(&x, &up, k2, &su, &vu, d, n, cb);
            let g = if cb == Mcg {
                reference_exl3_matvec_cb(&x, &gate, k2, &sg, &vg, d, n, cb)
            } else {
                Vec::new()
            };
            let padded_vu = vu.clone();
            vu[logical..].fill(0);
            for &mask in masks {
                let kept = mask.count_ones() as usize * 128;
                let slice = |scale: &[u16]| {
                    let raw: Vec<_> = scale.iter().flat_map(|v| v.to_le_bytes()).collect();
                    slice_exl3_scale_blocks(&raw, n, mask).chunks_exact(2)
                        .map(|v| u16::from_le_bytes([v[0], v[1]])).collect::<Vec<_>>()
                };
                let mut act = vec![0.0; n];
                for i in 0..logical {
                    if mask & (1 << (i / 128)) != 0 {
                        act[i] = match cb {
                            Mul1 => u[i].max(0.0).powi(2),
                            Mcg => situ(g[i], u[i]),
                        };
                    }
                }
                let expected = reference_exl3_matvec_cb(&act, &down, k2, &sd, &vd, n, d, cb);
                let slim_up = slice_exl3_trellis_blocks(&up, d, n, k2, mask, false);
                let slim_down = slice_exl3_trellis_blocks(&down, d, n, k2, mask, true);
                let got = match cb {
                    Mul1 => {
                        let mut full_sd = sd.clone();
                        for (b, block) in full_sd.chunks_exact_mut(128).enumerate() {
                            if mask & (1 << b) == 0 {
                                block.fill(0);
                            }
                        }
                        assert_eq!(reference_exl3_relu2_expert_cb(
                            &x, &up, &down, k2, k2, &su, &padded_vu, &full_sd, &vd,
                            d, n, Some(logical), cb,
                        ), expected);
                        reference_exl3_relu2_expert_cb(
                            &x, &slim_up, &slim_down, k2, k2, &su, &slice(&vu), &slice(&sd), &vd,
                            d, kept, None, cb,
                        )
                    }
                    Mcg => {
                        let slim_gate = slice_exl3_trellis_blocks(&gate, d, n, k2, mask, false);
                        let g = reference_exl3_matvec_cb(&x, &slim_gate, k2, &sg, &slice(&vg), d, kept, cb);
                        let u = reference_exl3_matvec_cb(&x, &slim_up, k2, &su, &slice(&vu), d, kept, cb);
                        let act: Vec<_> = g.into_iter().zip(u).map(|(g, u)| situ(g, u)).collect();
                        reference_exl3_matvec_cb(&act, &slim_down, k2, &slice(&sd), &vd, kept, d, cb)
                    }
                };
                assert_eq!(got, expected, "cb={cb:?} k2={k2} mask={mask:#x}");
                assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|&v| v != 0.0));
            }
        }
    }
}
