/// Round-to-nearest-even FP4 E2M1 encoding (`0..=15`) of a pre-scaled float `v`.
#[inline]
pub fn quantize_e2m1_rne(v: f32) -> u8 {
    let a = v.abs();
    let code: u8 = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    if v < 0.0 && code != 0 { code | 8 } else { code }
}

/// Quantize a 32-element block of dequantized FP4 values into OCP MXFP4 (`16` nibble bytes + `1`
/// UE8M0 shared scale byte) using OCP `floor(log2(amax)) - 2`. Because every input is an FP4 E2M1
/// value scaled by a power of two, `amax / 2^(floor(log2(amax)) - 2)` is always in `[4.0, 6.0]`.
pub fn quantize_mxfp4_block(vals: &[f32; 32]) -> std::result::Result<([u8; 16], u8), String> {
    let mut amax = 0.0f32;
    for &v in vals {
        if !v.is_finite() {
            return Err("non-finite value encountered during MXFP4 block repack".to_owned());
        }
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        return Ok(([0u8; 16], 0u8));
    }
    let exp_unbiased: i32 = {
        let bits = amax.to_bits();
        let raw_exp = ((bits >> 23) & 0xFF) as i32;
        if raw_exp > 0 {
            raw_exp - 127
        } else {
            let mant = bits & 0x7F_FFFF;
            let lz = mant.leading_zeros() as i32;
            (31 - lz) - 149
        }
    };
    let s_exp = (exp_unbiased - 2 + 127).clamp(1, 254) as u8;
    let sc = f32::from_bits(u32::from(s_exp) << 23);
    let mut out = [0u8; 16];
    for i in 0..16 {
        let q0 = quantize_e2m1_rne(vals[2 * i] / sc);
        let q1 = quantize_e2m1_rne(vals[2 * i + 1] / sc);
        out[i] = q0 | (q1 << 4);
    }
    if out.iter().all(|&b| b == 0) {
        return Ok(([0u8; 16], 0u8));
    }
    Ok((out, s_exp))
}
