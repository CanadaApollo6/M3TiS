//! Safe Rust bindings to ZeroLang 0.13.0 statically verified x86-64 leaves, with
//! bit-exact pure-Rust reference implementations used both as the portable fallback on
//! non-`linux-x86_64` targets and as the differential test oracle.
//!
//! Each leaf under `kernels/zero/<name>/` is statically checked by `zero catalog verify`
//! against its SysV ABI, memory span, register preservation, and bounded loop contract,
//! SHA-256 verified by `build.rs`, and embedded directly into read-only `.text` via
//! `core::arch::global_asm!`. Every wrapper below chunks inputs strictly within the
//! contract-verified parameter bounds (`4096` bytes for JSON scanners, `1024` quads for
//! `b64_decode_fast`, `1024` pixels for `rgba_to_rgb`).

#[cfg(m3tis_zero_x86_64)]
core::arch::global_asm!(include_str!(concat!(env!("OUT_DIR"), "/m3tis_zero_leaves.S")));

#[cfg(m3tis_zero_x86_64)]
unsafe extern "C" {
    fn m3tis_zero_json_scan_str(buf: *const u8, len: usize) -> usize;
    fn m3tis_zero_json_scan_escape(buf: *const u8, len: usize) -> usize;
    fn m3tis_zero_b64_decode_fast(
        src: *const u8,
        n_quads: usize,
        dst: *mut u8,
        dst_len: usize,
        lut: *const u32,
    ) -> usize;
    fn m3tis_zero_rgba_to_rgb(dst: *mut u8, dst_len: usize, src: *const u8, n_pixels: usize);
    fn m3tis_zero_hwc_f32_to_norm_chw(
        src_hwc: *const f32,
        src_bytes: usize,
        dst_r: *mut f32,
        dst_g: *mut f32,
        dst_b: *mut f32,
        n_pixels: usize,
        rescale: f32,
        m0: f32,
        m1: f32,
        m2: f32,
        s0: f32,
        s1: f32,
        s2: f32,
    );
    fn m3tis_zero_rgb_u8_to_norm_chw_f32(
        src_rgb: *const u8,
        src_bytes: usize,
        dst_r: *mut f32,
        dst_g: *mut f32,
        dst_b: *mut f32,
        n_pixels: usize,
        rescale: f32,
        m0: f32,
        m1: f32,
        m2: f32,
        is0: f32,
        is1: f32,
        is2: f32,
    );
}

/// Verified contract domain maxima (must stay `<=` the `max` declared in each `contract.json`).
#[cfg(m3tis_zero_x86_64)]
const JSON_SCAN_MAX_LEN: usize = 4096;
#[cfg(m3tis_zero_x86_64)]
const B64_MAX_QUADS: usize = 1024;
#[cfg(m3tis_zero_x86_64)]
const RGBA_MAX_PIXELS: usize = 1024;
#[cfg(m3tis_zero_x86_64)]
const HWC_F32_MAX_PIXELS: usize = 256;
#[cfg(m3tis_zero_x86_64)]
const RGB_U8_MAX_PIXELS: usize = 1024;

/// 256-byte RFC 4648 (standard + URL-safe) decode table: `0..=63` for valid base64 bytes,
/// `0xFF` for whitespace, `=`, and invalid bytes.
pub(crate) const B64_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 26 {
        t[b'A' as usize + i] = i as u8;
        t[b'a' as usize + i] = (26 + i) as u8;
        i += 1;
    }
    let mut d = 0usize;
    while d < 10 {
        t[b'0' as usize + d] = (52 + d) as u8;
        d += 1;
    }
    t[b'+' as usize] = 62;
    t[b'-' as usize] = 62;
    t[b'/' as usize] = 63;
    t[b'_' as usize] = 63;
    t
};

/// 4x256 pre-shifted `u32` RFC 4648 decode table (4 KiB, L1D-resident) in little-endian
/// output byte order: `T0[b0] | T1[b1] | T2[b2] | T3[b3]` packs all 3 decoded bytes in
/// bits `0..23` with bit `31` set iff any of the 4 input bytes is invalid, whitespace, or `=`.
#[cfg_attr(not(m3tis_zero_x86_64), allow(dead_code))]
pub(crate) const B64_LUT_U32: [u32; 1024] = {
    let mut t = [0x8000_0000u32; 1024];
    let mut i = 0usize;
    while i < 256 {
        let v = B64_LUT[i];
        if v < 64 {
            let v = v as u32;
            t[i] = v << 2;
            t[256 + i] = (v >> 4) | ((v & 0x0F) << 12);
            t[512 + i] = ((v >> 2) << 8) | ((v & 0x03) << 22);
            t[768 + i] = v << 16;
        }
        i += 1;
    }
    t
};

/// Scan `buf` for the first byte equal to `b'"'`, `b'\\'`, or `>= 0x80`.
/// Every byte in `buf[..ret]` is guaranteed strictly `< 0x80` and neither `"` nor `\`.
#[inline]
pub(crate) fn json_scan_str(buf: &[u8]) -> usize {
    if buf.is_empty() {
        return 0;
    }
    #[cfg(m3tis_zero_x86_64)]
    {
        let mut offset = 0usize;
        while offset < buf.len() {
            let chunk = (buf.len() - offset).min(JSON_SCAN_MAX_LEN);
            // SAFETY: `chunk <= 4096` (`profile.max_input_bytes`) is inside the domain
            // statically verified by ZeroLang (`m3tis/json_scan_str`, baseline SSE2): reads
            // strictly within `buf[offset..offset + chunk]`, preserves all SysV callee-saved
            // registers, and returns `0..=chunk`.
            let n = unsafe { m3tis_zero_json_scan_str(buf.as_ptr().add(offset), chunk) };
            debug_assert!(n <= chunk);
            offset += n;
            if n < chunk {
                return offset;
            }
        }
        offset
    }
    #[cfg(not(m3tis_zero_x86_64))]
    {
        reference::json_scan_str(buf)
    }
}

/// Scan UTF-8 `buf` for the first byte needing JSON escaping (`"`, `\`, or `< 0x20`).
#[inline]
pub(crate) fn json_scan_escape(buf: &[u8]) -> usize {
    if buf.is_empty() {
        return 0;
    }
    #[cfg(m3tis_zero_x86_64)]
    {
        let mut offset = 0usize;
        while offset < buf.len() {
            let chunk = (buf.len() - offset).min(JSON_SCAN_MAX_LEN);
            // SAFETY: `chunk <= 4096` (`profile.max_input_bytes`) is inside the domain
            // statically verified by ZeroLang (`m3tis/json_scan_escape`, baseline SSE2): reads
            // strictly within `buf[offset..offset + chunk]`, preserves all SysV callee-saved
            // registers, and returns `0..=chunk`.
            let n = unsafe { m3tis_zero_json_scan_escape(buf.as_ptr().add(offset), chunk) };
            debug_assert!(n <= chunk);
            offset += n;
            if n < chunk {
                return offset;
            }
        }
        offset
    }
    #[cfg(not(m3tis_zero_x86_64))]
    {
        reference::json_scan_escape(buf)
    }
}

/// Decode up to `n_quads` contiguous valid RFC 4648 base64 4-byte quads from `src` directly
/// into `out`, returning the number of quads decoded (`0..=n_quads`).
#[inline]
pub(crate) fn b64_decode_fast_into_vec(out: &mut Vec<u8>, src: &[u8], n_quads: usize) -> usize {
    if n_quads == 0 {
        return 0;
    }
    assert!(src.len() >= n_quads * 4, "b64 src shorter than n_quads * 4");
    let needed = n_quads * 3;
    out.reserve(needed);
    let old_len = out.len();
    #[cfg(m3tis_zero_x86_64)]
    let decoded = {
        let spare = out.spare_capacity_mut();
        debug_assert!(spare.len() >= needed);
        let dst_base = spare.as_mut_ptr() as *mut u8;
        let mut total = 0usize;
        while total < n_quads {
            let chunk_quads = (n_quads - total).min(B64_MAX_QUADS);
            let chunk_dst_len = chunk_quads * 3;
            // SAFETY: `chunk_quads <= 1024` and `chunk_dst_len <= 3072` are strictly within
            // the contract domain statically verified by ZeroLang (`m3tis/b64_decode_fast`):
            // reads `src[total*4 .. (total+chunk_quads)*4]` and `B64_LUT_U32[..1024]` (4096 B),
            // writes strictly `dst_base[total*3 .. (total+d)*3]`, and returns `d <= chunk_quads`.
            // `spare` is disjoint from `src` and `B64_LUT_U32`.
            let d = unsafe {
                m3tis_zero_b64_decode_fast(
                    src.as_ptr().add(total * 4),
                    chunk_quads,
                    dst_base.add(total * 3),
                    chunk_dst_len,
                    B64_LUT_U32.as_ptr(),
                )
            };
            debug_assert!(d <= chunk_quads);
            total += d;
            if d < chunk_quads {
                break;
            }
        }
        total
    };
    #[cfg(not(m3tis_zero_x86_64))]
    let decoded = {
        let spare = out.spare_capacity_mut();
        let mut q = 0usize;
        while q < n_quads && (q + 1) * 3 <= spare.len() {
            let v0 = B64_LUT[src[q * 4] as usize];
            let v1 = B64_LUT[src[q * 4 + 1] as usize];
            let v2 = B64_LUT[src[q * 4 + 2] as usize];
            let v3 = B64_LUT[src[q * 4 + 3] as usize];
            if ((v0 | v1 | v2 | v3) & 0x80) != 0 {
                break;
            }
            let o = q * 3;
            spare[o].write((v0 << 2) | (v1 >> 4));
            spare[o + 1].write((v1 << 4) | (v2 >> 2));
            spare[o + 2].write((v2 << 6) | v3);
            q += 1;
        }
        q
    };
    debug_assert!(decoded <= n_quads);
    // SAFETY: Every byte in `old_len .. old_len + decoded * 3` was initialized within capacity.
    unsafe {
        out.set_len(old_len + decoded * 3);
    }
    decoded
}

/// Pack `rgba.len() / 4` RGBA8 pixels into a freshly allocated tightly packed RGB8 `Vec<u8>`.
#[inline]
pub(crate) fn rgba_to_rgb_vec(rgba: &[u8]) -> Vec<u8> {
    let n_pixels = rgba.len() / 4;
    if n_pixels == 0 {
        return Vec::new();
    }
    let dst_len = n_pixels * 3;
    let mut out = Vec::with_capacity(dst_len);
    #[cfg(m3tis_zero_x86_64)]
    {
        if std::is_x86_feature_detected!("ssse3") {
            let spare = out.spare_capacity_mut();
            debug_assert!(spare.len() >= dst_len);
            let dst_base = spare.as_mut_ptr() as *mut u8;
            let mut done = 0usize;
            while done < n_pixels {
                let chunk_px = (n_pixels - done).min(RGBA_MAX_PIXELS);
                let chunk_dst_len = chunk_px * 3;
                // SAFETY: SSSE3 (`pshufb`) availability was verified at runtime, and
                // `chunk_px <= 1024`, `chunk_dst_len <= 3072` are strictly within the contract
                // domain statically verified by ZeroLang (`m3tis/rgba_to_rgb`): reads
                // `rgba[done*4 .. (done+chunk_px)*4]` and writes every byte of
                // `dst_base[done*3 .. (done+chunk_px)*3]`, with `spare` disjoint from `rgba`.
                unsafe {
                    m3tis_zero_rgba_to_rgb(
                        dst_base.add(done * 3),
                        chunk_dst_len,
                        rgba.as_ptr().add(done * 4),
                        chunk_px,
                    );
                }
                done += chunk_px;
            }
            // SAFETY: Every byte in `0..dst_len` was written across the chunks above.
            unsafe {
                out.set_len(dst_len);
            }
            return out;
        }
    }
    reference::rgba_to_rgb_into_vec(&mut out, rgba);
    out
}

/// Deinterleave HWC `f32` RGB pixels into 3 planar CHW `f32` slices while applying
/// exact IEEE-754 `(x * rescale - mean[c]) / std[c]`.
#[inline]
pub(crate) fn hwc_f32_to_norm_chw(
    src_hwc: &[f32],
    dst_r: &mut [f32],
    dst_g: &mut [f32],
    dst_b: &mut [f32],
    rescale: f32,
    mean: [f32; 3],
    std: [f32; 3],
) {
    let n_pixels = dst_r.len();
    assert_eq!(dst_g.len(), n_pixels, "dst_g length mismatch");
    assert_eq!(dst_b.len(), n_pixels, "dst_b length mismatch");
    assert!(src_hwc.len() >= n_pixels * 3, "src_hwc shorter than 3 * n_pixels");
    if n_pixels == 0 {
        return;
    }
    #[cfg(m3tis_zero_x86_64)]
    {
        let valid = rescale.is_finite()
            && mean.iter().all(|v| v.is_finite())
            && std.iter().all(|v| v.is_finite() && *v != 0.0);
        if valid {
            let mut done = 0usize;
            while done < n_pixels {
                let chunk_px = (n_pixels - done).min(HWC_F32_MAX_PIXELS);
                // SAFETY: `chunk_px <= 256` (`src_bytes <= 3072`) and finite `f32` parameters
                // (`std[c] != 0.0`) satisfy the contract statically verified by ZeroLang
                // (`m3tis/hwc_f32_to_norm_chw`, baseline SSE2): reads
                // `src_hwc[done*3..(done+chunk_px)*3]` and writes the 3 disjoint slices cleanly.
                unsafe {
                    m3tis_zero_hwc_f32_to_norm_chw(
                        src_hwc.as_ptr().add(done * 3),
                        chunk_px * 12,
                        dst_r.as_mut_ptr().add(done),
                        dst_g.as_mut_ptr().add(done),
                        dst_b.as_mut_ptr().add(done),
                        chunk_px,
                        rescale,
                        mean[0],
                        mean[1],
                        mean[2],
                        std[0],
                        std[1],
                        std[2],
                    );
                }
                done += chunk_px;
            }
            return;
        }
    }
    reference::hwc_f32_to_norm_chw(src_hwc, dst_r, dst_g, dst_b, rescale, mean, std);
}

/// Deinterleave packed RGB8 pixels into 3 planar CHW `f32` slices while applying
/// `(x as f32 * rescale - mean[c]) * inv_std[c]`.
#[inline]
pub(crate) fn rgb_u8_to_norm_chw_f32(
    src_rgb: &[u8],
    dst_r: &mut [f32],
    dst_g: &mut [f32],
    dst_b: &mut [f32],
    rescale: f32,
    mean: [f32; 3],
    inv_std: [f32; 3],
) {
    let n_pixels = dst_r.len();
    assert_eq!(dst_g.len(), n_pixels, "dst_g length mismatch");
    assert_eq!(dst_b.len(), n_pixels, "dst_b length mismatch");
    assert!(src_rgb.len() >= n_pixels * 3, "src_rgb shorter than 3 * n_pixels");
    if n_pixels == 0 {
        return;
    }
    #[cfg(m3tis_zero_x86_64)]
    {
        let finite = rescale.is_finite()
            && mean.iter().all(|v| v.is_finite())
            && inv_std.iter().all(|v| v.is_finite());
        if finite && std::is_x86_feature_detected!("ssse3") {
            let mut done = 0usize;
            while done < n_pixels {
                let chunk_px = (n_pixels - done).min(RGB_U8_MAX_PIXELS);
                // SAFETY: SSSE3 (`pshufb`) availability was verified at runtime, and
                // `chunk_px <= 1024` (`src_bytes <= 3072`) with finite `f32` parameters satisfy
                // the contract statically verified by ZeroLang (`m3tis/rgb_u8_to_norm_chw_f32`):
                // reads `src_rgb[done*3..(done+chunk_px)*3]` and writes the 3 disjoint slices.
                unsafe {
                    m3tis_zero_rgb_u8_to_norm_chw_f32(
                        src_rgb.as_ptr().add(done * 3),
                        chunk_px * 3,
                        dst_r.as_mut_ptr().add(done),
                        dst_g.as_mut_ptr().add(done),
                        dst_b.as_mut_ptr().add(done),
                        chunk_px,
                        rescale,
                        mean[0],
                        mean[1],
                        mean[2],
                        inv_std[0],
                        inv_std[1],
                        inv_std[2],
                    );
                }
                done += chunk_px;
            }
            return;
        }
    }
    reference::rgb_u8_to_norm_chw_f32(src_rgb, dst_r, dst_g, dst_b, rescale, mean, inv_std);
}

/// Pure-Rust reference implementations (portable fallback + differential test oracle).
pub(crate) mod reference {
    use super::B64_LUT;

    #[allow(dead_code)]
    pub(crate) fn json_scan_str(buf: &[u8]) -> usize {
        let mut i = 0usize;
        while i < buf.len() {
            let c = buf[i];
            if c == b'"' || c == b'\\' || c >= 0x80 {
                return i;
            }
            i += 1;
        }
        buf.len()
    }

    #[allow(dead_code)]
    pub(crate) fn json_scan_escape(buf: &[u8]) -> usize {
        let mut i = 0usize;
        while i < buf.len() {
            let c = buf[i];
            if c == b'"' || c == b'\\' || c < 0x20 {
                return i;
            }
            i += 1;
        }
        buf.len()
    }

    #[allow(dead_code)]
    pub(crate) fn b64_decode_fast(src: &[u8], n_quads: usize, dst: &mut [u8]) -> usize {
        let mut q = 0usize;
        while q < n_quads && (q + 1) * 3 <= dst.len() {
            let v0 = B64_LUT[src[q * 4] as usize];
            let v1 = B64_LUT[src[q * 4 + 1] as usize];
            let v2 = B64_LUT[src[q * 4 + 2] as usize];
            let v3 = B64_LUT[src[q * 4 + 3] as usize];
            if ((v0 | v1 | v2 | v3) & 0x80) != 0 {
                return q;
            }
            let o = q * 3;
            dst[o] = (v0 << 2) | (v1 >> 4);
            dst[o + 1] = (v1 << 4) | (v2 >> 2);
            dst[o + 2] = (v2 << 6) | v3;
            q += 1;
        }
        q
    }

    pub(crate) fn rgba_to_rgb_into_vec(out: &mut Vec<u8>, rgba: &[u8]) {
        for px in rgba.chunks_exact(4) {
            out.push(px[0]);
            out.push(px[1]);
            out.push(px[2]);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn hwc_f32_to_norm_chw(
        src_hwc: &[f32],
        dst_r: &mut [f32],
        dst_g: &mut [f32],
        dst_b: &mut [f32],
        rescale: f32,
        mean: [f32; 3],
        std: [f32; 3],
    ) {
        for i in 0..dst_r.len() {
            let p = i * 3;
            dst_r[i] = (src_hwc[p] * rescale - mean[0]) / std[0];
            dst_g[i] = (src_hwc[p + 1] * rescale - mean[1]) / std[1];
            dst_b[i] = (src_hwc[p + 2] * rescale - mean[2]) / std[2];
        }
    }

    #[allow(dead_code)]
    pub(crate) fn rgb_u8_to_norm_chw_f32(
        src_rgb: &[u8],
        dst_r: &mut [f32],
        dst_g: &mut [f32],
        dst_b: &mut [f32],
        rescale: f32,
        mean: [f32; 3],
        inv_std: [f32; 3],
    ) {
        for i in 0..dst_r.len() {
            let p = i * 3;
            dst_r[i] = (src_rgb[p] as f32 * rescale - mean[0]) * inv_std[0];
            dst_g[i] = (src_rgb[p + 1] as f32 * rescale - mean[1]) * inv_std[1];
            dst_b[i] = (src_rgb[p + 2] as f32 * rescale - mean[2]) * inv_std[2];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{decode_base64, resize_rgb_area_f32};
    use crate::json::{json_quote, parse_json, JsonVal};

    #[test]
    fn json_scan_str_exhaustive_differential_bytes_lengths_and_alignments() {
        assert_eq!(json_scan_str(&[]), 0);
        // Clean ASCII of all lengths 0..=80 at every alignment 0..16.
        let clean = vec![b'A'; 128];
        for align in 0..16 {
            for len in 0..=80 {
                let s = &clean[align..align + len];
                assert_eq!(json_scan_str(s), reference::json_scan_str(s), "clean align={align} len={len}");
            }
        }
        // Multi-chunk boundaries around 4096 (verified contract limit).
        for total in [4095usize, 4096, 4097, 8191, 8192, 8193, 12345] {
            let mut big = vec![b'a'; total];
            assert_eq!(json_scan_str(&big), total);
            for hit in [0, 4095, 4096, 4097, total - 1] {
                if hit < total {
                    big[hit] = b'"';
                    assert_eq!(json_scan_str(&big), hit, "total={total} hit={hit}");
                    big[hit] = b'a';
                }
            }
        }
        // Every byte value 0x00..=0xFF at every position 0..=40 (covers every SSE2 lane bit 0..15
        // and scalar tail, verifying all 16 branchless CTZ16 outcomes).
        let mut buf = vec![b'x'; 64];
        for byte in 0u8..=255 {
            for pos in 0..=40 {
                buf.fill(b'x');
                buf[pos] = byte;
                for len in [pos + 1, pos + 16, 48] {
                    for align in [0usize, 1, 7, 15] {
                        let mut padded = vec![b'"'; align];
                        padded.extend_from_slice(&buf[..len]);
                        let s = &padded[align..];
                        let got = json_scan_str(s);
                        let want = reference::json_scan_str(s);
                        assert_eq!(
                            got, want,
                            "byte=0x{byte:02x} pos={pos} len={len} align={align}"
                        );
                    }
                }
            }
        }
        // Multiple stop bytes in the same 16-byte lane must return the earliest index.
        for first in 0..16 {
            for second in first + 1..16 {
                let mut lane = [b'a'; 32];
                lane[first] = b'\\';
                lane[second] = b'"';
                assert_eq!(json_scan_str(&lane), first);
                lane[first] = 0x80;
                lane[second] = b'\\';
                assert_eq!(json_scan_str(&lane), first);
            }
        }
    }

    #[test]
    fn json_scan_escape_exhaustive_differential_bytes_lengths_and_alignments() {
        assert_eq!(json_scan_escape(&[]), 0);
        // Non-ASCII UTF-8 bytes 0x80..=0xFF and printable ASCII (except " and \) must NOT stop.
        let mut non_stop = Vec::new();
        for b in 0x20u8..=0xFF {
            if b != b'"' && b != b'\\' {
                non_stop.push(b);
            }
        }
        for align in 0..16 {
            let s = &non_stop[align..];
            assert_eq!(json_scan_escape(s), s.len(), "align={align}");
        }
        // Multi-chunk boundaries around 4096 (verified contract limit).
        for total in [4095usize, 4096, 4097, 8192, 9001] {
            let mut big = vec![b'k'; total];
            assert_eq!(json_scan_escape(&big), total);
            for hit in [0, 4095, 4096, 4097, total - 1] {
                if hit < total {
                    big[hit] = b'\n';
                    assert_eq!(json_scan_escape(&big), hit, "total={total} hit={hit}");
                    big[hit] = b'k';
                }
            }
        }
        // Every byte 0x00..=0xFF at every position 0..=40.
        let mut buf = vec![b'z'; 64];
        for byte in 0u8..=255 {
            for pos in 0..=40 {
                buf.fill(b'z');
                buf[pos] = byte;
                for len in [pos + 1, pos + 16, 48] {
                    let s = &buf[..len];
                    let got = json_scan_escape(s);
                    let want = reference::json_scan_escape(s);
                    assert_eq!(got, want, "byte=0x{byte:02x} pos={pos} len={len}");
                }
            }
        }
        // Multiple stop bytes in the same 16-byte lane return the earliest index.
        for first in 0..16 {
            for second in first + 1..16 {
                let mut lane = [b'm'; 32];
                lane[first] = 0x00;
                lane[second] = b'"';
                assert_eq!(json_scan_escape(&lane), first);
                lane[first] = 0x1F;
                lane[second] = 0x0A;
                assert_eq!(json_scan_escape(&lane), first);
            }
        }
    }

    #[test]
    fn b64_decode_fast_exhaustive_differential_and_bounds() {
        const ALPHA: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        const URL_ALPHA: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

        // Test 0..=65 quads plus multi-chunk boundaries around 1024 quads (verified contract limit).
        let lengths: Vec<usize> = (0..=65)
            .chain([1023, 1024, 1025, 2048, 2051])
            .collect();
        for alpha in [ALPHA, URL_ALPHA] {
            for &n_quads in &lengths {
                let mut src = Vec::with_capacity(n_quads * 4 + 3);
                for i in 0..n_quads * 4 {
                    src.push(alpha[(i * 13 + 7) % 64]);
                }
                let mut got_vec = Vec::new();
                let got_q = b64_decode_fast_into_vec(&mut got_vec, &src, n_quads);
                let mut want_vec = vec![0u8; n_quads * 3];
                let want_q = reference::b64_decode_fast(&src, n_quads, &mut want_vec);
                assert_eq!(got_q, want_q, "n_quads={n_quads}");
                assert_eq!(got_vec, want_vec[..want_q * 3], "n_quads={n_quads}");
            }
        }

        // Stop across chunk boundary (quad 1023, 1024, 1025).
        for stop_q in [1023usize, 1024, 1025] {
            let n_quads = 2050;
            let mut src = vec![b'A'; n_quads * 4];
            src[stop_q * 4 + 2] = b'=';
            let mut got_vec = Vec::new();
            let got_q = b64_decode_fast_into_vec(&mut got_vec, &src, n_quads);
            assert_eq!(got_q, stop_q, "stop_q={stop_q}");
            assert_eq!(got_vec.len(), stop_q * 3);
        }

        // Inject every invalid/whitespace/padding byte at every slot 0..4 of quad 0, 1, 2, 3, 4.
        // Specifically exercises .L2 failing on quad 1 and falling back to .L1 to decode quad 0!
        for bad_byte in 0u8..=255 {
            if B64_LUT[bad_byte as usize] < 64 {
                continue;
            }
            for quad in 0..5 {
                for slot in 0..4 {
                    let mut src = *b"QUJDREVGR0hJSktMTU5PUFFS"; // 6 valid quads
                    src[quad * 4 + slot] = bad_byte;
                    let mut got_vec = vec![0xAAu8; 5]; // non-empty prefix must remain untouched
                    let got_q = b64_decode_fast_into_vec(&mut got_vec, &src, 6);
                    let mut want_buf = vec![0u8; 18];
                    let want_q = reference::b64_decode_fast(&src, 6, &mut want_buf);
                    assert_eq!(got_q, want_q, "bad=0x{bad_byte:02x} quad={quad} slot={slot}");
                    assert_eq!(&got_vec[..5], &[0xAAu8; 5]);
                    assert_eq!(
                        &got_vec[5..],
                        &want_buf[..want_q * 3],
                        "bad=0x{bad_byte:02x} quad={quad} slot={slot}"
                    );
                }
            }
        }

        // Direct FFI canary test for undersized dst_len (must never overwrite guard bytes).
        #[cfg(m3tis_zero_x86_64)]
        {
            let src = *b"QUJDREVGR0hJSktMTU5P"; // 5 quads = 15 decoded bytes
            for dst_len in 0..=16 {
                let mut dst = vec![0xCCu8; 24];
                let got_q = unsafe {
                    m3tis_zero_b64_decode_fast(
                        src.as_ptr(),
                        5,
                        dst.as_mut_ptr(),
                        dst_len,
                        B64_LUT_U32.as_ptr(),
                    )
                };
                let mut want = vec![0xCCu8; 24];
                let want_q = reference::b64_decode_fast(&src, 5, &mut want[..dst_len]);
                assert_eq!(got_q, want_q, "dst_len={dst_len}");
                assert_eq!(dst, want, "dst_len={dst_len} canary/content mismatch");
            }
        }
    }

    #[test]
    fn decode_base64_edge_cases_and_errors_match_rfc4648() {
        assert_eq!(decode_base64("").unwrap(), b"");
        assert_eq!(decode_base64("   \n\t\r  ").unwrap(), b"");
        assert_eq!(decode_base64("Zg==").unwrap(), b"f");
        assert_eq!(decode_base64("Zm8=").unwrap(), b"fo");
        assert_eq!(decode_base64("Zm9v").unwrap(), b"foo");
        assert_eq!(decode_base64("Zm9vYg").unwrap(), b"foob"); // unpadded len%4==2
        assert_eq!(decode_base64("Zm9vYmE").unwrap(), b"fooba"); // unpadded len%4==3
        // Whitespace mid-quad and MIME line-wrapping
        assert_eq!(decode_base64("SG\nVs\tbG\r8s IFdvcmxkIQ==").unwrap(), b"Hello, World!");
        let pem = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU2Nzg5+/QUJDREVGR0hJSktMTU5PUFFSUw\r\nQU==\n";
        let dec = decode_base64(pem).unwrap();
        assert_eq!(dec.len(), 58);
        assert_eq!(*dec.last().unwrap(), b'A');
        // 32 MiB decoded payload limit boundary (exact parity with scalar error check)
        let exact_32m_b64 = "A".repeat((32 * 1024 * 1024 / 3) * 4) + "AAA="; // 33_554_430 + 2 = 33_554_432 B
        assert_eq!(decode_base64(&exact_32m_b64).unwrap().len(), 32 * 1024 * 1024);
        let over_32m_b64 = "A".repeat((32 * 1024 * 1024 / 3 + 1) * 4); // 33_554_433 B > 32 MiB
        assert_eq!(
            decode_base64(&over_32m_b64).unwrap_err(),
            "decoded image exceeds 32 MiB limit"
        );
        // URL-safe characters (- and _)
        assert_eq!(decode_base64("-_8=").unwrap(), vec![0xFB, 0xFF]);
        // Exact error messages
        assert_eq!(decode_base64("=AAA").unwrap_err(), "invalid base64 padding");
        assert_eq!(decode_base64("A=AA").unwrap_err(), "invalid base64 padding");
        assert_eq!(decode_base64("AA=A").unwrap_err(), "unexpected base64 data after padding");
        assert_eq!(decode_base64("AA==AAAA").unwrap_err(), "unexpected base64 data after padding");
        assert_eq!(decode_base64("AA=").unwrap_err(), "incomplete base64 padded quartet");
        assert_eq!(decode_base64("A").unwrap_err(), "invalid trailing base64 length");
        assert_eq!(decode_base64("QUJD!AAA").unwrap_err(), "invalid base64 byte 0x21");
        assert_eq!(decode_base64("QUJDREV!").unwrap_err(), "invalid base64 byte 0x21");
    }

    #[test]
    fn rgba_to_rgb_exhaustive_differential_and_canary() {
        let counts: Vec<usize> = (0..=129)
            .chain([1023, 1024, 1025, 2048, 2053])
            .collect();
        for &n_pixels in &counts {
            let mut rgba = Vec::with_capacity(n_pixels * 4 + 3);
            for p in 0..n_pixels {
                rgba.push(((p * 3 + 1) & 0xFF) as u8);
                rgba.push(((p * 7 + 2) & 0xFF) as u8);
                rgba.push(((p * 11 + 3) & 0xFF) as u8);
                rgba.push(((p * 17 + 4) & 0xFF) as u8);
            }
            // Extra trailing non-multiple-of-4 bytes must be ignored (matching chunks_exact(4)).
            for extra in 0..=3 {
                let mut src = rgba.clone();
                src.resize(n_pixels * 4 + extra, 0xFE);
                let got = rgba_to_rgb_vec(&src);
                let mut want = Vec::with_capacity(n_pixels * 3);
                reference::rgba_to_rgb_into_vec(&mut want, &src);
                assert_eq!(got, want, "n_pixels={n_pixels} extra={extra}");
            }
        }

        // Direct FFI canary + unaligned src/dst check.
        #[cfg(m3tis_zero_x86_64)]
        if std::is_x86_feature_detected!("ssse3") {
            let mut src_raw = vec![0u8; 64];
            for (i, b) in src_raw.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(37).wrapping_add(13);
            }
            for src_off in 0..4 {
                for n_pixels in 0..=13 {
                    let src = &src_raw[src_off..src_off + n_pixels * 4];
                    let dst_len = n_pixels * 3;
                    let mut dst = vec![0x5Au8; dst_len + 16];
                    unsafe {
                        m3tis_zero_rgba_to_rgb(dst.as_mut_ptr(), dst_len, src.as_ptr(), n_pixels);
                    }
                    let mut want = Vec::with_capacity(dst_len);
                    reference::rgba_to_rgb_into_vec(&mut want, src);
                    assert_eq!(&dst[..dst_len], want.as_slice(), "src_off={src_off} n={n_pixels}");
                    assert!(
                        dst[dst_len..].iter().all(|&b| b == 0x5A),
                        "rgba_to_rgb overwrote canary for n={n_pixels}"
                    );
                }
            }
        }
    }

    #[test]
    fn json_parse_and_quote_controls_utf8_and_errors_parity() {
        // Roundtrip all ASCII controls 0x00..=0x1F + quotes + backslashes + multi-byte UTF-8,
        // plus dense escapes, CJK, Cyrillic, and nested escaped tool-call JSON.
        let mut tricky = String::new();
        for b in 0u8..0x20 {
            tricky.push(b as char);
        }
        tricky.push_str(
            "plain_ascii_longer_than_32_bytes_for_simd_loop\"\\/\u{00e9}\u{4e2d}\u{1F680}end\n\n\t\tПривет мир 你好世界 {\"a\":\"b\",\"c\":1}",
        );
        let quoted = json_quote(&tricky);
        let parsed = parse_json(quoted.as_bytes()).unwrap();
        assert_eq!(parsed, JsonVal::Str(tricky));

        // Surrogate pair + long plain prefix + long plain suffix (> 4096 bytes)
        let raw = format!("\"{}\\uD83D\\uDE00{}\"", "a".repeat(5000), "b".repeat(5000));
        assert_eq!(
            parse_json(raw.as_bytes()).unwrap(),
            JsonVal::Str(format!("{}\u{1F600}{}", "a".repeat(5000), "b".repeat(5000)))
        );

        // Unterminated strings of lengths 0..=40
        for len in 0..=40 {
            let mut s = vec![b'"'];
            s.extend(std::iter::repeat_n(b'x', len));
            assert!(parse_json(&s).is_err(), "unterminated len={len}");
        }

        // Invalid UTF-8 inside string must still error cleanly
        let bad_utf8 = b"\"aaaaaaaaaaaaaaaaaaaa\xff\"";
        assert!(parse_json(bad_utf8).is_err());
    }

    #[test]
    fn resize_rgb_area_f32_matches_f64_reference_across_box_and_bilinear() {
        fn ref_area(rgb: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
            if sw == dw && sh == dh {
                return rgb.iter().map(|&b| b as f32).collect();
            }
            let use_box = dw <= sw && dh <= sh;
            let mut tmp = vec![0.0f32; sh * dw * 3];
            if use_box {
                let sx_scale = sw as f64 / dw as f64;
                for dx in 0..dw {
                    let x0 = dx as f64 * sx_scale;
                    let x1 = (dx + 1) as f64 * sx_scale;
                    let s0 = (x0.floor() as usize).min(sw - 1);
                    let s1 = (x1.ceil() as usize).min(sw);
                    let inv = 1.0 / (x1 - x0);
                    for y in 0..sh {
                        let mut acc = [0.0f64; 3];
                        for sx in s0..s1 {
                            let w = (x1.min((sx + 1) as f64) - x0.max(sx as f64)) * inv;
                            if w > 0.0 {
                                let p = (y * sw + sx) * 3;
                                for c in 0..3 {
                                    acc[c] += rgb[p + c] as f64 * w;
                                }
                            }
                        }
                        for c in 0..3 {
                            tmp[(y * dw + dx) * 3 + c] = acc[c] as f32;
                        }
                    }
                }
            } else {
                let inv_sx = dw as f64 / sw as f64;
                let sx_scale = 1.0 / inv_sx;
                for dx in 0..dw {
                    let mut sx = (dx as f64 * sx_scale).floor() as isize;
                    let mut fx = ((dx as f64 + 1.0) - (sx as f64 + 1.0) * inv_sx) as f32;
                    fx = if fx <= 0.0 { 0.0 } else { fx - fx.floor() };
                    if sx < 0 { sx = 0; fx = 0.0; }
                    else if sx >= (sw as isize) - 1 { sx = (sw as isize) - 1; fx = 0.0; }
                    let sx0 = sx as usize;
                    let sx1 = (sx0 + 1).min(sw - 1);
                    for y in 0..sh {
                        for c in 0..3 {
                            tmp[(y * dw + dx) * 3 + c] =
                                rgb[(y * sw + sx0) * 3 + c] as f32 * (1.0 - fx)
                                + rgb[(y * sw + sx1) * 3 + c] as f32 * fx;
                        }
                    }
                }
            }
            let mut out = vec![0.0f32; dh * dw * 3];
            if use_box {
                let sy_scale = sh as f64 / dh as f64;
                for dy in 0..dh {
                    let y0 = dy as f64 * sy_scale;
                    let y1 = (dy + 1) as f64 * sy_scale;
                    let s0 = (y0.floor() as usize).min(sh - 1);
                    let s1 = (y1.ceil() as usize).min(sh);
                    let inv = 1.0 / (y1 - y0);
                    for dx in 0..dw {
                        let mut acc = [0.0f64; 3];
                        for sy in s0..s1 {
                            let w = (y1.min((sy + 1) as f64) - y0.max(sy as f64)) * inv;
                            if w > 0.0 {
                                let p = (sy * dw + dx) * 3;
                                for c in 0..3 {
                                    acc[c] += tmp[p + c] as f64 * w;
                                }
                            }
                        }
                        for c in 0..3 {
                            out[(dy * dw + dx) * 3 + c] = acc[c] as f32;
                        }
                    }
                }
            } else {
                let inv_sy = dh as f64 / sh as f64;
                let sy_scale = 1.0 / inv_sy;
                for dy in 0..dh {
                    let mut sy = (dy as f64 * sy_scale).floor() as isize;
                    let mut fy = ((dy as f64 + 1.0) - (sy as f64 + 1.0) * inv_sy) as f32;
                    fy = if fy <= 0.0 { 0.0 } else { fy - fy.floor() };
                    if sy < 0 { sy = 0; fy = 0.0; }
                    else if sy >= (sh as isize) - 1 { sy = (sh as isize) - 1; fy = 0.0; }
                    let sy0 = sy as usize;
                    let sy1 = (sy0 + 1).min(sh - 1);
                    for dx in 0..dw {
                        for c in 0..3 {
                            out[(dy * dw + dx) * 3 + c] =
                                tmp[(sy0 * dw + dx) * 3 + c] * (1.0 - fy)
                                + tmp[(sy1 * dw + dx) * 3 + c] * fy;
                        }
                    }
                }
            }
            out
        }

        let cases = [
            (37, 29, 19, 13, 2e-4f32), // box shrink
            (37, 29, 53, 41, 0.0f32),  // bilinear enlarge (bit-exact!)
            (37, 29, 19, 41, 0.0f32),  // mixed shrink+enlarge (bit-exact!)
            (17, 19, 17, 19, 0.0f32),  // identity
            (7, 5, 3, 2, 2e-4f32),     // small odd box
            (1, 1, 5, 3, 0.0f32),      // 1x1 enlarge
        ];
        for (sw, sh, dw, dh, tol) in cases {
            let mut rgb = vec![0u8; sw * sh * 3];
            for (i, b) in rgb.iter_mut().enumerate() {
                *b = ((i * 53 + 17) & 0xFF) as u8;
            }
            let got = resize_rgb_area_f32(&rgb, sw, sh, dw, dh);
            let want = ref_area(&rgb, sw, sh, dw, dh);
            assert_eq!(got.len(), want.len());
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                if tol == 0.0 {
                    assert_eq!(g.to_bits(), w.to_bits(), "{sw}x{sh}->{dw}x{dh} idx={i}: {g} vs {w}");
                } else {
                    assert!(
                        (g - w).abs() <= tol,
                        "{sw}x{sh}->{dw}x{dh} idx={i}: {g} vs {w} (diff {})",
                        (g - w).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn zerolang_bundles_pass_formal_cli_verification_if_installed() {
        let zero = std::env::var_os("ZERO_BIN")
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|h| std::path::PathBuf::from(h).join(".zerolang/bin/zero"))
                    .filter(|p| p.is_file())
            });
        let Some(zero_bin) = zero else {
            return;
        };
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/zero");
        for name in [
            "json_scan_str",
            "json_scan_escape",
            "b64_decode_fast",
            "rgba_to_rgb",
            "hwc_f32_to_norm_chw",
            "rgb_u8_to_norm_chw_f32",
        ] {
            let bdir = root.join(name);
            let hex = bdir.join("x86_64/code.hex");
            for (label, args) in [
                ("lint", vec!["lint", "--file", hex.to_str().unwrap(), "--json"]),
                ("validate", vec!["catalog", "validate", "--dir", bdir.to_str().unwrap(), "--json"]),
                ("verify", vec!["catalog", "verify", "--dir", bdir.to_str().unwrap(), "--json"]),
            ] {
                let out = std::process::Command::new(&zero_bin)
                    .args(&args)
                    .output()
                    .expect("run zero CLI");
                assert!(
                    out.status.success(),
                    "zero {label} failed for {name}:\n{}",
                    String::from_utf8_lossy(&out.stdout)
                );
            }
        }
    }

    #[test]
    fn hwc_f32_and_rgb_u8_norm_chw_match_reference_bit_exact() {
        use crate::image::{
            preprocess_pixtral_image, DecodedImage, PIXTRAL_DATASET_MEAN, PIXTRAL_DATASET_STD,
        };
        let rescale = 1.0f32 / 255.0f32;
        let mean = PIXTRAL_DATASET_MEAN;
        let std = PIXTRAL_DATASET_STD;
        let inv_std = [1.0f32 / std[0], 1.0 / std[1], 1.0 / std[2]];
        for &n in &[0usize, 1, 2, 3, 4, 5, 7, 14, 15, 16, 255, 256, 257, 513, 1023, 1024, 1025, 2049] {
            let mut src_u8 = vec![0u8; n * 3];
            let mut src_f32 = vec![0.0f32; n * 3];
            for i in 0..n * 3 {
                let v = ((i * 73 + 19) % 256) as u8;
                src_u8[i] = v;
                src_f32[i] = v as f32 + ((i % 7) as f32) * 0.125;
            }

            let (mut gr, mut gg, mut gb) = (vec![-9.0f32; n], vec![-9.0f32; n], vec![-9.0f32; n]);
            let (mut rr, mut rg, mut rb) = (vec![-9.0f32; n], vec![-9.0f32; n], vec![-9.0f32; n]);
            hwc_f32_to_norm_chw(&src_f32, &mut gr, &mut gg, &mut gb, rescale, mean, std);
            reference::hwc_f32_to_norm_chw(&src_f32, &mut rr, &mut rg, &mut rb, rescale, mean, std);
            for i in 0..n {
                assert_eq!(gr[i].to_bits(), rr[i].to_bits(), "hwc_f32 R mismatch n={n} i={i}");
                assert_eq!(gg[i].to_bits(), rg[i].to_bits(), "hwc_f32 G mismatch n={n} i={i}");
                assert_eq!(gb[i].to_bits(), rb[i].to_bits(), "hwc_f32 B mismatch n={n} i={i}");
            }

            let (mut ur, mut ug, mut ub) = (vec![-9.0f32; n], vec![-9.0f32; n], vec![-9.0f32; n]);
            let (mut wr, mut wg, mut wb) = (vec![-9.0f32; n], vec![-9.0f32; n], vec![-9.0f32; n]);
            rgb_u8_to_norm_chw_f32(&src_u8, &mut ur, &mut ug, &mut ub, rescale, mean, inv_std);
            reference::rgb_u8_to_norm_chw_f32(&src_u8, &mut wr, &mut wg, &mut wb, rescale, mean, inv_std);
            for i in 0..n {
                assert_eq!(ur[i].to_bits(), wr[i].to_bits(), "rgb_u8 R mismatch n={n} i={i}");
                assert_eq!(ug[i].to_bits(), wg[i].to_bits(), "rgb_u8 G mismatch n={n} i={i}");
                assert_eq!(ub[i].to_bits(), wb[i].to_bits(), "rgb_u8 B mismatch n={n} i={i}");
            }
        }

        // Zero-std fallback safety (must not enter ZeroLang leaf or panic).
        let src_z = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let (mut zr, mut zg, mut zb) = ([0.0f32; 2], [0.0f32; 2], [0.0f32; 2]);
        let (mut ezr, mut ezg, mut ezb) = ([0.0f32; 2], [0.0f32; 2], [0.0f32; 2]);
        hwc_f32_to_norm_chw(&src_z, &mut zr, &mut zg, &mut zb, 1.0, [0.0; 3], [0.0, 1.0, 2.0]);
        reference::hwc_f32_to_norm_chw(&src_z, &mut ezr, &mut ezg, &mut ezb, 1.0, [0.0; 3], [0.0, 1.0, 2.0]);
        assert_eq!(zr.map(f32::to_bits), ezr.map(f32::to_bits));
        assert_eq!(zg.map(f32::to_bits), ezg.map(f32::to_bits));
        assert_eq!(zb.map(f32::to_bits), ezb.map(f32::to_bits));

        // Exact bit-for-bit Pixtral parity against division formula on both same-size (28x28)
        // covering all 256 u8 values and resized (37x29 -> 56x56) inputs.
        for (w, h) in [(28u32, 28u32), (37, 29)] {
            let mut rgba = vec![255u8; (w * h * 4) as usize];
            for i in 0..(w * h) as usize {
                rgba[i * 4] = (i % 256) as u8;
                rgba[i * 4 + 1] = ((i * 3 + 7) % 256) as u8;
                rgba[i * 4 + 2] = ((i * 11 + 23) % 256) as u8;
            }
            let img = DecodedImage::from_rgba(w, h, rgba, false).unwrap();
            let got = preprocess_pixtral_image(&img, 14, 2, 1540).unwrap();
            let rgb = img.to_rgb_on_white();
            let resized = resize_rgb_area_f32(&rgb, w as usize, h as usize, got.width, got.height);
            let hw = got.width * got.height;
            for idx in 0..hw {
                for c in 0..3 {
                    let want = (resized[idx * 3 + c] * rescale - mean[c]) / std[c];
                    assert_eq!(
                        got.pixel_values_chw[c * hw + idx].to_bits(),
                        want.to_bits(),
                        "pixtral {w}x{h} bit mismatch at c={c} idx={idx}"
                    );
                }
            }
        }
    }
}
