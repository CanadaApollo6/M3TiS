//! Zero-dependency clean-room image & base64 codec for M3TiS native vision encoders.
//!
//! Supports:
//! - Base64 & `data:image/...;base64,...` URI decoding
//! - PNG (RFC 1950 zlib + RFC 1951 DEFLATE, color types 0/2/3/4/6, bit depths 1/2/4/8/16,
//!   `PLTE`/`tRNS`, filters 0-4, Adam7 interlacing)
//! - JPEG (Baseline `SOF0`, Extended Sequential `SOF1`, and Progressive `SOF2` DCT,
//!   1/3/4 components, arbitrary H/V subsampling, `DRI`/`RST` restart intervals, Adobe `APP14`)
//! - BMP (24-bit & 32-bit uncompressed `BI_RGB`) and binary PPM/PGM (`P5`/`P6`)
//! - Exact PIL-style separable bicubic resizer (with downscale antialiasing), Qwen3-VL
//!   `smart_resize`, Inkling-2 RGBA checkerboard compositing, and FIPS 180-4 SHA-256 content hashing.

use std::fs;
use std::path::Path;

/// Maximum encoded image byte payload accepted by decoder (32 MiB).
pub const MAX_IMAGE_FILE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum width or height accepted by decoder.
pub const MAX_IMAGE_DIM: u32 = 16_384;
/// Maximum decoded pixel count (`width * height`) accepted by decoder.
pub const MAX_IMAGE_PIXELS: u64 = 64_000_000;

/// Decoded RGBA8 image with exact source alpha presence tracking.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    width: u32,
    height: u32,
    /// Tightly packed row-major RGBA8 (`width * height * 4` bytes).
    rgba: Vec<u8>,
    /// True when the source image carried an alpha channel with any pixel `a < 255`.
    has_alpha: bool,
    /// SHA-256 digest of the canonical decoded RGBA pixels + dimensions for collision-free prefix keys.
    content_sha256: [u8; 32],
}

impl DecodedImage {
    pub fn from_rgba(width: u32, height: u32, rgba: Vec<u8>, has_alpha: bool) -> Result<Self, String> {
        let expect = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "image byte size overflow".to_owned())?;
        if width == 0 || height == 0 || rgba.len() != expect {
            return Err(format!(
                "invalid decoded RGBA buffer: {}x{}, len={} expected={expect}",
                width,
                height,
                rgba.len()
            ));
        }
        let mut hasher = Sha256::new();
        hasher.update(&width.to_le_bytes());
        hasher.update(&height.to_le_bytes());
        hasher.update(&[u8::from(has_alpha)]);
        hasher.update(&rgba);
        let content_sha256 = hasher.finalize();
        Ok(Self {
            width,
            height,
            rgba,
            has_alpha,
            content_sha256,
        })
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    #[inline]
    pub fn has_alpha(&self) -> bool {
        self.has_alpha
    }

    #[inline]
    pub fn content_sha256(&self) -> [u8; 32] {
        self.content_sha256
    }

    /// Convert to tightly packed RGB8 by dropping alpha (matches `PIL.Image.convert("RGB")`).
    pub fn to_rgb(&self) -> Vec<u8> {
        crate::zero_kernels::rgba_to_rgb_vec(&self.rgba)
    }

    /// Convert to tightly packed RGB8, compositing alpha onto a solid white `(255, 255, 255)`
    /// background when `has_alpha` is true (exact match to `transformers.image_transforms.convert_to_rgb`
    /// using `PIL.Image.alpha_composite((255, 255, 255, 255), image).convert("RGB")`).
    pub fn to_rgb_on_white(&self) -> Vec<u8> {
        if !self.has_alpha {
            return self.to_rgb();
        }
        let n = (self.width as usize) * (self.height as usize);
        let mut out = Vec::with_capacity(n * 3);
        for px in self.rgba.chunks_exact(4) {
            let a = px[3] as i32;
            let inv_a = 255 - a;
            for c in 0..3 {
                let v = (px[c] as i32 * a + 255 * inv_a + 127) / 255;
                out.push(v.clamp(0, 255) as u8);
            }
        }
        out
    }

    /// Convert to tightly packed RGB8, compositing alpha onto an 8x8 `(204, 153)` checkerboard
    /// when `has_alpha` is true (exact match to `Inkling2ImageProcessor.convert_to_rgb`).
    pub fn to_rgb_checkerboard(&self) -> Vec<u8> {
        if !self.has_alpha {
            return self.to_rgb();
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            let cy = y >> 3;
            for x in 0..w {
                let bg = if ((cy + (x >> 3)) & 1) == 0 { 204i32 } else { 153i32 };
                let idx = (y * w + x) * 4;
                let a = self.rgba[idx + 3] as i32;
                let inv_a = 255 - a;
                for c in 0..3 {
                    let v = (self.rgba[idx + c] as i32 * a + bg * inv_a + 127) / 255;
                    out.push(v.clamp(0, 255) as u8);
                }
            }
        }
        out
    }
}

/// Load and decode a local image file (`PNG`, `JPEG`, `BMP`, `PPM`, `PGM`).
pub fn decode_image_file(path: &Path) -> Result<DecodedImage, String> {
    let meta = fs::metadata(path).map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
    if meta.len() as usize > MAX_IMAGE_FILE_BYTES {
        return Err(format!(
            "image file {} exceeds {} MiB limit",
            path.display(),
            MAX_IMAGE_FILE_BYTES / (1024 * 1024)
        ));
    }
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    decode_image_bytes(&bytes)
}

/// Decode an OpenAI `image_url` string (`data:image/...;base64,...`).
/// Rejects remote `http://`/`https://` URLs cleanly.
pub fn decode_image_url(url: &str) -> Result<DecodedImage, String> {
    decode_image_url_with_budget(url, (MAX_IMAGE_PIXELS as usize).saturating_mul(4))
}

/// Decode an OpenAI `image_url` string (`data:image/...;base64,...`), enforcing a maximum
/// decoded RGBA byte budget (`width * height * 4 <= max_rgba_bytes`) before allocating raster buffers.
pub fn decode_image_url_with_budget(url: &str, max_rgba_bytes: usize) -> Result<DecodedImage, String> {
    let trimmed = url.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(
            "remote http(s) image URLs are not supported; pass a base64 data:image/... URI"
                .to_owned(),
        );
    }
    if trimmed.starts_with("data:") {
        let raw = decode_data_uri(trimmed)?;
        return decode_image_bytes_with_budget(&raw, max_rgba_bytes);
    }
    Err("unsupported image_url scheme (expected data:image/<type>;base64,...)".to_owned())
}

/// Decode a `data:<mime>;base64,<payload>` URI into raw bytes.
pub fn decode_data_uri(uri: &str) -> Result<Vec<u8>, String> {
    let rest = uri
        .strip_prefix("data:")
        .ok_or_else(|| "missing data: prefix".to_owned())?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed data URI: missing comma separator".to_owned())?;
    let is_b64 = meta
        .split(';')
        .any(|part| part.trim().eq_ignore_ascii_case("base64"));
    if !is_b64 {
        return Err("data URI must use ;base64 encoding".to_owned());
    }
    decode_base64(payload)
}

/// Decode RFC 4648 base64 (standard or URL-safe, ignoring ASCII whitespace).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let max_b64_chars = (MAX_IMAGE_FILE_BYTES / 3 + 2) * 4;
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity((bytes.len() / 4).saturating_mul(3).min(MAX_IMAGE_FILE_BYTES));
    let mut buf = [0u8; 4];
    let mut n = 0usize;
    let mut seen_chars = 0usize;
    let mut pad = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        if n == 0 && pad == 0 {
            let max_quads = ((bytes.len() - i) / 4)
                .min((MAX_IMAGE_FILE_BYTES - out.len()) / 3)
                .min(max_b64_chars.saturating_sub(seen_chars) / 4);
            if max_quads > 0 {
                let decoded = crate::zero_kernels::b64_decode_fast_into_vec(
                    &mut out,
                    &bytes[i..i + max_quads * 4],
                    max_quads,
                );
                if decoded > 0 {
                    i += decoded * 4;
                    seen_chars += decoded * 4;
                    continue;
                }
            }
        }

        let b = bytes[i];
        i += 1;
        if b.is_ascii_whitespace() {
            continue;
        }
        seen_chars += 1;
        if seen_chars > max_b64_chars {
            return Err("base64 image payload exceeds 32 MiB limit".to_owned());
        }
        if b == b'=' {
            if n < 2 {
                return Err("invalid base64 padding".to_owned());
            }
            pad += 1;
            buf[n] = 0;
            n += 1;
        } else {
            if pad > 0 {
                return Err("unexpected base64 data after padding".to_owned());
            }
            let val = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' | b'-' => 62,
                b'/' | b'_' => 63,
                _ => return Err(format!("invalid base64 byte 0x{b:02x}")),
            };
            buf[n] = val;
            n += 1;
        }
        if n == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad == 0 {
                out.push((buf[2] << 6) | buf[3]);
            }
            if out.len() > MAX_IMAGE_FILE_BYTES {
                return Err("decoded image exceeds 32 MiB limit".to_owned());
            }
            n = 0;
            if pad > 0 {
                // Only whitespace may follow final padded quartet.
                pad = 3;
            }
        }
    }
    if n != 0 {
        if pad > 0 {
            return Err("incomplete base64 padded quartet".to_owned());
        }
        if n == 1 {
            return Err("invalid trailing base64 length".to_owned());
        }
        out.push((buf[0] << 2) | (buf[1] >> 4));
        if n == 3 {
            out.push((buf[1] << 4) | (buf[2] >> 2));
        }
    }
    Ok(out)
}

/// Decode an image from raw file bytes (`PNG`, `JPEG`, `BMP`, `PPM`/`PGM`).
pub fn decode_image_bytes(bytes: &[u8]) -> Result<DecodedImage, String> {
    decode_image_bytes_with_budget(bytes, (MAX_IMAGE_PIXELS as usize).saturating_mul(4))
}

/// Decode an image from raw file bytes, rejecting headers whose decoded RGBA buffer
/// (`width * height * 4`) would exceed `max_rgba_bytes` before allocating raster buffers.
pub fn decode_image_bytes_with_budget(
    bytes: &[u8],
    max_rgba_bytes: usize,
) -> Result<DecodedImage, String> {
    if bytes.is_empty() {
        return Err("empty image payload".to_owned());
    }
    if bytes.len() > MAX_IMAGE_FILE_BYTES {
        return Err(format!(
            "image payload ({} bytes) exceeds {} MiB limit",
            bytes.len(),
            MAX_IMAGE_FILE_BYTES / (1024 * 1024)
        ));
    }
    if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        decode_png(bytes, max_rgba_bytes)
    } else if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        decode_jpeg(bytes, max_rgba_bytes)
    } else if bytes.len() >= 2 && &bytes[0..2] == b"BM" {
        decode_bmp(bytes, max_rgba_bytes)
    } else if bytes.len() >= 2 && bytes[0] == b'P' && (bytes[1] == b'5' || bytes[1] == b'6') {
        decode_pnm(bytes, max_rgba_bytes)
    } else {
        Err("unsupported image format (supported: PNG, JPEG, BMP, PPM/PGM)".to_owned())
    }
}

fn validate_dims(w: u32, h: u32, max_rgba_bytes: usize) -> Result<(), String> {
    if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM {
        return Err(format!("image dimensions {w}x{h} out of range 1..={MAX_IMAGE_DIM}"));
    }
    let px = (w as u64) * (h as u64);
    if px > MAX_IMAGE_PIXELS {
        return Err(format!("image has {px} pixels, exceeding {MAX_IMAGE_PIXELS} limit"));
    }
    let rgba_bytes = px.saturating_mul(4);
    if rgba_bytes > max_rgba_bytes as u64 {
        return Err(format!(
            "decoded image {w}x{h} ({rgba_bytes} bytes) exceeds remaining decoded-image budget ({max_rgba_bytes} bytes)"
        ));
    }
    Ok(())
}

// =================================================================================================
// 1. Qwen3-VL smart_resize & PIL-compatible Bicubic Resizer
// =================================================================================================

/// Exact match to HuggingFace `Qwen2VLImageProcessor` / `Qwen3VLProcessor` `smart_resize`.
pub fn qwen3_smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32), String> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(format!("invalid smart_resize dims {width}x{height} factor={factor}"));
    }
    let aspect = (height.max(width) as f64) / (height.min(width) as f64);
    if aspect > 200.0 {
        return Err(format!("image aspect ratio {aspect:.1} exceeds 200"));
    }
    let f = factor as f64;
    let h_f = height as f64;
    let w_f = width as f64;
    let py_round = |x: f64| -> f64 {
        // Match Python round-half-to-even for exact half-integers.
        let fl = x.floor();
        let diff = x - fl;
        if (diff - 0.5).abs() < 1e-12 {
            if (fl as i64) % 2 == 0 { fl } else { fl + 1.0 }
        } else {
            x.round()
        }
    };
    // Match `transformers` `smart_resize`: evaluate `h_bar * w_bar` BEFORE clamping to `>= factor`
    // so thin images (e.g. 16x2048 -> round(0.5)=0 -> h_bar=0) trigger the `min_pixels` scale-up.
    let mut h_bar = (py_round(h_f / f) as u64) * (factor as u64);
    let mut w_bar = (py_round(w_f / f) as u64) * (factor as u64);

    if h_bar * w_bar > max_pixels {
        let beta = ((h_f * w_f) / (max_pixels as f64)).sqrt();
        h_bar = ((h_f / beta / f).floor() as u64).max(1) * (factor as u64);
        w_bar = ((w_f / beta / f).floor() as u64).max(1) * (factor as u64);
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / (h_f * w_f)).sqrt();
        h_bar = ((h_f * beta / f).ceil() as u64).max(1) * (factor as u64);
        w_bar = ((w_f * beta / f).ceil() as u64).max(1) * (factor as u64);
    }
    h_bar = h_bar.max(factor as u64);
    w_bar = w_bar.max(factor as u64);
    Ok((h_bar as u32, w_bar as u32))
}

#[inline]
fn pil_cubic_weight(x: f64) -> f64 {
    // Keys cubic kernel with a = -0.5 (exact match to PIL.Image.Resampling.BICUBIC).
    let ax = x.abs();
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

#[inline]
fn pil_sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = x * std::f64::consts::PI;
        px.sin() / px
    }
}

#[inline]
fn pil_lanczos_weight(x: f64) -> f64 {
    // Truncated sinc with a = 3 (exact match to PIL.Image.Resampling.LANCZOS).
    if (-3.0..3.0).contains(&x) {
        pil_sinc(x) * pil_sinc(x / 3.0)
    } else {
        0.0
    }
}

struct AxisCoeffs {
    bounds: Vec<(usize, usize)>, // (start_src, count)
    weights: Vec<i64>,           // PIL 8bpc fixed-point coefficients
    ksize: usize,
    precision_bits: u32,
}

fn build_pil_axis(
    src_len: usize,
    dst_len: usize,
    support_radius: f64,
    weight_fn: fn(f64) -> f64,
) -> AxisCoeffs {
    let scale = (src_len as f64) / (dst_len as f64);
    let filter_scale = scale.max(1.0);
    let support = support_radius * filter_scale;
    let ksize = (support.ceil() as usize) * 2 + 1;

    let mut bounds = Vec::with_capacity(dst_len);
    let mut kk = vec![0.0f64; dst_len * ksize];
    let mut max_abs_sum = 0.0f64;
    for i in 0..dst_len {
        let center = (i as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(src_len as isize) as usize;
        let count = xmax.saturating_sub(xmin);
        bounds.push((xmin, count));
        let row = &mut kk[i * ksize..(i + 1) * ksize];
        let mut sum = 0.0f64;
        for k in 0..count {
            let x = (xmin + k) as f64 + 0.5 - center;
            let w = weight_fn(x / filter_scale);
            row[k] = w;
            sum += w;
        }
        let mut abs_sum = 0.0f64;
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for w in &mut row[..count] {
                *w *= inv;
                abs_sum += w.abs();
            }
        }
        if abs_sum > max_abs_sum {
            max_abs_sum = abs_sum;
        }
    }

    // Match PIL `normalize_coeffs_8bpc`: pick largest precision_bits <= 22 that avoids 32-bit
    // signed accumulator overflow for 8-bit pixel inputs, then quantize weights to fixed-point.
    let mut precision_bits = 22u32;
    while precision_bits > 0
        && max_abs_sum * 255.0 * ((1u64 << precision_bits) as f64)
            >= ((1u64 << 31) as f64) - ((1u64 << precision_bits) as f64)
    {
        precision_bits -= 1;
    }
    let q_scale = (1u64 << precision_bits) as f64;
    let mut weights = vec![0i64; dst_len * ksize];
    for (dst, &w) in weights.iter_mut().zip(kk.iter()) {
        *dst = if w >= 0.0 {
            (0.5 + w * q_scale).floor() as i64
        } else {
            (-0.5 + w * q_scale).ceil() as i64
        };
    }

    AxisCoeffs {
        bounds,
        weights,
        ksize,
        precision_bits,
    }
}

fn resize_rgb_pil(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    support_radius: f64,
    weight_fn: fn(f64) -> f64,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return rgb.to_vec();
    }
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    // Horizontal pass: [sh, sw, 3] -> [sh, dw, 3] (rounded & clipped to RGB8, matching PIL)
    let tmp = if sw == dw {
        rgb.to_vec()
    } else {
        let hx = build_pil_axis(sw, dw, support_radius, weight_fn);
        let init_x = if hx.precision_bits > 0 { 1i64 << (hx.precision_bits - 1) } else { 0 };
        let mut buf = vec![0u8; sh * dw * 3];
        for y in 0..sh {
            let srow = &rgb[y * sw * 3..(y + 1) * sw * 3];
            let drow = &mut buf[y * dw * 3..(y + 1) * dw * 3];
            for x in 0..dw {
                let (xmin, cnt) = hx.bounds[x];
                let wts = &hx.weights[x * hx.ksize..x * hx.ksize + cnt];
                let mut r = init_x;
                let mut g = init_x;
                let mut b = init_x;
                for k in 0..cnt {
                    let w = wts[k];
                    let p = (xmin + k) * 3;
                    r += (srow[p] as i64) * w;
                    g += (srow[p + 1] as i64) * w;
                    b += (srow[p + 2] as i64) * w;
                }
                let o = x * 3;
                drow[o] = (r >> hx.precision_bits).clamp(0, 255) as u8;
                drow[o + 1] = (g >> hx.precision_bits).clamp(0, 255) as u8;
                drow[o + 2] = (b >> hx.precision_bits).clamp(0, 255) as u8;
            }
        }
        buf
    };

    if sh == dh {
        return tmp;
    }

    // Vertical pass: [sh, dw, 3] -> [dh, dw, 3] (RGB8), row-major for cache locality.
    // Use 32-bit signed accumulators whenever the exact quantized weights provably stay within i32.
    let hy = build_pil_axis(sh, dh, support_radius, weight_fn);
    let init_y = if hy.precision_bits > 0 { 1i64 << (hy.precision_bits - 1) } else { 0 };
    let max_row_abs: i64 = (0..dh)
        .map(|y| {
            let (_, cnt) = hy.bounds[y];
            hy.weights[y * hy.ksize..y * hy.ksize + cnt]
                .iter()
                .map(|w| w.abs())
                .sum::<i64>()
        })
        .max()
        .unwrap_or(0);
    let fits_i32 = max_row_abs
        .checked_mul(255)
        .and_then(|v| v.checked_add(init_y))
        .is_some_and(|v| v <= i32::MAX as i64);

    let row_len = dw * 3;
    let mut out = vec![0u8; dh * row_len];
    if fits_i32 {
        let init_i32 = init_y as i32;
        let shift = hy.precision_bits;
        let mut acc = vec![0i32; row_len];
        for y in 0..dh {
            let (ymin, cnt) = hy.bounds[y];
            let wts = &hy.weights[y * hy.ksize..y * hy.ksize + cnt];
            acc.fill(init_i32);
            for k in 0..cnt {
                let w = wts[k] as i32;
                let srow = &tmp[(ymin + k) * row_len..(ymin + k + 1) * row_len];
                crate::zero_kernels::u8_madd_i32(srow, &mut acc, w);
            }
            let orow = &mut out[y * row_len..(y + 1) * row_len];
            crate::zero_kernels::i32_rshift_clamp_u8(&acc, orow, shift);
        }
    } else {
        let mut acc = vec![0i64; row_len];
        for y in 0..dh {
            let (ymin, cnt) = hy.bounds[y];
            let wts = &hy.weights[y * hy.ksize..y * hy.ksize + cnt];
            acc.fill(init_y);
            for k in 0..cnt {
                let w = wts[k];
                let srow = &tmp[(ymin + k) * row_len..(ymin + k + 1) * row_len];
                for (a, &s) in acc.iter_mut().zip(srow.iter()) {
                    *a += (s as i64) * w;
                }
            }
            let orow = &mut out[y * row_len..(y + 1) * row_len];
            for (o, &a) in orow.iter_mut().zip(acc.iter()) {
                *o = (a >> hy.precision_bits).clamp(0, 255) as u8;
            }
        }
    }
    out
}

/// Separable PIL-exact RGB8 bicubic resize (`a = -0.5` with downscale antialiasing, fixed-point
/// 8bpc coefficient rounding, and intermediate horizontal RGB8 clipping between passes).
pub fn resize_rgb_bicubic(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    resize_rgb_pil(rgb, src_w, src_h, dst_w, dst_h, 2.0, pil_cubic_weight)
}

/// Separable PIL-exact RGB8 Lanczos resize (`a = 3` truncated sinc with downscale antialiasing,
/// fixed-point 8bpc coefficient rounding, and intermediate horizontal RGB8 clipping between passes).
pub fn resize_rgb_lanczos(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    resize_rgb_pil(rgb, src_w, src_h, dst_w, dst_h, 3.0, pil_lanczos_weight)
}

// =================================================================================================
// 1c. Muse-Glimmer Vision Preprocessing (`smart_resize` + PIL Lanczos + `[T, C, ph, pw]` patchify)
// =================================================================================================

/// Default normalization mean for `MuseGlimmerImageProcessor` (`[0.5, 0.5, 0.5]`).
pub const MUSE_GLIMMER_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
/// Default normalization std for `MuseGlimmerImageProcessor` (`[0.5, 0.5, 0.5]`).
pub const MUSE_GLIMMER_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];

/// Preprocessed Muse-Glimmer image tensor + unmerged patch / merged token grid dimensions.
#[derive(Debug, Clone)]
pub struct MuseGlimmerPreprocessedImage {
    /// Resized pixel height (`grid_h * patch_size`).
    pub height: usize,
    /// Resized pixel width (`grid_w * patch_size`).
    pub width: usize,
    /// Unmerged patch grid height (`height / patch_size`).
    pub grid_h: usize,
    /// Unmerged patch grid width (`width / patch_size`).
    pub grid_w: usize,
    /// Merged vision token count (`(grid_h / merge_size) * (grid_w / merge_size)`).
    pub token_count: usize,
    /// Flat row-major patch tensor `[grid_h * grid_w, temporal_patch_size * 3 * patch_size * patch_size]`
    /// in `(temporal, channel, ph, pw)` layout, normalized by `(px * rescale_factor - mean) / std`.
    pub pixel_values_patches: Vec<f32>,
}

/// Compute the Muse-Glimmer dynamic patch grid closest to the input aspect ratio under `max_tokens`.
///
/// Matches HuggingFace `MuseGlimmerImageProcessor` `smart_resize` except aspect-ratio ties
/// deterministically prefer the larger token grid (matching `llama.cpp` instead of Python `set`
/// hash order). Returns `(resized_height, resized_width)` in pixels (`merged_h * factor`,
/// `merged_w * factor` where `factor = patch_size * merge_size`).
pub fn muse_glimmer_smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    max_tokens: u32,
) -> Result<(u32, u32), String> {
    if height == 0 || width == 0 || factor == 0 || max_tokens == 0 {
        return Err(format!(
            "invalid Muse-Glimmer smart_resize dims {width}x{height} factor={factor} max_tokens={max_tokens}"
        ));
    }
    let f = factor as f64;
    let max_t = max_tokens as f64;
    let mut ideal_h = (height as f64) / f;
    let mut ideal_w = (width as f64) / f;
    let ratio = if ideal_h > 0.0 { ideal_w / ideal_h } else { 1.0 };
    if ideal_h * ideal_w > max_t {
        ideal_h = (max_t / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }

    let mut cands: Vec<(u64, u64)> = Vec::with_capacity(4);
    let hs = [ideal_h.floor().max(0.0) as u64, ideal_h.ceil().max(0.0) as u64];
    let ws = [ideal_w.floor().max(0.0) as u64, ideal_w.ceil().max(0.0) as u64];
    for ph in hs {
        for pw in ws {
            if ph >= 1
                && pw >= 1
                && ph.saturating_mul(pw) <= max_tokens as u64
                && !cands.contains(&(ph, pw))
            {
                cands.push((ph, pw));
            }
        }
    }
    if cands.is_empty() {
        let py_round = |x: f64| -> u64 {
            let fl = x.floor();
            let diff = x - fl;
            let r = if (diff - 0.5).abs() < 1e-12 {
                if (fl as i64) % 2 == 0 { fl } else { fl + 1.0 }
            } else {
                x.round()
            };
            r.max(1.0) as u64
        };
        let mut ph = py_round(ideal_h);
        let mut pw = py_round(ideal_w);
        if ph.saturating_mul(pw) > max_tokens as u64 {
            if ph >= pw {
                ph = (max_tokens as u64 / pw.max(1)).max(1);
            } else {
                pw = (max_tokens as u64 / ph.max(1)).max(1);
            }
        }
        cands.push((ph, pw));
    }
    cands.sort_unstable();
    let target_ratio = (height as f64) / (width as f64);
    let mut best = cands[0];
    let mut best_err = ((best.0 as f64) / (best.1 as f64) - target_ratio).abs();
    for &(ph, pw) in &cands[1..] {
        let err = ((ph as f64) / (pw as f64) - target_ratio).abs();
        if err < best_err || (err == best_err && ph * pw > best.0 * best.1) {
            best = (ph, pw);
            best_err = err;
        }
    }
    let out_h = u32::try_from(best.0)
        .ok()
        .and_then(|v| v.checked_mul(factor))
        .ok_or_else(|| "Muse-Glimmer smart_resize height overflow".to_owned())?;
    let out_w = u32::try_from(best.1)
        .ok()
        .and_then(|v| v.checked_mul(factor))
        .ok_or_else(|| "Muse-Glimmer smart_resize width overflow".to_owned())?;
    Ok((out_h, out_w))
}

/// Preprocess a decoded image for Muse-Glimmer ViT-G/14:
/// RGBA -> white-composited RGB, `smart_resize` + PIL Lanczos resize, rescale/normalize, and
/// patchify into `[grid_h * grid_w, temporal_patch_size * 3 * patch_size * patch_size]` with
/// `(temporal, channel, ph, pw)` flat patch layout.
#[allow(clippy::too_many_arguments)]
pub fn preprocess_muse_glimmer_image(
    img: &DecodedImage,
    patch_size: u32,
    merge_size: u32,
    temporal_patch_size: u32,
    max_image_tokens: u32,
    rescale_factor: f32,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<MuseGlimmerPreprocessedImage, String> {
    if patch_size == 0 || merge_size == 0 || temporal_patch_size == 0 {
        return Err(format!(
            "invalid Muse-Glimmer patch params patch={patch_size} merge={merge_size} temporal={temporal_patch_size}"
        ));
    }
    if std.iter().any(|&s| !s.is_finite() || s == 0.0)
        || mean.iter().any(|&m| !m.is_finite())
        || !rescale_factor.is_finite()
    {
        return Err("invalid Muse-Glimmer normalization parameters".to_owned());
    }
    let factor = patch_size
        .checked_mul(merge_size)
        .ok_or_else(|| "patch_size * merge_size overflow".to_owned())?;
    let (dst_h_u32, dst_w_u32) =
        muse_glimmer_smart_resize(img.height(), img.width(), factor, max_image_tokens)?;
    let rgb = img.to_rgb_on_white();
    let resized = resize_rgb_lanczos(&rgb, img.width(), img.height(), dst_w_u32, dst_h_u32);

    let dst_h = dst_h_u32 as usize;
    let dst_w = dst_w_u32 as usize;
    let ps = patch_size as usize;
    let ms = merge_size as usize;
    let tp = temporal_patch_size as usize;
    let grid_h = dst_h / ps;
    let grid_w = dst_w / ps;
    let n_patches = grid_h * grid_w;
    let token_count = (grid_h / ms) * (grid_w / ms);
    let single_frame_dim = 3 * ps * ps;
    let patch_dim = tp * single_frame_dim;

    let inv_std = [1.0f32 / std[0], 1.0f32 / std[1], 1.0f32 / std[2]];
    let mut patches = vec![0.0f32; n_patches * patch_dim];
    let plane_len = ps * ps;
    for gh in 0..grid_h {
        let y0 = gh * ps;
        for gw in 0..grid_w {
            let x0 = gw * ps;
            let row_base = (gh * grid_w + gw) * patch_dim;
            // Fill temporal slice 0 in `[channel, py, px]` order via ZeroLang SIMD, then replicate across `1..tp`.
            let (ch0, rest) = patches[row_base..row_base + single_frame_dim].split_at_mut(plane_len);
            let (ch1, ch2) = rest.split_at_mut(plane_len);
            for py in 0..ps {
                let src_row = (y0 + py) * dst_w + x0;
                let dst_row = py * ps;
                crate::zero_kernels::rgb_u8_to_norm_chw_f32(
                    &resized[src_row * 3..(src_row + ps) * 3],
                    &mut ch0[dst_row..dst_row + ps],
                    &mut ch1[dst_row..dst_row + ps],
                    &mut ch2[dst_row..dst_row + ps],
                    rescale_factor,
                    mean,
                    inv_std,
                );
            }
            for t in 1..tp {
                let src_start = row_base;
                let dst_start = row_base + t * single_frame_dim;
                patches.copy_within(src_start..src_start + single_frame_dim, dst_start);
            }
        }
    }

    Ok(MuseGlimmerPreprocessedImage {
        height: dst_h,
        width: dst_w,
        grid_h,
        grid_w,
        token_count,
        pixel_values_patches: patches,
    })
}

// =================================================================================================
// 1b. Pixtral / Mistral 5 Vision Preprocessing (`cv2.INTER_AREA` + CLIP normalization)
// =================================================================================================

/// CLIP mean used by Mistral 5 / Pixtral (`mistral_common.tokens.tokenizers.image.DATASET_MEAN`).
pub const PIXTRAL_DATASET_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
/// CLIP std used by Mistral 5 / Pixtral (`mistral_common.tokens.tokenizers.image.DATASET_STD`).
pub const PIXTRAL_DATASET_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Preprocessed Pixtral / Mistral 5 image tensor + token grid dimensions.
#[derive(Debug, Clone)]
pub struct PixtralPreprocessedImage {
    /// Width in merged vision tokens (`new_width / (patch_size * spatial_merge_size)`).
    pub width_tokens: usize,
    /// Height in merged vision tokens (`new_height / (patch_size * spatial_merge_size)`).
    pub height_tokens: usize,
    /// Resized pixel width (`width_tokens * patch_size * spatial_merge_size`).
    pub width: usize,
    /// Resized pixel height (`height_tokens * patch_size * spatial_merge_size`).
    pub height: usize,
    /// Normalized `CHW` float32 pixel buffer (`3 * height * width`).
    pub pixel_values_chw: Vec<f32>,
}

/// Compute Pixtral `(width_tokens, height_tokens)` matching `mistral_common.ImageEncoder._image_to_num_tokens`.
pub fn pixtral_image_to_num_tokens(
    width: u32,
    height: u32,
    patch_size: u32,
    spatial_merge_size: u32,
    max_image_size: u32,
) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 || patch_size == 0 || spatial_merge_size == 0 || max_image_size == 0
    {
        return Err(format!(
            "invalid Pixtral image config {width}x{height} patch={patch_size} merge={spatial_merge_size} max={max_image_size}"
        ));
    }
    let py_round = |x: f64| -> u64 {
        let fl = x.floor();
        let diff = x - fl;
        let r = if (diff - 0.5).abs() < 1e-12 {
            if (fl as i64) % 2 == 0 { fl } else { fl + 1.0 }
        } else {
            x.round()
        };
        r.max(1.0) as u64
    };
    let ratio = (height as f64 / max_image_size as f64).max(width as f64 / max_image_size as f64);
    let (w, h) = if ratio > 1.0 {
        (
            py_round(width as f64 / ratio),
            py_round(height as f64 / ratio),
        )
    } else {
        (width as u64, height as u64)
    };
    let step = (patch_size as u64) * (spatial_merge_size as u64);
    let width_tokens = ((w - 1) / step + 1) as usize;
    let height_tokens = ((h - 1) / step + 1) as usize;
    Ok((width_tokens, height_tokens))
}

/// Build the Mistral 5 / Pixtral token sequence for one image:
/// `([IMG] * width_tokens + [IMG_BREAK]) * height_tokens` with the final token replaced by `[IMG_END]`.
pub fn pixtral_image_tokens(
    width_tokens: usize,
    height_tokens: usize,
    img_id: u32,
    img_break_id: u32,
    img_end_id: u32,
) -> Vec<u32> {
    if width_tokens == 0 || height_tokens == 0 {
        return Vec::new();
    }
    let total = (width_tokens + 1) * height_tokens;
    let mut out = Vec::with_capacity(total);
    for _ in 0..height_tokens {
        for _ in 0..width_tokens {
            out.push(img_id);
        }
        out.push(img_break_id);
    }
    if let Some(last) = out.last_mut() {
        *last = img_end_id;
    }
    out
}

/// Separable `cv2.INTER_AREA`-equivalent float32 RGB resizer (`[src_h, src_w, 3]` -> `[dst_h, dst_w, 3]`).
///
/// Matches OpenCV `resizeArea` dispatch: uses exact box-area averaging when BOTH axes shrink or
/// stay equal (`dst_w <= src_w && dst_h <= src_h`), and switches BOTH axes to OpenCV's 2-tap
/// linear area formula (`scale = 1.0 / (dst / src)`) whenever either axis enlarges.
pub fn resize_rgb_area_f32(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return rgb.iter().map(|&b| b as f32).collect();
    }

    let use_box = dst_w <= src_w && dst_h <= src_h;

    // Horizontal pass: [src_h, src_w, 3] u8 -> [src_h, dst_w, 3] f32 (precomputed taps, row-major).
    let row_stride = dst_w * 3;
    let mut tmp = vec![0.0f32; src_h * row_stride];
    if use_box {
        let scale_x = src_w as f64 / dst_w as f64;
        let mut h_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(dst_w);
        let mut h_weights: Vec<f64> = Vec::with_capacity(dst_w * 4);
        for dx in 0..dst_w {
            let x0 = dx as f64 * scale_x;
            let x1 = (dx + 1) as f64 * scale_x;
            let s0 = (x0.floor() as usize).min(src_w - 1);
            let s1 = (x1.ceil() as usize).min(src_w);
            let inv_area = 1.0 / (x1 - x0);
            let w_off = h_weights.len();
            let mut first_sx = s0;
            let mut started = false;
            for sx in s0..s1 {
                let lo = x0.max(sx as f64);
                let hi = x1.min((sx + 1) as f64);
                let w = (hi - lo) * inv_area;
                if w > 0.0 {
                    if !started {
                        first_sx = sx;
                        started = true;
                    }
                    h_weights.push(w);
                }
            }
            h_spans.push((first_sx, w_off, h_weights.len() - w_off));
        }
        for y in 0..src_h {
            let srow = &rgb[y * src_w * 3..(y + 1) * src_w * 3];
            let drow = &mut tmp[y * row_stride..(y + 1) * row_stride];
            for (dx, &(first_sx, w_off, w_cnt)) in h_spans.iter().enumerate() {
                let mut acc0 = 0.0f64;
                let mut acc1 = 0.0f64;
                let mut acc2 = 0.0f64;
                let wts = &h_weights[w_off..w_off + w_cnt];
                for (k, &w) in wts.iter().enumerate() {
                    let p = (first_sx + k) * 3;
                    acc0 += srow[p] as f64 * w;
                    acc1 += srow[p + 1] as f64 * w;
                    acc2 += srow[p + 2] as f64 * w;
                }
                let o = dx * 3;
                drow[o] = acc0 as f32;
                drow[o + 1] = acc1 as f32;
                drow[o + 2] = acc2 as f32;
            }
        }
    } else {
        let inv_scale_x = dst_w as f64 / src_w as f64;
        let scale_x = 1.0 / inv_scale_x;
        let mut h_taps: Vec<(usize, usize, f32, f32)> = Vec::with_capacity(dst_w);
        for dx in 0..dst_w {
            let mut sx = (dx as f64 * scale_x).floor() as isize;
            let mut fx = ((dx as f64 + 1.0) - (sx as f64 + 1.0) * inv_scale_x) as f32;
            fx = if fx <= 0.0 { 0.0 } else { fx - fx.floor() };
            if sx < 0 {
                sx = 0;
                fx = 0.0;
            } else if sx >= (src_w as isize) - 1 {
                sx = (src_w as isize) - 1;
                fx = 0.0;
            }
            let sx0 = sx as usize;
            let sx1 = (sx0 + 1).min(src_w - 1);
            h_taps.push((sx0 * 3, sx1 * 3, 1.0f32 - fx, fx));
        }
        for y in 0..src_h {
            let srow = &rgb[y * src_w * 3..(y + 1) * src_w * 3];
            let drow = &mut tmp[y * row_stride..(y + 1) * row_stride];
            for (dx, &(p0, p1, w0, w1)) in h_taps.iter().enumerate() {
                let o = dx * 3;
                drow[o] = srow[p0] as f32 * w0 + srow[p1] as f32 * w1;
                drow[o + 1] = srow[p0 + 1] as f32 * w0 + srow[p1 + 1] as f32 * w1;
                drow[o + 2] = srow[p0 + 2] as f32 * w0 + srow[p1 + 2] as f32 * w1;
            }
        }
    }

    // Vertical pass: [src_h, dst_w, 3] f32 -> [dst_h, dst_w, 3] f32 (row-major auto-vectorized SSE2).
    let mut out = vec![0.0f32; dst_h * row_stride];
    if use_box {
        let scale_y = src_h as f64 / dst_h as f64;
        for dy in 0..dst_h {
            let y0 = dy as f64 * scale_y;
            let y1 = (dy + 1) as f64 * scale_y;
            let s0 = (y0.floor() as usize).min(src_h - 1);
            let s1 = (y1.ceil() as usize).min(src_h);
            let inv_area = 1.0 / (y1 - y0);
            let orow = &mut out[dy * row_stride..(dy + 1) * row_stride];
            for sy in s0..s1 {
                let lo = y0.max(sy as f64);
                let hi = y1.min((sy + 1) as f64);
                let w = ((hi - lo) * inv_area) as f32;
                if w > 0.0 {
                    let srow = &tmp[sy * row_stride..(sy + 1) * row_stride];
                    for (d, &s) in orow.iter_mut().zip(srow.iter()) {
                        *d += s * w;
                    }
                }
            }
        }
    } else {
        let inv_scale_y = dst_h as f64 / src_h as f64;
        let scale_y = 1.0 / inv_scale_y;
        for dy in 0..dst_h {
            let mut sy = (dy as f64 * scale_y).floor() as isize;
            let mut fy = ((dy as f64 + 1.0) - (sy as f64 + 1.0) * inv_scale_y) as f32;
            fy = if fy <= 0.0 { 0.0 } else { fy - fy.floor() };
            if sy < 0 {
                sy = 0;
                fy = 0.0;
            } else if sy >= (src_h as isize) - 1 {
                sy = (src_h as isize) - 1;
                fy = 0.0;
            }
            let sy0 = sy as usize;
            let sy1 = (sy0 + 1).min(src_h - 1);
            let w0 = 1.0f32 - fy;
            let w1 = fy;
            let orow = &mut out[dy * row_stride..(dy + 1) * row_stride];
            let srow0 = &tmp[sy0 * row_stride..(sy0 + 1) * row_stride];
            let srow1 = &tmp[sy1 * row_stride..(sy1 + 1) * row_stride];
            for ((d, &s0), &s1) in orow.iter_mut().zip(srow0.iter()).zip(srow1.iter()) {
                *d = s0 * w0 + s1 * w1;
            }
        }
    }
    out
}

/// Preprocess a decoded image for the Mistral 5 / Pixtral vision encoder:
/// RGBA -> white-composited RGB, resize via `INTER_AREA` to multiples of `patch_size * spatial_merge_size`,
/// normalize with CLIP mean/std, and transpose to `CHW` float32.
pub fn preprocess_pixtral_image(
    img: &DecodedImage,
    patch_size: u32,
    spatial_merge_size: u32,
    max_image_size: u32,
) -> Result<PixtralPreprocessedImage, String> {
    let (width_tokens, height_tokens) = pixtral_image_to_num_tokens(
        img.width(),
        img.height(),
        patch_size,
        spatial_merge_size,
        max_image_size,
    )?;
    let step = (patch_size as usize) * (spatial_merge_size as usize);
    let dst_w = width_tokens * step;
    let dst_h = height_tokens * step;

    let rgb = img.to_rgb_on_white();
    let hw = dst_h * dst_w;
    let mut chw = vec![0.0f32; 3 * hw];
    let inv255 = 1.0f32 / 255.0f32;
    let (dst_r, rest) = chw.split_at_mut(hw);
    let (dst_g, dst_b) = rest.split_at_mut(hw);
    if img.width() as usize == dst_w && img.height() as usize == dst_h {
        // Direct zero-alloc u8 -> CHW f32 division (bit-exact with `(px as f32 * inv255 - mean) / std`).
        for (i, px) in rgb.chunks_exact(3).enumerate() {
            dst_r[i] = (px[0] as f32 * inv255 - PIXTRAL_DATASET_MEAN[0]) / PIXTRAL_DATASET_STD[0];
            dst_g[i] = (px[1] as f32 * inv255 - PIXTRAL_DATASET_MEAN[1]) / PIXTRAL_DATASET_STD[1];
            dst_b[i] = (px[2] as f32 * inv255 - PIXTRAL_DATASET_MEAN[2]) / PIXTRAL_DATASET_STD[2];
        }
    } else {
        let resized_hwc =
            resize_rgb_area_f32(&rgb, img.width() as usize, img.height() as usize, dst_w, dst_h);
        crate::zero_kernels::hwc_f32_to_norm_chw(
            &resized_hwc,
            dst_r,
            dst_g,
            dst_b,
            inv255,
            PIXTRAL_DATASET_MEAN,
            PIXTRAL_DATASET_STD,
        );
    }
    Ok(PixtralPreprocessedImage {
        width_tokens,
        height_tokens,
        width: dst_w,
        height: dst_h,
        pixel_values_chw: chw,
    })
}

// =================================================================================================
// 1d. DeepSeek-V4.1 Vision Preprocessing (`plan_image_grid` + PIL `ImageOps.pad` + BF16 patchify)
// =================================================================================================

/// Token-type sentinel for ordinary text positions in DeepSeek-V4.1 multimodal sequences.
pub const DEEPSEEK_V41_TOKEN_TEXT: i8 = -1;
/// Token-type tag emitted at the start of every DeepSeek-V4.1 image span.
pub const DEEPSEEK_V41_TOKEN_IMAGE_START: u8 = 0;
/// Token-type tag emitted for each aligner vision token slot in reading order.
pub const DEEPSEEK_V41_TOKEN_IMAGE: u8 = 1;
/// Token-type tag emitted at the end of each row of aligner vision tokens.
pub const DEEPSEEK_V41_TOKEN_IMAGE_NEW_LINE: u8 = 2;
/// Token-type tag emitted at the end of every DeepSeek-V4.1 image span.
pub const DEEPSEEK_V41_TOKEN_IMAGE_END: u8 = 3;

/// DeepSeek-V4.1 vision preprocessing configuration matching upstream `config.json` `vision_config`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeepseekV41ImageConfig {
    pub patch_size: u32,
    pub downsample_ratio: u32,
    pub max_n_token: u32,
    pub min_pixels: u64,
    pub max_wh_ratio: Option<f64>,
}

impl Default for DeepseekV41ImageConfig {
    fn default() -> Self {
        Self {
            patch_size: 14,
            downsample_ratio: 3,
            max_n_token: 1024,
            min_pixels: 295_936,
            max_wh_ratio: None,
        }
    }
}

/// Planned DeepSeek-V4.1 ViT patch grid and aligner LLM token grid dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepseekV41ImagePlan {
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub best_height: u32,
    pub best_width: u32,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub token_count: usize,
}

/// Preprocessed DeepSeek-V4.1 image patches (BF16 bits) and per-position token type tags.
#[derive(Debug, Clone)]
pub struct DeepseekV41PreprocessedImage {
    pub plan: DeepseekV41ImagePlan,
    /// Tightly packed `[n_vit_h * n_vit_w, 3, patch_size, patch_size]` BF16 (`u16` bits), matching
    /// `x.reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)`
    /// after `((rgb_f32 / 255.0) - 0.5) / 0.5` rounded to IEEE BF16 round-to-nearest-even.
    pub patches_bf16: Vec<u16>,
    /// `[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]`.
    pub token_types: Vec<u8>,
}

/// Build the DeepSeek-V4.1 token-type sequence for an `n_llm_h x n_llm_w` aligner token grid.
pub fn deepseek_v41_image_token_types(n_llm_h: usize, n_llm_w: usize) -> Vec<u8> {
    let total = n_llm_h
        .checked_mul(n_llm_w.checked_add(1).expect("token_types width overflow"))
        .and_then(|n| n.checked_add(2))
        .expect("token_types length overflow");
    let mut types = Vec::with_capacity(total);
    types.push(DEEPSEEK_V41_TOKEN_IMAGE_START);
    for _ in 0..n_llm_h {
        types.resize(types.len() + n_llm_w, DEEPSEEK_V41_TOKEN_IMAGE);
        types.push(DEEPSEEK_V41_TOKEN_IMAGE_NEW_LINE);
    }
    types.push(DEEPSEEK_V41_TOKEN_IMAGE_END);
    types
}

/// Exact match to DeepSeek-V4.1 `image_processor.py`: `plan_image_grid`, `safe_resize`,
/// `solve_resize_ratio`, `llm_grid`, and `num_image_tokens`.
pub fn plan_deepseek_v41_image_grid(
    width: u32,
    height: u32,
    config: &DeepseekV41ImageConfig,
) -> Result<DeepseekV41ImagePlan, String> {
    if width == 0 || height == 0 {
        return Err(format!("invalid DeepSeek-V4.1 image dimensions {width}x{height}"));
    }
    if config.patch_size == 0 || config.downsample_ratio == 0 {
        return Err(format!(
            "invalid DeepSeek-V4.1 vision grid params patch_size={} downsample_ratio={}",
            config.patch_size, config.downsample_ratio
        ));
    }
    if config.max_n_token < 4 {
        return Err(format!(
            "invalid DeepSeek-V4.1 max_n_token {} (must be >= 4 for a 1x1 token grid)",
            config.max_n_token
        ));
    }
    if let Some(max_wh_ratio) = config.max_wh_ratio {
        if !max_wh_ratio.is_finite() || max_wh_ratio <= 0.0 {
            return Err(format!(
                "invalid DeepSeek-V4.1 max_wh_ratio {max_wh_ratio} (must be finite and > 0)"
            ));
        }
    }

    let p_u64 = config.patch_size as u64;
    let d_u64 = config.downsample_ratio as u64;
    let cell = p_u64
        .checked_mul(d_u64)
        .ok_or_else(|| "DeepSeek-V4.1 cell size (patch_size * downsample_ratio) overflow".to_owned())?;

    let mut w = width as f64;
    let mut h = height as f64;
    let mut capped = false;
    if let Some(max_wh_ratio) = config.max_wh_ratio {
        let max_w = h * max_wh_ratio;
        if w > max_w {
            w = max_w;
            capped = true;
        }
    }
    let min_px_f = config.min_pixels as f64;
    if capped {
        let area = w * h;
        if area > 0.0 && area < min_px_f {
            let ratio = (min_px_f / area).sqrt();
            if !ratio.is_finite() {
                return Err("DeepSeek-V4.1 min_pixels scale ratio is not finite".to_owned());
            }
            w = (w * ratio).trunc();
            h = (h * ratio).trunc();
        }
    } else {
        let area_u64 = (width as u64) * (height as u64);
        if area_u64 > 0 && area_u64 < config.min_pixels {
            let ratio = (min_px_f / (area_u64 as f64)).sqrt();
            w = (w * ratio).trunc();
            h = (h * ratio).trunc();
        }
    }

    let p_f = config.patch_size as f64;
    let bw_tiles = (w / p_f).ceil();
    let bh_tiles = (h / p_f).ceil();
    if !bw_tiles.is_finite() || !bh_tiles.is_finite() || bw_tiles < 0.0 || bh_tiles < 0.0 {
        return Err("DeepSeek-V4.1 planned grid size is not finite".to_owned());
    }
    let mut best_width = (bw_tiles as u64)
        .checked_mul(p_u64)
        .ok_or_else(|| "DeepSeek-V4.1 best_width overflow".to_owned())?;
    let mut best_height = (bh_tiles as u64)
        .checked_mul(p_u64)
        .ok_or_else(|| "DeepSeek-V4.1 best_height overflow".to_owned())?;

    let llm_grid = |bh: u64, bw: u64| -> (u64, u64) {
        ((bh / p_u64).div_ceil(d_u64), (bw / p_u64).div_ceil(d_u64))
    };
    let num_tokens = |lh: u64, lw: u64| -> Option<u64> {
        lh.checked_mul(lw.checked_add(1)?)?.checked_add(2)
    };

    let max_n = config.max_n_token as u64;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_height, best_width);
    if num_tokens(n_llm_h, n_llm_w).is_none_or(|t| t > max_n) {
        let r = h / w;
        let max_w_float = (((max_n - 2) as f64) / r + 0.25).sqrt() - 0.5;
        let max_h_float = max_w_float * r;
        let (sh, sw) = if max_w_float < 1.0 {
            let lh = (max_n - 2) / 2;
            (
                lh.checked_mul(cell)
                    .ok_or_else(|| "DeepSeek-V4.1 collapsed height overflow".to_owned())?,
                cell,
            )
        } else if max_h_float < 1.0 {
            let lw = max_n - 3;
            (
                cell,
                lw.checked_mul(cell)
                    .ok_or_else(|| "DeepSeek-V4.1 collapsed width overflow".to_owned())?,
            )
        } else {
            let cell_f = cell as f64;
            let beta = (max_w_float.floor() * cell_f / w).min(max_h_float.floor() * cell_f / h);
            let bh = (h * beta / p_f).floor();
            let bw = (w * beta / p_f).floor();
            if !bh.is_finite() || !bw.is_finite() || bh < 0.0 || bw < 0.0 {
                return Err("DeepSeek-V4.1 safe_resize produced invalid dimensions".to_owned());
            }
            (
                (bh as u64)
                    .checked_mul(p_u64)
                    .ok_or_else(|| "DeepSeek-V4.1 resized height overflow".to_owned())?,
                (bw as u64)
                    .checked_mul(p_u64)
                    .ok_or_else(|| "DeepSeek-V4.1 resized width overflow".to_owned())?,
            )
        };
        best_height = sh;
        best_width = sw;
        (n_llm_h, n_llm_w) = llm_grid(best_height, best_width);
    }

    if best_width < p_u64 || best_height < p_u64 {
        return Err(format!(
            "DeepSeek-V4.1 planned size {best_width}x{best_height} is smaller than patch_size {}",
            config.patch_size
        ));
    }
    let token_count_u64 = num_tokens(n_llm_h, n_llm_w)
        .ok_or_else(|| "DeepSeek-V4.1 token_count overflow".to_owned())?;
    if token_count_u64 > max_n {
        return Err(format!(
            "DeepSeek-V4.1 planned token_count {token_count_u64} exceeds max_n_token {}",
            config.max_n_token
        ));
    }

    let best_height = u32::try_from(best_height)
        .map_err(|_| format!("DeepSeek-V4.1 best_height {best_height} exceeds u32::MAX"))?;
    let best_width = u32::try_from(best_width)
        .map_err(|_| format!("DeepSeek-V4.1 best_width {best_width} exceeds u32::MAX"))?;
    let n_llm_h = usize::try_from(n_llm_h)
        .map_err(|_| format!("DeepSeek-V4.1 n_llm_h {n_llm_h} exceeds usize::MAX"))?;
    let n_llm_w = usize::try_from(n_llm_w)
        .map_err(|_| format!("DeepSeek-V4.1 n_llm_w {n_llm_w} exceeds usize::MAX"))?;
    let token_count = usize::try_from(token_count_u64)
        .map_err(|_| format!("DeepSeek-V4.1 token_count {token_count_u64} exceeds usize::MAX"))?;
    let n_vit_h = (best_height / config.patch_size) as usize;
    let n_vit_w = (best_width / config.patch_size) as usize;
    Ok(DeepseekV41ImagePlan {
        n_llm_h,
        n_llm_w,
        best_height,
        best_width,
        n_vit_h,
        n_vit_w,
        token_count,
    })
}

/// Exact match to `PIL.ImageOps.pad(image, (dst_w, dst_h), method=Resampling.BICUBIC, color=color, centering=(0.5, 0.5))`.
fn pad_rgb_bicubic(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    color: [u8; 3],
) -> Vec<u8> {
    let im_ratio = (src_w as f64) / (src_h as f64);
    let dest_ratio = (dst_w as f64) / (dst_h as f64);
    let mut fit_w = dst_w;
    let mut fit_h = dst_h;
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            let new_h = ((src_h as f64) / (src_w as f64) * (dst_w as f64)).round_ties_even() as u32;
            if new_h != dst_h {
                fit_h = new_h;
            }
        } else {
            let new_w = ((src_w as f64) / (src_h as f64) * (dst_h as f64)).round_ties_even() as u32;
            if new_w != dst_w {
                fit_w = new_w;
            }
        }
    }
    if fit_w == dst_w && fit_h == dst_h {
        return resize_rgb_bicubic(rgb, src_w, src_h, dst_w, dst_h);
    }
    let out_w = dst_w as usize;
    let out_h = dst_h as usize;
    let mut out = vec![0u8; out_w * out_h * 3];
    for px in out.chunks_exact_mut(3) {
        px.copy_from_slice(&color);
    }
    if fit_w == 0 || fit_h == 0 {
        return out;
    }
    let resized = resize_rgb_bicubic(rgb, src_w, src_h, fit_w, fit_h);
    let rw = fit_w as usize;
    let rh = fit_h as usize;
    let (off_x, off_y) = if fit_w != dst_w {
        ((((dst_w - fit_w) as f64) * 0.5).round_ties_even() as usize, 0usize)
    } else {
        (0usize, (((dst_h - fit_h) as f64) * 0.5).round_ties_even() as usize)
    };
    let row_bytes = rw * 3;
    for y in 0..rh {
        let src_start = y * row_bytes;
        let dst_start = ((off_y + y) * out_w + off_x) * 3;
        out[dst_start..dst_start + row_bytes]
            .copy_from_slice(&resized[src_start..src_start + row_bytes]);
    }
    out
}

/// Preprocess a decoded image for the DeepSeek-V4.1 vision tower:
/// drop alpha (`PIL.Image.convert("RGB")`), plan the ViT/LLM grid, bicubic-resize directly when
/// `max_wh_ratio` is set and `width >= max_wh_ratio * height` else `ImageOps.pad(..., (127, 127, 127))`,
/// normalize with `((rgb / 255.0) - 0.5) / 0.5` to BF16 RNE, and pack `[n_vit_h * n_vit_w, 3, p, p]`.
pub fn preprocess_deepseek_v41_image(
    img: &DecodedImage,
    config: &DeepseekV41ImageConfig,
) -> Result<DeepseekV41PreprocessedImage, String> {
    let plan = plan_deepseek_v41_image_grid(img.width(), img.height(), config)?;
    let out_w = plan.best_width as usize;
    let out_h = plan.best_height as usize;
    let patch_elems = out_w
        .checked_mul(out_h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "DeepSeek-V4.1 patch buffer size overflow".to_owned())?;

    let rgb = img.to_rgb();
    // Matches `load_image` line 120: non-strict `>=` (whereas `plan_image_grid` uses strict `>`).
    let direct_resize = config
        .max_wh_ratio
        .is_some_and(|r| (img.width() as f64) >= r * (img.height() as f64));
    let canvas = if direct_resize {
        resize_rgb_bicubic(&rgb, img.width(), img.height(), plan.best_width, plan.best_height)
    } else {
        pad_rgb_bicubic(
            &rgb,
            img.width(),
            img.height(),
            plan.best_width,
            plan.best_height,
            [127, 127, 127],
        )
    };
    debug_assert_eq!(canvas.len(), patch_elems);

    let mut norm_f32 = [0.0f32; 256];
    for (v, dst) in norm_f32.iter_mut().enumerate() {
        *dst = ((v as f32) / 255.0 - 0.5) / 0.5;
    }
    let mut bf16_lut = [0u16; 256];
    crate::zero_kernels::f32_to_bf16_rne(&norm_f32, &mut bf16_lut);

    let p = config.patch_size as usize;
    let plane_len = p * p;
    let patch_stride = 3 * plane_len;
    let mut patches_bf16 = vec![0u16; patch_elems];
    for vh in 0..plan.n_vit_h {
        let y0 = vh * p;
        for vw in 0..plan.n_vit_w {
            let x0 = vw * p;
            let base = (vh * plan.n_vit_w + vw) * patch_stride;
            let (ch_r, rest) = patches_bf16[base..base + patch_stride].split_at_mut(plane_len);
            let (ch_g, ch_b) = rest.split_at_mut(plane_len);
            for py in 0..p {
                let src_row = (y0 + py) * out_w + x0;
                let dst_row = py * p;
                for px in 0..p {
                    let s = (src_row + px) * 3;
                    let d = dst_row + px;
                    ch_r[d] = bf16_lut[canvas[s] as usize];
                    ch_g[d] = bf16_lut[canvas[s + 1] as usize];
                    ch_b[d] = bf16_lut[canvas[s + 2] as usize];
                }
            }
        }
    }

    let token_types = deepseek_v41_image_token_types(plan.n_llm_h, plan.n_llm_w);
    Ok(DeepseekV41PreprocessedImage {
        plan,
        patches_bf16,
        token_types,
    })
}

// =================================================================================================
// 2. Clean-Room FIPS 180-4 SHA-256 (for collision-free multimodal prefix cache keys)
// =================================================================================================

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let vals = [a, b, c, d, e, f, g, h];
        for i in 0..8 {
            self.h[i] = self.h[i].wrapping_add(vals[i]);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..(i + 1) * 4].copy_from_slice(&self.h[i].to_be_bytes());
        }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

// =================================================================================================
// 3. Clean-Room PNG Decoder (RFC 1950 zlib + RFC 1951 DEFLATE + PNG chunks/filters/Adam7)
// =================================================================================================

struct DeflateReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> DeflateReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, need: u32) -> Result<(), String> {
        while self.bit_cnt < need {
            if self.pos >= self.data.len() {
                return Err("unexpected EOF in deflate stream".to_owned());
            }
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n)?;
        let v = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(v)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt & 7;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn read_u16_le_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_bytes_aligned(&mut self, len: usize, out: &mut Vec<u8>, max_out: usize) -> Result<(), String> {
        self.align_byte();
        if out.len().saturating_add(len) > max_out {
            return Err("deflate stream exceeds expected image buffer size".to_owned());
        }
        let mut rem = len;
        while rem > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            rem -= 1;
        }
        if self.pos + rem > self.data.len() {
            return Err("unexpected EOF in stored deflate block".to_owned());
        }
        out.extend_from_slice(&self.data[self.pos..self.pos + rem]);
        self.pos += rem;
        Ok(())
    }
}

struct InflateHuff {
    max_bits: u32,
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl InflateHuff {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u32;
        for &len in lengths {
            if len > 15 {
                return Err("deflate code length > 15".to_owned());
            }
            if len > 0 {
                counts[len as usize] += 1;
                max_bits = max_bits.max(len as u32);
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..=15 {
            offsets[bits] = total;
            total += counts[bits] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize];
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self {
            max_bits,
            counts,
            symbols,
        })
    }

    #[inline]
    fn decode(&self, r: &mut DeflateReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=self.max_bits as usize {
            code |= r.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid deflate Huffman code".to_owned())
    }
}

fn inflate_zlib(zlib: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if zlib.len() < 6 {
        return Err("zlib stream too short".to_owned());
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0F) != 8 {
        return Err(format!("unsupported zlib compression method {}", cmf & 0x0F));
    }
    if ((cmf as u16) * 256 + (flg as u16)) % 31 != 0 {
        return Err("invalid zlib header checksum".to_owned());
    }
    if (flg & 0x20) != 0 {
        return Err("zlib preset dictionary (FDICT) is not supported in PNG".to_owned());
    }

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut r = DeflateReader::new(&zlib[2..]);
    let mut out = Vec::with_capacity(max_out.min(1024 * 1024));

    let fixed_lit = {
        let mut l = [0u8; 288];
        l[0..144].fill(8);
        l[144..256].fill(9);
        l[256..280].fill(7);
        l[280..288].fill(8);
        InflateHuff::build(&l)?
    };
    let fixed_dist = InflateHuff::build(&[5u8; 32])?;

    loop {
        let bfinal = r.read_bits(1)?;
        let btype = r.read_bits(2)?;
        match btype {
            0 => {
                let len = r.read_u16_le_aligned()?;
                let nlen = r.read_u16_le_aligned()?;
                if len != !nlen {
                    return Err("corrupt stored deflate block length".to_owned());
                }
                r.read_bytes_aligned(len as usize, &mut out, max_out)?;
            }
            1 | 2 => {
                let (dyn_lit, dyn_dist);
                let (lit_huff, dist_huff) = if btype == 1 {
                    (&fixed_lit, &fixed_dist)
                } else {
                    let hlit = r.read_bits(5)? as usize + 257;
                    let hdist = r.read_bits(5)? as usize + 1;
                    let hclen = r.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = r.read_bits(3)? as u8;
                    }
                    let cl_huff = InflateHuff::build(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut all_lens = Vec::with_capacity(total);
                    while all_lens.len() < total {
                        let sym = cl_huff.decode(&mut r)?;
                        match sym {
                            0..=15 => all_lens.push(sym as u8),
                            16 => {
                                let prev = *all_lens
                                    .last()
                                    .ok_or_else(|| "deflate RLE 16 with no previous length".to_owned())?;
                                let rep = r.read_bits(2)? as usize + 3;
                                for _ in 0..rep {
                                    all_lens.push(prev);
                                }
                            }
                            17 => {
                                let rep = r.read_bits(3)? as usize + 3;
                                all_lens.resize(all_lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = r.read_bits(7)? as usize + 11;
                                all_lens.resize(all_lens.len() + rep, 0);
                            }
                            _ => return Err("invalid deflate code-length symbol".to_owned()),
                        }
                        if all_lens.len() > total {
                            return Err("deflate code-length table overflow".to_owned());
                        }
                    }
                    dyn_lit = InflateHuff::build(&all_lens[..hlit])?;
                    dyn_dist = InflateHuff::build(&all_lens[hlit..])?;
                    (&dyn_lit, &dyn_dist)
                };

                loop {
                    let sym = lit_huff.decode(&mut r)?;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err("deflate literal exceeds expected PNG buffer size".to_owned());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let lidx = (sym - 257) as usize;
                        let length =
                            LEN_BASE[lidx] as usize + r.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
                        let dsym = dist_huff.decode(&mut r)? as usize;
                        if dsym >= 30 {
                            return Err("invalid deflate distance symbol".to_owned());
                        }
                        let dist =
                            DIST_BASE[dsym] as usize + r.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("deflate back-reference out of bounds".to_owned());
                        }
                        if out.len().saturating_add(length) > max_out {
                            return Err("deflate copy exceeds expected PNG buffer size".to_owned());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err(format!("invalid deflate symbol {sym}"));
                    }
                }
            }
            _ => return Err("reserved deflate block type 3".to_owned()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let ai = a as i32;
    let bi = b as i32;
    let ci = c as i32;
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn unfilter_png_pass(
    raw: &[u8],
    offset: &mut usize,
    pass_w: usize,
    pass_h: usize,
    bpp_bits: usize,
) -> Result<Vec<u8>, String> {
    if pass_w == 0 || pass_h == 0 {
        return Ok(Vec::new());
    }
    let row_bytes = (pass_w * bpp_bits + 7) / 8;
    let bpp = (bpp_bits + 7) / 8;
    let need = pass_h
        .checked_mul(row_bytes + 1)
        .ok_or_else(|| "PNG pass size overflow".to_owned())?;
    if *offset + need > raw.len() {
        return Err("truncated PNG decompressed scanlines".to_owned());
    }
    let mut out = vec![0u8; pass_h * row_bytes];
    for y in 0..pass_h {
        let ftype = raw[*offset];
        *offset += 1;
        let src = &raw[*offset..*offset + row_bytes];
        *offset += row_bytes;
        let cur_start = y * row_bytes;
        if ftype == 1 && bpp == 4 {
            crate::zero_kernels::png_sub4(src, &mut out[cur_start..cur_start + row_bytes]);
            continue;
        }
        for x in 0..row_bytes {
            let left = if x >= bpp { out[cur_start + x - bpp] } else { 0 };
            let up = if y > 0 { out[(y - 1) * row_bytes + x] } else { 0 };
            let up_left = if y > 0 && x >= bpp {
                out[(y - 1) * row_bytes + x - bpp]
            } else {
                0
            };
            let v = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(left),
                2 => src[x].wrapping_add(up),
                3 => src[x].wrapping_add((((left as u16) + (up as u16)) >> 1) as u8),
                4 => src[x].wrapping_add(paeth(left, up, up_left)),
                _ => return Err(format!("invalid PNG filter type {ftype}")),
            };
            out[cur_start + x] = v;
        }
    }
    Ok(out)
}

#[inline]
fn scale_subbyte(v: u8, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => if v != 0 { 255 } else { 0 },
        2 => v * 85,
        4 => v * 17,
        _ => v,
    }
}

fn decode_png(bytes: &[u8], max_rgba_bytes: usize) -> Result<DecodedImage, String> {
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut seen_ihdr = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| "PNG chunk length overflow".to_owned())?;
        if data_end + 4 > bytes.len() {
            return Err("truncated PNG chunk".to_owned());
        }
        let chunk = &bytes[data_start..data_end];
        pos = data_end + 4;

        match ctype {
            b"IHDR" => {
                if chunk.len() != 13 {
                    return Err("invalid PNG IHDR length".to_owned());
                }
                width = u32::from_be_bytes(chunk[0..4].try_into().unwrap());
                height = u32::from_be_bytes(chunk[4..8].try_into().unwrap());
                validate_dims(width, height, max_rgba_bytes)?;
                bit_depth = chunk[8];
                color_type = chunk[9];
                if chunk[10] != 0 || chunk[11] != 0 || chunk[12] > 1 {
                    return Err("unsupported PNG compression/filter/interlace method".to_owned());
                }
                interlace = chunk[12];
                seen_ihdr = true;
            }
            b"PLTE" => {
                if chunk.len() % 3 != 0 || chunk.len() > 256 * 3 {
                    return Err("invalid PNG PLTE length".to_owned());
                }
                palette.clear();
                for rgb in chunk.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"tRNS" => {
                trns.clear();
                trns.extend_from_slice(chunk);
            }
            b"IDAT" => {
                if idat.len().saturating_add(chunk.len()) > MAX_IMAGE_FILE_BYTES {
                    return Err("PNG IDAT exceeds 32 MiB limit".to_owned());
                }
                idat.extend_from_slice(chunk);
            }
            b"IEND" => break,
            _ => {}
        }
    }
    if !seen_ihdr || idat.is_empty() {
        return Err("missing PNG IHDR or IDAT".to_owned());
    }

    let channels: usize = match (color_type, bit_depth) {
        (0, 1 | 2 | 4 | 8 | 16) => 1,
        (2, 8 | 16) => 3,
        (3, 1 | 2 | 4 | 8) => 1,
        (4, 8 | 16) => 2,
        (6, 8 | 16) => 4,
        _ => {
            return Err(format!(
                "invalid PNG color_type={color_type} bit_depth={bit_depth}"
            ));
        }
    };
    if color_type == 3 && palette.is_empty() {
        return Err("indexed PNG missing PLTE chunk".to_owned());
    }

    let bpp_bits = channels * (bit_depth as usize);
    let w = width as usize;
    let h = height as usize;

    const ADAM7: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];

    let max_decompressed = if interlace == 0 {
        h * ((w * bpp_bits + 7) / 8 + 1)
    } else {
        ADAM7
            .iter()
            .map(|&(x0, y0, dx, dy)| {
                let pw = if w > x0 { (w - x0 + dx - 1) / dx } else { 0 };
                let ph = if h > y0 { (h - y0 + dy - 1) / dy } else { 0 };
                if pw == 0 || ph == 0 {
                    0
                } else {
                    ph * ((pw * bpp_bits + 7) / 8 + 1)
                }
            })
            .sum()
    };

    let raw = inflate_zlib(&idat, max_decompressed)?;
    let mut rgba = vec![0u8; w * h * 4];
    let mut has_alpha = false;
    let mut off = 0usize;

    let trns_gray: Option<u16> = if color_type == 0 && trns.len() >= 2 {
        Some(u16::from_be_bytes([trns[0], trns[1]]))
    } else {
        None
    };
    let trns_rgb: Option<[u16; 3]> = if color_type == 2 && trns.len() >= 6 {
        Some([
            u16::from_be_bytes([trns[0], trns[1]]),
            u16::from_be_bytes([trns[2], trns[3]]),
            u16::from_be_bytes([trns[4], trns[5]]),
        ])
    } else {
        None
    };

    let mut write_pass = |pass_data: &[u8], pw: usize, ph: usize, x0: usize, y0: usize, dx: usize, dy: usize| -> Result<(), String> {
        let row_bytes = (pw * bpp_bits + 7) / 8;
        for py in 0..ph {
            let row = &pass_data[py * row_bytes..(py + 1) * row_bytes];
            let dy_pos = y0 + py * dy;
            for px in 0..pw {
                let dx_pos = x0 + px * dx;
                let dst = (dy_pos * w + dx_pos) * 4;
                let (r, g, b, a) = match color_type {
                    0 => {
                        if bit_depth == 16 {
                            let s = u16::from_be_bytes([row[px * 2], row[px * 2 + 1]]);
                            let v = (s >> 8) as u8;
                            let a = if trns_gray == Some(s) { 0 } else { 255 };
                            (v, v, v, a)
                        } else if bit_depth == 8 {
                            let s = row[px];
                            let a = if trns_gray == Some(s as u16) { 0 } else { 255 };
                            (s, s, s, a)
                        } else {
                            let ppb = 8 / (bit_depth as usize);
                            let shift = 8 - (bit_depth as usize) * (px % ppb + 1);
                            let mask = (1u8 << bit_depth) - 1;
                            let raw_v = (row[px / ppb] >> shift) & mask;
                            let v = scale_subbyte(raw_v, bit_depth);
                            let a = if trns_gray == Some(raw_v as u16) { 0 } else { 255 };
                            (v, v, v, a)
                        }
                    }
                    2 => {
                        if bit_depth == 16 {
                            let r16 = u16::from_be_bytes([row[px * 6], row[px * 6 + 1]]);
                            let g16 = u16::from_be_bytes([row[px * 6 + 2], row[px * 6 + 3]]);
                            let b16 = u16::from_be_bytes([row[px * 6 + 4], row[px * 6 + 5]]);
                            let a = if trns_rgb == Some([r16, g16, b16]) { 0 } else { 255 };
                            ((r16 >> 8) as u8, (g16 >> 8) as u8, (b16 >> 8) as u8, a)
                        } else {
                            let r = row[px * 3];
                            let g = row[px * 3 + 1];
                            let b = row[px * 3 + 2];
                            let a = if trns_rgb == Some([r as u16, g as u16, b as u16]) {
                                0
                            } else {
                                255
                            };
                            (r, g, b, a)
                        }
                    }
                    3 => {
                        let idx = if bit_depth == 8 {
                            row[px] as usize
                        } else {
                            let ppb = 8 / (bit_depth as usize);
                            let shift = 8 - (bit_depth as usize) * (px % ppb + 1);
                            let mask = (1u8 << bit_depth) - 1;
                            ((row[px / ppb] >> shift) & mask) as usize
                        };
                        let [r, g, b] = *palette
                            .get(idx)
                            .ok_or_else(|| format!("PNG palette index {idx} out of bounds"))?;
                        let a = trns.get(idx).copied().unwrap_or(255);
                        (r, g, b, a)
                    }
                    4 => {
                        if bit_depth == 16 {
                            let v = row[px * 4];
                            let a = row[px * 4 + 2];
                            (v, v, v, a)
                        } else {
                            let v = row[px * 2];
                            let a = row[px * 2 + 1];
                            (v, v, v, a)
                        }
                    }
                    6 => {
                        if bit_depth == 16 {
                            (row[px * 8], row[px * 8 + 2], row[px * 8 + 4], row[px * 8 + 6])
                        } else {
                            (row[px * 4], row[px * 4 + 1], row[px * 4 + 2], row[px * 4 + 3])
                        }
                    }
                    _ => unreachable!(),
                };
                if a < 255 {
                    has_alpha = true;
                }
                rgba[dst] = r;
                rgba[dst + 1] = g;
                rgba[dst + 2] = b;
                rgba[dst + 3] = a;
            }
        }
        Ok(())
    };

    if interlace == 0 {
        let pass = unfilter_png_pass(&raw, &mut off, w, h, bpp_bits)?;
        write_pass(&pass, w, h, 0, 0, 1, 1)?;
    } else {
        for &(x0, y0, dx, dy) in &ADAM7 {
            let pw = if w > x0 { (w - x0 + dx - 1) / dx } else { 0 };
            let ph = if h > y0 { (h - y0 + dy - 1) / dy } else { 0 };
            if pw == 0 || ph == 0 {
                continue;
            }
            let pass = unfilter_png_pass(&raw, &mut off, pw, ph, bpp_bits)?;
            write_pass(&pass, pw, ph, x0, y0, dx, dy)?;
        }
    }

    DecodedImage::from_rgba(width, height, rgba, has_alpha)
}

// =================================================================================================
// 4. Clean-Room JPEG Decoder (Baseline SOF0, Extended SOF1, Progressive SOF2)
// =================================================================================================

const JPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Default)]
struct JpegHuff {
    defined: bool,
    counts: [u16; 17],
    symbols: Vec<u8>,
}

impl JpegHuff {
    fn from_dht(counts: [u8; 16], symbols: Vec<u8>) -> Self {
        let mut c17 = [0u16; 17];
        for i in 0..16 {
            c17[i + 1] = counts[i] as u16;
        }
        Self {
            defined: true,
            counts: c17,
            symbols,
        }
    }

    #[inline]
    fn decode(&self, br: &mut JpegBitReader<'_>) -> Result<u8, String> {
        if !self.defined {
            return Err("JPEG references undefined Huffman table".to_owned());
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut idx = 0usize;
        for len in 1..=16 {
            code = (code << 1) | (br.read_bit()? as i32);
            let cnt = self.counts[len] as i32;
            if code - cnt < first {
                return Ok(self.symbols[idx + (code - first) as usize]);
            }
            idx += cnt as usize;
            first = (first + cnt) << 1;
        }
        Err("invalid JPEG Huffman code".to_owned())
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u32,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn next_byte(&mut self) -> Result<u8, String> {
        if self.pos >= self.data.len() {
            return Err("truncated JPEG entropy stream".to_owned());
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == 0xFF {
            while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                self.pos += 1;
            }
            if self.pos >= self.data.len() {
                return Err("truncated JPEG entropy stream after 0xFF".to_owned());
            }
            let next = self.data[self.pos];
            if next == 0x00 {
                self.pos += 1;
                return Ok(0xFF);
            }
            return Err(format!(
                "unexpected JPEG marker 0xFF{next:02X} inside entropy stream"
            ));
        }
        Ok(b)
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, String> {
        if self.bit_cnt == 0 {
            let b = self.next_byte()?;
            self.bit_buf = b as u32;
            self.bit_cnt = 8;
        }
        self.bit_cnt -= 1;
        Ok((self.bit_buf >> self.bit_cnt) & 1)
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    #[inline]
    fn receive_extend(&mut self, n: u32) -> Result<i32, String> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.read_bits(n)? as i32;
        let vt = 1i32 << (n - 1);
        if v < vt {
            Ok(v - ((1i32 << n) - 1))
        } else {
            Ok(v)
        }
    }

    fn consume_restart_marker(&mut self, expected_rst: u8) -> Result<(), String> {
        self.bit_buf = 0;
        self.bit_cnt = 0;
        // Require a real 0xFF prefix (optionally repeated fill bytes) followed by the exact RSTm marker.
        if self.pos >= self.data.len() || self.data[self.pos] != 0xFF {
            return Err("missing 0xFF prefix for JPEG restart marker".to_owned());
        }
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
        }
        let want = 0xD0u8 + (expected_rst & 7);
        if self.pos < self.data.len() && self.data[self.pos] == want {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("missing expected JPEG restart marker 0xFF{want:02X}"))
        }
    }

    fn finish_scan_pos(mut self) -> usize {
        // Advance to next marker (`0xFF` followed by non-`0x00` and non-`0xFF`).
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF {
                let next = self.data[self.pos + 1];
                if next == 0x00 {
                    self.pos += 2;
                    continue;
                }
                if next == 0xFF {
                    self.pos += 1;
                    continue;
                }
                break;
            }
            self.pos += 1;
        }
        self.pos
    }
}

#[derive(Clone)]
struct JpegComp {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qt_id: usize,
    blocks_w: usize,
    blocks_h: usize,
    coeffs: Vec<[i16; 64]>,
    pixels: Vec<u8>,
}

fn idct_8x8(block: &[i16; 64], qt: &[u16; 64], out: &mut [u8], stride: usize, bx: usize, by: usize) {
    // Exact separable floating-point 8x8 Type-II IDCT (`cos((2*x + 1)*u*pi/16)`).
    const C: [[f32; 8]; 8] = [
        [0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338],
        [0.49039263, 0.4157348, 0.27778512, 0.09754516, -0.09754516, -0.27778512, -0.4157348, -0.49039263],
        [0.46193975, 0.19134171, -0.19134171, -0.46193975, -0.46193975, -0.19134171, 0.19134171, 0.46193975],
        [0.4157348, -0.09754516, -0.49039263, -0.27778512, 0.27778512, 0.49039263, 0.09754516, -0.4157348],
        [0.35355338, -0.35355338, -0.35355338, 0.35355338, 0.35355338, -0.35355338, -0.35355338, 0.35355338],
        [0.27778512, -0.49039263, 0.09754516, 0.4157348, -0.4157348, -0.09754516, 0.49039263, -0.27778512],
        [0.19134171, -0.46193975, 0.46193975, -0.19134171, -0.19134171, 0.46193975, -0.46193975, 0.19134171],
        [0.09754516, -0.27778512, 0.4157348, -0.49039263, 0.49039263, -0.4157348, 0.27778512, -0.09754516],
    ];
    let mut deq = [0.0f32; 64];
    for i in 0..64 {
        deq[JPEG_ZIGZAG[i]] = (block[i] as f32) * (qt[i] as f32);
    }
    let mut tmp = [0.0f32; 64];
    for r in 0..8 {
        for x in 0..8 {
            let mut s = 0.0f32;
            for u in 0..8 {
                s += deq[r * 8 + u] * C[u][x];
            }
            tmp[r * 8 + x] = s;
        }
    }
    for y in 0..8 {
        let row_off = (by * 8 + y) * stride + bx * 8;
        for x in 0..8 {
            let mut s = 0.0f32;
            for v in 0..8 {
                s += tmp[v * 8 + x] * C[v][y];
            }
            out[row_off + x] = (s + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn decode_jpeg(bytes: &[u8], max_rgba_bytes: usize) -> Result<DecodedImage, String> {
    let mut pos = 2usize;
    let mut qtables = [[0u16; 64]; 4];
    let mut qt_defined = [false; 4];
    let mut dc_huff = [JpegHuff::default(), JpegHuff::default(), JpegHuff::default(), JpegHuff::default()];
    let mut ac_huff = [JpegHuff::default(), JpegHuff::default(), JpegHuff::default(), JpegHuff::default()];
    let mut restart_interval = 0usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut progressive = false;
    let mut adobe_transform: Option<u8> = None;
    let mut comps: Vec<JpegComp> = Vec::new();
    let mut comp_seen: Vec<bool> = Vec::new();
    let mut seen_scan = false;
    let mut seen_eoi = false;
    let mut h_max = 1usize;
    let mut v_max = 1usize;
    let mut mcu_w = 0usize;
    let mut mcu_h = 0usize;

    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        if marker == 0xD9 {
            seen_eoi = true;
            break; // EOI
        }
        if marker == 0xD8 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if pos + 2 > bytes.len() {
            return Err("truncated JPEG marker segment".to_owned());
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(format!("invalid JPEG segment length {seg_len} at marker 0xFF{marker:02X}"));
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT
                let mut i = 0;
                while i < seg.len() {
                    let pq_tq = seg[i];
                    i += 1;
                    let pq = pq_tq >> 4;
                    let tq = (pq_tq & 0x0F) as usize;
                    if tq >= 4 {
                        return Err("invalid JPEG quantization table id".to_owned());
                    }
                    if pq == 0 {
                        if i + 64 > seg.len() {
                            return Err("truncated 8-bit JPEG DQT".to_owned());
                        }
                        for k in 0..64 {
                            qtables[tq][k] = seg[i + k] as u16;
                        }
                        i += 64;
                    } else if pq == 1 {
                        if i + 128 > seg.len() {
                            return Err("truncated 16-bit JPEG DQT".to_owned());
                        }
                        for k in 0..64 {
                            qtables[tq][k] = u16::from_be_bytes([seg[i + k * 2], seg[i + k * 2 + 1]]);
                        }
                        i += 128;
                    } else {
                        return Err("invalid JPEG DQT precision".to_owned());
                    }
                    qt_defined[tq] = true;
                }
            }
            0xC4 => {
                // DHT
                let mut i = 0;
                while i < seg.len() {
                    if i + 17 > seg.len() {
                        return Err("truncated JPEG DHT".to_owned());
                    }
                    let tc_th = seg[i];
                    let tc = tc_th >> 4;
                    let th = (tc_th & 0x0F) as usize;
                    if tc > 1 || th >= 4 {
                        return Err("invalid JPEG Huffman table class/id".to_owned());
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[i + 1..i + 17]);
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    i += 17;
                    if i + total > seg.len() {
                        return Err("truncated JPEG DHT symbols".to_owned());
                    }
                    let huff = JpegHuff::from_dht(counts, seg[i..i + total].to_vec());
                    i += total;
                    if tc == 0 {
                        dc_huff[th] = huff;
                    } else {
                        ac_huff[th] = huff;
                    }
                }
            }
            0xDD => {
                // DRI
                if seg.len() < 2 {
                    return Err("truncated JPEG DRI".to_owned());
                }
                restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
            }
            0xEE => {
                // Adobe APP14
                if seg.len() >= 12 && &seg[0..5] == b"Adobe" {
                    adobe_transform = Some(seg[11]);
                }
            }
            0xC0 | 0xC1 | 0xC2 => {
                // SOF0 baseline, SOF1 extended sequential, SOF2 progressive
                progressive = marker == 0xC2;
                if seg.len() < 6 {
                    return Err("truncated JPEG SOF".to_owned());
                }
                let precision = seg[0];
                if precision != 8 {
                    return Err(format!("unsupported JPEG sample precision {precision}"));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as u32;
                width = u16::from_be_bytes([seg[3], seg[4]]) as u32;
                validate_dims(width, height, max_rgba_bytes)?;
                let nf = seg[5] as usize;
                if !matches!(nf, 1 | 3 | 4) || seg.len() < 6 + nf * 3 {
                    return Err(format!("unsupported JPEG component count {nf}"));
                }
                comps.clear();
                comp_seen.clear();
                seen_scan = false;
                h_max = 1;
                v_max = 1;
                for c in 0..nf {
                    let id = seg[6 + c * 3];
                    let hv = seg[6 + c * 3 + 1];
                    let h_s = (hv >> 4) as usize;
                    let v_s = (hv & 0x0F) as usize;
                    let qt = seg[6 + c * 3 + 2] as usize;
                    if h_s == 0 || v_s == 0 || h_s > 4 || v_s > 4 || qt >= 4 {
                        return Err("invalid JPEG sampling factor or qt id".to_owned());
                    }
                    h_max = h_max.max(h_s);
                    v_max = v_max.max(v_s);
                    comps.push(JpegComp {
                        id,
                        h_samp: h_s,
                        v_samp: v_s,
                        qt_id: qt,
                        blocks_w: 0,
                        blocks_h: 0,
                        coeffs: Vec::new(),
                        pixels: Vec::new(),
                    });
                    comp_seen.push(false);
                }
                mcu_w = (width as usize + h_max * 8 - 1) / (h_max * 8);
                mcu_h = (height as usize + v_max * 8 - 1) / (v_max * 8);
                for comp in &mut comps {
                    comp.blocks_w = mcu_w * comp.h_samp;
                    comp.blocks_h = mcu_h * comp.v_samp;
                    comp.coeffs = vec![[0i16; 64]; comp.blocks_w * comp.blocks_h];
                }
            }
            0xC3 | 0xC5..=0xCB | 0xCD..=0xCF => {
                return Err(format!("unsupported JPEG SOF marker 0xFF{marker:02X}"));
            }
            0xDA => {
                // SOS: Start of Scan
                if comps.is_empty() || seg.is_empty() {
                    return Err("JPEG SOS before SOF".to_owned());
                }
                let ns = seg[0] as usize;
                if ns == 0 || ns > comps.len() || seg.len() < 1 + ns * 2 + 3 {
                    return Err("invalid JPEG SOS header".to_owned());
                }
                let mut scan_comps: Vec<(usize, usize, usize)> = Vec::with_capacity(ns);
                for i in 0..ns {
                    let cs = seg[1 + i * 2];
                    let td_ta = seg[2 + i * 2];
                    let td = (td_ta >> 4) as usize;
                    let ta = (td_ta & 0x0F) as usize;
                    if td >= 4 || ta >= 4 {
                        return Err("invalid JPEG SOS Huffman table selector".to_owned());
                    }
                    let ci = comps
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or_else(|| format!("JPEG SOS unknown component id {cs}"))?;
                    scan_comps.push((ci, td, ta));
                }
                let ss = seg[1 + ns * 2] as usize;
                let se = seg[2 + ns * 2] as usize;
                let ah_al = seg[3 + ns * 2];
                let ah = (ah_al >> 4) as u32;
                let al = (ah_al & 0x0F) as u32;
                if ss > se || se >= 64 {
                    return Err("invalid JPEG spectral selection".to_owned());
                }

                let mut br = JpegBitReader::new(bytes, pos);
                let mut dc_pred = vec![0i32; comps.len()];
                let mut eobrun = 0usize;
                let mut mcu_done = 0usize;
                let mut next_rst: u8 = 0;

                if !progressive {
                    if ns == 1 {
                        let (ci, td, ta) = scan_comps[0];
                        let bw = (width as usize * comps[ci].h_samp + h_max * 8 - 1) / (h_max * 8);
                        let bh = (height as usize * comps[ci].v_samp + v_max * 8 - 1) / (v_max * 8);
                        let stride_b = comps[ci].blocks_w;
                        for by in 0..bh {
                            for bx in 0..bw {
                                if restart_interval > 0 && mcu_done > 0 && mcu_done % restart_interval == 0 {
                                    br.consume_restart_marker(next_rst)?;
                                    next_rst = (next_rst + 1) & 7;
                                    dc_pred.fill(0);
                                }
                                decode_seq_block(
                                    &mut br,
                                    &dc_huff[td],
                                    &ac_huff[ta],
                                    &mut dc_pred[ci],
                                    &mut comps[ci].coeffs[by * stride_b + bx],
                                )?;
                                mcu_done += 1;
                            }
                        }
                    } else {
                        for my in 0..mcu_h {
                            for mx in 0..mcu_w {
                                if restart_interval > 0 && mcu_done > 0 && mcu_done % restart_interval == 0 {
                                    br.consume_restart_marker(next_rst)?;
                                    next_rst = (next_rst + 1) & 7;
                                    dc_pred.fill(0);
                                }
                                for &(ci, td, ta) in &scan_comps {
                                    let hs = comps[ci].h_samp;
                                    let vs = comps[ci].v_samp;
                                    let stride_b = comps[ci].blocks_w;
                                    for v in 0..vs {
                                        for h in 0..hs {
                                            let bi = (my * vs + v) * stride_b + (mx * hs + h);
                                            decode_seq_block(
                                                &mut br,
                                                &dc_huff[td],
                                                &ac_huff[ta],
                                                &mut dc_pred[ci],
                                                &mut comps[ci].coeffs[bi],
                                            )?;
                                        }
                                    }
                                }
                                mcu_done += 1;
                            }
                        }
                    }
                } else {
                    // Progressive scan (DC first/refine or single-component AC first/refine)
                    if ss == 0 && se == 0 {
                        if ns == 1 {
                            let (ci, td, _) = scan_comps[0];
                            let bw = (width as usize * comps[ci].h_samp + h_max * 8 - 1) / (h_max * 8);
                            let bh = (height as usize * comps[ci].v_samp + v_max * 8 - 1) / (v_max * 8);
                            let stride_b = comps[ci].blocks_w;
                            for by in 0..bh {
                                for bx in 0..bw {
                                    if restart_interval > 0 && mcu_done > 0 && mcu_done % restart_interval == 0 {
                                        br.consume_restart_marker(next_rst)?;
                                        next_rst = (next_rst + 1) & 7;
                                        dc_pred.fill(0);
                                    }
                                    decode_prog_dc(
                                        &mut br,
                                        &dc_huff[td],
                                        ah,
                                        al,
                                        &mut dc_pred[ci],
                                        &mut comps[ci].coeffs[by * stride_b + bx],
                                    )?;
                                    mcu_done += 1;
                                }
                            }
                        } else {
                            for my in 0..mcu_h {
                                for mx in 0..mcu_w {
                                    if restart_interval > 0 && mcu_done > 0 && mcu_done % restart_interval == 0 {
                                        br.consume_restart_marker(next_rst)?;
                                        next_rst = (next_rst + 1) & 7;
                                        dc_pred.fill(0);
                                    }
                                    for &(ci, td, _) in &scan_comps {
                                        let hs = comps[ci].h_samp;
                                        let vs = comps[ci].v_samp;
                                        let stride_b = comps[ci].blocks_w;
                                        for v in 0..vs {
                                            for h in 0..hs {
                                                let bi = (my * vs + v) * stride_b + (mx * hs + h);
                                                decode_prog_dc(
                                                    &mut br,
                                                    &dc_huff[td],
                                                    ah,
                                                    al,
                                                    &mut dc_pred[ci],
                                                    &mut comps[ci].coeffs[bi],
                                                )?;
                                            }
                                        }
                                    }
                                    mcu_done += 1;
                                }
                            }
                        }
                    } else {
                        if ns != 1 {
                            return Err("progressive JPEG AC scan must have 1 component".to_owned());
                        }
                        let (ci, _, ta) = scan_comps[0];
                        let bw = (width as usize * comps[ci].h_samp + h_max * 8 - 1) / (h_max * 8);
                        let bh = (height as usize * comps[ci].v_samp + v_max * 8 - 1) / (v_max * 8);
                        let stride_b = comps[ci].blocks_w;
                        for by in 0..bh {
                            for bx in 0..bw {
                                if restart_interval > 0 && mcu_done > 0 && mcu_done % restart_interval == 0 {
                                    br.consume_restart_marker(next_rst)?;
                                    next_rst = (next_rst + 1) & 7;
                                    eobrun = 0;
                                }
                                decode_prog_ac(
                                    &mut br,
                                    &ac_huff[ta],
                                    ss,
                                    se,
                                    ah,
                                    al,
                                    &mut eobrun,
                                    &mut comps[ci].coeffs[by * stride_b + bx],
                                )?;
                                mcu_done += 1;
                            }
                        }
                    }
                }
                for &(ci, _, _) in &scan_comps {
                    comp_seen[ci] = true;
                }
                seen_scan = true;
                pos = br.finish_scan_pos();
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 || comps.is_empty() {
        return Err("JPEG missing image frame".to_owned());
    }
    if !seen_scan || !seen_eoi || comp_seen.iter().any(|&s| !s) {
        return Err("JPEG truncated before EOI or missing required scan data".to_owned());
    }

    // IDCT each component into its sampled plane
    for comp in &mut comps {
        if !qt_defined[comp.qt_id] {
            return Err("JPEG references undefined quantization table".to_owned());
        }
        let pw = comp.blocks_w * 8;
        let ph = comp.blocks_h * 8;
        comp.pixels = vec![0u8; pw * ph];
        let qt = &qtables[comp.qt_id];
        for by in 0..comp.blocks_h {
            for bx in 0..comp.blocks_w {
                idct_8x8(
                    &comp.coeffs[by * comp.blocks_w + bx],
                    qt,
                    &mut comp.pixels,
                    pw,
                    bx,
                    by,
                );
            }
        }
    }

    let w = width as usize;
    let h = height as usize;
    let mut rgba = vec![255u8; w * h * 4];
    let sample_plane = |c: &JpegComp, x: usize, y: usize| -> f32 {
        let pw = c.blocks_w * 8;
        let ph = c.blocks_h * 8;
        if c.h_samp == h_max && c.v_samp == v_max {
            return c.pixels[y * pw + x] as f32;
        }
        // Bilinear chroma upsampling (smooths 4:2:0 / 4:2:2 chroma edges without blocky artifacts).
        let sx = ((x as f32 + 0.5) * (c.h_samp as f32) / (h_max as f32) - 0.5).max(0.0);
        let sy = ((y as f32 + 0.5) * (c.v_samp as f32) / (v_max as f32) - 0.5).max(0.0);
        let x0 = (sx.floor() as usize).min(pw - 1);
        let y0 = (sy.floor() as usize).min(ph - 1);
        let x1 = (x0 + 1).min(pw - 1);
        let y1 = (y0 + 1).min(ph - 1);
        let dx = sx - x0 as f32;
        let dy = sy - y0 as f32;
        let v00 = c.pixels[y0 * pw + x0] as f32;
        let v10 = c.pixels[y0 * pw + x1] as f32;
        let v01 = c.pixels[y1 * pw + x0] as f32;
        let v11 = c.pixels[y1 * pw + x1] as f32;
        (v00 * (1.0 - dx) + v10 * dx) * (1.0 - dy) + (v01 * (1.0 - dx) + v11 * dx) * dy
    };

    let is_rgb = comps.len() == 3
        && (adobe_transform == Some(0)
            || (comps[0].id == b'R' && comps[1].id == b'G' && comps[2].id == b'B'));

    for y in 0..h {
        for x in 0..w {
            let dst = (y * w + x) * 4;
            match comps.len() {
                1 => {
                    let g = sample_plane(&comps[0], x, y).round().clamp(0.0, 255.0) as u8;
                    rgba[dst] = g;
                    rgba[dst + 1] = g;
                    rgba[dst + 2] = g;
                }
                3 if is_rgb => {
                    rgba[dst] = sample_plane(&comps[0], x, y).round().clamp(0.0, 255.0) as u8;
                    rgba[dst + 1] = sample_plane(&comps[1], x, y).round().clamp(0.0, 255.0) as u8;
                    rgba[dst + 2] = sample_plane(&comps[2], x, y).round().clamp(0.0, 255.0) as u8;
                }
                3 => {
                    let yv = sample_plane(&comps[0], x, y);
                    let cb = sample_plane(&comps[1], x, y) - 128.0;
                    let cr = sample_plane(&comps[2], x, y) - 128.0;
                    rgba[dst] = (yv + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                    rgba[dst + 1] =
                        (yv - 0.344136 * cb - 0.714136 * cr).round().clamp(0.0, 255.0) as u8;
                    rgba[dst + 2] = (yv + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                }
                4 => {
                    // CMYK or Adobe YCCK (`adobe_transform == Some(2)`):
                    // In Adobe YCCK, (Y, Cb, Cr) encodes (C_ink, M_ink, Y_ink) and comp[3] stores (255 - K_ink),
                    // whereas Adobe CMYK stores (255 - C_ink, 255 - M_ink, 255 - Y_ink, 255 - K_ink).
                    let (inv_c, inv_m, inv_y, inv_k) = if adobe_transform == Some(2) {
                        let yv = sample_plane(&comps[0], x, y);
                        let cb = sample_plane(&comps[1], x, y) - 128.0;
                        let cr = sample_plane(&comps[2], x, y) - 128.0;
                        let inv_k = sample_plane(&comps[3], x, y);
                        let c_ink = (yv + 1.402 * cr).clamp(0.0, 255.0);
                        let m_ink = (yv - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 255.0);
                        let y_ink = (yv + 1.772 * cb).clamp(0.0, 255.0);
                        (255.0 - c_ink, 255.0 - m_ink, 255.0 - y_ink, inv_k)
                    } else {
                        (
                            sample_plane(&comps[0], x, y),
                            sample_plane(&comps[1], x, y),
                            sample_plane(&comps[2], x, y),
                            sample_plane(&comps[3], x, y),
                        )
                    };
                    let kf = inv_k / 255.0;
                    rgba[dst] = (inv_c * kf).round().clamp(0.0, 255.0) as u8;
                    rgba[dst + 1] = (inv_m * kf).round().clamp(0.0, 255.0) as u8;
                    rgba[dst + 2] = (inv_y * kf).round().clamp(0.0, 255.0) as u8;
                }
                _ => unreachable!(),
            }
        }
    }
    DecodedImage::from_rgba(width, height, rgba, false)
}

fn decode_seq_block(
    br: &mut JpegBitReader<'_>,
    dc: &JpegHuff,
    ac: &JpegHuff,
    dc_pred: &mut i32,
    coeffs: &mut [i16; 64],
) -> Result<(), String> {
    coeffs.fill(0);
    let t = dc.decode(br)? as u32;
    if t > 15 {
        return Err("invalid JPEG DC symbol".to_owned());
    }
    let diff = br.receive_extend(t)?;
    *dc_pred += diff;
    coeffs[0] = *dc_pred as i16;

    let mut k = 1usize;
    while k < 64 {
        let rs = ac.decode(br)?;
        let r = (rs >> 4) as usize;
        let s = (rs & 0x0F) as u32;
        if s == 0 {
            if r == 15 {
                k += 16;
                continue;
            }
            break; // EOB
        }
        k += r;
        if k >= 64 {
            break;
        }
        coeffs[k] = br.receive_extend(s)? as i16;
        k += 1;
    }
    Ok(())
}

fn decode_prog_dc(
    br: &mut JpegBitReader<'_>,
    dc: &JpegHuff,
    ah: u32,
    al: u32,
    dc_pred: &mut i32,
    coeffs: &mut [i16; 64],
) -> Result<(), String> {
    if ah == 0 {
        let t = dc.decode(br)? as u32;
        if t > 15 {
            return Err("invalid progressive JPEG DC symbol".to_owned());
        }
        *dc_pred += br.receive_extend(t)?;
        coeffs[0] = (*dc_pred << al) as i16;
    } else if br.read_bit()? != 0 {
        coeffs[0] |= (1i16) << al;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_prog_ac(
    br: &mut JpegBitReader<'_>,
    ac: &JpegHuff,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
    eobrun: &mut usize,
    coeffs: &mut [i16; 64],
) -> Result<(), String> {
    let bit = 1i16 << al;
    if ah == 0 {
        if *eobrun > 0 {
            *eobrun -= 1;
            return Ok(());
        }
        let mut k = ss;
        while k <= se {
            let rs = ac.decode(br)?;
            let r = (rs >> 4) as usize;
            let s = (rs & 0x0F) as u32;
            if s == 0 {
                if r == 15 {
                    k += 16;
                } else {
                    let run = (1usize << r) + br.read_bits(r as u32)? as usize;
                    *eobrun = run - 1;
                    break;
                }
            } else {
                k += r;
                if k > se {
                    break;
                }
                coeffs[k] = (br.receive_extend(s)? << al) as i16;
                k += 1;
            }
        }
    } else {
        // AC successive approximation refinement (ITU-T T.81 G.1.2.3)
        let mut k = ss;
        if *eobrun == 0 {
            while k <= se {
                let rs = ac.decode(br)?;
                let mut r = (rs >> 4) as usize;
                let s = (rs & 0x0F) as u32;
                let new_val = if s == 0 {
                    if r != 15 {
                        *eobrun = (1usize << r) + br.read_bits(r as u32)? as usize;
                        break;
                    }
                    0i16
                } else if s == 1 {
                    if br.read_bit()? != 0 { bit } else { -bit }
                } else {
                    return Err("invalid progressive JPEG AC refine size".to_owned());
                };
                while k <= se {
                    if coeffs[k] != 0 {
                        if br.read_bit()? != 0 {
                            coeffs[k] += if coeffs[k] > 0 { bit } else { -bit };
                        }
                    } else {
                        if r == 0 {
                            coeffs[k] = new_val;
                            k += 1;
                            break;
                        }
                        r -= 1;
                    }
                    k += 1;
                }
            }
        }
        if *eobrun > 0 {
            while k <= se {
                if coeffs[k] != 0 && br.read_bit()? != 0 {
                    coeffs[k] += if coeffs[k] > 0 { bit } else { -bit };
                }
                k += 1;
            }
            *eobrun -= 1;
        }
    }
    Ok(())
}

// =================================================================================================
// 5. Clean-Room BMP (24/32-bit BI_RGB) & PPM/PGM (P5/P6) Decoders
// =================================================================================================

fn decode_bmp(bytes: &[u8], max_rgba_bytes: usize) -> Result<DecodedImage, String> {
    if bytes.len() < 54 {
        return Err("BMP header truncated".to_owned());
    }
    let data_off = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let dib_size = u32::from_le_bytes(bytes[14..18].try_into().unwrap());
    if dib_size < 40 {
        return Err(format!("unsupported BMP DIB header size {dib_size}"));
    }
    let w_i = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let h_i = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    let comp = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
    if w_i <= 0 || h_i == 0 {
        return Err("invalid BMP dimensions".to_owned());
    }
    if comp != 0 {
        return Err(format!("unsupported BMP compression {comp} bpp={bpp} (only BI_RGB=0 supported)"));
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!("unsupported BMP bit depth {bpp} (expected 24 or 32)"));
    }
    let width = w_i as u32;
    let height = h_i.unsigned_abs();
    let top_down = h_i < 0;
    validate_dims(width, height, max_rgba_bytes)?;

    let w = width as usize;
    let h = height as usize;
    let bytes_pp = (bpp / 8) as usize;
    let row_stride = ((w * bytes_pp + 3) / 4) * 4;
    let need = data_off
        .checked_add(row_stride.checked_mul(h).ok_or("BMP size overflow")?)
        .ok_or("BMP offset overflow")?;
    if need > bytes.len() {
        return Err("BMP pixel data truncated".to_owned());
    }

    // Standard 24-bit and 32-bit BI_RGB BMPs carry opaque BGR/BGRX pixels (4th byte is reserved padding).
    let mut rgba = vec![255u8; w * h * 4];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let srow = &bytes[data_off + src_y * row_stride..];
        for x in 0..w {
            let si = x * bytes_pp;
            let di = (y * w + x) * 4;
            rgba[di] = srow[si + 2];
            rgba[di + 1] = srow[si + 1];
            rgba[di + 2] = srow[si];
        }
    }
    DecodedImage::from_rgba(width, height, rgba, false)
}

fn decode_pnm(bytes: &[u8], max_rgba_bytes: usize) -> Result<DecodedImage, String> {
    let is_rgb = bytes[1] == b'6';
    let mut pos = 2usize;
    let next_tok = |p: &mut usize| -> Result<String, String> {
        while *p < bytes.len() {
            if bytes[*p] == b'#' {
                while *p < bytes.len() && bytes[*p] != b'\n' {
                    *p += 1;
                }
            } else if bytes[*p].is_ascii_whitespace() {
                *p += 1;
            } else {
                break;
            }
        }
        let start = *p;
        while *p < bytes.len() && !bytes[*p].is_ascii_whitespace() && bytes[*p] != b'#' {
            *p += 1;
        }
        if *p == start {
            return Err("truncated PNM header".to_owned());
        }
        String::from_utf8(bytes[start..*p].to_vec()).map_err(|_| "non-UTF8 PNM header".to_owned())
    };
    let width: u32 = next_tok(&mut pos)?
        .parse()
        .map_err(|_| "invalid PNM width".to_owned())?;
    let height: u32 = next_tok(&mut pos)?
        .parse()
        .map_err(|_| "invalid PNM height".to_owned())?;
    let maxval: u32 = next_tok(&mut pos)?
        .parse()
        .map_err(|_| "invalid PNM maxval".to_owned())?;
    if maxval != 255 {
        return Err(format!("unsupported PNM maxval {maxval} (expected 255)"));
    }
    validate_dims(width, height, max_rgba_bytes)?;
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err("missing whitespace separator before PNM raster data".to_owned());
    }
    pos += 1;
    let n = (width as usize) * (height as usize);
    let need = n * if is_rgb { 3 } else { 1 };
    if pos + need > bytes.len() {
        return Err("truncated PNM pixel data".to_owned());
    }
    let mut rgba = vec![255u8; n * 4];
    if is_rgb {
        for i in 0..n {
            rgba[i * 4] = bytes[pos + i * 3];
            rgba[i * 4 + 1] = bytes[pos + i * 3 + 1];
            rgba[i * 4 + 2] = bytes[pos + i * 3 + 2];
        }
    } else {
        for i in 0..n {
            let v = bytes[pos + i];
            rgba[i * 4] = v;
            rgba[i * 4 + 1] = v;
            rgba[i * 4 + 2] = v;
        }
    }
    DecodedImage::from_rgba(width, height, rgba, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_abc() {
        let got = sha256_bytes(b"abc");
        let expected = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(got, expected);
    }

    #[test]
    fn base64_and_data_uri_roundtrip() {
        assert_eq!(decode_base64("SGVsbG8sIFdvcmxkIQ==").unwrap(), b"Hello, World!");
        assert_eq!(
            decode_data_uri("data:image/png;base64,SGVs\nbG8=").unwrap(),
            b"Hello"
        );
        assert!(decode_image_url("https://example.com/a.png").is_err());
    }

    #[test]
    fn smart_resize_matches_qwen3_rules() {
        assert_eq!(qwen3_smart_resize(512, 512, 32, 65536, 16777216).unwrap(), (512, 512));
        assert_eq!(qwen3_smart_resize(100, 200, 32, 65536, 16777216).unwrap(), (192, 384));
        assert_eq!(qwen3_smart_resize(5000, 5000, 32, 65536, 1048576).unwrap(), (1024, 1024));
        // Thin image: round(16/32)=0 -> h_bar*w_bar=0 < min_pixels -> scales up to 32x2912 (matches transformers 5.24.0)
        assert_eq!(qwen3_smart_resize(16, 2048, 32, 65536, 16777216).unwrap(), (32, 2912));
    }

    #[test]
    fn ppm_bmp_and_alpha_compositing() {
        // 2x2 PPM
        let mut ppm = b"P6\n2 2\n255\n".to_vec();
        ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30]);
        let img = decode_image_bytes(&ppm).unwrap();
        assert_eq!((img.width(), img.height()), (2, 2));
        assert_eq!(&img.rgba()[0..4], &[255, 0, 0, 255]);
        assert_eq!(&img.rgba()[12..16], &[10, 20, 30, 255]);

        // Decoded-byte budget rejects headers before allocating raster buffers
        let huge_ppm = b"P6\n1000 1000\n255\n";
        assert!(decode_image_bytes_with_budget(huge_ppm, 1024).is_err());

        // Checkerboard + white compositing on transparent black & half-alpha pixels
        let mut px = vec![0u8; 16 * 8 * 4];
        px[4..8].copy_from_slice(&[0, 0, 0, 255]); // opaque black at (1, 0)
        px[8..12].copy_from_slice(&[0, 100, 200, 128]); // half-alpha at (2, 0)
        let alpha_img = DecodedImage::from_rgba(16, 8, px, true).unwrap();
        let cb = alpha_img.to_rgb_checkerboard();
        assert_eq!(&cb[0..3], &[204, 204, 204]); // cell (0,0) -> even -> 204
        assert_eq!(&cb[8 * 3..8 * 3 + 3], &[153, 153, 153]); // cell (1,0) -> odd -> 153
        let on_w = alpha_img.to_rgb_on_white();
        assert_eq!(&on_w[0..3], &[255, 255, 255]); // transparent black -> white
        assert_eq!(&on_w[3..6], &[0, 0, 0]);       // opaque black -> stays black
        assert_eq!(&on_w[6..9], &[127, 177, 227]); // exact PIL alpha_composite onto white

        // 32-bit BI_RGB BMP treats 4th byte as reserved padding (opaque), and BI_BITFIELDS is rejected
        let make_bmp32 = |comp: u32, bgrx: [u8; 4]| -> Vec<u8> {
            let mut b = vec![0u8; 58];
            b[0..2].copy_from_slice(b"BM");
            b[2..6].copy_from_slice(&(58u32).to_le_bytes());
            b[10..14].copy_from_slice(&(54u32).to_le_bytes());
            b[14..18].copy_from_slice(&(40u32).to_le_bytes());
            b[18..22].copy_from_slice(&(1i32).to_le_bytes());
            b[22..26].copy_from_slice(&(1i32).to_le_bytes());
            b[26..28].copy_from_slice(&(1u16).to_le_bytes());
            b[28..30].copy_from_slice(&(32u16).to_le_bytes());
            b[30..34].copy_from_slice(&comp.to_le_bytes());
            b[54..58].copy_from_slice(&bgrx);
            b
        };
        let bmp_ok = decode_image_bytes(&make_bmp32(0, [30, 20, 10, 0])).unwrap();
        assert!(!bmp_ok.has_alpha());
        assert_eq!(bmp_ok.rgba(), &[10, 20, 30, 255]);
        assert!(decode_image_bytes(&make_bmp32(3, [30, 20, 10, 255])).is_err());
    }

    #[test]
    fn bicubic_resize_preserves_constant_color_and_matches_pil_edge_case() {
        let mut rgb = Vec::with_capacity(64 * 48 * 3);
        for _ in 0..64 * 48 {
            rgb.extend_from_slice(&[42, 128, 211]);
        }
        let up = resize_rgb_bicubic(&rgb, 64, 48, 96, 64);
        assert_eq!(up.len(), 96 * 64 * 3);
        for px in up.chunks_exact(3) {
            assert_eq!(px, &[42, 128, 211]);
        }
        let down = resize_rgb_bicubic(&rgb, 64, 48, 32, 32);
        for px in down.chunks_exact(3) {
            assert_eq!(px, &[42, 128, 211]);
        }

        // Exact PIL.Image.Resampling.BICUBIC RGB8 parity on 2x2 black with white (0,0) -> 256x256
        let src = [255u8, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let out = resize_rgb_bicubic(&src, 2, 2, 256, 256);
        let at = |x: usize, y: usize| out[(y * 256 + x) * 3];
        assert_eq!(at(84, 0), 253);
        assert_eq!(at(0, 84), 225);
        assert_eq!(at(84, 84), 199);
        assert_eq!(
            [0, 64, 84, 127, 128, 192].map(|x| at(x, 0)),
            [255, 255, 253, 145, 142, 0]
        );
        assert_eq!(
            [0, 64, 84, 127, 128, 192].map(|y| at(0, y)),
            [255, 254, 225, 129, 126, 0]
        );
    }

    #[test]
    fn jpeg_rejects_missing_scan_and_truncated_entropy() {
        // Valid SOI + DQT + SOF0 (8x8 1-comp) + EOI with NO SOS scan
        let mut no_scan = vec![0xFF, 0xD8];
        // DQT id=0, 64 bytes of 1
        no_scan.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        no_scan.extend_from_slice(&[1u8; 64]);
        // SOF0: 8-bit, 8x8, 1 comp id=1, 1x1, qt=0
        no_scan.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        no_scan.extend_from_slice(&[0xFF, 0xD9]);
        assert!(decode_image_bytes(&no_scan).is_err());

        // Add DHT (DC0: 0->0, AC0: 0->0x00 EOB) + SOS for 16x8 (2 MCUs) with truncated entropy
        let mut trunc = vec![0xFF, 0xD8];
        trunc.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        trunc.extend_from_slice(&[1u8; 64]);
        trunc.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 16, 1, 1, 0x11, 0]);
        // DHT DC0 (code '0' -> sym 0) and AC0 (code '0' -> sym 0x00)
        for tc in [0x00u8, 0x10u8] {
            trunc.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, tc]);
            let mut counts = [0u8; 16];
            counts[0] = 1;
            trunc.extend_from_slice(&counts);
            trunc.push(0x00);
        }
        // SOS: 1 comp id=1, td=0 ta=0, ss=0 se=63 ahal=0
        trunc.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0]);
        // Truncated right after SOS (0 bytes of entropy!)
        assert!(decode_image_bytes(&trunc).is_err());
        // Premature EOI inside entropy stream (0 bits before 0xFF 0xD9)
        let mut early_eoi = trunc.clone();
        early_eoi.extend_from_slice(&[0xFF, 0xD9]);
        assert!(decode_image_bytes(&early_eoi).is_err());
        // Missing EOI after scan data (e.g. progressive JPEG truncated after DC scan) must fail
        let mut no_eoi = trunc.clone();
        no_eoi.push(0x0F);
        assert!(decode_image_bytes(&no_eoi).is_err());

        // Bare restart code byte without 0xFF prefix must fail
        let mut bad_rst = vec![0xFF, 0xD8];
        bad_rst.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        bad_rst.extend_from_slice(&[1u8; 64]);
        bad_rst.extend_from_slice(&[0xFF, 0xDD, 0x00, 4, 0x00, 0x01]); // DRI = 1 MCU
        bad_rst.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 16, 1, 1, 0x11, 0]);
        for tc in [0x00u8, 0x10u8] {
            bad_rst.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, tc]);
            let mut counts = [0u8; 16];
            counts[0] = 1;
            bad_rst.extend_from_slice(&counts);
            bad_rst.push(0x00);
        }
        bad_rst.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0]);
        let mut bad_rst_no_ff = bad_rst.clone();
        bad_rst_no_ff.extend_from_slice(&[0x3F, 0xD0, 0x3F, 0xFF, 0xD9]); // missing 0xFF before 0xD0!
        assert!(decode_image_bytes(&bad_rst_no_ff).is_err());
        let mut bad_rst_wrong_num = bad_rst.clone();
        bad_rst_wrong_num.extend_from_slice(&[0x3F, 0xFF, 0xD1, 0x3F, 0xFF, 0xD9]); // RST1 instead of RST0!
        assert!(decode_image_bytes(&bad_rst_wrong_num).is_err());
        let mut good_rst = bad_rst;
        good_rst.extend_from_slice(&[0x3F, 0xFF, 0xD0, 0x3F, 0xFF, 0xD9]);
        assert_eq!(decode_image_bytes(&good_rst).unwrap().width(), 16);

        // Complete valid entropy: 2 MCUs * 2 zero-bits each -> 1 byte `0x0F` + EOI succeeds!
        let mut valid = trunc;
        valid.extend_from_slice(&[0x0F, 0xFF, 0xD9]);
        let img = decode_image_bytes(&valid).unwrap();
        assert_eq!((img.width(), img.height()), (16, 8));
    }

    #[test]
    fn png_sub_restarts_per_row_and_supplies_following_up_row() {
        let w = 1027;
        let mut raw = Vec::new();
        let mut expected = Vec::new();
        for delta in [1u8, 253] {
            raw.push(1);
            raw.extend(std::iter::repeat_n(delta, 4 * w));
            for x in 1..=w {
                expected.extend([delta.wrapping_mul(x as u8); 4]);
            }
        }
        raw.push(2);
        raw.extend(std::iter::repeat_n(0, 4 * w));
        expected.extend_from_within(4 * w..);
        let mut off = 0;
        assert_eq!(unfilter_png_pass(&raw, &mut off, w, 3, 32).unwrap(), expected);
        assert_eq!(off, raw.len());
    }

    #[test]
    fn decode_real_png_zlib_stored_and_fixed() {
        // Minimal valid 2x1 RGBA PNG encoded with stored deflate block (Filter 0: Red + Semi-Blue)
        let mut raw_scan = vec![0u8, 255, 0, 0, 255, 0, 0, 255, 128];
        let mut zlib = vec![0x78u8, 0x01, 0x01]; // CMF/FLG, BFINAL=1 BTYPE=0
        let len = raw_scan.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.append(&mut raw_scan);
        zlib.extend_from_slice(&[0, 0, 0, 0]); // adler32 placeholder (decoder skips adler check)

        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let push_chunk = |dst: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]| {
            dst.extend_from_slice(&(data.len() as u32).to_be_bytes());
            dst.extend_from_slice(tag);
            dst.extend_from_slice(data);
            dst.extend_from_slice(&[0u8; 4]);
        };
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);

        let img = decode_image_bytes(&png).unwrap();
        assert_eq!((img.width, img.height), (2, 1));
        assert!(img.has_alpha);
        assert_eq!(&img.rgba[0..8], &[255, 0, 0, 255, 0, 0, 255, 128]);
    }

    #[test]
    fn real_png_jpeg_bmp_parity_via_system_tools_if_present() {
        use std::process::Command;
        if Command::new("magick").arg("-version").output().is_err() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("m3tis_img_codec_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);

        // Generate a 97x73 rich gradient + shapes PPM (non-multiple of 8/16 to stress edges & MCU padding!)
        let (w, h) = (97usize, 73usize);
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        let mut ref_rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 255) / (w - 1)) as u8;
                let g = ((y * 255) / (h - 1)) as u8;
                let b = (((x ^ y) * 3) & 0xFF) as u8;
                ref_rgb.extend_from_slice(&[r, g, b]);
                ppm.extend_from_slice(&[r, g, b]);
            }
        }
        let ppm_path = dir.join("src.ppm");
        fs::write(&ppm_path, &ppm).unwrap();

        // 1. Standard compressed PNG (dynamic Huffman + adaptive Paeth/Sub/Up/Avg filters)
        let png_rgb = dir.join("rgb.png");
        assert!(Command::new("magick").args([ppm_path.to_str().unwrap(), png_rgb.to_str().unwrap()]).status().unwrap().success());
        let d_rgb = decode_image_file(&png_rgb).unwrap();
        assert_eq!((d_rgb.width as usize, d_rgb.height as usize), (w, h));
        assert!(!d_rgb.has_alpha);
        assert_eq!(d_rgb.to_rgb(), ref_rgb, "RGB PNG pixel mismatch");

        // 2. Adam7 interlaced RGBA PNG
        let png_a7 = dir.join("adam7_rgba.png");
        assert!(Command::new("magick").args([ppm_path.to_str().unwrap(), "-alpha", "set", "-channel", "A", "-evaluate", "set", "60%", "+channel", "-interlace", "PNG", png_a7.to_str().unwrap()]).status().unwrap().success());
        let d_a7 = decode_image_file(&png_a7).unwrap();
        assert_eq!((d_a7.width as usize, d_a7.height as usize), (w, h));
        assert!(d_a7.has_alpha);
        assert_eq!(d_a7.to_rgb(), ref_rgb, "Adam7 RGBA PNG RGB mismatch");

        // 3. Indexed palette PNG (color type 3)
        let png_pal = dir.join("pal.png");
        let pal_arg = format!("PNG8:{}", png_pal.display());
        assert!(Command::new("magick").args([ppm_path.to_str().unwrap(), pal_arg.as_str()]).status().unwrap().success());
        let d_pal = decode_image_file(&png_pal).unwrap();
        assert_eq!((d_pal.width as usize, d_pal.height as usize), (w, h));

        // 4. BMP (24-bit)
        let bmp_path = dir.join("out.bmp");
        let bmp_arg = format!("BMP3:{}", bmp_path.display());
        assert!(Command::new("magick").args([ppm_path.to_str().unwrap(), bmp_arg.as_str()]).status().unwrap().success());
        let d_bmp = decode_image_file(&bmp_path).unwrap();
        assert_eq!(d_bmp.to_rgb(), ref_rgb, "BMP pixel mismatch");

        // 5. Baseline 4:2:0, Baseline 4:4:4 + restart intervals, Grayscale, Progressive SOF2, and Adobe YCCK JPEGs
        let jpg_cases: &[(&str, &[&str])] = &[
            ("base420.jpg", &["-sampling-factor", "4:2:0", "-quality", "95"]),
            ("base444_rst.jpg", &["-sampling-factor", "4:4:4", "-quality", "95", "-define", "jpeg:restart-interval=7"]),
            ("gray.jpg", &["-colorspace", "Gray", "-quality", "95"]),
            ("prog420.jpg", &["-sampling-factor", "4:2:0", "-interlace", "JPEG", "-quality", "95"]),
            ("ycck.jpg", &["-colorspace", "CMYK", "-define", "jpeg:colorspace=YCCK", "-quality", "95"]),
        ];
        for (fname, flags) in jpg_cases {
            let jp = dir.join(fname);
            let mut cmd = Command::new("magick");
            cmd.arg(ppm_path.to_str().unwrap());
            for f in *flags {
                cmd.arg(f);
            }
            cmd.arg(jp.to_str().unwrap());
            assert!(cmd.status().unwrap().success(), "magick failed for {fname}");

            // Reference decode via magick -> PPM
            let ref_ppm = dir.join(format!("{fname}.ref.ppm"));
            let ref_arg = format!("PPM:{}", ref_ppm.display());
            assert!(Command::new("magick").args([jp.to_str().unwrap(), "-colorspace", "sRGB", ref_arg.as_str()]).status().unwrap().success());
            let ref_img = decode_image_file(&ref_ppm).unwrap();
            let got_img = decode_image_file(&jp).unwrap();
            assert_eq!((got_img.width(), got_img.height()), (ref_img.width(), ref_img.height()), "{fname} dims");
            let a = got_img.to_rgb();
            let b = ref_img.to_rgb();
            let mae: f64 = a.iter().zip(&b).map(|(&x, &y)| (x as i32 - y as i32).abs() as f64).sum::<f64>() / a.len() as f64;
            assert!(mae < 2.0, "{fname} JPEG MAE too high: {mae:.3}");
        }

        // Solid-red Adobe YCCK JPEG must decode to red ~(255, 0, 0), not cyan
        let red_ycck = dir.join("red_ycck.jpg");
        assert!(Command::new("magick")
            .args([
                "-size", "16x16", "xc:#ff0000",
                "-colorspace", "CMYK", "-define", "jpeg:colorspace=YCCK",
                "-quality", "100", red_ycck.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success());
        let ry = decode_image_file(&red_ycck).unwrap();
        let px = &ry.rgba()[(8 * 16 + 8) * 4..][..3];
        assert!(px[0] >= 250 && px[1] <= 5 && px[2] <= 5, "solid-red YCCK decoded as {px:?}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pixtral_preprocess_grid_tokens_and_normalization() {
        // 1. Small 20x10 image -> 1x1 tokens -> 28x28 pixels, tokens = [10, 13]
        assert_eq!(pixtral_image_to_num_tokens(20, 10, 14, 2, 1540).unwrap(), (1, 1));
        assert_eq!(pixtral_image_tokens(1, 1, 10, 12, 13), vec![10, 13]);
        // 2. 56x56 -> 2x2 tokens -> [10, 10, 12, 10, 10, 13]
        assert_eq!(pixtral_image_to_num_tokens(56, 56, 14, 2, 1540).unwrap(), (2, 2));
        assert_eq!(pixtral_image_tokens(2, 2, 10, 12, 13), vec![10, 10, 12, 10, 10, 13]);
        // 3. Large 3080x1540 image -> downscaled to 1540x770 -> 55x28 tokens
        assert_eq!(pixtral_image_to_num_tokens(3080, 1540, 14, 2, 1540).unwrap(), (55, 28));

        // 4. Constant-color image preserves exact CLIP-normalized values across resize.
        let mut rgba = Vec::with_capacity(40 * 30 * 4);
        for _ in 0..(40 * 30) {
            rgba.extend_from_slice(&[128, 64, 255, 255]);
        }
        let img = DecodedImage::from_rgba(40, 30, rgba, false).unwrap();
        let prep = preprocess_pixtral_image(&img, 14, 2, 1540).unwrap();
        assert_eq!((prep.width_tokens, prep.height_tokens), (2, 2));
        assert_eq!((prep.width, prep.height), (56, 56));
        assert_eq!(prep.pixel_values_chw.len(), 3 * 56 * 56);
        let expect = [
            (128.0 / 255.0 - PIXTRAL_DATASET_MEAN[0]) / PIXTRAL_DATASET_STD[0],
            (64.0 / 255.0 - PIXTRAL_DATASET_MEAN[1]) / PIXTRAL_DATASET_STD[1],
            (255.0 / 255.0 - PIXTRAL_DATASET_MEAN[2]) / PIXTRAL_DATASET_STD[2],
        ];
        for c in 0..3 {
            let v = prep.pixel_values_chw[c * 56 * 56 + 17];
            assert!((v - expect[c]).abs() < 1e-5, "ch {c}: got {v} want {}", expect[c]);
        }

        // 5. S2 regression: mixed shrink+enlarge axes (200x20 -> 154x28 and 100x56 -> 108x56)
        //    switch BOTH axes to OpenCV's 2-tap INTER_AREA formula (`scale = 1.0 / inv_scale`).
        let mut strip = vec![0u8; 200 * 20 * 3];
        for y in 0..20 {
            for x in 0..200 {
                let p = (y * 200 + x) * 3;
                strip[p] = ((x * 7 + y * 13) % 256) as u8;
                strip[p + 1] = ((x * 11 + y * 5) % 256) as u8;
                strip[p + 2] = ((x * 3 + y * 17) % 256) as u8;
            }
        }
        let out_strip = resize_rgb_area_f32(&strip, 200, 20, 154, 28);
        assert_eq!(out_strip.len(), 154 * 28 * 3);
        let sx1 = strip[1 * 3] as f32;
        let sx2 = strip[2 * 3] as f32;
        let expect_dx1_y0 = sx1 * (1.0f32 - 0.46f32) + sx2 * 0.46f32;
        assert!(
            (out_strip[1 * 3] - expect_dx1_y0).abs() < 1e-4,
            "mixed-axis INTER_AREA dx=1 y=0: got {}, expect {expect_dx1_y0}",
            out_strip[1 * 3]
        );
        let mut ramp = vec![0u8; 100 * 56 * 3];
        for y in 0..56 {
            for x in 0..100 {
                ramp[(y * 100 + x) * 3] = x as u8;
            }
        }
        let out_ramp = resize_rgb_area_f32(&ramp, 100, 56, 108, 56);
        assert!(
            (out_ramp[27 * 3] - 24.0).abs() < 1e-4,
            "100x56->108x56 dx=27 must match OpenCV 1/inv_scale: got {}",
            out_ramp[27 * 3]
        );
    }

    #[test]
    fn muse_glimmer_smart_resize_lanczos_and_patchify_layout() {
        // Exact Muse-Glimmer smart_resize cases (factor = 14 * 2 = 28, max = 4096),
        // with deterministic higher-resolution tie-breaking on exact aspect ratio ties.
        assert_eq!(muse_glimmer_smart_resize(42, 42, 28, 4096).unwrap(), (56, 56));
        assert_eq!(muse_glimmer_smart_resize(100, 100, 28, 4096).unwrap(), (112, 112));
        assert_eq!(muse_glimmer_smart_resize(1000, 500, 28, 4096).unwrap(), (1008, 504));
        assert_eq!(muse_glimmer_smart_resize(1920, 1080, 28, 4096).unwrap(), (1932, 1092));
        assert_eq!(muse_glimmer_smart_resize(4096, 4096, 28, 4096).unwrap(), (1792, 1792));
        assert_eq!(muse_glimmer_smart_resize(10, 10, 28, 4096).unwrap(), (28, 28));
        // Extreme aspect ratio still respects max_tokens cap
        let (eh, ew) = muse_glimmer_smart_resize(16384, 1, 28, 4096).unwrap();
        assert!((eh / 28) * (ew / 28) <= 4096);

        // Constant color preserved exactly by Lanczos upscale & downscale
        let mut solid = Vec::with_capacity(64 * 48 * 3);
        for _ in 0..(64 * 48) {
            solid.extend_from_slice(&[73, 149, 211]);
        }
        for px in resize_rgb_lanczos(&solid, 64, 48, 112, 56).chunks_exact(3) {
            assert_eq!(px, &[73, 149, 211]);
        }
        for px in resize_rgb_lanczos(&solid, 64, 48, 28, 28).chunks_exact(3) {
            assert_eq!(px, &[73, 149, 211]);
        }

        // Exact [temporal, channel, ph, pw] patch layout verification on 28x56 (grid 2x4 = 8 patches, 2 tokens)
        let (w, h) = (56u32, 28u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = if y < 14 && x < 14 { 255 } else { 0 };
                let g = if y >= 14 && x >= 42 { 255 } else { 0 };
                let b = ((y * 4 + x) & 0xFF) as u8;
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        let img = DecodedImage::from_rgba(w, h, rgba, false).unwrap();
        let prep = preprocess_muse_glimmer_image(
            &img,
            14,
            2,
            2,
            4096,
            1.0 / 255.0,
            MUSE_GLIMMER_IMAGE_MEAN,
            MUSE_GLIMMER_IMAGE_STD,
        )
        .unwrap();
        assert_eq!((prep.height, prep.width, prep.grid_h, prep.grid_w, prep.token_count), (28, 56, 2, 4, 2));
        assert_eq!(prep.pixel_values_patches.len(), 8 * 1176);

        // Patch 0 (gh=0, gw=0): R=+1.0, G=-1.0 in BOTH temporal slice 0 (0..588) and slice 1 (588..1176)
        let p0 = &prep.pixel_values_patches[0..1176];
        assert_eq!(&p0[0..588], &p0[588..1176]);
        assert!((p0[0] - 1.0).abs() < 1e-6); // t=0, c=0 (R), py=0, px=0
        assert!((p0[196] - (-1.0)).abs() < 1e-6); // t=0, c=1 (G), py=0, px=0
        // Patch 7 (gh=1, gw=3): R=-1.0, G=+1.0, B at (py=13, px=13) -> y=27, x=55 -> b = (27*4+55)=163
        let p7 = &prep.pixel_values_patches[7 * 1176..8 * 1176];
        assert_eq!(&p7[0..588], &p7[588..1176]);
        assert!((p7[0] - (-1.0)).abs() < 1e-6);
        assert!((p7[196] - 1.0).abs() < 1e-6);
        let expect_b = (163.0f32 / 255.0 - 0.5) / 0.5;
        assert!((p7[2 * 196 + 13 * 14 + 13] - expect_b).abs() < 1e-5);
    }

    #[test]
    fn deepseek_v41_plan_grid_validation_and_edge_cases() {
        let cfg = DeepseekV41ImageConfig::default();
        assert_eq!(cfg.patch_size, 14);
        assert_eq!(cfg.downsample_ratio, 3);
        assert_eq!(cfg.max_n_token, 1024);
        assert_eq!(cfg.min_pixels, 295_936);
        assert_eq!(cfg.max_wh_ratio, None);

        // Validation errors
        assert!(plan_deepseek_v41_image_grid(0, 100, &cfg).is_err());
        assert!(plan_deepseek_v41_image_grid(100, 0, &cfg).is_err());
        assert!(plan_deepseek_v41_image_grid(100, 100, &DeepseekV41ImageConfig { patch_size: 0, ..cfg }).is_err());
        assert!(plan_deepseek_v41_image_grid(100, 100, &DeepseekV41ImageConfig { downsample_ratio: 0, ..cfg }).is_err());
        assert!(plan_deepseek_v41_image_grid(100, 100, &DeepseekV41ImageConfig { max_n_token: 3, ..cfg }).is_err());
        for bad_ratio in [0.0, -1.5, f64::NAN, f64::INFINITY] {
            assert!(
                plan_deepseek_v41_image_grid(
                    100,
                    100,
                    &DeepseekV41ImageConfig {
                        max_wh_ratio: Some(bad_ratio),
                        ..cfg
                    },
                )
                .is_err()
            );
        }

        // Minimum legal max_n_token = 4 -> 1x1 token grid (42x42 pixels)
        let min_plan = plan_deepseek_v41_image_grid(
            512,
            512,
            &DeepseekV41ImageConfig {
                max_n_token: 4,
                min_pixels: 0,
                ..cfg
            },
        )
        .unwrap();
        assert_eq!((min_plan.n_llm_h, min_plan.n_llm_w, min_plan.best_height, min_plan.best_width, min_plan.token_count), (1, 1, 42, 42, 4));

        // Exact outputs verified against upstream /tmp/ds4c_spec/v41/inference/image_processor.py
        let cases: &[(u32, u32, Option<f64>, (usize, usize, u32, u32, usize, usize, usize))] = &[
            (10, 10, None, (13, 13, 546, 546, 39, 39, 184)),
            (50, 200, None, (26, 7, 1092, 280, 78, 20, 210)),
            (224, 224, None, (13, 13, 546, 546, 39, 39, 184)),
            (640, 480, None, (12, 16, 490, 644, 35, 46, 206)),
            (1024, 768, None, (19, 25, 770, 1036, 55, 74, 496)),
            (1920, 1080, None, (23, 41, 966, 1708, 69, 122, 968)),
            (4096, 4096, None, (31, 31, 1302, 1302, 93, 93, 994)),
            (8000, 6000, None, (27, 36, 1134, 1512, 81, 108, 1001)),
            // Tall: non-collapse and max_w_float < 1.0 collapse to single column (1)
            (32, 4096, None, (147, 2, 6160, 56, 440, 4, 443)),
            (10, 5000, None, (290, 1, 12166, 28, 869, 2, 582)),
            (10, 6000, None, (318, 1, 13328, 28, 952, 2, 638)),
            (1, 2000, None, (511, 1, 21462, 42, 1533, 3, 1024)),
            // Wide: non-collapse and max_h_float < 1.0 collapse to single row (1)
            (4096, 32, None, (2, 147, 56, 6160, 4, 440, 298)),
            (5000, 10, None, (1, 290, 28, 12166, 2, 869, 293)),
            (11000, 10, None, (1, 430, 28, 18046, 2, 1289, 433)),
            (16000, 1, None, (1, 1021, 42, 42882, 3, 3063, 1024)),
            // max_wh_ratio = Some(4.0) and Some(2.5): below, equal, and above threshold
            (799, 200, Some(4.0), (7, 26, 280, 1092, 20, 78, 191)),
            (800, 200, Some(4.0), (7, 26, 280, 1092, 20, 78, 191)),
            (1600, 200, Some(4.0), (7, 26, 280, 1092, 20, 78, 191)),
            (4000, 100, Some(4.0), (7, 26, 280, 1092, 20, 78, 191)),
            (499, 200, Some(2.5), (9, 21, 350, 868, 25, 62, 200)),
            (500, 200, Some(2.5), (9, 21, 350, 868, 25, 62, 200)),
            (1000, 200, Some(2.5), (9, 21, 350, 868, 25, 62, 200)),
        ];
        for &(w, h, ratio, expect) in cases {
            let plan = plan_deepseek_v41_image_grid(
                w,
                h,
                &DeepseekV41ImageConfig {
                    max_wh_ratio: ratio,
                    ..cfg
                },
            )
            .unwrap();
            assert_eq!(
                (
                    plan.n_llm_h,
                    plan.n_llm_w,
                    plan.best_height,
                    plan.best_width,
                    plan.n_vit_h,
                    plan.n_vit_w,
                    plan.token_count
                ),
                expect,
                "case {w}x{h} max_wh_ratio={ratio:?}"
            );
            assert!(plan.token_count <= cfg.max_n_token as usize);
        }

        // Non-zero best_size invariant catches downsample_ratio=1 collapse edge case (best_height=0).
        assert!(
            plan_deepseek_v41_image_grid(
                1000,
                550,
                &DeepseekV41ImageConfig {
                    patch_size: 14,
                    downsample_ratio: 1,
                    max_n_token: 5,
                    min_pixels: 0,
                    max_wh_ratio: None,
                },
            )
            .is_err()
        );
    }

    #[test]
    fn deepseek_v41_preprocess_pad_ratio_branch_tokens_and_bf16_layout() {
        let cfg = DeepseekV41ImageConfig {
            patch_size: 14,
            downsample_ratio: 3,
            max_n_token: 1024,
            min_pixels: 0,
            max_wh_ratio: None,
        };
        let bf16_of = |v: u8| crate::exl3_ref::f32_to_bf16(((v as f32) / 255.0 - 0.5) / 0.5);

        // 1. Alpha is dropped (matching `PIL.Image.convert("RGB")`), NOT composited onto white,
        //    and `ImageOps.pad` centers using Python round-half-to-even (off_y = round(3.5) = 4).
        //    Input 140x70 -> best 140x70 exact; use 140x71 -> best 140x84:
        //    im_ratio = 140/71 > 140/84 -> fit 140x71, diff = 13, round(6.5) = 6 top pad, 7 bottom pad!
        let mut rgba = vec![0u8; 140 * 71 * 4];
        for px in rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[255, 0, 128, 0]); // transparent magenta -> RGB (255, 0, 128)
        }
        let img = DecodedImage::from_rgba(140, 71, rgba, true).unwrap();
        let prep = preprocess_deepseek_v41_image(&img, &cfg).unwrap();
        assert_eq!((prep.plan.best_height, prep.plan.best_width), (84, 140));
        assert_eq!((prep.plan.n_vit_h, prep.plan.n_vit_w), (6, 10));
        assert_eq!((prep.plan.n_llm_h, prep.plan.n_llm_w, prep.plan.token_count), (2, 4, 12));
        assert_eq!(
            prep.token_types,
            vec![
                DEEPSEEK_V41_TOKEN_IMAGE_START,
                DEEPSEEK_V41_TOKEN_IMAGE,
                DEEPSEEK_V41_TOKEN_IMAGE,
                DEEPSEEK_V41_TOKEN_IMAGE,
                DEEPSEEK_V41_TOKEN_IMAGE,
                DEEPSEEK_V41_TOKEN_IMAGE_NEW_LINE,
                DEEPSEEK_V41_TOKEN_IMAGE,
                DEEPSEEK_V41_TOKEN_IMAGE,
                DEEPSEEK_V41_TOKEN_IMAGE,
                DEEPSEEK_V41_TOKEN_IMAGE,
                DEEPSEEK_V41_TOKEN_IMAGE_NEW_LINE,
                DEEPSEEK_V41_TOKEN_IMAGE_END,
            ]
        );
        let at_patch = |vh: usize, vw: usize, c: usize, py: usize, px: usize| {
            let idx = (((vh * prep.plan.n_vit_w + vw) * 3 + c) * 14 + py) * 14 + px;
            prep.patches_bf16[idx]
        };
        // Rows 0..6 are pad (127, 127, 127); rows 6..77 are image (255, 0, 128); rows 77..84 are pad.
        for py in 0..6 {
            assert_eq!(at_patch(0, 0, 0, py, 3), bf16_of(127));
            assert_eq!(at_patch(0, 0, 1, py, 3), bf16_of(127));
            assert_eq!(at_patch(0, 0, 2, py, 3), bf16_of(127));
        }
        assert_eq!(at_patch(0, 0, 0, 6, 3), bf16_of(255));
        assert_eq!(at_patch(0, 0, 1, 6, 3), bf16_of(0));
        assert_eq!(at_patch(0, 0, 2, 6, 3), bf16_of(128));
        // Row 76 -> vh=5, py=6 (image); row 77 -> vh=5, py=7 (pad 127)
        assert_eq!(at_patch(5, 9, 0, 6, 13), bf16_of(255));
        assert_eq!(at_patch(5, 9, 0, 7, 13), bf16_of(127));
        assert_eq!(at_patch(5, 9, 1, 13, 13), bf16_of(127));

        // 2. max_wh_ratio equality (`width == max_wh_ratio * height`) takes direct resize (NO pad!),
        //    whereas strictly below (`width < max_wh_ratio * height`) takes ImageOps.pad!
        let make_solid = |w: u32, h: u32, rgb: [u8; 3]| {
            let mut buf = Vec::with_capacity((w * h * 4) as usize);
            for _ in 0..(w * h) {
                buf.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
            DecodedImage::from_rgba(w, h, buf, false).unwrap()
        };
        let cfg_r = DeepseekV41ImageConfig {
            max_wh_ratio: Some(2.0),
            ..cfg
        };
        // 100x50 -> best 112x56 -> wait, use 100x50? 100/50 == 2.0 == 112/56, so use 116x58 (2.0):
        // best_w = ceil(116/14)*14 = 126, best_h = ceil(58/14)*14 = 70 (ratio 1.8 != 2.0!)
        let eq_img = make_solid(116, 58, [255, 0, 0]);
        let eq_prep = preprocess_deepseek_v41_image(&eq_img, &cfg_r).unwrap();
        assert_eq!((eq_prep.plan.best_width, eq_prep.plan.best_height), (126, 70));
        // Direct resize fills row 0 with red (NO gray pad border!)
        assert_eq!(eq_prep.patches_bf16[0], bf16_of(255));
        assert_eq!(eq_prep.patches_bf16[14 * 14], bf16_of(0));

        // 115x58 (< 2.0 * 58 = 116) -> best 126x70 -> takes ImageOps.pad, so row 0 is gray (127)!
        let lt_img = make_solid(115, 58, [255, 0, 0]);
        let lt_prep = preprocess_deepseek_v41_image(&lt_img, &cfg_r).unwrap();
        assert_eq!((lt_prep.plan.best_width, lt_prep.plan.best_height), (126, 70));
        assert_eq!(lt_prep.patches_bf16[0], bf16_of(127));
        assert_eq!(lt_prep.patches_bf16[14 * 14], bf16_of(127));
        assert_eq!(lt_prep.patches_bf16[2 * 14 * 14], bf16_of(127));

        // 3. Exact [n_vit_h * n_vit_w, 3, 14, 14] patch layout with spatially unique pixels (aligned 28x42)
        let mut ramp = Vec::with_capacity(42 * 28 * 4);
        for y in 0..28u32 {
            for x in 0..42u32 {
                ramp.extend_from_slice(&[((x * 5) & 0xFF) as u8, ((y * 9) & 0xFF) as u8, (((x + y) * 3) & 0xFF) as u8, 255]);
            }
        }
        let ramp_img = DecodedImage::from_rgba(42, 28, ramp, false).unwrap();
        let ramp_prep = preprocess_deepseek_v41_image(&ramp_img, &cfg).unwrap();
        assert_eq!((ramp_prep.plan.n_vit_h, ramp_prep.plan.n_vit_w), (2, 3));
        assert_eq!(ramp_prep.patches_bf16.len(), 6 * 3 * 14 * 14);
        // Check every single element matches x.reshape(3,2,14,3,14).permute(1,3,0,2,4).reshape(6,3,14,14)
        for vh in 0..2usize {
            for vw in 0..3usize {
                for py in 0..14usize {
                    for px in 0..14usize {
                        let y = vh * 14 + py;
                        let x = vw * 14 + px;
                        let base = (((vh * 3 + vw) * 3) * 14 + py) * 14 + px;
                        assert_eq!(ramp_prep.patches_bf16[base], bf16_of(((x * 5) & 0xFF) as u8));
                        assert_eq!(ramp_prep.patches_bf16[base + 14 * 14], bf16_of(((y * 9) & 0xFF) as u8));
                        assert_eq!(ramp_prep.patches_bf16[base + 2 * 14 * 14], bf16_of((((x + y) * 3) & 0xFF) as u8));
                    }
                }
            }
        }
    }
}
