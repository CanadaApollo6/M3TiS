//! Clean-room Rust host wrappers for M3TiS `sm_86` native vision encoder kernels (`vision_ops.cu`).

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const VISION_OPS_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vision_ops.cubin"));

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum VisionAct {
    None = 0,
    GeluExact = 1,
    GeluPytorchTanh = 2,
}

pub struct VisionKernels {
    _module: CudaModule,
    layernorm_bf16: CudaFunction,
    bias_act_pad_bf16: CudaFunction,
    residual_add_bf16: CudaFunction,
    layerscale_add_bf16: CudaFunction,
    pos_embed_bilinear_add_bf16: CudaFunction,
    qkv_rope_qwen_bf16: CudaFunction,
    rope_inkling2_bf16: CudaFunction,
    attn_bidir_bf16: CudaFunction,
    f16_to_bf16: CudaFunction,
    pad_rows_bf16: CudaFunction,
}

impl VisionKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(VISION_OPS_CUBIN)?;
        Ok(Self {
            layernorm_bf16: module.function("m3tis_vision_layernorm_bf16")?,
            bias_act_pad_bf16: module.function("m3tis_vision_bias_act_pad_bf16")?,
            residual_add_bf16: module.function("m3tis_vision_residual_add_bf16")?,
            layerscale_add_bf16: module.function("m3tis_vision_layerscale_add_bf16")?,
            pos_embed_bilinear_add_bf16: module.function("m3tis_vision_pos_embed_bilinear_add_bf16")?,
            qkv_rope_qwen_bf16: module.function("m3tis_vision_qkv_rope_qwen_bf16")?,
            rope_inkling2_bf16: module.function("m3tis_vision_rope_inkling2_bf16")?,
            attn_bidir_bf16: module.function("m3tis_vision_attn_bidir_bf16")?,
            f16_to_bf16: module.function("m3tis_vision_f16_to_bf16")?,
            pad_rows_bf16: module.function("m3tis_vision_pad_rows_bf16")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut weight: CuDevicePtr,
        mut bias: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        d: usize,
        mut eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.layernorm_bf16
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bias_act_pad_bf16(
        &self,
        stream: &Stream,
        mut y: CuDevicePtr,
        mut bias: CuDevicePtr, // 0 = no bias
        rows: usize,
        valid_n: usize,
        stride_n: usize,
        act: VisionAct,
    ) -> Result<()> {
        let total = rows * stride_n;
        if total == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut vn_i = valid_n as i32;
        let mut sn_i = stride_n as i32;
        let mut act_i = act as i32;
        let mut args: [*mut c_void; 6] = [
            &mut y as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut vn_i as *mut _ as *mut c_void,
            &mut sn_i as *mut _ as *mut c_void,
            &mut act_i as *mut _ as *mut c_void,
        ];
        let blocks = ((total + 255) / 256) as u32;
        unsafe {
            self.bias_act_pad_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn residual_add_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut sub: CuDevicePtr,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut c_i = count as i32;
        let mut args: [*mut c_void; 3] = [
            &mut x as *mut _ as *mut c_void,
            &mut sub as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        let blocks = ((count + 255) / 256) as u32;
        unsafe {
            self.residual_add_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn layerscale_add_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut sub: CuDevicePtr,
        mut gamma: CuDevicePtr,
        rows: usize,
        d: usize,
    ) -> Result<()> {
        let total = rows * d;
        if total == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut sub as *mut _ as *mut c_void,
            &mut gamma as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        let blocks = ((total + 255) / 256) as u32;
        unsafe {
            self.layerscale_add_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pos_embed_bilinear_add_bf16(
        &self,
        stream: &Stream,
        mut hidden: CuDevicePtr,
        mut pos_table: CuDevicePtr,
        mut idx4: CuDevicePtr,
        mut wt4: CuDevicePtr,
        rows: usize,
        d: usize,
    ) -> Result<()> {
        let total = rows * d;
        if total == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 6] = [
            &mut hidden as *mut _ as *mut c_void,
            &mut pos_table as *mut _ as *mut c_void,
            &mut idx4 as *mut _ as *mut c_void,
            &mut wt4 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        let blocks = ((total + 255) / 256) as u32;
        unsafe {
            self.pos_embed_bilinear_add_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_rope_qwen_bf16(
        &self,
        stream: &Stream,
        mut qkv: CuDevicePtr,
        mut qkv_bias: CuDevicePtr,
        mut pos_hw: CuDevicePtr,
        mut q_out: CuDevicePtr,
        mut k_out: CuDevicePtr,
        mut v_out: CuDevicePtr,
        rows: usize,
        nh: usize,
        hd: usize,
        mut theta: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(hd <= 128 && hd % 4 == 0, "vision qkv_rope_qwen requires hd <= 128 && hd % 4 == 0");
        let mut r_i = rows as i32;
        let mut nh_i = nh as i32;
        let mut hd_i = hd as i32;
        let mut args: [*mut c_void; 10] = [
            &mut qkv as *mut _ as *mut c_void,
            &mut qkv_bias as *mut _ as *mut c_void,
            &mut pos_hw as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut k_out as *mut _ as *mut c_void,
            &mut v_out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qkv_rope_qwen_bf16
                .launch((rows as u32, nh as u32, 1), (hd as u32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_inkling2_bf16(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut k: CuDevicePtr,
        mut pos_hw: CuDevicePtr,
        rows: usize,
        nh: usize,
        hd: usize,
        mut theta: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(hd <= 128 && hd % 4 == 0, "vision rope_inkling2 requires hd <= 128 && hd % 4 == 0");
        let mut r_i = rows as i32;
        let mut nh_i = nh as i32;
        let mut hd_i = hd as i32;
        let mut args: [*mut c_void; 7] = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut pos_hw as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rope_inkling2_bf16.launch(
                (rows as u32, nh as u32, 1),
                ((hd / 2) as u32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_bidir_bf16(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut k: CuDevicePtr,
        mut v: CuDevicePtr,
        mut out: CuDevicePtr,
        seg_start: usize,
        seg_len: usize,
        nh: usize,
        hd: usize,
        mut scale: f32,
    ) -> Result<()> {
        if seg_len == 0 {
            return Ok(());
        }
        assert!(hd > 0 && hd <= 128, "vision attn_bidir requires 1 <= hd <= 128");
        let mut ss_i = seg_start as i32;
        let mut sl_i = seg_len as i32;
        let mut nh_i = nh as i32;
        let mut hd_i = hd as i32;
        let mut args: [*mut c_void; 9] = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut ss_i as *mut _ as *mut c_void,
            &mut sl_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
        ];
        let gx = ((seg_len + 3) / 4) as u32;
        unsafe {
            self.attn_bidir_bf16
                .launch((gx, nh as u32, 1), (32, 4, 1), 0, stream, &mut args)
        }
    }

    pub fn f16_to_bf16(
        &self,
        stream: &Stream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut c_i = count as i32;
        let mut args: [*mut c_void; 3] = [
            &mut src as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        let blocks = ((count + 255) / 256) as u32;
        unsafe {
            self.f16_to_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn pad_rows_bf16(
        &self,
        stream: &Stream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        rows: usize,
        src_k: usize,
        dst_k: usize,
    ) -> Result<()> {
        let total = rows * dst_k;
        if total == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut sk_i = src_k as i32;
        let mut dk_i = dst_k as i32;
        let mut args: [*mut c_void; 5] = [
            &mut src as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut sk_i as *mut _ as *mut c_void,
            &mut dk_i as *mut _ as *mut c_void,
        ];
        let blocks = ((total + 255) / 256) as u32;
        unsafe {
            self.pad_rows_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn upload_bf16(ctx: &Arc<CudaContext>, stream: &Stream, data: &[u16]) -> crate::DeviceBuf {
        let buf = ctx.alloc_device(data.len() * 2).unwrap();
        unsafe {
            stream
                .htod_async(buf.ptr(), data.as_ptr() as *const u8, data.len() * 2)
                .unwrap();
        }
        buf
    }

    fn download_bf16(stream: &Stream, buf: &crate::DeviceBuf, n: usize) -> Vec<u16> {
        let mut out = vec![0u16; n];
        unsafe {
            stream
                .dtoh_async(out.as_mut_ptr() as *mut u8, buf.ptr(), n * 2)
                .unwrap();
        }
        stream.synchronize().unwrap();
        out
    }

    #[test]
    fn gpu_vision_layernorm_and_layerscale_fp64_parity() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let vis = VisionKernels::load(&ctx).unwrap();

        let (rows, d) = (17usize, 1152usize);
        let x: Vec<u16> = (0..rows * d)
            .map(|i| f32_to_bf16((((i * 37) % 101) as f32 - 50.0) * 0.05))
            .collect();
        let w: Vec<u16> = (0..d)
            .map(|i| f32_to_bf16(0.7 + ((i * 13) % 29) as f32 * 0.02))
            .collect();
        let b: Vec<u16> = (0..d)
            .map(|i| f32_to_bf16(((i * 17) % 31) as f32 * 0.01 - 0.15))
            .collect();
        let d_x = upload_bf16(&ctx, &stream, &x);
        let d_w = upload_bf16(&ctx, &stream, &w);
        let d_b = upload_bf16(&ctx, &stream, &b);
        let d_out = ctx.alloc_device(rows * d * 2).unwrap();

        vis.layernorm_bf16(&stream, d_x.ptr(), d_w.ptr(), d_b.ptr(), d_out.ptr(), rows, d, 1e-6)
            .unwrap();
        let got = download_bf16(&stream, &d_out, rows * d);

        let mut max_err = 0.0f64;
        for r in 0..rows {
            let mut mean = 0.0f64;
            for c in 0..d {
                mean += bf16_to_f32(x[r * d + c]) as f64;
            }
            mean /= d as f64;
            let mut var = 0.0f64;
            for c in 0..d {
                let dv = bf16_to_f32(x[r * d + c]) as f64 - mean;
                var += dv * dv;
            }
            let inv_std = 1.0 / (var / d as f64 + 1e-6).sqrt();
            for c in 0..d {
                let ref_v = (bf16_to_f32(x[r * d + c]) as f64 - mean) * inv_std
                    * bf16_to_f32(w[c]) as f64
                    + bf16_to_f32(b[c]) as f64;
                let err = (bf16_to_f32(got[r * d + c]) as f64 - ref_v).abs();
                max_err = max_err.max(err);
            }
        }
        assert!(max_err < 2e-2, "layernorm max_err={max_err}");

        // LayerScale residual add parity
        vis.layerscale_add_bf16(&stream, d_out.ptr(), d_x.ptr(), d_w.ptr(), rows, d)
            .unwrap();
        let got_ls = download_bf16(&stream, &d_out, rows * d);
        let mut ls_err = 0.0f64;
        for r in 0..rows {
            for c in 0..d {
                let ref_v = bf16_to_f32(got[r * d + c]) as f64
                    + bf16_to_f32(w[c]) as f64 * bf16_to_f32(x[r * d + c]) as f64;
                ls_err = ls_err.max((bf16_to_f32(got_ls[r * d + c]) as f64 - ref_v).abs());
            }
        }
        assert!(ls_err < 3e-2, "layerscale max_err={ls_err}");
    }

    #[test]
    fn gpu_vision_rope_2d_qwen_and_inkling2_fp64_parity() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let vis = VisionKernels::load(&ctx).unwrap();

        // 1. Qwen3.5 2D RoPE (hd=72, nh=16, (H,W), rotate_half)
        let (rows, nh, hd) = (12usize, 16usize, 72usize);
        let dim = nh * hd;
        let qkv: Vec<u16> = (0..rows * 3 * dim)
            .map(|i| f32_to_bf16((((i * 29) % 83) as f32 - 41.0) * 0.03))
            .collect();
        let bias: Vec<u16> = (0..3 * dim)
            .map(|i| f32_to_bf16((((i * 11) % 47) as f32 - 23.0) * 0.01))
            .collect();
        let mut pos_hw = Vec::with_capacity(rows * 2);
        for r in 0..rows {
            pos_hw.push((r / 4) as i32);
            pos_hw.push((r % 4) as i32);
        }
        let d_qkv = upload_bf16(&ctx, &stream, &qkv);
        let d_bias = upload_bf16(&ctx, &stream, &bias);
        let d_pos = ctx.alloc_device(pos_hw.len() * 4).unwrap();
        unsafe {
            stream
                .htod_async(d_pos.ptr(), pos_hw.as_ptr() as *const u8, pos_hw.len() * 4)
                .unwrap();
        }
        let d_q = ctx.alloc_device(rows * dim * 2).unwrap();
        let d_k = ctx.alloc_device(rows * dim * 2).unwrap();
        let d_v = ctx.alloc_device(rows * dim * 2).unwrap();
        vis.qkv_rope_qwen_bf16(
            &stream,
            d_qkv.ptr(),
            d_bias.ptr(),
            d_pos.ptr(),
            d_q.ptr(),
            d_k.ptr(),
            d_v.ptr(),
            rows,
            nh,
            hd,
            10_000.0,
        )
        .unwrap();
        let got_q = download_bf16(&stream, &d_q, rows * dim);
        let half = hd / 2;
        let qtr = hd / 4;
        let mut max_err = 0.0f64;
        for r in 0..rows {
            for h in 0..nh {
                let mut q0 = vec![0.0f64; hd];
                for d in 0..hd {
                    let col = h * hd + d;
                    let sum = bf16_to_f32(qkv[r * 3 * dim + col]) + bf16_to_f32(bias[col]);
                    q0[d] = bf16_to_f32(f32_to_bf16(sum)) as f64;
                }
                for d in 0..hd {
                    let ih = if d < half { d } else { d - half };
                    let axis = if ih < qtr { 0 } else { 1 };
                    let kf = if ih < qtr { ih } else { ih - qtr };
                    let inv_f = 1.0 / (10_000.0f64.powf(2.0 * kf as f64 / half as f64));
                    let ang = pos_hw[r * 2 + axis] as f64 * inv_f;
                    let (s, c) = ang.sin_cos();
                    let ref_v = if d < half {
                        q0[d] * c - q0[d + half] * s
                    } else {
                        q0[d] * c + q0[d - half] * s
                    };
                    let got_v = bf16_to_f32(got_q[(r * nh + h) * hd + d]) as f64;
                    max_err = max_err.max((got_v - ref_v).abs());
                }
            }
        }
        assert!(max_err < 1.5e-2, "qwen 2d rope max_err={max_err}");

        // 2. Inkling-2 2D RoPE (hd=64, nh=16, (W,H) order, rotate_pairwise, CLS=(0,0) + 1-indexed)
        let (rows2, nh2, hd2) = (10usize, 16usize, 64usize);
        let dim2 = nh2 * hd2;
        let q2: Vec<u16> = (0..rows2 * dim2)
            .map(|i| f32_to_bf16((((i * 31) % 79) as f32 - 39.0) * 0.03))
            .collect();
        let k2 = q2.clone();
        let mut pos2 = vec![0i32; rows2 * 2]; // row 0 is CLS (0,0)
        for r in 1..rows2 {
            pos2[r * 2] = ((r - 1) / 3 + 1) as i32;
            pos2[r * 2 + 1] = ((r - 1) % 3 + 1) as i32;
        }
        let d_q2 = upload_bf16(&ctx, &stream, &q2);
        let d_k2 = upload_bf16(&ctx, &stream, &k2);
        let d_p2 = ctx.alloc_device(pos2.len() * 4).unwrap();
        unsafe {
            stream
                .htod_async(d_p2.ptr(), pos2.as_ptr() as *const u8, pos2.len() * 4)
                .unwrap();
        }
        vis.rope_inkling2_bf16(&stream, d_q2.ptr(), d_k2.ptr(), d_p2.ptr(), rows2, nh2, hd2, 10_000.0)
            .unwrap();
        let got_q2 = download_bf16(&stream, &d_q2, rows2 * dim2);
        let mut err2 = 0.0f64;
        for r in 0..rows2 {
            for h in 0..nh2 {
                for p in 0..32 {
                    let axis = if p < 16 { 1 } else { 0 };
                    let kf = if p < 16 { p } else { p - 16 };
                    let inv_f = 1.0 / (10_000.0f64.powf(2.0 * kf as f64 / 32.0));
                    let ang = pos2[r * 2 + axis] as f64 * inv_f;
                    let (s, c) = ang.sin_cos();
                    let base = (r * nh2 + h) * hd2 + 2 * p;
                    let x0 = bf16_to_f32(q2[base]) as f64;
                    let x1 = bf16_to_f32(q2[base + 1]) as f64;
                    let r0 = x0 * c - x1 * s;
                    let r1 = x0 * s + x1 * c;
                    err2 = err2.max((bf16_to_f32(got_q2[base]) as f64 - r0).abs());
                    err2 = err2.max((bf16_to_f32(got_q2[base + 1]) as f64 - r1).abs());
                }
            }
        }
        assert!(err2 < 1.5e-2, "inkling2 2d rope max_err={err2}");
    }

    #[test]
    fn gpu_vision_attn_bidir_hd72_and_hd64_fp64_parity() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let vis = VisionKernels::load(&ctx).unwrap();

        for (nh, hd, segs) in [
            (16usize, 72usize, vec![(0usize, 37usize), (37, 68)]),
            (16usize, 64usize, vec![(0usize, 41usize), (41, 65)]),
        ] {
            let total: usize = segs.iter().map(|s| s.1).sum();
            let dim = nh * hd;
            let mk = |salt: usize| -> Vec<u16> {
                (0..total * dim)
                    .map(|i| f32_to_bf16((((i * 41 + salt) % 97) as f32 - 48.0) * 0.04))
                    .collect()
            };
            let q = mk(3);
            let k = mk(19);
            let v = mk(53);
            let d_q = upload_bf16(&ctx, &stream, &q);
            let d_k = upload_bf16(&ctx, &stream, &k);
            let d_v = upload_bf16(&ctx, &stream, &v);
            let d_o = ctx.alloc_device(total * dim * 2).unwrap();
            let scale = 1.0f32 / (hd as f32).sqrt();

            for &(s0, slen) in &segs {
                vis.attn_bidir_bf16(&stream, d_q.ptr(), d_k.ptr(), d_v.ptr(), d_o.ptr(), s0, slen, nh, hd, scale)
                    .unwrap();
            }
            let got = download_bf16(&stream, &d_o, total * dim);

            let mut max_err = 0.0f64;
            for &(s0, slen) in &segs {
                for h in 0..nh {
                    for qr in 0..slen {
                        let mut scores = vec![0.0f64; slen];
                        let mut mx = f64::NEG_INFINITY;
                        for kr in 0..slen {
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                let qv = bf16_to_f32(q[((s0 + qr) * nh + h) * hd + d]) as f64;
                                let kv = bf16_to_f32(k[((s0 + kr) * nh + h) * hd + d]) as f64;
                                dot += qv * kv;
                            }
                            scores[kr] = dot * scale as f64;
                            mx = mx.max(scores[kr]);
                        }
                        let mut lsum = 0.0f64;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            lsum += *s;
                        }
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for kr in 0..slen {
                                let vv = bf16_to_f32(v[((s0 + kr) * nh + h) * hd + d]) as f64;
                                acc += (scores[kr] / lsum) * vv;
                            }
                            let g = bf16_to_f32(got[((s0 + qr) * nh + h) * hd + d]) as f64;
                            max_err = max_err.max((g - acc).abs());
                        }
                    }
                }
            }
            assert!(max_err < 1.5e-2, "vision bidir attn hd={hd} max_err={max_err}");
        }
    }
}
