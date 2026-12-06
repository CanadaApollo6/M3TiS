//! Clean-room Rust host wrappers for runtime-parameterized DFlash v1 & DFlash2 CUDA kernels (`dflash_gen.cu`).

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const DFLASH_GEN_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dflash_gen.cubin"));

pub struct DFlashGenKernels {
    _module: CudaModule,
    rmsnorm: CudaFunction,
    add_bf16: CudaFunction,
    ctx_kv: CudaFunction,
    block_qk_rope: CudaFunction,
    conv: CudaFunction,
    attn_part: CudaFunction,
    attn_merge: CudaFunction,
    top16_part_f32: CudaFunction,
    top16_merge_f32: CudaFunction,
}

impl DFlashGenKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(DFLASH_GEN_CUBIN)?;
        Ok(Self {
            rmsnorm: module.function("m3tis_dfg_rmsnorm")?,
            add_bf16: module.function("m3tis_dfg_add_bf16")?,
            ctx_kv: module.function("m3tis_dfg_ctx_kv")?,
            block_qk_rope: module.function("m3tis_dfg_block_qk_rope")?,
            conv: module.function("m3tis_dfg_conv")?,
            attn_part: module.function("m3tis_dfg_attn_part")?,
            attn_merge: module.function("m3tis_dfg_attn_merge")?,
            top16_part_f32: module.function("m3tis_dfg_top16_part_f32")?,
            top16_merge_f32: module.function("m3tis_dfg_top16_merge_f32")?,
            _module: module,
        })
    }

    pub fn rmsnorm(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        dim: usize,
        mut eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut args: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.rmsnorm.launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    pub fn add_bf16(
        &self,
        stream: &Stream,
        mut dst: CuDevicePtr,
        mut src: CuDevicePtr,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_i = n as i64;
        let mut args: [*mut c_void; 3] = [
            &mut dst as *mut _ as *mut c_void,
            &mut src as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        let gx = ((n + 255) / 256) as u32;
        unsafe { self.add_bf16.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ctx_kv(
        &self,
        stream: &Stream,
        k_in: CuDevicePtr,
        v_in: CuDevicePtr,
        kn: CuDevicePtr,
        ring_k: CuDevicePtr,
        ring_v: CuDevicePtr,
        rows: usize,
        kvh: usize,
        ring_cap: usize,
        pos0: i64,
        eps: f32,
        theta: f32,
    ) -> Result<()> {
        self.ctx_kv_strided_ctrl(
            stream, k_in, v_in, kn, ring_k, ring_v, rows, kvh, ring_cap, pos0, eps, theta, kvh * 128, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ctx_kv_strided_ctrl(
        &self,
        stream: &Stream,
        mut k_in: CuDevicePtr,
        mut v_in: CuDevicePtr,
        mut kn: CuDevicePtr,
        mut ring_k: CuDevicePtr,
        mut ring_v: CuDevicePtr,
        rows: usize,
        kvh: usize,
        ring_cap: usize,
        mut pos0: i64,
        mut eps: f32,
        mut theta: f32,
        kv_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        // Prevent parallel write races on `p % ring_cap` when `rows > ring_cap`:
        // only the last `ring_cap` consecutive rows survive in the ring buffer.
        if rows > ring_cap {
            assert_eq!(ctrl_ptr, 0, "ctx_kv_strided_ctrl requires rows <= ring_cap in graph mode");
            let skip = rows - ring_cap;
            let row_bytes = (kv_stride * 2) as u64;
            k_in += skip as u64 * row_bytes;
            v_in += skip as u64 * row_bytes;
            pos0 += skip as i64;
        }
        let eff_rows = rows.min(ring_cap);
        let mut kvh_i = kvh as i32;
        let mut rc_i = ring_cap as i32;
        let mut kvs_i = kv_stride as i32;
        let mut args: [*mut c_void; 12] = [
            &mut k_in as *mut _ as *mut c_void,
            &mut v_in as *mut _ as *mut c_void,
            &mut kn as *mut _ as *mut c_void,
            &mut ring_k as *mut _ as *mut c_void,
            &mut ring_v as *mut _ as *mut c_void,
            &mut kvh_i as *mut _ as *mut c_void,
            &mut rc_i as *mut _ as *mut c_void,
            &mut pos0 as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
            &mut kvs_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx_kv.launch((eff_rows as u32, kvh as u32, 1), (64, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn block_qk_rope(
        &self,
        stream: &Stream,
        q_in: CuDevicePtr,
        k_in: CuDevicePtr,
        qn: CuDevicePtr,
        kn: CuDevicePtr,
        rows: usize,
        qh: usize,
        kvh: usize,
        pos0: i64,
        eps: f32,
        theta: f32,
        q_out: CuDevicePtr,
        k_out: CuDevicePtr,
    ) -> Result<()> {
        self.block_qk_rope_strided_ctrl(
            stream, q_in, k_in, qn, kn, rows, qh, kvh, pos0, eps, theta, q_out, k_out, qh * 128, kvh * 128, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn block_qk_rope_strided_ctrl(
        &self,
        stream: &Stream,
        mut q_in: CuDevicePtr,
        mut k_in: CuDevicePtr,
        mut qn: CuDevicePtr,
        mut kn: CuDevicePtr,
        rows: usize,
        qh: usize,
        kvh: usize,
        mut pos0: i64,
        mut eps: f32,
        mut theta: f32,
        mut q_out: CuDevicePtr,
        mut k_out: CuDevicePtr,
        q_in_stride: usize,
        k_in_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut qh_i = qh as i32;
        let mut kvh_i = kvh as i32;
        let mut qis_i = q_in_stride as i32;
        let mut kis_i = k_in_stride as i32;
        let mut args: [*mut c_void; 14] = [
            &mut q_in as *mut _ as *mut c_void,
            &mut k_in as *mut _ as *mut c_void,
            &mut qn as *mut _ as *mut c_void,
            &mut kn as *mut _ as *mut c_void,
            &mut qh_i as *mut _ as *mut c_void,
            &mut kvh_i as *mut _ as *mut c_void,
            &mut pos0 as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut k_out as *mut _ as *mut c_void,
            &mut qis_i as *mut _ as *mut c_void,
            &mut kis_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.block_qk_rope.launch(
                (rows as u32, (qh + kvh) as u32, 1),
                (64, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &self,
        stream: &Stream,
        mut z: CuDevicePtr,
        mut dyn_w: CuDevicePtr,
        mut which: i32,
        mut base: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        dim: usize,
        group_size: usize,
        block_size: usize,
        add: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut d_i = dim as i32;
        let mut gs_i = group_size as i32;
        let mut bs_i = block_size as i32;
        let mut add_i: i32 = if add { 1 } else { 0 };
        let mut args: [*mut c_void; 9] = [
            &mut z as *mut _ as *mut c_void,
            &mut dyn_w as *mut _ as *mut c_void,
            &mut which as *mut _ as *mut c_void,
            &mut base as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut gs_i as *mut _ as *mut c_void,
            &mut bs_i as *mut _ as *mut c_void,
            &mut add_i as *mut _ as *mut c_void,
        ];
        let gy = ((dim + 255) / 256) as u32;
        unsafe { self.conv.launch((rows as u32, gy, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        kb: CuDevicePtr,
        vb: CuDevicePtr,
        ring_k: CuDevicePtr,
        ring_v: CuDevicePtr,
        rows: usize,
        qh: usize,
        kvh: usize,
        ring_cap: usize,
        sliding_win: usize,
        is_causal: bool,
        start_pos: i64,
        from_pos: i64,
        scale: f32,
        pm: CuDevicePtr,
        pl: CuDevicePtr,
        pacc: CuDevicePtr,
        out: CuDevicePtr,
    ) -> Result<()> {
        self.attn_strided_ctrl(
            stream, q, kb, vb, ring_k, ring_v, rows, qh, kvh, ring_cap, sliding_win, is_causal,
            start_pos, from_pos, scale, pm, pl, pacc, out, kvh * 128, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_strided_ctrl(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut kb: CuDevicePtr,
        mut vb: CuDevicePtr,
        mut ring_k: CuDevicePtr,
        mut ring_v: CuDevicePtr,
        rows: usize,
        qh: usize,
        kvh: usize,
        ring_cap: usize,
        sliding_win: usize,
        is_causal: bool,
        mut start_pos: i64,
        mut from_pos: i64,
        mut scale: f32,
        mut pm: CuDevicePtr,
        mut pl: CuDevicePtr,
        mut pacc: CuDevicePtr,
        mut out: CuDevicePtr,
        vb_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut m_i = rows as i32;
        let mut qh_i = qh as i32;
        let mut kvh_i = kvh as i32;
        let mut rc_i = ring_cap as i32;
        let mut sw_i = sliding_win as i32;
        let mut causal_i: i32 = if is_causal { 1 } else { 0 };
        let mut vbs_i = vb_stride as i32;
        {
            let mut args: [*mut c_void; 19] = [
                &mut q as *mut _ as *mut c_void,
                &mut kb as *mut _ as *mut c_void,
                &mut vb as *mut _ as *mut c_void,
                &mut ring_k as *mut _ as *mut c_void,
                &mut ring_v as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut qh_i as *mut _ as *mut c_void,
                &mut kvh_i as *mut _ as *mut c_void,
                &mut rc_i as *mut _ as *mut c_void,
                &mut sw_i as *mut _ as *mut c_void,
                &mut causal_i as *mut _ as *mut c_void,
                &mut start_pos as *mut _ as *mut c_void,
                &mut from_pos as *mut _ as *mut c_void,
                &mut scale as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut vbs_i as *mut _ as *mut c_void,
                &mut ctrl_ptr as *mut _ as *mut c_void,
            ];
            let gqa = qh / kvh;
            assert!(kvh > 0 && qh % kvh == 0, "DFlash attn requires qh ({qh}) % kvh ({kvh}) == 0");
            let gqa_tiles = (gqa + 3) / 4;
            let gz = ((rows + 7) / 8) as u32;
            unsafe {
                self.attn_part
                    .launch(((kvh * gqa_tiles) as u32, 16, gz), (256, 1, 1), 0, stream, &mut args)?;
            }
        }
        {
            let mut args: [*mut c_void; 5] = [
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut qh_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.attn_merge
                    .launch((rows as u32, qh as u32, 1), (128, 1, 1), 0, stream, &mut args)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn top16_f32(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        vocab: usize,
        rows: usize,
        mut pv: CuDevicePtr,
        mut pi: CuDevicePtr,
        mut out_ids: CuDevicePtr,
        mut out_vals: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let chunks = (vocab + 4095) / 4096;
        assert!(chunks <= 64, "vocab {vocab} exceeds 262,144 top16 limit");
        let mut cols_i = vocab as i32;
        let mut ch_i = chunks as i32;
        {
            let mut args: [*mut c_void; 4] = [
                &mut logits as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
            ];
            unsafe {
                self.top16_part_f32.launch(
                    (rows as u32, chunks as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }
        {
            let mut args: [*mut c_void; 5] = [
                &mut pv as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
                &mut ch_i as *mut _ as *mut c_void,
                &mut out_ids as *mut _ as *mut c_void,
                &mut out_vals as *mut _ as *mut c_void,
            ];
            unsafe {
                self.top16_merge_f32
                    .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(v: f32) -> u16 {
        let b = v.to_bits();
        let lsb = (b >> 16) & 1;
        ((b.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    fn bf16_to_f32(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    fn lcg_f32(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*seed >> 40) as u32) as f32 / (1u32 << 24) as f32;
        u * 2.0 - 1.0
    }

    fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-18)
    }

    #[test]
    fn gpu_dflash_gen_kernels_match_cpu_reference() {
        let ctx = CudaContext::new(0).expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let k = DFlashGenKernels::load(&ctx).expect("load dflash_gen");
        let mut seed = 0xD1F1_A542_2026u64;

        // 1. Standard Qwen3 RMSNorm (NO +1.0) & Dynamic 2-tap Conv (D=3072, group=16, block=16)
        {
            let (rows, dim, gs, bs) = (16usize, 3072usize, 16usize, 16usize);
            let groups = dim / gs;
            let x_bf: Vec<u16> = (0..rows * dim).map(|_| f32_to_bf16(lcg_f32(&mut seed))).collect();
            let w_bf: Vec<u16> = (0..dim).map(|_| f32_to_bf16(1.0 + 0.2 * lcg_f32(&mut seed))).collect();
            let eps = 1e-6f32;

            let d_x = ctx.alloc_device(x_bf.len() * 2).unwrap();
            let d_w = ctx.alloc_device(w_bf.len() * 2).unwrap();
            let d_out = ctx.alloc_device(x_bf.len() * 2).unwrap();
            unsafe {
                stream.htod_async(d_x.ptr(), x_bf.as_ptr() as *const u8, x_bf.len() * 2).unwrap();
                stream.htod_async(d_w.ptr(), w_bf.as_ptr() as *const u8, w_bf.len() * 2).unwrap();
            }
            k.rmsnorm(&stream, d_x.ptr(), d_w.ptr(), d_out.ptr(), rows, dim, eps).unwrap();
            let mut got_bf = vec![0u16; rows * dim];
            unsafe {
                stream.dtoh_async(got_bf.as_mut_ptr() as *mut u8, d_out.ptr(), got_bf.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();

            let mut ref_f = vec![0.0f32; rows * dim];
            for r in 0..rows {
                let mut sq = 0.0f64;
                for c in 0..dim {
                    let v = bf16_to_f32(x_bf[r * dim + c]) as f64;
                    sq += v * v;
                }
                let inv = 1.0 / (sq / dim as f64 + eps as f64).sqrt();
                for c in 0..dim {
                    let v = bf16_to_f32(x_bf[r * dim + c]) as f64;
                    ref_f[r * dim + c] = (v * inv * bf16_to_f32(w_bf[c]) as f64) as f32;
                }
            }
            let got_f: Vec<f32> = got_bf.iter().map(|&u| bf16_to_f32(u)).collect();
            let cs = cos_sim(&got_f, &ref_f);
            assert!(cs > 0.99995, "rmsnorm cos_sim={cs}");

            // Dynamic 2-tap grouped conv (which=1, add=true)
            let dyn_bf: Vec<u16> = (0..rows * 4 * groups)
                .map(|_| f32_to_bf16(0.25 * lcg_f32(&mut seed)))
                .collect();
            let base_bf: Vec<u16> = (0..2 * dim).map(|_| f32_to_bf16(0.5 * lcg_f32(&mut seed))).collect();
            let init_bf: Vec<u16> = (0..rows * dim).map(|_| f32_to_bf16(lcg_f32(&mut seed))).collect();
            let d_dyn = ctx.alloc_device(dyn_bf.len() * 2).unwrap();
            let d_base = ctx.alloc_device(base_bf.len() * 2).unwrap();
            let d_dst = ctx.alloc_device(init_bf.len() * 2).unwrap();
            unsafe {
                stream.htod_async(d_dyn.ptr(), dyn_bf.as_ptr() as *const u8, dyn_bf.len() * 2).unwrap();
                stream.htod_async(d_base.ptr(), base_bf.as_ptr() as *const u8, base_bf.len() * 2).unwrap();
                stream.htod_async(d_dst.ptr(), init_bf.as_ptr() as *const u8, init_bf.len() * 2).unwrap();
            }
            k.conv(&stream, d_x.ptr(), d_dyn.ptr(), 1, d_base.ptr(), d_dst.ptr(), rows, dim, gs, bs, true)
                .unwrap();
            let mut got_c = vec![0u16; rows * dim];
            unsafe {
                stream.dtoh_async(got_c.as_mut_ptr() as *mut u8, d_dst.ptr(), got_c.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();

            let mut ref_c = vec![0.0f32; rows * dim];
            for r in 0..rows {
                let t = r % bs;
                for c in 0..dim {
                    let g = c / gs;
                    let dr_off = r * 4 * groups + 2 * groups;
                    let mut y = (bf16_to_f32(base_bf[c]) + bf16_to_f32(dyn_bf[dr_off + g]))
                        * bf16_to_f32(x_bf[r * dim + c]);
                    if t > 0 {
                        y += (bf16_to_f32(base_bf[dim + c]) + bf16_to_f32(dyn_bf[dr_off + groups + g]))
                            * bf16_to_f32(x_bf[(r - 1) * dim + c]);
                    }
                    ref_c[r * dim + c] = bf16_to_f32(init_bf[r * dim + c]) + y;
                }
            }
            let got_cf: Vec<f32> = got_c.iter().map(|&u| bf16_to_f32(u)).collect();
            let cs_c = cos_sim(&got_cf, &ref_c);
            assert!(cs_c > 0.99995, "conv cos_sim={cs_c}");
        }

        // 2. ctx_kv + block_qk_rope + attn (M=16, QH=32, KVH=8, HD=128, ring wrap + sliding & full window)
        {
            let (n_ctx, m, qh, kvh, hd, ring_cap) = (37usize, 16usize, 32usize, 8usize, 128usize, 32usize);
            let q_dim = qh * hd;
            let kv_dim = kvh * hd;
            let eps = 1e-6f32;
            let theta = 10_000_000.0f32;
            let scale = 1.0f32 / (hd as f32).sqrt();

            let ck_bf: Vec<u16> = (0..n_ctx * kv_dim).map(|_| f32_to_bf16(0.5 * lcg_f32(&mut seed))).collect();
            let cv_bf: Vec<u16> = (0..n_ctx * kv_dim).map(|_| f32_to_bf16(0.5 * lcg_f32(&mut seed))).collect();
            let q_bf: Vec<u16> = (0..m * q_dim).map(|_| f32_to_bf16(0.5 * lcg_f32(&mut seed))).collect();
            let kb_bf: Vec<u16> = (0..m * kv_dim).map(|_| f32_to_bf16(0.5 * lcg_f32(&mut seed))).collect();
            let vb_bf: Vec<u16> = (0..m * kv_dim).map(|_| f32_to_bf16(0.5 * lcg_f32(&mut seed))).collect();
            let qn_bf: Vec<u16> = (0..hd).map(|_| f32_to_bf16(1.0 + 0.1 * lcg_f32(&mut seed))).collect();
            let kn_bf: Vec<u16> = (0..hd).map(|_| f32_to_bf16(1.0 + 0.1 * lcg_f32(&mut seed))).collect();

            let d_ck = ctx.alloc_device(ck_bf.len() * 2).unwrap();
            let d_cv = ctx.alloc_device(cv_bf.len() * 2).unwrap();
            let d_rk = ctx.alloc_device(ring_cap * kv_dim * 2).unwrap();
            let d_rv = ctx.alloc_device(ring_cap * kv_dim * 2).unwrap();
            let d_q = ctx.alloc_device(q_bf.len() * 2).unwrap();
            let d_kb = ctx.alloc_device(kb_bf.len() * 2).unwrap();
            let d_vb = ctx.alloc_device(vb_bf.len() * 2).unwrap();
            let d_qn = ctx.alloc_device(qn_bf.len() * 2).unwrap();
            let d_kn = ctx.alloc_device(kn_bf.len() * 2).unwrap();
            let d_pm = ctx.alloc_device(m * qh * 16 * 4).unwrap();
            let d_pl = ctx.alloc_device(m * qh * 16 * 4).unwrap();
            let d_pacc = ctx.alloc_device(m * qh * 16 * hd * 4).unwrap();
            let d_att = ctx.alloc_device(m * q_dim * 2).unwrap();
            unsafe {
                stream.htod_async(d_ck.ptr(), ck_bf.as_ptr() as *const u8, ck_bf.len() * 2).unwrap();
                stream.htod_async(d_cv.ptr(), cv_bf.as_ptr() as *const u8, cv_bf.len() * 2).unwrap();
                stream.htod_async(d_q.ptr(), q_bf.as_ptr() as *const u8, q_bf.len() * 2).unwrap();
                stream.htod_async(d_kb.ptr(), kb_bf.as_ptr() as *const u8, kb_bf.len() * 2).unwrap();
                stream.htod_async(d_vb.ptr(), vb_bf.as_ptr() as *const u8, vb_bf.len() * 2).unwrap();
                stream.htod_async(d_qn.ptr(), qn_bf.as_ptr() as *const u8, qn_bf.len() * 2).unwrap();
                stream.htod_async(d_kn.ptr(), kn_bf.as_ptr() as *const u8, kn_bf.len() * 2).unwrap();
            }
            k.ctx_kv(&stream, d_ck.ptr(), d_cv.ptr(), d_kn.ptr(), d_rk.ptr(), d_rv.ptr(), n_ctx, kvh, ring_cap, 0, eps, theta).unwrap();
            k.block_qk_rope(&stream, d_q.ptr(), d_kb.ptr(), d_qn.ptr(), d_kn.ptr(), m, qh, kvh, n_ctx as i64, eps, theta, d_q.ptr(), d_kb.ptr()).unwrap();

            // CPU FP64 helper for norm + rope
            let norm_rope = |src: &[u16], w: &[u16], pos: usize| -> Vec<f64> {
                let mut sq = 0.0f64;
                for i in 0..hd {
                    let v = bf16_to_f32(src[i]) as f64;
                    sq += v * v;
                }
                let inv = 1.0 / (sq / hd as f64 + eps as f64).sqrt();
                let mut out = vec![0.0f64; hd];
                for i in 0..64 {
                    let na = bf16_to_f32(src[i]) as f64 * inv * bf16_to_f32(w[i]) as f64;
                    let nb = bf16_to_f32(src[i + 64]) as f64 * inv * bf16_to_f32(w[i + 64]) as f64;
                    let ang = (pos as f64) / (theta as f64).powf((2 * i) as f64 / 128.0);
                    let (s, c) = ang.sin_cos();
                    out[i] = na * c - nb * s;
                    out[i + 64] = nb * c + na * s;
                }
                out
            };

            let mut cpu_rk = vec![vec![0.0f64; kv_dim]; ring_cap];
            let mut cpu_rv = vec![vec![0.0f64; kv_dim]; ring_cap];
            for p in 0..n_ctx {
                let slot = p % ring_cap;
                for kh in 0..kvh {
                    let nr = norm_rope(&ck_bf[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd], &kn_bf, p);
                    cpu_rk[slot][kh * hd..(kh + 1) * hd].copy_from_slice(&nr);
                    for d in 0..hd {
                        cpu_rv[slot][kh * hd + d] = bf16_to_f32(cv_bf[p * kv_dim + kh * hd + d]) as f64;
                    }
                }
            }
            let mut cpu_q = vec![vec![0.0f64; q_dim]; m];
            let mut cpu_kb = vec![vec![0.0f64; kv_dim]; m];
            for r in 0..m {
                for h in 0..qh {
                    let nr = norm_rope(&q_bf[r * q_dim + h * hd..r * q_dim + (h + 1) * hd], &qn_bf, n_ctx + r);
                    cpu_q[r][h * hd..(h + 1) * hd].copy_from_slice(&nr);
                }
                for kh in 0..kvh {
                    let nr = norm_rope(&kb_bf[r * kv_dim + kh * hd..r * kv_dim + (kh + 1) * hd], &kn_bf, n_ctx + r);
                    cpu_kb[r][kh * hd..(kh + 1) * hd].copy_from_slice(&nr);
                }
            }

            for &(sliding_win, is_causal) in &[(24usize, true), (24usize, false), (0usize, false)] {
                k.attn(
                    &stream,
                    d_q.ptr(),
                    d_kb.ptr(),
                    d_vb.ptr(),
                    d_rk.ptr(),
                    d_rv.ptr(),
                    m,
                    qh,
                    kvh,
                    ring_cap,
                    sliding_win,
                    is_causal,
                    n_ctx as i64,
                    0,
                    scale,
                    d_pm.ptr(),
                    d_pl.ptr(),
                    d_pacc.ptr(),
                    d_att.ptr(),
                )
                .unwrap();
                let mut got_a = vec![0u16; m * q_dim];
                unsafe {
                    stream.dtoh_async(got_a.as_mut_ptr() as *mut u8, d_att.ptr(), got_a.len() * 2).unwrap();
                }
                stream.synchronize().unwrap();

                let gqa = qh / kvh;
                let mut ref_a = vec![0.0f32; m * q_dim];
                for j in 0..m {
                    let p = (n_ctx + j) as i64;
                    let mut lo = (n_ctx as i64 - ring_cap as i64).max(0);
                    if sliding_win > 0 {
                        lo = lo.max(p - (sliding_win as i64 - 1));
                    }
                    let lo = lo as usize;
                    let n_blk = if is_causal { j + 1 } else { m };
                    for h in 0..qh {
                        let kh = h / gqa;
                        let mut scores = Vec::new();
                        let mut vals: Vec<&[f64]> = Vec::new();
                        let mut vb_f64 = vec![vec![0.0f64; hd]; m];
                        for rb in 0..m {
                            for d in 0..hd {
                                vb_f64[rb][d] = bf16_to_f32(vb_bf[rb * kv_dim + kh * hd + d]) as f64;
                            }
                        }
                        for pos_c in lo..n_ctx {
                            let slot = pos_c % ring_cap;
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += cpu_q[j][h * hd + d] * cpu_rk[slot][kh * hd + d];
                            }
                            scores.push(dot * scale as f64);
                            vals.push(&cpu_rv[slot][kh * hd..(kh + 1) * hd]);
                        }
                        for rb in 0..n_blk {
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += cpu_q[j][h * hd + d] * cpu_kb[rb][kh * hd + d];
                            }
                            scores.push(dot * scale as f64);
                        }
                        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                        let sum: f64 = exps.iter().sum();
                        let n_c = n_ctx - lo;
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for t in 0..n_c {
                                acc += exps[t] * vals[t][d];
                            }
                            for rb in 0..n_blk {
                                acc += exps[n_c + rb] * vb_f64[rb][d];
                            }
                            ref_a[j * q_dim + h * hd + d] = (acc / sum) as f32;
                        }
                    }
                }
                let got_af: Vec<f32> = got_a.iter().map(|&u| bf16_to_f32(u)).collect();
                let cs_a = cos_sim(&got_af, &ref_a);
                assert!(cs_a > 0.9999, "attn (sw={sliding_win}, causal={is_causal}) cos_sim={cs_a}");
            }
        }

        // 3. top16_f32 across vocab=248_320 (61 chunks of 4096)
        {
            let (rows, vocab) = (4usize, 248_320usize);
            let mut logits = vec![-10.0f32; rows * vocab];
            let mut expected_ids = vec![Vec::new(); rows];
            for r in 0..rows {
                // Plant 20 distinct top values spread across early, middle, and final tail chunk
                let spots = [
                    0usize, 17, 4095, 4096, 12345, 50000, 99999, 131072, 151935, 199999,
                    200000, 220000, 240000, 245760, 248077, 248315, 248318, 248319, 31415, 77777,
                ];
                let mut pairs = Vec::new();
                for (rank, &idx) in spots.iter().enumerate() {
                    let v = 50.0f32 - (rank as f32) * 0.5 + (r as f32) * 0.01;
                    logits[r * vocab + idx] = v;
                    pairs.push((v, idx as i32));
                }
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                expected_ids[r] = pairs[..16].iter().map(|p| p.1).collect();
            }
            let d_l = ctx.alloc_device(logits.len() * 4).unwrap();
            let d_pv = ctx.alloc_device(rows * 64 * 16 * 4).unwrap();
            let d_pi = ctx.alloc_device(rows * 64 * 16 * 4).unwrap();
            let d_oid = ctx.alloc_device(rows * 16 * 4).unwrap();
            let d_oval = ctx.alloc_device(rows * 16 * 4).unwrap();
            unsafe {
                stream.htod_async(d_l.ptr(), logits.as_ptr() as *const u8, logits.len() * 4).unwrap();
            }
            k.top16_f32(&stream, d_l.ptr(), vocab, rows, d_pv.ptr(), d_pi.ptr(), d_oid.ptr(), d_oval.ptr())
                .unwrap();
            let mut got_ids = vec![0i32; rows * 16];
            unsafe {
                stream.dtoh_async(got_ids.as_mut_ptr() as *mut u8, d_oid.ptr(), got_ids.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();
            for r in 0..rows {
                assert_eq!(&got_ids[r * 16..(r + 1) * 16], &expected_ids[r][..], "top16 mismatch row {r}");
            }
        }
    }

    #[test]
    fn gpu_dflash2_qwen38_27b_conv_dim5120_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let k = DFlashGenKernels::load(&ctx).expect("load dflash_gen.cubin");
        let mut seed = 0xD7A5_5120_27B0_0001u64;

        // Exact Qwen3.8-27B-DFlash2 2-tap grouped conv dims: D=5120, group_size=16 -> 320 groups, block_size=8
        let (rows, dim, gs, bs) = (8usize, 5120usize, 16usize, 8usize);
        let groups = dim / gs;
        let z_bf: Vec<u16> = (0..rows * dim).map(|_| f32_to_bf16(lcg_f32(&mut seed) * 0.5)).collect();
        let dyn_bf: Vec<u16> = (0..rows * 4 * groups).map(|_| f32_to_bf16(lcg_f32(&mut seed) * 0.2)).collect();
        let base_bf: Vec<u16> = (0..2 * dim).map(|_| f32_to_bf16(lcg_f32(&mut seed) * 0.2)).collect();
        let init_bf: Vec<u16> = (0..rows * dim).map(|_| f32_to_bf16(lcg_f32(&mut seed) * 0.3)).collect();
        let d_z = ctx.alloc_device(z_bf.len() * 2).unwrap();
        let d_dyn = ctx.alloc_device(dyn_bf.len() * 2).unwrap();
        let d_base = ctx.alloc_device(base_bf.len() * 2).unwrap();
        let d_out = ctx.alloc_device(rows * dim * 2).unwrap();
        unsafe {
            stream.htod_async(d_z.ptr(), z_bf.as_ptr() as *const u8, z_bf.len() * 2).unwrap();
            stream.htod_async(d_dyn.ptr(), dyn_bf.as_ptr() as *const u8, dyn_bf.len() * 2).unwrap();
            stream.htod_async(d_base.ptr(), base_bf.as_ptr() as *const u8, base_bf.len() * 2).unwrap();
            stream.htod_async(d_out.ptr(), init_bf.as_ptr() as *const u8, init_bf.len() * 2).unwrap();
        }
        k.conv(&stream, d_z.ptr(), d_dyn.ptr(), 0, d_base.ptr(), d_out.ptr(), rows, dim, gs, bs, true)
            .unwrap();
        let mut got_bf = vec![0u16; rows * dim];
        unsafe {
            stream.dtoh_async(got_bf.as_mut_ptr() as *mut u8, d_out.ptr(), got_bf.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();

        let mut ref_f = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let t = r % bs;
            for c in 0..dim {
                let g = c / gs;
                let dr_off = r * 4 * groups;
                let mut y = (bf16_to_f32(base_bf[c]) + bf16_to_f32(dyn_bf[dr_off + g]))
                    * bf16_to_f32(z_bf[r * dim + c]);
                if t > 0 {
                    y += (bf16_to_f32(base_bf[dim + c]) + bf16_to_f32(dyn_bf[dr_off + groups + g]))
                        * bf16_to_f32(z_bf[(r - 1) * dim + c]);
                }
                ref_f[r * dim + c] = bf16_to_f32(init_bf[r * dim + c]) + y;
            }
        }
        let got_f: Vec<f32> = got_bf.iter().map(|&u| bf16_to_f32(u)).collect();
        let cs = cos_sim(&got_f, &ref_f);
        assert!(cs > 0.9999, "Qwen3.8-27B DFlash2 conv D=5120 cos_sim={cs}");
    }

    #[test]
    fn gpu_dflash2_gqa8_qh16_kvh2_causal_and_bidir_parity() {
        // Exact Qwen4-35B-A3B-Dflash2 attention shape: qh=16, kvh=2 (gqa=8 > 4), hd=128, M=8.
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let k = DFlashGenKernels::load(&ctx).expect("load dflash_gen.cubin");
        let mut seed = 0x435B_D4F2_1602_0008u64;

        let (m, qh, kvh, hd, ring_cap, start_pos) = (8usize, 16usize, 2usize, 128usize, 64usize, 19usize);
        let gqa = qh / kvh;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q_bf: Vec<u16> = (0..m * qh * hd).map(|_| f32_to_bf16(lcg_f32(&mut seed) * 0.4)).collect();
        let kb_bf: Vec<u16> = (0..m * kvh * hd).map(|_| f32_to_bf16(lcg_f32(&mut seed) * 0.4)).collect();
        let vb_bf: Vec<u16> = (0..m * kvh * hd).map(|_| f32_to_bf16(lcg_f32(&mut seed) * 0.4)).collect();
        let rk_bf: Vec<u16> = (0..ring_cap * kvh * hd).map(|_| f32_to_bf16(lcg_f32(&mut seed) * 0.4)).collect();
        let rv_bf: Vec<u16> = (0..ring_cap * kvh * hd).map(|_| f32_to_bf16(lcg_f32(&mut seed) * 0.4)).collect();

        let d_q = ctx.alloc_device(q_bf.len() * 2).unwrap();
        let d_kb = ctx.alloc_device(kb_bf.len() * 2).unwrap();
        let d_vb = ctx.alloc_device(vb_bf.len() * 2).unwrap();
        let d_rk = ctx.alloc_device(rk_bf.len() * 2).unwrap();
        let d_rv = ctx.alloc_device(rv_bf.len() * 2).unwrap();
        let d_pm = ctx.alloc_device(m * qh * 16 * 4).unwrap();
        let d_pl = ctx.alloc_device(m * qh * 16 * 4).unwrap();
        let d_pacc = ctx.alloc_device(m * qh * 16 * hd * 4).unwrap();
        let d_out = ctx.alloc_device(m * qh * hd * 2).unwrap();
        unsafe {
            stream.htod_async(d_q.ptr(), q_bf.as_ptr() as *const u8, q_bf.len() * 2).unwrap();
            stream.htod_async(d_kb.ptr(), kb_bf.as_ptr() as *const u8, kb_bf.len() * 2).unwrap();
            stream.htod_async(d_vb.ptr(), vb_bf.as_ptr() as *const u8, vb_bf.len() * 2).unwrap();
            stream.htod_async(d_rk.ptr(), rk_bf.as_ptr() as *const u8, rk_bf.len() * 2).unwrap();
            stream.htod_async(d_rv.ptr(), rv_bf.as_ptr() as *const u8, rv_bf.len() * 2).unwrap();
        }

        for is_causal in [true, false] {
            k.attn(
                &stream,
                d_q.ptr(),
                d_kb.ptr(),
                d_vb.ptr(),
                d_rk.ptr(),
                d_rv.ptr(),
                m,
                qh,
                kvh,
                ring_cap,
                2048,
                is_causal,
                start_pos as i64,
                0,
                scale,
                d_pm.ptr(),
                d_pl.ptr(),
                d_pacc.ptr(),
                d_out.ptr(),
            )
            .unwrap();
            let mut got_bf = vec![0u16; m * qh * hd];
            unsafe {
                stream.dtoh_async(got_bf.as_mut_ptr() as *mut u8, d_out.ptr(), got_bf.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();

            let mut ref_f = vec![0.0f32; m * qh * hd];
            for j in 0..m {
                let n_blk = if is_causal { j + 1 } else { m };
                let t_tot = start_pos + n_blk;
                for h in 0..qh {
                    let kh = h / gqa;
                    let mut scores = vec![0.0f32; t_tot];
                    let mut max_s = f32::NEG_INFINITY;
                    for n in 0..t_tot {
                        let k_row = if n < start_pos {
                            &rk_bf[((n % ring_cap) * kvh + kh) * hd..((n % ring_cap) * kvh + kh + 1) * hd]
                        } else {
                            let rb = n - start_pos;
                            &kb_bf[(rb * kvh + kh) * hd..(rb * kvh + kh + 1) * hd]
                        };
                        let q_row = &q_bf[(j * qh + h) * hd..(j * qh + h + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += bf16_to_f32(q_row[d]) * bf16_to_f32(k_row[d]);
                        }
                        scores[n] = dot * scale;
                        max_s = max_s.max(scores[n]);
                    }
                    let mut denom = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for n in 0..t_tot {
                            let v_val = if n < start_pos {
                                bf16_to_f32(rv_bf[((n % ring_cap) * kvh + kh) * hd + d])
                            } else {
                                let rb = n - start_pos;
                                bf16_to_f32(vb_bf[(rb * kvh + kh) * hd + d])
                            };
                            acc += scores[n] * v_val;
                        }
                        ref_f[(j * qh + h) * hd + d] = acc / denom;
                    }
                }
            }
            let got_f: Vec<f32> = got_bf.iter().map(|&u| bf16_to_f32(u)).collect();
            let cs = cos_sim(&got_f, &ref_f);
            assert!(
                cs > 0.9999,
                "DFlash2 GQA=8 (qh=16,kvh=2,causal={is_causal}) cosine {cs}"
            );
        }
    }
}
