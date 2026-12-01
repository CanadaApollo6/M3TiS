//! Clean-room Rust host wrappers for M3TiS `sm_86` DFlash2 speculative drafter kernels (`dflash2.cu`).

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const DFLASH2_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dflash2.cubin"));

pub struct DFlash2Kernels {
    _module: CudaModule,
    ctx_kv: CudaFunction,
    block_qk_rope: CudaFunction,
    conv: CudaFunction,
    attn_part: CudaFunction,
    attn_merge: CudaFunction,
    top16_part: CudaFunction,
    top16_merge: CudaFunction,
}

impl DFlash2Kernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(DFLASH2_CUBIN)?;
        Ok(Self {
            ctx_kv: module.function("m3tis_df_ctx_kv")?,
            block_qk_rope: module.function("m3tis_df_block_qk_rope")?,
            conv: module.function("m3tis_df_conv")?,
            attn_part: module.function("m3tis_df_attn_part")?,
            attn_merge: module.function("m3tis_df_attn_merge")?,
            top16_part: module.function("m3tis_df_top16_part_f32")?,
            top16_merge: module.function("m3tis_df_top16_merge_f32")?,
            _module: module,
        })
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
        pos0: i64,
        eps: f32,
        theta: f32,
        n_rows: usize,
    ) -> Result<()> {
        self.ctx_kv_ctrl(stream, k_in, v_in, kn, ring_k, ring_v, pos0, eps, theta, n_rows, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ctx_kv_ctrl(
        &self,
        stream: &Stream,
        mut k_in: CuDevicePtr,
        mut v_in: CuDevicePtr,
        mut kn: CuDevicePtr,
        mut ring_k: CuDevicePtr,
        mut ring_v: CuDevicePtr,
        mut pos0: i64,
        mut eps: f32,
        mut theta: f32,
        n_rows: usize,
        mut ctrl: CuDevicePtr,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 9] = [
            &mut k_in as *mut _ as *mut c_void,
            &mut v_in as *mut _ as *mut c_void,
            &mut kn as *mut _ as *mut c_void,
            &mut ring_k as *mut _ as *mut c_void,
            &mut ring_v as *mut _ as *mut c_void,
            &mut pos0 as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ctx_kv
                .launch((n_rows as u32, 8, 1), (64, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn block_qk_rope(
        &self,
        stream: &Stream,
        q_in: CuDevicePtr,
        k_in: CuDevicePtr,
        qn: CuDevicePtr,
        kn: CuDevicePtr,
        pos0: i64,
        eps: f32,
        theta: f32,
        q_out: CuDevicePtr,
        k_out: CuDevicePtr,
        rows: usize,
    ) -> Result<()> {
        self.block_qk_rope_ctrl(stream, q_in, k_in, qn, kn, pos0, eps, theta, q_out, k_out, rows, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn block_qk_rope_ctrl(
        &self,
        stream: &Stream,
        mut q_in: CuDevicePtr,
        mut k_in: CuDevicePtr,
        mut qn: CuDevicePtr,
        mut kn: CuDevicePtr,
        mut pos0: i64,
        mut eps: f32,
        mut theta: f32,
        mut q_out: CuDevicePtr,
        mut k_out: CuDevicePtr,
        rows: usize,
        mut ctrl: CuDevicePtr,
    ) -> Result<()> {
        let mut args: [*mut c_void; 10] = [
            &mut q_in as *mut _ as *mut c_void,
            &mut k_in as *mut _ as *mut c_void,
            &mut qn as *mut _ as *mut c_void,
            &mut kn as *mut _ as *mut c_void,
            &mut pos0 as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut k_out as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.block_qk_rope
                .launch((rows as u32, 40, 1), (64, 1, 1), 0, stream, &mut args)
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
        add: bool,
        rows: usize,
    ) -> Result<()> {
        let mut add_i: i32 = if add { 1 } else { 0 };
        let mut args: [*mut c_void; 6] = [
            &mut z as *mut _ as *mut c_void,
            &mut dyn_w as *mut _ as *mut c_void,
            &mut which as *mut _ as *mut c_void,
            &mut base as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut add_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.conv
                .launch((rows as u32, 4, 1), (256, 1, 1), 0, stream, &mut args)
        }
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
        start_pos: i64,
        from_pos: i64,
        scale: f32,
        pm: CuDevicePtr,
        pl: CuDevicePtr,
        pacc: CuDevicePtr,
        out: CuDevicePtr,
    ) -> Result<()> {
        self.attn_ctrl(stream, q, kb, vb, ring_k, ring_v, start_pos, from_pos, scale, pm, pl, pacc, out, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_ctrl(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut kb: CuDevicePtr,
        mut vb: CuDevicePtr,
        mut ring_k: CuDevicePtr,
        mut ring_v: CuDevicePtr,
        mut start_pos: i64,
        mut from_pos: i64,
        mut scale: f32,
        mut pm: CuDevicePtr,
        mut pl: CuDevicePtr,
        mut pacc: CuDevicePtr,
        mut out: CuDevicePtr,
        mut ctrl: CuDevicePtr,
    ) -> Result<()> {
        {
            let mut args: [*mut c_void; 12] = [
                &mut q as *mut _ as *mut c_void,
                &mut kb as *mut _ as *mut c_void,
                &mut vb as *mut _ as *mut c_void,
                &mut ring_k as *mut _ as *mut c_void,
                &mut ring_v as *mut _ as *mut c_void,
                &mut start_pos as *mut _ as *mut c_void,
                &mut from_pos as *mut _ as *mut c_void,
                &mut scale as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut ctrl as *mut _ as *mut c_void,
            ];
            unsafe {
                self.attn_part
                    .launch((8, 16, 1), (256, 1, 1), 0, stream, &mut args)?;
            }
        }
        {
            let mut args: [*mut c_void; 4] = [
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
            ];
            unsafe {
                self.attn_merge
                    .launch((8, 32, 1), (128, 1, 1), 0, stream, &mut args)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn top16_f32(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        cols: usize,
        rows: usize,
        mut pv: CuDevicePtr,
        mut pi: CuDevicePtr,
        mut out_ids: CuDevicePtr,
        mut out_vals: CuDevicePtr,
    ) -> Result<()> {
        let chunks = (cols + 4095) / 4096;
        assert!(chunks <= 64);
        let mut cols_i = cols as i32;
        {
            let mut args: [*mut c_void; 4] = [
                &mut logits as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
            ];
            unsafe {
                self.top16_part.launch(
                    (rows as u32, chunks as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }
        let mut ch_i = chunks as i32;
        {
            let mut args: [*mut c_void; 5] = [
                &mut pv as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
                &mut ch_i as *mut _ as *mut c_void,
                &mut out_ids as *mut _ as *mut c_void,
                &mut out_vals as *mut _ as *mut c_void,
            ];
            unsafe {
                self.top16_merge
                    .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceBuf;

    fn bf16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let lsb = (b >> 16) & 1;
        ((b.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    #[test]
    fn gpu_dflash2_graph_replay_matches_eager_bit_exact() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let stream = ctx.stream().expect("stream");
        let k = DFlash2Kernels::load(&ctx).expect("load dflash2.cubin");

        const BLOCK: usize = 8;
        const D: usize = 4096;
        const KVW: usize = 1024;
        const WIN: usize = 2048;
        const HD: usize = 128;
        let eps = 1e-5f32;
        let theta = 10_000.0f32;
        let scale = 1.0f32 / (HD as f32).sqrt();

        let mk_bf16 = |n: usize, seed: u32| -> Vec<u16> {
            (0..n)
                .map(|i| {
                    let x = (((i as u32).wrapping_mul(1664525).wrapping_add(seed)) & 0xffff) as f32 / 65535.0;
                    bf16_bits((x - 0.5) * 0.5)
                })
                .collect()
        };

        let h_ck = mk_bf16(4 * KVW, 11);
        let h_cv = mk_bf16(4 * KVW, 29);
        let h_qn = mk_bf16(HD, 41);
        let h_kn = mk_bf16(HD, 53);
        let h_q = mk_bf16(BLOCK * D, 71);
        let h_kb = mk_bf16(BLOCK * KVW, 89);
        let h_vb = mk_bf16(BLOCK * KVW, 101);

        let upload_u16 = |src: &[u16]| -> DeviceBuf {
            let b = ctx.alloc_device(src.len() * 2).unwrap();
            unsafe { stream.htod_async(b.ptr(), src.as_ptr() as *const u8, b.len()).unwrap() };
            b
        };

        let d_ck = upload_u16(&h_ck);
        let d_cv = upload_u16(&h_cv);
        let d_qn = upload_u16(&h_qn);
        let d_kn = upload_u16(&h_kn);
        let d_q_src = upload_u16(&h_q);
        let d_kb_src = upload_u16(&h_kb);
        let d_vb = upload_u16(&h_vb);

        let d_rk_eager = ctx.alloc_device(WIN * KVW * 2).unwrap();
        let d_rv_eager = ctx.alloc_device(WIN * KVW * 2).unwrap();
        let d_rk_graph = ctx.alloc_device(WIN * KVW * 2).unwrap();
        let d_rv_graph = ctx.alloc_device(WIN * KVW * 2).unwrap();
        stream.memset_d32_async(d_rk_eager.ptr(), 0, d_rk_eager.len() / 4).unwrap();
        stream.memset_d32_async(d_rv_eager.ptr(), 0, d_rv_eager.len() / 4).unwrap();
        stream.memset_d32_async(d_rk_graph.ptr(), 0, d_rk_graph.len() / 4).unwrap();
        stream.memset_d32_async(d_rv_graph.ptr(), 0, d_rv_graph.len() / 4).unwrap();

        let d_q_e = ctx.alloc_device(BLOCK * D * 2).unwrap();
        let d_kb_e = ctx.alloc_device(BLOCK * KVW * 2).unwrap();
        let d_q_g = ctx.alloc_device(BLOCK * D * 2).unwrap();
        let d_kb_g = ctx.alloc_device(BLOCK * KVW * 2).unwrap();
        let d_pm = ctx.alloc_device(BLOCK * 32 * 16 * 4).unwrap();
        let d_pl = ctx.alloc_device(BLOCK * 32 * 16 * 4).unwrap();
        let d_pacc = ctx.alloc_device(BLOCK * 32 * 16 * 128 * 4).unwrap();
        let d_out_e = ctx.alloc_device(BLOCK * D * 2).unwrap();
        let d_out_g = ctx.alloc_device(BLOCK * D * 2).unwrap();

        let mut h_ctrl = ctx.alloc_pinned(16).unwrap();
        let d_ctrl = ctx.alloc_device(16).unwrap();

        stream.synchronize().unwrap();
        stream.begin_capture().unwrap();
        k.ctx_kv_ctrl(
            &stream, d_ck.ptr(), d_cv.ptr(), d_kn.ptr(),
            d_rk_graph.ptr(), d_rv_graph.ptr(), 0, eps, theta, 4, d_ctrl.ptr(),
        ).unwrap();
        let ingest_exec = stream.end_capture_instantiate().unwrap();

        stream.begin_capture().unwrap();
        k.block_qk_rope_ctrl(
            &stream, d_q_src.ptr(), d_kb_src.ptr(), d_qn.ptr(), d_kn.ptr(),
            0, eps, theta, d_q_g.ptr(), d_kb_g.ptr(), BLOCK, d_ctrl.ptr(),
        ).unwrap();
        k.attn_ctrl(
            &stream, d_q_g.ptr(), d_kb_g.ptr(), d_vb.ptr(),
            d_rk_graph.ptr(), d_rv_graph.ptr(), 0, 0, scale,
            d_pm.ptr(), d_pl.ptr(), d_pacc.ptr(), d_out_g.ptr(), d_ctrl.ptr(),
        ).unwrap();
        let propose_exec = stream.end_capture_instantiate().unwrap();

        let mut out_e = vec![0u16; BLOCK * D];
        let mut out_g = vec![0u16; BLOCK * D];

        for &(ingest_pos, query_pos, from_pos) in &[(0i64, 4i64, 0i64), (17, 21, 0), (2046, 2050, 12)] {
            k.ctx_kv(
                &stream, d_ck.ptr(), d_cv.ptr(), d_kn.ptr(),
                d_rk_eager.ptr(), d_rv_eager.ptr(), ingest_pos, eps, theta, 4,
            ).unwrap();
            k.block_qk_rope(
                &stream, d_q_src.ptr(), d_kb_src.ptr(), d_qn.ptr(), d_kn.ptr(),
                query_pos, eps, theta, d_q_e.ptr(), d_kb_e.ptr(), BLOCK,
            ).unwrap();
            k.attn(
                &stream, d_q_e.ptr(), d_kb_e.ptr(), d_vb.ptr(),
                d_rk_eager.ptr(), d_rv_eager.ptr(), query_pos, from_pos, scale,
                d_pm.ptr(), d_pl.ptr(), d_pacc.ptr(), d_out_e.ptr(),
            ).unwrap();

            unsafe {
                let p = h_ctrl.as_mut_ptr() as *mut i64;
                *p = ingest_pos;
                *p.add(1) = from_pos;
                stream.htod_async(d_ctrl.ptr(), h_ctrl.as_ptr(), 16).unwrap();
            }
            ingest_exec.launch(&stream).unwrap();
            stream.synchronize().unwrap();
            unsafe {
                let p = h_ctrl.as_mut_ptr() as *mut i64;
                *p = query_pos;
                *p.add(1) = from_pos;
                stream.htod_async(d_ctrl.ptr(), h_ctrl.as_ptr(), 16).unwrap();
            }
            propose_exec.launch(&stream).unwrap();

            unsafe {
                stream.dtoh_async(out_e.as_mut_ptr() as *mut u8, d_out_e.ptr(), out_e.len() * 2).unwrap();
                stream.dtoh_async(out_g.as_mut_ptr() as *mut u8, d_out_g.ptr(), out_g.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(
                out_e, out_g,
                "DFlash2 graph replay diverged from eager at ingest_pos={ingest_pos}, query_pos={query_pos}, from_pos={from_pos}"
            );
        }
    }
}
