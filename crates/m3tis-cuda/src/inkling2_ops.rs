//! Clean-room Rust host wrappers for Inkling-2-Mini CUDA kernels (`inkling2_ops.cu`).

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const INKLING2_OPS_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inkling2_ops.cubin"));

pub struct Inkling2OpsKernels {
    _module: CudaModule,
    f32_to_bf16: CudaFunction,
    rmsnorm_bf16: CudaFunction,
    attn_res: CudaFunction,
    pair_rmsnorm_bf16: CudaFunction,
    blend_rmsnorm_bf16: CudaFunction,
    q_r_clip_logscale: CudaFunction,
    sconv_static_bf16: CudaFunction,
    sconv_dynamic_bf16: CudaFunction,
    kv_norm_store: CudaFunction,
    attn_rel_sink: CudaFunction,
    attn_splitk_part: CudaFunction,
    attn_splitk_reduce: CudaFunction,
    add_bf16: CudaFunction,
    add3_bf16: CudaFunction,
    softcap_f32: CudaFunction,
    transpose_bf16: CudaFunction,
    argmax_part_f32: CudaFunction,
    argmax_reduce_f32: CudaFunction,
    q_r_clip_logscale_batched: CudaFunction,
    sconv_static_batched: CudaFunction,
    sconv_dynamic_batched: CudaFunction,
    kv_norm_store_batched: CudaFunction,
    attn_splitk_shared_prefix: CudaFunction,
    attn_splitk_branch_suffix: CudaFunction,
}

impl Inkling2OpsKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(INKLING2_OPS_CUBIN)?;
        Ok(Self {
            f32_to_bf16: module.function("m3tis_inkling2_f32_to_bf16")?,
            rmsnorm_bf16: module.function("m3tis_inkling2_rmsnorm_bf16")?,
            attn_res: module.function("m3tis_inkling2_attn_res")?,
            pair_rmsnorm_bf16: module.function("m3tis_inkling2_pair_rmsnorm_bf16")?,
            blend_rmsnorm_bf16: module.function("m3tis_inkling2_blend_rmsnorm_bf16")?,
            q_r_clip_logscale: module.function("m3tis_inkling2_q_r_clip_logscale")?,
            sconv_static_bf16: module.function("m3tis_inkling2_sconv_static_bf16")?,
            sconv_dynamic_bf16: module.function("m3tis_inkling2_sconv_dynamic_bf16")?,
            kv_norm_store: module.function("m3tis_inkling2_kv_norm_store")?,
            attn_rel_sink: module.function("m3tis_inkling2_attn_rel_sink")?,
            attn_splitk_part: module.function("m3tis_inkling2_attn_splitk_part")?,
            attn_splitk_reduce: module.function("m3tis_inkling2_attn_splitk_reduce")?,
            add_bf16: module.function("m3tis_inkling2_add_bf16")?,
            add3_bf16: module.function("m3tis_inkling2_add3_bf16")?,
            softcap_f32: module.function("m3tis_inkling2_softcap_f32")?,
            transpose_bf16: module.function("m3tis_inkling2_transpose_bf16")?,
            argmax_part_f32: module.function("m3tis_inkling2_argmax_part_f32")?,
            argmax_reduce_f32: module.function("m3tis_inkling2_argmax_reduce_f32")?,
            q_r_clip_logscale_batched: module.function("m3tis_inkling2_q_r_clip_logscale_batched")?,
            sconv_static_batched: module.function("m3tis_inkling2_sconv_static_batched")?,
            sconv_dynamic_batched: module.function("m3tis_inkling2_sconv_dynamic_batched")?,
            kv_norm_store_batched: module.function("m3tis_inkling2_kv_norm_store_batched")?,
            attn_splitk_shared_prefix: module.function("m3tis_inkling2_attn_splitk_shared_prefix")?,
            attn_splitk_branch_suffix: module.function("m3tis_inkling2_attn_splitk_branch_suffix")?,
            _module: module,
        })
    }

    pub fn f32_to_bf16(
        &self,
        stream: &Stream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut n = i32::try_from(count).map_err(|_| crate::CudaError {
            op: "m3tis_inkling2_f32_to_bf16",
            code: 1,
            msg: format!("element count {count} exceeds i32::MAX"),
        })?;
        let mut args = [
            (&raw mut src).cast(), (&raw mut dst).cast(), (&raw mut n).cast(),
        ];
        unsafe {
            self.f32_to_bf16.launch((count.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn rmsnorm_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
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
        let mut args: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_bf16
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_res(
        &self,
        stream: &Stream,
        mut stack: CuDevicePtr,
        mut stack_stride_elems: i64,
        mut last: CuDevicePtr,
        mut addend: CuDevicePtr, // 0 if none
        mut queries: CuDevicePtr,
        mut norm_w: CuDevicePtr, // 0 if output F32 without RMSNorm
        mut out: CuDevicePtr,
        num_q: usize,
        rows: usize,
        d: usize,
        n_stack: usize,
        mut eps: f32,
        mut norm_eps: f32,
    ) -> Result<()> {
        if rows == 0 || num_q == 0 {
            return Ok(());
        }
        if d > 256 * 24 || n_stack >= 16 {
            return Err(crate::CudaError {
                op: "m3tis_inkling2_attn_res",
                code: 1,
                msg: format!("D={d}, n_stack={n_stack} (maximum D=6144, n_stack=15)"),
            });
        }
        let mut r_i = rows as i32;
        let mut d_i = d as i32;
        let mut ns_i = n_stack as i32;
        let mut args: [*mut c_void; 12] = [
            &mut stack as *mut _ as *mut c_void,
            &mut stack_stride_elems as *mut _ as *mut c_void,
            &mut last as *mut _ as *mut c_void,
            &mut addend as *mut _ as *mut c_void,
            &mut queries as *mut _ as *mut c_void,
            &mut norm_w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut norm_eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_res
                .launch((num_q as u32, rows as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pair_rmsnorm_bf16(
        &self,
        stream: &Stream,
        mut dest: CuDevicePtr,
        mut msg: CuDevicePtr,
        mut pair: CuDevicePtr,
        s: usize,
        rows: usize,
        d: usize,
        broadcast_dest: bool,
        mut eps: f32,
    ) -> Result<()> {
        if rows == 0 || s == 0 {
            return Ok(());
        }
        let mut s_i = s as i32;
        let mut r_i = rows as i32;
        let mut d_i = d as i32;
        let mut bd_i: i32 = if broadcast_dest { 1 } else { 0 };
        let mut args: [*mut c_void; 8] = [
            &mut dest as *mut _ as *mut c_void,
            &mut msg as *mut _ as *mut c_void,
            &mut pair as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut bd_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.pair_rmsnorm_bf16
                .launch((s as u32, rows as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn blend_rmsnorm_bf16(
        &self,
        stream: &Stream,
        mut dest: CuDevicePtr,
        mut msg: CuDevicePtr,
        mut gf: CuDevicePtr,
        mut norm_w: CuDevicePtr,
        mut out: CuDevicePtr,
        s: usize,
        rows: usize,
        d: usize,
        broadcast_dest: bool,
        broadcast_norm: bool,
        mut norm_eps: f32,
    ) -> Result<()> {
        if rows == 0 || s == 0 {
            return Ok(());
        }
        if d > 256 * 24 {
            return Err(crate::CudaError {
                op: "m3tis_inkling2_blend_rmsnorm_bf16",
                code: 1,
                msg: format!("D={d} exceeds 6144"),
            });
        }
        let mut s_i = s as i32;
        let mut r_i = rows as i32;
        let mut d_i = d as i32;
        let mut bd_i: i32 = if broadcast_dest { 1 } else { 0 };
        let mut bn_i: i32 = if broadcast_norm { 1 } else { 0 };
        let mut args: [*mut c_void; 11] = [
            &mut dest as *mut _ as *mut c_void,
            &mut msg as *mut _ as *mut c_void,
            &mut gf as *mut _ as *mut c_void,
            &mut norm_w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut bd_i as *mut _ as *mut c_void,
            &mut bn_i as *mut _ as *mut c_void,
            &mut norm_eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.blend_rmsnorm_bf16
                .launch((s as u32, rows as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q_r_clip_logscale(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        r: CuDevicePtr,
        q_scale: CuDevicePtr,
        r_scale: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        head_dim: usize,
        d_rel: usize,
        pos0: usize,
        qk_clip: f32,
        rel_clip: f32,
        apply_log_scale: bool,
        log_n_floor: f32,
        log_alpha: f32,
    ) -> Result<()> {
        self.q_r_clip_logscale_ctrl(
            stream, q, r, q_scale, r_scale, rows, nh_q, head_dim, d_rel,
            pos0, qk_clip, rel_clip, apply_log_scale, log_n_floor, log_alpha, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q_r_clip_logscale_ctrl(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut r: CuDevicePtr,
        mut q_scale: CuDevicePtr,
        mut r_scale: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        head_dim: usize,
        d_rel: usize,
        pos0: usize,
        mut qk_clip: f32,
        mut rel_clip: f32,
        apply_log_scale: bool,
        mut log_n_floor: f32,
        mut log_alpha: f32,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut h_i = nh_q as i32;
        let mut hd_i = head_dim as i32;
        let mut dr_i = d_rel as i32;
        let mut p0_i = pos0 as i32;
        let mut ls_i: i32 = if apply_log_scale { 1 } else { 0 };
        let mut args: [*mut c_void; 15] = [
            &mut q as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut q_scale as *mut _ as *mut c_void,
            &mut r_scale as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut h_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut dr_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut qk_clip as *mut _ as *mut c_void,
            &mut rel_clip as *mut _ as *mut c_void,
            &mut ls_i as *mut _ as *mut c_void,
            &mut log_n_floor as *mut _ as *mut c_void,
            &mut log_alpha as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.q_r_clip_logscale
                .launch((rows as u32, nh_q as u32, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sconv_static_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut weight: CuDevicePtr,
        mut conv_state: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        c: usize,
        update_state: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut c_i = c as i32;
        let mut upd_i: i32 = if update_state { 1 } else { 0 };
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut conv_state as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut upd_i as *mut _ as *mut c_void,
        ];
        let gx = ((c + 255) / 256) as u32;
        unsafe {
            self.sconv_static_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sconv_dynamic_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut static_w: CuDevicePtr,
        mut dyn_w: CuDevicePtr,
        mut conv_state: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        c: usize,
        nh_kv: usize,
        head_dim: usize,
        update_state: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut c_i = c as i32;
        let mut nh_i = nh_kv as i32;
        let mut hd_i = head_dim as i32;
        let mut upd_i: i32 = if update_state { 1 } else { 0 };
        let mut args: [*mut c_void; 10] = [
            &mut x as *mut _ as *mut c_void,
            &mut static_w as *mut _ as *mut c_void,
            &mut dyn_w as *mut _ as *mut c_void,
            &mut conv_state as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut upd_i as *mut _ as *mut c_void,
        ];
        let gx = ((c + 255) / 256) as u32;
        unsafe {
            self.sconv_dynamic_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_norm_store(
        &self,
        stream: &Stream,
        k_in: CuDevicePtr,
        v_in: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        rows: usize,
        nh_kv: usize,
        head_dim: usize,
        pos0: usize,
        kv_cap: usize,
        qk_clip: f32,
        eps: f32,
    ) -> Result<()> {
        self.kv_norm_store_ctrl(
            stream, k_in, v_in, k_cache, v_cache, rows, nh_kv, head_dim, pos0, kv_cap, qk_clip, eps, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_norm_store_ctrl(
        &self,
        stream: &Stream,
        mut k_in: CuDevicePtr,
        mut v_in: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        rows: usize,
        nh_kv: usize,
        head_dim: usize,
        pos0: usize,
        kv_cap: usize,
        mut qk_clip: f32,
        mut eps: f32,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut h_i = nh_kv as i32;
        let mut hd_i = head_dim as i32;
        let mut p0_i = pos0 as i32;
        let mut cap_i = kv_cap as i32;
        let mut args: [*mut c_void; 12] = [
            &mut k_in as *mut _ as *mut c_void,
            &mut v_in as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut h_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut qk_clip as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kv_norm_store
                .launch((rows as u32, nh_kv as u32, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_rel_sink(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        r_in: CuDevicePtr,
        gate: CuDevicePtr,
        sinks: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        rel_proj_t: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window_size: usize, // 0 for global
        rel_extent: usize,
        scale: f32,
    ) -> Result<()> {
        self.attn_rel_sink_with_init_ctrl(
            stream, q, r_in, gate, sinks, k_cache, v_cache, rel_proj_t, out,
            rows, nh_q, nh_kv, pos0, kv_cap, window_size, rel_extent, scale,
            0, 0, 0, 0, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_rel_sink_ctrl(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        r_in: CuDevicePtr,
        gate: CuDevicePtr,
        sinks: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        rel_proj_t: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window_size: usize,
        rel_extent: usize,
        scale: f32,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        self.attn_rel_sink_with_init_ctrl(
            stream, q, r_in, gate, sinks, k_cache, v_cache, rel_proj_t, out,
            rows, nh_q, nh_kv, pos0, kv_cap, window_size, rel_extent, scale,
            0, 0, 0, 0, ctrl_ptr,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_rel_sink_with_init(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        r_in: CuDevicePtr,
        gate: CuDevicePtr,
        sinks: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        rel_proj_t: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window_size: usize,
        rel_extent: usize,
        scale: f32,
        kv_start_override: usize,
        init_m: CuDevicePtr,
        init_l: CuDevicePtr,
        init_o: CuDevicePtr,
    ) -> Result<()> {
        self.attn_rel_sink_with_init_ctrl(
            stream, q, r_in, gate, sinks, k_cache, v_cache, rel_proj_t, out,
            rows, nh_q, nh_kv, pos0, kv_cap, window_size, rel_extent, scale,
            kv_start_override as i32, init_m, init_l, init_o, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_rel_sink_with_init_ctrl(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut r_in: CuDevicePtr,
        mut gate: CuDevicePtr,
        mut sinks: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut rel_proj_t: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window_size: usize,
        rel_extent: usize,
        mut scale: f32,
        mut kv_start_override: i32,
        mut init_m: CuDevicePtr,
        mut init_l: CuDevicePtr,
        mut init_o: CuDevicePtr,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut hq_i = nh_q as i32;
        let mut hkv_i = nh_kv as i32;
        let mut p0_i = pos0 as i32;
        let mut cap_i = kv_cap as i32;
        let mut win_i = window_size as i32;
        let mut rel_i = rel_extent as i32;
        let mut args: [*mut c_void; 21] = [
            &mut q as *mut _ as *mut c_void,
            &mut r_in as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut sinks as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_proj_t as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut win_i as *mut _ as *mut c_void,
            &mut rel_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut kv_start_override as *mut _ as *mut c_void,
            &mut init_m as *mut _ as *mut c_void,
            &mut init_l as *mut _ as *mut c_void,
            &mut init_o as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        let gx = ((rows + 7) / 8) as u32;
        unsafe {
            self.attn_rel_sink
                .launch((gx, nh_q as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_rel_sink_splitk(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        r_in: CuDevicePtr,
        gate: CuDevicePtr,
        sinks: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        rel_proj_t: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window_size: usize,
        rel_extent: usize,
        n_splits: usize,
        scale: f32,
    ) -> Result<()> {
        self.attn_rel_sink_splitk_ctrl(
            stream, q, r_in, gate, sinks, k_cache, v_cache, rel_proj_t,
            part_m, part_l, part_o, out,
            rows, nh_q, nh_kv, pos0, kv_cap, window_size, rel_extent, n_splits, scale, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_rel_sink_splitk_ctrl(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        r_in: CuDevicePtr,
        gate: CuDevicePtr,
        sinks: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        rel_proj_t: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window_size: usize,
        rel_extent: usize,
        n_splits: usize,
        scale: f32,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        self.attn_rel_sink_splitk_part_ctrl(
            stream, q, r_in, k_cache, v_cache, rel_proj_t, part_m, part_l, part_o,
            rows, nh_q, nh_kv, pos0, kv_cap, window_size, rel_extent, n_splits, scale,
            0, 0, n_splits, ctrl_ptr,
        )?;
        self.attn_rel_sink_splitk_reduce(stream, part_m, part_l, part_o, gate, sinks, out, rows, nh_q, n_splits)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_rel_sink_splitk_part(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        r_in: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        rel_proj_t: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window_size: usize,
        rel_extent: usize,
        n_splits: usize,
        scale: f32,
        kv_start_override: usize,
        split_offset: usize,
        total_splits: usize,
    ) -> Result<()> {
        self.attn_rel_sink_splitk_part_ctrl(
            stream, q, r_in, k_cache, v_cache, rel_proj_t, part_m, part_l, part_o,
            rows, nh_q, nh_kv, pos0, kv_cap, window_size, rel_extent, n_splits, scale,
            kv_start_override as i32, split_offset, total_splits, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_rel_sink_splitk_part_ctrl(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut r_in: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut rel_proj_t: CuDevicePtr,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window_size: usize,
        rel_extent: usize,
        n_splits: usize,
        mut scale: f32,
        mut kv_start_override: i32,
        split_offset: usize,
        total_splits: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 || n_splits == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut hq_i = nh_q as i32;
        let mut hkv_i = nh_kv as i32;
        let mut p0_i = pos0 as i32;
        let mut cap_i = kv_cap as i32;
        let mut win_i = window_size as i32;
        let mut rel_i = rel_extent as i32;
        let mut ns_i = n_splits as i32;
        let mut so_i = split_offset as i32;
        let mut ts_i = total_splits as i32;
        let mut args1: [*mut c_void; 21] = [
            &mut q as *mut _ as *mut c_void,
            &mut r_in as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_proj_t as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut win_i as *mut _ as *mut c_void,
            &mut rel_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut kv_start_override as *mut _ as *mut c_void,
            &mut so_i as *mut _ as *mut c_void,
            &mut ts_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_splitk_part.launch(
                (n_splits as u32, nh_q as u32, rows as u32),
                (32, 1, 1),
                0,
                stream,
                &mut args1,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_rel_sink_splitk_reduce(
        &self,
        stream: &Stream,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        mut gate: CuDevicePtr,
        mut sinks: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        total_splits: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut hq_i = nh_q as i32;
        let mut ns_i = total_splits as i32;
        let mut args2: [*mut c_void; 9] = [
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut sinks as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_splitk_reduce.launch(
                (rows as u32, nh_q as u32, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args2,
            )
        }
    }

    pub fn add_bf16(
        &self,
        stream: &Stream,
        mut a: CuDevicePtr,
        mut b: CuDevicePtr,
        mut dst: CuDevicePtr,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut c_i = count as i32;
        let mut args: [*mut c_void; 4] = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        let gx = ((count + 255) / 256) as u32;
        unsafe {
            self.add_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn add3_bf16(
        &self,
        stream: &Stream,
        mut a: CuDevicePtr,
        mut b: CuDevicePtr,
        mut c: CuDevicePtr,
        mut dst: CuDevicePtr,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut n_i = count as i32;
        let mut args: [*mut c_void; 5] = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        let gx = ((count + 255) / 256) as u32;
        unsafe {
            self.add3_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn softcap_f32(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        count: usize,
        mut cap: f32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut n_i = count as i32;
        let mut args: [*mut c_void; 3] = [
            &mut x as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut cap as *mut _ as *mut c_void,
        ];
        let gx = ((count + 255) / 256) as u32;
        unsafe {
            self.softcap_f32
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn transpose_bf16(
        &self,
        stream: &Stream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        r: usize,
        c: usize,
    ) -> Result<()> {
        let mut r_i = r as i32;
        let mut c_i = c as i32;
        let mut args: [*mut c_void; 4] = [
            &mut src as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        let gx = ((r * c + 255) / 256) as u32;
        unsafe {
            self.transpose_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn argmax_f32(
        &self,
        stream: &Stream,
        mut logits_f32: CuDevicePtr,
        mut part_val: CuDevicePtr,
        mut part_idx: CuDevicePtr,
        mut out_ids: CuDevicePtr,
        rows: usize,
        vocab: usize,
    ) -> Result<()> {
        if rows == 0 || vocab == 0 {
            return Ok(());
        }
        const N_PARTS: usize = 32;
        let mut r_i = rows as i32;
        let mut v_i = vocab as i32;
        let mut args1: [*mut c_void; 5] = [
            &mut logits_f32 as *mut _ as *mut c_void,
            &mut part_val as *mut _ as *mut c_void,
            &mut part_idx as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_part_f32.launch(
                (N_PARTS as u32, rows as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args1,
            )?;
        }
        let mut np_i = N_PARTS as i32;
        let mut args2: [*mut c_void; 5] = [
            &mut part_val as *mut _ as *mut c_void,
            &mut part_idx as *mut _ as *mut c_void,
            &mut out_ids as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut np_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_reduce_f32
                .launch((rows as u32, 1, 1), (32, 1, 1), 0, stream, &mut args2)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q_r_clip_logscale_batched(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut r: CuDevicePtr,
        mut q_scale: CuDevicePtr,
        mut r_scale: CuDevicePtr,
        mut row_pos: CuDevicePtr,
        batch: usize,
        nh_q: usize,
        head_dim: usize,
        d_rel: usize,
        mut qk_clip: f32,
        mut rel_clip: f32,
        apply_log_scale: bool,
        mut log_n_floor: f32,
        mut log_alpha: f32,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut h_i = nh_q as i32;
        let mut hd_i = head_dim as i32;
        let mut dr_i = d_rel as i32;
        let mut ls_i: i32 = if apply_log_scale { 1 } else { 0 };
        let mut args: [*mut c_void; 14] = [
            &mut q as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut q_scale as *mut _ as *mut c_void,
            &mut r_scale as *mut _ as *mut c_void,
            &mut row_pos as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut h_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut dr_i as *mut _ as *mut c_void,
            &mut qk_clip as *mut _ as *mut c_void,
            &mut rel_clip as *mut _ as *mut c_void,
            &mut ls_i as *mut _ as *mut c_void,
            &mut log_n_floor as *mut _ as *mut c_void,
            &mut log_alpha as *mut _ as *mut c_void,
        ];
        unsafe {
            self.q_r_clip_logscale_batched.launch(
                (batch as u32, nh_q as u32, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sconv_static_batched(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut weight: CuDevicePtr,
        mut conv_states: CuDevicePtr,
        mut out: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        batch: usize,
        c: usize,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut c_i = c as i32;
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut conv_states as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut slot_map as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        let gx = ((c + 255) / 256) as u32;
        unsafe {
            self.sconv_static_batched
                .launch((gx, batch as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sconv_dynamic_batched(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut static_w: CuDevicePtr,
        mut dyn_w: CuDevicePtr,
        mut conv_states: CuDevicePtr,
        mut out: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        batch: usize,
        c: usize,
        nh_kv: usize,
        head_dim: usize,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut c_i = c as i32;
        let mut nh_i = nh_kv as i32;
        let mut hd_i = head_dim as i32;
        let mut args: [*mut c_void; 10] = [
            &mut x as *mut _ as *mut c_void,
            &mut static_w as *mut _ as *mut c_void,
            &mut dyn_w as *mut _ as *mut c_void,
            &mut conv_states as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut slot_map as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
        ];
        let gx = ((c + 255) / 256) as u32;
        unsafe {
            self.sconv_dynamic_batched
                .launch((gx, batch as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_norm_store_batched(
        &self,
        stream: &Stream,
        mut k_in: CuDevicePtr,
        mut v_in: CuDevicePtr,
        mut branch_k: CuDevicePtr,
        mut branch_v: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        mut row_suffix_idx: CuDevicePtr,
        batch: usize,
        nh_kv: usize,
        head_dim: usize,
        suffix_cap: usize,
        mut qk_clip: f32,
        mut eps: f32,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut h_i = nh_kv as i32;
        let mut hd_i = head_dim as i32;
        let mut sc_i = suffix_cap as i32;
        let mut args: [*mut c_void; 12] = [
            &mut k_in as *mut _ as *mut c_void,
            &mut v_in as *mut _ as *mut c_void,
            &mut branch_k as *mut _ as *mut c_void,
            &mut branch_v as *mut _ as *mut c_void,
            &mut slot_map as *mut _ as *mut c_void,
            &mut row_suffix_idx as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut h_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut sc_i as *mut _ as *mut c_void,
            &mut qk_clip as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kv_norm_store_batched.launch(
                (batch as u32, nh_kv as u32, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_splitk_shared_prefix(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut r_in: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut rel_proj_t: CuDevicePtr,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        mut row_pos: CuDevicePtr,
        batch: usize,
        nh_q: usize,
        nh_kv: usize,
        prefix_len: usize,
        kv_cap: usize,
        window_size: usize,
        rel_extent: usize,
        n_splits: usize,
        mut scale: f32,
        kv_start_override: usize,
        split_offset: usize,
        total_splits: usize,
    ) -> Result<()> {
        if batch == 0 || n_splits == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut hq_i = nh_q as i32;
        let mut hkv_i = nh_kv as i32;
        let mut pl_i = prefix_len as i32;
        let mut cap_i = kv_cap as i32;
        let mut win_i = window_size as i32;
        let mut rel_i = rel_extent as i32;
        let mut ns_i = n_splits as i32;
        let mut kso_i = kv_start_override as i32;
        let mut so_i = split_offset as i32;
        let mut ts_i = total_splits as i32;
        let mut args: [*mut c_void; 21] = [
            &mut q as *mut _ as *mut c_void,
            &mut r_in as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_proj_t as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut row_pos as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut pl_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut win_i as *mut _ as *mut c_void,
            &mut rel_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut kso_i as *mut _ as *mut c_void,
            &mut so_i as *mut _ as *mut c_void,
            &mut ts_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_splitk_shared_prefix.launch(
                (n_splits as u32, nh_q as u32, batch as u32),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_splitk_branch_suffix(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut r_in: CuDevicePtr,
        mut branch_k: CuDevicePtr,
        mut branch_v: CuDevicePtr,
        mut rel_proj_t: CuDevicePtr,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        mut row_pos: CuDevicePtr,
        mut row_suffix_len: CuDevicePtr,
        batch: usize,
        nh_q: usize,
        nh_kv: usize,
        prefix_len: usize,
        suffix_cap: usize,
        window_size: usize,
        rel_extent: usize,
        n_splits: usize,
        mut scale: f32,
        split_offset: usize,
        total_splits: usize,
    ) -> Result<()> {
        if batch == 0 || n_splits == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut hq_i = nh_q as i32;
        let mut hkv_i = nh_kv as i32;
        let mut pl_i = prefix_len as i32;
        let mut sc_i = suffix_cap as i32;
        let mut win_i = window_size as i32;
        let mut rel_i = rel_extent as i32;
        let mut ns_i = n_splits as i32;
        let mut so_i = split_offset as i32;
        let mut ts_i = total_splits as i32;
        let mut args: [*mut c_void; 22] = [
            &mut q as *mut _ as *mut c_void,
            &mut r_in as *mut _ as *mut c_void,
            &mut branch_k as *mut _ as *mut c_void,
            &mut branch_v as *mut _ as *mut c_void,
            &mut rel_proj_t as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut slot_map as *mut _ as *mut c_void,
            &mut row_pos as *mut _ as *mut c_void,
            &mut row_suffix_len as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut pl_i as *mut _ as *mut c_void,
            &mut sc_i as *mut _ as *mut c_void,
            &mut win_i as *mut _ as *mut c_void,
            &mut rel_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut so_i as *mut _ as *mut c_void,
            &mut ts_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_splitk_branch_suffix.launch(
                (n_splits as u32, nh_q as u32, batch as u32),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::exl3_ref::f32_to_bf16;

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn check_attn_res(
        ctx: &Arc<CudaContext>, stream: &Stream, ops: &Inkling2OpsKernels,
        rows: usize, d: usize, n_stack: usize,
    ) {
        let num_q = 3;
        let stack: Vec<u16> = (0..n_stack * rows * d)
            .map(|i| f32_to_bf16((((i * 29 + 7) % 199) as f32 - 99.0) * 0.02))
            .collect();
        let last: Vec<u16> = (0..rows * d)
            .map(|i| f32_to_bf16((((i * 41 + 3) % 193) as f32 - 96.0) * 0.02))
            .collect();
        let addend: Vec<u16> = (0..rows * d)
            .map(|i| f32_to_bf16((((i * 17 + 5) % 181) as f32 - 90.0) * 0.01))
            .collect();
        let queries: Vec<f32> = (0..num_q * d)
            .map(|i| (((i * 53 + 11) % 173) as f32 - 86.0) * 0.01 / (d as f32).sqrt())
            .collect();
        let norm_w: Vec<u16> = (0..num_q * d)
            .map(|i| f32_to_bf16(0.8 + ((i % 40) as f32) * 0.01))
            .collect();

        // CPU FP64 AttnRes reference
        let mut ar_ref = vec![0.0f32; num_q * rows * d];
        let mut raw_ref = vec![0.0f64; num_q * rows * d];
        for q in 0..num_q {
            for t in 0..rows {
                let mut srcs = vec![vec![0.0f64; d]; n_stack + 1];
                for n in 0..n_stack {
                    for c in 0..d {
                        srcs[n][c] = bf16_to_f32(stack[(n * rows + t) * d + c]) as f64;
                    }
                }
                for c in 0..d {
                    srcs[n_stack][c] = bf16_to_f32(last[t * d + c]) as f64
                        + bf16_to_f32(addend[t * d + c]) as f64;
                }
                let mut inv_rms = vec![0.0f64; n_stack + 1];
                let mut logits = vec![0.0f64; n_stack + 1];
                for n in 0..=n_stack {
                    let sq: f64 = srcs[n].iter().map(|x| x * x).sum::<f64>() / (d as f64);
                    inv_rms[n] = 1.0 / (sq + 1e-6).sqrt();
                    let dot: f64 = (0..d)
                        .map(|c| (queries[q * d + c] as f64) * srcs[n][c])
                        .sum();
                    logits[n] = dot * inv_rms[n];
                }
                let mx = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = logits.iter().map(|&l| (l - mx).exp()).collect();
                let se: f64 = exps.iter().sum();
                let mut mix = vec![0.0f64; d];
                for n in 0..=n_stack {
                    let w = (exps[n] / se) * inv_rms[n];
                    for c in 0..d {
                        mix[c] += w * srcs[n][c];
                    }
                }
                let msq = mix.iter().map(|x| x * x).sum::<f64>() / (d as f64);
                let orstd = 1.0 / (msq + 1e-6).sqrt();
                for c in 0..d {
                    raw_ref[(q * rows + t) * d + c] = mix[c];
                    ar_ref[(q * rows + t) * d + c] =
                        (mix[c] * orstd * bf16_to_f32(norm_w[q * d + c]) as f64) as f32;
                }
            }
        }

        let d_stack = ctx.alloc_device(stack.len() * 2).unwrap();
        let d_last = ctx.alloc_device(last.len() * 2).unwrap();
        let d_add = ctx.alloc_device(addend.len() * 2).unwrap();
        let d_q = ctx.alloc_device(queries.len() * 4).unwrap();
        let d_nw = ctx.alloc_device(norm_w.len() * 2).unwrap();
        let d_ar = ctx.alloc_device(num_q * rows * d * 2).unwrap();
        unsafe {
            stream.htod_async(d_stack.ptr(), stack.as_ptr() as *const u8, stack.len() * 2).unwrap();
            stream.htod_async(d_last.ptr(), last.as_ptr() as *const u8, last.len() * 2).unwrap();
            stream.htod_async(d_add.ptr(), addend.as_ptr() as *const u8, addend.len() * 2).unwrap();
            stream.htod_async(d_q.ptr(), queries.as_ptr() as *const u8, queries.len() * 4).unwrap();
            stream.htod_async(d_nw.ptr(), norm_w.as_ptr() as *const u8, norm_w.len() * 2).unwrap();
        }
        ops.attn_res(
            stream, d_stack.ptr(), (rows * d) as i64, d_last.ptr(), d_add.ptr(),
            d_q.ptr(), d_nw.ptr(), d_ar.ptr(), num_q, rows, d, n_stack, 1e-6, 1e-6,
        ).unwrap();
        let mut h_ar = vec![0u16; num_q * rows * d];
        unsafe {
            stream.dtoh_async(h_ar.as_mut_ptr() as *mut u8, d_ar.ptr(), h_ar.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let ar_gpu: Vec<f32> = h_ar.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_ar = cos_sim(&ar_gpu, &ar_ref);
        println!("[RTX 3090 Inkling2 AttnRes] cos_sim={c_ar:.8}");
        assert!(c_ar > 0.99995, "AttnRes cos too low: {c_ar}");
        for (&actual, expected) in ar_gpu.iter().zip(ar_ref) {
            assert!((actual - expected).abs() <= 0.004 * expected.abs() + 3e-6);
        }

        let d_raw = ctx.alloc_device(raw_ref.len() * 4).unwrap();
        ops.attn_res(stream, d_stack.ptr(), (rows * d) as i64, d_last.ptr(), d_add.ptr(),
            d_q.ptr(), 0, d_raw.ptr(), num_q, rows, d, n_stack, 1e-6, 1e-6).unwrap();
        for (i, (&val, expected)) in crate::tests::read::<f32>(stream, &d_raw).iter().zip(raw_ref).enumerate() {
            assert!((f64::from(val) - expected).abs() < 3e-6, "raw AttnRes at {i}");
        }
    }

    #[test]
    fn gpu_inkling2_ops_fp64_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let ops = Inkling2OpsKernels::load(&ctx).expect("load inkling2_ops.cubin");

        check_attn_res(&ctx, &stream, &ops, 4, 512, 2);

        // 2. Test Static & Dynamic SConv vs CPU FP64 (prefill + incremental step equivalence!)
        let (seq, c_dim, nh_kv, hd) = (6usize, 256usize, 2usize, 128usize);
        let sx: Vec<u16> = (0..seq * c_dim)
            .map(|i| f32_to_bf16((((i * 37 + 9) % 199) as f32 - 99.0) * 0.03))
            .collect();
        let sw: Vec<u16> = (0..c_dim * 4)
            .map(|i| f32_to_bf16((((i * 23 + 1) % 97) as f32 - 48.0) * 0.02))
            .collect();
        let d_sx = ctx.alloc_device(sx.len() * 2).unwrap();
        let d_sw = ctx.alloc_device(sw.len() * 2).unwrap();
        let d_st_batch = ctx.alloc_device(3 * c_dim * 2).unwrap();
        let d_st_step = ctx.alloc_device(3 * c_dim * 2).unwrap();
        let d_out_batch = ctx.alloc_device(seq * c_dim * 2).unwrap();
        let d_out_step = ctx.alloc_device(seq * c_dim * 2).unwrap();
        let st_u32 = (3 * c_dim * 2) / 4;
        stream.memset_d32_async(d_st_batch.ptr(), 0, st_u32).unwrap();
        stream.memset_d32_async(d_st_step.ptr(), 0, st_u32).unwrap();
        unsafe {
            stream.htod_async(d_sx.ptr(), sx.as_ptr() as *const u8, sx.len() * 2).unwrap();
            stream.htod_async(d_sw.ptr(), sw.as_ptr() as *const u8, sw.len() * 2).unwrap();
        }
        ops.sconv_static_bf16(&stream, d_sx.ptr(), d_sw.ptr(), d_st_batch.ptr(), d_out_batch.ptr(), seq, c_dim, true).unwrap();
        for t in 0..seq {
            ops.sconv_static_bf16(&stream, d_sx.at(t * c_dim * 2), d_sw.ptr(), d_st_step.ptr(), d_out_step.at(t * c_dim * 2), 1, c_dim, true).unwrap();
        }
        let mut h_sb = vec![0u16; seq * c_dim];
        let mut h_ss = vec![0u16; seq * c_dim];
        unsafe {
            stream.dtoh_async(h_sb.as_mut_ptr() as *mut u8, d_out_batch.ptr(), h_sb.len() * 2).unwrap();
            stream.dtoh_async(h_ss.as_mut_ptr() as *mut u8, d_out_step.ptr(), h_ss.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(h_sb, h_ss, "Static SConv batch != step-by-step!");
        // Dynamic SConv batch vs step + CPU FP64
        let dsw: Vec<u16> = (0..4 * c_dim)
            .map(|i| f32_to_bf16((((i * 31 + 5) % 89) as f32 - 44.0) * 0.02))
            .collect();
        let dynw: Vec<u16> = (0..seq * nh_kv * 4)
            .map(|i| f32_to_bf16((((i * 19 + 3) % 79) as f32 - 39.0) * 0.015))
            .collect();
        let d_dsw = ctx.alloc_device(dsw.len() * 2).unwrap();
        let d_dynw = ctx.alloc_device(dynw.len() * 2).unwrap();
        let st_u32 = (3 * c_dim * 2) / 4;
        stream.memset_d32_async(d_st_batch.ptr(), 0, st_u32).unwrap();
        stream.memset_d32_async(d_st_step.ptr(), 0, st_u32).unwrap();
        unsafe {
            stream.htod_async(d_dsw.ptr(), dsw.as_ptr() as *const u8, dsw.len() * 2).unwrap();
            stream.htod_async(d_dynw.ptr(), dynw.as_ptr() as *const u8, dynw.len() * 2).unwrap();
        }
        ops.sconv_dynamic_bf16(&stream, d_sx.ptr(), d_dsw.ptr(), d_dynw.ptr(), d_st_batch.ptr(), d_out_batch.ptr(), seq, c_dim, nh_kv, hd, true).unwrap();
        for t in 0..seq {
            ops.sconv_dynamic_bf16(&stream, d_sx.at(t * c_dim * 2), d_dsw.ptr(), d_dynw.at(t * nh_kv * 4 * 2), d_st_step.ptr(), d_out_step.at(t * c_dim * 2), 1, c_dim, nh_kv, hd, true).unwrap();
        }
        unsafe {
            stream.dtoh_async(h_sb.as_mut_ptr() as *mut u8, d_out_batch.ptr(), h_sb.len() * 2).unwrap();
            stream.dtoh_async(h_ss.as_mut_ptr() as *mut u8, d_out_step.ptr(), h_ss.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(h_sb, h_ss, "Dynamic SConv batch != step-by-step!");
        let mut dyn_ref = vec![0.0f32; seq * c_dim];
        for t in 0..seq {
            for c in 0..c_dim {
                let h = c / hd;
                let mut y = bf16_to_f32(sx[t * c_dim + c]) as f64;
                for lag in 0..4usize {
                    if t >= lag {
                        let w = bf16_to_f32(dsw[lag * c_dim + c]) as f64
                            + bf16_to_f32(dynw[(t * nh_kv + h) * 4 + lag]) as f64;
                        y += w * bf16_to_f32(sx[(t - lag) * c_dim + c]) as f64;
                    }
                }
                dyn_ref[t * c_dim + c] = (y / 3.0) as f32;
            }
        }
        let dyn_gpu: Vec<f32> = h_sb.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_dyn = cos_sim(&dyn_gpu, &dyn_ref);
        println!("[RTX 3090 Inkling2 Static & Dynamic SConv] batch==step exact, dyn_cos={c_dyn:.8}");
        assert!(c_dyn > 0.99995, "Dynamic SConv cos too low: {c_dyn}");

        // 3. Test Relative-Biased GQA + Per-Token Sinks + Split-K equivalence vs CPU FP64!
        let (a_rows, nh_q, nh_kv_a, kv_cap, rel_ext) = (10usize, 6usize, 2usize, 64usize, 16usize);
        let q_a: Vec<u16> = (0..a_rows * nh_q * 128).map(|i| f32_to_bf16((((i * 23 + 5) % 131) as f32 - 65.0) * 0.04)).collect();
        let r_a: Vec<u16> = (0..a_rows * nh_q * 16).map(|i| f32_to_bf16((((i * 31 + 7) % 113) as f32 - 56.0) * 0.05)).collect();
        let g_a: Vec<u16> = (0..a_rows * nh_q * 128).map(|i| f32_to_bf16((((i * 19 + 3) % 97) as f32 - 48.0) * 0.04)).collect();
        let s_a: Vec<u16> = (0..a_rows * nh_q).map(|i| f32_to_bf16(((i % 15) as f32 - 7.0) * 0.25)).collect();
        let kc_a: Vec<u16> = (0..kv_cap * nh_kv_a * 128).map(|i| f32_to_bf16((((i * 41 + 11) % 127) as f32 - 63.0) * 0.04)).collect();
        let vc_a: Vec<u16> = (0..kv_cap * nh_kv_a * 128).map(|i| f32_to_bf16((((i * 47 + 13) % 139) as f32 - 69.0) * 0.04)).collect();
        let rp_a: Vec<u16> = (0..rel_ext * 16).map(|i| f32_to_bf16((((i * 17 + 2) % 83) as f32 - 41.0) * 0.03)).collect();

        let pos0 = 20usize;
        let win = 0usize; // global
        let scale = (128.0f32).powf(-0.5);

        let mut attn_ref = vec![0.0f32; a_rows * nh_q * 128];
        for t in 0..a_rows {
            let q_pos = pos0 + t;
            for h in 0..nh_q {
                let h_kv = h / (nh_q / nh_kv_a);
                let sink = bf16_to_f32(s_a[t * nh_q + h]) as f64;
                let mut scores = vec![0.0f64; q_pos + 1];
                let mut mx = sink;
                for kp in 0..=q_pos {
                    let mut dot = 0.0f64;
                    for d in 0..128 {
                        dot += (bf16_to_f32(q_a[(t * nh_q + h) * 128 + d]) as f64)
                            * (bf16_to_f32(kc_a[((kp % kv_cap) * nh_kv_a + h_kv) * 128 + d]) as f64);
                    }
                    let mut sc = dot * scale as f64;
                    let dist = q_pos - kp;
                    if dist < rel_ext {
                        let mut rb = 0.0f64;
                        for u in 0..16 {
                            rb += (bf16_to_f32(r_a[(t * nh_q + h) * 16 + u]) as f64)
                                * (bf16_to_f32(rp_a[dist * 16 + u]) as f64);
                        }
                        sc += rb;
                    }
                    scores[kp] = sc;
                    if sc > mx { mx = sc; }
                }
                let mut z = (sink - mx).exp();
                let mut acc = [0.0f64; 128];
                for kp in 0..=q_pos {
                    let p = (scores[kp] - mx).exp();
                    z += p;
                    for d in 0..128 {
                        acc[d] += p * (bf16_to_f32(vc_a[((kp % kv_cap) * nh_kv_a + h_kv) * 128 + d]) as f64);
                    }
                }
                for d in 0..128 {
                    let gv = bf16_to_f32(g_a[(t * nh_q + h) * 128 + d]) as f64;
                    let sig = 1.0 / (1.0 + (-gv).exp());
                    attn_ref[(t * nh_q + h) * 128 + d] = ((acc[d] / z) * sig) as f32;
                }
            }
        }

        let d_qa = ctx.alloc_device(q_a.len() * 2).unwrap();
        let d_ra = ctx.alloc_device(r_a.len() * 2).unwrap();
        let d_ga = ctx.alloc_device(g_a.len() * 2).unwrap();
        let d_sa = ctx.alloc_device(s_a.len() * 2).unwrap();
        let d_kca = ctx.alloc_device(kc_a.len() * 2).unwrap();
        let d_vca = ctx.alloc_device(vc_a.len() * 2).unwrap();
        let d_rpa = ctx.alloc_device(rp_a.len() * 2).unwrap();
        let d_oa = ctx.alloc_device(a_rows * nh_q * 128 * 2).unwrap();
        let d_oa_sk = ctx.alloc_device(a_rows * nh_q * 128 * 2).unwrap();
        let n_splits = 4usize;
        let d_pm = ctx.alloc_device(a_rows * nh_q * n_splits * 4).unwrap();
        let d_pl = ctx.alloc_device(a_rows * nh_q * n_splits * 4).unwrap();
        let d_po = ctx.alloc_device(a_rows * nh_q * n_splits * 128 * 4).unwrap();
        unsafe {
            stream.htod_async(d_qa.ptr(), q_a.as_ptr() as *const u8, q_a.len() * 2).unwrap();
            stream.htod_async(d_ra.ptr(), r_a.as_ptr() as *const u8, r_a.len() * 2).unwrap();
            stream.htod_async(d_ga.ptr(), g_a.as_ptr() as *const u8, g_a.len() * 2).unwrap();
            stream.htod_async(d_sa.ptr(), s_a.as_ptr() as *const u8, s_a.len() * 2).unwrap();
            stream.htod_async(d_kca.ptr(), kc_a.as_ptr() as *const u8, kc_a.len() * 2).unwrap();
            stream.htod_async(d_vca.ptr(), vc_a.as_ptr() as *const u8, vc_a.len() * 2).unwrap();
            stream.htod_async(d_rpa.ptr(), rp_a.as_ptr() as *const u8, rp_a.len() * 2).unwrap();
        }
        ops.attn_rel_sink(
            &stream, d_qa.ptr(), d_ra.ptr(), d_ga.ptr(), d_sa.ptr(),
            d_kca.ptr(), d_vca.ptr(), d_rpa.ptr(), d_oa.ptr(),
            a_rows, nh_q, nh_kv_a, pos0, kv_cap, win, rel_ext, scale,
        ).unwrap();
        ops.attn_rel_sink_splitk(
            &stream, d_qa.ptr(), d_ra.ptr(), d_ga.ptr(), d_sa.ptr(),
            d_kca.ptr(), d_vca.ptr(), d_rpa.ptr(),
            d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_oa_sk.ptr(),
            a_rows, nh_q, nh_kv_a, pos0, kv_cap, win, rel_ext, n_splits, scale,
        ).unwrap();
        let mut h_oa = vec![0u16; a_rows * nh_q * 128];
        let mut h_oa_sk = vec![0u16; a_rows * nh_q * 128];
        unsafe {
            stream.dtoh_async(h_oa.as_mut_ptr() as *mut u8, d_oa.ptr(), h_oa.len() * 2).unwrap();
            stream.dtoh_async(h_oa_sk.as_mut_ptr() as *mut u8, d_oa_sk.ptr(), h_oa_sk.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let oa_f: Vec<f32> = h_oa.iter().map(|&b| bf16_to_f32(b)).collect();
        let oask_f: Vec<f32> = h_oa_sk.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_attn = cos_sim(&oa_f, &attn_ref);
        let c_sk = cos_sim(&oask_f, &attn_ref);
        println!("[RTX 3090 Inkling2 RelSink GQA] fused_cos={c_attn:.8} splitk_cos={c_sk:.8}");
        assert!(c_attn > 0.99995, "RelSink GQA cos too low: {c_attn}");
        assert!(c_sk > 0.99995, "RelSink SplitK cos too low: {c_sk}");
    }

    #[test]
    fn gpu_inkling2_small_attn_res_blend_and_cast_fp64() {
        use crate::tests::{read, upload};
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let ops = Inkling2OpsKernels::load(&ctx).unwrap();
        let (rows, d) = (4, 4608);
        check_attn_res(&ctx, &stream, &ops, rows, d, 8);
        assert!(ops.attn_res(&stream, 0, 0, 0, 0, 0, 0, 0, 1, rows, 6145, 8, 0.0, 0.0).is_err());
        assert!(ops.attn_res(&stream, 0, 0, 0, 0, 0, 0, 0, 1, rows, d, usize::MAX, 0.0, 0.0).is_err());
        assert!(ops.blend_rmsnorm_bf16(&stream, 0, 0, 0, 0, 0, 1, rows, 6145, false, false, 0.0).is_err());

        let n = rows * d;
        let dest: Vec<_> = (0..n).map(|i| ((i * 11 % 89) as f32 - 44.0) / 16.0).collect();
        let msg: Vec<_> = (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 32.0).collect();
        let gf: Vec<_> = (0..2 * n).map(|i| ((i * 13 % 113) as f32 - 56.0) / 64.0).collect();
        let nw: Vec<_> = (0..d).map(|i| f32_to_bf16(0.5 + (i % 37) as f32 / 32.0)).collect();
        let dest_d = upload(&ctx, &stream, &dest);
        let msg_d = upload(&ctx, &stream, &msg);
        let gf_d = upload(&ctx, &stream, &gf);
        let nw_d = upload(&ctx, &stream, &nw);
        let out = ctx.alloc_device(n * 2).unwrap();
        ops.blend_rmsnorm_bf16(
            &stream,
            dest_d.ptr(),
            msg_d.ptr(),
            gf_d.ptr(),
            nw_d.ptr(),
            out.ptr(),
            1,
            rows,
            d,
            false,
            false,
            1e-6,
        )
        .unwrap();
        let actual = read::<u16>(&stream, &out);
        for r in 0..rows {
            let blended: Vec<_> = (0..d)
                .map(|c| {
                    let i = r * d + c;
                    let g = r * 2 * d + c;
                    (1.0 - f64::from(gf[g + d]).tanh()) * f64::from(dest[i])
                        + f64::from(gf[g]).tanh() * f64::from(msg[i])
                })
                .collect();
            let rms = (blended.iter().map(|v| v * v).sum::<f64>() / d as f64 + 1e-6).sqrt();
            for c in 0..d {
                let expected = blended[c] / rms * f64::from(bf16_to_f32(nw[c]));
                let actual = f64::from(bf16_to_f32(actual[r * d + c]));
                assert!(
                    (actual - expected).abs() <= 0.004 * expected.abs() + 1e-5,
                    "blend at {r},{c}: actual={actual}, expected={expected}"
                );
            }
        }

        // Include ties with both even and odd low BF16 mantissa bits, on both sides of zero.
        let values: Vec<_> = (0..n)
            .map(|i| {
                let bits = (0x3e00_0000 + (i as u32 % 4096) * 0x10000) | (0x7fff + i as u32 % 3);
                f32::from_bits(bits | ((i as u32 % 2) << 31))
            })
            .collect();
        let src = upload(&ctx, &stream, &values);
        ops.f32_to_bf16(&stream, src.ptr(), out.ptr(), n).unwrap();
        let expected: Vec<_> = values.into_iter().map(f32_to_bf16).collect();
        assert_eq!(read::<u16>(&stream, &out), expected);
    }

    #[test]
    fn gpu_inkling2_argmax_f32_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let ops = Inkling2OpsKernels::load(&ctx).expect("load inkling2_ops.cubin");

        let (rows, vocab) = (5usize, 20003usize);
        let mut logits = vec![-12.5f32; rows * vocab];
        let expected = [0i32, 19999i32, 4097i32, 12345i32, 20002i32];
        // Row 0: tie between index 0 and 15000 (lowest index must win)
        logits[0] = 3.25;
        logits[15000] = 3.25;
        // Row 1: peak near end
        logits[vocab + 19999] = 42.0;
        // Row 2: all negative, tie across partitions
        for v in 0..vocab {
            logits[2 * vocab + v] = -50.0 - ((v % 97) as f32) * 0.1;
        }
        logits[2 * vocab + 4097] = -1.25;
        logits[2 * vocab + 16385] = -1.25;
        // Row 3: unique positive peak
        logits[3 * vocab + 12345] = 7.5;
        // Row 4: very last vocab slot
        logits[4 * vocab + 20002] = 0.0;

        let d_logits = ctx.alloc_device(logits.len() * 4).unwrap();
        let d_pv = ctx.alloc_device(rows * 32 * 4).unwrap();
        let d_pi = ctx.alloc_device(rows * 32 * 4).unwrap();
        let d_out = ctx.alloc_device(rows * 4).unwrap();
        unsafe {
            stream
                .htod_async(d_logits.ptr(), logits.as_ptr() as *const u8, logits.len() * 4)
                .unwrap();
        }
        ops.argmax_f32(&stream, d_logits.ptr(), d_pv.ptr(), d_pi.ptr(), d_out.ptr(), rows, vocab)
            .unwrap();
        let mut h_out = vec![-1i32; rows];
        unsafe {
            stream
                .dtoh_async(h_out.as_mut_ptr() as *mut u8, d_out.ptr(), h_out.len() * 4)
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(h_out, expected);
    }

    #[test]
    fn gpu_inkling2_ctrl_graph_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let ops = Inkling2OpsKernels::load(&ctx).expect("load inkling2_ops.cubin");

        let (rows, nh_q, nh_kv, hd, d_rel, kv_cap, rel_ext) = (4usize, 6usize, 2usize, 128usize, 16usize, 64usize, 16usize);
        let scale = (hd as f32).powf(-0.5);
        let n_splits = 4usize;

        let q0: Vec<u16> = (0..rows * nh_q * hd).map(|i| f32_to_bf16((((i * 23 + 5) % 131) as f32 - 65.0) * 0.04)).collect();
        let r0: Vec<u16> = (0..rows * nh_q * d_rel).map(|i| f32_to_bf16((((i * 31 + 7) % 113) as f32 - 56.0) * 0.05)).collect();
        let qs_w: Vec<u16> = (0..nh_q * hd).map(|i| f32_to_bf16(0.9 + ((i % 13) as f32) * 0.02)).collect();
        let rs_w: Vec<u16> = (0..nh_q * d_rel).map(|i| f32_to_bf16(0.85 + ((i % 11) as f32) * 0.02)).collect();
        let k_in: Vec<u16> = (0..rows * nh_kv * hd).map(|i| f32_to_bf16((((i * 41 + 11) % 127) as f32 - 63.0) * 0.04)).collect();
        let v_in: Vec<u16> = (0..rows * nh_kv * hd).map(|i| f32_to_bf16((((i * 47 + 13) % 139) as f32 - 69.0) * 0.04)).collect();
        let kc_init: Vec<u16> = (0..kv_cap * nh_kv * hd).map(|i| f32_to_bf16((((i * 29 + 3) % 109) as f32 - 54.0) * 0.04)).collect();
        let vc_init: Vec<u16> = (0..kv_cap * nh_kv * hd).map(|i| f32_to_bf16((((i * 37 + 9) % 103) as f32 - 51.0) * 0.04)).collect();
        let gate: Vec<u16> = (0..rows * nh_q * hd).map(|i| f32_to_bf16((((i * 19 + 3) % 97) as f32 - 48.0) * 0.04)).collect();
        let sinks: Vec<u16> = (0..rows * nh_q).map(|i| f32_to_bf16(((i % 15) as f32 - 7.0) * 0.25)).collect();
        let rp: Vec<u16> = (0..rel_ext * d_rel).map(|i| f32_to_bf16((((i * 17 + 2) % 83) as f32 - 41.0) * 0.03)).collect();

        let d_q_g = ctx.alloc_device(q0.len() * 2).unwrap();
        let d_r_g = ctx.alloc_device(r0.len() * 2).unwrap();
        let d_q_e = ctx.alloc_device(q0.len() * 2).unwrap();
        let d_r_e = ctx.alloc_device(r0.len() * 2).unwrap();
        let d_qsw = ctx.alloc_device(qs_w.len() * 2).unwrap();
        let d_rsw = ctx.alloc_device(rs_w.len() * 2).unwrap();
        let d_kin = ctx.alloc_device(k_in.len() * 2).unwrap();
        let d_vin = ctx.alloc_device(v_in.len() * 2).unwrap();
        let d_kc_g = ctx.alloc_device(kc_init.len() * 2).unwrap();
        let d_vc_g = ctx.alloc_device(vc_init.len() * 2).unwrap();
        let d_kc_e = ctx.alloc_device(kc_init.len() * 2).unwrap();
        let d_vc_e = ctx.alloc_device(vc_init.len() * 2).unwrap();
        let d_gate = ctx.alloc_device(gate.len() * 2).unwrap();
        let d_sinks = ctx.alloc_device(sinks.len() * 2).unwrap();
        let d_rp = ctx.alloc_device(rp.len() * 2).unwrap();
        let d_o_g = ctx.alloc_device(q0.len() * 2).unwrap();
        let d_o_e = ctx.alloc_device(q0.len() * 2).unwrap();
        let d_osk_g = ctx.alloc_device(q0.len() * 2).unwrap();
        let d_osk_e = ctx.alloc_device(q0.len() * 2).unwrap();
        let d_pm_g = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
        let d_pl_g = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
        let d_po_g = ctx.alloc_device(rows * nh_q * n_splits * hd * 4).unwrap();
        let d_pm_e = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
        let d_pl_e = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
        let d_po_e = ctx.alloc_device(rows * nh_q * n_splits * hd * 4).unwrap();
        let d_ctrl = ctx.alloc_device(16).unwrap();

        unsafe {
            stream.htod_async(d_qsw.ptr(), qs_w.as_ptr() as *const u8, qs_w.len() * 2).unwrap();
            stream.htod_async(d_rsw.ptr(), rs_w.as_ptr() as *const u8, rs_w.len() * 2).unwrap();
            stream.htod_async(d_kin.ptr(), k_in.as_ptr() as *const u8, k_in.len() * 2).unwrap();
            stream.htod_async(d_vin.ptr(), v_in.as_ptr() as *const u8, v_in.len() * 2).unwrap();
            stream.htod_async(d_gate.ptr(), gate.as_ptr() as *const u8, gate.len() * 2).unwrap();
            stream.htod_async(d_sinks.ptr(), sinks.as_ptr() as *const u8, sinks.len() * 2).unwrap();
            stream.htod_async(d_rp.ptr(), rp.as_ptr() as *const u8, rp.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();

        // Capture a single CUDA Driver Graph using ctrl_ptr for all dynamic-position ops!
        stream.begin_capture().unwrap();
        ops.q_r_clip_logscale_ctrl(
            &stream, d_q_g.ptr(), d_r_g.ptr(), d_qsw.ptr(), d_rsw.ptr(),
            rows, nh_q, hd, d_rel, 0, 8.0, 4.0, true, 16.0, 0.25, d_ctrl.ptr(),
        ).unwrap();
        ops.kv_norm_store_ctrl(
            &stream, d_kin.ptr(), d_vin.ptr(), d_kc_g.ptr(), d_vc_g.ptr(),
            rows, nh_kv, hd, 0, kv_cap, 8.0, 1e-6, d_ctrl.ptr(),
        ).unwrap();
        ops.attn_rel_sink_with_init_ctrl(
            &stream, d_q_g.ptr(), d_r_g.ptr(), d_gate.ptr(), d_sinks.ptr(),
            d_kc_g.ptr(), d_vc_g.ptr(), d_rp.ptr(), d_o_g.ptr(),
            rows, nh_q, nh_kv, 0, kv_cap, 0, rel_ext, scale,
            -1, 0, 0, 0, d_ctrl.ptr(),
        ).unwrap();
        ops.attn_rel_sink_splitk_part_ctrl(
            &stream, d_q_g.ptr(), d_r_g.ptr(), d_kc_g.ptr(), d_vc_g.ptr(), d_rp.ptr(),
            d_pm_g.ptr(), d_pl_g.ptr(), d_po_g.ptr(),
            rows, nh_q, nh_kv, 0, kv_cap, 0, rel_ext, n_splits, scale,
            -1, 0, n_splits, d_ctrl.ptr(),
        ).unwrap();
        ops.attn_rel_sink_splitk_reduce(
            &stream, d_pm_g.ptr(), d_pl_g.ptr(), d_po_g.ptr(), d_gate.ptr(), d_sinks.ptr(),
            d_osk_g.ptr(), rows, nh_q, n_splits,
        ).unwrap();
        let exec = stream.end_capture_instantiate().unwrap();

        // Replay the same captured graph at two different (pos0, hot_start) regimes and verify bit-exact parity!
        for &(pos0, hot_start) in &[(18usize, 0usize), (44usize, 12usize)] {
            let ctrl = [pos0 as i32, 0i32, hot_start as i32, 0i32];
            unsafe {
                stream.htod_async(d_ctrl.ptr(), ctrl.as_ptr() as *const u8, 16).unwrap();
                stream.htod_async(d_q_g.ptr(), q0.as_ptr() as *const u8, q0.len() * 2).unwrap();
                stream.htod_async(d_r_g.ptr(), r0.as_ptr() as *const u8, r0.len() * 2).unwrap();
                stream.htod_async(d_kc_g.ptr(), kc_init.as_ptr() as *const u8, kc_init.len() * 2).unwrap();
                stream.htod_async(d_vc_g.ptr(), vc_init.as_ptr() as *const u8, vc_init.len() * 2).unwrap();
                stream.htod_async(d_q_e.ptr(), q0.as_ptr() as *const u8, q0.len() * 2).unwrap();
                stream.htod_async(d_r_e.ptr(), r0.as_ptr() as *const u8, r0.len() * 2).unwrap();
                stream.htod_async(d_kc_e.ptr(), kc_init.as_ptr() as *const u8, kc_init.len() * 2).unwrap();
                stream.htod_async(d_vc_e.ptr(), vc_init.as_ptr() as *const u8, vc_init.len() * 2).unwrap();
            }
            exec.launch(&stream).unwrap();

            ops.q_r_clip_logscale(
                &stream, d_q_e.ptr(), d_r_e.ptr(), d_qsw.ptr(), d_rsw.ptr(),
                rows, nh_q, hd, d_rel, pos0, 8.0, 4.0, true, 16.0, 0.25,
            ).unwrap();
            ops.kv_norm_store(
                &stream, d_kin.ptr(), d_vin.ptr(), d_kc_e.ptr(), d_vc_e.ptr(),
                rows, nh_kv, hd, pos0, kv_cap, 8.0, 1e-6,
            ).unwrap();
            ops.attn_rel_sink_with_init(
                &stream, d_q_e.ptr(), d_r_e.ptr(), d_gate.ptr(), d_sinks.ptr(),
                d_kc_e.ptr(), d_vc_e.ptr(), d_rp.ptr(), d_o_e.ptr(),
                rows, nh_q, nh_kv, pos0, kv_cap, 0, rel_ext, scale,
                hot_start, 0, 0, 0,
            ).unwrap();
            ops.attn_rel_sink_splitk_part(
                &stream, d_q_e.ptr(), d_r_e.ptr(), d_kc_e.ptr(), d_vc_e.ptr(), d_rp.ptr(),
                d_pm_e.ptr(), d_pl_e.ptr(), d_po_e.ptr(),
                rows, nh_q, nh_kv, pos0, kv_cap, 0, rel_ext, n_splits, scale,
                hot_start, 0, n_splits,
            ).unwrap();
            ops.attn_rel_sink_splitk_reduce(
                &stream, d_pm_e.ptr(), d_pl_e.ptr(), d_po_e.ptr(), d_gate.ptr(), d_sinks.ptr(),
                d_osk_e.ptr(), rows, nh_q, n_splits,
            ).unwrap();

            let mut ho_g = vec![0u16; q0.len()];
            let mut ho_e = vec![0u16; q0.len()];
            let mut hosk_g = vec![0u16; q0.len()];
            let mut hosk_e = vec![0u16; q0.len()];
            unsafe {
                stream.dtoh_async(ho_g.as_mut_ptr() as *mut u8, d_o_g.ptr(), ho_g.len() * 2).unwrap();
                stream.dtoh_async(ho_e.as_mut_ptr() as *mut u8, d_o_e.ptr(), ho_e.len() * 2).unwrap();
                stream.dtoh_async(hosk_g.as_mut_ptr() as *mut u8, d_osk_g.ptr(), hosk_g.len() * 2).unwrap();
                stream.dtoh_async(hosk_e.as_mut_ptr() as *mut u8, d_osk_e.ptr(), hosk_e.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(ho_g, ho_e, "attn_rel_sink_with_init_ctrl mismatch at pos0={pos0} hot_start={hot_start}");
            assert_eq!(hosk_g, hosk_e, "attn_rel_sink_splitk_part_ctrl mismatch at pos0={pos0} hot_start={hot_start}");
        }
    }

    #[test]
    fn gpu_inkling2_shared_prefix_batched_decode_parity() {
        use crate::tiered_kv::{ColdKvFormat, TieredKvConfig, TieredKvKernels, TieredKvLayer};

        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let ops = Inkling2OpsKernels::load(&ctx).expect("load inkling2_ops.cubin");
        let tkv_k = TieredKvKernels::load(&ctx).unwrap();

        let (max_slots, batch, nh_q, nh_kv, hd, d_rel) = (4usize, 3usize, 6usize, 2usize, 128usize, 16usize);
        let c_dim = nh_kv * hd;
        let slot_map: [i32; 3] = [0, 2, 3];
        let d_smap = ctx.alloc_device(slot_map.len() * 4).unwrap();
        unsafe {
            stream.htod_async(d_smap.ptr(), slot_map.as_ptr() as *const u8, slot_map.len() * 4).unwrap();
        }

        // 1. Batched q_r_clip_logscale + static/dynamic sconv parity with indirect slot_map=[0, 2, 3]
        let sw: Vec<u16> = (0..c_dim * 4).map(|i| f32_to_bf16((((i * 23 + 1) % 97) as f32 - 48.0) * 0.02)).collect();
        let dsw: Vec<u16> = (0..4 * c_dim).map(|i| f32_to_bf16((((i * 31 + 5) % 89) as f32 - 44.0) * 0.02)).collect();
        let init_cs: Vec<u16> = (0..3 * c_dim).map(|i| f32_to_bf16((((i * 13 + 3) % 73) as f32 - 36.0) * 0.03)).collect();
        let qs_w: Vec<u16> = (0..nh_q * hd).map(|i| f32_to_bf16(0.9 + ((i % 13) as f32) * 0.02)).collect();
        let rs_w: Vec<u16> = (0..nh_q * d_rel).map(|i| f32_to_bf16(0.85 + ((i % 11) as f32) * 0.02)).collect();

        let d_sw = ctx.alloc_device(sw.len() * 2).unwrap();
        let d_dsw = ctx.alloc_device(dsw.len() * 2).unwrap();
        let d_qsw = ctx.alloc_device(qs_w.len() * 2).unwrap();
        let d_rsw = ctx.alloc_device(rs_w.len() * 2).unwrap();
        let d_cs_st = ctx.alloc_device(max_slots * 3 * c_dim * 2).unwrap();
        let d_cs_dy = ctx.alloc_device(max_slots * 3 * c_dim * 2).unwrap();
        unsafe {
            stream.htod_async(d_sw.ptr(), sw.as_ptr() as *const u8, sw.len() * 2).unwrap();
            stream.htod_async(d_dsw.ptr(), dsw.as_ptr() as *const u8, dsw.len() * 2).unwrap();
            stream.htod_async(d_qsw.ptr(), qs_w.as_ptr() as *const u8, qs_w.len() * 2).unwrap();
            stream.htod_async(d_rsw.ptr(), rs_w.as_ptr() as *const u8, rs_w.len() * 2).unwrap();
        }
        for s in 0..max_slots {
            unsafe {
                stream.htod_async(d_cs_st.at(s * 3 * c_dim * 2), init_cs.as_ptr() as *const u8, init_cs.len() * 2).unwrap();
                stream.htod_async(d_cs_dy.at(s * 3 * c_dim * 2), init_cs.as_ptr() as *const u8, init_cs.len() * 2).unwrap();
            }
        }
        let mut ref_cs_st = Vec::new();
        let mut ref_cs_dy = Vec::new();
        for _ in 0..batch {
            let cs1 = ctx.alloc_device(init_cs.len() * 2).unwrap();
            let cs2 = ctx.alloc_device(init_cs.len() * 2).unwrap();
            unsafe {
                stream.htod_async(cs1.ptr(), init_cs.as_ptr() as *const u8, init_cs.len() * 2).unwrap();
                stream.htod_async(cs2.ptr(), init_cs.as_ptr() as *const u8, init_cs.len() * 2).unwrap();
            }
            ref_cs_st.push(cs1);
            ref_cs_dy.push(cs2);
        }

        let d_x = ctx.alloc_device(batch * c_dim * 2).unwrap();
        let d_dynw = ctx.alloc_device(batch * nh_kv * 4 * 2).unwrap();
        let d_ost_b = ctx.alloc_device(batch * c_dim * 2).unwrap();
        let d_ost_r = ctx.alloc_device(batch * c_dim * 2).unwrap();
        let d_ody_b = ctx.alloc_device(batch * c_dim * 2).unwrap();
        let d_ody_r = ctx.alloc_device(batch * c_dim * 2).unwrap();
        let d_qb = ctx.alloc_device(batch * nh_q * hd * 2).unwrap();
        let d_rb = ctx.alloc_device(batch * nh_q * d_rel * 2).unwrap();
        let d_qr = ctx.alloc_device(batch * nh_q * hd * 2).unwrap();
        let d_rr = ctx.alloc_device(batch * nh_q * d_rel * 2).unwrap();
        let d_rpos = ctx.alloc_device(batch * 4).unwrap();

        for step in 0..3usize {
            let xv: Vec<u16> = (0..batch * c_dim).map(|i| f32_to_bf16((((i * 37 + step * 19 + 9) % 199) as f32 - 99.0) * 0.03)).collect();
            let dw: Vec<u16> = (0..batch * nh_kv * 4).map(|i| f32_to_bf16((((i * 17 + step * 7 + 3) % 79) as f32 - 39.0) * 0.02)).collect();
            let qv: Vec<u16> = (0..batch * nh_q * hd).map(|i| f32_to_bf16((((i * 23 + step * 11 + 5) % 131) as f32 - 65.0) * 0.04)).collect();
            let rv: Vec<u16> = (0..batch * nh_q * d_rel).map(|i| f32_to_bf16((((i * 31 + step * 13 + 7) % 113) as f32 - 56.0) * 0.05)).collect();
            let rpos = [15i32 + step as i32, 32i32 + step as i32, 88i32 + step as i32];
            unsafe {
                stream.htod_async(d_x.ptr(), xv.as_ptr() as *const u8, xv.len() * 2).unwrap();
                stream.htod_async(d_dynw.ptr(), dw.as_ptr() as *const u8, dw.len() * 2).unwrap();
                stream.htod_async(d_qb.ptr(), qv.as_ptr() as *const u8, qv.len() * 2).unwrap();
                stream.htod_async(d_rb.ptr(), rv.as_ptr() as *const u8, rv.len() * 2).unwrap();
                stream.htod_async(d_qr.ptr(), qv.as_ptr() as *const u8, qv.len() * 2).unwrap();
                stream.htod_async(d_rr.ptr(), rv.as_ptr() as *const u8, rv.len() * 2).unwrap();
                stream.htod_async(d_rpos.ptr(), rpos.as_ptr() as *const u8, rpos.len() * 4).unwrap();
            }
            ops.sconv_static_batched(&stream, d_x.ptr(), d_sw.ptr(), d_cs_st.ptr(), d_ost_b.ptr(), d_smap.ptr(), batch, c_dim).unwrap();
            ops.sconv_dynamic_batched(&stream, d_x.ptr(), d_dsw.ptr(), d_dynw.ptr(), d_cs_dy.ptr(), d_ody_b.ptr(), d_smap.ptr(), batch, c_dim, nh_kv, hd).unwrap();
            ops.q_r_clip_logscale_batched(&stream, d_qb.ptr(), d_rb.ptr(), d_qsw.ptr(), d_rsw.ptr(), d_rpos.ptr(), batch, nh_q, hd, d_rel, 8.0, 4.0, true, 16.0, 0.25).unwrap();
            for r in 0..batch {
                ops.sconv_static_bf16(&stream, d_x.at(r * c_dim * 2), d_sw.ptr(), ref_cs_st[r].ptr(), d_ost_r.at(r * c_dim * 2), 1, c_dim, true).unwrap();
                ops.sconv_dynamic_bf16(&stream, d_x.at(r * c_dim * 2), d_dsw.ptr(), d_dynw.at(r * nh_kv * 4 * 2), ref_cs_dy[r].ptr(), d_ody_r.at(r * c_dim * 2), 1, c_dim, nh_kv, hd, true).unwrap();
                ops.q_r_clip_logscale(&stream, d_qr.at(r * nh_q * hd * 2), d_rr.at(r * nh_q * d_rel * 2), d_qsw.ptr(), d_rsw.ptr(), 1, nh_q, hd, d_rel, rpos[r] as usize, 8.0, 4.0, true, 16.0, 0.25).unwrap();
            }
            let mut h1 = vec![0u16; batch * c_dim];
            let mut h2 = vec![0u16; batch * c_dim];
            let mut h3 = vec![0u16; batch * c_dim];
            let mut h4 = vec![0u16; batch * c_dim];
            let mut hqb = vec![0u16; batch * nh_q * hd];
            let mut hqr = vec![0u16; batch * nh_q * hd];
            let mut hrb = vec![0u16; batch * nh_q * d_rel];
            let mut hrr = vec![0u16; batch * nh_q * d_rel];
            unsafe {
                stream.dtoh_async(h1.as_mut_ptr() as *mut u8, d_ost_b.ptr(), h1.len() * 2).unwrap();
                stream.dtoh_async(h2.as_mut_ptr() as *mut u8, d_ost_r.ptr(), h2.len() * 2).unwrap();
                stream.dtoh_async(h3.as_mut_ptr() as *mut u8, d_ody_b.ptr(), h3.len() * 2).unwrap();
                stream.dtoh_async(h4.as_mut_ptr() as *mut u8, d_ody_r.ptr(), h4.len() * 2).unwrap();
                stream.dtoh_async(hqb.as_mut_ptr() as *mut u8, d_qb.ptr(), hqb.len() * 2).unwrap();
                stream.dtoh_async(hqr.as_mut_ptr() as *mut u8, d_qr.ptr(), hqr.len() * 2).unwrap();
                stream.dtoh_async(hrb.as_mut_ptr() as *mut u8, d_rb.ptr(), hrb.len() * 2).unwrap();
                stream.dtoh_async(hrr.as_mut_ptr() as *mut u8, d_rr.ptr(), hrr.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(h1, h2, "sconv_static_batched mismatch");
            assert_eq!(h3, h4, "sconv_dynamic_batched mismatch");
            assert_eq!(hqb, hqr, "q_r_clip_logscale_batched Q mismatch");
            assert_eq!(hrb, hrr, "q_r_clip_logscale_batched R mismatch");
        }

        // 2. Global Layer with WHT-Q4 TieredKvLayer cold+sink+hot prefix + private branch suffix
        // Note: hot_window == rel_extent (64) guarantees all cold+sink tokens have dist >= rel_extent (zero rel bias)!
        let (prefix_len, rel_ext, suffix_cap) = (160usize, 64usize, 16usize);
        let scale = (hd as f32).powf(-0.5);
        let tkv_cfg = TieredKvConfig {
            cold_fmt: ColdKvFormat::WhtQ4,
            n_sink: 8,
            hot_window: rel_ext,
            flush_block: 32,
            ..TieredKvConfig::default()
        };
        let mut shared_kv = TieredKvLayer::alloc(&ctx, tkv_cfg, 256, nh_kv, hd, 32).unwrap();
        let mut ref_kvs: Vec<TieredKvLayer> = (0..batch)
            .map(|_| TieredKvLayer::alloc(&ctx, tkv_cfg, 256, nh_kv, hd, 32).unwrap())
            .collect();
        let rp: Vec<u16> = (0..rel_ext * d_rel).map(|i| f32_to_bf16((((i * 17 + 2) % 83) as f32 - 41.0) * 0.03)).collect();
        let d_rp = ctx.alloc_device(rp.len() * 2).unwrap();
        unsafe { stream.htod_async(d_rp.ptr(), rp.as_ptr() as *const u8, rp.len() * 2).unwrap(); }

        let d_kin = ctx.alloc_device(32 * nh_kv * hd * 2).unwrap();
        let d_vin = ctx.alloc_device(32 * nh_kv * hd * 2).unwrap();
        for c0 in (0..prefix_len).step_by(32) {
            let kk: Vec<u16> = (0..32 * nh_kv * hd).map(|i| f32_to_bf16((((i * 41 + c0 * 7 + 11) % 127) as f32 - 63.0) * 0.04)).collect();
            let vv: Vec<u16> = (0..32 * nh_kv * hd).map(|i| f32_to_bf16((((i * 47 + c0 * 5 + 13) % 139) as f32 - 69.0) * 0.04)).collect();
            unsafe {
                stream.htod_async(d_kin.ptr(), kk.as_ptr() as *const u8, kk.len() * 2).unwrap();
                stream.htod_async(d_vin.ptr(), vv.as_ptr() as *const u8, vv.len() * 2).unwrap();
            }
            ops.kv_norm_store(&stream, d_kin.ptr(), d_vin.ptr(), shared_kv.hot_k_ptr(), shared_kv.hot_v_ptr(), 32, nh_kv, hd, c0, shared_kv.hot_cap, 8.0, 1e-6).unwrap();
            shared_kv.on_kv_written(&tkv_k, &stream, c0, 32).unwrap();
            shared_kv.maybe_evict(&tkv_k, &stream, c0 + 32).unwrap();
            for kv in &mut ref_kvs {
                ops.kv_norm_store(&stream, d_kin.ptr(), d_vin.ptr(), kv.hot_k_ptr(), kv.hot_v_ptr(), 32, nh_kv, hd, c0, kv.hot_cap, 8.0, 1e-6).unwrap();
                kv.on_kv_written(&tkv_k, &stream, c0, 32).unwrap();
                kv.maybe_evict(&tkv_k, &stream, c0 + 32).unwrap();
            }
        }
        assert!(shared_kv.cold_len() > 0);

        let d_bk = ctx.alloc_device(max_slots * suffix_cap * nh_kv * hd * 2).unwrap();
        let d_bv = ctx.alloc_device(max_slots * suffix_cap * nh_kv * hd * 2).unwrap();
        let d_sidx = ctx.alloc_device(batch * 4).unwrap();
        let d_slen = ctx.alloc_device(batch * 4).unwrap();
        let d_gate = ctx.alloc_device(batch * nh_q * hd * 2).unwrap();
        let d_sinks = ctx.alloc_device(batch * nh_q * 2).unwrap();
        let total_splits = 16usize;
        let d_pm = ctx.alloc_device(batch * nh_q * total_splits * 4).unwrap();
        let d_pl = ctx.alloc_device(batch * nh_q * total_splits * 4).unwrap();
        let d_po = ctx.alloc_device(batch * nh_q * total_splits * hd * 4).unwrap();
        let d_ob = ctx.alloc_device(batch * nh_q * hd * 2).unwrap();
        let d_or = ctx.alloc_device(batch * nh_q * hd * 2).unwrap();

        for step in 0..4usize {
            let pos = prefix_len + step;
            let rpos = [pos as i32; 3];
            let sidx = [step as i32; 3];
            let slen = [(step + 1) as i32; 3];
            let qv: Vec<u16> = (0..batch * nh_q * hd).map(|i| f32_to_bf16((((i * 23 + step * 17 + 5) % 131) as f32 - 65.0) * 0.04)).collect();
            let rv: Vec<u16> = (0..batch * nh_q * d_rel).map(|i| f32_to_bf16((((i * 31 + step * 13 + 7) % 113) as f32 - 56.0) * 0.05)).collect();
            let kv_s: Vec<u16> = (0..batch * nh_kv * hd).map(|i| f32_to_bf16((((i * 41 + step * 19 + 3) % 127) as f32 - 63.0) * 0.04)).collect();
            let vv_s: Vec<u16> = (0..batch * nh_kv * hd).map(|i| f32_to_bf16((((i * 47 + step * 29 + 9) % 139) as f32 - 69.0) * 0.04)).collect();
            let gv: Vec<u16> = (0..batch * nh_q * hd).map(|i| f32_to_bf16((((i * 19 + step * 3 + 3) % 97) as f32 - 48.0) * 0.04)).collect();
            let sv: Vec<u16> = (0..batch * nh_q).map(|i| f32_to_bf16((((i + step) % 15) as f32 - 7.0) * 0.25)).collect();
            unsafe {
                stream.htod_async(d_qb.ptr(), qv.as_ptr() as *const u8, qv.len() * 2).unwrap();
                stream.htod_async(d_rb.ptr(), rv.as_ptr() as *const u8, rv.len() * 2).unwrap();
                stream.htod_async(d_kin.ptr(), kv_s.as_ptr() as *const u8, kv_s.len() * 2).unwrap();
                stream.htod_async(d_vin.ptr(), vv_s.as_ptr() as *const u8, vv_s.len() * 2).unwrap();
                stream.htod_async(d_gate.ptr(), gv.as_ptr() as *const u8, gv.len() * 2).unwrap();
                stream.htod_async(d_sinks.ptr(), sv.as_ptr() as *const u8, sv.len() * 2).unwrap();
                stream.htod_async(d_rpos.ptr(), rpos.as_ptr() as *const u8, rpos.len() * 4).unwrap();
                stream.htod_async(d_sidx.ptr(), sidx.as_ptr() as *const u8, sidx.len() * 4).unwrap();
                stream.htod_async(d_slen.ptr(), slen.as_ptr() as *const u8, slen.len() * 4).unwrap();
            }
            ops.kv_norm_store_batched(&stream, d_kin.ptr(), d_vin.ptr(), d_bk.ptr(), d_bv.ptr(), d_smap.ptr(), d_sidx.ptr(), batch, nh_kv, hd, suffix_cap, 8.0, 1e-6).unwrap();
            shared_kv.attend_cold_splitk(&tkv_k, &stream, d_qb.ptr(), nh_q * hd, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), batch, nh_q, 6, total_splits, scale).unwrap();
            ops.attn_splitk_shared_prefix(
                &stream, d_qb.ptr(), d_rb.ptr(), shared_kv.hot_k_ptr(), shared_kv.hot_v_ptr(), d_rp.ptr(),
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_rpos.ptr(),
                batch, nh_q, nh_kv, prefix_len, shared_kv.hot_cap, 0, rel_ext, 6, scale, shared_kv.hot_start(), 6, total_splits,
            ).unwrap();
            ops.attn_splitk_branch_suffix(
                &stream, d_qb.ptr(), d_rb.ptr(), d_bk.ptr(), d_bv.ptr(), d_rp.ptr(),
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_smap.ptr(), d_rpos.ptr(), d_slen.ptr(),
                batch, nh_q, nh_kv, prefix_len, suffix_cap, 0, rel_ext, 4, scale, 12, total_splits,
            ).unwrap();
            ops.attn_rel_sink_splitk_reduce(&stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_gate.ptr(), d_sinks.ptr(), d_ob.ptr(), batch, nh_q, total_splits).unwrap();

            for r in 0..batch {
                let kv = &ref_kvs[r];
                ops.kv_norm_store(&stream, d_kin.at(r * nh_kv * hd * 2), d_vin.at(r * nh_kv * hd * 2), kv.hot_k_ptr(), kv.hot_v_ptr(), 1, nh_kv, hd, pos, kv.hot_cap, 8.0, 1e-6).unwrap();
                kv.attend_cold_splitk(&tkv_k, &stream, d_qb.at(r * nh_q * hd * 2), nh_q * hd, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), 1, nh_q, 6, 12, scale).unwrap();
                ops.attn_rel_sink_splitk_part(&stream, d_qb.at(r * nh_q * hd * 2), d_rb.at(r * nh_q * d_rel * 2), kv.hot_k_ptr(), kv.hot_v_ptr(), d_rp.ptr(), d_pm.ptr(), d_pl.ptr(), d_po.ptr(), 1, nh_q, nh_kv, pos, kv.hot_cap, 0, rel_ext, 6, scale, kv.hot_start(), 6, 12).unwrap();
                ops.attn_rel_sink_splitk_reduce(&stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_gate.at(r * nh_q * hd * 2), d_sinks.at(r * nh_q * 2), d_or.at(r * nh_q * hd * 2), 1, nh_q, 12).unwrap();
            }
            let mut hb = vec![0u16; batch * nh_q * hd];
            let mut hr = vec![0u16; batch * nh_q * hd];
            unsafe {
                stream.dtoh_async(hb.as_mut_ptr() as *mut u8, d_ob.ptr(), hb.len() * 2).unwrap();
                stream.dtoh_async(hr.as_mut_ptr() as *mut u8, d_or.ptr(), hr.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            let fb: Vec<f32> = hb.iter().map(|&x| bf16_to_f32(x)).collect();
            let fr: Vec<f32> = hr.iter().map(|&x| bf16_to_f32(x)).collect();
            let cs = cos_sim(&fb, &fr);
            let max_d = fb.iter().zip(fr.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(cs > 0.99999 && max_d < 5e-3, "inkling2 global tiered batched step={step} cos={cs} max_d={max_d}");
        }

        // 3. Local SWA circular window wrap-around (window_size=16, prefix_len=12, suffix_cap=16, 22 steps -> full wrap!)
        let (swa_win, swa_pref, swa_cap) = (16usize, 12usize, 16usize);
        let d_lkp = ctx.alloc_device(swa_win * nh_kv * hd * 2).unwrap();
        let d_lvp = ctx.alloc_device(swa_win * nh_kv * hd * 2).unwrap();
        let mut ref_lk = Vec::new();
        let mut ref_lv = Vec::new();
        let pref_k: Vec<u16> = (0..swa_pref * nh_kv * hd).map(|i| f32_to_bf16((((i * 29 + 3) % 109) as f32 - 54.0) * 0.04)).collect();
        let pref_v: Vec<u16> = (0..swa_pref * nh_kv * hd).map(|i| f32_to_bf16((((i * 37 + 9) % 103) as f32 - 51.0) * 0.04)).collect();
        unsafe {
            stream.htod_async(d_kin.ptr(), pref_k.as_ptr() as *const u8, pref_k.len() * 2).unwrap();
            stream.htod_async(d_vin.ptr(), pref_v.as_ptr() as *const u8, pref_v.len() * 2).unwrap();
        }
        ops.kv_norm_store(&stream, d_kin.ptr(), d_vin.ptr(), d_lkp.ptr(), d_lvp.ptr(), swa_pref, nh_kv, hd, 0, swa_win, 8.0, 1e-6).unwrap();
        for _ in 0..batch {
            let lk = ctx.alloc_device(swa_win * nh_kv * hd * 2).unwrap();
            let lv = ctx.alloc_device(swa_win * nh_kv * hd * 2).unwrap();
            ops.kv_norm_store(&stream, d_kin.ptr(), d_vin.ptr(), lk.ptr(), lv.ptr(), swa_pref, nh_kv, hd, 0, swa_win, 8.0, 1e-6).unwrap();
            ref_lk.push(lk);
            ref_lv.push(lv);
        }
        let d_lbk = ctx.alloc_device(max_slots * swa_cap * nh_kv * hd * 2).unwrap();
        let d_lbv = ctx.alloc_device(max_slots * swa_cap * nh_kv * hd * 2).unwrap();
        for step in 0..22usize {
            let pos = swa_pref + step;
            let rpos = [pos as i32; 3];
            let sidx = [step as i32; 3];
            let slen = [(step + 1) as i32; 3];
            let qv: Vec<u16> = (0..batch * nh_q * hd).map(|i| f32_to_bf16((((i * 19 + step * 7 + 5) % 131) as f32 - 65.0) * 0.04)).collect();
            let rv: Vec<u16> = (0..batch * nh_q * d_rel).map(|i| f32_to_bf16((((i * 29 + step * 11 + 3) % 113) as f32 - 56.0) * 0.05)).collect();
            let kv_s: Vec<u16> = (0..batch * nh_kv * hd).map(|i| f32_to_bf16((((i * 31 + step * 13 + 7) % 127) as f32 - 63.0) * 0.04)).collect();
            let vv_s: Vec<u16> = (0..batch * nh_kv * hd).map(|i| f32_to_bf16((((i * 43 + step * 17 + 1) % 139) as f32 - 69.0) * 0.04)).collect();
            let gv: Vec<u16> = (0..batch * nh_q * hd).map(|i| f32_to_bf16((((i * 13 + step * 5 + 3) % 97) as f32 - 48.0) * 0.04)).collect();
            let sv: Vec<u16> = (0..batch * nh_q).map(|i| f32_to_bf16((((i + step) % 15) as f32 - 7.0) * 0.25)).collect();
            unsafe {
                stream.htod_async(d_qb.ptr(), qv.as_ptr() as *const u8, qv.len() * 2).unwrap();
                stream.htod_async(d_rb.ptr(), rv.as_ptr() as *const u8, rv.len() * 2).unwrap();
                stream.htod_async(d_kin.ptr(), kv_s.as_ptr() as *const u8, kv_s.len() * 2).unwrap();
                stream.htod_async(d_vin.ptr(), vv_s.as_ptr() as *const u8, vv_s.len() * 2).unwrap();
                stream.htod_async(d_gate.ptr(), gv.as_ptr() as *const u8, gv.len() * 2).unwrap();
                stream.htod_async(d_sinks.ptr(), sv.as_ptr() as *const u8, sv.len() * 2).unwrap();
                stream.htod_async(d_rpos.ptr(), rpos.as_ptr() as *const u8, rpos.len() * 4).unwrap();
                stream.htod_async(d_sidx.ptr(), sidx.as_ptr() as *const u8, sidx.len() * 4).unwrap();
                stream.htod_async(d_slen.ptr(), slen.as_ptr() as *const u8, slen.len() * 4).unwrap();
            }
            ops.kv_norm_store_batched(&stream, d_kin.ptr(), d_vin.ptr(), d_lbk.ptr(), d_lbv.ptr(), d_smap.ptr(), d_sidx.ptr(), batch, nh_kv, hd, swa_cap, 8.0, 1e-6).unwrap();
            ops.attn_splitk_shared_prefix(
                &stream, d_qb.ptr(), d_rb.ptr(), d_lkp.ptr(), d_lvp.ptr(), d_rp.ptr(),
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_rpos.ptr(),
                batch, nh_q, nh_kv, swa_pref, swa_win, swa_win, rel_ext, 4, scale, 0, 0, 8,
            ).unwrap();
            ops.attn_splitk_branch_suffix(
                &stream, d_qb.ptr(), d_rb.ptr(), d_lbk.ptr(), d_lbv.ptr(), d_rp.ptr(),
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_smap.ptr(), d_rpos.ptr(), d_slen.ptr(),
                batch, nh_q, nh_kv, swa_pref, swa_cap, swa_win, rel_ext, 4, scale, 4, 8,
            ).unwrap();
            ops.attn_rel_sink_splitk_reduce(&stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_gate.ptr(), d_sinks.ptr(), d_ob.ptr(), batch, nh_q, 8).unwrap();

            for r in 0..batch {
                ops.kv_norm_store(&stream, d_kin.at(r * nh_kv * hd * 2), d_vin.at(r * nh_kv * hd * 2), ref_lk[r].ptr(), ref_lv[r].ptr(), 1, nh_kv, hd, pos, swa_win, 8.0, 1e-6).unwrap();
                ops.attn_rel_sink_splitk(&stream, d_qb.at(r * nh_q * hd * 2), d_rb.at(r * nh_q * d_rel * 2), d_gate.at(r * nh_q * hd * 2), d_sinks.at(r * nh_q * 2), ref_lk[r].ptr(), ref_lv[r].ptr(), d_rp.ptr(), d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_or.at(r * nh_q * hd * 2), 1, nh_q, nh_kv, pos, swa_win, swa_win, rel_ext, 4, scale).unwrap();
            }
            let mut hb = vec![0u16; batch * nh_q * hd];
            let mut hr = vec![0u16; batch * nh_q * hd];
            unsafe {
                stream.dtoh_async(hb.as_mut_ptr() as *mut u8, d_ob.ptr(), hb.len() * 2).unwrap();
                stream.dtoh_async(hr.as_mut_ptr() as *mut u8, d_or.ptr(), hr.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            let fb: Vec<f32> = hb.iter().map(|&x| bf16_to_f32(x)).collect();
            let fr: Vec<f32> = hr.iter().map(|&x| bf16_to_f32(x)).collect();
            let cs = cos_sim(&fb, &fr);
            let max_d = fb.iter().zip(fr.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(cs > 0.99999 && max_d < 5e-3, "inkling2 local SWA wrap step={step} cos={cs} max_d={max_d}");
        }
    }
}
