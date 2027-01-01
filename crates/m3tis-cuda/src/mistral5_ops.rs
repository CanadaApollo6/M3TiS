//! Safe Rust host wrappers and GPU unit tests for Mistral 5 (`NemoChonk`) Ampere/SM86 kernels
//! (`kernels/mistral5_ops.cu`).

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const MISTRAL5_OPS_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mistral5_ops.cubin"));

pub struct Mistral5Ops {
    _module: CudaModule,
    /// Use the parallel router top-k, and let decode waves launch the compact kernels.
    /// Off restores the serial kernels. Output bits are the same either way.
    pub fast_kernels: bool,
    wide_init: CudaFunction,
    wide_read_norm: CudaFunction,
    wide_read2_norm: CudaFunction,
    wide_write: CudaFunction,
    clamped_relu2_bf16: CudaFunction,
    add_bf16: CudaFunction,
    layernorm_bf16: CudaFunction,
    mtp_concat_norm: CudaFunction,
    add_rmsnorm_bf16: CudaFunction,
    router_topk: CudaFunction,
    router_topk_par: CudaFunction,
    mxfp4_w1_act: CudaFunction,
    mxfp4_w2_reduce: CudaFunction,
    mxfp4_w1_act_masked: CudaFunction,
    mxfp4_w2_route_dots: CudaFunction,
    mxfp4_w1_act_compact: CudaFunction,
    mxfp4_w2_route_dots_compact: CudaFunction,
    mxfp4_reduce_route_dots: CudaFunction,
    mxfp4_pf_w1_act: CudaFunction,
    mxfp4_pf_w2: CudaFunction,
    mxfp4_pf_w2_reap: CudaFunction,
    reap_sum_sq: CudaFunction,
    moe_scatter_reduce: CudaFunction,
    gdp_conv1d_silu: CudaFunction,
    gdp_recurrence: CudaFunction,
    rmsnorm_gated_bf16: CudaFunction,
    indexer_k_write: CudaFunction,
    indexer_q_prep: CudaFunction,
    indexer_score_fp8: CudaFunction,
    indexer_topk: CudaFunction,
    kv_write_fp8: CudaFunction,
    kv_write_bf16: CudaFunction,
    mqa_attend_fp8: CudaFunction,
    mqa_attend_bf16: CudaFunction,
    pixtral_patch_conv: CudaFunction,
    pixtral_rope_2d: CudaFunction,
    pixtral_attend: CudaFunction,
    pixtral_patch_merge: CudaFunction,
    gelu_tanh_bf16: CudaFunction,
    scatter_vision_embeds: CudaFunction,
    apply_min_p_f32: CudaFunction,
    argmax_prob_f32: CudaFunction,
}

impl Mistral5Ops {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(MISTRAL5_OPS_CUBIN)?;
        Ok(Self {
            fast_kernels: true,
            wide_init: module.function("m3tis_m5_wide_init")?,
            wide_read_norm: module.function("m3tis_m5_wide_read_norm")?,
            wide_read2_norm: module.function("m3tis_m5_wide_read2_norm")?,
            wide_write: module.function("m3tis_m5_wide_write")?,
            clamped_relu2_bf16: module.function("m3tis_m5_clamped_relu2_bf16")?,
            add_bf16: module.function("m3tis_m5_add_bf16")?,
            layernorm_bf16: module.function("m3tis_m5_layernorm_bf16")?,
            mtp_concat_norm: module.function("m3tis_m5_mtp_concat_norm")?,
            add_rmsnorm_bf16: module.function("m3tis_m5_add_rmsnorm_bf16")?,
            router_topk: module.function("m3tis_m5_router_topk")?,
            router_topk_par: module.function("m3tis_m5_router_topk_par")?,
            mxfp4_w1_act: module.function("m3tis_m5_mxfp4_w1_act")?,
            mxfp4_w2_reduce: module.function("m3tis_m5_mxfp4_w2_reduce")?,
            mxfp4_w1_act_masked: module.function("m3tis_m5_mxfp4_w1_act_masked")?,
            mxfp4_w2_route_dots: module.function("m3tis_m5_mxfp4_w2_route_dots")?,
            mxfp4_w1_act_compact: module.function("m3tis_m5_mxfp4_w1_act_compact")?,
            mxfp4_w2_route_dots_compact: module
                .function("m3tis_m5_mxfp4_w2_route_dots_compact")?,
            mxfp4_reduce_route_dots: module.function("m3tis_m5_mxfp4_reduce_route_dots")?,
            mxfp4_pf_w1_act: module.function("m3tis_m5_mxfp4_pf_w1_act")?,
            mxfp4_pf_w2: module.function("m3tis_m5_mxfp4_pf_w2")?,
            mxfp4_pf_w2_reap: module.function("m3tis_m5_mxfp4_pf_w2_reap")?,
            reap_sum_sq: module.function("m3tis_m5_reap_sum_sq")?,
            moe_scatter_reduce: module.function("m3tis_m5_moe_scatter_reduce")?,
            gdp_conv1d_silu: module.function("m3tis_m5_gdp_conv1d_silu")?,
            gdp_recurrence: module.function("m3tis_m5_gdp_recurrence")?,
            rmsnorm_gated_bf16: module.function("m3tis_m5_rmsnorm_gated_bf16")?,
            indexer_k_write: module.function("m3tis_m5_indexer_k_write")?,
            indexer_q_prep: module.function("m3tis_m5_indexer_q_prep")?,
            indexer_score_fp8: module.function("m3tis_m5_indexer_score_fp8")?,
            indexer_topk: module.function("m3tis_m5_indexer_topk")?,
            kv_write_fp8: module.function("m3tis_m5_kv_write_fp8")?,
            kv_write_bf16: module.function("m3tis_m5_kv_write_bf16")?,
            mqa_attend_fp8: module.function("m3tis_m5_mqa_attend_fp8")?,
            mqa_attend_bf16: module.function("m3tis_m5_mqa_attend_bf16")?,
            pixtral_patch_conv: module.function("m3tis_m5_pixtral_patch_conv")?,
            pixtral_rope_2d: module.function("m3tis_m5_pixtral_rope_2d")?,
            pixtral_attend: module.function("m3tis_m5_pixtral_attend")?,
            pixtral_patch_merge: module.function("m3tis_m5_pixtral_patch_merge")?,
            gelu_tanh_bf16: module.function("m3tis_m5_gelu_tanh_bf16")?,
            scatter_vision_embeds: module.function("m3tis_m5_scatter_vision_embeds")?,
            apply_min_p_f32: module.function("m3tis_m5_apply_min_p_f32")?,
            argmax_prob_f32: module.function("m3tis_m5_argmax_prob_f32")?,
            _module: module,
        })
    }

    pub fn wide_init(
        &self,
        s: &Stream,
        mut emb: CuDevicePtr,
        mut streams: CuDevicePtr,
        t_count: usize,
        d: usize,
        num_streams: usize,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut t_i = t_count as i32;
        let mut d_i = d as i32;
        let mut ns_i = num_streams as i32;
        let mut args: [*mut c_void; 5] = [
            &mut emb as *mut _ as *mut c_void,
            &mut streams as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.wide_init.launch(
                (t_count as u32, d.div_ceil(256) as u32, 1),
                (256, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_read_norm(
        &self,
        s: &Stream,
        mut streams: CuDevicePtr,
        mut read_logit: CuDevicePtr,
        mut norm_w: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        d: usize,
        num_streams: usize,
        mut eps: f32,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut d_i = d as i32;
        let mut ns_i = num_streams as i32;
        let mut args: [*mut c_void; 7] = [
            &mut streams as *mut _ as *mut c_void,
            &mut read_logit as *mut _ as *mut c_void,
            &mut norm_w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.wide_read_norm
                .launch((t_count as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_read2_norm(
        &self,
        s: &Stream,
        mut streams: CuDevicePtr,
        mut read_logit1: CuDevicePtr,
        mut norm_w1: CuDevicePtr,
        mut out1: CuDevicePtr,
        mut read_logit2: CuDevicePtr,
        mut norm_w2: CuDevicePtr,
        mut out2: CuDevicePtr,
        t_count: usize,
        d: usize,
        num_streams: usize,
        mut eps: f32,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut d_i = d as i32;
        let mut ns_i = num_streams as i32;
        let mut args: [*mut c_void; 10] = [
            &mut streams as *mut _ as *mut c_void,
            &mut read_logit1 as *mut _ as *mut c_void,
            &mut norm_w1 as *mut _ as *mut c_void,
            &mut out1 as *mut _ as *mut c_void,
            &mut read_logit2 as *mut _ as *mut c_void,
            &mut norm_w2 as *mut _ as *mut c_void,
            &mut out2 as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.wide_read2_norm
                .launch((t_count as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_write(
        &self,
        s: &Stream,
        mut streams: CuDevicePtr,
        mut update: CuDevicePtr,
        mut extra_update: CuDevicePtr,
        mut write_logit: CuDevicePtr,
        mut retention_logit: CuDevicePtr,
        t_count: usize,
        d: usize,
        num_streams: usize,
        mut max_forget: f32,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut t_i = t_count as i32;
        let mut d_i = d as i32;
        let mut ns_i = num_streams as i32;
        let mut args: [*mut c_void; 9] = [
            &mut streams as *mut _ as *mut c_void,
            &mut update as *mut _ as *mut c_void,
            &mut extra_update as *mut _ as *mut c_void,
            &mut write_logit as *mut _ as *mut c_void,
            &mut retention_logit as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut max_forget as *mut _ as *mut c_void,
        ];
        unsafe {
            self.wide_write.launch(
                (t_count as u32, d.div_ceil(256) as u32, 1),
                (256, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    pub fn clamped_relu2_bf16(
        &self,
        s: &Stream,
        mut input: CuDevicePtr,
        mut output: CuDevicePtr,
        n: usize,
        mut clamp_scale: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_i = n as i32;
        let mut args: [*mut c_void; 4] = [
            &mut input as *mut _ as *mut c_void,
            &mut output as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut clamp_scale as *mut _ as *mut c_void,
        ];
        unsafe {
            self.clamped_relu2_bf16
                .launch((n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    pub fn add_bf16(
        &self,
        s: &Stream,
        mut a: CuDevicePtr,
        mut b: CuDevicePtr,
        mut out: CuDevicePtr,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_i = n as i32;
        let mut args: [*mut c_void; 4] = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.add_bf16
                .launch((n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bf16(
        &self,
        s: &Stream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut b: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        d: usize,
        mut eps: f32,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.layernorm_bf16
                .launch((t_count as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mtp_concat_norm(
        &self,
        s: &Stream,
        mut emb: CuDevicePtr,
        mut h: CuDevicePtr,
        mut norm_e: CuDevicePtr,
        mut norm_h: CuDevicePtr,
        mut out_2d: CuDevicePtr,
        t_count: usize,
        d: usize,
        mut eps: f32,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 7] = [
            &mut emb as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut norm_e as *mut _ as *mut c_void,
            &mut norm_h as *mut _ as *mut c_void,
            &mut out_2d as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mtp_concat_norm
                .launch((t_count as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_bf16(
        &self,
        s: &Stream,
        mut residual: CuDevicePtr,
        mut delta: CuDevicePtr,
        mut norm_w: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        d: usize,
        mut eps: f32,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 6] = [
            &mut residual as *mut _ as *mut c_void,
            &mut delta as *mut _ as *mut c_void,
            &mut norm_w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.add_rmsnorm_bf16
                .launch((t_count as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    /// The parallel kernel holds 4 keys per thread and 32 picked scores.
    fn router_topk_par_supports(num_experts: usize, topk: usize) -> bool {
        num_experts <= 1024 && (1..=num_experts.min(32)).contains(&topk)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_topk(
        &self,
        s: &Stream,
        mut logits: CuDevicePtr,
        mut bias: CuDevicePtr,
        mut topk_ids: CuDevicePtr,
        mut topk_weights: CuDevicePtr,
        t_count: usize,
        num_experts: usize,
        topk: usize,
        mut routed_scale: f32,
        bias_on_logits: bool,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        assert!(num_experts <= 1024);
        let mut ne_i = num_experts as i32;
        let mut tk_i = topk as i32;
        let mut bol_i = i32::from(bias_on_logits);
        let mut args: [*mut c_void; 8] = [
            &mut logits as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
            &mut ne_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut routed_scale as *mut _ as *mut c_void,
            &mut bol_i as *mut _ as *mut c_void,
        ];
        let kernel = if self.fast_kernels && Self::router_topk_par_supports(num_experts, topk) {
            &self.router_topk_par
        } else {
            &self.router_topk
        };
        unsafe { kernel.launch((t_count as u32, 1, 1), (256, 1, 1), 0, s, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_w1_act(
        &self,
        s: &Stream,
        mut x: CuDevicePtr,
        mut w1_lo: CuDevicePtr,
        mut w1_hi: CuDevicePtr,
        mut slots: CuDevicePtr,
        mut route_half_ns: CuDevicePtr,
        mut mid: CuDevicePtr,
        t_count: usize,
        max_half_n: usize,
        k: usize,
        topk: usize,
        capacity: usize,
        hot_slots: usize,
        mut hot_stride: usize,
        mut cold_stride: usize,
        mut clamp_scale: f32,
    ) -> Result<()> {
        let routes = t_count * topk;
        if routes == 0 {
            return Ok(());
        }
        assert!(max_half_n % 4 == 0 && k % 32 == 0);
        let mut hn_i = max_half_n as i32;
        let mut k_i = k as i32;
        let mut tk_i = topk as i32;
        let mut cap_i = capacity as i32;
        let mut hot_i = hot_slots as i32;
        let mut args: [*mut c_void; 14] = [
            &mut x as *mut _ as *mut c_void,
            &mut w1_lo as *mut _ as *mut c_void,
            &mut w1_hi as *mut _ as *mut c_void,
            &mut slots as *mut _ as *mut c_void,
            &mut route_half_ns as *mut _ as *mut c_void,
            &mut mid as *mut _ as *mut c_void,
            &mut hn_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut hot_i as *mut _ as *mut c_void,
            &mut hot_stride as *mut _ as *mut c_void,
            &mut cold_stride as *mut _ as *mut c_void,
            &mut clamp_scale as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp4_w1_act.launch(
                ((max_half_n / 4) as u32, routes as u32, 2),
                (128, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_w2_reduce(
        &self,
        s: &Stream,
        mut mid: CuDevicePtr,
        mut w2: CuDevicePtr,
        mut slots: CuDevicePtr,
        mut route_half_ns: CuDevicePtr,
        mut weights: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        n: usize,
        max_k: usize,
        topk: usize,
        capacity: usize,
        hot_slots: usize,
        mut hot_stride: usize,
        mut cold_stride: usize,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        assert!(n % 4 == 0 && max_k % 32 == 0);
        let mut n_i = n as i32;
        let mut k_i = max_k as i32;
        let mut tk_i = topk as i32;
        let mut cap_i = capacity as i32;
        let mut hot_i = hot_slots as i32;
        let mut args: [*mut c_void; 13] = [
            &mut mid as *mut _ as *mut c_void,
            &mut w2 as *mut _ as *mut c_void,
            &mut slots as *mut _ as *mut c_void,
            &mut route_half_ns as *mut _ as *mut c_void,
            &mut weights as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut hot_i as *mut _ as *mut c_void,
            &mut hot_stride as *mut _ as *mut c_void,
            &mut cold_stride as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp4_w2_reduce.launch(
                ((n / 4) as u32, t_count as u32, 1),
                (128, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_w1_act_masked(
        &self,
        s: &Stream,
        mut x: CuDevicePtr,
        mut w1_lo: CuDevicePtr,
        mut w1_hi: CuDevicePtr,
        mut slots: CuDevicePtr,
        mut route_half_ns: CuDevicePtr,
        mut mid: CuDevicePtr,
        t_count: usize,
        max_half_n: usize,
        k: usize,
        topk: usize,
        capacity: usize,
        hot_slots: usize,
        mut hot_stride: usize,
        mut cold_stride: usize,
        mut clamp_scale: f32,
    ) -> Result<()> {
        let routes = t_count * topk;
        if routes == 0 {
            return Ok(());
        }
        assert!(max_half_n % 4 == 0 && k % 32 == 0);
        let mut hn_i = max_half_n as i32;
        let mut k_i = k as i32;
        let mut tk_i = topk as i32;
        let mut cap_i = capacity as i32;
        let mut hot_i = hot_slots as i32;
        let mut args: [*mut c_void; 14] = [
            &mut x as *mut _ as *mut c_void,
            &mut w1_lo as *mut _ as *mut c_void,
            &mut w1_hi as *mut _ as *mut c_void,
            &mut slots as *mut _ as *mut c_void,
            &mut route_half_ns as *mut _ as *mut c_void,
            &mut mid as *mut _ as *mut c_void,
            &mut hn_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut hot_i as *mut _ as *mut c_void,
            &mut hot_stride as *mut _ as *mut c_void,
            &mut cold_stride as *mut _ as *mut c_void,
            &mut clamp_scale as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp4_w1_act_masked.launch(
                ((max_half_n / 4) as u32, routes as u32, 2),
                (128, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_w2_route_dots(
        &self,
        s: &Stream,
        mut mid: CuDevicePtr,
        mut w2: CuDevicePtr,
        mut slots: CuDevicePtr,
        mut route_half_ns: CuDevicePtr,
        mut route_dots: CuDevicePtr,
        routes: usize,
        n: usize,
        max_k: usize,
        capacity: usize,
        hot_slots: usize,
        mut hot_stride: usize,
        mut cold_stride: usize,
    ) -> Result<()> {
        if routes == 0 {
            return Ok(());
        }
        assert!(n % 4 == 0 && max_k % 32 == 0);
        let mut n_i = n as i32;
        let mut k_i = max_k as i32;
        let mut cap_i = capacity as i32;
        let mut hot_i = hot_slots as i32;
        let mut args: [*mut c_void; 11] = [
            &mut mid as *mut _ as *mut c_void,
            &mut w2 as *mut _ as *mut c_void,
            &mut slots as *mut _ as *mut c_void,
            &mut route_half_ns as *mut _ as *mut c_void,
            &mut route_dots as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut hot_i as *mut _ as *mut c_void,
            &mut hot_stride as *mut _ as *mut c_void,
            &mut cold_stride as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp4_w2_route_dots.launch(
                ((n / 4) as u32, routes as u32, 1),
                (128, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    /// [`Self::mxfp4_w1_act_masked`] for the `nact` routes listed in `act`, launching `tiles` blocks.
    /// Every listed route needs a valid slot and `16 <= half_n <= max_half_n`. `tile0[i]` is the
    /// sum of `half_n / 2` over `act[..i]`, and `tiles` is the full sum.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_w1_act_compact(
        &self,
        s: &Stream,
        mut x: CuDevicePtr,
        mut w1_lo: CuDevicePtr,
        mut w1_hi: CuDevicePtr,
        mut slots: CuDevicePtr,
        mut route_half_ns: CuDevicePtr,
        mut act: CuDevicePtr,
        mut tile0: CuDevicePtr,
        mut mid: CuDevicePtr,
        nact: usize,
        tiles: usize,
        max_half_n: usize,
        k: usize,
        topk: usize,
        hot_slots: usize,
        mut hot_stride: usize,
        mut cold_stride: usize,
        mut clamp_scale: f32,
    ) -> Result<()> {
        if nact == 0 {
            return Ok(());
        }
        assert!(max_half_n % 4 == 0 && k % 32 == 0 && tiles <= nact * max_half_n / 2);
        let mut na_i = nact as i32;
        let mut hn_i = max_half_n as i32;
        let mut k_i = k as i32;
        let mut tk_i = topk as i32;
        let mut hot_i = hot_slots as i32;
        let mut args: [*mut c_void; 16] = [
            &mut x as *mut _ as *mut c_void,
            &mut w1_lo as *mut _ as *mut c_void,
            &mut w1_hi as *mut _ as *mut c_void,
            &mut slots as *mut _ as *mut c_void,
            &mut route_half_ns as *mut _ as *mut c_void,
            &mut act as *mut _ as *mut c_void,
            &mut tile0 as *mut _ as *mut c_void,
            &mut na_i as *mut _ as *mut c_void,
            &mut mid as *mut _ as *mut c_void,
            &mut hn_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut hot_i as *mut _ as *mut c_void,
            &mut hot_stride as *mut _ as *mut c_void,
            &mut cold_stride as *mut _ as *mut c_void,
            &mut clamp_scale as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp4_w1_act_compact
                .launch((tiles as u32, 1, 1), (128, 1, 1), 0, s, &mut args)
        }
    }

    /// [`Self::mxfp4_w2_route_dots`] for the `nact` routes listed in `act`.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_w2_route_dots_compact(
        &self,
        s: &Stream,
        mut mid: CuDevicePtr,
        mut w2: CuDevicePtr,
        mut slots: CuDevicePtr,
        mut route_half_ns: CuDevicePtr,
        mut act: CuDevicePtr,
        mut route_dots: CuDevicePtr,
        nact: usize,
        n: usize,
        max_k: usize,
        hot_slots: usize,
        mut hot_stride: usize,
        mut cold_stride: usize,
    ) -> Result<()> {
        if nact == 0 {
            return Ok(());
        }
        assert!(n % 4 == 0 && max_k % 32 == 0);
        let mut n_i = n as i32;
        let mut k_i = max_k as i32;
        let mut hot_i = hot_slots as i32;
        let mut args: [*mut c_void; 11] = [
            &mut mid as *mut _ as *mut c_void,
            &mut w2 as *mut _ as *mut c_void,
            &mut slots as *mut _ as *mut c_void,
            &mut route_half_ns as *mut _ as *mut c_void,
            &mut act as *mut _ as *mut c_void,
            &mut route_dots as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut hot_i as *mut _ as *mut c_void,
            &mut hot_stride as *mut _ as *mut c_void,
            &mut cold_stride as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp4_w2_route_dots_compact.launch(
                ((n / 4) as u32, nact as u32, 1),
                (128, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    pub fn mxfp4_reduce_route_dots(
        &self,
        s: &Stream,
        mut route_dots: CuDevicePtr,
        mut weights: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        n: usize,
        topk: usize,
    ) -> Result<()> {
        if t_count == 0 || n == 0 {
            return Ok(());
        }
        let mut n_i = n as i32;
        let mut tk_i = topk as i32;
        let mut args: [*mut c_void; 5] = [
            &mut route_dots as *mut _ as *mut c_void,
            &mut weights as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp4_reduce_route_dots.launch(
                (n.div_ceil(256) as u32, t_count as u32, 1),
                (256, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_pf_w1_act(
        &self,
        s: &Stream,
        mut x: CuDevicePtr,
        mut w1_lo: CuDevicePtr,
        mut w1_hi: CuDevicePtr,
        mut slots: CuDevicePtr,
        mut group_half_ns: CuDevicePtr,
        mut offsets: CuDevicePtr,
        mut active: CuDevicePtr,
        mut tokens: CuDevicePtr,
        mut mid: CuDevicePtr,
        t_count: usize,
        routes: usize,
        max_groups: usize,
        max_half_n: usize,
        k: usize,
        capacity: usize,
        hot_slots: usize,
        mut hot_stride: usize,
        mut cold_stride: usize,
        mut clamp_scale: f32,
    ) -> Result<()> {
        if routes == 0 || max_groups == 0 {
            return Ok(());
        }
        assert!(max_half_n % 16 == 0 && k % 32 == 0);
        assert!(
            x % 16 == 0
                && w1_lo % 4 == 0
                && w1_hi % 4 == 0
                && hot_stride % 4 == 0
                && cold_stride % 4 == 0,
            "mxfp4_pf_w1_act requires 16-byte x and 4-byte weight alignment"
        );
        let mut t_i = i32::try_from(t_count).expect("Mistral 5 token count exceeds i32");
        let mut r_i = i32::try_from(routes).expect("Mistral 5 route count exceeds i32");
        let mut hn_i = max_half_n as i32;
        let mut k_i = k as i32;
        let mut cap_i = capacity as i32;
        let mut hot_i = hot_slots as i32;
        let mut args: [*mut c_void; 18] = [
            &mut x as *mut _ as *mut c_void,
            &mut w1_lo as *mut _ as *mut c_void,
            &mut w1_hi as *mut _ as *mut c_void,
            &mut slots as *mut _ as *mut c_void,
            &mut group_half_ns as *mut _ as *mut c_void,
            &mut offsets as *mut _ as *mut c_void,
            &mut active as *mut _ as *mut c_void,
            &mut tokens as *mut _ as *mut c_void,
            &mut mid as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut hn_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut hot_i as *mut _ as *mut c_void,
            &mut hot_stride as *mut _ as *mut c_void,
            &mut cold_stride as *mut _ as *mut c_void,
            &mut clamp_scale as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp4_pf_w1_act.launch(
                ((max_half_n / 16) as u32, max_groups as u32, 2),
                (32, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_pf_w2(
        &self,
        s: &Stream,
        mut mid: CuDevicePtr,
        mut w2: CuDevicePtr,
        mut slots: CuDevicePtr,
        mut group_half_ns: CuDevicePtr,
        mut offsets: CuDevicePtr,
        mut active: CuDevicePtr,
        mut weights: CuDevicePtr,
        mut out_sorted: CuDevicePtr,
        routes: usize,
        max_groups: usize,
        n: usize,
        max_k: usize,
        capacity: usize,
        hot_slots: usize,
        mut hot_stride: usize,
        mut cold_stride: usize,
    ) -> Result<()> {
        if routes == 0 || max_groups == 0 {
            return Ok(());
        }
        assert!(n % 16 == 0 && max_k % 32 == 0);
        assert!(
            mid % 16 == 0 && w2 % 4 == 0 && hot_stride % 4 == 0 && cold_stride % 4 == 0,
            "mxfp4_pf_w2 requires 16-byte mid and 4-byte weight alignment"
        );
        let mut r_i = i32::try_from(routes).expect("Mistral 5 route count exceeds i32");
        let mut n_i = n as i32;
        let mut k_i = max_k as i32;
        let mut cap_i = capacity as i32;
        let mut hot_i = hot_slots as i32;
        let mut args: [*mut c_void; 15] = [
            &mut mid as *mut _ as *mut c_void,
            &mut w2 as *mut _ as *mut c_void,
            &mut slots as *mut _ as *mut c_void,
            &mut group_half_ns as *mut _ as *mut c_void,
            &mut offsets as *mut _ as *mut c_void,
            &mut active as *mut _ as *mut c_void,
            &mut weights as *mut _ as *mut c_void,
            &mut out_sorted as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut hot_i as *mut _ as *mut c_void,
            &mut hot_stride as *mut _ as *mut c_void,
            &mut cold_stride as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp4_pf_w2.launch(
                ((n / 16) as u32, max_groups as u32, 1),
                (32, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    /// Decode an order-preserving IEEE-754 `u32` written by [`Self::mxfp4_pf_w2_reap`] back to `f32`.
    #[inline]
    pub fn decode_ordered_f32(ord: u32) -> f32 {
        let bits = if (ord & 0x8000_0000) != 0 {
            ord & 0x7FFF_FFFF
        } else {
            !ord
        };
        f32::from_bits(bits)
    }

    /// REAP calibration variant of [`Self::mxfp4_pf_w2`]: accumulates unweighted FP32
    /// `||f_e(t)||_2^2` into `reap_sq` (`[routes]` f32) via `partials` (`[routes, n/16]` f32)
    /// in deterministic column order, and order-preserving
    /// `max_d f_e(t)_d` into `reap_max_ord` (`[routes]` u32, pre-zeroed) before gate weighting.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_pf_w2_reap(
        &self,
        s: &Stream,
        mut mid: CuDevicePtr,
        mut w2: CuDevicePtr,
        mut slots: CuDevicePtr,
        mut group_half_ns: CuDevicePtr,
        mut offsets: CuDevicePtr,
        mut active: CuDevicePtr,
        mut weights: CuDevicePtr,
        mut out_sorted: CuDevicePtr,
        mut reap_sq: CuDevicePtr,
        mut reap_max_ord: CuDevicePtr,
        mut partials: CuDevicePtr,
        routes: usize,
        max_groups: usize,
        n: usize,
        max_k: usize,
        capacity: usize,
        hot_slots: usize,
        mut hot_stride: usize,
        mut cold_stride: usize,
    ) -> Result<()> {
        if routes == 0 || max_groups == 0 {
            return Ok(());
        }
        assert!(n % 16 == 0 && max_k % 32 == 0);
        assert!(
            mid % 16 == 0
                && w2 % 4 == 0
                && partials != 0 && partials % 4 == 0
                && reap_sq != 0
                && reap_max_ord != 0
                && reap_sq % 4 == 0
                && reap_max_ord % 4 == 0
                && hot_stride % 4 == 0
                && cold_stride % 4 == 0,
            "mxfp4_pf_w2_reap requires aligned mid/w2/reap/stride pointers"
        );
        let mut r_i = i32::try_from(routes).expect("Mistral 5 route count exceeds i32");
        let mut n_i = n as i32;
        let mut k_i = max_k as i32;
        let mut cap_i = capacity as i32;
        let mut hot_i = hot_slots as i32;
        let mut args = [
            &mut mid as *mut _ as *mut c_void,
            &mut w2 as *mut _ as *mut c_void,
            &mut slots as *mut _ as *mut c_void,
            &mut group_half_ns as *mut _ as *mut c_void,
            &mut offsets as *mut _ as *mut c_void,
            &mut active as *mut _ as *mut c_void,
            &mut weights as *mut _ as *mut c_void,
            &mut out_sorted as *mut _ as *mut c_void,
            &mut partials as *mut _ as *mut c_void,
            &mut reap_max_ord as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut hot_i as *mut _ as *mut c_void,
            &mut hot_stride as *mut _ as *mut c_void,
            &mut cold_stride as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp4_pf_w2_reap.launch(
                ((n / 16) as u32, max_groups as u32, 1),
                (32, 1, 1),
                0,
                s,
                &mut args,
            )?;
            let mut tiles = n_i / 16;
            let mut sum_args = [
                &mut partials as *mut _ as *mut c_void,
                &mut reap_sq as *mut _ as *mut c_void,
                &mut r_i as *mut _ as *mut c_void,
                &mut tiles as *mut _ as *mut c_void,
            ];
            self.reap_sum_sq.launch(
                (routes.div_ceil(128) as u32, 1, 1),
                (128, 1, 1),
                0,
                s,
                &mut sum_args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_scatter_reduce(
        &self,
        s: &Stream,
        mut sorted_out: CuDevicePtr,
        mut inv_perm: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        n: usize,
        topk: usize,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut t_i = i32::try_from(t_count).expect("Mistral 5 token count exceeds i32");
        let mut n_i = n as i32;
        let mut tk_i = topk as i32;
        let mut args: [*mut c_void; 6] = [
            &mut sorted_out as *mut _ as *mut c_void,
            &mut inv_perm as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.moe_scatter_reduce.launch(
                (t_count as u32, n.div_ceil(256) as u32, 1),
                (256, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv1d_silu(
        &self,
        s: &Stream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut conv_state: CuDevicePtr,
        mut state_snaps: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        c: usize,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut t_i = t_count as i32;
        let mut c_i = c as i32;
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut conv_state as *mut _ as *mut c_void,
            &mut state_snaps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gdp_conv1d_silu
                .launch((c.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrence(
        &self,
        s: &Stream,
        mut qkv: CuDevicePtr,
        mut decay_raw: CuDevicePtr,
        mut beta_raw: CuDevicePtr,
        mut a_log: CuDevicePtr,
        mut dt_bias: CuDevicePtr,
        mut ssm_state: CuDevicePtr,
        mut state_snaps: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        n_heads: usize,
        num_householder: usize,
        decay_lower_bound: Option<f32>,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut t_i = t_count as i32;
        let mut nh_i = n_heads as i32;
        let mut hh_i = num_householder as i32;
        let mut has_lb_i = i32::from(decay_lower_bound.is_some());
        let mut lb_f = decay_lower_bound.unwrap_or(0.0);
        let mut args: [*mut c_void; 13] = [
            &mut qkv as *mut _ as *mut c_void,
            &mut decay_raw as *mut _ as *mut c_void,
            &mut beta_raw as *mut _ as *mut c_void,
            &mut a_log as *mut _ as *mut c_void,
            &mut dt_bias as *mut _ as *mut c_void,
            &mut ssm_state as *mut _ as *mut c_void,
            &mut state_snaps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut hh_i as *mut _ as *mut c_void,
            &mut has_lb_i as *mut _ as *mut c_void,
            &mut lb_f as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gdp_recurrence
                .launch((n_heads as u32, 8, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gated_bf16(
        &self,
        s: &Stream,
        mut o: CuDevicePtr,
        mut gate: CuDevicePtr,
        mut w: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        n_heads: usize,
        mut eps: f32,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut nh_i = n_heads as i32;
        let mut args: [*mut c_void; 6] = [
            &mut o as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_gated_bf16.launch(
                (t_count as u32, n_heads as u32, 1),
                (64, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_k_write(
        &self,
        s: &Stream,
        mut k_raw: CuDevicePtr,
        mut ln_w: CuDevicePtr,
        mut ln_b: CuDevicePtr,
        mut positions: CuDevicePtr,
        mut idx_k_cache: CuDevicePtr,
        t_count: usize,
        capacity: usize,
        mut eps: f32,
        mut amax_floor: f32,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut cap_i = capacity as i32;
        let mut args: [*mut c_void; 8] = [
            &mut k_raw as *mut _ as *mut c_void,
            &mut ln_w as *mut _ as *mut c_void,
            &mut ln_b as *mut _ as *mut c_void,
            &mut positions as *mut _ as *mut c_void,
            &mut idx_k_cache as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut amax_floor as *mut _ as *mut c_void,
        ];
        unsafe {
            self.indexer_k_write
                .launch((t_count as u32, 1, 1), (128, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_q_prep(
        &self,
        s: &Stream,
        mut q_raw: CuDevicePtr,
        mut weights_raw: CuDevicePtr,
        mut q_fp8: CuDevicePtr,
        mut weights_eff: CuDevicePtr,
        t_count: usize,
        n_heads: usize,
        mut amax_floor: f32,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut nh_i = n_heads as i32;
        let mut args: [*mut c_void; 6] = [
            &mut q_raw as *mut _ as *mut c_void,
            &mut weights_raw as *mut _ as *mut c_void,
            &mut q_fp8 as *mut _ as *mut c_void,
            &mut weights_eff as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut amax_floor as *mut _ as *mut c_void,
        ];
        unsafe {
            self.indexer_q_prep.launch(
                (t_count as u32, n_heads as u32, 1),
                (128, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_score_fp8(
        &self,
        s: &Stream,
        mut q_fp8: CuDevicePtr,
        mut weights_eff: CuDevicePtr,
        mut idx_k_cache: CuDevicePtr,
        mut positions: CuDevicePtr,
        mut scores: CuDevicePtr,
        t_count: usize,
        max_len: usize,
        n_heads: usize,
        capacity: usize,
        topk: usize,
    ) -> Result<()> {
        if t_count == 0 || max_len == 0 {
            return Ok(());
        }
        let mut nh_i = n_heads as i32;
        let mut cap_i = capacity as i32;
        let mut tk_i = topk as i32;
        let mut args: [*mut c_void; 8] = [
            &mut q_fp8 as *mut _ as *mut c_void,
            &mut weights_eff as *mut _ as *mut c_void,
            &mut idx_k_cache as *mut _ as *mut c_void,
            &mut positions as *mut _ as *mut c_void,
            &mut scores as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.indexer_score_fp8.launch(
                (t_count as u32, max_len.div_ceil(8) as u32, 1),
                (256, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_topk(
        &self,
        s: &Stream,
        mut scores: CuDevicePtr,
        mut positions: CuDevicePtr,
        mut indices: CuDevicePtr,
        mut lens: CuDevicePtr,
        t_count: usize,
        capacity: usize,
        topk: usize,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        assert!(topk <= 2048);
        let mut cap_i = capacity as i32;
        let mut tk_i = topk as i32;
        let mut args: [*mut c_void; 6] = [
            &mut scores as *mut _ as *mut c_void,
            &mut positions as *mut _ as *mut c_void,
            &mut indices as *mut _ as *mut c_void,
            &mut lens as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.indexer_topk
                .launch((t_count as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_write_fp8(
        &self,
        s: &Stream,
        mut k: CuDevicePtr,
        mut v: CuDevicePtr,
        mut positions: CuDevicePtr,
        mut kv_cache: CuDevicePtr,
        t_count: usize,
        capacity: usize,
        mut amax_floor: f32,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut cap_i = capacity as i32;
        let mut args: [*mut c_void; 6] = [
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut positions as *mut _ as *mut c_void,
            &mut kv_cache as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut amax_floor as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kv_write_fp8
                .launch((t_count as u32, 4, 1), (128, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_write_bf16(
        &self,
        s: &Stream,
        mut k: CuDevicePtr,
        mut v: CuDevicePtr,
        mut positions: CuDevicePtr,
        mut kv_cache: CuDevicePtr,
        t_count: usize,
        capacity: usize,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut cap_i = capacity as i32;
        let mut args: [*mut c_void; 5] = [
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut positions as *mut _ as *mut c_void,
            &mut kv_cache as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kv_write_bf16
                .launch((t_count as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mqa_attend_fp8(
        &self,
        s: &Stream,
        mut q: CuDevicePtr,
        mut kv_cache: CuDevicePtr,
        mut positions: CuDevicePtr,
        mut indices: CuDevicePtr,
        mut lens: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        n_q_heads: usize,
        topk: usize,
        capacity: usize,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut nh_i = n_q_heads as i32;
        let mut tk_i = topk as i32;
        let mut cap_i = capacity as i32;
        let mut args: [*mut c_void; 9] = [
            &mut q as *mut _ as *mut c_void,
            &mut kv_cache as *mut _ as *mut c_void,
            &mut positions as *mut _ as *mut c_void,
            &mut indices as *mut _ as *mut c_void,
            &mut lens as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mqa_attend_fp8.launch(
                (t_count as u32, n_q_heads as u32, 1),
                (256, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mqa_attend_bf16(
        &self,
        s: &Stream,
        mut q: CuDevicePtr,
        mut kv_cache: CuDevicePtr,
        mut positions: CuDevicePtr,
        mut indices: CuDevicePtr,
        mut lens: CuDevicePtr,
        mut out: CuDevicePtr,
        t_count: usize,
        n_q_heads: usize,
        topk: usize,
        capacity: usize,
    ) -> Result<()> {
        if t_count == 0 {
            return Ok(());
        }
        let mut nh_i = n_q_heads as i32;
        let mut tk_i = topk as i32;
        let mut cap_i = capacity as i32;
        let mut args: [*mut c_void; 9] = [
            &mut q as *mut _ as *mut c_void,
            &mut kv_cache as *mut _ as *mut c_void,
            &mut positions as *mut _ as *mut c_void,
            &mut indices as *mut _ as *mut c_void,
            &mut lens as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mqa_attend_bf16.launch(
                (t_count as u32, n_q_heads as u32, 1),
                (256, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pixtral_patch_conv(
        &self,
        s: &Stream,
        mut img_chw: CuDevicePtr,
        mut weight: CuDevicePtr,
        mut out: CuDevicePtr,
        h_p: usize,
        w_p: usize,
        patch_size: usize,
        d_out: usize,
    ) -> Result<()> {
        let n_p = h_p * w_p;
        if n_p == 0 {
            return Ok(());
        }
        let mut hp_i = h_p as i32;
        let mut wp_i = w_p as i32;
        let mut ps_i = patch_size as i32;
        let mut do_i = d_out as i32;
        let mut args: [*mut c_void; 7] = [
            &mut img_chw as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut hp_i as *mut _ as *mut c_void,
            &mut wp_i as *mut _ as *mut c_void,
            &mut ps_i as *mut _ as *mut c_void,
            &mut do_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.pixtral_patch_conv.launch(
                (n_p as u32, d_out.div_ceil(128) as u32, 1),
                (128, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pixtral_rope_2d(
        &self,
        s: &Stream,
        mut q: CuDevicePtr,
        mut k: CuDevicePtr,
        h_p: usize,
        w_p: usize,
        n_heads: usize,
        head_dim: usize,
        mut theta: f32,
    ) -> Result<()> {
        let n_p = h_p * w_p;
        if n_p == 0 {
            return Ok(());
        }
        let mut hp_i = h_p as i32;
        let mut wp_i = w_p as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut args: [*mut c_void; 7] = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut hp_i as *mut _ as *mut c_void,
            &mut wp_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
        ];
        unsafe {
            self.pixtral_rope_2d.launch(
                (n_p as u32, n_heads as u32, 1),
                ((head_dim / 2) as u32, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pixtral_attend(
        &self,
        s: &Stream,
        mut q: CuDevicePtr,
        mut k: CuDevicePtr,
        mut v: CuDevicePtr,
        mut out: CuDevicePtr,
        n_patches: usize,
        n_heads: usize,
    ) -> Result<()> {
        if n_patches == 0 {
            return Ok(());
        }
        let mut np_i = n_patches as i32;
        let mut nh_i = n_heads as i32;
        let mut args: [*mut c_void; 6] = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut np_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.pixtral_attend.launch(
                (n_patches as u32, n_heads as u32, 1),
                (128, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pixtral_patch_merge(
        &self,
        s: &Stream,
        mut input: CuDevicePtr,
        mut out: CuDevicePtr,
        h_p: usize,
        w_p: usize,
        d: usize,
        merge: usize,
    ) -> Result<()> {
        let n_m = (h_p / merge) * (w_p / merge);
        if n_m == 0 {
            return Ok(());
        }
        let mut hp_i = h_p as i32;
        let mut wp_i = w_p as i32;
        let mut d_i = d as i32;
        let mut m_i = merge as i32;
        let mut args: [*mut c_void; 6] = [
            &mut input as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut hp_i as *mut _ as *mut c_void,
            &mut wp_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.pixtral_patch_merge.launch(
                (n_m as u32, d.div_ceil(256) as u32, 1),
                (256, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    pub fn gelu_tanh_bf16(
        &self,
        s: &Stream,
        mut input: CuDevicePtr,
        mut out: CuDevicePtr,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_i = n as i32;
        let mut args: [*mut c_void; 3] = [
            &mut input as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gelu_tanh_bf16
                .launch((n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scatter_vision_embeds(
        &self,
        s: &Stream,
        mut tok_embeds: CuDevicePtr,
        mut vis_embeds: CuDevicePtr,
        mut img_positions: CuDevicePtr,
        n_img_tokens: usize,
        d: usize,
    ) -> Result<()> {
        if n_img_tokens == 0 {
            return Ok(());
        }
        let mut n_i = n_img_tokens as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 5] = [
            &mut tok_embeds as *mut _ as *mut c_void,
            &mut vis_embeds as *mut _ as *mut c_void,
            &mut img_positions as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.scatter_vision_embeds.launch(
                (n_img_tokens as u32, d.div_ceil(256) as u32, 1),
                (256, 1, 1),
                0,
                s,
                &mut args,
            )
        }
    }

    pub fn apply_min_p_f32(
        &self,
        s: &Stream,
        mut logits: CuDevicePtr,
        rows: usize,
        vocab: usize,
        mut temperature: f32,
        mut min_p: f32,
    ) -> Result<()> {
        if rows == 0 || min_p <= 0.0 || temperature <= 0.0 {
            return Ok(());
        }
        let mut v_i = vocab as i32;
        let mut args: [*mut c_void; 4] = [
            &mut logits as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
            &mut temperature as *mut _ as *mut c_void,
            &mut min_p as *mut _ as *mut c_void,
        ];
        unsafe {
            self.apply_min_p_f32
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }

    /// Fused exact greedy argmax + top-1 softmax probability `p_max` over `logits[rows, vocab]`.
    /// Writes packed `{int32 id, float p_max}` (`id` in low 32 bits, `p_max` in high 32 bits) to
    /// `out_pair` (`rows * 8` bytes). Matches `m3tis_dice_sample_f32` greedy lowest-ID tie-break.
    pub fn argmax_prob_f32(
        &self,
        s: &Stream,
        mut logits: CuDevicePtr,
        mut out_pair: CuDevicePtr,
        rows: usize,
        vocab: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut v_i = vocab as i32;
        let mut args: [*mut c_void; 4] = [
            &mut logits as *mut _ as *mut c_void,
            &mut out_pair as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_prob_f32
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, s, &mut args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(x: f32) -> u16 {
        let bits = x.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb);
        (rounded >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn det_val(seed: usize) -> f32 {
        let mut x = (seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        ((x & 0xffff) as f32 / 32768.0) - 1.0
    }

    fn copy_slice_htod<T>(buf: &crate::DeviceBuf, data: &[T], s: &Stream) -> Result<()> {
        unsafe {
            s.htod_async(buf.ptr(), data.as_ptr() as *const u8, std::mem::size_of_val(data))?;
        }
        s.synchronize()
    }

    fn copy_slice_dtoh<T: Clone + Default>(
        buf: &crate::DeviceBuf,
        len: usize,
        s: &Stream,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::default(); len];
        unsafe {
            s.dtoh_async(
                out.as_mut_ptr() as *mut u8,
                buf.ptr(),
                len * std::mem::size_of::<T>(),
            )?;
        }
        s.synchronize()?;
        Ok(out)
    }

    fn zero_buf(buf: &crate::DeviceBuf, s: &Stream) -> Result<()> {
        assert_eq!(buf.len() % 4, 0);
        s.memset_d32_async(buf.ptr(), 0, buf.len() / 4)
    }

    #[test]
    fn mistral5_wide_residual_router_and_gdp_match_fp64_reference() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let s = ctx.stream().expect("stream");
        let ops = Mistral5Ops::load(&ctx).expect("load Mistral5Ops");

        // 1. Wide residual init -> read2_norm -> write -> read_norm
        let (t_cnt, d, ns) = (3usize, 128usize, 3usize);
        let emb: Vec<u16> = (0..t_cnt * d).map(|i| f32_to_bf16(det_val(i + 1))).collect();
        let upd: Vec<u16> = (0..t_cnt * d).map(|i| f32_to_bf16(det_val(i + 500) * 0.25)).collect();
        let rl = [0.3f32, -0.7, 1.1];
        let wl = [-1.2f32, 0.4, 0.9];
        let retl = [2.5f32, 1.0, -0.5];
        let nw: Vec<u16> = (0..d).map(|i| f32_to_bf16(0.8 + 0.4 * det_val(i + 900))).collect();

        let d_emb = ctx.alloc_device(t_cnt * d * 2).unwrap();
        let d_streams = ctx.alloc_device(t_cnt * ns * d * 2).unwrap();
        let d_upd = ctx.alloc_device(t_cnt * d * 2).unwrap();
        let d_rl = ctx.alloc_device(ns * 4).unwrap();
        let d_wl = ctx.alloc_device(ns * 4).unwrap();
        let d_retl = ctx.alloc_device(ns * 4).unwrap();
        let d_nw = ctx.alloc_device(d * 2).unwrap();
        let d_out = ctx.alloc_device(t_cnt * d * 2).unwrap();

        copy_slice_htod(&d_emb, &emb, &s).unwrap();
        copy_slice_htod(&d_upd, &upd, &s).unwrap();
        copy_slice_htod(&d_rl, &rl, &s).unwrap();
        copy_slice_htod(&d_wl, &wl, &s).unwrap();
        copy_slice_htod(&d_retl, &retl, &s).unwrap();
        copy_slice_htod(&d_nw, &nw, &s).unwrap();

        ops.wide_init(&s, d_emb.ptr(), d_streams.ptr(), t_cnt, d, ns).unwrap();
        ops.wide_write(&s, d_streams.ptr(), d_upd.ptr(), 0, d_wl.ptr(), d_retl.ptr(), t_cnt, d, ns, 0.1).unwrap();
        ops.wide_read_norm(&s, d_streams.ptr(), d_rl.ptr(), d_nw.ptr(), d_out.ptr(), t_cnt, d, ns, 1e-5).unwrap();
        let got_wide: Vec<u16> = copy_slice_dtoh(&d_out, t_cnt * d, &s).unwrap();

        let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
        for t in 0..t_cnt {
            let mut mix_bf = vec![0.0f64; d];
            for i in 0..d {
                let u = bf16_to_f32(upd[t * d + i]) as f64;
                let mut m = 0.0f64;
                for st in 0..ns {
                    let x0 = bf16_to_f32(emb[t * d + i]) as f64;
                    let w = 2.0 * sig(wl[st] as f64);
                    let ret = 1.0 - 0.1 * sig(-(retl[st] as f64));
                    let xs = bf16_to_f32(f32_to_bf16((x0 * ret + u * w) as f32)) as f64;
                    let f = bf16_to_f32(f32_to_bf16(sig(rl[st] as f64) as f32)) as f64;
                    m += f * xs;
                }
                mix_bf[i] = bf16_to_f32(f32_to_bf16(m as f32)) as f64;
            }
            let rms = (mix_bf.iter().map(|v| v * v).sum::<f64>() / d as f64 + 1e-5).sqrt().recip();
            for i in 0..d {
                let want = (mix_bf[i] * rms * bf16_to_f32(nw[i]) as f64) as f32;
                let got = bf16_to_f32(got_wide[t * d + i]);
                assert!((got - want).abs() < 2e-2, "wide residual mismatch at ({t},{i}): {got} vs {want}");
            }
        }

        // 2. Router: both "score" (Nano) and "logit" (Flash) bias spaces!
        let (n_exp, topk) = (64usize, 10usize);
        let logits: Vec<f32> = (0..2 * n_exp).map(|i| det_val(i + 2000) * 3.0).collect();
        let bias: Vec<f32> = (0..n_exp).map(|i| det_val(i + 3000) * 0.5).collect();
        let d_logits = ctx.alloc_device(logits.len() * 4).unwrap();
        let d_bias = ctx.alloc_device(bias.len() * 4).unwrap();
        let d_ids = ctx.alloc_device(2 * topk * 4).unwrap();
        let d_wts = ctx.alloc_device(2 * topk * 4).unwrap();
        copy_slice_htod(&d_logits, &logits, &s).unwrap();
        copy_slice_htod(&d_bias, &bias, &s).unwrap();

        for bias_on_logits in [false, true] {
            ops.router_topk(
                &s,
                d_logits.ptr(),
                d_bias.ptr(),
                d_ids.ptr(),
                d_wts.ptr(),
                2,
                n_exp,
                topk,
                3.16,
                bias_on_logits,
            )
            .unwrap();
            let got_ids: Vec<i32> = copy_slice_dtoh(&d_ids, 2 * topk, &s).unwrap();
            let got_wts: Vec<f32> = copy_slice_dtoh(&d_wts, 2 * topk, &s).unwrap();
            for t in 0..2 {
                let mut pairs: Vec<(f64, usize)> = (0..n_exp)
                    .map(|e| {
                        let l = logits[t * n_exp + e] as f64;
                        let k = if bias_on_logits { l + bias[e] as f64 } else { sig(l) + bias[e] as f64 };
                        (k, e)
                    })
                    .collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let sel: Vec<usize> = pairs[..topk].iter().map(|p| p.1).collect();
                let sum_s: f64 = sel.iter().map(|&e| sig(logits[t * n_exp + e] as f64)).sum();
                for k in 0..topk {
                    assert_eq!(got_ids[t * topk + k] as usize, sel[k], "router id mismatch bol={bias_on_logits}");
                    let want_w = (sig(logits[t * n_exp + sel[k]] as f64) / sum_s * 3.16) as f32;
                    assert!((got_wts[t * topk + k] - want_w).abs() < 1e-5);
                }
            }
        }

        // 3. GDP conv1d + 3-Householder recurrence + RMSNormGated (with lower_bound=-20.0 & state_snaps)
        let (t_gdp, h_gdp, hh) = (4usize, 2usize, 3usize);
        let c_gdp = h_gdp * (128 + hh * 128 + hh * 64);
        let qkv_raw: Vec<u16> = (0..t_gdp * c_gdp).map(|i| f32_to_bf16(det_val(i + 4000) * 0.5)).collect();
        let conv_w: Vec<u16> = (0..c_gdp * 4).map(|i| f32_to_bf16(det_val(i + 5000) * 0.3)).collect();
        let decay_raw: Vec<u16> = (0..t_gdp * h_gdp).map(|i| f32_to_bf16(det_val(i + 6000) * 2.0)).collect();
        let beta_raw: Vec<u16> = (0..t_gdp * h_gdp * hh).map(|i| f32_to_bf16(det_val(i + 7000))).collect();
        let a_log = vec![0.1f32, -0.4];
        let dt_bias = vec![0.5f32, -0.2];
        let gate_raw: Vec<u16> = (0..t_gdp * h_gdp * 64).map(|i| f32_to_bf16(det_val(i + 8000))).collect();
        let onorm_w: Vec<u16> = (0..h_gdp * 64).map(|i| f32_to_bf16(0.9 + 0.2 * det_val(i + 9000))).collect();

        let d_qkv_in = ctx.alloc_device(qkv_raw.len() * 2).unwrap();
        let d_qkv_out = ctx.alloc_device(qkv_raw.len() * 2).unwrap();
        let d_cw = ctx.alloc_device(conv_w.len() * 2).unwrap();
        let d_cst = ctx.alloc_device(c_gdp * 3 * 2).unwrap();
        let d_csnaps = ctx.alloc_device(t_gdp * c_gdp * 3 * 2).unwrap();
        let d_dr = ctx.alloc_device(decay_raw.len() * 2).unwrap();
        let d_br = ctx.alloc_device(beta_raw.len() * 2).unwrap();
        let d_al = ctx.alloc_device(a_log.len() * 4).unwrap();
        let d_dtb = ctx.alloc_device(dt_bias.len() * 4).unwrap();
        let d_ssm = ctx.alloc_device(h_gdp * 64 * 128 * 4).unwrap();
        let d_ssnaps = ctx.alloc_device(t_gdp * h_gdp * 64 * 128 * 4).unwrap();
        let d_gdp_o = ctx.alloc_device(t_gdp * h_gdp * 64 * 2).unwrap();
        let d_gate = ctx.alloc_device(gate_raw.len() * 2).unwrap();
        let d_onw = ctx.alloc_device(onorm_w.len() * 2).unwrap();
        let d_gated = ctx.alloc_device(t_gdp * h_gdp * 64 * 2).unwrap();

        copy_slice_htod(&d_qkv_in, &qkv_raw, &s).unwrap();
        copy_slice_htod(&d_cw, &conv_w, &s).unwrap();
        zero_buf(&d_cst, &s).unwrap();
        copy_slice_htod(&d_dr, &decay_raw, &s).unwrap();
        copy_slice_htod(&d_br, &beta_raw, &s).unwrap();
        copy_slice_htod(&d_al, &a_log, &s).unwrap();
        copy_slice_htod(&d_dtb, &dt_bias, &s).unwrap();
        zero_buf(&d_ssm, &s).unwrap();
        copy_slice_htod(&d_gate, &gate_raw, &s).unwrap();
        copy_slice_htod(&d_onw, &onorm_w, &s).unwrap();

        ops.gdp_conv1d_silu(&s, d_qkv_in.ptr(), d_cw.ptr(), d_cst.ptr(), d_csnaps.ptr(), d_qkv_out.ptr(), t_gdp, c_gdp).unwrap();
        ops.gdp_recurrence(&s, d_qkv_out.ptr(), d_dr.ptr(), d_br.ptr(), d_al.ptr(), d_dtb.ptr(), d_ssm.ptr(), d_ssnaps.ptr(), d_gdp_o.ptr(), t_gdp, h_gdp, hh, Some(-20.0)).unwrap();
        ops.rmsnorm_gated_bf16(&s, d_gdp_o.ptr(), d_gate.ptr(), d_onw.ptr(), d_gated.ptr(), t_gdp, h_gdp, 1e-5).unwrap();

        let got_gated: Vec<u16> = copy_slice_dtoh(&d_gated, t_gdp * h_gdp * 64, &s).unwrap();
        let got_final_ssm: Vec<f32> = copy_slice_dtoh(&d_ssm, h_gdp * 64 * 128, &s).unwrap();
        let got_snaps: Vec<f32> = copy_slice_dtoh(&d_ssnaps, t_gdp * h_gdp * 64 * 128, &s).unwrap();
        // Last snapshot must be bit-identical to final ssm_state!
        assert_eq!(&got_snaps[(t_gdp - 1) * h_gdp * 64 * 128..], &got_final_ssm[..]);

        // CPU FP64 reference for conv1d + 3-Householder GDP + RMSNormGated(norm_before_gate=False)
        let mut c_post = vec![0.0f64; t_gdp * c_gdp];
        for ch in 0..c_gdp {
            let mut st = [0.0f64; 3];
            for t in 0..t_gdp {
                let x = bf16_to_f32(qkv_raw[t * c_gdp + ch]) as f64;
                let acc = bf16_to_f32(conv_w[ch * 4]) as f64 * st[0]
                    + bf16_to_f32(conv_w[ch * 4 + 1]) as f64 * st[1]
                    + bf16_to_f32(conv_w[ch * 4 + 2]) as f64 * st[2]
                    + bf16_to_f32(conv_w[ch * 4 + 3]) as f64 * x;
                c_post[t * c_gdp + ch] = bf16_to_f32(f32_to_bf16((acc * sig(acc)) as f32)) as f64;
                st = [st[1], st[2], x];
            }
        }
        let mut s_ref = vec![0.0f64; h_gdp * 64 * 128];
        let q_dim = h_gdp * 128;
        let k_dim = h_gdp * hh * 128;
        for t in 0..t_gdp {
            for h in 0..h_gdp {
                let d_in = bf16_to_f32(decay_raw[t * h_gdp + h]) as f64 + dt_bias[h] as f64;
                let sp = if d_in <= 20.0 { (1.0 + d_in.exp()).ln() } else { d_in };
                let g = (-(a_log[h] as f64).exp() * sp).max(-20.0);
                let dec = g.exp();
                for idx in 0..64 * 128 {
                    s_ref[h * 64 * 128 + idx] *= dec;
                }
                for u in 0..hh {
                    let k_off = t * c_gdp + q_dim + (h * hh + u) * 128;
                    let k_norm = (c_post[k_off..k_off + 128].iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                    let k_u: Vec<f64> = c_post[k_off..k_off + 128].iter().map(|v| v / k_norm).collect();
                    let beta = sig(bf16_to_f32(beta_raw[(t * h_gdp + h) * hh + u]) as f64);
                    let v_off = t * c_gdp + q_dim + k_dim + (h * hh + u) * 64;
                    for vr in 0..64 {
                        let base = (h * 64 + vr) * 128;
                        let pred: f64 = (0..128).map(|j| s_ref[base + j] * k_u[j]).sum();
                        let delta = beta * (c_post[v_off + vr] - pred);
                        for j in 0..128 {
                            s_ref[base + j] += delta * k_u[j];
                        }
                    }
                }
                let q_off = t * c_gdp + h * 128;
                let q_norm = (c_post[q_off..q_off + 128].iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                let q_sc: Vec<f64> = c_post[q_off..q_off + 128].iter().map(|v| v / q_norm / 128.0f64.sqrt()).collect();
                let mut y = [0.0f64; 64];
                for vr in 0..64 {
                    let base = (h * 64 + vr) * 128;
                    let o_val = bf16_to_f32(f32_to_bf16((0..128).map(|j| s_ref[base + j] * q_sc[j]).sum::<f64>() as f32)) as f64;
                    let gv = bf16_to_f32(gate_raw[(t * h_gdp + h) * 64 + vr]) as f64;
                    y[vr] = o_val * (gv * sig(gv));
                }
                let inv = (y.iter().map(|v| v * v).sum::<f64>() / 64.0 + 1e-5).sqrt().recip();
                for vr in 0..64 {
                    let want = (y[vr] * inv * bf16_to_f32(onorm_w[h * 64 + vr]) as f64) as f32;
                    let got = bf16_to_f32(got_gated[(t * h_gdp + h) * 64 + vr]);
                    assert!((got - want).abs() < 2e-2, "GDP gated mismatch ({t},{h},{vr}): {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn mistral5_dsa_fp8_kv_indexer_and_min_p_match_reference() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let s = ctx.stream().expect("stream");
        let ops = Mistral5Ops::load(&ctx).expect("load Mistral5Ops");

        // Test FP8 KV cache + MQA sparse attention + FP8 Indexer topk + min_p
        let (cap, t_cnt, n_q, topk, n_idx_h) = (256usize, 4usize, 4usize, 32usize, 4usize);
        let q: Vec<u16> = (0..t_cnt * n_q * 256).map(|i| f32_to_bf16(det_val(i + 10) * 0.5)).collect();
        let k_all: Vec<u16> = (0..cap * 256).map(|i| f32_to_bf16(det_val(i + 1000) * 0.5)).collect();
        let v_all: Vec<u16> = (0..cap * 256).map(|i| f32_to_bf16(det_val(i + 50000) * 0.5)).collect();
        let all_pos: Vec<i32> = (0..cap as i32).collect();
        let q_pos: Vec<i32> = vec![10, 64, 127, 255];

        let d_k = ctx.alloc_device(k_all.len() * 2).unwrap();
        let d_v = ctx.alloc_device(v_all.len() * 2).unwrap();
        let d_all_pos = ctx.alloc_device(cap * 4).unwrap();
        let d_kv_fp8 = ctx.alloc_device(cap * 528).unwrap();
        let d_kv_bf16 = ctx.alloc_device(cap * 512 * 2).unwrap();
        let d_q = ctx.alloc_device(q.len() * 2).unwrap();
        let d_q_pos = ctx.alloc_device(t_cnt * 4).unwrap();
        let d_out_fp8 = ctx.alloc_device(t_cnt * n_q * 256 * 2).unwrap();
        let d_out_bf16 = ctx.alloc_device(t_cnt * n_q * 256 * 2).unwrap();

        copy_slice_htod(&d_k, &k_all, &s).unwrap();
        copy_slice_htod(&d_v, &v_all, &s).unwrap();
        copy_slice_htod(&d_all_pos, &all_pos, &s).unwrap();
        copy_slice_htod(&d_q, &q, &s).unwrap();
        copy_slice_htod(&d_q_pos, &q_pos, &s).unwrap();

        ops.kv_write_fp8(&s, d_k.ptr(), d_v.ptr(), d_all_pos.ptr(), d_kv_fp8.ptr(), cap, cap, 0.0).unwrap();
        ops.kv_write_bf16(&s, d_k.ptr(), d_v.ptr(), d_all_pos.ptr(), d_kv_bf16.ptr(), cap, cap).unwrap();
        ops.mqa_attend_fp8(&s, d_q.ptr(), d_kv_fp8.ptr(), d_q_pos.ptr(), 0, 0, d_out_fp8.ptr(), t_cnt, n_q, topk, cap).unwrap();
        ops.mqa_attend_bf16(&s, d_q.ptr(), d_kv_bf16.ptr(), d_q_pos.ptr(), 0, 0, d_out_bf16.ptr(), t_cnt, n_q, topk, cap).unwrap();

        let got_fp8: Vec<u16> = copy_slice_dtoh(&d_out_fp8, t_cnt * n_q * 256, &s).unwrap();
        let got_bf16: Vec<u16> = copy_slice_dtoh(&d_out_bf16, t_cnt * n_q * 256, &s).unwrap();
        let max_diff = got_fp8
            .iter()
            .zip(&got_bf16)
            .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 0.05, "FP8 vs BF16 dense MQA diff too large: {max_diff}");

        // Indexer K write -> Q prep -> score -> topk (with history > topk)
        let idx_k_raw: Vec<u16> = (0..cap * 128).map(|i| f32_to_bf16(det_val(i + 90000))).collect();
        let ln_w: Vec<u16> = vec![f32_to_bf16(1.0); 128];
        let ln_b: Vec<u16> = vec![f32_to_bf16(0.0); 128];
        let idx_q_raw: Vec<u16> = (0..t_cnt * n_idx_h * 128).map(|i| f32_to_bf16(det_val(i + 150000))).collect();
        let idx_w_raw: Vec<u16> = (0..t_cnt * n_idx_h).map(|i| f32_to_bf16(0.5 + 0.5 * det_val(i + 160000))).collect();

        let d_ik = ctx.alloc_device(idx_k_raw.len() * 2).unwrap();
        let d_lnw = ctx.alloc_device(128 * 2).unwrap();
        let d_lnb = ctx.alloc_device(128 * 2).unwrap();
        let d_ik_cache = ctx.alloc_device(cap * 132).unwrap();
        let d_iq = ctx.alloc_device(idx_q_raw.len() * 2).unwrap();
        let d_iw = ctx.alloc_device(idx_w_raw.len() * 2).unwrap();
        let d_iq_fp8 = ctx.alloc_device(t_cnt * n_idx_h * 128).unwrap();
        let d_iw_eff = ctx.alloc_device(t_cnt * n_idx_h * 4).unwrap();
        let d_scores = ctx.alloc_device(t_cnt * cap * 4).unwrap();
        let d_indices = ctx.alloc_device(t_cnt * topk * 4).unwrap();
        let d_lens = ctx.alloc_device(t_cnt * 4).unwrap();

        copy_slice_htod(&d_ik, &idx_k_raw, &s).unwrap();
        copy_slice_htod(&d_lnw, &ln_w, &s).unwrap();
        copy_slice_htod(&d_lnb, &ln_b, &s).unwrap();
        copy_slice_htod(&d_iq, &idx_q_raw, &s).unwrap();
        copy_slice_htod(&d_iw, &idx_w_raw, &s).unwrap();

        ops.indexer_k_write(&s, d_ik.ptr(), d_lnw.ptr(), d_lnb.ptr(), d_all_pos.ptr(), d_ik_cache.ptr(), cap, cap, 1e-6, 1e-10).unwrap();
        ops.indexer_q_prep(&s, d_iq.ptr(), d_iw.ptr(), d_iq_fp8.ptr(), d_iw_eff.ptr(), t_cnt, n_idx_h, 1e-10).unwrap();
        ops.indexer_score_fp8(&s, d_iq_fp8.ptr(), d_iw_eff.ptr(), d_ik_cache.ptr(), d_q_pos.ptr(), d_scores.ptr(), t_cnt, cap, n_idx_h, cap, topk).unwrap();
        ops.indexer_topk(&s, d_scores.ptr(), d_q_pos.ptr(), d_indices.ptr(), d_lens.ptr(), t_cnt, cap, topk).unwrap();

        let got_lens: Vec<i32> = copy_slice_dtoh(&d_lens, t_cnt, &s).unwrap();
        let got_idx: Vec<i32> = copy_slice_dtoh(&d_indices, t_cnt * topk, &s).unwrap();
        assert_eq!(got_lens, vec![11, 32, 32, 32]);
        // Token 0 (pos=10 < topk=32): dense [0..10] + -1 padding
        assert_eq!(&got_idx[..11], &(0..11).collect::<Vec<i32>>()[..]);
        assert!(got_idx[11..topk].iter().all(|&x| x == -1));
        // Token 3 (pos=255): 32 unique valid causal indices in [0..255]
        let mut t3_idx = got_idx[3 * topk..4 * topk].to_vec();
        t3_idx.sort();
        t3_idx.dedup();
        assert_eq!(t3_idx.len(), topk);
        assert!(t3_idx.iter().all(|&p| (0..=255).contains(&p)));

        // min_p filter check
        let logits_mp = vec![10.0f32, 8.0, 4.0, 1.0, -5.0];
        let d_mp = ctx.alloc_device(logits_mp.len() * 4).unwrap();
        copy_slice_htod(&d_mp, &logits_mp, &s).unwrap();
        // cutoff = 10.0 + 1.0 * ln(0.005) = 10.0 - 5.2983 = 4.7017 -> keeps 10.0, 8.0; masks 4.0, 1.0, -5.0!
        ops.apply_min_p_f32(&s, d_mp.ptr(), 1, logits_mp.len(), 1.0, 0.005).unwrap();
        let got_mp: Vec<f32> = copy_slice_dtoh(&d_mp, logits_mp.len(), &s).unwrap();
        assert_eq!(got_mp[0], 10.0);
        assert_eq!(got_mp[1], 8.0);
        assert!(got_mp[2].is_infinite() && got_mp[2].is_sign_negative());
        assert!(got_mp[3].is_infinite() && got_mp[3].is_sign_negative());
        assert!(got_mp[4].is_infinite() && got_mp[4].is_sign_negative());
    }

    #[test]
    fn mistral5_mxfp4_2matrix_decode_and_wmma_prefill_match_cpu() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let s = ctx.stream().expect("stream");
        let ops = Mistral5Ops::load(&ctx).expect("load Mistral5Ops");

        let e2m1: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        // Synthetic 2-expert slab: latent=64, hidden=64 (half_n=32), topk=2, T=2
        let (t_cnt, latent, half_n, topk, cap) = (2usize, 64usize, 32usize, 2usize, 2usize);
        let full_n = 2 * half_n;
        let w1_half_bytes = half_n * (latent / 2) + half_n * (latent / 32);
        let w1_stride = w1_half_bytes.next_multiple_of(4096);
        let w2_bytes = latent * (full_n / 2) + latent * (full_n / 32);
        let w2_stride = w2_bytes.next_multiple_of(4096);

        let build_slab = |rows: usize, cols: usize, stride: usize, seed0: usize| -> Vec<u8> {
            let mut slab = vec![0u8; cap * stride];
            for sl in 0..cap {
                let base = sl * stride;
                let nib_bytes = rows * (cols / 2);
                for i in 0..nib_bytes {
                    let lo = ((seed0 + sl * 997 + i * 31) % 16) as u8;
                    let hi = ((seed0 + sl * 997 + i * 31 + 7) % 16) as u8;
                    slab[base + i] = lo | (hi << 4);
                }
                for g in 0..(rows * (cols / 32)) {
                    slab[base + nib_bytes + g] = 124 + ((seed0 + sl * 17 + g) % 4) as u8; // 2^-3 .. 2^0
                }
            }
            slab
        };
        let w1_lo = build_slab(half_n, latent, w1_stride, 11);
        let w1_hi = build_slab(half_n, latent, w1_stride, 73);
        let w2 = build_slab(latent, full_n, w2_stride, 191);

        let x: Vec<u16> = (0..t_cnt * latent).map(|i| f32_to_bf16(det_val(i + 5) * 0.5)).collect();
        let slots = vec![0i32, 1, 1, 0];
        let weights = vec![2.1f32, 1.06, 1.8, 1.36];

        let d_x = ctx.alloc_device(x.len() * 2).unwrap();
        let d_w1_lo = ctx.alloc_device(w1_lo.len()).unwrap();
        let d_w1_hi = ctx.alloc_device(w1_hi.len()).unwrap();
        let d_w2 = ctx.alloc_device(w2.len()).unwrap();
        let d_slots = ctx.alloc_device(slots.len() * 4).unwrap();
        let d_route_hns = ctx.alloc_device(slots.len() * 4).unwrap();
        let d_wts = ctx.alloc_device(weights.len() * 4).unwrap();
        let d_mid = ctx.alloc_device(t_cnt * topk * full_n * 2).unwrap();
        let d_out_dec = ctx.alloc_device(t_cnt * latent * 2).unwrap();

        copy_slice_htod(&d_x, &x, &s).unwrap();
        copy_slice_htod(&d_w1_lo, &w1_lo, &s).unwrap();
        copy_slice_htod(&d_w1_hi, &w1_hi, &s).unwrap();
        copy_slice_htod(&d_w2, &w2, &s).unwrap();
        copy_slice_htod(&d_slots, &slots, &s).unwrap();
        copy_slice_htod(&d_route_hns, &vec![half_n as i32; slots.len()], &s).unwrap();
        copy_slice_htod(&d_wts, &weights, &s).unwrap();

        ops.mxfp4_w1_act(&s, d_x.ptr(), d_w1_lo.ptr(), d_w1_hi.ptr(), d_slots.ptr(), d_route_hns.ptr(), d_mid.ptr(), t_cnt, half_n, latent, topk, cap, cap, w1_stride, 0, 16.0).unwrap();
        ops.mxfp4_w2_reduce(&s, d_mid.ptr(), d_w2.ptr(), d_slots.ptr(), d_route_hns.ptr(), d_wts.ptr(), d_out_dec.ptr(), t_cnt, latent, full_n, topk, cap, cap, w2_stride, 0).unwrap();
        let got_dec: Vec<u16> = copy_slice_dtoh(&d_out_dec, t_cnt * latent, &s).unwrap();

        // Now run grouped WMMA Tensor-Core prefill on the exact same routes!
        // Group 0 = slot 0 -> routes (tok=0, w=2.1), (tok=1, w=1.36)
        // Group 1 = slot 1 -> routes (tok=0, w=1.06), (tok=1, w=1.8)
        let pf_slots = vec![0i32, 1];
        let pf_hns = vec![half_n as i32, half_n as i32];
        let pf_offsets = vec![0i32, 2, 4];
        let pf_active = vec![2i32];
        let pf_tokens = vec![0i32, 1, 0, 1];
        let pf_weights = vec![2.1f32, 1.36, 1.06, 1.8];
        let pf_inv = vec![0i32, 2, 1, 3]; // tok 0 -> sorted 0,2; tok 1 -> sorted 1,3

        let d_pf_slots = ctx.alloc_device(8).unwrap();
        let d_pf_hns = ctx.alloc_device(8).unwrap();
        let d_pf_off = ctx.alloc_device(12).unwrap();
        let d_pf_act = ctx.alloc_device(4).unwrap();
        let d_pf_tok = ctx.alloc_device(16).unwrap();
        let d_pf_wts = ctx.alloc_device(16).unwrap();
        let d_pf_inv = ctx.alloc_device(16).unwrap();
        let d_pf_mid = ctx.alloc_device(4 * full_n * 2).unwrap();
        let d_pf_sorted = ctx.alloc_device(4 * latent * 2).unwrap();
        let d_out_pf = ctx.alloc_device(t_cnt * latent * 2).unwrap();

        copy_slice_htod(&d_pf_slots, &pf_slots, &s).unwrap();
        copy_slice_htod(&d_pf_hns, &pf_hns, &s).unwrap();
        copy_slice_htod(&d_pf_off, &pf_offsets, &s).unwrap();
        copy_slice_htod(&d_pf_act, &pf_active, &s).unwrap();
        copy_slice_htod(&d_pf_tok, &pf_tokens, &s).unwrap();
        copy_slice_htod(&d_pf_wts, &pf_weights, &s).unwrap();
        copy_slice_htod(&d_pf_inv, &pf_inv, &s).unwrap();

        ops.mxfp4_pf_w1_act(&s, d_x.ptr(), d_w1_lo.ptr(), d_w1_hi.ptr(), d_pf_slots.ptr(), d_pf_hns.ptr(), d_pf_off.ptr(), d_pf_act.ptr(), d_pf_tok.ptr(), d_pf_mid.ptr(), t_cnt, 4, 2, half_n, latent, cap, cap, w1_stride, 0, 16.0).unwrap();
        ops.mxfp4_pf_w2(&s, d_pf_mid.ptr(), d_w2.ptr(), d_pf_slots.ptr(), d_pf_hns.ptr(), d_pf_off.ptr(), d_pf_act.ptr(), d_pf_wts.ptr(), d_pf_sorted.ptr(), 4, 2, latent, full_n, cap, cap, w2_stride, 0).unwrap();
        ops.moe_scatter_reduce(&s, d_pf_sorted.ptr(), d_pf_inv.ptr(), d_out_pf.ptr(), t_cnt, latent, topk).unwrap();
        let got_pf: Vec<u16> = copy_slice_dtoh(&d_out_pf, t_cnt * latent, &s).unwrap();

        let mx_dot_cpu = |xin: &[f64], slab: &[u8], slot: usize, rows: usize, cols: usize, stride: usize, r: usize| -> f64 {
            let base = slot * stride;
            let nib_bytes = rows * (cols / 2);
            let mut sum = 0.0f64;
            for c in 0..cols {
                let b = slab[base + (r * cols + c) / 2];
                let nib = if c & 1 == 0 { b & 15 } else { b >> 4 };
                let sc = f32::from_bits((slab[base + nib_bytes + r * (cols / 32) + c / 32] as u32) << 23) as f64;
                sum += xin[c] * e2m1[nib as usize] * sc;
            }
            sum
        };

        for t in 0..t_cnt {
            let xin: Vec<f64> = (0..latent).map(|c| bf16_to_f32(x[t * latent + c]) as f64).collect();
            let mut want = vec![0.0f64; latent];
            for j in 0..topk {
                let sl = slots[t * topk + j] as usize;
                let wt = weights[t * topk + j] as f64;
                let mut mid_cpu = vec![0.0f64; full_n];
                for r in 0..half_n {
                    let v0 = mx_dot_cpu(&xin, &w1_lo, sl, half_n, latent, w1_stride, r);
                    let c0 = bf16_to_f32(f32_to_bf16((16.0 * (v0 / 16.0).tanh()) as f32)) as f64;
                    mid_cpu[r] = bf16_to_f32(f32_to_bf16((c0.max(0.0).powi(2)) as f32)) as f64;

                    let v1 = mx_dot_cpu(&xin, &w1_hi, sl, half_n, latent, w1_stride, r);
                    let c1 = bf16_to_f32(f32_to_bf16((16.0 * (v1 / 16.0).tanh()) as f32)) as f64;
                    mid_cpu[half_n + r] = bf16_to_f32(f32_to_bf16((c1.max(0.0).powi(2)) as f32)) as f64;
                }
                for r in 0..latent {
                    want[r] += wt * mx_dot_cpu(&mid_cpu, &w2, sl, latent, full_n, w2_stride, r);
                }
            }
            for r in 0..latent {
                let wd = want[r] as f32;
                let gd = bf16_to_f32(got_dec[t * latent + r]);
                let gp = bf16_to_f32(got_pf[t * latent + r]);
                let tol = 0.05 + 0.02 * wd.abs();
                assert!((gd - wd).abs() <= tol, "decode MXFP4 mismatch ({t},{r}): {gd} vs {wd}");
                assert!((gp - wd).abs() <= tol, "prefill WMMA MXFP4 mismatch ({t},{r}): {gp} vs {wd}");
            }
        }
    }

    #[test]
    fn mistral5_mxfp4_variable_width_and_split_slab_decode_and_prefill_parity() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let s = ctx.stream().expect("stream");
        let ops = Mistral5Ops::load(&ctx).expect("load Mistral5Ops");

        let e2m1: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        // Split hot/cold slab layout:
        //   hot_slots = 2: slot 0 (half_n=64, full), slot 1 (half_n=48, partial inside hot slab)
        //   cold_slots = 2: slot 2 (half_n=32, cold max), slot 3 (half_n=16, compact inside cold slab)
        let (t_cnt, latent, max_half_n, topk) = (4usize, 256usize, 64usize, 3usize);
        let max_full_n = 2 * max_half_n;
        let hot_slots = 2usize;
        let cold_slots = 2usize;
        let cap = hot_slots + cold_slots;
        let slot_half_ns = [64usize, 48, 32, 16];

        let w1_bytes_for = |hn: usize| hn * (latent / 2) + hn * (latent / 32);
        let w2_bytes_for = |hn: usize| latent * hn + latent * ((2 * hn) / 32);
        let w1_hot_stride = w1_bytes_for(64).next_multiple_of(4096);
        let w1_cold_stride = w1_bytes_for(32).next_multiple_of(4096);
        let w2_hot_stride = w2_bytes_for(64).next_multiple_of(4096);
        let w2_cold_stride = w2_bytes_for(32).next_multiple_of(4096);
        assert!(w1_cold_stride < w1_hot_stride && w2_cold_stride < w2_hot_stride);

        let slot_off = |sl: usize, hs: usize, cs: usize| -> usize {
            if sl < hot_slots {
                sl * hs
            } else {
                hot_slots * hs + (sl - hot_slots) * cs
            }
        };

        let build_split_slab = |is_w2: bool, hs: usize, cs: usize, seed0: usize| -> Vec<u8> {
            // Fill slack/padding with 0xFF (E8M0 NaN scale 255 + -6.0 nibbles) so any out-of-bounds
            // read past a pruned expert's width immediately poisons the output with NaN!
            let mut slab = vec![0xFFu8; hot_slots * hs + cold_slots * cs];
            for (sl, &hn) in slot_half_ns.iter().enumerate() {
                let base = slot_off(sl, hs, cs);
                let (rows, cols) = if is_w2 { (latent, 2 * hn) } else { (hn, latent) };
                let nib_bytes = rows * (cols / 2);
                for i in 0..nib_bytes {
                    let lo = ((seed0 + sl * 131 + i * 29) % 16) as u8;
                    let hi = ((seed0 + sl * 131 + i * 29 + 5) % 16) as u8;
                    slab[base + i] = lo | (hi << 4);
                }
                for g in 0..(rows * (cols / 32)) {
                    slab[base + nib_bytes + g] = 123 + ((seed0 + sl * 19 + g) % 4) as u8;
                }
            }
            slab
        };

        let w1_lo = build_split_slab(false, w1_hot_stride, w1_cold_stride, 17);
        let w1_hi = build_split_slab(false, w1_hot_stride, w1_cold_stride, 89);
        let w2 = build_split_slab(true, w2_hot_stride, w2_cold_stride, 223);

        let x: Vec<u16> = (0..t_cnt * latent)
            .map(|i| f32_to_bf16(det_val(i + 41) * 0.4))
            .collect();
        // Mix hot, partial-hot, cold, and tiny-cold slots across tokens.
        let routes_slots = vec![
            0i32, 2, 3, // tok 0
            3, 1, 0, // tok 1
            2, 3, 1, // tok 2
            1, 0, 2, // tok 3
        ];
        let routes = t_cnt * topk;
        let route_hns: Vec<i32> = routes_slots
            .iter()
            .map(|&sl| slot_half_ns[sl as usize] as i32)
            .collect();
        let weights: Vec<f32> = (0..routes)
            .map(|i| 0.5 + 0.17 * ((i % 5) as f32))
            .collect();

        let d_x = ctx.alloc_device(x.len() * 2).unwrap();
        let d_w1_lo = ctx.alloc_device(w1_lo.len()).unwrap();
        let d_w1_hi = ctx.alloc_device(w1_hi.len()).unwrap();
        let d_w2 = ctx.alloc_device(w2.len()).unwrap();
        let d_slots = ctx.alloc_device(routes * 4).unwrap();
        let d_route_hns = ctx.alloc_device(routes * 4).unwrap();
        let d_wts = ctx.alloc_device(routes * 4).unwrap();
        let d_mid = ctx.alloc_device(routes * max_full_n * 2).unwrap();
        let d_out_dec = ctx.alloc_device(t_cnt * latent * 2).unwrap();

        copy_slice_htod(&d_x, &x, &s).unwrap();
        copy_slice_htod(&d_w1_lo, &w1_lo, &s).unwrap();
        copy_slice_htod(&d_w1_hi, &w1_hi, &s).unwrap();
        copy_slice_htod(&d_w2, &w2, &s).unwrap();
        copy_slice_htod(&d_slots, &routes_slots, &s).unwrap();
        copy_slice_htod(&d_route_hns, &route_hns, &s).unwrap();
        copy_slice_htod(&d_wts, &weights, &s).unwrap();
        // Poison entire `mid` with BF16 NaN (0x7FC0) so any W2 read past `2 * e_half_n` fails!
        let nan_mid = vec![0x7FC0u16; routes * max_full_n];
        copy_slice_htod(&d_mid, &nan_mid, &s).unwrap();

        ops.mxfp4_w1_act(
            &s,
            d_x.ptr(),
            d_w1_lo.ptr(),
            d_w1_hi.ptr(),
            d_slots.ptr(),
            d_route_hns.ptr(),
            d_mid.ptr(),
            t_cnt,
            max_half_n,
            latent,
            topk,
            cap,
            hot_slots,
            w1_hot_stride,
            w1_cold_stride,
            16.0,
        )
        .unwrap();
        ops.mxfp4_w2_reduce(
            &s,
            d_mid.ptr(),
            d_w2.ptr(),
            d_slots.ptr(),
            d_route_hns.ptr(),
            d_wts.ptr(),
            d_out_dec.ptr(),
            t_cnt,
            latent,
            max_full_n,
            topk,
            cap,
            hot_slots,
            w2_hot_stride,
            w2_cold_stride,
        )
        .unwrap();
        let got_dec: Vec<u16> = copy_slice_dtoh(&d_out_dec, t_cnt * latent, &s).unwrap();

        // Build grouped WMMA prefill plan over the exact same routes & split slabs.
        let mut by_slot = vec![Vec::new(); cap];
        for (r, &sl) in routes_slots.iter().enumerate() {
            by_slot[sl as usize].push(r);
        }
        let pf_slots: Vec<i32> = (0..cap as i32).collect();
        let pf_hns: Vec<i32> = slot_half_ns.iter().map(|&h| h as i32).collect();
        let mut pf_offsets = Vec::with_capacity(cap + 1);
        let mut pf_tokens = Vec::with_capacity(routes);
        let mut pf_weights = Vec::with_capacity(routes);
        let mut pf_inv = vec![-1i32; routes];
        for sl in 0..cap {
            pf_offsets.push(pf_tokens.len() as i32);
            for &r in &by_slot[sl] {
                pf_inv[r] = pf_tokens.len() as i32;
                pf_tokens.push((r / topk) as i32);
                pf_weights.push(weights[r]);
            }
        }
        pf_offsets.push(pf_tokens.len() as i32);
        let pf_active = vec![cap as i32];

        let d_pf_slots = ctx.alloc_device(cap * 4).unwrap();
        let d_pf_hns = ctx.alloc_device(cap * 4).unwrap();
        let d_pf_off = ctx.alloc_device((cap + 1) * 4).unwrap();
        let d_pf_act = ctx.alloc_device(4).unwrap();
        let d_pf_tok = ctx.alloc_device(routes * 4).unwrap();
        let d_pf_wts = ctx.alloc_device(routes * 4).unwrap();
        let d_pf_inv = ctx.alloc_device(routes * 4).unwrap();
        let d_pf_mid = ctx.alloc_device(routes * max_full_n * 2).unwrap();
        let d_pf_sorted = ctx.alloc_device(routes * latent * 2).unwrap();
        let d_out_pf = ctx.alloc_device(t_cnt * latent * 2).unwrap();

        copy_slice_htod(&d_pf_slots, &pf_slots, &s).unwrap();
        copy_slice_htod(&d_pf_hns, &pf_hns, &s).unwrap();
        copy_slice_htod(&d_pf_off, &pf_offsets, &s).unwrap();
        copy_slice_htod(&d_pf_act, &pf_active, &s).unwrap();
        copy_slice_htod(&d_pf_tok, &pf_tokens, &s).unwrap();
        copy_slice_htod(&d_pf_wts, &pf_weights, &s).unwrap();
        copy_slice_htod(&d_pf_inv, &pf_inv, &s).unwrap();
        copy_slice_htod(&d_pf_mid, &nan_mid, &s).unwrap();

        ops.mxfp4_pf_w1_act(
            &s,
            d_x.ptr(),
            d_w1_lo.ptr(),
            d_w1_hi.ptr(),
            d_pf_slots.ptr(),
            d_pf_hns.ptr(),
            d_pf_off.ptr(),
            d_pf_act.ptr(),
            d_pf_tok.ptr(),
            d_pf_mid.ptr(),
            t_cnt,
            routes,
            cap,
            max_half_n,
            latent,
            cap,
            hot_slots,
            w1_hot_stride,
            w1_cold_stride,
            16.0,
        )
        .unwrap();
        ops.mxfp4_pf_w2(
            &s,
            d_pf_mid.ptr(),
            d_w2.ptr(),
            d_pf_slots.ptr(),
            d_pf_hns.ptr(),
            d_pf_off.ptr(),
            d_pf_act.ptr(),
            d_pf_wts.ptr(),
            d_pf_sorted.ptr(),
            routes,
            cap,
            latent,
            max_full_n,
            cap,
            hot_slots,
            w2_hot_stride,
            w2_cold_stride,
        )
        .unwrap();
        ops.moe_scatter_reduce(
            &s,
            d_pf_sorted.ptr(),
            d_pf_inv.ptr(),
            d_out_pf.ptr(),
            t_cnt,
            latent,
            topk,
        )
        .unwrap();
        let got_pf: Vec<u16> = copy_slice_dtoh(&d_out_pf, t_cnt * latent, &s).unwrap();

        let mx_dot_cpu = |xin: &[f64], slab: &[u8], base: usize, rows: usize, cols: usize, r: usize| -> f64 {
            let nib_bytes = rows * (cols / 2);
            let mut sum = 0.0f64;
            for c in 0..cols {
                let b = slab[base + (r * cols + c) / 2];
                let nib = if c & 1 == 0 { b & 15 } else { b >> 4 };
                let sc = f32::from_bits((slab[base + nib_bytes + r * (cols / 32) + c / 32] as u32) << 23) as f64;
                sum += xin[c] * e2m1[nib as usize] * sc;
            }
            sum
        };

        for t in 0..t_cnt {
            let xin: Vec<f64> = (0..latent)
                .map(|c| bf16_to_f32(x[t * latent + c]) as f64)
                .collect();
            let mut want = vec![0.0f64; latent];
            for j in 0..topk {
                let r_idx = t * topk + j;
                let sl = routes_slots[r_idx] as usize;
                let hn = slot_half_ns[sl];
                let wt = weights[r_idx] as f64;
                let w1_base = slot_off(sl, w1_hot_stride, w1_cold_stride);
                let w2_base = slot_off(sl, w2_hot_stride, w2_cold_stride);
                let mut mid_cpu = vec![0.0f64; 2 * hn];
                for r in 0..hn {
                    let v0 = mx_dot_cpu(&xin, &w1_lo, w1_base, hn, latent, r);
                    let c0 = bf16_to_f32(f32_to_bf16((16.0 * (v0 / 16.0).tanh()) as f32)) as f64;
                    mid_cpu[r] = bf16_to_f32(f32_to_bf16((c0.max(0.0).powi(2)) as f32)) as f64;

                    let v1 = mx_dot_cpu(&xin, &w1_hi, w1_base, hn, latent, r);
                    let c1 = bf16_to_f32(f32_to_bf16((16.0 * (v1 / 16.0).tanh()) as f32)) as f64;
                    mid_cpu[hn + r] = bf16_to_f32(f32_to_bf16((c1.max(0.0).powi(2)) as f32)) as f64;
                }
                for r in 0..latent {
                    want[r] += wt * mx_dot_cpu(&mid_cpu, &w2, w2_base, latent, 2 * hn, r);
                }
            }
            for r in 0..latent {
                let wd = want[r] as f32;
                let gd = bf16_to_f32(got_dec[t * latent + r]);
                let gp = bf16_to_f32(got_pf[t * latent + r]);
                assert!(gd.is_finite(), "decode NaN/Inf at ({t},{r})");
                assert!(gp.is_finite(), "prefill NaN/Inf at ({t},{r})");
                let tol = 0.05 + 0.02 * wd.abs();
                assert!((gd - wd).abs() <= tol, "variable-width decode mismatch ({t},{r}): {gd} vs {wd}");
                assert!((gp - wd).abs() <= tol, "variable-width prefill mismatch ({t},{r}): {gp} vs {wd}");
            }
        }
    }

    #[test]
    fn mistral5_parallel_router_topk_matches_serial_kernel() {
        assert!(Mistral5Ops::router_topk_par_supports(512, 10)); // Nano and Flash
        assert!(Mistral5Ops::router_topk_par_supports(1024, 32));
        for (num_experts, topk) in [(1025, 8), (1024, 33), (8, 9), (8, 0)] {
            assert!(!Mistral5Ops::router_topk_par_supports(num_experts, topk));
        }

        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let s = ctx.stream().expect("stream");
        let mut ops = Mistral5Ops::load(&ctx).expect("load Mistral5Ops");
        let (max_rows, max_experts, max_topk) = (4usize, 1024usize, 33usize);
        let d_logits = ctx.alloc_device(max_rows * max_experts * 4).unwrap();
        let d_bias = ctx.alloc_device(max_experts * 4).unwrap();
        let d_ids = ctx.alloc_device(max_rows * max_topk * 4).unwrap();
        let d_wts = ctx.alloc_device(max_rows * max_topk * 4).unwrap();

        // The last geometry is outside the guard, so both settings must run the serial kernel.
        let geometries = [
            (512usize, 10usize), (8, 2), (32, 16), (257, 10), (1000, 31), (1024, 32), (2, 2), (64, 33),
        ];
        let mut compared = 0usize;
        for (gi, &(num_experts, topk)) in geometries.iter().enumerate() {
            let random: Vec<f32> = (0..max_rows * num_experts)
                .map(|i| det_val(i + 7919 * gi) * 6.0)
                .collect();
            // Few distinct values, so most picks are decided by the lowest index.
            let ties: Vec<f32> = random.iter().map(|v| (v * 0.5).round()).collect();
            let flat = vec![0.25f32; random.len()];
            let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1e30, -1e30];
            let mut extreme = random.clone();
            for (i, v) in extreme.iter_mut().enumerate().filter(|(i, _)| i % 3 == 0) {
                *v = specials[(i / 3) % specials.len()];
            }
            let small_bias: Vec<f32> = (0..num_experts).map(|e| det_val(e + 31) * 0.1).collect();
            // REAP masks: this many live experts, spread over the whole range.
            let masked = |live: usize| -> Vec<f32> {
                let mut bias = vec![f32::NEG_INFINITY; num_experts];
                for i in 0..live {
                    bias[(i * num_experts / live + 1) % num_experts] = 0.05;
                }
                bias
            };
            let biases = [
                None,
                Some(vec![0.0; num_experts]),
                Some(small_bias),
                Some(masked(num_experts.div_ceil(2).max(topk))),
                Some(masked(topk)),
                // Fewer live experts than picks: the rest are masked, lowest index first.
                Some(masked(topk - 1)),
                Some(masked(1)),
                Some(vec![f32::NEG_INFINITY; num_experts]),
            ];
            for logits in [&random, &ties, &flat, &extreme] {
                copy_slice_htod(&d_logits, logits, &s).unwrap();
                for bias in &biases {
                    if let Some(bias) = bias {
                        copy_slice_htod(&d_bias, bias, &s).unwrap();
                    }
                    for (rows, on_logits) in (1..=max_rows).flat_map(|r| [(r, false), (r, true)]) {
                        let mut run = |fast: bool| {
                            ops.fast_kernels = fast;
                            for d in [&d_ids, &d_wts] {
                                s.memset_d32_async(d.ptr(), 0xDEAD_BEEF, d.len() / 4).unwrap();
                            }
                            ops.router_topk(
                                &s,
                                d_logits.ptr(),
                                bias.as_ref().map_or(0, |_| d_bias.ptr()),
                                d_ids.ptr(),
                                d_wts.ptr(),
                                rows,
                                num_experts,
                                topk,
                                2.5,
                                on_logits,
                            )
                            .unwrap();
                            // Whole buffers, so a write past `rows * topk` also shows up.
                            let ids: Vec<u32> =
                                copy_slice_dtoh(&d_ids, max_rows * max_topk, &s).unwrap();
                            let wts: Vec<u32> =
                                copy_slice_dtoh(&d_wts, max_rows * max_topk, &s).unwrap();
                            (ids, wts)
                        };
                        let serial = run(false);
                        assert!(serial.0[..rows * topk].iter().all(|&e| (e as usize) < num_experts));
                        assert_eq!(
                            run(true),
                            serial,
                            "E={num_experts} K={topk} rows={rows} on_logits={on_logits} bias={bias:?}"
                        );
                        compared += rows * topk;
                    }
                }
            }
        }
        eprintln!("router top-k: {compared} picks compared, 0 mismatches");
    }

    #[test]
    fn mistral5_compact_wave_kernels_match_masked_kernels() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let s = ctx.stream().expect("stream");
        let ops = Mistral5Ops::load(&ctx).expect("load Mistral5Ops");

        // `2 * half_n` lands on both sides of the 256- and 512-column strides of the paired loop.
        let slot_half_ns = [320usize, 16, 128, 144, 256, 272, 240, 48];
        let (max_rows, topk, hot_slots) = (4usize, 10usize, 3usize);
        let (mut compared, mut launches) = (0usize, 0usize);
        for lat in [256usize, 288, 1536] {
            // Real MXFP4 sizes: W2 is twice W1, in units of 128 and 256 bytes.
            let w1_len = |hn: usize| hn * (lat / 2 + lat / 32);
            let strided = |sl: usize, hot: usize, cold: usize| {
                if sl < hot_slots { sl * hot } else { hot_slots * hot + (sl - hot_slots) * cold }
            };
            let max_len = |r: &[usize]| r.iter().map(|&h| w1_len(h)).max().unwrap().next_multiple_of(4096);
            let (hot, cold) = (max_len(&slot_half_ns[..hot_slots]), max_len(&slot_half_ns[hot_slots..]));
            for packed in [false, true] {
                // (kernel slot index, W1 byte offset) of every expert.
                let mut next_block = 0usize;
                let place: Vec<(i32, usize)> = slot_half_ns
                    .iter()
                    .enumerate()
                    .map(|(sl, &hn)| {
                        if packed {
                            let block = next_block;
                            next_block += w1_len(hn).div_ceil(128) + 3;
                            (block as i32, block * 128)
                        } else {
                            (sl as i32, strided(sl, hot, cold))
                        }
                    })
                    .collect();
                let (cap, hot_n, w1_strides, w2_strides) = if packed {
                    (next_block, 0, (0, 128), (0, 256))
                } else {
                    (slot_half_ns.len(), hot_slots, (hot, cold), (2 * hot, 2 * cold))
                };
                let w1_bytes = if packed { next_block * 128 } else { strided(slot_half_ns.len(), hot, cold) };
                // 0xFF slack is a NaN block scale: a read past an expert's width poisons the dot.
                let slab = |scale: usize, seed: usize| {
                    let mut slab = vec![0xFFu8; w1_bytes * scale];
                    for (&(_, off), &hn) in place.iter().zip(&slot_half_ns) {
                        let (off, len) = (off * scale, w1_len(hn) * scale);
                        let nibbles = len / 17 * 16;
                        for i in 0..len {
                            let h = (i + seed).wrapping_mul(0x9E37_79B1) >> 13;
                            slab[off + i] = if i < nibbles { h as u8 } else { 122 + (h % 5) as u8 };
                        }
                    }
                    slab
                };
                let upload = |bytes: &[u8]| {
                    let d = ctx.alloc_device(bytes.len()).unwrap();
                    copy_slice_htod(&d, bytes, &s).unwrap();
                    d
                };
                let (w1_lo, w1_hi, w2) = (upload(&slab(1, 17)), upload(&slab(1, 89)), upload(&slab(2, 223)));

                let max_routes = max_rows * topk;
                let x: Vec<u16> = (0..max_rows * lat).map(|i| f32_to_bf16(det_val(i + 41) * 0.4)).collect();
                let d_x = ctx.alloc_device(x.len() * 2).unwrap();
                copy_slice_htod(&d_x, &x, &s).unwrap();
                let d_desc = ctx.alloc_device(4 * max_routes * 4).unwrap();
                let max_full = 2 * slot_half_ns.iter().max().unwrap();
                let d_mid = ctx.alloc_device(max_routes * max_full * 2).unwrap();
                let d_dots = ctx.alloc_device(max_routes * lat * 4).unwrap();

                for rows in 1..=max_rows {
                    let routes = rows * topk;
                    let expert = |r: usize| (r * 5 + r / topk) % slot_half_ns.len();
                    let half_ns: Vec<i32> = (0..routes).map(|r| slot_half_ns[expert(r)] as i32).collect();
                    let max_half_n = *half_ns.iter().max().unwrap() as usize;
                    // No route, first, last, sparse, contiguous middle, all.
                    let subsets: [&dyn Fn(usize) -> bool; 6] = [
                        &|_| false,
                        &|r| r == 0,
                        &|r| r + 1 == routes,
                        &|r| r % 3 == 1,
                        &|r| (routes / 4..routes / 2).contains(&r),
                        &|_| true,
                    ];
                    for (si, active) in subsets.iter().enumerate() {
                        let slots: Vec<i32> = (0..routes)
                            .map(|r| if active(r) { place[expert(r)].0 } else { -1 })
                            .collect();
                        let act: Vec<i32> = (0..routes as i32).filter(|&r| slots[r as usize] >= 0).collect();
                        let mut tiles = 0i32;
                        let tile0: Vec<i32> = act
                            .iter()
                            .map(|&r| {
                                let first = tiles;
                                tiles += half_ns[r as usize] / 2;
                                first
                            })
                            .collect();
                        let at = |i: usize| d_desc.at(i * max_routes * 4);
                        for (i, v) in [&slots, &half_ns, &act, &tile0].into_iter().enumerate() {
                            unsafe { s.htod_async(at(i), v.as_ptr().cast(), v.len() * 4) }.unwrap();
                        }
                        s.synchronize().unwrap();

                        let run = |compact: bool| {
                            // NaN sentinels: a stale or stray element cannot pass as a result.
                            s.memset_d32_async(d_mid.ptr(), 0x7FC1_7FC1, d_mid.len() / 4).unwrap();
                            s.memset_d32_async(d_dots.ptr(), 0x7FC0_1234, d_dots.len() / 4).unwrap();
                            let (mid, dots) = (d_mid.ptr(), d_dots.ptr());
                            let (lo, hi, down) = (w1_lo.ptr(), w1_hi.ptr(), w2.ptr());
                            if compact {
                                ops.mxfp4_w1_act_compact(
                                    &s, d_x.ptr(), lo, hi, at(0), at(1), at(2), at(3), mid, act.len(),
                                    tiles as usize, max_half_n, lat, topk, hot_n, w1_strides.0,
                                    w1_strides.1, 16.0,
                                )
                                .unwrap();
                                ops.mxfp4_w2_route_dots_compact(
                                    &s, mid, down, at(0), at(1), at(2), dots, act.len(), lat,
                                    2 * max_half_n, hot_n, w2_strides.0, w2_strides.1,
                                )
                                .unwrap();
                            } else {
                                ops.mxfp4_w1_act_masked(
                                    &s, d_x.ptr(), lo, hi, at(0), at(1), mid, rows, max_half_n, lat,
                                    topk, cap, hot_n, w1_strides.0, w1_strides.1, 16.0,
                                )
                                .unwrap();
                                ops.mxfp4_w2_route_dots(
                                    &s, mid, down, at(0), at(1), dots, routes, lat, 2 * max_half_n,
                                    cap, hot_n, w2_strides.0, w2_strides.1,
                                )
                                .unwrap();
                            }
                            let mid: Vec<u16> = copy_slice_dtoh(&d_mid, d_mid.len() / 2, &s).unwrap();
                            let dots: Vec<u32> = copy_slice_dtoh(&d_dots, d_dots.len() / 4, &s).unwrap();
                            (mid, dots)
                        };
                        let masked = run(false);
                        let compact = run(true);
                        let tag = format!("lat={lat} packed={packed} rows={rows} subset={si}");
                        for r in 0..routes {
                            let dots = &masked.1[r * lat..(r + 1) * lat];
                            assert!(
                                dots.iter().all(|&b| f32::from_bits(b).is_finite() == active(r)),
                                "{tag}: masked reference is wrong at route {r}"
                            );
                        }
                        assert!(masked.0 == compact.0, "{tag}: W1 bits differ");
                        assert!(masked.1 == compact.1, "{tag}: W2 dot bits differ");
                        compared += act.len() * lat + act.iter().map(|&r| 2 * half_ns[r as usize] as usize).sum::<usize>();
                        launches += 1;
                    }
                }
            }
        }
        eprintln!("compact waves: {launches} waves, {compared} live values compared, 0 bit differences");
    }

    #[test]
    fn mistral5_pixtral_vision_kernels_match_cpu() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let s = ctx.stream().expect("stream");
        let ops = Mistral5Ops::load(&ctx).expect("load Mistral5Ops");

        // 1. Patch merge channel-major test (H_p=2, W_p=4, D=8, merge=2 -> 2 merged tokens of dim 32)
        let (h_p, w_p, d_v, merge) = (2usize, 4usize, 8usize, 2usize);
        let inp: Vec<u16> = (0..(h_p * w_p * d_v)).map(|i| f32_to_bf16((i + 1) as f32)).collect();
        let d_in = ctx.alloc_device(inp.len() * 2).unwrap();
        let d_out = ctx.alloc_device((h_p / 2) * (w_p / 2) * d_v * 4 * 2).unwrap();
        copy_slice_htod(&d_in, &inp, &s).unwrap();
        ops.pixtral_patch_merge(&s, d_in.ptr(), d_out.ptr(), h_p, w_p, d_v, merge).unwrap();
        let got_m: Vec<u16> = copy_slice_dtoh(&d_out, (h_p / 2) * (w_p / 2) * d_v * 4, &s).unwrap();
        for mw in 0..2 {
            for c in 0..d_v {
                for dr in 0..2 {
                    for dc in 0..2 {
                        let p_idx = dr * w_p + (mw * 2 + dc);
                        let want = inp[p_idx * d_v + c];
                        let got = got_m[mw * (d_v * 4) + c * 4 + dr * 2 + dc];
                        assert_eq!(got, want, "patch_merge mismatch at mw={mw} c={c} ({dr},{dc})");
                    }
                }
            }
        }

        // 2. 2D RoPE + ViT attention on 4 patches (2x2), 2 heads, head_dim=128
        let (np, nh, hd) = (4usize, 2usize, 128usize);
        let q: Vec<u16> = (0..np * nh * hd).map(|i| f32_to_bf16(det_val(i + 77) * 0.5)).collect();
        let k: Vec<u16> = (0..np * nh * hd).map(|i| f32_to_bf16(det_val(i + 888) * 0.5)).collect();
        let v: Vec<u16> = (0..np * nh * hd).map(|i| f32_to_bf16(det_val(i + 9999) * 0.5)).collect();
        let d_q = ctx.alloc_device(q.len() * 2).unwrap();
        let d_k = ctx.alloc_device(k.len() * 2).unwrap();
        let d_v = ctx.alloc_device(v.len() * 2).unwrap();
        let d_ao = ctx.alloc_device(q.len() * 2).unwrap();
        copy_slice_htod(&d_q, &q, &s).unwrap();
        copy_slice_htod(&d_k, &k, &s).unwrap();
        copy_slice_htod(&d_v, &v, &s).unwrap();
        ops.pixtral_rope_2d(&s, d_q.ptr(), d_k.ptr(), 2, 2, nh, hd, 10000.0).unwrap();
        ops.pixtral_attend(&s, d_q.ptr(), d_k.ptr(), d_v.ptr(), d_ao.ptr(), np, nh).unwrap();
        let got_ao: Vec<u16> = copy_slice_dtoh(&d_ao, np * nh * hd, &s).unwrap();
        assert!(got_ao.iter().all(|&b| bf16_to_f32(b).is_finite()));

        // Verify exact RoPE rotation on patch (row=1, col=1)
        let got_q_rot: Vec<u16> = copy_slice_dtoh(&d_q, np * nh * hd, &s).unwrap();
        let p = 3; // row=1, col=1
        for j in 0..64 {
            let angle = if j < 32 {
                10000.0f64.powf(-((4 * j) as f64) / 128.0)
            } else {
                10000.0f64.powf(-((4 * (j - 32) + 2) as f64) / 128.0)
            };
            let off = (p * nh) * hd + 2 * j;
            let x0 = bf16_to_f32(q[off]) as f64;
            let x1 = bf16_to_f32(q[off + 1]) as f64;
            let w0 = (x0 * angle.cos() - x1 * angle.sin()) as f32;
            let w1 = (x0 * angle.sin() + x1 * angle.cos()) as f32;
            assert!((bf16_to_f32(got_q_rot[off]) - w0).abs() < 1e-2);
            assert!((bf16_to_f32(got_q_rot[off + 1]) - w1).abs() < 1e-2);
        }
    }

    #[test]
    fn mistral5_mxfp4_prefill_rejects_misaligned_inputs() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let s = ctx.stream().expect("stream");
        let ops = Mistral5Ops::load(&ctx).expect("load Mistral5Ops");
        let bad_w1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ops.mxfp4_pf_w1_act(
                &s, 2, 16, 16, 16, 16, 16, 16, 16, 16, 1, 1, 1, 16, 32, 1, 1, 272, 272, 7.0,
            );
        }));
        assert!(bad_w1.is_err(), "mxfp4_pf_w1_act must reject 2-byte misaligned x");
        let bad_w2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ops.mxfp4_pf_w2(
                &s, 2, 16, 16, 16, 16, 16, 16, 16, 1, 1, 16, 32, 1, 1, 272, 272,
            );
        }));
        assert!(bad_w2.is_err(), "mxfp4_pf_w2 must reject 2-byte misaligned mid");
    }

    #[test]
    fn mistral5_mxfp4_pf_w2_reap_and_masked_router_match_cpu() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let s = ctx.stream().expect("stream");
        let ops = Mistral5Ops::load(&ctx).expect("load Mistral5Ops");

        // 1. Router `-INFINITY` bias masking in both score and logit spaces, including extreme logits.
        let num_experts = 16usize;
        let topk = 4usize;
        let rows = 3usize;
        let mut logits = vec![0.0f32; rows * num_experts];
        for r in 0..rows {
            for e in 0..num_experts {
                logits[r * num_experts + e] = -2.0 + 0.3 * (e as f32) + 0.1 * (r as f32);
            }
        }
        // Extreme logits on pruned experts (even experts) must NEVER select them.
        logits[0 * num_experts + 0] = 1e30;
        logits[0 * num_experts + 2] = f32::INFINITY;
        logits[1 * num_experts + 4] = f32::NAN;
        logits[2 * num_experts + 6] = f32::NEG_INFINITY;
        let mut bias = vec![0.05f32; num_experts];
        for e in (0..num_experts).step_by(2) {
            bias[e] = f32::NEG_INFINITY;
        }
        let d_logits = ctx.alloc_device(logits.len() * 4).unwrap();
        let d_bias = ctx.alloc_device(bias.len() * 4).unwrap();
        let d_ids = ctx.alloc_device(rows * topk * 4).unwrap();
        let d_wts = ctx.alloc_device(rows * topk * 4).unwrap();
        copy_slice_htod(&d_logits, &logits, &s).unwrap();
        copy_slice_htod(&d_bias, &bias, &s).unwrap();
        for bias_on_logits in [false, true] {
            ops.router_topk(
                &s,
                d_logits.ptr(),
                d_bias.ptr(),
                d_ids.ptr(),
                d_wts.ptr(),
                rows,
                num_experts,
                topk,
                2.0,
                bias_on_logits,
            )
            .unwrap();
            let ids: Vec<i32> = copy_slice_dtoh(&d_ids, rows * topk, &s).unwrap();
            let wts: Vec<f32> = copy_slice_dtoh(&d_wts, rows * topk, &s).unwrap();
            for r in 0..rows {
                let row_ids = &ids[r * topk..(r + 1) * topk];
                let row_wts = &wts[r * topk..(r + 1) * topk];
                for &id in row_ids {
                    assert!(
                        id >= 0 && (id as usize) < num_experts && id % 2 == 1,
                        "bias_on_logits={bias_on_logits} row={r} routed to masked expert {id}"
                    );
                }
                let wsum: f32 = row_wts.iter().sum();
                assert!((wsum - 2.0).abs() < 1e-4, "expected routed_scale sum 2.0, got {wsum}");
            }
        }

        // 2. `mxfp4_pf_w2_reap` unweighted FP32 L2 + signed max parity (incl. zero gate & all-negative row).
        let e2m1: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let (latent, max_half_n, hot_slots, cold_slots) = (128usize, 32usize, 1usize, 1usize);
        let cap = hot_slots + cold_slots;
        let max_k = 2 * max_half_n;
        let slot_hns = [32usize, 16usize];
        let w2_hot = (latent * 32 + latent * 2).next_multiple_of(4096);
        let w2_cold = (latent * 16 + latent * 1).next_multiple_of(4096);
        let mut w2_slab = vec![0xFFu8; hot_slots * w2_hot + cold_slots * w2_cold];
        // Slot 0 (hot, half_n=32): mixed positive/negative weights.
        for r in 0..latent {
            for c2 in 0..32 {
                let lo = ((r * 7 + c2 * 3 + 1) % 16) as u8;
                let hi = ((r * 5 + c2 * 11 + 2) % 16) as u8;
                w2_slab[r * 32 + c2] = lo | (hi << 4);
            }
            for g in 0..2 {
                w2_slab[latent * 32 + r * 2 + g] = 124; // 2^-3
            }
        }
        // Slot 1 (cold, half_n=16): strictly negative nibbles (-0.5..-6.0 -> codes 9..15) so all outputs < 0!
        for r in 0..latent {
            for c2 in 0..16 {
                let lo = 9 + ((r + c2) % 7) as u8;
                let hi = 9 + ((r * 3 + c2) % 7) as u8;
                w2_slab[w2_hot + r * 16 + c2] = lo | (hi << 4);
            }
            w2_slab[w2_hot + latent * 16 + r] = 124;
        }

        // 4 sorted routes: 3 on slot 0 (identical mid with gate weights 1.0, 0.1, 0.0) + 1 on slot 1 (all-negative).
        let routes = 4usize;
        let mut mid = vec![0u16; routes * max_k];
        for c in 0..max_k {
            let v = f32_to_bf16(0.25 + 0.02 * ((c % 11) as f32));
            mid[0 * max_k + c] = v;
            mid[1 * max_k + c] = v;
            mid[2 * max_k + c] = v;
        }
        for c in 0..(2 * slot_hns[1]) {
            mid[3 * max_k + c] = f32_to_bf16(0.5 + 0.03 * ((c % 7) as f32));
        }
        // Poison unused tail of route 3 with NaN to prove `e_k = 2 * 16` stops cleanly.
        for c in (2 * slot_hns[1])..max_k {
            mid[3 * max_k + c] = 0x7FC0;
        }
        let pf_slots = [0i32, 1];
        let pf_hns = [32i32, 16];
        let pf_offsets = [0i32, 3, 4];
        let pf_active = [2i32];
        let pf_weights = [1.0f32, 0.1, 0.0, 0.75];

        let d_mid = ctx.alloc_device(mid.len() * 2).unwrap();
        let d_w2 = ctx.alloc_device(w2_slab.len()).unwrap();
        let d_slots = ctx.alloc_device(pf_slots.len() * 4).unwrap();
        let d_hns = ctx.alloc_device(pf_hns.len() * 4).unwrap();
        let d_off = ctx.alloc_device(pf_offsets.len() * 4).unwrap();
        let d_act = ctx.alloc_device(4).unwrap();
        let d_wts = ctx.alloc_device(pf_weights.len() * 4).unwrap();
        let d_out_ref = ctx.alloc_device(routes * latent * 2).unwrap();
        let d_out_reap = ctx.alloc_device(routes * latent * 2).unwrap();
        let d_sq = ctx.alloc_device(routes * 4).unwrap();
        let d_partials = ctx.alloc_device(routes * (latent / 16) * 4).unwrap();
        let d_ord = ctx.alloc_device(routes * 4).unwrap();

        copy_slice_htod(&d_mid, &mid, &s).unwrap();
        copy_slice_htod(&d_w2, &w2_slab, &s).unwrap();
        copy_slice_htod(&d_slots, &pf_slots, &s).unwrap();
        copy_slice_htod(&d_hns, &pf_hns, &s).unwrap();
        copy_slice_htod(&d_off, &pf_offsets, &s).unwrap();
        copy_slice_htod(&d_act, &pf_active, &s).unwrap();
        copy_slice_htod(&d_wts, &pf_weights, &s).unwrap();
        s.memset_d32_async(d_sq.ptr(), 0, routes).unwrap();
        s.memset_d32_async(d_ord.ptr(), 0, routes).unwrap();

        ops.mxfp4_pf_w2(
            &s, d_mid.ptr(), d_w2.ptr(), d_slots.ptr(), d_hns.ptr(), d_off.ptr(), d_act.ptr(),
            d_wts.ptr(), d_out_ref.ptr(), routes, 2, latent, max_k, cap, hot_slots, w2_hot, w2_cold,
        )
        .unwrap();
        ops.mxfp4_pf_w2_reap(
            &s, d_mid.ptr(), d_w2.ptr(), d_slots.ptr(), d_hns.ptr(), d_off.ptr(), d_act.ptr(),
            d_wts.ptr(), d_out_reap.ptr(), d_sq.ptr(), d_ord.ptr(), d_partials.ptr(), routes, 2, latent, max_k, cap,
            hot_slots, w2_hot, w2_cold,
        )
        .unwrap();

        let out_ref: Vec<u16> = copy_slice_dtoh(&d_out_ref, routes * latent, &s).unwrap();
        let out_reap: Vec<u16> = copy_slice_dtoh(&d_out_reap, routes * latent, &s).unwrap();
        assert_eq!(out_ref, out_reap, "mxfp4_pf_w2_reap output must be bit-identical to mxfp4_pf_w2");

        let got_sq: Vec<f32> = copy_slice_dtoh(&d_sq, routes, &s).unwrap();
        let got_ord: Vec<u32> = copy_slice_dtoh(&d_ord, routes, &s).unwrap();
        let got_l2: Vec<f32> = got_sq.iter().map(|&v| v.max(0.0).sqrt()).collect();
        let got_max: Vec<f32> = got_ord.iter().map(|&o| Mistral5Ops::decode_ordered_f32(o)).collect();

        // Identical unweighted activations across gates 1.0, 0.1, and 0.0 must yield identical stats!
        assert!((got_l2[0] - got_l2[1]).abs() <= 1e-5, "gate-weight invariance failed: {:?}", got_l2);
        assert!((got_l2[0] - got_l2[2]).abs() <= 1e-5, "zero-gate invariance failed: {:?}", got_l2);
        assert_eq!(got_max[0].to_bits(), got_max[1].to_bits());
        assert_eq!(got_max[0].to_bits(), got_max[2].to_bits());

        // Compare slot 0 (route 0) and all-negative slot 1 (route 3) against FP64 CPU reference.
        for &(rt, sl) in &[(0usize, 0usize), (3usize, 1usize)] {
            let base = if sl == 0 { 0 } else { w2_hot };
            let cols = 2 * slot_hns[sl];
            let nib_bytes = latent * (cols / 2);
            let mut want_sq = 0.0f64;
            let mut want_max = f64::NEG_INFINITY;
            for r in 0..latent {
                let mut acc = 0.0f64;
                for c in 0..cols {
                    let b = w2_slab[base + (r * cols + c) / 2];
                    let nib = if c & 1 == 0 { b & 15 } else { b >> 4 };
                    let sc = f32::from_bits(
                        (w2_slab[base + nib_bytes + r * (cols / 32) + c / 32] as u32) << 23,
                    ) as f64;
                    acc += (bf16_to_f32(mid[rt * max_k + c]) as f64) * e2m1[nib as usize] * sc;
                }
                want_sq += acc * acc;
                if acc > want_max {
                    want_max = acc;
                }
            }
            let want_l2 = want_sq.sqrt() as f32;
            let want_mx = want_max as f32;
            if sl == 1 {
                assert!(want_mx < 0.0 && got_max[rt] < 0.0, "expected negative max for route {rt}");
            }
            assert!(
                (got_l2[rt] - want_l2).abs() <= 1e-3 * want_l2.abs().max(1.0),
                "REAP L2 mismatch route {rt}: got {} vs want {want_l2}",
                got_l2[rt]
            );
            assert!(
                (got_max[rt] - want_mx).abs() <= 1e-3 * want_mx.abs().max(1.0),
                "REAP signed max mismatch route {rt}: got {} vs want {want_mx}",
                got_max[rt]
            );
        }
    }

    #[test]
    fn gpu_mistral5_argmax_prob_f32_parity_and_edge_cases() {
        let ctx = CudaContext::new(0).expect("cuda ctx");
        let s = ctx.stream().expect("stream");
        let ops = Mistral5Ops::load(&ctx).expect("mistral5 ops");

        // 5 rows at Tekken v15 vocab = 262_144:
        // 0: normal peaked distribution
        // 1: exact tie at 3_333 and 250_000 (lowest ID wins, p_max = 0.5)
        // 2: large positive shift (+1000.0) + NaN + -Inf + +Inf (non-finite skipped, matching dice_ops)
        // 3: all -Inf -> (0, 0.0)
        // 4: all NaN / +Inf -> (0, 0.0)
        let vocab = 262_144usize;
        let rows = 5usize;
        let mut h_logits = vec![-20.0f32; rows * vocab];
        for c in 0..vocab {
            h_logits[c] = -12.0 + ((c * 29) % 1000) as f32 * 0.005;
        }
        h_logits[200_123] = 5.0;
        h_logits[11_111] = 3.8;
        for c in 0..vocab {
            h_logits[vocab + c] = -50.0;
        }
        h_logits[vocab + 3_333] = 9.0;
        h_logits[vocab + 250_000] = 9.0;
        for c in 0..vocab {
            h_logits[2 * vocab + c] = f32::NEG_INFINITY;
        }
        h_logits[2 * vocab + 77] = 1000.0;
        h_logits[2 * vocab + 78] = 999.0;
        h_logits[2 * vocab + 79] = f32::NAN;
        h_logits[2 * vocab + 80] = f32::INFINITY;
        for c in 0..vocab {
            h_logits[3 * vocab + c] = f32::NEG_INFINITY;
        }
        for c in 0..vocab {
            h_logits[4 * vocab + c] = if c & 1 == 0 { f32::NAN } else { f32::INFINITY };
        }

        let d_logits = ctx.alloc_device(h_logits.len() * 4).unwrap();
        let d_out = ctx.alloc_device(rows * 8).unwrap();
        copy_slice_htod(&d_logits, &h_logits, &s).unwrap();
        ops.argmax_prob_f32(&s, d_logits.ptr(), d_out.ptr(), rows, vocab).unwrap();
        let got: Vec<u64> = copy_slice_dtoh(&d_out, rows, &s).unwrap();

        for r in 0..3 {
            let row = &h_logits[r * vocab..(r + 1) * vocab];
            let mut mx = f32::NEG_INFINITY;
            let mut best_i = 0i32;
            for (i, &v) in row.iter().enumerate() {
                if v.is_finite() && v > mx {
                    mx = v;
                    best_i = i as i32;
                }
            }
            let sum: f64 = row
                .iter()
                .filter(|v| v.is_finite())
                .map(|&v| ((v - mx) as f64).exp())
                .sum();
            let want_p = (1.0 / sum) as f32;
            let got_id = got[r] as i32;
            let got_p = f32::from_bits((got[r] >> 32) as u32);
            assert_eq!(got_id, best_i, "row {r} id mismatch");
            assert!(
                (got_p - want_p).abs() < 1e-5,
                "row {r} p_max mismatch: got {got_p} vs want {want_p}"
            );
        }
        for r in [3usize, 4] {
            assert_eq!(got[r], 0u64, "non-finite row {r} must return (0, 0.0)");
        }
    }
}
