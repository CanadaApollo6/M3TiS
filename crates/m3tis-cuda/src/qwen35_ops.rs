//! Clean-room Rust host wrappers and GPU unit tests for Qwen3.5-MoE CUDA kernels (`qwen35_ops.cu`).

use crate::sparse_kv_pool::PagedKvF16View;
use crate::tiered_kv::TieredKvF16View;
use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const QWEN35_OPS_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen35_ops.cubin"));

/// Per-layer device-pointer descriptor for multi-layer fused `conv1d_commit_multi`
/// and `gdn_commit_wy_multi` (HybridSpec Stage B). Must match `M3tisGdnCommitLayerDesc` in `qwen35_ops.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GdnCommitLayerDesc {
    pub qkv_raw: CuDevicePtr,
    pub conv_state: CuDevicePtr,
    pub qkv_conv: CuDevicePtr,
    pub a_f32: CuDevicePtr,
    pub b_f32: CuDevicePtr,
    pub a_log: CuDevicePtr,
    pub dt_bias: CuDevicePtr,
    pub s_io: CuDevicePtr,
}

pub struct Qwen35Ops {
    _module: CudaModule,
    q4_nh_q: usize,
    rmsnorm: CudaFunction,
    conv1d_silu: CudaFunction,
    conv1d_silu_tree: CudaFunction,
    conv1d_commit: CudaFunction,
    conv1d_commit_multi: CudaFunction,
    gdn_step: CudaFunction,
    gdn_verify_wy: CudaFunction,
    gdn_verify_wy_tree: CudaFunction,
    gdn_commit_wy_multi: CudaFunction,
    gdn_commit_exact_multi: CudaFunction,
    rmsnorm_gated: CudaFunction,
    qkv_prep_rope_kv: CudaFunction,
    qkv_prep_rope_kv_tree: CudaFunction,
    qkv_prep_mrope_kv: CudaFunction,
    gqa_attend_gated: CudaFunction,
    sparse_gqa: CudaFunction,
    sparse_prefill: CudaFunction,
    sparse_prefill_paged: CudaFunction,
    sparse_prefill_tiered: [CudaFunction; 3],
    q4_dense_one: CudaFunction,
    sparse_dots: CudaFunction,
    sparse_coefficients: CudaFunction,
    sparse_weighted: CudaFunction,
    sparse_weighted_one: CudaFunction,
    sparse_gather_values: CudaFunction,
    sparse_weighted_gathered: CudaFunction,
    q4_flash_split: CudaFunction,
    q4_flash_split_paged: CudaFunction,
    q4_flash_split_tiered: [CudaFunction; 3],
    q4_flash_combine: CudaFunction,
    q4_ddr5_submit: CudaFunction,
    q4_ddr5_wait: CudaFunction,
    q4_flash_split_ddr5: CudaFunction,
    q4_flash_combine_ddr5: CudaFunction,
    q4_flash_split_shared: CudaFunction,
    q4_flash_split_shared_tiered: [CudaFunction; 3],
    q4_flash_combine_shared: CudaFunction,
    gqa_split_part: CudaFunction,
    gqa_split_part_m4: CudaFunction,
    gqa_split_reduce_gated: CudaFunction,
    gqa_flash_tc_gated: CudaFunction,
    mask_router_logits: CudaFunction,
    softmax_topk: CudaFunction,
    q4_route_one: CudaFunction,
    route_remap_group: CudaFunction,
    softmax_topk_biased: CudaFunction,
    moe_residual_add: CudaFunction,
    shared_residual_add: CudaFunction,
    residual_add_f32: CudaFunction,
    f32_to_bf16: CudaFunction,
    bf16_to_f32: CudaFunction,
    copy_tap_f32_to_bf16: CudaFunction,
    argmax_part_f32: CudaFunction,
    argmax_reduce_f32: CudaFunction,
    argmax_prob_part_f32: CudaFunction,
    argmax_prob_reduce_f32: CudaFunction,
    solospec_mask_logit_f32: CudaFunction,
    solospec_carry_topk8_f32: CudaFunction,
    gather_tree_verify_multi: CudaFunction,
    kv_compact_tree: CudaFunction,
    solospec_topk20_logp_f32: CudaFunction,
    litetree_rmsnorm_bf16: CudaFunction,
    litetree_layernorm_f32: CudaFunction,
    litetree_ln_mix_f32: CudaFunction,
    litetree_score_f32: CudaFunction,
    add_strided_f32: CudaFunction,
    add_strided_bf16_f32: CudaFunction,
    select_sparse_tiles: CudaFunction,
    litetree_mask_tail: CudaFunction,
    litetree_layernorm_affine_f32: CudaFunction,
    litetree_onepass_score_f32: CudaFunction,
    block_shared_route: CudaFunction,
    conv1d_silu_batched: CudaFunction,
    gdn_step_batched: CudaFunction,
    qkv_prep_rope_kv_batched: CudaFunction,
    qkv_prep_rope_kv_batched_f16: CudaFunction,
    gqa_split_part_shared_prefix: CudaFunction,
    gqa_suffix_part_batched: CudaFunction,
}

impl Qwen35Ops {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        Self::load_attention(ctx, false, 24)
    }

    /// Flash-Next (`qwen4_exp`, 24 Q heads) projects Q/K/V, stores KV and gates the attention output in fp16.
    pub fn load_fp16_attention(ctx: &Arc<CudaContext>) -> Result<Self> {
        Self::load_attention(ctx, true, 24)
    }

    /// Qwen4 FP16 attention + Q4 sparse/flash/router kernels specialized for `nh_q` (`24` for `qwen4_exp`, `16` for `qwen4_moe`).
    pub fn load_fp16_attention_heads(ctx: &Arc<CudaContext>, nh_q: usize) -> Result<Self> {
        Self::load_attention(ctx, true, nh_q)
    }

    fn load_attention(ctx: &Arc<CudaContext>, fp16: bool, q4_nh_q: usize) -> Result<Self> {
        let (h_suf, r_suf) = match q4_nh_q {
            24 => ("", ""),
            16 => ("_h16", "_e256"),
            _ => return Err(crate::CudaError {
                op: "Qwen35Ops::load_fp16_attention_heads",
                code: -1,
                msg: format!("unsupported Qwen4 query head count: {q4_nh_q}"),
            }),
        };
        let module = ctx.load_module(QWEN35_OPS_CUBIN)?;
        let q4f = |name: String| module.function(&name);
        Ok(Self {
            q4_nh_q,
            rmsnorm: module.function("m3tis_qwen35_rmsnorm")?,
            conv1d_silu: module.function("m3tis_qwen35_conv1d_silu")?,
            conv1d_silu_tree: module.function("m3tis_qwen35_conv1d_silu_tree")?,
            conv1d_commit: module.function("m3tis_qwen35_conv1d_commit")?,
            conv1d_commit_multi: module.function("m3tis_qwen35_conv1d_commit_multi")?,
            gdn_step: module.function("m3tis_qwen35_gdn_step")?,
            gdn_verify_wy: module.function("m3tis_qwen35_gdn_verify_wy")?,
            gdn_verify_wy_tree: module.function("m3tis_qwen35_gdn_verify_wy_tree")?,
            gdn_commit_wy_multi: module.function("m3tis_qwen35_gdn_commit_wy_multi")?,
            gdn_commit_exact_multi: module.function("m3tis_qwen35_gdn_commit_exact_multi")?,
            rmsnorm_gated: module.function("m3tis_qwen35_rmsnorm_gated")?,
            qkv_prep_rope_kv: module.function(if fp16 { "m3tis_qwen35_qkv_prep_rope_kv_f16" } else { "m3tis_qwen35_qkv_prep_rope_kv" })?,
            qkv_prep_rope_kv_tree: module.function("m3tis_qwen35_qkv_prep_rope_kv_tree")?,
            qkv_prep_mrope_kv: module.function(if fp16 { "m3tis_qwen35_qkv_prep_mrope_kv_f16" } else { "m3tis_qwen35_qkv_prep_mrope_kv" })?,
            gqa_attend_gated: module.function(if fp16 { "m3tis_qwen35_gqa_attend_gated_f16" } else { "m3tis_qwen35_gqa_attend_gated" })?,
            sparse_gqa: q4f(format!("m3tis_qwen4_sparse_gqa{h_suf}"))?,
            sparse_prefill: q4f(format!("m3tis_qwen4_sparse_prefill{h_suf}"))?,
            sparse_prefill_paged: q4f(format!("m3tis_qwen4_sparse_prefill_paged{h_suf}"))?,
            sparse_prefill_tiered: [
                q4f(format!("m3tis_qwen4_sparse_prefill_tiered_q4{h_suf}"))?,
                q4f(format!("m3tis_qwen4_sparse_prefill_tiered_int8{h_suf}"))?,
                q4f(format!("m3tis_qwen4_sparse_prefill_tiered_kvarn2{h_suf}"))?,
            ],
            q4_dense_one: q4f(format!("m3tis_qwen4_dense_one{h_suf}"))?,
            sparse_dots: q4f(format!("m3tis_qwen4_sparse_dots{h_suf}"))?,
            sparse_coefficients: q4f(format!("m3tis_qwen4_sparse_coefficients{h_suf}"))?,
            sparse_weighted: q4f(format!("m3tis_qwen4_sparse_weighted{h_suf}"))?,
            sparse_weighted_one: q4f(format!("m3tis_qwen4_sparse_weighted_one{h_suf}"))?,
            sparse_gather_values: module.function("m3tis_qwen4_gather_values")?,
            sparse_weighted_gathered: q4f(format!("m3tis_qwen4_sparse_weighted_gathered{h_suf}"))?,
            q4_flash_split: q4f(format!("m3tis_qwen4_flash_split{h_suf}"))?,
            q4_flash_split_paged: q4f(format!("m3tis_qwen4_flash_split_paged{h_suf}"))?,
            q4_flash_split_tiered: [
                q4f(format!("m3tis_qwen4_flash_split_tiered_q4{h_suf}"))?,
                q4f(format!("m3tis_qwen4_flash_split_tiered_int8{h_suf}"))?,
                q4f(format!("m3tis_qwen4_flash_split_tiered_kvarn2{h_suf}"))?,
            ],
            q4_flash_combine: q4f(format!("m3tis_qwen4_flash_combine{h_suf}"))?,
            q4_ddr5_submit: module.function("m3tis_qwen4_ddr5_submit")?,
            q4_ddr5_wait: module.function("m3tis_qwen4_ddr5_wait")?,
            q4_flash_split_ddr5: q4f(format!("m3tis_qwen4_flash_split_ddr5_hotsink{h_suf}"))?,
            q4_flash_combine_ddr5: q4f(format!("m3tis_qwen4_flash_combine_ddr5{h_suf}"))?,
            q4_flash_split_shared: q4f(format!("m3tis_qwen4_flash_split_shared{h_suf}"))?,
            q4_flash_split_shared_tiered: [
                q4f(format!("m3tis_qwen4_flash_split_shared_tiered_q4{h_suf}"))?,
                q4f(format!("m3tis_qwen4_flash_split_shared_tiered_int8{h_suf}"))?,
                q4f(format!("m3tis_qwen4_flash_split_shared_tiered_kvarn2{h_suf}"))?,
            ],
            q4_flash_combine_shared: q4f(format!("m3tis_qwen4_flash_combine_shared{h_suf}"))?,
            gqa_split_part: module.function("m3tis_qwen35_gqa_split_part")?,
            gqa_split_part_m4: module.function("m3tis_qwen35_gqa_split_part_m4")?,
            gqa_split_reduce_gated: module.function("m3tis_qwen35_gqa_split_reduce_gated")?,
            gqa_flash_tc_gated: module.function("m3tis_qwen35_gqa_flash_tc_gated")?,
            mask_router_logits: module.function("m3tis_qwen35_mask_router_logits")?,
            softmax_topk: module.function("m3tis_qwen35_softmax_topk")?,
            q4_route_one: q4f(format!("m3tis_qwen4_route_one{r_suf}"))?,
            route_remap_group: module.function("m3tis_qwen35_route_remap_group")?,
            softmax_topk_biased: module.function("m3tis_qwen35_softmax_topk_biased")?,
            moe_residual_add: module.function("m3tis_qwen35_moe_residual_add")?,
            shared_residual_add: module.function("m3tis_qwen35_shared_residual_add")?,
            residual_add_f32: module.function("m3tis_qwen35_residual_add_f32")?,
            f32_to_bf16: module.function("m3tis_qwen35_f32_to_bf16")?,
            bf16_to_f32: module.function("m3tis_qwen35_bf16_to_f32")?,
            copy_tap_f32_to_bf16: module.function("m3tis_qwen35_copy_tap_f32_to_bf16")?,
            argmax_part_f32: module.function("m3tis_qwen35_argmax_part_f32")?,
            argmax_reduce_f32: module.function("m3tis_qwen35_argmax_reduce_f32")?,
            argmax_prob_part_f32: module.function("m3tis_qwen35_argmax_prob_part_f32")?,
            argmax_prob_reduce_f32: module.function("m3tis_qwen35_argmax_prob_reduce_f32")?,
            solospec_mask_logit_f32: module.function("m3tis_qwen35_solospec_mask_logit_f32")?,
            solospec_carry_topk8_f32: module.function("m3tis_qwen35_solospec_carry_topk8_f32")?,
            gather_tree_verify_multi: module.function("m3tis_qwen35_gather_tree_verify_multi")?,
            kv_compact_tree: module.function("m3tis_qwen35_kv_compact_tree")?,
            solospec_topk20_logp_f32: module.function("m3tis_qwen35_solospec_topk20_logp_f32")?,
            litetree_rmsnorm_bf16: module.function("m3tis_qwen35_litetree_rmsnorm_bf16")?,
            litetree_layernorm_f32: module.function("m3tis_qwen35_litetree_layernorm_f32")?,
            litetree_ln_mix_f32: module.function("m3tis_qwen35_litetree_ln_mix_f32")?,
            litetree_score_f32: module.function("m3tis_qwen35_litetree_score_f32")?,
            add_strided_f32: module.function("m3tis_qwen35_add_strided_f32")?,
            add_strided_bf16_f32: module.function("m3tis_qwen35_add_strided_bf16_f32")?,
            select_sparse_tiles: module.function("m3tis_qwen35_select_sparse_tiles")?,
            litetree_mask_tail: module.function("m3tis_qwen35_litetree_mask_tail")?,
            litetree_layernorm_affine_f32: module.function("m3tis_qwen35_litetree_layernorm_affine_f32")?,
            litetree_onepass_score_f32: module.function("m3tis_qwen35_litetree_onepass_score_f32")?,
            block_shared_route: module.function("m3tis_qwen35_block_shared_route")?,
            conv1d_silu_batched: module.function("m3tis_qwen35_conv1d_silu_batched")?,
            gdn_step_batched: module.function("m3tis_qwen35_gdn_step_batched")?,
            qkv_prep_rope_kv_batched: module.function("m3tis_qwen35_qkv_prep_rope_kv_batched")?,
            qkv_prep_rope_kv_batched_f16: module.function("m3tis_qwen35_qkv_prep_rope_kv_batched_f16")?,
            gqa_split_part_shared_prefix: module.function("m3tis_qwen35_gqa_split_part_shared_prefix")?,
            gqa_suffix_part_batched: module.function("m3tis_qwen35_gqa_suffix_part_batched")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        stream: &Stream,
        mut x_ptr: CuDevicePtr,
        mut w_bf16: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        rows: usize,
        dim: usize,
        mut eps: f32,
        in_f32: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut f_i: i32 = if in_f32 { 1 } else { 0 };
        let mut args: [*mut c_void; 7] = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut w_bf16 as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut f_i as *mut _ as *mut c_void,
        ];
        unsafe { self.rmsnorm.launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu(
        &self,
        stream: &Stream,
        qkv_raw: CuDevicePtr,
        w_bf16: CuDevicePtr,
        conv_state: CuDevicePtr,
        out_qkv: CuDevicePtr,
        rows: usize,
        channels: usize,
        update_state: bool,
    ) -> Result<()> {
        self.conv1d_silu_strided(
            stream, qkv_raw, w_bf16, conv_state, out_qkv, rows, channels, channels, update_state,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_strided(
        &self,
        stream: &Stream,
        mut qkv_raw: CuDevicePtr,
        mut w_bf16: CuDevicePtr,
        mut conv_state: CuDevicePtr,
        mut out_qkv: CuDevicePtr,
        rows: usize,
        channels: usize,
        in_stride: usize,
        update_state: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut c_i = channels as i32;
        let mut is_i = in_stride as i32;
        let mut u_i: i32 = if update_state { 1 } else { 0 };
        let mut args: [*mut c_void; 8] = [
            &mut qkv_raw as *mut _ as *mut c_void,
            &mut w_bf16 as *mut _ as *mut c_void,
            &mut conv_state as *mut _ as *mut c_void,
            &mut out_qkv as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut is_i as *mut _ as *mut c_void,
            &mut u_i as *mut _ as *mut c_void,
        ];
        let gx = ((channels + 255) / 256) as u32;
        unsafe { self.conv1d_silu.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    /// Tree-indexed 4-tap causal depthwise Conv1D + SiLU (read-only over `conv_state[3, channels]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_tree(
        &self,
        stream: &Stream,
        mut qkv_raw: CuDevicePtr,
        mut w_bf16: CuDevicePtr,
        mut conv_state: CuDevicePtr,
        mut out_qkv: CuDevicePtr,
        mut tree_parents: CuDevicePtr,
        rows: usize,
        channels: usize,
        in_stride: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut c_i = channels as i32;
        let mut is_i = in_stride as i32;
        let mut args: [*mut c_void; 8] = [
            &mut qkv_raw as *mut _ as *mut c_void,
            &mut w_bf16 as *mut _ as *mut c_void,
            &mut conv_state as *mut _ as *mut c_void,
            &mut out_qkv as *mut _ as *mut c_void,
            &mut tree_parents as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut is_i as *mut _ as *mut c_void,
        ];
        let gx = ((channels + 255) / 256) as u32;
        unsafe { self.conv1d_silu_tree.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    pub fn conv1d_commit(
        &self,
        stream: &Stream,
        qkv_raw: CuDevicePtr,
        conv_state: CuDevicePtr,
        commit_rows: usize,
        channels: usize,
    ) -> Result<()> {
        self.conv1d_commit_strided(stream, qkv_raw, conv_state, commit_rows, channels, channels)
    }

    pub fn conv1d_commit_strided(
        &self,
        stream: &Stream,
        qkv_raw: CuDevicePtr,
        conv_state: CuDevicePtr,
        commit_rows: usize,
        channels: usize,
        in_stride: usize,
    ) -> Result<()> {
        self.conv1d_commit_strided_ctrl(stream, qkv_raw, conv_state, commit_rows, channels, in_stride, 0)
    }

    pub fn conv1d_commit_strided_ctrl(
        &self,
        stream: &Stream,
        mut qkv_raw: CuDevicePtr,
        mut conv_state: CuDevicePtr,
        commit_rows: usize,
        channels: usize,
        in_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if ctrl_ptr == 0 && commit_rows == 0 {
            return Ok(());
        }
        let mut r_i = commit_rows as i32;
        let mut c_i = channels as i32;
        let mut is_i = in_stride as i32;
        let mut args: [*mut c_void; 6] = [
            &mut qkv_raw as *mut _ as *mut c_void,
            &mut conv_state as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut is_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        let gx = ((channels + 255) / 256) as u32;
        unsafe { self.conv1d_commit.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step(
        &self,
        stream: &Stream,
        qkv_conv: CuDevicePtr,
        a_f32: CuDevicePtr,
        b_f32: CuDevicePtr,
        a_log: CuDevicePtr,
        dt_bias: CuDevicePtr,
        s_in: CuDevicePtr,
        s_out: CuDevicePtr,
        out_f32: CuDevicePtr,
        rows: usize,
        nh_k: usize,
        nh_v: usize,
    ) -> Result<()> {
        self.gdn_step_strided_ctrl(
            stream, qkv_conv, a_f32, b_f32, a_log, dt_bias, s_in, s_out, out_f32, rows, nh_k, nh_v, nh_v, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_strided(
        &self,
        stream: &Stream,
        qkv_conv: CuDevicePtr,
        a_f32: CuDevicePtr,
        b_f32: CuDevicePtr,
        a_log: CuDevicePtr,
        dt_bias: CuDevicePtr,
        s_in: CuDevicePtr,
        s_out: CuDevicePtr,
        out_f32: CuDevicePtr,
        rows: usize,
        nh_k: usize,
        nh_v: usize,
        ab_stride: usize,
    ) -> Result<()> {
        self.gdn_step_strided_ctrl(
            stream, qkv_conv, a_f32, b_f32, a_log, dt_bias, s_in, s_out, out_f32, rows, nh_k, nh_v, ab_stride, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_strided_ctrl(
        &self,
        stream: &Stream,
        mut qkv_conv: CuDevicePtr,
        mut a_f32: CuDevicePtr,
        mut b_f32: CuDevicePtr,
        mut a_log: CuDevicePtr,
        mut dt_bias: CuDevicePtr,
        mut s_in: CuDevicePtr,
        mut s_out: CuDevicePtr,
        mut out_f32: CuDevicePtr,
        rows: usize,
        nh_k: usize,
        nh_v: usize,
        ab_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if ctrl_ptr == 0 && rows == 0 {
            return Ok(());
        }
        assert!(nh_v % nh_k == 0);
        let mut r_i = rows as i32;
        let mut nk_i = nh_k as i32;
        let mut nv_i = nh_v as i32;
        let mut abs_i = ab_stride as i32;
        let mut args: [*mut c_void; 13] = [
            &mut qkv_conv as *mut _ as *mut c_void,
            &mut a_f32 as *mut _ as *mut c_void,
            &mut b_f32 as *mut _ as *mut c_void,
            &mut a_log as *mut _ as *mut c_void,
            &mut dt_bias as *mut _ as *mut c_void,
            &mut s_in as *mut _ as *mut c_void,
            &mut s_out as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nk_i as *mut _ as *mut c_void,
            &mut nv_i as *mut _ as *mut c_void,
            &mut abs_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gdn_step
                .launch((nh_v as u32, 4, 1), (32, 4, 1), 0, stream, &mut args)
        }
    }

    /// Multi-layer fused `conv1d_commit` across `num_layers` linear layers in one CUDA launch.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_commit_multi(
        &self,
        stream: &Stream,
        mut descs: CuDevicePtr,
        num_layers: usize,
        commit_rows: usize,
        channels: usize,
        in_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if num_layers == 0 || (ctrl_ptr == 0 && commit_rows == 0) {
            return Ok(());
        }
        let mut nl_i = num_layers as i32;
        let mut r_i = commit_rows as i32;
        let mut c_i = channels as i32;
        let mut is_i = in_stride as i32;
        let mut args: [*mut c_void; 6] = [
            &mut descs as *mut _ as *mut c_void,
            &mut nl_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut is_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        let gx = ((channels + 255) / 256) as u32;
        unsafe {
            self.conv1d_commit_multi
                .launch((gx, num_layers as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// HybridSpec (arXiv:2611.04055 Eq. 7) block-parallel WY GatedDeltaNet verify/step kernel.
    /// Passes `s_out == 0` for non-mutating speculative verification with one read pass over `s_in`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_verify_wy(
        &self,
        stream: &Stream,
        mut qkv_conv: CuDevicePtr,
        mut a_f32: CuDevicePtr,
        mut b_f32: CuDevicePtr,
        mut a_log: CuDevicePtr,
        mut dt_bias: CuDevicePtr,
        mut s_in: CuDevicePtr,
        mut s_out: CuDevicePtr,
        mut out_f32: CuDevicePtr,
        rows: usize,
        nh_k: usize,
        nh_v: usize,
        ab_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if ctrl_ptr == 0 && rows == 0 {
            return Ok(());
        }
        assert!(nh_k > 0 && nh_v > 0 && nh_v % nh_k == 0);
        let mut r_i = rows as i32;
        let mut nk_i = nh_k as i32;
        let mut nv_i = nh_v as i32;
        let mut abs_i = ab_stride as i32;
        let mut args: [*mut c_void; 13] = [
            &mut qkv_conv as *mut _ as *mut c_void,
            &mut a_f32 as *mut _ as *mut c_void,
            &mut b_f32 as *mut _ as *mut c_void,
            &mut a_log as *mut _ as *mut c_void,
            &mut dt_bias as *mut _ as *mut c_void,
            &mut s_in as *mut _ as *mut c_void,
            &mut s_out as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nk_i as *mut _ as *mut c_void,
            &mut nv_i as *mut _ as *mut c_void,
            &mut abs_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gdn_verify_wy
                .launch((nh_v as u32, 4, 1), (32, 4, 1), 0, stream, &mut args)
        }
    }

    /// Block-parallel WY GatedDeltaNet tree verify (`rows <= 32`, read-only over `s_in`, 0 extra VRAM).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_verify_wy_tree(
        &self,
        stream: &Stream,
        mut qkv_conv: CuDevicePtr,
        mut a_f32: CuDevicePtr,
        mut b_f32: CuDevicePtr,
        mut a_log: CuDevicePtr,
        mut dt_bias: CuDevicePtr,
        mut s_in: CuDevicePtr,
        mut out_f32: CuDevicePtr,
        mut tree_parents: CuDevicePtr,
        mut tree_anc_mask: CuDevicePtr,
        rows: usize,
        nh_k: usize,
        nh_v: usize,
        ab_stride: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(rows <= 32 && nh_k > 0 && nh_v > 0 && nh_v % nh_k == 0);
        let mut r_i = rows as i32;
        let mut nk_i = nh_k as i32;
        let mut nv_i = nh_v as i32;
        let mut abs_i = ab_stride as i32;
        let mut args: [*mut c_void; 13] = [
            &mut qkv_conv as *mut _ as *mut c_void,
            &mut a_f32 as *mut _ as *mut c_void,
            &mut b_f32 as *mut _ as *mut c_void,
            &mut a_log as *mut _ as *mut c_void,
            &mut dt_bias as *mut _ as *mut c_void,
            &mut s_in as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
            &mut tree_parents as *mut _ as *mut c_void,
            &mut tree_anc_mask as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nk_i as *mut _ as *mut c_void,
            &mut nv_i as *mut _ as *mut c_void,
            &mut abs_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gdn_verify_wy_tree
                .launch((nh_v as u32, 4, 1), (32, 4, 1), 0, stream, &mut args)
        }
    }

    /// Multi-layer fused HybridSpec WY GDN state commit across `num_layers` linear layers in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_commit_wy_multi(
        &self,
        stream: &Stream,
        mut descs: CuDevicePtr,
        num_layers: usize,
        rows: usize,
        nh_k: usize,
        nh_v: usize,
        ab_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if num_layers == 0 || (ctrl_ptr == 0 && rows == 0) {
            return Ok(());
        }
        assert!(nh_k > 0 && nh_v > 0 && nh_v % nh_k == 0);
        let mut nl_i = num_layers as i32;
        let mut r_i = rows as i32;
        let mut nk_i = nh_k as i32;
        let mut nv_i = nh_v as i32;
        let mut abs_i = ab_stride as i32;
        let mut args: [*mut c_void; 7] = [
            &mut descs as *mut _ as *mut c_void,
            &mut nl_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nk_i as *mut _ as *mut c_void,
            &mut nv_i as *mut _ as *mut c_void,
            &mut abs_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gdn_commit_wy_multi
                .launch((nh_v as u32, 4, num_layers as u32), (32, 4, 1), 0, stream, &mut args)
        }
    }

    /// Bit-exact multi-layer fused GDN state commit across `num_layers` linear layers in one launch.
    /// Matches sequential `gdn_step` bit-for-bit (0-ULP) with zero output path.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_commit_exact_multi(
        &self,
        stream: &Stream,
        mut descs: CuDevicePtr,
        num_layers: usize,
        rows: usize,
        nh_k: usize,
        nh_v: usize,
        ab_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if num_layers == 0 || (ctrl_ptr == 0 && rows == 0) {
            return Ok(());
        }
        assert!(nh_k > 0 && nh_v > 0 && nh_v % nh_k == 0);
        let mut nl_i = num_layers as i32;
        let mut r_i = rows as i32;
        let mut nk_i = nh_k as i32;
        let mut nv_i = nh_v as i32;
        let mut abs_i = ab_stride as i32;
        let mut args: [*mut c_void; 7] = [
            &mut descs as *mut _ as *mut c_void,
            &mut nl_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nk_i as *mut _ as *mut c_void,
            &mut nv_i as *mut _ as *mut c_void,
            &mut abs_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gdn_commit_exact_multi
                .launch((nh_v as u32, 4, num_layers as u32), (32, 4, 1), 0, stream, &mut args)
        }
    }

    pub fn rmsnorm_gated(
        &self,
        stream: &Stream,
        o_f32: CuDevicePtr,
        z_bf16: CuDevicePtr,
        w_bf16: CuDevicePtr,
        out_bf16: CuDevicePtr,
        total_heads: usize,
        eps: f32,
    ) -> Result<()> {
        self.rmsnorm_gated_strided(stream, o_f32, z_bf16, w_bf16, out_bf16, total_heads, 1, 128, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gated_strided(
        &self,
        stream: &Stream,
        o_f32: CuDevicePtr,
        z_bf16: CuDevicePtr,
        w_bf16: CuDevicePtr,
        out_bf16: CuDevicePtr,
        total_heads: usize,
        nh_v: usize,
        z_row_stride: usize,
        eps: f32,
    ) -> Result<()> {
        self.rmsnorm_gated_mode(stream, o_f32, z_bf16, w_bf16, out_bf16, total_heads, nh_v, z_row_stride, eps, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gated_mode(
        &self,
        stream: &Stream,
        mut o_f32: CuDevicePtr,
        mut z_bf16: CuDevicePtr,
        mut w_bf16: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        total_heads: usize,
        nh_v: usize,
        z_row_stride: usize,
        mut eps: f32,
        sigmoid_gate: bool,
    ) -> Result<()> {
        if total_heads == 0 {
            return Ok(());
        }
        let mut h_i = total_heads as i32;
        let mut nv_i = nh_v as i32;
        let mut zs_i = z_row_stride as i32;
        let mut sigmoid = sigmoid_gate as i32;
        let mut args: [*mut c_void; 9] = [
            &mut o_f32 as *mut _ as *mut c_void,
            &mut z_bf16 as *mut _ as *mut c_void,
            &mut w_bf16 as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut h_i as *mut _ as *mut c_void,
            &mut nv_i as *mut _ as *mut c_void,
            &mut zs_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut sigmoid as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_gated
                .launch((total_heads as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_rope_kv(
        &self,
        stream: &Stream,
        qg_raw: CuDevicePtr,
        k_raw: CuDevicePtr,
        v_raw: CuDevicePtr,
        q_norm_w: CuDevicePtr,
        k_norm_w: CuDevicePtr,
        q_out: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        rotary_dim: usize,
        pos0: usize,
        max_seq: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<()> {
        self.qkv_prep_rope_kv_strided(
            stream,
            qg_raw,
            k_raw,
            v_raw,
            q_norm_w,
            k_norm_w,
            q_out,
            k_cache,
            v_cache,
            rows,
            nh_q,
            nh_kv,
            rotary_dim,
            pos0,
            max_seq,
            rope_theta,
            eps,
            nh_q * 512,
            nh_kv * 256,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_rope_kv_strided(
        &self,
        stream: &Stream,
        qg_raw: CuDevicePtr,
        k_raw: CuDevicePtr,
        v_raw: CuDevicePtr,
        q_norm_w: CuDevicePtr,
        k_norm_w: CuDevicePtr,
        q_out: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        rotary_dim: usize,
        pos0: usize,
        max_seq: usize,
        rope_theta: f32,
        eps: f32,
        qg_stride: usize,
        kv_stride: usize,
    ) -> Result<()> {
        self.qkv_prep_rope_kv_strided_ctrl(
            stream, qg_raw, k_raw, v_raw, q_norm_w, k_norm_w, q_out, k_cache, v_cache,
            rows, nh_q, nh_kv, rotary_dim, pos0, max_seq, rope_theta, eps, qg_stride, kv_stride, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_rope_kv_strided_ctrl(
        &self,
        stream: &Stream,
        qg_raw: CuDevicePtr,
        k_raw: CuDevicePtr,
        v_raw: CuDevicePtr,
        q_norm_w: CuDevicePtr,
        k_norm_w: CuDevicePtr,
        q_out: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        rotary_dim: usize,
        pos0: usize,
        max_seq: usize,
        rope_theta: f32,
        eps: f32,
        qg_stride: usize,
        kv_stride: usize,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        self.qkv_prep_rope_kv_strided_ctrl_delta(
            stream, qg_raw, k_raw, v_raw, q_norm_w, k_norm_w, q_out, k_cache, v_cache, rows, nh_q,
            nh_kv, rotary_dim, pos0, max_seq, rope_theta, eps, qg_stride, kv_stride, ctrl_ptr, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_rope_kv_strided_ctrl_delta(
        &self,
        stream: &Stream,
        mut qg_raw: CuDevicePtr,
        mut k_raw: CuDevicePtr,
        mut v_raw: CuDevicePtr,
        mut q_norm_w: CuDevicePtr,
        mut k_norm_w: CuDevicePtr,
        mut q_out: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        rotary_dim: usize,
        pos0: usize,
        max_seq: usize,
        mut rope_theta: f32,
        mut eps: f32,
        qg_stride: usize,
        kv_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
        mut rope_delta: i32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut rd_i = rotary_dim as i32;
        let mut p0_i = pos0 as i32;
        let mut ms_i = max_seq as i32;
        let mut qgs_i = qg_stride as i32;
        let mut kvs_i = kv_stride as i32;
        let mut args: [*mut c_void; 20] = [
            &mut qg_raw as *mut _ as *mut c_void,
            &mut k_raw as *mut _ as *mut c_void,
            &mut v_raw as *mut _ as *mut c_void,
            &mut q_norm_w as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut rd_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut ms_i as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut qgs_i as *mut _ as *mut c_void,
            &mut kvs_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
            &mut rope_delta as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qkv_prep_rope_kv.launch(
                (rows as u32, (nh_q + nh_kv) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Tree-depth RoPE + sequential KV slot write (`(pos0 + r) % max_seq`) for BF16 Full-Attention.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_rope_kv_tree(
        &self,
        stream: &Stream,
        mut qg_raw: CuDevicePtr,
        mut k_raw: CuDevicePtr,
        mut v_raw: CuDevicePtr,
        mut q_norm_w: CuDevicePtr,
        mut k_norm_w: CuDevicePtr,
        mut q_out: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        rotary_dim: usize,
        pos0: usize,
        max_seq: usize,
        mut rope_theta: f32,
        mut eps: f32,
        qg_stride: usize,
        kv_stride: usize,
        mut ctrl_ptr: CuDevicePtr,
        mut rope_delta: i32,
        mut tree_depths: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut rd_i = rotary_dim as i32;
        let mut p0_i = pos0 as i32;
        let mut ms_i = max_seq as i32;
        let mut qgs_i = qg_stride as i32;
        let mut kvs_i = kv_stride as i32;
        let mut args: [*mut c_void; 21] = [
            &mut qg_raw as *mut _ as *mut c_void,
            &mut k_raw as *mut _ as *mut c_void,
            &mut v_raw as *mut _ as *mut c_void,
            &mut q_norm_w as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut rd_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut ms_i as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut qgs_i as *mut _ as *mut c_void,
            &mut kvs_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
            &mut rope_delta as *mut _ as *mut c_void,
            &mut tree_depths as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qkv_prep_rope_kv_tree.launch(
                (rows as u32, (nh_q + nh_kv) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_mrope_kv_strided(
        &self,
        stream: &Stream,
        mut qg_raw: CuDevicePtr,
        mut k_raw: CuDevicePtr,
        mut v_raw: CuDevicePtr,
        mut q_norm_w: CuDevicePtr,
        mut k_norm_w: CuDevicePtr,
        mut mrope_pos: CuDevicePtr,
        mut q_out: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        rotary_dim: usize,
        pos0: usize,
        max_seq: usize,
        mut rope_theta: f32,
        mut eps: f32,
        qg_stride: usize,
        kv_stride: usize,
        mut mrope_h: i32,
        mut mrope_w: i32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut rd_i = rotary_dim as i32;
        let mut p0_i = pos0 as i32;
        let mut ms_i = max_seq as i32;
        let mut qgs_i = qg_stride as i32;
        let mut kvs_i = kv_stride as i32;
        let mut args: [*mut c_void; 21] = [
            &mut qg_raw as *mut _ as *mut c_void,
            &mut k_raw as *mut _ as *mut c_void,
            &mut v_raw as *mut _ as *mut c_void,
            &mut q_norm_w as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut mrope_pos as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut rd_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut ms_i as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut qgs_i as *mut _ as *mut c_void,
            &mut kvs_i as *mut _ as *mut c_void,
            &mut mrope_h as *mut _ as *mut c_void,
            &mut mrope_w as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qkv_prep_mrope_kv.launch(
                (rows as u32, (nh_q + nh_kv) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attend_gated(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        qg_raw: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        max_seq: usize,
        scale: f32,
    ) -> Result<()> {
        self.gqa_attend_gated_strided(
            stream, q, qg_raw, k_cache, v_cache, out_bf16, rows, nh_q, nh_kv, pos0, max_seq, scale, nh_q * 512,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attend_gated_strided(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut qg_raw: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        max_seq: usize,
        mut scale: f32,
        qg_stride: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut p0_i = pos0 as i32;
        let mut ms_i = max_seq as i32;
        let mut qgs_i = qg_stride as i32;
        let mut args: [*mut c_void; 12] = [
            &mut q as *mut _ as *mut c_void,
            &mut qg_raw as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut ms_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut qgs_i as *mut _ as *mut c_void,
        ];
        let q_groups = ((nh_q + 7) / 8) as u32;
        unsafe {
            self.gqa_attend_gated
                .launch((rows as u32, q_groups, 1), (32, 8, 1), 0, stream, &mut args)
        }
    }

    /// Flash-Next fp16 GQA over 512 selected four-token blocks and the visible partial tail.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_gqa(
        &self, stream: &Stream, mut q: CuDevicePtr, mut gate: CuDevicePtr,
        mut k: CuDevicePtr, mut v: CuDevicePtr, mut out: CuDevicePtr, mut blocks: CuDevicePtr,
        rows: usize, pos: usize, cap: usize,
    ) -> Result<()> {
        if rows == 0 { return Ok(()); }
        let (mut n, mut p, mut c) = (rows as i32, pos as i32, cap as i32);
        let mut args = [
            (&raw mut q).cast(), (&raw mut gate).cast(), (&raw mut k).cast(), (&raw mut v).cast(),
            (&raw mut out).cast(), (&raw mut blocks).cast(), (&raw mut n).cast(), (&raw mut p).cast(),
            (&raw mut c).cast(),
        ];
        let kernel = if rows >= 16 { &self.sparse_prefill } else { &self.sparse_gqa };
        unsafe { kernel.launch((rows as u32, (self.q4_nh_q / 8) as u32, 1), (32, 8, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_gqa_tiered(
        &self, stream: &Stream, q: CuDevicePtr, gate: CuDevicePtr,
        view: TieredKvF16View, out: CuDevicePtr, blocks: CuDevicePtr,
        rows: usize, pos: usize, control: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 { return Ok(()); }
        self.sparse_gqa_view(stream, q, gate, view, out, blocks, rows, pos, control,
            view.kernel(&self.sparse_prefill_tiered))
    }

    /// Serial online-softmax attention over a paged FP16 cache. Control words are read on device.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_gqa_paged(
        &self, stream: &Stream, q: CuDevicePtr, gate: CuDevicePtr,
        view: PagedKvF16View, out: CuDevicePtr, blocks: CuDevicePtr,
        rows: usize, pos: usize, control: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 { return Ok(()); }
        view.validate();
        self.sparse_gqa_view(stream, q, gate, view, out, blocks, rows, pos, control, &self.sparse_prefill_paged)
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_gqa_view<V>(
        &self, stream: &Stream, mut q: CuDevicePtr, mut gate: CuDevicePtr,
        mut view: V, mut out: CuDevicePtr, mut blocks: CuDevicePtr,
        rows: usize, pos: usize, mut control: CuDevicePtr, kernel: &CudaFunction,
    ) -> Result<()> {
        let mut pos = pos as i32;
        let mut args = [
            (&raw mut q).cast(), (&raw mut gate).cast(), (&raw mut out).cast(),
            (&raw mut blocks).cast(), (&raw mut pos).cast(), (&raw mut view).cast(),
            (&raw mut control).cast(),
        ];
        unsafe { kernel.launch(
            (rows as u32, (self.q4_nh_q / 8) as u32, 1), (32, 8, 1), 0, stream, &mut args) }
    }

    /// Compute per-token QK scores concurrently, then consume V in original token order.
    /// Workspace holds one score and two softmax coefficients for 2,052 tokens per query head.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_gqa_parallel(
        &self, stream: &Stream, q: CuDevicePtr, gate: CuDevicePtr,
        k: CuDevicePtr, v: CuDevicePtr, out: CuDevicePtr, blocks: CuDevicePtr,
        scores: CuDevicePtr, rows: usize, pos: usize, cap: usize,
    ) -> Result<()> {
        self.sparse_gqa_parallel_ctrl(stream, q, gate, k, v, out, blocks, scores, rows, pos, cap, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_gqa_parallel_ctrl(
        &self, stream: &Stream, q: CuDevicePtr, gate: CuDevicePtr,
        k: CuDevicePtr, v: CuDevicePtr, out: CuDevicePtr, blocks: CuDevicePtr,
        scores: CuDevicePtr, rows: usize, pos: usize, cap: usize,
        control: CuDevicePtr,
    ) -> Result<()> {
        self.sparse_gqa_with_value_scratch(stream, q, gate, k, v, out, blocks, scores, rows, pos,
                                           cap, control, 0)
    }

    /// Optional feature-major scratch for a singleton's two KV heads. Each of
    /// their 128 half2 features has space for 2,080 selected token positions.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_gqa_with_value_scratch(
        &self, stream: &Stream, mut q: CuDevicePtr, mut gate: CuDevicePtr,
        mut k: CuDevicePtr, mut v: CuDevicePtr, mut out: CuDevicePtr, mut blocks: CuDevicePtr,
        mut scores: CuDevicePtr, rows: usize, pos: usize, cap: usize,
        mut control: CuDevicePtr, mut gathered: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 { return Ok(()); }
        let (mut p, mut c) = (pos as i32, cap as i32);
        let nh = self.q4_nh_q;
        let mut coefficients = scores + (rows * nh * 2052 * 4) as u64;
        let mut dots = [
            (&raw mut q).cast(), (&raw mut k).cast(), (&raw mut blocks).cast(), (&raw mut scores).cast(),
            (&raw mut p).cast(), (&raw mut c).cast(), (&raw mut control).cast(),
        ];
        let mut prefix = [(&raw mut scores).cast(), (&raw mut coefficients).cast(), (&raw mut p).cast(), (&raw mut control).cast()];
        let transposed = rows == 1 && gathered != 0;
        let mut gather = [(&raw mut v).cast(), (&raw mut blocks).cast(), (&raw mut gathered).cast(),
                          (&raw mut p).cast(), (&raw mut c).cast(), (&raw mut control).cast()];
        let mut values = if transposed { gathered } else { v };
        let mut weighted = [
            (&raw mut coefficients).cast(), (&raw mut values).cast(), (&raw mut gate).cast(), (&raw mut out).cast(),
            (&raw mut blocks).cast(), (&raw mut p).cast(), (&raw mut c).cast(), (&raw mut control).cast(),
        ];
        unsafe {
            self.sparse_dots.launch((257, nh as u32, rows as u32), (32, 8, 1), 0, stream, &mut dots)?;
            self.sparse_coefficients.launch((rows as u32, nh as u32, 1), (256, 1, 1), 0, stream, &mut prefix)?;
            if transposed {
                self.sparse_gather_values.launch((4, 65, 2), (32, 8, 1), 0, stream, &mut gather)?;
                self.sparse_weighted_gathered.launch((16, nh as u32, 1), (64, 1, 1), 0, stream, &mut weighted)
            } else if rows == 1 {
                self.sparse_weighted_one.launch((16, nh as u32, 1), (64, 1, 1), 0, stream, &mut weighted)
            } else {
                self.sparse_weighted.launch((rows as u32, nh as u32, 1), (128, 1, 1), 0, stream, &mut weighted)
            }
        }
    }

    /// Bytes of `q4_flash_decode` scratch for `rows` rows (24 Q heads; use `_for_heads` for 16 Q heads).
    pub fn q4_flash_scratch_bytes(rows: usize) -> usize {
        Self::q4_flash_scratch_bytes_for_heads(rows, 24)
    }
    pub fn q4_flash_scratch_bytes_for_heads(rows: usize, nh_q: usize) -> usize {
        rows * nh_q * Self::Q4_FLASH_SPLITS * (256 + 2) * 4
    }
    pub fn q4_flash_scratch_bytes_for(&self, rows: usize) -> usize {
        Self::q4_flash_scratch_bytes_for_heads(rows, self.q4_nh_q)
    }
    const Q4_FLASH_SPLITS: usize = 65;

    /// Split-position (flash) decode attention for one to eight rows over the dense prefix
    /// (`blocks` 0, every length <= 2051) or the selected sparse blocks. The grid covers the
    /// largest visible count, so a graph captured with a device `control` position serves
    /// every position. Not bitwise equal to the serial online-softmax paths.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_flash_decode(
        &self, stream: &Stream, q: CuDevicePtr, gate: CuDevicePtr, k: CuDevicePtr,
        v: CuDevicePtr, out: CuDevicePtr, blocks: CuDevicePtr, scratch: CuDevicePtr,
        rows: usize, pos: usize, cap: usize, control: CuDevicePtr,
    ) -> Result<()> {
        self.q4_flash_decode_impl::<()>(stream, q, gate, k, v, out, blocks, scratch, rows, pos, cap, control, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_flash_decode_tiered(
        &self, stream: &Stream, q: CuDevicePtr, gate: CuDevicePtr, view: TieredKvF16View, out: CuDevicePtr, blocks: CuDevicePtr, scratch: CuDevicePtr,
        rows: usize, pos: usize, control: CuDevicePtr,
    ) -> Result<()> {
        self.q4_flash_decode_impl(stream, q, gate, view.hot_k, view.hot_v, out, blocks, scratch,
            rows, pos, view.hot_cap as usize, control, Some((view.kernel(&self.q4_flash_split_tiered), view)))
    }

    /// Flash decode over four-token FP16 pool slots. The scratch layout matches full-VRAM decode.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_flash_decode_paged(
        &self, stream: &Stream, q: CuDevicePtr, gate: CuDevicePtr, view: PagedKvF16View,
        out: CuDevicePtr, blocks: CuDevicePtr, scratch: CuDevicePtr, rows: usize,
        pos: usize, control: CuDevicePtr,
    ) -> Result<()> {
        view.validate();
        self.q4_flash_decode_impl(stream, q, gate, view.hot_k, view.hot_v, out, blocks, scratch,
            rows, pos, view.hot_cap as usize, control, Some((&self.q4_flash_split_paged, view)))
    }

    /// Split GPU+CPU DDR5 cold-KV flash decode (`rows = 1..=8`, capture-safe inside CUDA Driver Graphs):
    /// 1. `ddr5_submit`: copies `q` FP16 + `blocks` into mapped-pinned `doorbell` and rings CPU SpinPool.
    /// 2. `flash_split_ddr5`: concurrently computes GPU hot-ring + sink splits (early-exits all-cold splits).
    /// 3. `ddr5_wait`: 1-thread bounded spin wait for CPU `ack_seq >= req_seq`.
    /// 4. `flash_combine_ddr5`: exact online log-sum-exp combine of GPU splits + CPU cold split + gate.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_flash_decode_ddr5(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut gate: CuDevicePtr,
        mut view: crate::tiered_kv::Ddr5HotSinkKvF16View,
        mut out: CuDevicePtr,
        mut blocks: CuDevicePtr,
        scratch: CuDevicePtr,
        mut doorbell: CuDevicePtr,
        mut fault: CuDevicePtr,
        mut timeout_ns: u64,
        rows: usize,
        pos: usize,
        mut control: CuDevicePtr,
    ) -> Result<()> {
        assert!((1..=8).contains(&rows));
        assert!(doorbell != 0 && fault != 0 && view.hot_cap > 0);
        let nh = self.q4_nh_q;
        let split_threads = ((nh / 2) * 32) as u32;
        let mut r_i = rows as i32;
        let mut nh_i = nh as i32;
        let mut p = pos as i32;
        let mut cold_fb = view.cold_end;
        let mut sink_fb = view.n_sink;
        let mut partial = scratch;
        let mut stats = scratch + (rows * nh * Self::Q4_FLASH_SPLITS * 256 * 4) as u64;

        let mut submit_args = [
            (&raw mut doorbell).cast(),
            (&raw mut q).cast(),
            (&raw mut blocks).cast(),
            (&raw mut r_i).cast(),
            (&raw mut nh_i).cast(),
            (&raw mut p).cast(),
            (&raw mut cold_fb).cast(),
            (&raw mut sink_fb).cast(),
            (&raw mut control).cast(),
            (&raw mut fault).cast(),
        ];
        let mut split_args = [
            (&raw mut q).cast(),
            (&raw mut blocks).cast(),
            (&raw mut partial).cast(),
            (&raw mut stats).cast(),
            (&raw mut p).cast(),
            (&raw mut view).cast(),
            (&raw mut control).cast(),
        ];
        let mut wait_args = [
            (&raw mut doorbell).cast(),
            (&raw mut fault).cast(),
            (&raw mut timeout_ns).cast(),
        ];
        let mut combine_args = [
            (&raw mut partial).cast(),
            (&raw mut stats).cast(),
            (&raw mut gate).cast(),
            (&raw mut out).cast(),
            (&raw mut doorbell).cast(),
            (&raw mut fault).cast(),
            (&raw mut p).cast(),
            (&raw mut control).cast(),
        ];
        unsafe {
            self.q4_ddr5_submit.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut submit_args)?;
            self.q4_flash_split_ddr5.launch(
                (Self::Q4_FLASH_SPLITS as u32, 2, rows as u32),
                (split_threads, 1, 1),
                0,
                stream,
                &mut split_args,
            )?;
            self.q4_ddr5_wait.launch((1, 1, 1), (1, 1, 1), 0, stream, &mut wait_args)?;
            self.q4_flash_combine_ddr5.launch(
                (nh as u32, rows as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut combine_args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn q4_flash_decode_impl<V>(
        &self, stream: &Stream, mut q: CuDevicePtr, mut gate: CuDevicePtr, mut k: CuDevicePtr,
        mut v: CuDevicePtr, mut out: CuDevicePtr, mut blocks: CuDevicePtr, scratch: CuDevicePtr,
        rows: usize, pos: usize, cap: usize, mut control: CuDevicePtr,
        view: Option<(&CudaFunction, V)>,
    ) -> Result<()> {
        assert!((1..=8).contains(&rows));
        let nh = self.q4_nh_q;
        let split_threads = ((nh / 2) * 32) as u32;
        let (mut p, mut c) = (pos as i32, cap as i32);
        let mut partial = scratch;
        let mut stats = scratch + (rows * nh * Self::Q4_FLASH_SPLITS * 256 * 4) as u64;
        let mut combine = [
            (&raw mut partial).cast(), (&raw mut stats).cast(), (&raw mut gate).cast(), (&raw mut out).cast(),
            (&raw mut p).cast(), (&raw mut control).cast(),
        ];
        unsafe {
            if let Some((kernel, mut view)) = view {
                let mut split = [
                    (&raw mut q).cast(), (&raw mut blocks).cast(), (&raw mut partial).cast(),
                    (&raw mut stats).cast(), (&raw mut p).cast(), (&raw mut view).cast(),
                    (&raw mut control).cast(),
                ];
                kernel.launch((Self::Q4_FLASH_SPLITS as u32, 2, rows as u32), (split_threads, 1, 1), 0, stream, &mut split)?;
            } else {
                let mut split = [
                    (&raw mut q).cast(), (&raw mut k).cast(), (&raw mut v).cast(), (&raw mut blocks).cast(),
                    (&raw mut partial).cast(), (&raw mut stats).cast(), (&raw mut p).cast(), (&raw mut c).cast(),
                    (&raw mut control).cast(),
                ];
                self.q4_flash_split.launch((Self::Q4_FLASH_SPLITS as u32, 2, rows as u32), (split_threads, 1, 1), 0, stream, &mut split)?;
            }
            self.q4_flash_combine.launch((nh as u32, rows as u32, 1), (128, 1, 1), 0, stream, &mut combine)
        }
    }

    /// Shared-prefix + per-branch suffix Flash-Next split-KV attention for `rows` (`1..=8`)
    /// independent lockstep branches (bit-identical to `q4_flash_decode` in both dense & sparse regimes).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_flash_decode_shared(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        gate: CuDevicePtr,
        prefix_k: CuDevicePtr,
        prefix_v: CuDevicePtr,
        branch_k: CuDevicePtr,
        branch_v: CuDevicePtr,
        out: CuDevicePtr,
        blocks: CuDevicePtr,
        scratch: CuDevicePtr,
        slot_map: CuDevicePtr,
        row_lengths: CuDevicePtr,
        rows: usize,
        prefix_len: usize,
        suffix_cap: usize,
        cap: usize,
    ) -> Result<()> {
        self.q4_flash_decode_shared_impl(stream, q, gate, prefix_k, prefix_v, branch_k, branch_v, out, blocks, scratch, slot_map, row_lengths, rows, prefix_len, suffix_cap, cap, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_flash_decode_shared_tiered(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        gate: CuDevicePtr,
        view: TieredKvF16View,
        branch_k: CuDevicePtr,
        branch_v: CuDevicePtr,
        out: CuDevicePtr,
        blocks: CuDevicePtr,
        scratch: CuDevicePtr,
        slot_map: CuDevicePtr,
        row_lengths: CuDevicePtr,
        rows: usize,
        prefix_len: usize,
        suffix_cap: usize,
    ) -> Result<()> {
        self.q4_flash_decode_shared_impl(stream, q, gate, view.hot_k, view.hot_v, branch_k, branch_v, out, blocks, scratch, slot_map, row_lengths, rows, prefix_len, suffix_cap, view.hot_cap as usize, Some(view))
    }

    #[allow(clippy::too_many_arguments)]
    fn q4_flash_decode_shared_impl(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut gate: CuDevicePtr,
        mut prefix_k: CuDevicePtr,
        mut prefix_v: CuDevicePtr,
        mut branch_k: CuDevicePtr,
        mut branch_v: CuDevicePtr,
        mut out: CuDevicePtr,
        mut blocks: CuDevicePtr,
        scratch: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        mut row_lengths: CuDevicePtr,
        rows: usize,
        prefix_len: usize,
        suffix_cap: usize,
        cap: usize,
        view: Option<TieredKvF16View>,
    ) -> Result<()> {
        assert!((1..=8).contains(&rows));
        let nh = self.q4_nh_q;
        let split_threads = ((nh / 2) * 32) as u32;
        let (mut pl, mut sc, mut c) = (prefix_len as i32, suffix_cap as i32, cap as i32);
        let mut partial = scratch;
        let mut stats = scratch + (rows * nh * Self::Q4_FLASH_SPLITS * 256 * 4) as u64;
        let mut combine = [
            (&raw mut partial).cast(),
            (&raw mut stats).cast(),
            (&raw mut gate).cast(),
            (&raw mut out).cast(),
            (&raw mut row_lengths).cast(),
        ];
        unsafe {
            if let Some(mut view) = view {
                let mut split = [
                    (&raw mut q).cast(), (&raw mut branch_k).cast(), (&raw mut branch_v).cast(),
                    (&raw mut blocks).cast(), (&raw mut partial).cast(), (&raw mut stats).cast(),
                    (&raw mut slot_map).cast(), (&raw mut row_lengths).cast(), (&raw mut pl).cast(),
                    (&raw mut sc).cast(), (&raw mut view).cast(),
                ];
                view.kernel(&self.q4_flash_split_shared_tiered).launch(
                    (Self::Q4_FLASH_SPLITS as u32, 2, rows as u32),
                    (split_threads, 1, 1),
                    0,
                    stream,
                    &mut split,
                )?;
            } else {
                let mut split = [
                    (&raw mut q).cast(),
                    (&raw mut prefix_k).cast(),
                    (&raw mut prefix_v).cast(),
                    (&raw mut branch_k).cast(),
                    (&raw mut branch_v).cast(),
                    (&raw mut blocks).cast(),
                    (&raw mut partial).cast(),
                    (&raw mut stats).cast(),
                    (&raw mut slot_map).cast(),
                    (&raw mut row_lengths).cast(),
                    (&raw mut pl).cast(),
                    (&raw mut sc).cast(),
                    (&raw mut c).cast(),
                ];
                self.q4_flash_split_shared.launch(
                    (Self::Q4_FLASH_SPLITS as u32, 2, rows as u32),
                    (split_threads, 1, 1),
                    0,
                    stream,
                    &mut split,
                )?;
            }
            self.q4_flash_combine_shared.launch(
                (nh as u32, rows as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut combine,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_dense_one(&self, stream: &Stream, mut q: CuDevicePtr, mut gate: CuDevicePtr,
        mut k: CuDevicePtr, mut v: CuDevicePtr, mut out: CuDevicePtr, mut position: CuDevicePtr,
        capacity: usize) -> Result<()> {
        let mut capacity = capacity as i32;
        let mut args = [(&raw mut q).cast(), (&raw mut gate).cast(), (&raw mut k).cast(),
            (&raw mut v).cast(), (&raw mut out).cast(), (&raw mut position).cast(), (&raw mut capacity).cast()];
        unsafe { self.q4_dense_one.launch((1, (self.q4_nh_q / 8) as u32, 1), (32, 8, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_flash_tc_gated(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        qg_raw: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        max_seq: usize,
        scale: f32,
    ) -> Result<()> {
        self.gqa_flash_tc_gated_with_init_strided(
            stream, q, qg_raw, k_cache, v_cache, out_bf16,
            rows, nh_q, nh_kv, pos0, max_seq, scale, 0, 0, 0, 0, nh_q * 512,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_flash_tc_gated_with_init(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        qg_raw: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        max_seq: usize,
        scale: f32,
        kv_start_override: usize,
        init_m: CuDevicePtr,
        init_l: CuDevicePtr,
        init_o: CuDevicePtr,
    ) -> Result<()> {
        self.gqa_flash_tc_gated_with_init_strided(
            stream, q, qg_raw, k_cache, v_cache, out_bf16,
            rows, nh_q, nh_kv, pos0, max_seq, scale, kv_start_override, init_m, init_l, init_o, nh_q * 512,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_flash_tc_gated_with_init_strided(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut qg_raw: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        max_seq: usize,
        mut scale: f32,
        kv_start_override: usize,
        mut init_m: CuDevicePtr,
        mut init_l: CuDevicePtr,
        mut init_o: CuDevicePtr,
        qg_stride: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut p0_i = pos0 as i32;
        let mut ms_i = max_seq as i32;
        let mut kso_i = kv_start_override as i32;
        let mut qgs_i = qg_stride as i32;
        let mut args: [*mut c_void; 16] = [
            &mut q as *mut _ as *mut c_void,
            &mut qg_raw as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut ms_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut kso_i as *mut _ as *mut c_void,
            &mut init_m as *mut _ as *mut c_void,
            &mut init_l as *mut _ as *mut c_void,
            &mut init_o as *mut _ as *mut c_void,
            &mut qgs_i as *mut _ as *mut c_void,
        ];
        let q_tiles = ((rows + 15) / 16) as u32;
        unsafe {
            self.gqa_flash_tc_gated
                .launch((q_tiles, nh_q as u32, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attend_split_gated(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        qg_raw: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        splits: usize,
        pos0: usize,
        max_seq: usize,
        scale: f32,
    ) -> Result<()> {
        self.gqa_attend_split_gated_strided(
            stream, q, qg_raw, k_cache, v_cache, part_m, part_l, part_o, out_bf16,
            rows, nh_q, nh_kv, splits, pos0, max_seq, scale, nh_q * 512,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attend_split_gated_strided_bidir(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        qg_raw: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        splits: usize,
        pos0: usize,
        max_seq: usize,
        scale: f32,
        qg_stride: usize,
        bidirectional: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if splits <= 1 && !bidirectional {
            return self.gqa_attend_gated_strided(
                stream, q, qg_raw, k_cache, v_cache, out_bf16, rows, nh_q, nh_kv, pos0, max_seq, scale, qg_stride,
            );
        }
        let eff_splits = splits.max(1);
        self.gqa_split_part_ctrl_bidir(
            stream, q, k_cache, v_cache, part_m, part_l, part_o,
            rows, nh_q, nh_kv, eff_splits, pos0, max_seq, scale, 0, 0, eff_splits, 0, bidirectional,
        )?;
        self.gqa_split_reduce_gated_strided(
            stream, part_m, part_l, part_o, qg_raw, out_bf16, rows, nh_q, eff_splits, qg_stride,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attend_split_gated_strided(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        qg_raw: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        splits: usize,
        pos0: usize,
        max_seq: usize,
        scale: f32,
        qg_stride: usize,
    ) -> Result<()> {
        self.gqa_attend_split_gated_strided_bidir(
            stream, q, qg_raw, k_cache, v_cache, part_m, part_l, part_o, out_bf16,
            rows, nh_q, nh_kv, splits, pos0, max_seq, scale, qg_stride, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_split_part(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        splits: usize,
        pos0: usize,
        max_seq: usize,
        scale: f32,
        kv_start_override: usize,
        split_offset: usize,
        total_splits: usize,
    ) -> Result<()> {
        self.gqa_split_part_ctrl_bidir(
            stream, q, k_cache, v_cache, part_m, part_l, part_o,
            rows, nh_q, nh_kv, splits, pos0, max_seq, scale, kv_start_override, split_offset, total_splits, 0, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_split_part_ctrl(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        splits: usize,
        pos0: usize,
        max_seq: usize,
        scale: f32,
        kv_start_override: usize,
        split_offset: usize,
        total_splits: usize,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        self.gqa_split_part_ctrl_bidir(
            stream, q, k_cache, v_cache, part_m, part_l, part_o,
            rows, nh_q, nh_kv, splits, pos0, max_seq, scale, kv_start_override, split_offset, total_splits, ctrl_ptr, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_split_part_ctrl_bidir(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        splits: usize,
        pos0: usize,
        max_seq: usize,
        scale: f32,
        kv_start_override: usize,
        split_offset: usize,
        total_splits: usize,
        ctrl_ptr: CuDevicePtr,
        bidirectional: bool,
    ) -> Result<()> {
        self.gqa_split_part_ctrl_tree(
            stream,
            q,
            k_cache,
            v_cache,
            part_m,
            part_l,
            part_o,
            rows,
            nh_q,
            nh_kv,
            splits,
            pos0,
            max_seq,
            scale,
            kv_start_override,
            split_offset,
            total_splits,
            ctrl_ptr,
            bidirectional,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_split_part_ctrl_tree(
        &self,
        stream: &Stream,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        splits: usize,
        pos0: usize,
        max_seq: usize,
        scale: f32,
        kv_start_override: usize,
        split_offset: usize,
        total_splits: usize,
        ctrl_ptr: CuDevicePtr,
        bidirectional: bool,
        tree_anc_mask: CuDevicePtr,
    ) -> Result<()> {
        self.gqa_split_part_ctrl_packed_sparse(
            stream,
            q,
            k_cache,
            v_cache,
            part_m,
            part_l,
            part_o,
            rows,
            nh_q,
            nh_kv,
            splits,
            pos0,
            max_seq,
            scale,
            kv_start_override,
            split_offset,
            total_splits,
            ctrl_ptr,
            bidirectional,
            tree_anc_mask,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_split_part_ctrl_packed_sparse(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        splits: usize,
        pos0: usize,
        max_seq: usize,
        mut scale: f32,
        kv_start_override: usize,
        split_offset: usize,
        total_splits: usize,
        mut ctrl_ptr: CuDevicePtr,
        bidirectional: bool,
        mut tree_anc_mask: CuDevicePtr,
        mut packed_mask64: CuDevicePtr,
        packed_v_rows: usize,
        mut tile_max_out: CuDevicePtr,
        tile_max_stride: usize,
        mut sparse_tiles: CuDevicePtr,
        n_sparse_tiles: usize,
        sparse_local_win: usize,
        sparse_row_start: usize,
    ) -> Result<()> {
        if rows == 0 || splits == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut sp_i = splits as i32;
        let mut p0_i = pos0 as i32;
        let mut ms_i = max_seq as i32;
        let mut kso_i = kv_start_override as i32;
        let mut so_i = split_offset as i32;
        let mut ts_i = total_splits as i32;
        let mut bidir_i: i32 = if bidirectional { 1 } else { 0 };
        let mut pvr_i = packed_v_rows as i32;
        let mut tms_i = tile_max_stride as i32;
        let mut nst_i = n_sparse_tiles as i32;
        let mut slw_i = sparse_local_win as i32;
        let mut srs_i = sparse_row_start as i32;
        let mut args: [*mut c_void; 27] = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut sp_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut ms_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut kso_i as *mut _ as *mut c_void,
            &mut so_i as *mut _ as *mut c_void,
            &mut ts_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
            &mut bidir_i as *mut _ as *mut c_void,
            &mut tree_anc_mask as *mut _ as *mut c_void,
            &mut packed_mask64 as *mut _ as *mut c_void,
            &mut pvr_i as *mut _ as *mut c_void,
            &mut tile_max_out as *mut _ as *mut c_void,
            &mut tms_i as *mut _ as *mut c_void,
            &mut sparse_tiles as *mut _ as *mut c_void,
            &mut nst_i as *mut _ as *mut c_void,
            &mut slw_i as *mut _ as *mut c_void,
            &mut srs_i as *mut _ as *mut c_void,
        ];
        let q_groups = ((nh_q + 7) / 8) as u32;
        if rows >= 2 {
            let r_tiles = ((rows + 3) / 4) as u32;
            unsafe {
                self.gqa_split_part_m4.launch(
                    (splits as u32, q_groups, r_tiles),
                    (32, 8, 1),
                    0,
                    stream,
                    &mut args,
                )
            }
        } else {
            unsafe {
                self.gqa_split_part.launch(
                    (splits as u32, q_groups, rows as u32),
                    (32, 8, 1),
                    0,
                    stream,
                    &mut args,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_split_reduce_gated(
        &self,
        stream: &Stream,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        qg_raw: CuDevicePtr,
        out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        total_splits: usize,
    ) -> Result<()> {
        self.gqa_split_reduce_gated_strided(
            stream, part_m, part_l, part_o, qg_raw, out_bf16, rows, nh_q, total_splits, nh_q * 512,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_split_reduce_gated_strided(
        &self,
        stream: &Stream,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        mut qg_raw: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        total_splits: usize,
        qg_stride: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut nq_i = nh_q as i32;
        let mut sp_i = total_splits as i32;
        let mut qgs_i = qg_stride as i32;
        let mut args: [*mut c_void; 9] = [
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut qg_raw as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut sp_i as *mut _ as *mut c_void,
            &mut qgs_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gqa_split_reduce_gated.launch(
                (rows as u32, nh_q as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    pub fn softmax_topk(
        &self,
        stream: &Stream,
        logits: CuDevicePtr,
        out_picks: CuDevicePtr,
        out_wts: CuDevicePtr,
        rows: usize,
        experts: usize,
        top_k: usize,
    ) -> Result<()> {
        self.softmax_topk_missing_calibrated(
            stream, logits, out_picks, out_wts, rows, experts, top_k, 0, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn softmax_topk_calibrated(
        &self,
        stream: &Stream,
        logits: CuDevicePtr,
        out_picks: CuDevicePtr,
        out_wts: CuDevicePtr,
        rows: usize,
        experts: usize,
        top_k: usize,
        norm_k: usize,
    ) -> Result<()> {
        self.softmax_topk_missing_calibrated(
            stream, logits, out_picks, out_wts, rows, experts, top_k, norm_k, None,
        )
    }

    /// [`Self::softmax_topk`] that also stores the bit mask of picks with no slot in `map`
    /// (`[experts]`, negative = not resident) to `missing` (one u32). Single row only.
    #[allow(clippy::too_many_arguments)]
    pub fn softmax_topk_missing(
        &self,
        stream: &Stream,
        logits: CuDevicePtr,
        out_picks: CuDevicePtr,
        out_wts: CuDevicePtr,
        rows: usize,
        experts: usize,
        top_k: usize,
        miss: Option<(CuDevicePtr, CuDevicePtr)>,
    ) -> Result<()> {
        self.softmax_topk_missing_calibrated(
            stream, logits, out_picks, out_wts, rows, experts, top_k, 0, miss,
        )
    }

    /// [`Self::softmax_topk_missing`] with optional test-time `token_alpha` norm calibration
    /// (`norm_k == 0` or `norm_k == top_k` for standard renormalization; `norm_k > 0` normalizes
    /// the top-`top_k` probabilities by the top-`norm_k` probability mass, arXiv:2612.13386 Eq. 4).
    #[allow(clippy::too_many_arguments)]
    pub fn softmax_topk_missing_calibrated(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        mut out_picks: CuDevicePtr,
        mut out_wts: CuDevicePtr,
        rows: usize,
        experts: usize,
        top_k: usize,
        norm_k: usize,
        miss: Option<(CuDevicePtr, CuDevicePtr)>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(experts <= 1024 && top_k > 0 && top_k <= 32 && norm_k <= 32);
        assert!(miss.is_none() || rows == 1);
        let (mut map, mut missing) = miss.unwrap_or((0, 0));
        let mut r_i = rows as i32;
        let mut e_i = experts as i32;
        let mut k_i = top_k as i32;
        let mut nk_i = norm_k as i32;
        let mut args: [*mut c_void; 9] = [
            &mut logits as *mut _ as *mut c_void,
            &mut out_picks as *mut _ as *mut c_void,
            &mut out_wts as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut e_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut map as *mut _ as *mut c_void,
            &mut missing as *mut _ as *mut c_void,
            &mut nk_i as *mut _ as *mut c_void,
        ];
        unsafe { self.softmax_topk.launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    /// Qwen4 decode router for one row in one launch, bit-identical to the plain 2,560 -> 512
    /// FP16 projection (`q4_linear_k2560`) followed by [`Self::softmax_topk_missing`] with
    /// `map`. `x` is the f32 input, `w` the `[512, 2560]` router and `logits` 512 f32 of
    /// scratch. `counter` is a u32 that is zero before the first launch and that every
    /// launch leaves at zero, so launches sharing it must be stream-ordered. With
    /// `publish = (row, [mapped, uids, count, members])` it also does what
    /// `q4_publish_routes` does with `missing` and those groups.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_route_one(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut logits: CuDevicePtr,
        mut picks: CuDevicePtr,
        mut wts: CuDevicePtr,
        mut map: CuDevicePtr,
        mut missing: CuDevicePtr,
        mut counter: CuDevicePtr,
        publish: Option<(CuDevicePtr, [CuDevicePtr; 4])>,
        mut live_mask: CuDevicePtr,
    ) -> Result<()> {
        assert!(map != 0 && counter != 0);
        let (mut row, [mut mapped, mut uids, mut count, mut members]) = publish.unwrap_or((0, [0; 4]));
        let blocks = if self.q4_nh_q == 16 { 32u32 } else { 64u32 };
        let mut args = [
            (&raw mut x).cast(), (&raw mut w).cast(), (&raw mut logits).cast(), (&raw mut picks).cast(),
            (&raw mut wts).cast(), (&raw mut map).cast(), (&raw mut missing).cast(), (&raw mut counter).cast(),
            (&raw mut row).cast(), (&raw mut mapped).cast(), (&raw mut uids).cast(), (&raw mut count).cast(),
            (&raw mut members).cast(), (&raw mut live_mask).cast(),
        ];
        unsafe { self.q4_route_one.launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route_remap_group(
        &self,
        stream: &Stream,
        logits: CuDevicePtr,
        logits_stride: usize,
        layer_map: CuDevicePtr,
        out_mapped: CuDevicePtr,
        out_wts: CuDevicePtr,
        out_uids: CuDevicePtr,
        out_ucount: CuDevicePtr,
        out_members: CuDevicePtr,
        out_sh_gate: CuDevicePtr, // 0 if not stacked
        rows: usize,
        experts: usize,
        top_k: usize,
        vram_slots: usize,
    ) -> Result<()> {
        self.route_remap_group_calibrated(
            stream,
            logits,
            logits_stride,
            layer_map,
            out_mapped,
            out_wts,
            out_uids,
            out_ucount,
            out_members,
            out_sh_gate,
            rows,
            experts,
            top_k,
            vram_slots,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route_remap_group_calibrated(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        logits_stride: usize,
        mut layer_map: CuDevicePtr,
        mut out_mapped: CuDevicePtr,
        mut out_wts: CuDevicePtr,
        mut out_uids: CuDevicePtr,
        mut out_ucount: CuDevicePtr,
        mut out_members: CuDevicePtr,
        mut out_sh_gate: CuDevicePtr, // 0 if not stacked
        rows: usize,
        experts: usize,
        top_k: usize,
        vram_slots: usize,
        norm_k: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(rows <= 16 && experts <= 512 && top_k > 0 && top_k <= 16 && norm_k <= 32 && rows * top_k <= 256);
        let mut ls_i = logits_stride as i32;
        let mut r_i = rows as i32;
        let mut e_i = experts as i32;
        let mut k_i = top_k as i32;
        let mut vs_i = vram_slots as i32;
        let mut nk_i = norm_k as i32;
        let mut args: [*mut c_void; 14] = [
            &mut logits as *mut _ as *mut c_void,
            &mut ls_i as *mut _ as *mut c_void,
            &mut layer_map as *mut _ as *mut c_void,
            &mut out_mapped as *mut _ as *mut c_void,
            &mut out_wts as *mut _ as *mut c_void,
            &mut out_uids as *mut _ as *mut c_void,
            &mut out_ucount as *mut _ as *mut c_void,
            &mut out_members as *mut _ as *mut c_void,
            &mut out_sh_gate as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut e_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut vs_i as *mut _ as *mut c_void,
            &mut nk_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.route_remap_group
                .launch((1, 1, 1), ((rows * 32) as u32, 1, 1), 0, stream, &mut args)
        }
    }

    /// Mask structurally pruned experts (`live_mask[e] == 0`) to `-INFINITY` in `logits[rows, stride]`
    /// before softmax top-k routing. Only invoked when a REAP-pruned pack is active.
    pub fn mask_router_logits(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        mut live_mask: CuDevicePtr,
        rows: usize,
        stride: usize,
        experts: usize,
    ) -> Result<()> {
        if rows == 0 || experts == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut s_i = stride as i32;
        let mut e_i = experts as i32;
        let mut args: [*mut c_void; 5] = [
            &mut logits as *mut _ as *mut c_void,
            &mut live_mask as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut e_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mask_router_logits
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn softmax_topk_biased(
        &self,
        stream: &Stream,
        logits: CuDevicePtr,
        layer_map: CuDevicePtr,
        out_picks: CuDevicePtr,
        out_wts: CuDevicePtr,
        rows: usize,
        experts: usize,
        top_k: usize,
        residency_bias: f32,
        strict_k: usize,
        dyn_topk_mass: f32,
        dyn_topk_min_k: usize,
    ) -> Result<()> {
        self.softmax_topk_biased_calibrated(
            stream,
            logits,
            layer_map,
            out_picks,
            out_wts,
            rows,
            experts,
            top_k,
            residency_bias,
            strict_k,
            dyn_topk_mass,
            dyn_topk_min_k,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn softmax_topk_biased_calibrated(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        mut layer_map: CuDevicePtr,
        mut out_picks: CuDevicePtr,
        mut out_wts: CuDevicePtr,
        rows: usize,
        experts: usize,
        top_k: usize,
        mut residency_bias: f32,
        strict_k: usize,
        mut dyn_topk_mass: f32,
        dyn_topk_min_k: usize,
        norm_k: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(experts <= 1024 && top_k > 0 && top_k <= 32 && norm_k <= 32);
        let mut r_i = rows as i32;
        let mut e_i = experts as i32;
        let mut k_i = top_k as i32;
        let mut sk_i = strict_k as i32;
        let mut mk_i = dyn_topk_min_k as i32;
        let mut nk_i = norm_k as i32;
        let mut args: [*mut c_void; 12] = [
            &mut logits as *mut _ as *mut c_void,
            &mut layer_map as *mut _ as *mut c_void,
            &mut out_picks as *mut _ as *mut c_void,
            &mut out_wts as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut e_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut residency_bias as *mut _ as *mut c_void,
            &mut sk_i as *mut _ as *mut c_void,
            &mut dyn_topk_mass as *mut _ as *mut c_void,
            &mut mk_i as *mut _ as *mut c_void,
            &mut nk_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.softmax_topk_biased
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_residual_add(
        &self,
        stream: &Stream,
        mut x_f32: CuDevicePtr,
        mut routed_f32: CuDevicePtr,
        mut shared_f32: CuDevicePtr,
        mut shared_gate_logit: CuDevicePtr,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let total = rows * dim;
        if total == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut args: [*mut c_void; 6] = [
            &mut x_f32 as *mut _ as *mut c_void,
            &mut routed_f32 as *mut _ as *mut c_void,
            &mut shared_f32 as *mut _ as *mut c_void,
            &mut shared_gate_logit as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        let gx = ((total + 255) / 256) as u32;
        unsafe { self.moe_residual_add.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    pub fn shared_residual_add(
        &self,
        stream: &Stream,
        mut x_f32: CuDevicePtr,
        mut shared_f32: CuDevicePtr,
        mut shared_gate_logit: CuDevicePtr,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let total = rows * dim;
        if total == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut args: [*mut c_void; 5] = [
            &mut x_f32 as *mut _ as *mut c_void,
            &mut shared_f32 as *mut _ as *mut c_void,
            &mut shared_gate_logit as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        let gx = ((total + 255) / 256) as u32;
        unsafe {
            self.shared_residual_add
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn residual_add_f32(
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
        unsafe { self.residual_add_f32.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    pub fn f32_to_bf16(
        &self,
        stream: &Stream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_i = n as i64;
        let mut args: [*mut c_void; 3] = [
            &mut src as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        let gx = ((n + 255) / 256) as u32;
        unsafe { self.f32_to_bf16.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    pub fn bf16_to_f32(
        &self,
        stream: &Stream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_i = n as i64;
        let mut args: [*mut c_void; 3] = [
            &mut src as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        let gx = ((n + 255) / 256) as u32;
        unsafe { self.bf16_to_f32.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    pub fn copy_tap_f32_to_bf16(
        &self,
        stream: &Stream,
        mut x_f32: CuDevicePtr,
        mut taps_bf16: CuDevicePtr,
        rows: usize,
        dim: usize,
        n_taps: usize,
        tap_slot: usize,
    ) -> Result<()> {
        let total = rows * dim;
        if total == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut nt_i = n_taps as i32;
        let mut ts_i = tap_slot as i32;
        let mut args: [*mut c_void; 6] = [
            &mut x_f32 as *mut _ as *mut c_void,
            &mut taps_bf16 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut nt_i as *mut _ as *mut c_void,
            &mut ts_i as *mut _ as *mut c_void,
        ];
        let gx = ((total + 255) / 256) as u32;
        unsafe {
            self.copy_tap_f32_to_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Two-stage exact GPU greedy FP32 argmax (`logits[rows, vocab]` -> `out_argmax[rows]`).
    /// `part_val` and `part_idx` must hold at least `rows * 32 * 4` bytes each.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_f32(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        mut part_val: CuDevicePtr,
        mut part_idx: CuDevicePtr,
        mut out_argmax: CuDevicePtr,
        rows: usize,
        vocab: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut v_i = vocab as i32;
        let mut args1: [*mut c_void; 5] = [
            &mut logits as *mut _ as *mut c_void,
            &mut part_val as *mut _ as *mut c_void,
            &mut part_idx as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_part_f32
                .launch((32, rows as u32, 1), (256, 1, 1), 0, stream, &mut args1)?;
        }
        let mut args2: [*mut c_void; 5] = [
            &mut part_val as *mut _ as *mut c_void,
            &mut part_idx as *mut _ as *mut c_void,
            &mut out_argmax as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_reduce_f32
                .launch((rows as u32, 1, 1), (32, 1, 1), 0, stream, &mut args2)
        }
    }

    /// Single-pass two-stage exact GPU FP32 argmax + top-1 softmax probability `p_max`.
    /// Writes packed `{int32 id, float p_max}` (`id` in low 32 bits, `p_max` in high 32 bits) to
    /// `out_pair` (`rows * 8` bytes). `part_val`, `part_idx`, and `part_sum` must hold at least
    /// `rows * 32 * 4` bytes each.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_prob_f32(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        mut part_val: CuDevicePtr,
        mut part_idx: CuDevicePtr,
        mut part_sum: CuDevicePtr,
        mut out_pair: CuDevicePtr,
        rows: usize,
        vocab: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut v_i = vocab as i32;
        let mut args1: [*mut c_void; 6] = [
            &mut logits as *mut _ as *mut c_void,
            &mut part_val as *mut _ as *mut c_void,
            &mut part_idx as *mut _ as *mut c_void,
            &mut part_sum as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_prob_part_f32
                .launch((32, rows as u32, 1), (256, 1, 1), 0, stream, &mut args1)?;
        }
        let mut args2: [*mut c_void; 6] = [
            &mut part_val as *mut _ as *mut c_void,
            &mut part_idx as *mut _ as *mut c_void,
            &mut part_sum as *mut _ as *mut c_void,
            &mut out_pair as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_prob_reduce_f32
                .launch((rows as u32, 1, 1), (32, 1, 1), 0, stream, &mut args2)
        }
    }

    /// Suppress a single token column (`mask_id`) to `-INFINITY` across `rows` rows of FP32 logits.
    pub fn solospec_mask_logit_f32(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        rows: usize,
        vocab: usize,
        mask_id: i32,
    ) -> Result<()> {
        if rows == 0 || mask_id < 0 || (mask_id as usize) >= vocab {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut v_i = vocab as i32;
        let mut m_i = mask_id;
        let mut args: [*mut c_void; 4] = [
            &mut logits as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
        ];
        let gx = ((rows + 31) / 32) as u32;
        unsafe {
            self.solospec_mask_logit_f32
                .launch((gx, 1, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    /// Extract exact top-8 finite non-`mask_id` logits + softmax weights for `carry_rows` starting
    /// at `row_offset` from `logits[*, vocab]`.
    #[allow(clippy::too_many_arguments)]
    pub fn solospec_carry_topk8_f32(
        &self,
        stream: &Stream,
        logits: CuDevicePtr,
        out_ids: CuDevicePtr,
        out_wts: CuDevicePtr,
        carry_rows: usize,
        row_offset: usize,
        vocab: usize,
        mask_id: i32,
    ) -> Result<()> {
        self.solospec_carry_topk8_indexed_f32(
            stream, logits, out_ids, out_wts, carry_rows, row_offset, vocab, mask_id, 0,
        )
    }

    /// Indexed variant of [`Self::solospec_carry_topk8_f32`]: when `src_rows != 0`, reads source
    /// row `src_rows[r]` for output carry slot `r` (used for LiteTree prediction carry).
    #[allow(clippy::too_many_arguments)]
    pub fn solospec_carry_topk8_indexed_f32(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        mut out_ids: CuDevicePtr,
        mut out_wts: CuDevicePtr,
        carry_rows: usize,
        row_offset: usize,
        vocab: usize,
        mask_id: i32,
        mut src_rows: CuDevicePtr,
    ) -> Result<()> {
        if carry_rows == 0 {
            return Ok(());
        }
        let mut cr_i = carry_rows as i32;
        let mut ro_i = row_offset as i32;
        let mut v_i = vocab as i32;
        let mut m_i = mask_id;
        let mut args: [*mut c_void; 8] = [
            &mut logits as *mut _ as *mut c_void,
            &mut out_ids as *mut _ as *mut c_void,
            &mut out_wts as *mut _ as *mut c_void,
            &mut cr_i as *mut _ as *mut c_void,
            &mut ro_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut src_rows as *mut _ as *mut c_void,
        ];
        unsafe {
            self.solospec_carry_topk8_f32
                .launch((carry_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Multi-layer in-place compaction of accepted tree verify rows into `[0..accept_len]` inside
    /// `verify_qkvz`, `verify_qkv_conv`, and `verify_ab`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_tree_verify_multi(
        &self,
        stream: &Stream,
        mut descs: CuDevicePtr,
        mut accepted_nodes: CuDevicePtr,
        num_layers: usize,
        accept_len: usize,
        qkvz_stride: usize,
        c_dim: usize,
        ab_stride: usize,
    ) -> Result<()> {
        if num_layers == 0 || accept_len <= 1 {
            return Ok(());
        }
        let max_cols = qkvz_stride.max(c_dim).max(ab_stride);
        if max_cols == 0 {
            return Ok(());
        }
        let mut nl_i = num_layers as i32;
        let mut al_i = accept_len as i32;
        let mut qs_i = qkvz_stride as i32;
        let mut cd_i = c_dim as i32;
        let mut abs_i = ab_stride as i32;
        let mut args: [*mut c_void; 7] = [
            &mut descs as *mut _ as *mut c_void,
            &mut accepted_nodes as *mut _ as *mut c_void,
            &mut nl_i as *mut _ as *mut c_void,
            &mut al_i as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut cd_i as *mut _ as *mut c_void,
            &mut abs_i as *mut _ as *mut c_void,
        ];
        let gx = ((max_cols + 255) / 256) as u32;
        unsafe {
            self.gather_tree_verify_multi.launch(
                (gx, num_layers as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Multi-layer ring-safe in-place compaction of accepted Full-Attention BF16 KV slots.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_compact_tree(
        &self,
        stream: &Stream,
        mut k_ptrs: CuDevicePtr,
        mut v_ptrs: CuDevicePtr,
        mut accepted_nodes: CuDevicePtr,
        num_full: usize,
        accept_len: usize,
        pos0: usize,
        max_seq: usize,
        nh_kv: usize,
    ) -> Result<()> {
        if num_full == 0 || accept_len <= 1 {
            return Ok(());
        }
        let mut nf_i = num_full as i32;
        let mut al_i = accept_len as i32;
        let mut p0_i = pos0 as i32;
        let mut ms_i = max_seq as i32;
        let mut nkv_i = nh_kv as i32;
        let mut args: [*mut c_void; 8] = [
            &mut k_ptrs as *mut _ as *mut c_void,
            &mut v_ptrs as *mut _ as *mut c_void,
            &mut accepted_nodes as *mut _ as *mut c_void,
            &mut nf_i as *mut _ as *mut c_void,
            &mut al_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut ms_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kv_compact_tree.launch(
                (nh_kv as u32, num_full as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Exact per-row log-softmax + top-20 `(id, log_p)` extractor for LiteTree draft rows.
    #[allow(clippy::too_many_arguments)]
    pub fn solospec_topk20_logp_f32(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        mut out_ids: CuDevicePtr,
        mut out_lp: CuDevicePtr,
        rows: usize,
        row_offset: usize,
        vocab: usize,
        mask_id: i32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut ro_i = row_offset as i32;
        let mut v_i = vocab as i32;
        let mut m_i = mask_id;
        let mut args: [*mut c_void; 7] = [
            &mut logits as *mut _ as *mut c_void,
            &mut out_ids as *mut _ as *mut c_void,
            &mut out_lp as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut ro_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.solospec_topk20_logp_f32
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// LiteTree plain RMSNorm (eps=1e-5) -> BF16, plus optional `none0[rows]` from top-K log-probs.
    #[allow(clippy::too_many_arguments)]
    pub fn litetree_rmsnorm_bf16(
        &self,
        stream: &Stream,
        x: CuDevicePtr,
        out_bf16: CuDevicePtr,
        lp_in: CuDevicePtr,
        none0_out: CuDevicePtr,
        rows: usize,
        dim: usize,
        in_f32: bool,
        k: usize,
    ) -> Result<()> {
        self.litetree_rmsnorm_bf16_ext(
            stream, x, out_bf16, lp_in, none0_out, rows, dim, in_f32, k, 1e-5f32, false, 1e-6f32,
        )
    }

    /// Extended LiteTree RMSNorm supporting One-Pass `head.py:16-18` `rms_bf16` (`eps=1e-6`,
    /// BF16-rounded inverse before multiply, `none_floor=1e-7`) as well as Two-Pass (`1e-5`,
    /// FP32 inverse, `1e-6`).
    #[allow(clippy::too_many_arguments)]
    pub fn litetree_rmsnorm_bf16_ext(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        mut lp_in: CuDevicePtr,
        mut none0_out: CuDevicePtr,
        rows: usize,
        dim: usize,
        in_f32: bool,
        k: usize,
        mut eps: f32,
        round_inv_bf16: bool,
        mut none_floor: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut f_i: i32 = if in_f32 { 1 } else { 0 };
        let mut k_i = k as i32;
        let mut rib_i: i32 = if round_inv_bf16 { 1 } else { 0 };
        let mut args: [*mut c_void; 11] = [
            &mut x as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut lp_in as *mut _ as *mut c_void,
            &mut none0_out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut f_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut rib_i as *mut _ as *mut c_void,
            &mut none_floor as *mut _ as *mut c_void,
        ];
        unsafe {
            self.litetree_rmsnorm_bf16
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// LiteTree plain LayerNorm (no affine, eps=1e-5) on FP32 `[rows, dim]`.
    pub fn litetree_layernorm_f32(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut args: [*mut c_void; 4] = [
            &mut x as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.litetree_layernorm_f32
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Fused LiteTree plain LayerNorm (`[rows, 512]`) + exact FP32 `hp @ mix^T` (`[rows, 544]`).
    #[allow(clippy::too_many_arguments)]
    pub fn litetree_ln_mix_f32(
        &self,
        stream: &Stream,
        mut hraw: CuDevicePtr,
        mut mix: CuDevicePtr,
        mut hp_out: CuDevicePtr,
        mut mhm_out: CuDevicePtr,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut args: [*mut c_void; 5] = [
            &mut hraw as *mut _ as *mut c_void,
            &mut mix as *mut _ as *mut c_void,
            &mut hp_out as *mut _ as *mut c_void,
            &mut mhm_out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.litetree_ln_mix_f32
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Exact LiteTree candidate scorer (`D=31, K=20, NS=21`) over compact unique-ID tables.
    #[allow(clippy::too_many_arguments)]
    pub fn litetree_score_f32(
        &self,
        stream: &Stream,
        mut ids: CuDevicePtr,
        mut uids: CuDevicePtr,
        mut lp: CuDevicePtr,
        mut none0: CuDevicePtr,
        mut mhm: CuDevicePtr,
        mut hp: CuDevicePtr,
        mut w1_t: CuDevicePtr,
        mut b1: CuDevicePtr,
        mut w2: CuDevicePtr,
        mut b2: CuDevicePtr,
        mut q_w: CuDevicePtr,
        mut g: CuDevicePtr,
        mut gh: CuDevicePtr,
        mut log_a: CuDevicePtr,
        mut tlat: CuDevicePtr,
        mut eqw: CuDevicePtr,
        mut bn: CuDevicePtr,
        mut unary_u: CuDevicePtr,
        mut parent_u: CuDevicePtr,
        mut child_u: CuDevicePtr,
        mut out_scores: CuDevicePtr,
        mut root_id: i32,
        mut u_root: i32,
    ) -> Result<()> {
        let mut args: [*mut c_void; 23] = [
            &mut ids as *mut _ as *mut c_void,
            &mut uids as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
            &mut none0 as *mut _ as *mut c_void,
            &mut mhm as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut w1_t as *mut _ as *mut c_void,
            &mut b1 as *mut _ as *mut c_void,
            &mut w2 as *mut _ as *mut c_void,
            &mut b2 as *mut _ as *mut c_void,
            &mut q_w as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
            &mut gh as *mut _ as *mut c_void,
            &mut log_a as *mut _ as *mut c_void,
            &mut tlat as *mut _ as *mut c_void,
            &mut eqw as *mut _ as *mut c_void,
            &mut bn as *mut _ as *mut c_void,
            &mut unary_u as *mut _ as *mut c_void,
            &mut parent_u as *mut _ as *mut c_void,
            &mut child_u as *mut _ as *mut c_void,
            &mut out_scores as *mut _ as *mut c_void,
            &mut root_id as *mut _ as *mut c_void,
            &mut u_root as *mut _ as *mut c_void,
        ];
        unsafe {
            self.litetree_score_f32
                .launch((31, 21, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_strided_f32(
        &self,
        stream: &Stream,
        mut dst: CuDevicePtr,
        mut src: CuDevicePtr,
        rows: usize,
        cols: usize,
        dst_stride: usize,
        dst_row_off: usize,
        dst_col_off: usize,
    ) -> Result<()> {
        let tot = rows * cols;
        if tot == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut ds_i = dst_stride as i32;
        let mut ro_i = dst_row_off as i32;
        let mut co_i = dst_col_off as i32;
        let mut args: [*mut c_void; 7] = [
            &mut dst as *mut _ as *mut c_void,
            &mut src as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut ds_i as *mut _ as *mut c_void,
            &mut ro_i as *mut _ as *mut c_void,
            &mut co_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.add_strided_f32
                .launch((tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_strided_bf16_f32(
        &self,
        stream: &Stream,
        mut dst: CuDevicePtr,
        mut src: CuDevicePtr,
        rows: usize,
        cols: usize,
        dst_stride: usize,
        dst_row_off: usize,
        dst_col_off: usize,
    ) -> Result<()> {
        let tot = rows * cols;
        if tot == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut ds_i = dst_stride as i32;
        let mut ro_i = dst_row_off as i32;
        let mut co_i = dst_col_off as i32;
        let mut args: [*mut c_void; 7] = [
            &mut dst as *mut _ as *mut c_void,
            &mut src as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut ds_i as *mut _ as *mut c_void,
            &mut ro_i as *mut _ as *mut c_void,
            &mut co_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.add_strided_bf16_f32
                .launch((tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Select top-`k_tiles` (`<= 128`) 64-key tiles per `(full_layer, kv_head)` sorted ascending
    /// and reset `tile_max` to `-1e30f` for the next verify pass.
    #[allow(clippy::too_many_arguments)]
    pub fn select_sparse_tiles(
        &self,
        stream: &Stream,
        mut tile_max: CuDevicePtr,
        mut sparse_tiles: CuDevicePtr,
        num_full: usize,
        nh_kv: usize,
        max_tiles: usize,
        k_tiles: usize,
        n_valid_tiles: usize,
        sparse_local_win: usize,
        mut ctrl_ptr: CuDevicePtr,
        is_tiered: bool,
    ) -> Result<()> {
        if num_full == 0 || nh_kv == 0 || max_tiles == 0 || k_tiles == 0 {
            return Ok(());
        }
        let mut nf_i = num_full as i32;
        let mut nkv_i = nh_kv as i32;
        let mut mt_i = max_tiles as i32;
        let mut kt_i = k_tiles as i32;
        let mut nv_i = n_valid_tiles as i32;
        let mut slw_i = sparse_local_win as i32;
        let mut tr_i: i32 = if is_tiered { 1 } else { 0 };
        let mut args: [*mut c_void; 10] = [
            &mut tile_max as *mut _ as *mut c_void,
            &mut sparse_tiles as *mut _ as *mut c_void,
            &mut nf_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut mt_i as *mut _ as *mut c_void,
            &mut kt_i as *mut _ as *mut c_void,
            &mut nv_i as *mut _ as *mut c_void,
            &mut slw_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
            &mut tr_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.select_sparse_tiles.launch(
                (num_full as u32, nh_kv as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn litetree_mask_tail(
        &self,
        stream: &Stream,
        mut ids: CuDevicePtr,
        mut lp: CuDevicePtr,
        mut none0: CuDevicePtr,
        mut h_norm: CuDevicePtr,
        total_rows: usize,
        live_rows: usize,
        dim: usize,
        mut mask_id: i32,
        zero_h_ge16: bool,
    ) -> Result<()> {
        if total_rows == 0 {
            return Ok(());
        }
        let mut tr_i = total_rows as i32;
        let mut lr_i = live_rows as i32;
        let mut d_i = dim as i32;
        let mut z16_i: i32 = if zero_h_ge16 { 1 } else { 0 };
        let mut args: [*mut c_void; 9] = [
            &mut ids as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
            &mut none0 as *mut _ as *mut c_void,
            &mut h_norm as *mut _ as *mut c_void,
            &mut tr_i as *mut _ as *mut c_void,
            &mut lr_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut mask_id as *mut _ as *mut c_void,
            &mut z16_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.litetree_mask_tail
                .launch((total_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn litetree_layernorm_affine_f32(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut b: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut args: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.litetree_layernorm_affine_f32
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Exact One-Pass LiteTree scorer (`head.py::OnePassScorer`, `D=31, K=20, NS=21, R=256`).
    #[allow(clippy::too_many_arguments)]
    pub fn litetree_onepass_score_f32(
        &self,
        stream: &Stream,
        mut ids: CuDevicePtr,
        mut uids: CuDevicePtr,
        mut lp: CuDevicePtr,
        mut none_lp: CuDevicePtr,
        mut hm: CuDevicePtr,
        mut proj_h: CuDevicePtr,
        mut m_proj_h: CuDevicePtr,
        mut w1_t: CuDevicePtr,
        mut b1: CuDevicePtr,
        mut w2: CuDevicePtr,
        mut b2: CuDevicePtr,
        mut cross_w: CuDevicePtr,
        mut g: CuDevicePtr,
        mut gh: CuDevicePtr,
        mut log_a: CuDevicePtr,
        mut tlat: CuDevicePtr,
        mut eqw: CuDevicePtr,
        mut bn: CuDevicePtr,
        mut unary_u: CuDevicePtr,
        mut parent_u: CuDevicePtr,
        mut child_u: CuDevicePtr,
        mut out_scores: CuDevicePtr,
        hid: usize,
        mut root_id: i32,
        mut u_root: i32,
        mut mask_id: i32,
    ) -> Result<()> {
        let mut hid_i = hid as i32;
        let mut args: [*mut c_void; 26] = [
            &mut ids as *mut _ as *mut c_void,
            &mut uids as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
            &mut none_lp as *mut _ as *mut c_void,
            &mut hm as *mut _ as *mut c_void,
            &mut proj_h as *mut _ as *mut c_void,
            &mut m_proj_h as *mut _ as *mut c_void,
            &mut w1_t as *mut _ as *mut c_void,
            &mut b1 as *mut _ as *mut c_void,
            &mut w2 as *mut _ as *mut c_void,
            &mut b2 as *mut _ as *mut c_void,
            &mut cross_w as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
            &mut gh as *mut _ as *mut c_void,
            &mut log_a as *mut _ as *mut c_void,
            &mut tlat as *mut _ as *mut c_void,
            &mut eqw as *mut _ as *mut c_void,
            &mut bn as *mut _ as *mut c_void,
            &mut unary_u as *mut _ as *mut c_void,
            &mut parent_u as *mut _ as *mut c_void,
            &mut child_u as *mut _ as *mut c_void,
            &mut out_scores as *mut _ as *mut c_void,
            &mut hid_i as *mut _ as *mut c_void,
            &mut root_id as *mut _ as *mut c_void,
            &mut u_root as *mut _ as *mut c_void,
            &mut mask_id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.litetree_onepass_score_f32
                .launch((31, 21, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    /// SoloSpec MoE Block-Shared & optional VRAM-Only Lossy Draft Router (`arXiv:2612.23239` App A.3 Eq. 9).
    #[allow(clippy::too_many_arguments)]
    pub fn block_shared_route(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        logits_stride: usize,
        mut layer_map: CuDevicePtr,
        mut out_picks: CuDevicePtr,
        mut out_mapped: CuDevicePtr,
        mut out_wts: CuDevicePtr,
        mut out_uids: CuDevicePtr,
        mut out_ucount: CuDevicePtr,
        mut out_members: CuDevicePtr,
        mut out_sh_gate: CuDevicePtr,
        rows: usize,
        num_experts: usize,
        top_k: usize,
        draft_k: usize,
        vram_slots: usize,
        vram_only: bool,
        mut eta: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut ls_i = logits_stride as i32;
        let mut r_i = rows as i32;
        let mut e_i = num_experts as i32;
        let mut tk_i = top_k as i32;
        let mut dk_i = draft_k as i32;
        let mut vs_i = vram_slots as i32;
        let mut vo_i: i32 = if vram_only { 1 } else { 0 };
        let mut args: [*mut c_void; 17] = [
            &mut logits as *mut _ as *mut c_void,
            &mut ls_i as *mut _ as *mut c_void,
            &mut layer_map as *mut _ as *mut c_void,
            &mut out_picks as *mut _ as *mut c_void,
            &mut out_mapped as *mut _ as *mut c_void,
            &mut out_wts as *mut _ as *mut c_void,
            &mut out_uids as *mut _ as *mut c_void,
            &mut out_ucount as *mut _ as *mut c_void,
            &mut out_members as *mut _ as *mut c_void,
            &mut out_sh_gate as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut e_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut dk_i as *mut _ as *mut c_void,
            &mut vs_i as *mut _ as *mut c_void,
            &mut vo_i as *mut _ as *mut c_void,
            &mut eta as *mut _ as *mut c_void,
        ];
        unsafe {
            self.block_shared_route
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_batched(
        &self,
        stream: &Stream,
        mut qkv_raw: CuDevicePtr,
        mut w_bf16: CuDevicePtr,
        mut conv_states: CuDevicePtr,
        mut out_qkv: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        batch: usize,
        channels: usize,
        in_stride: usize,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut c_i = channels as i32;
        let mut is_i = in_stride as i32;
        let mut args: [*mut c_void; 8] = [
            &mut qkv_raw as *mut _ as *mut c_void,
            &mut w_bf16 as *mut _ as *mut c_void,
            &mut conv_states as *mut _ as *mut c_void,
            &mut out_qkv as *mut _ as *mut c_void,
            &mut slot_map as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut is_i as *mut _ as *mut c_void,
        ];
        let gx = ((channels + 255) / 256) as u32;
        unsafe {
            self.conv1d_silu_batched
                .launch((gx, batch as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_batched(
        &self,
        stream: &Stream,
        mut qkv_conv: CuDevicePtr,
        mut a_f32: CuDevicePtr,
        mut b_f32: CuDevicePtr,
        mut a_log: CuDevicePtr,
        mut dt_bias: CuDevicePtr,
        mut s_all: CuDevicePtr,
        mut out_f32: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        batch: usize,
        nh_k: usize,
        nh_v: usize,
        ab_stride: usize,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        assert!(nh_v % nh_k == 0);
        let mut b_i = batch as i32;
        let mut nk_i = nh_k as i32;
        let mut nv_i = nh_v as i32;
        let mut abs_i = ab_stride as i32;
        let mut args: [*mut c_void; 12] = [
            &mut qkv_conv as *mut _ as *mut c_void,
            &mut a_f32 as *mut _ as *mut c_void,
            &mut b_f32 as *mut _ as *mut c_void,
            &mut a_log as *mut _ as *mut c_void,
            &mut dt_bias as *mut _ as *mut c_void,
            &mut s_all as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
            &mut slot_map as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut nk_i as *mut _ as *mut c_void,
            &mut nv_i as *mut _ as *mut c_void,
            &mut abs_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gdn_step_batched
                .launch((nh_v as u32, 4, batch as u32), (32, 4, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_rope_kv_batched(
        &self,
        stream: &Stream,
        mut qg_raw: CuDevicePtr,
        mut k_raw: CuDevicePtr,
        mut v_raw: CuDevicePtr,
        mut q_norm_w: CuDevicePtr,
        mut k_norm_w: CuDevicePtr,
        mut q_out: CuDevicePtr,
        mut branch_k: CuDevicePtr,
        mut branch_v: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        mut row_rope_pos: CuDevicePtr,
        mut row_suffix_idx: CuDevicePtr,
        batch: usize,
        nh_q: usize,
        nh_kv: usize,
        rotary_dim: usize,
        suffix_cap: usize,
        mut rope_theta: f32,
        mut eps: f32,
        qg_stride: usize,
        kv_stride: usize,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut rd_i = rotary_dim as i32;
        let mut sc_i = suffix_cap as i32;
        let mut qgs_i = qg_stride as i32;
        let mut kvs_i = kv_stride as i32;
        let mut args: [*mut c_void; 20] = [
            &mut qg_raw as *mut _ as *mut c_void,
            &mut k_raw as *mut _ as *mut c_void,
            &mut v_raw as *mut _ as *mut c_void,
            &mut q_norm_w as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut branch_k as *mut _ as *mut c_void,
            &mut branch_v as *mut _ as *mut c_void,
            &mut slot_map as *mut _ as *mut c_void,
            &mut row_rope_pos as *mut _ as *mut c_void,
            &mut row_suffix_idx as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut rd_i as *mut _ as *mut c_void,
            &mut sc_i as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut qgs_i as *mut _ as *mut c_void,
            &mut kvs_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qkv_prep_rope_kv_batched.launch(
                (batch as u32, (nh_q + nh_kv) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// FP16 variant of `qkv_prep_rope_kv_batched` for Flash-Next (`qwen4_exp`), matching
    /// `qkv_prep_rope_kv_f16` bit-for-bit across both dense (`< 2051`) and sparse (`>= 2051`) positions.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_rope_kv_batched_f16(
        &self,
        stream: &Stream,
        mut qg_raw: CuDevicePtr,
        mut k_raw: CuDevicePtr,
        mut v_raw: CuDevicePtr,
        mut q_norm_w: CuDevicePtr,
        mut k_norm_w: CuDevicePtr,
        mut q_out: CuDevicePtr,
        mut branch_k: CuDevicePtr,
        mut branch_v: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        mut row_rope_pos: CuDevicePtr,
        mut row_suffix_idx: CuDevicePtr,
        batch: usize,
        nh_q: usize,
        nh_kv: usize,
        rotary_dim: usize,
        suffix_cap: usize,
        mut rope_theta: f32,
        mut eps: f32,
        qg_stride: usize,
        kv_stride: usize,
        prefix_len: usize,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut rd_i = rotary_dim as i32;
        let mut sc_i = suffix_cap as i32;
        let mut qgs_i = qg_stride as i32;
        let mut kvs_i = kv_stride as i32;
        let mut pl_i = prefix_len as i32;
        let mut args: [*mut c_void; 21] = [
            &mut qg_raw as *mut _ as *mut c_void,
            &mut k_raw as *mut _ as *mut c_void,
            &mut v_raw as *mut _ as *mut c_void,
            &mut q_norm_w as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut branch_k as *mut _ as *mut c_void,
            &mut branch_v as *mut _ as *mut c_void,
            &mut slot_map as *mut _ as *mut c_void,
            &mut row_rope_pos as *mut _ as *mut c_void,
            &mut row_suffix_idx as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut rd_i as *mut _ as *mut c_void,
            &mut sc_i as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut qgs_i as *mut _ as *mut c_void,
            &mut kvs_i as *mut _ as *mut c_void,
            &mut pl_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qkv_prep_rope_kv_batched_f16.launch(
                (batch as u32, (nh_q + nh_kv) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_split_part_shared_prefix(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        batch: usize,
        nh_q: usize,
        nh_kv: usize,
        splits: usize,
        kv_start: usize,
        prefix_len: usize,
        max_seq: usize,
        mut scale: f32,
        split_offset: usize,
        total_splits: usize,
    ) -> Result<()> {
        if batch == 0 || splits == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut sp_i = splits as i32;
        let mut ks_i = kv_start as i32;
        let mut pl_i = prefix_len as i32;
        let mut ms_i = max_seq as i32;
        let mut so_i = split_offset as i32;
        let mut ts_i = total_splits as i32;
        let mut args: [*mut c_void; 16] = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut sp_i as *mut _ as *mut c_void,
            &mut ks_i as *mut _ as *mut c_void,
            &mut pl_i as *mut _ as *mut c_void,
            &mut ms_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut so_i as *mut _ as *mut c_void,
            &mut ts_i as *mut _ as *mut c_void,
        ];
        let q_groups = ((nh_q + 7) / 8) as u32;
        let r_tiles = ((batch + 3) / 4) as u32;
        unsafe {
            self.gqa_split_part_shared_prefix.launch(
                (splits as u32, q_groups, r_tiles),
                (32, 8, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_suffix_part_batched(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut branch_k: CuDevicePtr,
        mut branch_v: CuDevicePtr,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        mut row_suffix_len: CuDevicePtr,
        batch: usize,
        nh_q: usize,
        nh_kv: usize,
        suffix_cap: usize,
        splits: usize,
        mut scale: f32,
        split_offset: usize,
        total_splits: usize,
    ) -> Result<()> {
        if batch == 0 || splits == 0 {
            return Ok(());
        }
        let mut b_i = batch as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut sc_i = suffix_cap as i32;
        let mut sp_i = splits as i32;
        let mut so_i = split_offset as i32;
        let mut ts_i = total_splits as i32;
        let mut args: [*mut c_void; 16] = [
            &mut q as *mut _ as *mut c_void,
            &mut branch_k as *mut _ as *mut c_void,
            &mut branch_v as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut slot_map as *mut _ as *mut c_void,
            &mut row_suffix_len as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut sc_i as *mut _ as *mut c_void,
            &mut sp_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut so_i as *mut _ as *mut c_void,
            &mut ts_i as *mut _ as *mut c_void,
        ];
        let q_groups = ((nh_q + 7) / 8) as u32;
        unsafe {
            self.gqa_suffix_part_batched.launch(
                (splits as u32, q_groups, batch as u32),
                (32, 8, 1),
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
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*s >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    #[test]
    fn gpu_qwen35_rmsnorm_and_gated_norm_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let mut seed = 12345u64;

        // 1. Zero-centered RMSNorm (1.0 + w)
        let rows = 3usize;
        let dim = 2048usize;
        let x_f32: Vec<f32> = (0..rows * dim).map(|_| lcg(&mut seed)).collect();
        let w_bf16: Vec<u16> = (0..dim).map(|_| f32_to_bf16(lcg(&mut seed) * 0.3)).collect();
        let d_x = ctx.alloc_device(x_f32.len() * 4).unwrap();
        let d_w = ctx.alloc_device(w_bf16.len() * 2).unwrap();
        let d_out = ctx.alloc_device(rows * dim * 2).unwrap();
        unsafe {
            stream.htod_async(d_x.ptr(), x_f32.as_ptr() as *const u8, x_f32.len() * 4).unwrap();
            stream.htod_async(d_w.ptr(), w_bf16.as_ptr() as *const u8, w_bf16.len() * 2).unwrap();
        }
        ops.rmsnorm(&stream, d_x.ptr(), d_w.ptr(), d_out.ptr(), rows, dim, 1e-6, true).unwrap();
        let mut gpu_bf16 = vec![0u16; rows * dim];
        unsafe {
            stream.dtoh_async(gpu_bf16.as_mut_ptr() as *mut u8, d_out.ptr(), gpu_bf16.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_f32: Vec<f32> = gpu_bf16.iter().map(|&b| bf16_to_f32(b)).collect();

        let mut ref_f32 = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let ms: f64 = x_f32[r * dim..(r + 1) * dim].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / dim as f64;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for i in 0..dim {
                let y = (x_f32[r * dim + i] as f64) * inv * (1.0 + bf16_to_f32(w_bf16[i]) as f64);
                ref_f32[r * dim + i] = bf16_to_f32(f32_to_bf16(y as f32));
            }
        }
        let cos = cos_sim(&gpu_f32, &ref_f32);
        assert!(cos > 0.999999, "zero-centered rmsnorm cos={cos}");

        // 2. RMSNormGated (NO +1.0! Use weights around 0.25 so +1.0 bug would catastrophically fail)
        let heads = 64usize;
        let o_f32: Vec<f32> = (0..heads * 128).map(|_| lcg(&mut seed)).collect();
        let z_bf16: Vec<u16> = (0..heads * 128).map(|_| f32_to_bf16(lcg(&mut seed) * 2.0)).collect();
        let wg_bf16: Vec<u16> = (0..128).map(|_| f32_to_bf16(0.25 + lcg(&mut seed) * 0.1)).collect();
        let d_o = ctx.alloc_device(o_f32.len() * 4).unwrap();
        let d_z = ctx.alloc_device(z_bf16.len() * 2).unwrap();
        let d_wg = ctx.alloc_device(wg_bf16.len() * 2).unwrap();
        let d_og = ctx.alloc_device(heads * 128 * 2).unwrap();
        unsafe {
            stream.htod_async(d_o.ptr(), o_f32.as_ptr() as *const u8, o_f32.len() * 4).unwrap();
            stream.htod_async(d_z.ptr(), z_bf16.as_ptr() as *const u8, z_bf16.len() * 2).unwrap();
            stream.htod_async(d_wg.ptr(), wg_bf16.as_ptr() as *const u8, wg_bf16.len() * 2).unwrap();
        }
        ops.rmsnorm_gated(&stream, d_o.ptr(), d_z.ptr(), d_wg.ptr(), d_og.ptr(), heads, 1e-6).unwrap();
        let mut gpu_g_bf16 = vec![0u16; heads * 128];
        unsafe {
            stream.dtoh_async(gpu_g_bf16.as_mut_ptr() as *mut u8, d_og.ptr(), gpu_g_bf16.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_g: Vec<f32> = gpu_g_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        let mut ref_g = vec![0.0f32; heads * 128];
        for h in 0..heads {
            let ms: f64 = o_f32[h * 128..(h + 1) * 128].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 128.0;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for d in 0..128 {
                let n = bf16_to_f32(f32_to_bf16(((o_f32[h * 128 + d] as f64) * inv) as f32)) as f64;
                let zv = bf16_to_f32(z_bf16[h * 128 + d]) as f64;
                let silu = zv / (1.0 + (-zv).exp());
                let y = n * (bf16_to_f32(wg_bf16[d]) as f64) * silu;
                ref_g[h * 128 + d] = bf16_to_f32(f32_to_bf16(y as f32));
            }
        }
        let cos_g = cos_sim(&gpu_g, &ref_g);
        assert!(cos_g > 0.999995, "rmsnorm_gated cos={cos_g}");
        println!("[RTX 3090 Qwen3.5 Norms] zero-centered cos={cos:.8} gated(no+1) cos={cos_g:.8}");
    }

    #[test]
    fn gpu_qwen35_conv1d_and_gdn_prefill_verify_commit_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let mut seed = 777u64;

        // Test BOTH 35B (nh_k=16, nh_v=32) and 122B/397B (nh_k=16, nh_v=64)
        for (nh_k, nh_v) in [(16usize, 32usize), (16usize, 64usize)] {
            let key_dim = nh_k * 128;
            let val_dim = nh_v * 128;
            let c_dim = 2 * key_dim + val_dim;
            let t_prefill = 5usize;
            let t_verify = 6usize;
            let t_accept = 3usize;
            let t_total = t_prefill + t_verify;

            let qkv_raw: Vec<u16> = (0..t_total * c_dim).map(|_| f32_to_bf16(lcg(&mut seed) * 0.5)).collect();
            let conv_w: Vec<u16> = (0..c_dim * 4).map(|_| f32_to_bf16(lcg(&mut seed) * 0.4)).collect();
            let a_f32: Vec<f32> = (0..t_total * nh_v).map(|_| lcg(&mut seed) * 0.5).collect();
            let b_f32: Vec<f32> = (0..t_total * nh_v).map(|_| lcg(&mut seed) * 1.5).collect();
            let a_log: Vec<f32> = (0..nh_v).map(|_| lcg(&mut seed) * 0.5 - 1.0).collect();
            let dt_bias: Vec<f32> = (0..nh_v).map(|_| lcg(&mut seed) * 0.2).collect();

            // Clean-room CPU FP64 oracle for all t_total steps
            let mut conv_st_ref = vec![0.0f64; 3 * c_dim];
            let mut qkv_conv_ref = vec![0.0f32; t_total * c_dim];
            for t in 0..t_total {
                for c in 0..c_dim {
                    let x = bf16_to_f32(qkv_raw[t * c_dim + c]) as f64;
                    let acc = (bf16_to_f32(conv_w[c * 4]) as f64) * conv_st_ref[c]
                        + (bf16_to_f32(conv_w[c * 4 + 1]) as f64) * conv_st_ref[c_dim + c]
                        + (bf16_to_f32(conv_w[c * 4 + 2]) as f64) * conv_st_ref[2 * c_dim + c]
                        + (bf16_to_f32(conv_w[c * 4 + 3]) as f64) * x;
                    let silu = acc / (1.0 + (-acc).exp());
                    qkv_conv_ref[t * c_dim + c] = bf16_to_f32(f32_to_bf16(silu as f32));
                    conv_st_ref[c] = conv_st_ref[c_dim + c];
                    conv_st_ref[c_dim + c] = conv_st_ref[2 * c_dim + c];
                    conv_st_ref[2 * c_dim + c] = x;
                }
            }

            let mut s_ref = vec![0.0f64; nh_v * 128 * 128];
            let mut s_ref_after_accept = vec![0.0f64; nh_v * 128 * 128];
            let mut out_ref = vec![0.0f32; t_total * val_dim];
            let groups = nh_v / nh_k;
            for t in 0..t_total {
                for hv in 0..nh_v {
                    let hk = hv / groups;
                    let mut q = [0.0f64; 128];
                    let mut k = [0.0f64; 128];
                    let mut v = [0.0f64; 128];
                    let mut q2 = 0.0f64;
                    let mut k2 = 0.0f64;
                    for i in 0..128 {
                        q[i] = qkv_conv_ref[t * c_dim + hk * 128 + i] as f64;
                        k[i] = qkv_conv_ref[t * c_dim + key_dim + hk * 128 + i] as f64;
                        v[i] = qkv_conv_ref[t * c_dim + 2 * key_dim + hv * 128 + i] as f64;
                        q2 += q[i] * q[i];
                        k2 += k[i] * k[i];
                    }
                    let q_inv = (1.0 / (q2 + 1e-6).sqrt()) / (128.0f64).sqrt();
                    let k_inv = 1.0 / (k2 + 1e-6).sqrt();
                    for i in 0..128 {
                        q[i] *= q_inv;
                        k[i] *= k_inv;
                    }
                    let ap = (a_f32[t * nh_v + hv] as f64) + (dt_bias[hv] as f64);
                    let sp = if ap > 20.0 { ap } else { (1.0 + ap.exp()).ln() };
                    let decay = (-(a_log[hv] as f64).exp() * sp).exp();
                    let beta = 1.0 / (1.0 + (-(b_f32[t * nh_v + hv] as f64)).exp());

                    let base = hv * 128 * 128;
                    for j in 0..128 * 128 {
                        s_ref[base + j] *= decay;
                    }
                    let mut kv_mem = [0.0f64; 128];
                    for ki in 0..128 {
                        for vi in 0..128 {
                            kv_mem[vi] += s_ref[base + ki * 128 + vi] * k[ki];
                        }
                    }
                    let mut delta = [0.0f64; 128];
                    for vi in 0..128 {
                        delta[vi] = (v[vi] - kv_mem[vi]) * beta;
                    }
                    for ki in 0..128 {
                        for vi in 0..128 {
                            s_ref[base + ki * 128 + vi] += k[ki] * delta[vi];
                        }
                    }
                    for vi in 0..128 {
                        let mut o = 0.0f64;
                        for ki in 0..128 {
                            o += s_ref[base + ki * 128 + vi] * q[ki];
                        }
                        out_ref[t * val_dim + hv * 128 + vi] = o as f32;
                    }
                }
                if t == t_prefill + t_accept - 1 {
                    s_ref_after_accept.copy_from_slice(&s_ref);
                }
            }

            // Upload to GPU and run: (A) prefill t_prefill, (B) read-only verify t_verify, (C) commit t_accept!
            let d_raw = ctx.alloc_device(qkv_raw.len() * 2).unwrap();
            let d_cw = ctx.alloc_device(conv_w.len() * 2).unwrap();
            let d_cst = ctx.alloc_device(3 * c_dim * 2).unwrap();
            let d_conv_out = ctx.alloc_device(t_total * c_dim * 2).unwrap();
            let d_a = ctx.alloc_device(a_f32.len() * 4).unwrap();
            let d_b = ctx.alloc_device(b_f32.len() * 4).unwrap();
            let d_alog = ctx.alloc_device(a_log.len() * 4).unwrap();
            let d_dtb = ctx.alloc_device(dt_bias.len() * 4).unwrap();
            let d_s = ctx.alloc_device(nh_v * 128 * 128 * 4).unwrap();
            let d_out = ctx.alloc_device(t_total * val_dim * 4).unwrap();
            unsafe {
                stream.htod_async(d_raw.ptr(), qkv_raw.as_ptr() as *const u8, qkv_raw.len() * 2).unwrap();
                stream.htod_async(d_cw.ptr(), conv_w.as_ptr() as *const u8, conv_w.len() * 2).unwrap();
                stream.htod_async(d_a.ptr(), a_f32.as_ptr() as *const u8, a_f32.len() * 4).unwrap();
                stream.htod_async(d_b.ptr(), b_f32.as_ptr() as *const u8, b_f32.len() * 4).unwrap();
                stream.htod_async(d_alog.ptr(), a_log.as_ptr() as *const u8, a_log.len() * 4).unwrap();
                stream.htod_async(d_dtb.ptr(), dt_bias.as_ptr() as *const u8, dt_bias.len() * 4).unwrap();
            }
            stream.memset_d32_async(d_cst.ptr(), 0, (3 * c_dim * 2) / 4).unwrap();
            stream.memset_d32_async(d_s.ptr(), 0, nh_v * 128 * 128).unwrap();

            // (A) Prefill t_prefill tokens (mutates conv_state & S in place)
            ops.conv1d_silu(&stream, d_raw.ptr(), d_cw.ptr(), d_cst.ptr(), d_conv_out.ptr(), t_prefill, c_dim, true)
                .unwrap();
            ops.gdn_step(
                &stream,
                d_conv_out.ptr(),
                d_a.ptr(),
                d_b.ptr(),
                d_alog.ptr(),
                d_dtb.ptr(),
                d_s.ptr(),
                d_s.ptr(),
                d_out.ptr(),
                t_prefill,
                nh_k,
                nh_v,
            )
            .unwrap();

            // (B) Speculative verify t_verify tokens (READ-ONLY: update_state=false, s_out=0!)
            let raw_ver_ptr = d_raw.at(t_prefill * c_dim * 2);
            let conv_ver_ptr = d_conv_out.at(t_prefill * c_dim * 2);
            let a_ver_ptr = d_a.at(t_prefill * nh_v * 4);
            let b_ver_ptr = d_b.at(t_prefill * nh_v * 4);
            let out_ver_ptr = d_out.at(t_prefill * val_dim * 4);
            ops.conv1d_silu(&stream, raw_ver_ptr, d_cw.ptr(), d_cst.ptr(), conv_ver_ptr, t_verify, c_dim, false)
                .unwrap();
            ops.gdn_step(
                &stream,
                conv_ver_ptr,
                a_ver_ptr,
                b_ver_ptr,
                d_alog.ptr(),
                d_dtb.ptr(),
                d_s.ptr(),
                0, // read-only verify!
                out_ver_ptr,
                t_verify,
                nh_k,
                nh_v,
            )
            .unwrap();

            // (C) Commit only first `t_accept` tokens into live conv_state & live S!
            ops.conv1d_commit(&stream, raw_ver_ptr, d_cst.ptr(), t_accept, c_dim).unwrap();
            ops.gdn_step(
                &stream,
                conv_ver_ptr,
                a_ver_ptr,
                b_ver_ptr,
                d_alog.ptr(),
                d_dtb.ptr(),
                d_s.ptr(),
                d_s.ptr(),
                0, // state commit only!
                t_accept,
                nh_k,
                nh_v,
            )
            .unwrap();

            let mut gpu_out = vec![0.0f32; t_total * val_dim];
            let mut gpu_s = vec![0.0f32; nh_v * 128 * 128];
            unsafe {
                stream.dtoh_async(gpu_out.as_mut_ptr() as *mut u8, d_out.ptr(), gpu_out.len() * 4).unwrap();
                stream.dtoh_async(gpu_s.as_mut_ptr() as *mut u8, d_s.ptr(), gpu_s.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();

            let cos_out = cos_sim(&gpu_out, &out_ref);
            let s_ref_f32: Vec<f32> = s_ref_after_accept.iter().map(|&x| x as f32).collect();
            let cos_s = cos_sim(&gpu_s, &s_ref_f32);
            println!("[RTX 3090 Qwen3.5 GDN nh_k={nh_k} nh_v={nh_v}] out_cos={cos_out:.8} commit_state_cos={cos_s:.8}");
            assert!(cos_out > 0.999995, "GDN out cos={cos_out}");
            assert!(cos_s > 0.999995, "GDN commit state cos={cos_s}");
        }
    }

    #[test]
    fn gpu_qwen35_full_attn_rope_gqa_splitkv_and_router_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let mut seed = 9999u64;

        let nh_q = 16usize;
        let nh_kv = 2usize;
        let hd = 256usize;
        let rot = 64usize;
        let theta = 10_000_000.0f32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let seq = 17usize;
        let max_seq = 64usize;

        let qg_raw: Vec<u16> = (0..seq * nh_q * 2 * hd).map(|_| f32_to_bf16(lcg(&mut seed) * 0.5)).collect();
        let k_raw: Vec<u16> = (0..seq * nh_kv * hd).map(|_| f32_to_bf16(lcg(&mut seed) * 0.5)).collect();
        let v_raw: Vec<u16> = (0..seq * nh_kv * hd).map(|_| f32_to_bf16(lcg(&mut seed) * 0.5)).collect();
        let qn_w: Vec<u16> = (0..hd).map(|_| f32_to_bf16(lcg(&mut seed) * 0.3)).collect();
        let kn_w: Vec<u16> = (0..hd).map(|_| f32_to_bf16(lcg(&mut seed) * 0.3)).collect();

        // CPU FP64 oracle for q_norm, k_norm, partial RoPE, causal GQA, and sigmoid gate
        let apply_norm_rope = |src: &[u16], w: &[u16], pos: usize| -> [f64; 256] {
            let mut tmp = [0.0f64; 256];
            let mut sq = 0.0f64;
            for d in 0..256 {
                let x = bf16_to_f32(src[d]) as f64;
                sq += x * x;
            }
            let inv = 1.0 / (sq / 256.0 + 1e-6).sqrt();
            for d in 0..256 {
                let y = (bf16_to_f32(src[d]) as f64) * inv * (1.0 + bf16_to_f32(w[d]) as f64);
                tmp[d] = bf16_to_f32(f32_to_bf16(y as f32)) as f64;
            }
            let mut out = tmp;
            for i in 0..rot / 2 {
                let inv_freq = 1.0 / (theta as f64).powf((2 * i) as f64 / rot as f64);
                let ang = (pos as f64) * inv_freq;
                let (s, c) = ang.sin_cos();
                out[i] = tmp[i] * c - tmp[i + rot / 2] * s;
                out[i + rot / 2] = tmp[i + rot / 2] * c + tmp[i] * s;
            }
            for v in out.iter_mut() {
                *v = bf16_to_f32(f32_to_bf16(*v as f32)) as f64;
            }
            out
        };

        let mut q_ref = vec![[0.0f64; 256]; seq * nh_q];
        let mut k_ref = vec![[0.0f64; 256]; seq * nh_kv];
        let mut v_ref = vec![[0.0f64; 256]; seq * nh_kv];
        for r in 0..seq {
            for h in 0..nh_q {
                q_ref[r * nh_q + h] = apply_norm_rope(&qg_raw[(r * nh_q + h) * 512..(r * nh_q + h) * 512 + 256], &qn_w, r);
            }
            for kh in 0..nh_kv {
                k_ref[r * nh_kv + kh] = apply_norm_rope(&k_raw[(r * nh_kv + kh) * 256..(r * nh_kv + kh + 1) * 256], &kn_w, r);
                for d in 0..256 {
                    v_ref[r * nh_kv + kh][d] = bf16_to_f32(v_raw[(r * nh_kv + kh) * 256 + d]) as f64;
                }
            }
        }
        let mut attn_ref = vec![0.0f32; seq * nh_q * 256];
        let groups = nh_q / nh_kv;
        for r in 0..seq {
            for h in 0..nh_q {
                let kh = h / groups;
                let mut scores = vec![0.0f64; r + 1];
                let mut mx = -1e30f64;
                for t in 0..=r {
                    let mut dot = 0.0f64;
                    for d in 0..256 {
                        dot += q_ref[r * nh_q + h][d] * k_ref[t * nh_kv + kh][d];
                    }
                    scores[t] = dot * (scale as f64);
                    mx = mx.max(scores[t]);
                }
                let mut denom = 0.0f64;
                for t in 0..=r {
                    scores[t] = (scores[t] - mx).exp();
                    denom += scores[t];
                }
                for d in 0..256 {
                    let mut acc = 0.0f64;
                    for t in 0..=r {
                        acc += (scores[t] / denom) * v_ref[t * nh_kv + kh][d];
                    }
                    let gate = bf16_to_f32(qg_raw[(r * nh_q + h) * 512 + 256 + d]) as f64;
                    let sig = 1.0 / (1.0 + (-gate).exp());
                    attn_ref[(r * nh_q + h) * 256 + d] = bf16_to_f32(f32_to_bf16((acc * sig) as f32));
                }
            }
        }

        // Run GPU prep + single-pass GQA + Split-KV (splits=4) GQA
        let d_qg = ctx.alloc_device(qg_raw.len() * 2).unwrap();
        let d_kr = ctx.alloc_device(k_raw.len() * 2).unwrap();
        let d_vr = ctx.alloc_device(v_raw.len() * 2).unwrap();
        let d_qnw = ctx.alloc_device(hd * 2).unwrap();
        let d_knw = ctx.alloc_device(hd * 2).unwrap();
        let d_q = ctx.alloc_device(seq * nh_q * hd * 2).unwrap();
        let d_kc = ctx.alloc_device(max_seq * nh_kv * hd * 2).unwrap();
        let d_vc = ctx.alloc_device(max_seq * nh_kv * hd * 2).unwrap();
        let d_out1 = ctx.alloc_device(seq * nh_q * hd * 2).unwrap();
        let d_out_sp = ctx.alloc_device(seq * nh_q * hd * 2).unwrap();
        let d_out_tc = ctx.alloc_device(seq * nh_q * hd * 2).unwrap();
        let splits = 4usize;
        let d_pm = ctx.alloc_device(seq * nh_q * splits * 4).unwrap();
        let d_pl = ctx.alloc_device(seq * nh_q * splits * 4).unwrap();
        let d_po = ctx.alloc_device(seq * nh_q * splits * hd * 4).unwrap();
        unsafe {
            stream.htod_async(d_qg.ptr(), qg_raw.as_ptr() as *const u8, qg_raw.len() * 2).unwrap();
            stream.htod_async(d_kr.ptr(), k_raw.as_ptr() as *const u8, k_raw.len() * 2).unwrap();
            stream.htod_async(d_vr.ptr(), v_raw.as_ptr() as *const u8, v_raw.len() * 2).unwrap();
            stream.htod_async(d_qnw.ptr(), qn_w.as_ptr() as *const u8, hd * 2).unwrap();
            stream.htod_async(d_knw.ptr(), kn_w.as_ptr() as *const u8, hd * 2).unwrap();
        }
        ops.qkv_prep_rope_kv(
            &stream, d_qg.ptr(), d_kr.ptr(), d_vr.ptr(), d_qnw.ptr(), d_knw.ptr(), d_q.ptr(), d_kc.ptr(), d_vc.ptr(),
            seq, nh_q, nh_kv, rot, 0, max_seq, theta, 1e-6,
        )
        .unwrap();
        ops.gqa_attend_gated(&stream, d_q.ptr(), d_qg.ptr(), d_kc.ptr(), d_vc.ptr(), d_out1.ptr(), seq, nh_q, nh_kv, 0, max_seq, scale)
            .unwrap();
        ops.gqa_attend_split_gated(
            &stream, d_q.ptr(), d_qg.ptr(), d_kc.ptr(), d_vc.ptr(), d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_out_sp.ptr(),
            seq, nh_q, nh_kv, splits, 0, max_seq, scale,
        )
        .unwrap();
        ops.gqa_flash_tc_gated(&stream, d_q.ptr(), d_qg.ptr(), d_kc.ptr(), d_vc.ptr(), d_out_tc.ptr(), seq, nh_q, nh_kv, 0, max_seq, scale)
            .unwrap();

        let mut h_out1 = vec![0u16; seq * nh_q * hd];
        let mut h_out_sp = vec![0u16; seq * nh_q * hd];
        let mut h_out_tc = vec![0u16; seq * nh_q * hd];
        unsafe {
            stream.dtoh_async(h_out1.as_mut_ptr() as *mut u8, d_out1.ptr(), h_out1.len() * 2).unwrap();
            stream.dtoh_async(h_out_sp.as_mut_ptr() as *mut u8, d_out_sp.ptr(), h_out_sp.len() * 2).unwrap();
            stream.dtoh_async(h_out_tc.as_mut_ptr() as *mut u8, d_out_tc.ptr(), h_out_tc.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let f_out1: Vec<f32> = h_out1.iter().map(|&b| bf16_to_f32(b)).collect();
        let f_out_sp: Vec<f32> = h_out_sp.iter().map(|&b| bf16_to_f32(b)).collect();
        let f_out_tc: Vec<f32> = h_out_tc.iter().map(|&b| bf16_to_f32(b)).collect();
        let cos1 = cos_sim(&f_out1, &attn_ref);
        let cos_sp = cos_sim(&f_out_sp, &attn_ref);
        let cos_tc = cos_sim(&f_out_tc, &attn_ref);
        println!("[RTX 3090 Qwen3.5 FullAttn+RoPE+GQA+Gate] single_cos={cos1:.8} split4_cos={cos_sp:.8} flash_tc_cos={cos_tc:.8}");
        assert!(cos1 > 0.99998 && cos_sp > 0.99998 && cos_tc > 0.99995);

        // Softmax Top-K router test for E=256/K=8 AND E=512/K=10!
        for (e_cnt, top_k) in [(256usize, 8usize), (512usize, 10usize)] {
            let rows = 3usize;
            let mut logits: Vec<f32> = (0..rows * e_cnt).map(|_| lcg(&mut seed) * 3.0).collect();
            if e_cnt == 512 {
                logits[e_cnt..2 * e_cnt].fill(1.);
                for (i, x) in logits[2 * e_cnt..].iter_mut().enumerate() {
                    *x = (i % 13) as f32;
                }
            }
            let d_l = ctx.alloc_device(logits.len() * 4).unwrap();
            let d_p = ctx.alloc_device(rows * top_k * 4).unwrap();
            let d_w = ctx.alloc_device(rows * top_k * 4).unwrap();
            unsafe {
                stream.htod_async(d_l.ptr(), logits.as_ptr() as *const u8, logits.len() * 4).unwrap();
            }
            ops.softmax_topk(&stream, d_l.ptr(), d_p.ptr(), d_w.ptr(), rows, e_cnt, top_k).unwrap();
            let mut picks = vec![0i32; rows * top_k];
            let mut wts = vec![0.0f32; rows * top_k];
            unsafe {
                stream.dtoh_async(picks.as_mut_ptr() as *mut u8, d_p.ptr(), picks.len() * 4).unwrap();
                stream.dtoh_async(wts.as_mut_ptr() as *mut u8, d_w.ptr(), wts.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();
            for r in 0..rows {
                let row_l = &logits[r * e_cnt..(r + 1) * e_cnt];
                let mx = row_l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let mut exps: Vec<(usize, f64)> = row_l.iter().enumerate().map(|(i, &v)| (i, ((v as f64) - mx).exp())).collect();
                let sum: f64 = exps.iter().map(|&(_, v)| v).sum();
                for (_, v) in &mut exps {
                    *v /= sum;
                }
                exps.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
                let tk_sum: f64 = exps[..top_k].iter().map(|&(_, v)| v).sum();
                for k in 0..top_k {
                    assert_eq!(picks[r * top_k + k] as usize, exps[k].0, "router E={e_cnt} r={r} k={k} mismatch");
                    let expected_w = (exps[k].1 / tk_sum) as f32;
                    assert!((wts[r * top_k + k] - expected_w).abs() < 1e-5, "weight mismatch");
                }
            }
        }
        println!("[RTX 3090 Qwen3.5 Router] E=256/K=8 & E=512/K=10 exact match!");

        // Shared-only gated residual add test (macro-batch Phase A)
        let sr_rows = 4usize;
        let sr_dim = 512usize;
        let mut x_host: Vec<f32> = (0..sr_rows * sr_dim).map(|_| lcg(&mut seed)).collect();
        let sh_host: Vec<f32> = (0..sr_rows * sr_dim).map(|_| lcg(&mut seed)).collect();
        let gl_host: Vec<f32> = (0..sr_rows).map(|_| lcg(&mut seed) * 2.0).collect();
        let d_xr = ctx.alloc_device(x_host.len() * 4).unwrap();
        let d_sh = ctx.alloc_device(sh_host.len() * 4).unwrap();
        let d_gl = ctx.alloc_device(gl_host.len() * 4).unwrap();
        unsafe {
            stream.htod_async(d_xr.ptr(), x_host.as_ptr() as *const u8, x_host.len() * 4).unwrap();
            stream.htod_async(d_sh.ptr(), sh_host.as_ptr() as *const u8, sh_host.len() * 4).unwrap();
            stream.htod_async(d_gl.ptr(), gl_host.as_ptr() as *const u8, gl_host.len() * 4).unwrap();
        }
        ops.shared_residual_add(&stream, d_xr.ptr(), d_sh.ptr(), d_gl.ptr(), sr_rows, sr_dim).unwrap();
        let mut x_gpu = vec![0.0f32; sr_rows * sr_dim];
        unsafe {
            stream.dtoh_async(x_gpu.as_mut_ptr() as *mut u8, d_xr.ptr(), x_gpu.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        for r in 0..sr_rows {
            let g = 1.0f32 / (1.0f32 + (-gl_host[r]).exp());
            for i in 0..sr_dim {
                x_host[r * sr_dim + i] += g * sh_host[r * sr_dim + i];
                assert!((x_gpu[r * sr_dim + i] - x_host[r * sr_dim + i]).abs() < 1e-5);
            }
        }

        // Residency-biased + DynTopK router parity check
        let e_cnt = 256usize;
        let top_k = 8usize;
        let rb = 0.05f32;
        let strict_k = 2usize;
        let logits_b: Vec<f32> = (0..e_cnt).map(|_| lcg(&mut seed) * 2.5).collect();
        let lmap: Vec<i32> = (0..e_cnt)
            .map(|e| if e % 4 == 0 { (e / 4) as i32 } else if e % 2 == 0 { -2 } else { -1 })
            .collect();
        let d_lb = ctx.alloc_device(e_cnt * 4).unwrap();
        let d_lm = ctx.alloc_device(e_cnt * 4).unwrap();
        let d_pb = ctx.alloc_device(top_k * 4).unwrap();
        let d_wb = ctx.alloc_device(top_k * 4).unwrap();
        unsafe {
            stream.htod_async(d_lb.ptr(), logits_b.as_ptr() as *const u8, e_cnt * 4).unwrap();
            stream.htod_async(d_lm.ptr(), lmap.as_ptr() as *const u8, e_cnt * 4).unwrap();
        }
        // Check biased routing (dyn off)
        ops.softmax_topk_biased(&stream, d_lb.ptr(), d_lm.ptr(), d_pb.ptr(), d_wb.ptr(), 1, e_cnt, top_k, rb, strict_k, 0.0, 4)
            .unwrap();
        let mut pb = vec![0i32; top_k];
        let mut wb = vec![0.0f32; top_k];
        unsafe {
            stream.dtoh_async(pb.as_mut_ptr() as *mut u8, d_pb.ptr(), top_k * 4).unwrap();
            stream.dtoh_async(wb.as_mut_ptr() as *mut u8, d_wb.ptr(), top_k * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let mx = logits_b.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits_b.iter().map(|&v| (v - mx).exp()).collect();
        let psum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= psum;
        }
        let mut used = vec![false; e_cnt];
        let mut exp_idx = Vec::new();
        let mut exp_val = Vec::new();
        for k in 0..top_k {
            let mut bi = 0usize;
            let mut bs = -1.0f32;
            for e in 0..e_cnt {
                if used[e] { continue; }
                let mut sc = probs[e];
                if k >= strict_k {
                    if lmap[e] >= 0 { sc *= 1.0 + rb * 36.0; }
                    else if lmap[e] == -2 { sc *= 1.0 + rb * 16.0; }
                }
                if sc > bs {
                    bs = sc;
                    bi = e;
                }
            }
            used[bi] = true;
            exp_idx.push(bi as i32);
            exp_val.push(probs[bi]);
        }
        let esum: f32 = exp_val.iter().sum();
        for k in 0..top_k {
            assert_eq!(pb[k], exp_idx[k], "biased router pick mismatch at k={k}");
            assert!((wb[k] - exp_val[k] / esum).abs() < 1e-5, "biased router unbiased weight mismatch at k={k}");
        }
        // Check DynTopK cutoff keeps >= min_k and renormalizes kept weights to 1.0
        ops.softmax_topk_biased(&stream, d_lb.ptr(), d_lm.ptr(), d_pb.ptr(), d_wb.ptr(), 1, e_cnt, top_k, rb, strict_k, 0.70, 4)
            .unwrap();
        unsafe {
            stream.dtoh_async(pb.as_mut_ptr() as *mut u8, d_pb.ptr(), top_k * 4).unwrap();
            stream.dtoh_async(wb.as_mut_ptr() as *mut u8, d_wb.ptr(), top_k * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let kept = pb.iter().filter(|&&x| x >= 0).count();
        let wsum: f32 = wb.iter().sum();
        assert!(kept >= 4 && kept <= top_k && (wsum - 1.0).abs() < 1e-5, "dyntopk kept={kept} wsum={wsum}");
        println!("[RTX 3090 Qwen3.5 Biased+DynTopK Router] exact match! kept={kept}/{top_k} wsum={wsum:.6}");
    }

    #[test]
    fn gpu_argmax_exact_248k() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let rows = 8usize;
        let vocab = 248_320usize;
        let mut host_logits = vec![-10.0f32; rows * vocab];
        let expected: [i32; 8] = [0, 17, 255, 4096, 123_456, 248_319, 88_888, 100];
        for r in 0..rows {
            let base = r * vocab;
            for i in 0..vocab {
                host_logits[base + i] = -5.0 + ((i.wrapping_mul(131) ^ r) % 97) as f32 * 0.01;
            }
            host_logits[base + expected[r] as usize] = 42.5;
            // Exact tie at higher index must lose to lower index!
            if (expected[r] as usize) + 5000 < vocab {
                host_logits[base + expected[r] as usize + 5000] = 42.5;
            }
        }
        // Row 7: all -inf -> must return 0
        for i in 0..vocab {
            host_logits[7 * vocab + i] = f32::NEG_INFINITY;
        }
        // A row with no value above negative infinity also keeps the CPU default winner.
        host_logits[6 * vocab..7 * vocab].fill(f32::NEG_INFINITY);
        host_logits[6 * vocab] = f32::NAN;
        let mut exp_final = expected;
        exp_final[6] = 0;
        exp_final[7] = 0;

        let d_logits = ctx.alloc_device(rows * vocab * 4).unwrap();
        let d_pv = ctx.alloc_device(rows * 32 * 4).unwrap();
        let d_pi = ctx.alloc_device(rows * 32 * 4).unwrap();
        let d_out = ctx.alloc_device(rows * 4).unwrap();
        let mut h_out = ctx.alloc_pinned(rows * 4).unwrap();
        unsafe {
            stream
                .htod_async(d_logits.ptr(), host_logits.as_ptr() as *const u8, rows * vocab * 4)
                .unwrap();
        }
        ops.argmax_f32(&stream, d_logits.ptr(), d_pv.ptr(), d_pi.ptr(), d_out.ptr(), rows, vocab)
            .unwrap();
        unsafe {
            stream.dtoh_async(h_out.as_mut_ptr(), d_out.ptr(), rows * 4).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(h_out.as_i32_mut(), &exp_final);
    }

    #[test]
    fn gpu_qwen38_27b_shapes_gdn_and_gqa_parity() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let mut seed = 0x3827_BEEF_CAFE_1234u64;

        // 1. GatedDeltaNet with Qwen3.8-27B exact head counts: nh_k=16, nh_v=48 (groups=3), kd=vd=128
        let (rows, nh_k, nh_v) = (4usize, 16usize, 48usize);
        let c_dim = nh_k * 128 * 2 + nh_v * 128; // 10240
        let qkv_f32: Vec<f32> = (0..rows * c_dim).map(|_| lcg(&mut seed) * 0.25).collect();
        let qkv_bf: Vec<u16> = qkv_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let a_vec: Vec<f32> = (0..rows * nh_v).map(|_| lcg(&mut seed) * 0.4).collect();
        let b_vec: Vec<f32> = (0..rows * nh_v).map(|_| lcg(&mut seed) * 0.4).collect();
        let a_log: Vec<f32> = (0..nh_v).map(|i| -1.5 + (i as f32) * 0.03).collect();
        let dt_bias: Vec<f32> = (0..nh_v).map(|i| 0.1 - (i as f32) * 0.005).collect();

        let d_qkv = ctx.alloc_device(qkv_bf.len() * 2).unwrap();
        let d_a = ctx.alloc_device(a_vec.len() * 4).unwrap();
        let d_b = ctx.alloc_device(b_vec.len() * 4).unwrap();
        let d_alog = ctx.alloc_device(a_log.len() * 4).unwrap();
        let d_dt = ctx.alloc_device(dt_bias.len() * 4).unwrap();
        let d_state_a = ctx.alloc_device(nh_v * 128 * 128 * 4).unwrap();
        let d_state_b = ctx.alloc_device(nh_v * 128 * 128 * 4).unwrap();
        let d_out_batch = ctx.alloc_device(rows * nh_v * 128 * 4).unwrap();
        let d_out_seq = ctx.alloc_device(rows * nh_v * 128 * 4).unwrap();
        stream.memset_d32_async(d_state_a.ptr(), 0, nh_v * 128 * 128).unwrap();
        stream.memset_d32_async(d_state_b.ptr(), 0, nh_v * 128 * 128).unwrap();
        unsafe {
            stream.htod_async(d_qkv.ptr(), qkv_bf.as_ptr() as *const u8, qkv_bf.len() * 2).unwrap();
            stream.htod_async(d_a.ptr(), a_vec.as_ptr() as *const u8, a_vec.len() * 4).unwrap();
            stream.htod_async(d_b.ptr(), b_vec.as_ptr() as *const u8, b_vec.len() * 4).unwrap();
            stream.htod_async(d_alog.ptr(), a_log.as_ptr() as *const u8, a_log.len() * 4).unwrap();
            stream.htod_async(d_dt.ptr(), dt_bias.as_ptr() as *const u8, dt_bias.len() * 4).unwrap();
        }
        // Multi-row vs sequential 1-row recurrence must agree tightly across all 48 V-heads (3 V-heads per K-head)
        ops.gdn_step(
            &stream, d_qkv.ptr(), d_a.ptr(), d_b.ptr(), d_alog.ptr(), d_dt.ptr(),
            d_state_a.ptr(), d_state_a.ptr(), d_out_batch.ptr(), rows, nh_k, nh_v,
        ).unwrap();
        for r in 0..rows {
            ops.gdn_step(
                &stream,
                d_qkv.at(r * c_dim * 2),
                d_a.at(r * nh_v * 4),
                d_b.at(r * nh_v * 4),
                d_alog.ptr(),
                d_dt.ptr(),
                d_state_b.ptr(),
                d_state_b.ptr(),
                d_out_seq.at(r * nh_v * 128 * 4),
                1,
                nh_k,
                nh_v,
            ).unwrap();
        }
        let mut h_batch = vec![0.0f32; rows * nh_v * 128];
        let mut h_seq = vec![0.0f32; rows * nh_v * 128];
        unsafe {
            stream.dtoh_async(h_batch.as_mut_ptr() as *mut u8, d_out_batch.ptr(), h_batch.len() * 4).unwrap();
            stream.dtoh_async(h_seq.as_mut_ptr() as *mut u8, d_out_seq.ptr(), h_seq.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let max_gdn_diff = h_batch
            .iter()
            .zip(h_seq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_gdn_diff < 1e-5, "Qwen3.8-27B GDN (16/48) batch vs seq diff={max_gdn_diff}");

        // 2. Full Gated GQA with Qwen3.8-27B exact head counts: nh_q=24, nh_kv=4 (groups=6), head_dim=256, rotary_dim=64
        let (nh_q, nh_kv, max_seq) = (24usize, 4usize, 32usize);
        let qg_dim = nh_q * 512;
        let kv_dim = nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;
        let qkv_raw: Vec<u16> = (0..rows * qkv_stride)
            .map(|_| f32_to_bf16(lcg(&mut seed) * 0.5))
            .collect();
        let qn_w: Vec<u16> = (0..256).map(|_| f32_to_bf16(0.05)).collect();
        let kn_w: Vec<u16> = (0..256).map(|_| f32_to_bf16(-0.03)).collect();
        let d_qkv_raw = ctx.alloc_device(qkv_raw.len() * 2).unwrap();
        let d_qn = ctx.alloc_device(256 * 2).unwrap();
        let d_kn = ctx.alloc_device(256 * 2).unwrap();
        let d_q_rot = ctx.alloc_device(rows * nh_q * 256 * 2).unwrap();
        let d_kc = ctx.alloc_device(max_seq * nh_kv * 256 * 2).unwrap();
        let d_vc = ctx.alloc_device(max_seq * nh_kv * 256 * 2).unwrap();
        let d_pm = ctx.alloc_device(rows * nh_q * 4 * 4).unwrap();
        let d_pl = ctx.alloc_device(rows * nh_q * 4 * 4).unwrap();
        let d_po = ctx.alloc_device(rows * nh_q * 4 * 256 * 4).unwrap();
        let d_out_s1 = ctx.alloc_device(rows * nh_q * 256 * 2).unwrap();
        let d_out_s4 = ctx.alloc_device(rows * nh_q * 256 * 2).unwrap();
        unsafe {
            stream.htod_async(d_qkv_raw.ptr(), qkv_raw.as_ptr() as *const u8, qkv_raw.len() * 2).unwrap();
            stream.htod_async(d_qn.ptr(), qn_w.as_ptr() as *const u8, 256 * 2).unwrap();
            stream.htod_async(d_kn.ptr(), kn_w.as_ptr() as *const u8, 256 * 2).unwrap();
        }
        ops.qkv_prep_rope_kv_strided(
            &stream, d_qkv_raw.ptr(), d_qkv_raw.at(qg_dim * 2), d_qkv_raw.at((qg_dim + kv_dim) * 2),
            d_qn.ptr(), d_kn.ptr(), d_q_rot.ptr(), d_kc.ptr(), d_vc.ptr(),
            rows, nh_q, nh_kv, 64, 0, max_seq, 10_000_000.0, 1e-6, qkv_stride, qkv_stride,
        ).unwrap();
        let scale = 1.0f32 / (256.0f32).sqrt();
        ops.gqa_attend_split_gated_strided(
            &stream, d_q_rot.ptr(), d_qkv_raw.ptr(), d_kc.ptr(), d_vc.ptr(),
            d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_out_s1.ptr(),
            rows, nh_q, nh_kv, 1, 0, max_seq, scale, qkv_stride,
        ).unwrap();
        ops.gqa_attend_split_gated_strided(
            &stream, d_q_rot.ptr(), d_qkv_raw.ptr(), d_kc.ptr(), d_vc.ptr(),
            d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_out_s4.ptr(),
            rows, nh_q, nh_kv, 4, 0, max_seq, scale, qkv_stride,
        ).unwrap();
        let mut h_s1 = vec![0u16; rows * nh_q * 256];
        let mut h_s4 = vec![0u16; rows * nh_q * 256];
        unsafe {
            stream.dtoh_async(h_s1.as_mut_ptr() as *mut u8, d_out_s1.ptr(), h_s1.len() * 2).unwrap();
            stream.dtoh_async(h_s4.as_mut_ptr() as *mut u8, d_out_s4.ptr(), h_s4.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let max_gqa_diff = h_s1
            .iter()
            .zip(h_s4.iter())
            .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
            .fold(0.0f32, f32::max);
        assert!(max_gqa_diff < 2e-2, "Qwen3.8-27B GQA (24/4) split1 vs split4 diff={max_gqa_diff}");
    }

    #[test]
    fn gpu_qwen35_mrope_3d_interleaved_and_rope_delta_parity() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();

        let (rows, nh_q, nh_kv, max_seq) = (5usize, 4usize, 2usize, 32usize);
        let qg_dim = nh_q * 512;
        let kv_dim = nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;
        let mut seed = 0x55AA_1234_9988_7766u64;
        let qkv_raw: Vec<u16> = (0..rows * qkv_stride)
            .map(|_| f32_to_bf16(lcg(&mut seed) * 0.4))
            .collect();
        let qn_w: Vec<u16> = (0..256).map(|_| f32_to_bf16(0.05)).collect();
        let kn_w: Vec<u16> = (0..256).map(|_| f32_to_bf16(-0.02)).collect();
        // Mix text positions (t==h==w) and 3D image positions (t=4, h=4+ih, w=4+iw)
        let mrope_pos: Vec<i32> = vec![
            0, 0, 0,
            4, 4, 4,
            4, 4, 5,
            4, 5, 4,
            10, 10, 10,
        ];
        let d_qkv = ctx.alloc_device(qkv_raw.len() * 2).unwrap();
        let d_qn = ctx.alloc_device(256 * 2).unwrap();
        let d_kn = ctx.alloc_device(256 * 2).unwrap();
        let d_mpos = ctx.alloc_device(mrope_pos.len() * 4).unwrap();
        let d_q_mr = ctx.alloc_device(rows * nh_q * 256 * 2).unwrap();
        let d_q_1d = ctx.alloc_device(rows * nh_q * 256 * 2).unwrap();
        let d_kc = ctx.alloc_device(max_seq * nh_kv * 256 * 2).unwrap();
        let d_vc = ctx.alloc_device(max_seq * nh_kv * 256 * 2).unwrap();
        unsafe {
            stream.htod_async(d_qkv.ptr(), qkv_raw.as_ptr() as *const u8, qkv_raw.len() * 2).unwrap();
            stream.htod_async(d_qn.ptr(), qn_w.as_ptr() as *const u8, 256 * 2).unwrap();
            stream.htod_async(d_kn.ptr(), kn_w.as_ptr() as *const u8, 256 * 2).unwrap();
            stream.htod_async(d_mpos.ptr(), mrope_pos.as_ptr() as *const u8, mrope_pos.len() * 4).unwrap();
        }
        ops.qkv_prep_mrope_kv_strided(
            &stream, d_qkv.ptr(), d_qkv.at(qg_dim * 2), d_qkv.at((qg_dim + kv_dim) * 2),
            d_qn.ptr(), d_kn.ptr(), d_mpos.ptr(), d_q_mr.ptr(), d_kc.ptr(), d_vc.ptr(),
            rows, nh_q, nh_kv, 64, 0, max_seq, 10_000_000.0, 1e-6, qkv_stride, qkv_stride, 11, 10,
        ).unwrap();
        // Verify row 4 (t=h=w=10 at kv_slot=4) matches 1D RoPE with pos0=4, rope_delta=+6 bit-exact!
        ops.qkv_prep_rope_kv_strided_ctrl_delta(
            &stream, d_qkv.at(4 * qkv_stride * 2), d_qkv.at((4 * qkv_stride + qg_dim) * 2),
            d_qkv.at((4 * qkv_stride + qg_dim + kv_dim) * 2),
            d_qn.ptr(), d_kn.ptr(), d_q_1d.ptr(), d_kc.ptr(), d_vc.ptr(),
            1, nh_q, nh_kv, 64, 4, max_seq, 10_000_000.0, 1e-6, qkv_stride, qkv_stride, 0, 6,
        ).unwrap();
        let mut h_mr = vec![0u16; rows * nh_q * 256];
        let mut h_1d = vec![0u16; nh_q * 256];
        unsafe {
            stream.dtoh_async(h_mr.as_mut_ptr() as *mut u8, d_q_mr.ptr(), h_mr.len() * 2).unwrap();
            stream.dtoh_async(h_1d.as_mut_ptr() as *mut u8, d_q_1d.ptr(), h_1d.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(&h_mr[4 * nh_q * 256..5 * nh_q * 256], &h_1d[..], "M-RoPE text row must match 1D RoPE+delta bit-for-bit");

        // Verify 3D image row 2 (t=4, h=4, w=5) against FP64 reference across all 32 frequency pairs!
        let r = 2usize;
        let mut max_err = 0.0f64;
        for h in 0..nh_q {
            let mut sum_sq = 0.0f64;
            let mut raw_x = [0.0f64; 256];
            for d in 0..256 {
                let v = bf16_to_f32(qkv_raw[r * qkv_stride + h * 512 + d]) as f64;
                raw_x[d] = v;
                sum_sq += v * v;
            }
            let rrms = 1.0 / (sum_sq / 256.0 + 1e-6).sqrt();
            let mut xn = [0.0f64; 256];
            for d in 0..256 {
                let n = raw_x[d] * rrms * (1.0 + bf16_to_f32(qn_w[d]) as f64);
                xn[d] = bf16_to_f32(f32_to_bf16(n as f32)) as f64;
            }
            for d in 0..64 {
                let pair_i = if d < 32 { d } else { d - 32 };
                let axis = if pair_i % 3 == 1 && pair_i < 33 {
                    1
                } else if pair_i % 3 == 2 && pair_i < 30 {
                    2
                } else {
                    0
                };
                let pos_v = mrope_pos[r * 3 + axis] as f64;
                let inv_f = 1.0 / (10_000_000.0f64.powf(2.0 * pair_i as f64 / 64.0));
                let (s, c) = (pos_v * inv_f).sin_cos();
                let ref_v = if d < 32 {
                    xn[d] * c - xn[d + 32] * s
                } else {
                    xn[d] * c + xn[d - 32] * s
                };
                let got_v = bf16_to_f32(h_mr[(r * nh_q + h) * 256 + d]) as f64;
                max_err = max_err.max((got_v - ref_v).abs());
            }
        }
        assert!(max_err < 1.5e-2, "3D interleaved M-RoPE max_err={max_err}");
    }

    #[test]
    fn gpu_qwen4_mrope_f16_matches_1d_and_fp64_reference() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load_fp16_attention(&ctx).unwrap();

        let f32_to_f16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = bits & 0x7fffff;
            if exp <= 0 {
                return sign;
            }
            if exp >= 31 {
                return sign | 0x7c00;
            }
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        };
        let f16_to_f32 = |h: u16| -> f32 {
            let sign = ((h & 0x8000) as u32) << 16;
            let exp = ((h >> 10) & 0x1f) as i32;
            let frac = (h & 0x03ff) as u32;
            if exp == 0 {
                if frac == 0 {
                    return f32::from_bits(sign);
                }
                let mut e = -14i32;
                let mut f = frac;
                while (f & 0x0400) == 0 {
                    f <<= 1;
                    e -= 1;
                }
                f &= 0x03ff;
                return f32::from_bits(sign | (((e + 127) as u32) << 23) | (f << 13));
            }
            if exp == 31 {
                return f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
            }
            f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
        };

        let mut seed = 0x51A5_4E32_CAFE_9001u64;
        let (rows, nh_q, nh_kv, max_seq) = (6usize, 4usize, 2usize, 4096usize);
        let qg_dim = nh_q * 512;
        let kv_dim = nh_kv * 256;
        let qg_raw: Vec<u16> = (0..rows * qg_dim).map(|_| f32_to_f16(lcg(&mut seed) * 0.7)).collect();
        let k_raw: Vec<u16> = (0..rows * kv_dim).map(|_| f32_to_f16(lcg(&mut seed) * 0.7)).collect();
        let v_raw: Vec<u16> = (0..rows * kv_dim).map(|_| f32_to_f16(lcg(&mut seed) * 0.7)).collect();
        let qn_w: Vec<u16> = (0..256).map(|_| f32_to_bf16(lcg(&mut seed) * 0.2)).collect();
        let kn_w: Vec<u16> = (0..256).map(|_| f32_to_bf16(lcg(&mut seed) * 0.2)).collect();

        let d_qg = ctx.alloc_device(qg_raw.len() * 2).unwrap();
        let d_k = ctx.alloc_device(k_raw.len() * 2).unwrap();
        let d_v = ctx.alloc_device(v_raw.len() * 2).unwrap();
        let d_qn = ctx.alloc_device(qn_w.len() * 2).unwrap();
        let d_kn = ctx.alloc_device(kn_w.len() * 2).unwrap();
        let d_q_mr = ctx.alloc_device(rows * nh_q * 256 * 2).unwrap();
        let d_q_1d = ctx.alloc_device(nh_q * 256 * 2).unwrap();
        let d_kc = ctx.alloc_device(max_seq * nh_kv * 256 * 2).unwrap();
        let d_vc = ctx.alloc_device(max_seq * nh_kv * 256 * 2).unwrap();
        unsafe {
            stream.htod_async(d_qg.ptr(), qg_raw.as_ptr() as *const u8, qg_raw.len() * 2).unwrap();
            stream.htod_async(d_k.ptr(), k_raw.as_ptr() as *const u8, k_raw.len() * 2).unwrap();
            stream.htod_async(d_v.ptr(), v_raw.as_ptr() as *const u8, v_raw.len() * 2).unwrap();
            stream.htod_async(d_qn.ptr(), qn_w.as_ptr() as *const u8, qn_w.len() * 2).unwrap();
            stream.htod_async(d_kn.ptr(), kn_w.as_ptr() as *const u8, kn_w.len() * 2).unwrap();
        }

        // Test both below and straddling QWEN4_DENSE_LIMIT (2051).
        for pos0 in [0usize, 2049usize] {
            let delta = -3i32;
            let mrope_pos: Vec<i32> = vec![
                pos0 as i32, pos0 as i32, pos0 as i32,
                pos0 as i32 + 1, pos0 as i32 + 1, pos0 as i32 + 1,
                pos0 as i32 + 2, pos0 as i32 + 3, pos0 as i32 + 4, // 3D image token
                pos0 as i32 + 2, pos0 as i32 + 4, pos0 as i32 + 5, // 3D image token
                pos0 as i32 + 4 + delta, pos0 as i32 + 4 + delta, pos0 as i32 + 4 + delta, // post-image text
                pos0 as i32 + 5 + delta, pos0 as i32 + 5 + delta, pos0 as i32 + 5 + delta, // post-image text
            ];
            let d_mpos = ctx.alloc_device(mrope_pos.len() * 4).unwrap();
            unsafe {
                stream.htod_async(d_mpos.ptr(), mrope_pos.as_ptr() as *const u8, mrope_pos.len() * 4).unwrap();
            }
            ops.qkv_prep_mrope_kv_strided(
                &stream, d_qg.ptr(), d_k.ptr(), d_v.ptr(), d_qn.ptr(), d_kn.ptr(), d_mpos.ptr(),
                d_q_mr.ptr(), d_kc.ptr(), d_vc.ptr(),
                rows, nh_q, nh_kv, 64, pos0, max_seq, 10_000_000.0, 1e-6, qg_dim, kv_dim, 11, 10,
            ).unwrap();
            // Compare post-image text row 4 against 1D RoPE + delta (must be bit-identical in both dense & sparse regimes!).
            ops.qkv_prep_rope_kv_strided_ctrl_delta(
                &stream, d_qg.at(4 * qg_dim * 2), d_k.at(4 * kv_dim * 2), d_v.at(4 * kv_dim * 2),
                d_qn.ptr(), d_kn.ptr(), d_q_1d.ptr(), d_kc.ptr(), d_vc.ptr(),
                1, nh_q, nh_kv, 64, pos0 + 4, max_seq, 10_000_000.0, 1e-6, qg_dim, kv_dim, 0, delta,
            ).unwrap();
            let mut h_mr = vec![0u16; rows * nh_q * 256];
            let mut h_1d = vec![0u16; nh_q * 256];
            unsafe {
                stream.dtoh_async(h_mr.as_mut_ptr() as *mut u8, d_q_mr.ptr(), h_mr.len() * 2).unwrap();
                stream.dtoh_async(h_1d.as_mut_ptr() as *mut u8, d_q_1d.ptr(), h_1d.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(
                &h_mr[4 * nh_q * 256..5 * nh_q * 256],
                &h_1d[..],
                "FP16 M-RoPE post-image text row must match 1D FP16 RoPE+delta bit-for-bit at pos0={pos0}"
            );

            // Verify 3D image row 2 against FP64 reference.
            let r = 2usize;
            let mut max_err = 0.0f64;
            for h in 0..nh_q {
                let mut sum_sq = 0.0f64;
                let mut raw_x = [0.0f64; 256];
                for d in 0..256 {
                    let v = f16_to_f32(qg_raw[r * qg_dim + h * 512 + d]) as f64;
                    raw_x[d] = v;
                    sum_sq += v * v;
                }
                let rrms = 1.0 / (sum_sq / 256.0 + 1e-6).sqrt();
                let mut xn = [0.0f64; 256];
                for d in 0..256 {
                    let n = raw_x[d] * rrms * (1.0 + bf16_to_f32(qn_w[d]) as f64);
                    xn[d] = f16_to_f32(f32_to_f16(n as f32)) as f64;
                }
                for d in 0..64 {
                    let pair_i = if d < 32 { d } else { d - 32 };
                    let axis = if pair_i % 3 == 1 && pair_i < 33 {
                        1
                    } else if pair_i % 3 == 2 && pair_i < 30 {
                        2
                    } else {
                        0
                    };
                    let pos_v = mrope_pos[r * 3 + axis] as f64;
                    let inv_f = 1.0 / (10_000_000.0f64.powf(2.0 * pair_i as f64 / 64.0));
                    let (s, c) = (pos_v * inv_f).sin_cos();
                    let ref_v = if d < 32 {
                        xn[d] * c - xn[d + 32] * s
                    } else {
                        xn[d] * c + xn[d - 32] * s
                    };
                    let got_v = f16_to_f32(h_mr[(r * nh_q + h) * 256 + d]) as f64;
                    max_err = max_err.max((got_v - ref_v).abs());
                }
            }
            assert!(max_err < 3e-3, "FP16 3D M-RoPE max_err={max_err} at pos0={pos0}");
        }
    }

    #[test]
    fn gpu_qwen35_shared_prefix_batched_decode_parity() {
        use crate::tiered_kv::{ColdKvFormat, TieredKvConfig, TieredKvKernels, TieredKvLayer};

        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let tkv_k = TieredKvKernels::load(&ctx).unwrap();

        let mut seed = 0xCAFE_BABE_1234_5678u64;

        // 1. Batched Conv1D + GDN parity with compacted indirect slot_map = [0, 2, 3] (slot 1 skipped!)
        let (max_slots, batch, nh_k, nh_v, steps) = (4usize, 3usize, 2usize, 4usize, 4usize);
        let c_dim = 2 * nh_k * 128 + nh_v * 128;
        let in_stride = c_dim + 64;
        let ab_stride = nh_v + 4;
        let slot_map: [i32; 3] = [0, 2, 3];

        let conv_w: Vec<u16> = (0..c_dim * 4).map(|_| f32_to_bf16(lcg(&mut seed) * 0.25)).collect();
        let init_cs: Vec<u16> = (0..3 * c_dim).map(|_| f32_to_bf16(lcg(&mut seed) * 0.3)).collect();
        let a_log: Vec<f32> = (0..nh_v).map(|_| lcg(&mut seed) * 0.2).collect();
        let dt_bias: Vec<f32> = (0..nh_v).map(|_| lcg(&mut seed) * 0.1).collect();
        let init_s: Vec<f32> = (0..nh_v * 128 * 128).map(|_| lcg(&mut seed) * 0.05).collect();

        let d_cw = ctx.alloc_device(conv_w.len() * 2).unwrap();
        let d_alog = ctx.alloc_device(a_log.len() * 4).unwrap();
        let d_dt = ctx.alloc_device(dt_bias.len() * 4).unwrap();
        let d_smap = ctx.alloc_device(slot_map.len() * 4).unwrap();
        let d_cs_all = ctx.alloc_device(max_slots * 3 * c_dim * 2).unwrap();
        let d_s_all = ctx.alloc_device(max_slots * nh_v * 128 * 128 * 4).unwrap();
        let mut d_cs_ref = Vec::new();
        let mut d_s_ref = Vec::new();
        unsafe {
            stream.htod_async(d_cw.ptr(), conv_w.as_ptr() as *const u8, conv_w.len() * 2).unwrap();
            stream.htod_async(d_alog.ptr(), a_log.as_ptr() as *const u8, a_log.len() * 4).unwrap();
            stream.htod_async(d_dt.ptr(), dt_bias.as_ptr() as *const u8, dt_bias.len() * 4).unwrap();
            stream.htod_async(d_smap.ptr(), slot_map.as_ptr() as *const u8, slot_map.len() * 4).unwrap();
        }
        for s in 0..max_slots {
            unsafe {
                stream.htod_async(d_cs_all.at(s * 3 * c_dim * 2), init_cs.as_ptr() as *const u8, init_cs.len() * 2).unwrap();
                stream.htod_async(d_s_all.at(s * nh_v * 128 * 128 * 4), init_s.as_ptr() as *const u8, init_s.len() * 4).unwrap();
            }
        }
        for _ in 0..batch {
            let cs = ctx.alloc_device(init_cs.len() * 2).unwrap();
            let st = ctx.alloc_device(init_s.len() * 4).unwrap();
            unsafe {
                stream.htod_async(cs.ptr(), init_cs.as_ptr() as *const u8, init_cs.len() * 2).unwrap();
                stream.htod_async(st.ptr(), init_s.as_ptr() as *const u8, init_s.len() * 4).unwrap();
            }
            d_cs_ref.push(cs);
            d_s_ref.push(st);
        }

        let d_raw = ctx.alloc_device(batch * in_stride * 2).unwrap();
        let d_a = ctx.alloc_device(batch * ab_stride * 4).unwrap();
        let d_b = ctx.alloc_device(batch * ab_stride * 4).unwrap();
        let d_conv_bat = ctx.alloc_device(batch * c_dim * 2).unwrap();
        let d_conv_ref = ctx.alloc_device(batch * c_dim * 2).unwrap();
        let d_gdn_bat = ctx.alloc_device(batch * nh_v * 128 * 4).unwrap();
        let d_gdn_ref = ctx.alloc_device(batch * nh_v * 128 * 4).unwrap();

        for _step in 0..steps {
            let raw: Vec<u16> = (0..batch * in_stride).map(|_| f32_to_bf16(lcg(&mut seed) * 0.4)).collect();
            let a_v: Vec<f32> = (0..batch * ab_stride).map(|_| lcg(&mut seed) * 0.5).collect();
            let b_v: Vec<f32> = (0..batch * ab_stride).map(|_| lcg(&mut seed) * 0.5).collect();
            unsafe {
                stream.htod_async(d_raw.ptr(), raw.as_ptr() as *const u8, raw.len() * 2).unwrap();
                stream.htod_async(d_a.ptr(), a_v.as_ptr() as *const u8, a_v.len() * 4).unwrap();
                stream.htod_async(d_b.ptr(), b_v.as_ptr() as *const u8, b_v.len() * 4).unwrap();
            }
            ops.conv1d_silu_batched(
                &stream, d_raw.ptr(), d_cw.ptr(), d_cs_all.ptr(), d_conv_bat.ptr(), d_smap.ptr(),
                batch, c_dim, in_stride,
            ).unwrap();
            ops.gdn_step_batched(
                &stream, d_conv_bat.ptr(), d_a.ptr(), d_b.ptr(), d_alog.ptr(), d_dt.ptr(),
                d_s_all.ptr(), d_gdn_bat.ptr(), d_smap.ptr(), batch, nh_k, nh_v, ab_stride,
            ).unwrap();

            for r in 0..batch {
                ops.conv1d_silu_strided(
                    &stream, d_raw.at(r * in_stride * 2), d_cw.ptr(), d_cs_ref[r].ptr(),
                    d_conv_ref.at(r * c_dim * 2), 1, c_dim, in_stride, true,
                ).unwrap();
                ops.gdn_step_strided(
                    &stream, d_conv_ref.at(r * c_dim * 2), d_a.at(r * ab_stride * 4), d_b.at(r * ab_stride * 4),
                    d_alog.ptr(), d_dt.ptr(), d_s_ref[r].ptr(), d_s_ref[r].ptr(),
                    d_gdn_ref.at(r * nh_v * 128 * 4), 1, nh_k, nh_v, ab_stride,
                ).unwrap();
            }
            let mut hb_c = vec![0u16; batch * c_dim];
            let mut hr_c = vec![0u16; batch * c_dim];
            let mut hb_g = vec![0.0f32; batch * nh_v * 128];
            let mut hr_g = vec![0.0f32; batch * nh_v * 128];
            unsafe {
                stream.dtoh_async(hb_c.as_mut_ptr() as *mut u8, d_conv_bat.ptr(), hb_c.len() * 2).unwrap();
                stream.dtoh_async(hr_c.as_mut_ptr() as *mut u8, d_conv_ref.ptr(), hr_c.len() * 2).unwrap();
                stream.dtoh_async(hb_g.as_mut_ptr() as *mut u8, d_gdn_bat.ptr(), hb_g.len() * 4).unwrap();
                stream.dtoh_async(hr_g.as_mut_ptr() as *mut u8, d_gdn_ref.ptr(), hr_g.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(hb_c, hr_c, "conv1d_silu_batched mismatch vs single-seq");
            let max_gdn_diff = hb_g.iter().zip(hr_g.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_gdn_diff < 1e-6, "gdn_step_batched max_diff={max_gdn_diff}");
        }
        // Verify untouched slot 1 still holds init_cs and init_s bit-for-bit!
        let mut h_slot1_cs = vec![0u16; init_cs.len()];
        let mut h_slot1_s = vec![0.0f32; init_s.len()];
        unsafe {
            stream.dtoh_async(h_slot1_cs.as_mut_ptr() as *mut u8, d_cs_all.at(3 * c_dim * 2), h_slot1_cs.len() * 2).unwrap();
            stream.dtoh_async(h_slot1_s.as_mut_ptr() as *mut u8, d_s_all.at(nh_v * 128 * 128 * 4), h_slot1_s.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(h_slot1_cs, init_cs, "inactive slot 1 conv state was mutated");
        assert_eq!(h_slot1_s, init_s, "inactive slot 1 GDN state was mutated");

        // 2. Batched QKV RoPE + Shared-Prefix Attention (with WHT-Q4 TieredKvLayer cold+sink+hot) + Private Suffix
        let (nh_q, nh_kv, rotary_dim, prefix_len, suffix_cap) = (8usize, 2usize, 64usize, 160usize, 16usize);
        let qg_dim = nh_q * 512;
        let kv_dim = nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;
        let rope_delta = 7i32;
        let scale = 1.0f32 / (256.0f32).sqrt();

        // Trigger WHT-Q4 eviction on prefix_len=160 (n_sink=8, hot_window=64, flush_block=32 -> cold_end=72).
        let tkv_cfg = TieredKvConfig {
            cold_fmt: ColdKvFormat::WhtQ4,
            n_sink: 8,
            hot_window: 64,
            flush_block: 32,
            ..TieredKvConfig::default()
        };
        let mut shared_kv = TieredKvLayer::alloc(&ctx, tkv_cfg, 256, nh_kv, 256, 32).unwrap();
        assert!(shared_kv.is_tiered());

        let qn_w: Vec<u16> = (0..256).map(|_| f32_to_bf16(lcg(&mut seed) * 0.1)).collect();
        let kn_w: Vec<u16> = (0..256).map(|_| f32_to_bf16(lcg(&mut seed) * 0.1)).collect();
        let d_qn = ctx.alloc_device(256 * 2).unwrap();
        let d_kn = ctx.alloc_device(256 * 2).unwrap();
        unsafe {
            stream.htod_async(d_qn.ptr(), qn_w.as_ptr() as *const u8, 256 * 2).unwrap();
            stream.htod_async(d_kn.ptr(), kn_w.as_ptr() as *const u8, 256 * 2).unwrap();
        }
        // Populate shared prefix KV in chunks of 32 and evict into WHT-Q4 cold archive
        let d_pref_raw = ctx.alloc_device(32 * qkv_stride * 2).unwrap();
        let d_pref_q = ctx.alloc_device(32 * nh_q * 256 * 2).unwrap();
        let mut pref_chunks = Vec::new();
        for c0 in (0..prefix_len).step_by(32) {
            let chunk: Vec<u16> = (0..32 * qkv_stride).map(|_| f32_to_bf16(lcg(&mut seed) * 0.35)).collect();
            unsafe {
                stream.htod_async(d_pref_raw.ptr(), chunk.as_ptr() as *const u8, chunk.len() * 2).unwrap();
            }
            ops.qkv_prep_rope_kv_strided_ctrl_delta(
                &stream,
                d_pref_raw.ptr(), d_pref_raw.at(qg_dim * 2), d_pref_raw.at((qg_dim + kv_dim) * 2),
                d_qn.ptr(), d_kn.ptr(), d_pref_q.ptr(), shared_kv.hot_k_ptr(), shared_kv.hot_v_ptr(),
                32, nh_q, nh_kv, rotary_dim, c0, shared_kv.hot_cap, 10_000_000.0, 1e-6, qkv_stride, qkv_stride, 0, rope_delta,
            ).unwrap();
            shared_kv.on_kv_written(&tkv_k, &stream, c0, 32).unwrap();
            shared_kv.maybe_evict(&tkv_k, &stream, c0 + 32).unwrap();
            pref_chunks.push(chunk);
        }
        assert!(shared_kv.cold_len() > 0, "expected WHT-Q4 cold eviction on shared prefix");

        // Build per-branch independent TieredKvLayers with identical prefix for B=1 reference!
        let mut ref_kvs = Vec::new();
        for _ in 0..batch {
            let mut kv = TieredKvLayer::alloc(&ctx, tkv_cfg, 256, nh_kv, 256, 32).unwrap();
            for (ci, chunk) in pref_chunks.iter().enumerate() {
                let c0 = ci * 32;
                unsafe {
                    stream.htod_async(d_pref_raw.ptr(), chunk.as_ptr() as *const u8, chunk.len() * 2).unwrap();
                }
                ops.qkv_prep_rope_kv_strided_ctrl_delta(
                    &stream,
                    d_pref_raw.ptr(), d_pref_raw.at(qg_dim * 2), d_pref_raw.at((qg_dim + kv_dim) * 2),
                    d_qn.ptr(), d_kn.ptr(), d_pref_q.ptr(), kv.hot_k_ptr(), kv.hot_v_ptr(),
                    32, nh_q, nh_kv, rotary_dim, c0, kv.hot_cap, 10_000_000.0, 1e-6, qkv_stride, qkv_stride, 0, rope_delta,
                ).unwrap();
                kv.on_kv_written(&tkv_k, &stream, c0, 32).unwrap();
                kv.maybe_evict(&tkv_k, &stream, c0 + 32).unwrap();
            }
            ref_kvs.push(kv);
        }

        let d_bk = ctx.alloc_device(max_slots * suffix_cap * nh_kv * 256 * 2).unwrap();
        let d_bv = ctx.alloc_device(max_slots * suffix_cap * nh_kv * 256 * 2).unwrap();
        let d_rpos = ctx.alloc_device(batch * 4).unwrap();
        let d_sidx = ctx.alloc_device(batch * 4).unwrap();
        let d_slen = ctx.alloc_device(batch * 4).unwrap();
        let d_qkv_step = ctx.alloc_device(batch * qkv_stride * 2).unwrap();
        let d_q_bat = ctx.alloc_device(batch * nh_q * 256 * 2).unwrap();
        let d_q_ref = ctx.alloc_device(nh_q * 256 * 2).unwrap();
        let total_splits = 16usize;
        let d_pm = ctx.alloc_device(batch * nh_q * total_splits * 4).unwrap();
        let d_pl = ctx.alloc_device(batch * nh_q * total_splits * 4).unwrap();
        let d_po = ctx.alloc_device(batch * nh_q * total_splits * 256 * 4).unwrap();
        let d_out_bat = ctx.alloc_device(batch * nh_q * 256 * 2).unwrap();
        let d_out_ref = ctx.alloc_device(batch * nh_q * 256 * 2).unwrap();

        for step in 0..5usize {
            let qkv_step: Vec<u16> = (0..batch * qkv_stride).map(|_| f32_to_bf16(lcg(&mut seed) * 0.35)).collect();
            let pos = prefix_len + step;
            let rope_pos = [(pos as i32) + rope_delta; 3];
            let sidx = [step as i32; 3];
            let slen = [(step + 1) as i32; 3];
            unsafe {
                stream.htod_async(d_qkv_step.ptr(), qkv_step.as_ptr() as *const u8, qkv_step.len() * 2).unwrap();
                stream.htod_async(d_rpos.ptr(), rope_pos.as_ptr() as *const u8, rope_pos.len() * 4).unwrap();
                stream.htod_async(d_sidx.ptr(), sidx.as_ptr() as *const u8, sidx.len() * 4).unwrap();
                stream.htod_async(d_slen.ptr(), slen.as_ptr() as *const u8, slen.len() * 4).unwrap();
            }
            // Batched path: Q/K prep -> cold (6 splits) + shared hot prefix (6 splits) + suffix (4 splits) -> reduce
            ops.qkv_prep_rope_kv_batched(
                &stream,
                d_qkv_step.ptr(), d_qkv_step.at(qg_dim * 2), d_qkv_step.at((qg_dim + kv_dim) * 2),
                d_qn.ptr(), d_kn.ptr(), d_q_bat.ptr(), d_bk.ptr(), d_bv.ptr(),
                d_smap.ptr(), d_rpos.ptr(), d_sidx.ptr(),
                batch, nh_q, nh_kv, rotary_dim, suffix_cap, 10_000_000.0, 1e-6, qkv_stride, qkv_stride,
            ).unwrap();
            shared_kv.attend_cold_splitk(
                &tkv_k, &stream, d_q_bat.ptr(), nh_q * 256,
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                batch, nh_q, 6, total_splits, scale,
            ).unwrap();
            ops.gqa_split_part_shared_prefix(
                &stream, d_q_bat.ptr(), shared_kv.hot_k_ptr(), shared_kv.hot_v_ptr(),
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                batch, nh_q, nh_kv, 6, shared_kv.hot_start(), prefix_len, shared_kv.hot_cap,
                scale, 6, total_splits,
            ).unwrap();
            ops.gqa_suffix_part_batched(
                &stream, d_q_bat.ptr(), d_bk.ptr(), d_bv.ptr(),
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_smap.ptr(), d_slen.ptr(),
                batch, nh_q, nh_kv, suffix_cap, 4, scale, 12, total_splits,
            ).unwrap();
            ops.gqa_split_reduce_gated_strided(
                &stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_qkv_step.ptr(), d_out_bat.ptr(),
                batch, nh_q, total_splits, qkv_stride,
            ).unwrap();

            // Reference B=1 path per branch
            for r in 0..batch {
                let kv = &ref_kvs[r];
                let r_off = r * qkv_stride * 2;
                ops.qkv_prep_rope_kv_strided_ctrl_delta(
                    &stream,
                    d_qkv_step.at(r_off), d_qkv_step.at(r_off + qg_dim * 2), d_qkv_step.at(r_off + (qg_dim + kv_dim) * 2),
                    d_qn.ptr(), d_kn.ptr(), d_q_ref.ptr(), kv.hot_k_ptr(), kv.hot_v_ptr(),
                    1, nh_q, nh_kv, rotary_dim, pos, kv.hot_cap, 10_000_000.0, 1e-6, qkv_stride, qkv_stride, 0, rope_delta,
                ).unwrap();
                kv.attend_cold_splitk(
                    &tkv_k, &stream, d_q_ref.ptr(), nh_q * 256,
                    d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                    1, nh_q, 6, 12, scale,
                ).unwrap();
                ops.gqa_split_part(
                    &stream, d_q_ref.ptr(), kv.hot_k_ptr(), kv.hot_v_ptr(),
                    d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                    1, nh_q, nh_kv, 6, pos, kv.hot_cap, scale, kv.hot_start(), 6, 12,
                ).unwrap();
                ops.gqa_split_reduce_gated_strided(
                    &stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_qkv_step.at(r_off),
                    d_out_ref.at(r * nh_q * 256 * 2), 1, nh_q, 12, qkv_stride,
                ).unwrap();
            }
            let mut hb = vec![0u16; batch * nh_q * 256];
            let mut hr = vec![0u16; batch * nh_q * 256];
            unsafe {
                stream.dtoh_async(hb.as_mut_ptr() as *mut u8, d_out_bat.ptr(), hb.len() * 2).unwrap();
                stream.dtoh_async(hr.as_mut_ptr() as *mut u8, d_out_ref.ptr(), hr.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            let fb: Vec<f32> = hb.iter().map(|&x| bf16_to_f32(x)).collect();
            let fr: Vec<f32> = hr.iter().map(|&x| bf16_to_f32(x)).collect();
            let cs = cos_sim(&fb, &fr);
            let max_d = fb.iter().zip(fr.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(cs > 0.99999 && max_d < 5e-3, "step={step} batched tiered shared-prefix cos={cs} max_d={max_d}");
        }
    }

    #[test]
    fn gpu_qwen4_shared_prefix_flash_batched_parity() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load_fp16_attention(&ctx).unwrap();

        let f32_to_f16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = bits & 0x7fffff;
            if exp <= 0 {
                return sign;
            }
            if exp >= 31 {
                return sign | 0x7c00;
            }
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        };

        let mut seed = 0x7171_4E4E_1234_5678u64;
        let (nh_q, nh_kv, max_slots, batch, suffix_cap) = (24usize, 2usize, 4usize, 3usize, 16usize);
        let qg_dim = nh_q * 512;
        let kv_dim = nh_kv * 256;
        let qn_w: Vec<u16> = (0..256).map(|_| f32_to_bf16(lcg(&mut seed) * 0.2)).collect();
        let kn_w: Vec<u16> = (0..256).map(|_| f32_to_bf16(lcg(&mut seed) * 0.2)).collect();
        let d_qn = ctx.alloc_device(qn_w.len() * 2).unwrap();
        let d_kn = ctx.alloc_device(kn_w.len() * 2).unwrap();
        unsafe {
            stream.htod_async(d_qn.ptr(), qn_w.as_ptr() as *const u8, qn_w.len() * 2).unwrap();
            stream.htod_async(d_kn.ptr(), kn_w.as_ptr() as *const u8, kn_w.len() * 2).unwrap();
        }

        // Test BOTH dense (prefix_len=64) AND sparse (prefix_len=2060 > DENSE_LIMIT=2051).
        for (prefix_len, cap, rope_delta) in [(64usize, 256usize, -5i32), (2060usize, 2112usize, 0i32)] {
            let pref_k: Vec<u16> = (0..prefix_len * kv_dim).map(|_| f32_to_f16(lcg(&mut seed) * 0.4)).collect();
            let pref_v: Vec<u16> = (0..prefix_len * kv_dim).map(|_| f32_to_f16(lcg(&mut seed) * 0.4)).collect();
            let d_pk = ctx.alloc_device(cap * kv_dim * 2).unwrap();
            let d_pv = ctx.alloc_device(cap * kv_dim * 2).unwrap();
            unsafe {
                stream.htod_async(d_pk.ptr(), pref_k.as_ptr() as *const u8, pref_k.len() * 2).unwrap();
                stream.htod_async(d_pv.ptr(), pref_v.as_ptr() as *const u8, pref_v.len() * 2).unwrap();
            }

            // Independent per-branch full caches for exact B=1 reference.
            let mut ref_k = Vec::new();
            let mut ref_v = Vec::new();
            for _ in 0..batch {
                let rk = ctx.alloc_device(cap * kv_dim * 2).unwrap();
                let rv = ctx.alloc_device(cap * kv_dim * 2).unwrap();
                stream.dtod_async(rk.ptr(), d_pk.ptr(), pref_k.len() * 2).unwrap();
                stream.dtod_async(rv.ptr(), d_pv.ptr(), pref_v.len() * 2).unwrap();
                ref_k.push(rk);
                ref_v.push(rv);
            }

            let d_bk = ctx.alloc_device(max_slots * suffix_cap * kv_dim * 2).unwrap();
            let d_bv = ctx.alloc_device(max_slots * suffix_cap * kv_dim * 2).unwrap();
            let slot_map: [i32; 3] = [0, 2, 3];
            let d_slot = ctx.alloc_device(batch * 4).unwrap();
            let d_rpos = ctx.alloc_device(batch * 4).unwrap();
            let d_sidx = ctx.alloc_device(batch * 4).unwrap();
            let d_rlen = ctx.alloc_device(batch * 4).unwrap();
            unsafe {
                stream.htod_async(d_slot.ptr(), slot_map.as_ptr() as *const u8, batch * 4).unwrap();
            }

            let d_qg = ctx.alloc_device(batch * qg_dim * 2).unwrap();
            let d_k = ctx.alloc_device(batch * kv_dim * 2).unwrap();
            let d_v = ctx.alloc_device(batch * kv_dim * 2).unwrap();
            let d_q_bat = ctx.alloc_device(batch * nh_q * 256 * 2).unwrap();
            let d_q_ref = ctx.alloc_device(nh_q * 256 * 2).unwrap();
            let d_out_bat = ctx.alloc_device(batch * nh_q * 256 * 2).unwrap();
            let d_out_ref = ctx.alloc_device(batch * nh_q * 256 * 2).unwrap();
            let d_sc_bat = ctx.alloc_device(Qwen35Ops::q4_flash_scratch_bytes(batch)).unwrap();
            let d_sc_ref = ctx.alloc_device(Qwen35Ops::q4_flash_scratch_bytes(1)).unwrap();

            let d_blocks = if prefix_len > 2051 {
                // Select 512 distinct blocks per branch, including blocks near the prefix boundary AND suffix!
                let mut blks = vec![0i32; batch * 512];
                for r in 0..batch {
                    for j in 0..512 {
                        blks[r * 512 + j] = (j + r) as i32;
                    }
                }
                let db = ctx.alloc_device(blks.len() * 4).unwrap();
                unsafe {
                    stream.htod_async(db.ptr(), blks.as_ptr() as *const u8, blks.len() * 4).unwrap();
                }
                Some(db)
            } else {
                None
            };

            for step in 0..5usize {
                let qg: Vec<u16> = (0..batch * qg_dim).map(|_| f32_to_f16(lcg(&mut seed) * 0.5)).collect();
                let kk: Vec<u16> = (0..batch * kv_dim).map(|_| f32_to_f16(lcg(&mut seed) * 0.5)).collect();
                let vv: Vec<u16> = (0..batch * kv_dim).map(|_| f32_to_f16(lcg(&mut seed) * 0.5)).collect();
                let rpos: Vec<i32> = (0..batch).map(|_| (prefix_len + step) as i32 + rope_delta).collect();
                let sidx: Vec<i32> = vec![step as i32; batch];
                let rlen: Vec<i32> = vec![(prefix_len + step + 1) as i32; batch];
                unsafe {
                    stream.htod_async(d_qg.ptr(), qg.as_ptr() as *const u8, qg.len() * 2).unwrap();
                    stream.htod_async(d_k.ptr(), kk.as_ptr() as *const u8, kk.len() * 2).unwrap();
                    stream.htod_async(d_v.ptr(), vv.as_ptr() as *const u8, vv.len() * 2).unwrap();
                    stream.htod_async(d_rpos.ptr(), rpos.as_ptr() as *const u8, batch * 4).unwrap();
                    stream.htod_async(d_sidx.ptr(), sidx.as_ptr() as *const u8, batch * 4).unwrap();
                    stream.htod_async(d_rlen.ptr(), rlen.as_ptr() as *const u8, batch * 4).unwrap();
                }

                // Batched FP16 RoPE + shared-prefix flash decode.
                ops.qkv_prep_rope_kv_batched_f16(
                    &stream, d_qg.ptr(), d_k.ptr(), d_v.ptr(), d_qn.ptr(), d_kn.ptr(),
                    d_q_bat.ptr(), d_bk.ptr(), d_bv.ptr(),
                    d_slot.ptr(), d_rpos.ptr(), d_sidx.ptr(),
                    batch, nh_q, nh_kv, 64, suffix_cap, 10_000_000.0, 1e-6, qg_dim, kv_dim, prefix_len,
                ).unwrap();
                ops.q4_flash_decode_shared(
                    &stream, d_q_bat.ptr(), d_qg.ptr(), d_pk.ptr(), d_pv.ptr(),
                    d_bk.ptr(), d_bv.ptr(), d_out_bat.ptr(),
                    d_blocks.as_ref().map_or(0, crate::DeviceBuf::ptr),
                    d_sc_bat.ptr(), d_slot.ptr(), d_rlen.ptr(),
                    batch, prefix_len, suffix_cap, cap,
                ).unwrap();

                // Exact B=1 reference per branch.
                for r in 0..batch {
                    ops.qkv_prep_rope_kv_strided_ctrl_delta(
                        &stream, d_qg.at(r * qg_dim * 2), d_k.at(r * kv_dim * 2), d_v.at(r * kv_dim * 2),
                        d_qn.ptr(), d_kn.ptr(), d_q_ref.ptr(), ref_k[r].ptr(), ref_v[r].ptr(),
                        1, nh_q, nh_kv, 64, prefix_len + step, cap, 10_000_000.0, 1e-6, qg_dim, kv_dim, 0, rope_delta,
                    ).unwrap();
                    ops.q4_flash_decode(
                        &stream, d_q_ref.ptr(), d_qg.at(r * qg_dim * 2), ref_k[r].ptr(), ref_v[r].ptr(),
                        d_out_ref.at(r * nh_q * 256 * 2),
                        d_blocks.as_ref().map_or(0, |b| b.at(r * 512 * 4)),
                        d_sc_ref.ptr(), 1, prefix_len + step, cap, 0,
                    ).unwrap();
                }

                let mut hb = vec![0u16; batch * nh_q * 256];
                let mut hr = vec![0u16; batch * nh_q * 256];
                unsafe {
                    stream.dtoh_async(hb.as_mut_ptr() as *mut u8, d_out_bat.ptr(), hb.len() * 2).unwrap();
                    stream.dtoh_async(hr.as_mut_ptr() as *mut u8, d_out_ref.ptr(), hr.len() * 2).unwrap();
                }
                stream.synchronize().unwrap();
                assert_eq!(hb, hr, "prefix_len={prefix_len} step={step}: batched FP16 shared-prefix flash decode must match B=1 bit-for-bit");
            }
        }
    }

    #[test]
    fn moe_topk_token_alpha_calibration_matches_reference() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let mut seed = 0x5150_cafe_1234_5678u64;

        // 1. softmax_topk_calibrated + route_remap_group_calibrated across r < k_train, r == k_train, r > k_train.
        for &(e_cnt, k_train, top_k) in &[
            (256usize, 8usize, 4usize),
            (256, 8, 8),
            (256, 8, 16),
            (512, 10, 4),
            (512, 10, 10),
            (512, 10, 16),
        ] {
            let rows = 4usize;
            let logits: Vec<f32> = (0..rows * e_cnt).map(|_| lcg(&mut seed) * 3.0).collect();
            let d_l = ctx.alloc_device(logits.len() * 4).unwrap();
            let d_p = ctx.alloc_device(rows * top_k * 4).unwrap();
            let d_w = ctx.alloc_device(rows * top_k * 4).unwrap();
            let d_w_std = ctx.alloc_device(rows * top_k * 4).unwrap();
            let d_p_std = ctx.alloc_device(rows * top_k * 4).unwrap();
            unsafe {
                stream.htod_async(d_l.ptr(), logits.as_ptr() as *const u8, logits.len() * 4).unwrap();
            }
            ops.softmax_topk_calibrated(&stream, d_l.ptr(), d_p.ptr(), d_w.ptr(), rows, e_cnt, top_k, k_train)
                .unwrap();
            ops.softmax_topk(&stream, d_l.ptr(), d_p_std.ptr(), d_w_std.ptr(), rows, e_cnt, top_k)
                .unwrap();

            // Also verify fused route_remap_group_calibrated matches softmax_topk_calibrated.
            let lmap: Vec<i32> = (0..e_cnt as i32).map(|e| e ^ 3).collect();
            let d_map = ctx.alloc_device(e_cnt * 4).unwrap();
            let d_mapped = ctx.alloc_device(rows * top_k * 4).unwrap();
            let d_w_grp = ctx.alloc_device(rows * top_k * 4).unwrap();
            let d_uids = ctx.alloc_device(rows * top_k * 4).unwrap();
            let d_ucount = ctx.alloc_device(4).unwrap();
            let d_members = ctx.alloc_device(rows * top_k * rows * 4).unwrap();
            unsafe {
                stream.htod_async(d_map.ptr(), lmap.as_ptr() as *const u8, e_cnt * 4).unwrap();
            }
            ops.route_remap_group_calibrated(
                &stream,
                d_l.ptr(),
                e_cnt,
                d_map.ptr(),
                d_mapped.ptr(),
                d_w_grp.ptr(),
                d_uids.ptr(),
                d_ucount.ptr(),
                d_members.ptr(),
                0,
                rows,
                e_cnt,
                top_k,
                e_cnt,
                k_train,
            )
            .unwrap();

            let mut picks = vec![0i32; rows * top_k];
            let mut picks_std = vec![0i32; rows * top_k];
            let mut wts = vec![0.0f32; rows * top_k];
            let mut wts_std = vec![0.0f32; rows * top_k];
            let mut mapped_grp = vec![0i32; rows * top_k];
            let mut wts_grp = vec![0.0f32; rows * top_k];
            unsafe {
                stream.dtoh_async(picks.as_mut_ptr() as *mut u8, d_p.ptr(), picks.len() * 4).unwrap();
                stream.dtoh_async(picks_std.as_mut_ptr() as *mut u8, d_p_std.ptr(), picks_std.len() * 4).unwrap();
                stream.dtoh_async(wts.as_mut_ptr() as *mut u8, d_w.ptr(), wts.len() * 4).unwrap();
                stream.dtoh_async(wts_std.as_mut_ptr() as *mut u8, d_w_std.ptr(), wts_std.len() * 4).unwrap();
                stream.dtoh_async(mapped_grp.as_mut_ptr() as *mut u8, d_mapped.ptr(), mapped_grp.len() * 4).unwrap();
                stream.dtoh_async(wts_grp.as_mut_ptr() as *mut u8, d_w_grp.ptr(), wts_grp.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();

            assert_eq!(picks, picks_std, "picks must not change under token_alpha");
            for r in 0..rows {
                let row_l = &logits[r * e_cnt..(r + 1) * e_cnt];
                let mx = row_l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let mut exps: Vec<(usize, f64)> =
                    row_l.iter().enumerate().map(|(i, &v)| (i, ((v as f64) - mx).exp())).collect();
                let sum: f64 = exps.iter().map(|&(_, v)| v).sum();
                for (_, v) in &mut exps {
                    *v /= sum;
                }
                exps.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
                let mass_r: f64 = exps[..top_k].iter().map(|&(_, v)| v).sum();
                let mass_train: f64 = exps[..k_train].iter().map(|&(_, v)| v).sum();
                let alpha = mass_r / mass_train;
                let mut w_sum = 0.0f64;
                for k in 0..top_k {
                    let idx = r * top_k + k;
                    assert_eq!(picks[idx] as usize, exps[k].0);
                    assert_eq!(mapped_grp[idx], lmap[exps[k].0]);
                    let want = ((exps[k].1 / mass_r) * alpha) as f32;
                    assert!(
                        (wts[idx] - want).abs() < 1e-5,
                        "E={e_cnt} k_train={k_train} top_k={top_k} r={r} k={k}: got {} want {want}",
                        wts[idx]
                    );
                    assert!(
                        (wts_grp[idx] - want).abs() < 1e-5,
                        "route_remap_group E={e_cnt} k_train={k_train} top_k={top_k}: got {} want {want}",
                        wts_grp[idx]
                    );
                    if top_k == k_train {
                        assert_eq!(wts[idx].to_bits(), wts_std[idx].to_bits());
                    }
                    w_sum += wts[idx] as f64;
                }
                assert!((w_sum - alpha).abs() < 1e-4, "sum of calibrated weights must equal alpha={alpha}, got {w_sum}");
            }
        }

        // 2. softmax_topk_biased_calibrated uses true unbiased top-k_train mass even with residency bias & dyn_topk.
        let e_cnt = 256usize;
        let k_train = 8usize;
        let top_k = 6usize;
        let logits: Vec<f32> = (0..e_cnt).map(|_| lcg(&mut seed) * 2.5).collect();
        let lmap: Vec<i32> = (0..e_cnt).map(|e| if e % 5 == 0 { (e / 5) as i32 } else { -1 }).collect();
        let d_l = ctx.alloc_device(e_cnt * 4).unwrap();
        let d_m = ctx.alloc_device(e_cnt * 4).unwrap();
        let d_p = ctx.alloc_device(top_k * 4).unwrap();
        let d_w = ctx.alloc_device(top_k * 4).unwrap();
        unsafe {
            stream.htod_async(d_l.ptr(), logits.as_ptr() as *const u8, e_cnt * 4).unwrap();
            stream.htod_async(d_m.ptr(), lmap.as_ptr() as *const u8, e_cnt * 4).unwrap();
        }
        ops.softmax_topk_biased_calibrated(
            &stream, d_l.ptr(), d_m.ptr(), d_p.ptr(), d_w.ptr(), 1, e_cnt, top_k, 0.05, 2, 0.70, 3, k_train,
        )
        .unwrap();
        let mut picks = vec![0i32; top_k];
        let mut wts = vec![0.0f32; top_k];
        unsafe {
            stream.dtoh_async(picks.as_mut_ptr() as *mut u8, d_p.ptr(), top_k * 4).unwrap();
            stream.dtoh_async(wts.as_mut_ptr() as *mut u8, d_w.ptr(), top_k * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut probs: Vec<f64> = logits.iter().map(|&v| ((v as f64) - mx).exp()).collect();
        let s: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= s;
        }
        let mut sorted = probs.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let ub_mass_train: f64 = sorted[..k_train].iter().sum();
        for k in 0..top_k {
            if picks[k] >= 0 {
                let want = (probs[picks[k] as usize] / ub_mass_train) as f32;
                assert!(
                    (wts[k] - want).abs() < 1e-5,
                    "biased calibrated k={k} pick={}: got {} want {want}",
                    picks[k],
                    wts[k]
                );
            } else {
                assert_eq!(wts[k], 0.0);
            }
        }
    }

    #[test]
    fn moe_topk_calibrated_handles_nan_logits_without_oob() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();

        let e_cnt = 256usize;
        let lmap: Vec<i32> = (0..e_cnt as i32).collect();
        let d_map = ctx.alloc_device(e_cnt * 4).unwrap();
        unsafe {
            stream.htod_async(d_map.ptr(), lmap.as_ptr() as *const u8, e_cnt * 4).unwrap();
        }

        // Case A: 4 finite logits + 252 NaNs with top_k=4, norm_k=8 (reproduces candidate exhaustion at k>=4).
        // Case B: all-256 NaNs with top_k=4, norm_k=8.
        for all_nan in [false, true] {
            let mut logits = vec![f32::NAN; e_cnt];
            if !all_nan {
                logits[3] = 2.0;
                logits[17] = 1.0;
                logits[42] = 0.5;
                logits[129] = -0.25;
            }
            let top_k = 4usize;
            let norm_k = 8usize;
            let d_l = ctx.alloc_device(e_cnt * 4).unwrap();
            let d_p = ctx.alloc_device(top_k * 4).unwrap();
            let d_w = ctx.alloc_device(top_k * 4).unwrap();
            let d_mapped = ctx.alloc_device(top_k * 4).unwrap();
            let d_w_grp = ctx.alloc_device(top_k * 4).unwrap();
            let d_uids = ctx.alloc_device(top_k * 4).unwrap();
            let d_ucount = ctx.alloc_device(4).unwrap();
            let d_members = ctx.alloc_device(top_k * 4).unwrap();
            let d_pb = ctx.alloc_device(top_k * 4).unwrap();
            let d_wb = ctx.alloc_device(top_k * 4).unwrap();
            unsafe {
                stream.htod_async(d_l.ptr(), logits.as_ptr() as *const u8, e_cnt * 4).unwrap();
            }

            ops.softmax_topk_calibrated(&stream, d_l.ptr(), d_p.ptr(), d_w.ptr(), 1, e_cnt, top_k, norm_k)
                .unwrap();
            ops.route_remap_group_calibrated(
                &stream, d_l.ptr(), e_cnt, d_map.ptr(), d_mapped.ptr(), d_w_grp.ptr(),
                d_uids.ptr(), d_ucount.ptr(), d_members.ptr(), 0, 1, e_cnt, top_k, e_cnt, norm_k,
            )
            .unwrap();
            ops.softmax_topk_biased_calibrated(
                &stream, d_l.ptr(), d_map.ptr(), d_pb.ptr(), d_wb.ptr(), 1, e_cnt, top_k, 0.05, 1, 0.80, 2, norm_k,
            )
            .unwrap();

            let mut picks = vec![0i32; top_k];
            let mut wts = vec![0.0f32; top_k];
            let mut mapped = vec![0i32; top_k];
            let mut wts_grp = vec![0.0f32; top_k];
            let mut pb = vec![0i32; top_k];
            let mut wb = vec![0.0f32; top_k];
            unsafe {
                stream.dtoh_async(picks.as_mut_ptr() as *mut u8, d_p.ptr(), top_k * 4).unwrap();
                stream.dtoh_async(wts.as_mut_ptr() as *mut u8, d_w.ptr(), top_k * 4).unwrap();
                stream.dtoh_async(mapped.as_mut_ptr() as *mut u8, d_mapped.ptr(), top_k * 4).unwrap();
                stream.dtoh_async(wts_grp.as_mut_ptr() as *mut u8, d_w_grp.ptr(), top_k * 4).unwrap();
                stream.dtoh_async(pb.as_mut_ptr() as *mut u8, d_pb.ptr(), top_k * 4).unwrap();
                stream.dtoh_async(wb.as_mut_ptr() as *mut u8, d_wb.ptr(), top_k * 4).unwrap();
            }
            stream.synchronize().unwrap();

            for k in 0..top_k {
                assert!((0..e_cnt as i32).contains(&picks[k]), "out-of-range pick {}", picks[k]);
                assert!((0..e_cnt as i32).contains(&mapped[k]), "out-of-range mapped {}", mapped[k]);
                assert!(pb[k] == -1 || (0..e_cnt as i32).contains(&pb[k]), "out-of-range biased pick {}", pb[k]);
                assert!(wts[k].is_finite() && wts[k] >= 0.0, "bad wt {}", wts[k]);
                assert!(wts_grp[k].is_finite() && wts_grp[k] >= 0.0, "bad grp wt {}", wts_grp[k]);
                assert!(wb[k].is_finite() && wb[k] >= 0.0, "bad biased wt {}", wb[k]);
            }
            if !all_nan {
                assert_eq!(picks, vec![3, 17, 42, 129]);
                assert_eq!(mapped, vec![3, 17, 42, 129]);
            } else {
                assert_eq!(picks, vec![0, 1, 2, 3]);
                assert_eq!(mapped, vec![0, 1, 2, 3]);
                assert_eq!(pb, vec![0, 1, 2, 3]);
                assert_eq!(wts, vec![0.0; top_k]);
                assert_eq!(wts_grp, vec![0.0; top_k]);
                assert_eq!(wb, vec![0.0; top_k]);
            }
        }
    }

    #[test]
    fn moe_topk_mixed_nan_and_finite_rows_preserve_neighbor_outputs() {
        use crate::exl3::{Codebook, Exl3ExpertsView, Exl3MoeKernels, Exl3MoeScratch, InputDType};

        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let exl3 = Exl3MoeKernels::load(&ctx).unwrap();

        let e_cnt = 256usize;
        let top_k = 4usize;
        let norm_k = 8usize;
        let rows = 2usize;
        let dims = 256usize;
        let inter = 128usize;

        // Row 0: all NaN (triggers exhausted fallback); Row 1: finite with expert 0 as top winner.
        let mut logits = vec![f32::NAN; rows * e_cnt];
        for e in 0..e_cnt {
            logits[e_cnt + e] = -5.0 + (e as f32) * 1e-3;
        }
        logits[e_cnt + 0] = 4.0;
        logits[e_cnt + 1] = 3.0;
        logits[e_cnt + 2] = 2.0;
        logits[e_cnt + 5] = 1.5;

        let lmap: Vec<i32> = (0..e_cnt as i32).collect();
        let d_map = ctx.alloc_device(e_cnt * 4).unwrap();
        let d_l2 = ctx.alloc_device(rows * e_cnt * 4).unwrap();
        let d_l1 = ctx.alloc_device(e_cnt * 4).unwrap();
        unsafe {
            stream.htod_async(d_map.ptr(), lmap.as_ptr() as *const u8, e_cnt * 4).unwrap();
            stream.htod_async(d_l2.ptr(), logits.as_ptr() as *const u8, logits.len() * 4).unwrap();
            stream.htod_async(d_l1.ptr(), logits[e_cnt..].as_ptr() as *const u8, e_cnt * 4).unwrap();
        }

        // Verify softmax_topk_calibrated + softmax_topk_biased_calibrated emit distinct fallback experts.
        let d_p2 = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_w2 = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_pb2 = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_wb2 = ctx.alloc_device(rows * top_k * 4).unwrap();
        ops.softmax_topk_calibrated(&stream, d_l2.ptr(), d_p2.ptr(), d_w2.ptr(), rows, e_cnt, top_k, norm_k)
            .unwrap();
        ops.softmax_topk_biased_calibrated(
            &stream, d_l2.ptr(), d_map.ptr(), d_pb2.ptr(), d_wb2.ptr(), rows, e_cnt, top_k, 0.05, 1, 0.0, 1, norm_k,
        )
        .unwrap();
        let mut p2_h = vec![0i32; rows * top_k];
        let mut pb2_h = vec![0i32; rows * top_k];
        unsafe {
            stream.dtoh_async(p2_h.as_mut_ptr() as *mut u8, d_p2.ptr(), p2_h.len() * 4).unwrap();
            stream.dtoh_async(pb2_h.as_mut_ptr() as *mut u8, d_pb2.ptr(), pb2_h.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(&p2_h[..top_k], &[0, 1, 2, 3]);
        assert_eq!(&pb2_h[..top_k], &[0, 1, 2, 3]);
        assert_eq!(&p2_h[top_k..], &[0, 1, 2, 5]);

        // End-to-end EXL3 pregrouped MoE execution: Row 1 output beside all-NaN Row 0 must match
        // running Row 1 alone bit-for-bit across all 256 output elements!
        let mut seed = 0x1357_2468_9abc_def0u64;
        let k2 = 4usize; // 2 bpw
        let gu_bytes = (dims * inter * k2) / 16;
        let dn_bytes = (inter * dims * k2) / 16;
        let mut gt_dev = Vec::with_capacity(e_cnt);
        let mut ut_dev = Vec::with_capacity(e_cnt);
        let mut dt_dev = Vec::with_capacity(e_cnt);
        let fill_bytes = |n: usize, s: &mut u64| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (*s >> 33) as u8
                })
                .collect()
        };
        for _ in 0..e_cnt {
            let g = ctx.alloc_device(gu_bytes).unwrap();
            let u = ctx.alloc_device(gu_bytes).unwrap();
            let d = ctx.alloc_device(dn_bytes).unwrap();
            let gb = fill_bytes(gu_bytes, &mut seed);
            let ub = fill_bytes(gu_bytes, &mut seed);
            let db = fill_bytes(dn_bytes, &mut seed);
            unsafe {
                stream.htod_async(g.ptr(), gb.as_ptr(), gu_bytes).unwrap();
                stream.htod_async(u.ptr(), ub.as_ptr(), gu_bytes).unwrap();
                stream.htod_async(d.ptr(), db.as_ptr(), dn_bytes).unwrap();
            }
            gt_dev.push(g);
            ut_dev.push(u);
            dt_dev.push(d);
        }
        let gt_ptrs: Vec<u64> = gt_dev.iter().map(|b| b.ptr()).collect();
        let ut_ptrs: Vec<u64> = ut_dev.iter().map(|b| b.ptr()).collect();
        let dt_ptrs: Vec<u64> = dt_dev.iter().map(|b| b.ptr()).collect();
        let k2_i32 = vec![k2 as i32; e_cnt];
        let d_gt = ctx.alloc_device(e_cnt * 8).unwrap();
        let d_ut = ctx.alloc_device(e_cnt * 8).unwrap();
        let d_dt = ctx.alloc_device(e_cnt * 8).unwrap();
        let d_k2 = ctx.alloc_device(e_cnt * 4).unwrap();
        let f16_one = vec![0x3c00u16; e_cnt * dims];
        let f16_one_i = vec![0x3c00u16; e_cnt * inter];
        let d_sg = ctx.alloc_device(f16_one.len() * 2).unwrap();
        let d_su = ctx.alloc_device(f16_one.len() * 2).unwrap();
        let d_vg = ctx.alloc_device(f16_one_i.len() * 2).unwrap();
        let d_vu = ctx.alloc_device(f16_one_i.len() * 2).unwrap();
        let d_sd = ctx.alloc_device(f16_one_i.len() * 2).unwrap();
        let d_vd = ctx.alloc_device(f16_one.len() * 2).unwrap();
        let x_bf16: Vec<u16> = (0..rows * dims)
            .map(|i| f32_to_bf16((((i * 29 + 7) % 100) as f32 - 50.0) * 0.02))
            .collect();
        let d_x2 = ctx.alloc_device(x_bf16.len() * 2).unwrap();
        let d_x1 = ctx.alloc_device(dims * 2).unwrap();
        unsafe {
            stream.htod_async(d_gt.ptr(), gt_ptrs.as_ptr() as *const u8, e_cnt * 8).unwrap();
            stream.htod_async(d_ut.ptr(), ut_ptrs.as_ptr() as *const u8, e_cnt * 8).unwrap();
            stream.htod_async(d_dt.ptr(), dt_ptrs.as_ptr() as *const u8, e_cnt * 8).unwrap();
            stream.htod_async(d_k2.ptr(), k2_i32.as_ptr() as *const u8, e_cnt * 4).unwrap();
            stream.htod_async(d_sg.ptr(), f16_one.as_ptr() as *const u8, f16_one.len() * 2).unwrap();
            stream.htod_async(d_su.ptr(), f16_one.as_ptr() as *const u8, f16_one.len() * 2).unwrap();
            stream.htod_async(d_vg.ptr(), f16_one_i.as_ptr() as *const u8, f16_one_i.len() * 2).unwrap();
            stream.htod_async(d_vu.ptr(), f16_one_i.as_ptr() as *const u8, f16_one_i.len() * 2).unwrap();
            stream.htod_async(d_sd.ptr(), f16_one_i.as_ptr() as *const u8, f16_one_i.len() * 2).unwrap();
            stream.htod_async(d_vd.ptr(), f16_one.as_ptr() as *const u8, f16_one.len() * 2).unwrap();
            stream.htod_async(d_x2.ptr(), x_bf16.as_ptr() as *const u8, x_bf16.len() * 2).unwrap();
            stream.htod_async(d_x1.ptr(), x_bf16[dims..].as_ptr() as *const u8, dims * 2).unwrap();
        }
        let view = Exl3ExpertsView {
            experts: e_cnt,
            dims,
            inter,
            inters: None,
            gt_ptrs: d_gt.ptr(),
            ut_ptrs: d_ut.ptr(),
            dt_ptrs: d_dt.ptr(),
            k2_g: d_k2.ptr(),
            k2_u: d_k2.ptr(),
            k2_d: d_k2.ptr(),
            suh_g: d_sg.ptr(),
            suh_u: d_su.ptr(),
            svh_g: d_vg.ptr(),
            svh_u: d_vu.ptr(),
            suh_d: d_sd.ptr(),
            svh_d: d_vd.ptr(),
            codebook: Codebook::Mcg,
            swiglu_limit: 0.0,
            up_limit: 0.0,
            act_mode: 1,
        };
        let sc2 = Exl3MoeScratch::alloc(&ctx, rows, top_k, dims, inter, 4).unwrap();
        let sc1 = Exl3MoeScratch::alloc(&ctx, 1, top_k, dims, inter, 4).unwrap();
        let d_m2 = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_m1 = ctx.alloc_device(top_k * 4).unwrap();
        let d_w1 = ctx.alloc_device(top_k * 4).unwrap();
        let d_out2 = ctx.alloc_device(rows * dims * 4).unwrap();
        let d_out1 = ctx.alloc_device(dims * 4).unwrap();

        ops.route_remap_group_calibrated(
            &stream, d_l2.ptr(), e_cnt, d_map.ptr(), d_m2.ptr(), d_w2.ptr(),
            sc2.uids.ptr(), sc2.ucount.ptr(), sc2.members.ptr(), 0,
            rows, e_cnt, top_k, e_cnt, norm_k,
        )
        .unwrap();
        exl3.run_moe_ext_pregrouped(
            &stream, &view, &sc2, d_x2.ptr(), dims, InputDType::Bf16,
            d_m2.ptr(), d_w2.ptr(), d_out2.ptr(), rows, top_k, true, rows * top_k, false,
        )
        .unwrap();

        ops.route_remap_group_calibrated(
            &stream, d_l1.ptr(), e_cnt, d_map.ptr(), d_m1.ptr(), d_w1.ptr(),
            sc1.uids.ptr(), sc1.ucount.ptr(), sc1.members.ptr(), 0,
            1, e_cnt, top_k, e_cnt, norm_k,
        )
        .unwrap();
        exl3.run_moe_ext_pregrouped(
            &stream, &view, &sc1, d_x1.ptr(), dims, InputDType::Bf16,
            d_m1.ptr(), d_w1.ptr(), d_out1.ptr(), 1, top_k, true, top_k, false,
        )
        .unwrap();

        let mut out2 = vec![0.0f32; rows * dims];
        let mut out1 = vec![0.0f32; dims];
        unsafe {
            stream.dtoh_async(out2.as_mut_ptr() as *mut u8, d_out2.ptr(), out2.len() * 4).unwrap();
            stream.dtoh_async(out1.as_mut_ptr() as *mut u8, d_out1.ptr(), out1.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();

        assert!(out2[..dims].iter().all(|&v| v == 0.0), "all-NaN row 0 must emit exact zeros");
        for d in 0..dims {
            assert!(
                (out2[dims + d] - out1[d]).abs() <= 1e-5,
                "neighbor finite row corrupted at d={d}: mixed={} alone={}",
                out2[dims + d],
                out1[d]
            );
        }
    }

    #[test]
    fn gpu_hybridspec_gdn_verify_wy_and_multi_commit_parity() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();

        let nh_k = 2usize;
        let nh_v = 4usize;
        let key_dim = nh_k * 128;
        let val_dim = nh_v * 128;
        let c_dim = 2 * key_dim + val_dim;
        let in_stride = c_dim + val_dim; // matches Qwen3.5 qkvz_stride
        let ab_stride = 2 * nh_v;
        let s_elems = nh_v * 128 * 128;

        let mut rng: u64 = 0x51A7_1234_9876_CAFE;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };

        // Test rows across single-step, verify widths, exact chunk boundary (16), and multi-chunk (20).
        for &rows in &[1usize, 2, 4, 8, 16, 20] {
            let s_init: Vec<f32> = (0..s_elems).map(|_| next_f() * 0.25).collect();
            let qkv_conv: Vec<u16> = (0..rows * c_dim).map(|_| f32_to_bf16(next_f() * 0.8)).collect();
            let mut ab: Vec<f32> = (0..rows * ab_stride).map(|_| next_f() * 1.5).collect();
            let a_log: Vec<f32> = (0..nh_v).map(|_| next_f() * 0.5).collect();
            let dt_bias: Vec<f32> = (0..nh_v).map(|_| next_f() * 0.5).collect();
            // Inject extreme decay on step 0 followed by gentle decay on step 1 (tests zero cancellation!).
            if rows >= 2 {
                ab[0] = 800.0; // huge positive a -> very negative g_0
                ab[ab_stride] = -20.0; // tiny softplus -> gentle g_1
            }

            let d_qkv = ctx.alloc_device(qkv_conv.len() * 2).unwrap();
            let d_ab = ctx.alloc_device(ab.len() * 4).unwrap();
            let d_alog = ctx.alloc_device(a_log.len() * 4).unwrap();
            let d_dt = ctx.alloc_device(dt_bias.len() * 4).unwrap();
            let d_s_ref = ctx.alloc_device(s_elems * 4).unwrap();
            let d_s_ro = ctx.alloc_device(s_elems * 4).unwrap();
            let d_s_rw = ctx.alloc_device(s_elems * 4).unwrap();
            let d_o_ref = ctx.alloc_device(rows * val_dim * 4).unwrap();
            let d_o_ro = ctx.alloc_device(rows * val_dim * 4).unwrap();
            let d_o_rw = ctx.alloc_device(rows * val_dim * 4).unwrap();

            unsafe {
                stream.htod_async(d_qkv.ptr(), qkv_conv.as_ptr() as *const u8, qkv_conv.len() * 2).unwrap();
                stream.htod_async(d_ab.ptr(), ab.as_ptr() as *const u8, ab.len() * 4).unwrap();
                stream.htod_async(d_alog.ptr(), a_log.as_ptr() as *const u8, a_log.len() * 4).unwrap();
                stream.htod_async(d_dt.ptr(), dt_bias.as_ptr() as *const u8, dt_bias.len() * 4).unwrap();
                stream.htod_async(d_s_ref.ptr(), s_init.as_ptr() as *const u8, s_elems * 4).unwrap();
                stream.htod_async(d_s_ro.ptr(), s_init.as_ptr() as *const u8, s_elems * 4).unwrap();
                stream.htod_async(d_s_rw.ptr(), s_init.as_ptr() as *const u8, s_elems * 4).unwrap();
            }

            let a_ptr = d_ab.ptr();
            let b_ptr = d_ab.at(nh_v * 4);
            ops.gdn_step_strided(
                &stream, d_qkv.ptr(), a_ptr, b_ptr, d_alog.ptr(), d_dt.ptr(),
                d_s_ref.ptr(), d_s_ref.ptr(), d_o_ref.ptr(), rows, nh_k, nh_v, ab_stride,
            ).unwrap();
            ops.gdn_verify_wy(
                &stream, d_qkv.ptr(), a_ptr, b_ptr, d_alog.ptr(), d_dt.ptr(),
                d_s_ro.ptr(), 0, d_o_ro.ptr(), rows, nh_k, nh_v, ab_stride, 0,
            ).unwrap();
            ops.gdn_verify_wy(
                &stream, d_qkv.ptr(), a_ptr, b_ptr, d_alog.ptr(), d_dt.ptr(),
                d_s_rw.ptr(), d_s_rw.ptr(), d_o_rw.ptr(), rows, nh_k, nh_v, ab_stride, 0,
            ).unwrap();

            let mut o_ref = vec![0.0f32; rows * val_dim];
            let mut o_ro = vec![0.0f32; rows * val_dim];
            let mut o_rw = vec![0.0f32; rows * val_dim];
            let mut s_ref = vec![0.0f32; s_elems];
            let mut s_ro = vec![0.0f32; s_elems];
            let mut s_rw = vec![0.0f32; s_elems];
            unsafe {
                stream.dtoh_async(o_ref.as_mut_ptr() as *mut u8, d_o_ref.ptr(), o_ref.len() * 4).unwrap();
                stream.dtoh_async(o_ro.as_mut_ptr() as *mut u8, d_o_ro.ptr(), o_ro.len() * 4).unwrap();
                stream.dtoh_async(o_rw.as_mut_ptr() as *mut u8, d_o_rw.ptr(), o_rw.len() * 4).unwrap();
                stream.dtoh_async(s_ref.as_mut_ptr() as *mut u8, d_s_ref.ptr(), s_elems * 4).unwrap();
                stream.dtoh_async(s_ro.as_mut_ptr() as *mut u8, d_s_ro.ptr(), s_elems * 4).unwrap();
                stream.dtoh_async(s_rw.as_mut_ptr() as *mut u8, d_s_rw.ptr(), s_elems * 4).unwrap();
            }
            stream.synchronize().unwrap();

            // Read-only verify must leave s_in bit-exact untouched!
            assert_eq!(s_ro, s_init, "gdn_verify_wy mutated s_in when s_out == 0 (rows={rows})");

            let max_o_ro = o_ref.iter().zip(&o_ro).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_o_rw = o_ref.iter().zip(&o_rw).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_s_rw = s_ref.iter().zip(&s_rw).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_o_ro < 1e-5, "gdn_verify_wy(ro) out max_abs={max_o_ro} at rows={rows}");
            assert!(max_o_rw < 1e-5, "gdn_verify_wy(rw) out max_abs={max_o_rw} at rows={rows}");
            assert!(max_s_rw < 1e-5, "gdn_verify_wy(rw) state max_abs={max_s_rw} at rows={rows}");
        }

        // Multi-layer fused conv1d_commit_multi + gdn_commit_wy_multi across 4 layers + ctrl_ptr.
        let num_layers = 4usize;
        for &(rows, ctrl_override) in &[(1usize, None), (2, None), (3, None), (8, None), (16, None), (20, None), (8, Some(0i32)), (8, Some(5i32))] {
            let eff_rows = ctrl_override.map_or(rows, |v| v as usize);
            let alloc_rows = rows.max(eff_rows).max(1);

            let mut d_raws = Vec::new();
            let mut d_convs_ref = Vec::new();
            let mut d_convs_multi = Vec::new();
            let mut d_qkv_convs = Vec::new();
            let mut d_abs = Vec::new();
            let mut d_alogs = Vec::new();
            let mut d_dts = Vec::new();
            let mut d_s_refs = Vec::new();
            let mut d_s_multis = Vec::new();
            let mut d_s_exacts = Vec::new();
            let mut descs = Vec::new();
            let mut descs_exact = Vec::new();

            for _ in 0..num_layers {
                let raw: Vec<u16> = (0..alloc_rows * in_stride).map(|_| f32_to_bf16(next_f())).collect();
                let conv_init: Vec<u16> = (0..3 * c_dim).map(|_| f32_to_bf16(next_f())).collect();
                let qkv_conv: Vec<u16> = (0..alloc_rows * c_dim).map(|_| f32_to_bf16(next_f() * 0.7)).collect();
                let ab: Vec<f32> = (0..alloc_rows * ab_stride).map(|_| next_f() * 1.2).collect();
                let a_log: Vec<f32> = (0..nh_v).map(|_| next_f() * 0.5).collect();
                let dt_bias: Vec<f32> = (0..nh_v).map(|_| next_f() * 0.5).collect();
                let s_init: Vec<f32> = (0..s_elems).map(|_| next_f() * 0.25).collect();

                let d_raw = ctx.alloc_device(raw.len() * 2).unwrap();
                let d_cr = ctx.alloc_device(conv_init.len() * 2).unwrap();
                let d_cm = ctx.alloc_device(conv_init.len() * 2).unwrap();
                let d_qc = ctx.alloc_device(qkv_conv.len() * 2).unwrap();
                let d_ab = ctx.alloc_device(ab.len() * 4).unwrap();
                let d_al = ctx.alloc_device(a_log.len() * 4).unwrap();
                let d_dt = ctx.alloc_device(dt_bias.len() * 4).unwrap();
                let d_sr = ctx.alloc_device(s_elems * 4).unwrap();
                let d_sm = ctx.alloc_device(s_elems * 4).unwrap();
                let d_se = ctx.alloc_device(s_elems * 4).unwrap();
                unsafe {
                    stream.htod_async(d_raw.ptr(), raw.as_ptr() as *const u8, raw.len() * 2).unwrap();
                    stream.htod_async(d_cr.ptr(), conv_init.as_ptr() as *const u8, conv_init.len() * 2).unwrap();
                    stream.htod_async(d_cm.ptr(), conv_init.as_ptr() as *const u8, conv_init.len() * 2).unwrap();
                    stream.htod_async(d_qc.ptr(), qkv_conv.as_ptr() as *const u8, qkv_conv.len() * 2).unwrap();
                    stream.htod_async(d_ab.ptr(), ab.as_ptr() as *const u8, ab.len() * 4).unwrap();
                    stream.htod_async(d_al.ptr(), a_log.as_ptr() as *const u8, a_log.len() * 4).unwrap();
                    stream.htod_async(d_dt.ptr(), dt_bias.as_ptr() as *const u8, dt_bias.len() * 4).unwrap();
                    stream.htod_async(d_sr.ptr(), s_init.as_ptr() as *const u8, s_elems * 4).unwrap();
                    stream.htod_async(d_sm.ptr(), s_init.as_ptr() as *const u8, s_elems * 4).unwrap();
                    stream.htod_async(d_se.ptr(), s_init.as_ptr() as *const u8, s_elems * 4).unwrap();
                }
                descs.push(GdnCommitLayerDesc {
                    qkv_raw: d_raw.ptr(),
                    conv_state: d_cm.ptr(),
                    qkv_conv: d_qc.ptr(),
                    a_f32: d_ab.ptr(),
                    b_f32: d_ab.at(nh_v * 4),
                    a_log: d_al.ptr(),
                    dt_bias: d_dt.ptr(),
                    s_io: d_sm.ptr(),
                });
                descs_exact.push(GdnCommitLayerDesc {
                    qkv_raw: d_raw.ptr(),
                    conv_state: d_cm.ptr(),
                    qkv_conv: d_qc.ptr(),
                    a_f32: d_ab.ptr(),
                    b_f32: d_ab.at(nh_v * 4),
                    a_log: d_al.ptr(),
                    dt_bias: d_dt.ptr(),
                    s_io: d_se.ptr(),
                });
                d_raws.push(d_raw);
                d_convs_ref.push(d_cr);
                d_convs_multi.push(d_cm);
                d_qkv_convs.push(d_qc);
                d_abs.push(d_ab);
                d_alogs.push(d_al);
                d_dts.push(d_dt);
                d_s_refs.push(d_sr);
                d_s_multis.push(d_sm);
                d_s_exacts.push(d_se);
            }

            let d_descs = ctx.alloc_device(descs.len() * std::mem::size_of::<GdnCommitLayerDesc>()).unwrap();
            let d_descs_exact = ctx.alloc_device(descs_exact.len() * std::mem::size_of::<GdnCommitLayerDesc>()).unwrap();
            let d_ctrl = ctx.alloc_device(8 * 4).unwrap();
            let ctrl_ptr = if let Some(ov) = ctrl_override {
                let ctrl = [0i32, 0, 0, 0, ov, 0, 0, 0];
                unsafe {
                    stream.htod_async(d_ctrl.ptr(), ctrl.as_ptr() as *const u8, 32).unwrap();
                }
                d_ctrl.ptr()
            } else {
                0
            };
            unsafe {
                stream.htod_async(
                    d_descs.ptr(),
                    descs.as_ptr() as *const u8,
                    descs.len() * std::mem::size_of::<GdnCommitLayerDesc>(),
                ).unwrap();
                stream.htod_async(
                    d_descs_exact.ptr(),
                    descs_exact.as_ptr() as *const u8,
                    descs_exact.len() * std::mem::size_of::<GdnCommitLayerDesc>(),
                ).unwrap();
            }

            for li in 0..num_layers {
                ops.conv1d_commit_strided_ctrl(
                    &stream, d_raws[li].ptr(), d_convs_ref[li].ptr(), rows, c_dim, in_stride, ctrl_ptr,
                ).unwrap();
                ops.gdn_step_strided_ctrl(
                    &stream, d_qkv_convs[li].ptr(), d_abs[li].ptr(), d_abs[li].at(nh_v * 4),
                    d_alogs[li].ptr(), d_dts[li].ptr(), d_s_refs[li].ptr(), d_s_refs[li].ptr(),
                    0, rows, nh_k, nh_v, ab_stride, ctrl_ptr,
                ).unwrap();
            }
            ops.conv1d_commit_multi(&stream, d_descs.ptr(), num_layers, rows, c_dim, in_stride, ctrl_ptr).unwrap();
            ops.gdn_commit_wy_multi(&stream, d_descs.ptr(), num_layers, rows, nh_k, nh_v, ab_stride, ctrl_ptr).unwrap();
            ops.gdn_commit_exact_multi(&stream, d_descs_exact.ptr(), num_layers, rows, nh_k, nh_v, ab_stride, ctrl_ptr).unwrap();
            stream.synchronize().unwrap();

            for li in 0..num_layers {
                let mut c_ref = vec![0u16; 3 * c_dim];
                let mut c_mul = vec![0u16; 3 * c_dim];
                let mut s_ref = vec![0.0f32; s_elems];
                let mut s_mul = vec![0.0f32; s_elems];
                let mut s_ex = vec![0.0f32; s_elems];
                unsafe {
                    stream.dtoh_async(c_ref.as_mut_ptr() as *mut u8, d_convs_ref[li].ptr(), c_ref.len() * 2).unwrap();
                    stream.dtoh_async(c_mul.as_mut_ptr() as *mut u8, d_convs_multi[li].ptr(), c_mul.len() * 2).unwrap();
                    stream.dtoh_async(s_ref.as_mut_ptr() as *mut u8, d_s_refs[li].ptr(), s_elems * 4).unwrap();
                    stream.dtoh_async(s_mul.as_mut_ptr() as *mut u8, d_s_multis[li].ptr(), s_elems * 4).unwrap();
                    stream.dtoh_async(s_ex.as_mut_ptr() as *mut u8, d_s_exacts[li].ptr(), s_elems * 4).unwrap();
                }
                stream.synchronize().unwrap();
                assert_eq!(c_mul, c_ref, "conv1d_commit_multi mismatch layer={li} rows={rows} ctrl={ctrl_override:?}");
                let ref_bits: Vec<u32> = s_ref.iter().map(|v| v.to_bits()).collect();
                let ex_bits: Vec<u32> = s_ex.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    ex_bits, ref_bits,
                    "gdn_commit_exact_multi must match gdn_step bit-for-bit layer={li} rows={rows} ctrl={ctrl_override:?}"
                );
                let max_s = s_ref.iter().zip(&s_mul).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(
                    max_s < 1e-5,
                    "gdn_commit_wy_multi state max_abs={max_s} layer={li} rows={rows} ctrl={ctrl_override:?}"
                );
            }
        }

        // Multi-chunk read-only verify (`gdn_step(..., s_out=0)`) + `gdn_commit_exact_multi`
        // must stay 0-ULP bit-exact to 1-row serial `gdn_step` across consecutive partial & full commits!
        let total_toks = 24usize;
        let qkv_all: Vec<u16> = (0..total_toks * c_dim).map(|_| f32_to_bf16(next_f() * 0.7)).collect();
        let ab_all: Vec<f32> = (0..total_toks * ab_stride).map(|_| next_f() * 1.1).collect();
        let a_log: Vec<f32> = (0..nh_v).map(|_| next_f() * 0.5).collect();
        let dt_bias: Vec<f32> = (0..nh_v).map(|_| next_f() * 0.5).collect();
        let s_init: Vec<f32> = (0..s_elems).map(|_| next_f() * 0.25).collect();

        let d_qkv_all = ctx.alloc_device(qkv_all.len() * 2).unwrap();
        let d_ab_all = ctx.alloc_device(ab_all.len() * 4).unwrap();
        let d_al = ctx.alloc_device(a_log.len() * 4).unwrap();
        let d_dt = ctx.alloc_device(dt_bias.len() * 4).unwrap();
        let d_s_serial = ctx.alloc_device(s_elems * 4).unwrap();
        let d_s_serial_alt = ctx.alloc_device(s_elems * 4).unwrap();
        let d_s_spec = ctx.alloc_device(s_elems * 4).unwrap();
        let d_o_serial = ctx.alloc_device(total_toks * val_dim * 4).unwrap();
        let d_o_spec = ctx.alloc_device(total_toks * val_dim * 4).unwrap();
        let d_desc_one = ctx.alloc_device(std::mem::size_of::<GdnCommitLayerDesc>()).unwrap();
        unsafe {
            stream.htod_async(d_qkv_all.ptr(), qkv_all.as_ptr() as *const u8, qkv_all.len() * 2).unwrap();
            stream.htod_async(d_ab_all.ptr(), ab_all.as_ptr() as *const u8, ab_all.len() * 4).unwrap();
            stream.htod_async(d_al.ptr(), a_log.as_ptr() as *const u8, a_log.len() * 4).unwrap();
            stream.htod_async(d_dt.ptr(), dt_bias.as_ptr() as *const u8, dt_bias.len() * 4).unwrap();
            stream.htod_async(d_s_serial.ptr(), s_init.as_ptr() as *const u8, s_elems * 4).unwrap();
            stream.htod_async(d_s_spec.ptr(), s_init.as_ptr() as *const u8, s_elems * 4).unwrap();
        }
        for t in 0..total_toks {
            let (s_in_p, s_out_p) = if t % 2 == 0 {
                (d_s_serial.ptr(), d_s_serial_alt.ptr())
            } else {
                (d_s_serial_alt.ptr(), d_s_serial.ptr())
            };
            ops.gdn_step_strided(
                &stream,
                d_qkv_all.at(t * c_dim * 2),
                d_ab_all.at(t * ab_stride * 4),
                d_ab_all.at((t * ab_stride + nh_v) * 4),
                d_al.ptr(),
                d_dt.ptr(),
                s_in_p,
                s_out_p,
                d_o_serial.at(t * val_dim * 4),
                1,
                nh_k,
                nh_v,
                ab_stride,
            )
            .unwrap();
        }
        // Replay in speculative chunks (verify 8 keep 3, verify 8 keep 8, verify 6 keep 5, verify 8 keep 8).
        let plan: &[(usize, usize)] = &[(8, 3), (8, 8), (6, 5), (8, 8)];
        let mut cur = 0usize;
        for &(verify_w, keep) in plan {
            let vw = verify_w.min(total_toks - cur);
            ops.gdn_step_strided(
                &stream,
                d_qkv_all.at(cur * c_dim * 2),
                d_ab_all.at(cur * ab_stride * 4),
                d_ab_all.at((cur * ab_stride + nh_v) * 4),
                d_al.ptr(),
                d_dt.ptr(),
                d_s_spec.ptr(),
                0,
                d_o_spec.at(cur * val_dim * 4),
                vw,
                nh_k,
                nh_v,
                ab_stride,
            )
            .unwrap();
            let desc = GdnCommitLayerDesc {
                qkv_raw: 0,
                conv_state: 0,
                qkv_conv: d_qkv_all.at(cur * c_dim * 2),
                a_f32: d_ab_all.at(cur * ab_stride * 4),
                b_f32: d_ab_all.at((cur * ab_stride + nh_v) * 4),
                a_log: d_al.ptr(),
                dt_bias: d_dt.ptr(),
                s_io: d_s_spec.ptr(),
            };
            unsafe {
                stream
                    .htod_async(
                        d_desc_one.ptr(),
                        &desc as *const GdnCommitLayerDesc as *const u8,
                        std::mem::size_of::<GdnCommitLayerDesc>(),
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            ops.gdn_commit_exact_multi(&stream, d_desc_one.ptr(), 1, keep, nh_k, nh_v, ab_stride, 0)
                .unwrap();
            cur += keep;
        }
        assert_eq!(cur, total_toks);
        let mut o_ser = vec![0.0f32; total_toks * val_dim];
        let mut o_spc = vec![0.0f32; total_toks * val_dim];
        let mut s_ser = vec![0.0f32; s_elems];
        let mut s_spc = vec![0.0f32; s_elems];
        unsafe {
            stream.dtoh_async(o_ser.as_mut_ptr() as *mut u8, d_o_serial.ptr(), o_ser.len() * 4).unwrap();
            stream.dtoh_async(o_spc.as_mut_ptr() as *mut u8, d_o_spec.ptr(), o_spc.len() * 4).unwrap();
            stream.dtoh_async(s_ser.as_mut_ptr() as *mut u8, d_s_serial.ptr(), s_elems * 4).unwrap();
            stream.dtoh_async(s_spc.as_mut_ptr() as *mut u8, d_s_spec.ptr(), s_elems * 4).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(
            o_spc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            o_ser.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "multi-chunk read-only verify + gdn_commit_exact_multi outputs must match 1-row serial bit-for-bit"
        );
        assert_eq!(
            s_spc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s_ser.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "multi-chunk read-only verify + gdn_commit_exact_multi state must match 1-row serial bit-for-bit"
        );
    }

    #[test]
    fn gpu_solospec_bidir_gqa_matches_cpu_ref() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let mut seed = 0x5010_5bec_1234u64;

        let nh_q = 8usize;
        let nh_kv = 2usize;
        let head_dim = 256usize;
        let pos0 = 13usize;
        let rows = 32usize;
        let max_seq = 64usize;
        let total_kv = pos0 + rows;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let qg_stride = nh_q * 512;

        let q_bf16: Vec<u16> = (0..rows * nh_q * head_dim)
            .map(|_| f32_to_bf16(lcg(&mut seed) * 0.5))
            .collect();
        let qg_bf16: Vec<u16> = (0..rows * qg_stride)
            .map(|_| f32_to_bf16(lcg(&mut seed) * 0.5))
            .collect();
        let k_bf16: Vec<u16> = (0..max_seq * nh_kv * head_dim)
            .map(|_| f32_to_bf16(lcg(&mut seed) * 0.5))
            .collect();
        let v_bf16: Vec<u16> = (0..max_seq * nh_kv * head_dim)
            .map(|_| f32_to_bf16(lcg(&mut seed) * 0.5))
            .collect();

        // CPU FP64 bidirectional reference (every row attends to 0..total_kv).
        let groups = nh_q / nh_kv;
        let mut ref_out = vec![0.0f32; rows * nh_q * head_dim];
        for r in 0..rows {
            for h in 0..nh_q {
                let kh = h / groups;
                let mut scores = vec![0.0f64; total_kv];
                let mut m = f64::NEG_INFINITY;
                for t in 0..total_kv {
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        let qv = bf16_to_f32(q_bf16[(r * nh_q + h) * head_dim + d]) as f64;
                        let kv = bf16_to_f32(k_bf16[(t * nh_kv + kh) * head_dim + d]) as f64;
                        dot += qv * kv;
                    }
                    let s = dot * (scale as f64);
                    scores[t] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    *s = (*s - m).exp();
                    sum += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for t in 0..total_kv {
                        let vv = bf16_to_f32(v_bf16[(t * nh_kv + kh) * head_dim + d]) as f64;
                        acc += (scores[t] / sum) * vv;
                    }
                    let g_raw = bf16_to_f32(qg_bf16[r * qg_stride + h * 512 + 256 + d]) as f64;
                    let gate = 1.0 / (1.0 + (-g_raw).exp());
                    ref_out[(r * nh_q + h) * head_dim + d] = (acc * gate) as f32;
                }
            }
        }

        let d_q = ctx.alloc_device(q_bf16.len() * 2).unwrap();
        let d_qg = ctx.alloc_device(qg_bf16.len() * 2).unwrap();
        let d_k = ctx.alloc_device(k_bf16.len() * 2).unwrap();
        let d_v = ctx.alloc_device(v_bf16.len() * 2).unwrap();
        let d_out = ctx.alloc_device(rows * nh_q * head_dim * 2).unwrap();
        let max_splits = 16usize;
        let d_pm = ctx.alloc_device(rows * nh_q * max_splits * 4).unwrap();
        let d_pl = ctx.alloc_device(rows * nh_q * max_splits * 4).unwrap();
        let d_po = ctx.alloc_device(rows * nh_q * max_splits * head_dim * 4).unwrap();
        let ctrl_host: [i32; 8] = [pos0 as i32, 0, 0, 0, rows as i32, 0, 0, 0];
        let d_ctrl = ctx.alloc_device(32).unwrap();
        unsafe {
            stream.htod_async(d_q.ptr(), q_bf16.as_ptr() as *const u8, q_bf16.len() * 2).unwrap();
            stream.htod_async(d_qg.ptr(), qg_bf16.as_ptr() as *const u8, qg_bf16.len() * 2).unwrap();
            stream.htod_async(d_k.ptr(), k_bf16.as_ptr() as *const u8, k_bf16.len() * 2).unwrap();
            stream.htod_async(d_v.ptr(), v_bf16.as_ptr() as *const u8, v_bf16.len() * 2).unwrap();
            stream.htod_async(d_ctrl.ptr(), ctrl_host.as_ptr() as *const u8, 32).unwrap();
        }

        for &(splits, use_ctrl) in &[(1usize, false), (16usize, false), (16usize, true)] {
            let cptr = if use_ctrl { d_ctrl.ptr() } else { 0 };
            let p0_arg = if use_ctrl { 0 } else { pos0 };
            ops.gqa_split_part_ctrl_bidir(
                &stream,
                d_q.ptr(),
                d_k.ptr(),
                d_v.ptr(),
                d_pm.ptr(),
                d_pl.ptr(),
                d_po.ptr(),
                rows,
                nh_q,
                nh_kv,
                splits,
                p0_arg,
                max_seq,
                scale,
                0,
                0,
                splits,
                cptr,
                true,
            )
            .unwrap();
            ops.gqa_split_reduce_gated_strided(
                &stream,
                d_pm.ptr(),
                d_pl.ptr(),
                d_po.ptr(),
                d_qg.ptr(),
                d_out.ptr(),
                rows,
                nh_q,
                splits,
                qg_stride,
            )
            .unwrap();
            let mut got_bf16 = vec![0u16; rows * nh_q * head_dim];
            unsafe {
                stream
                    .dtoh_async(got_bf16.as_mut_ptr() as *mut u8, d_out.ptr(), got_bf16.len() * 2)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let got: Vec<f32> = got_bf16.into_iter().map(bf16_to_f32).collect();
            let max_diff = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-3,
                "bidir GQA (splits={splits}, ctrl={use_ctrl}) max_diff={max_diff}"
            );
            assert!(
                cos_sim(&got, &ref_out) > 0.99999,
                "bidir GQA (splits={splits}, ctrl={use_ctrl}) cos_sim too low"
            );
        }
    }

    #[test]
    fn gpu_solospec_mask_and_carry_topk8_matches_cpu_ref() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let mut seed = 0xca44_7008u64;

        let rows = 6usize;
        let vocab = 12345usize;
        let mask_id = 777i32;
        let mut logits = vec![0.0f32; rows * vocab];
        for v in &mut logits {
            *v = lcg(&mut seed) * 4.0;
        }
        // Row 0: mask_id is strictly highest -> must be suppressed in mask_logit + argmax.
        logits[mask_id as usize] = 100.0;
        // Row 1: exact ties across multiple threads (>256 apart) + NaN + +Inf + mask_id highest.
        let r1 = vocab;
        logits[r1 + mask_id as usize] = 50.0;
        for &idx in &[10usize, 266, 522, 778, 1034, 1290, 1546, 1802, 2058] {
            logits[r1 + idx] = 9.25;
        }
        logits[r1 + 42] = f32::NAN;
        logits[r1 + 43] = f32::INFINITY;
        logits[r1 + 44] = f32::NEG_INFINITY;
        // Row 2: all -Inf / NaN -> carry fallback to one-hot mask_id.
        for j in 0..vocab {
            logits[2 * vocab + j] = if j % 2 == 0 { f32::NEG_INFINITY } else { f32::NAN };
        }
        // Row 3: only 3 finite non-mask entries.
        for j in 0..vocab {
            logits[3 * vocab + j] = f32::NEG_INFINITY;
        }
        logits[3 * vocab + 500] = 2.0;
        logits[3 * vocab + 1200] = 1.0;
        logits[3 * vocab + 3000] = 3.0;
        logits[3 * vocab + mask_id as usize] = 99.0;

        let d_logits = ctx.alloc_device(logits.len() * 4).unwrap();
        let d_part_v = ctx.alloc_device(rows * 32 * 4).unwrap();
        let d_part_i = ctx.alloc_device(rows * 32 * 4).unwrap();
        let d_argmax = ctx.alloc_device(rows * 4).unwrap();
        let d_cids = ctx.alloc_device(rows * 8 * 4).unwrap();
        let d_cwts = ctx.alloc_device(rows * 8 * 4).unwrap();
        unsafe {
            stream
                .htod_async(d_logits.ptr(), logits.as_ptr() as *const u8, logits.len() * 4)
                .unwrap();
        }

        // Test carry_topk8 starting at row_offset=1 for 5 rows (rows 1..6) BEFORE mutating logits.
        ops.solospec_carry_topk8_f32(
            &stream,
            d_logits.ptr(),
            d_cids.ptr(),
            d_cwts.ptr(),
            5,
            1,
            vocab,
            mask_id,
        )
        .unwrap();
        let mut got_ids = vec![0i32; 5 * 8];
        let mut got_wts = vec![0.0f32; 5 * 8];
        unsafe {
            stream
                .dtoh_async(got_ids.as_mut_ptr() as *mut u8, d_cids.ptr(), got_ids.len() * 4)
                .unwrap();
            stream
                .dtoh_async(got_wts.as_mut_ptr() as *mut u8, d_cwts.ptr(), got_wts.len() * 4)
                .unwrap();
        }
        // Test mask suppression + argmax on all rows.
        ops.solospec_mask_logit_f32(&stream, d_logits.ptr(), rows, vocab, mask_id)
            .unwrap();
        ops.argmax_f32(
            &stream,
            d_logits.ptr(),
            d_part_v.ptr(),
            d_part_i.ptr(),
            d_argmax.ptr(),
            rows,
            vocab,
        )
        .unwrap();
        let mut got_argmax = vec![0i32; rows];
        unsafe {
            stream
                .dtoh_async(got_argmax.as_mut_ptr() as *mut u8, d_argmax.ptr(), rows * 4)
                .unwrap();
        }
        stream.synchronize().unwrap();

        // Check row 0 argmax excluded mask_id.
        assert_ne!(got_argmax[0], mask_id);
        let expected_r0 = (0..vocab)
            .filter(|&i| i as i32 != mask_id)
            .max_by(|&a, &b| {
                logits[a]
                    .total_cmp(&logits[b])
                    .then_with(|| b.cmp(&a))
            })
            .unwrap() as i32;
        assert_eq!(got_argmax[0], expected_r0);

        // Verify carry top-8 against exact CPU reference for rows 1..6.
        for rr in 0..5usize {
            let src_r = rr + 1;
            let row = &logits[src_r * vocab..(src_r + 1) * vocab];
            let mut cands: Vec<(f32, i32)> = row
                .iter()
                .enumerate()
                .filter(|&(i, &v)| i as i32 != mask_id && v.is_finite())
                .map(|(i, &v)| (v, i as i32))
                .collect();
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            cands.truncate(8);
            let ids_slice = &got_ids[rr * 8..(rr + 1) * 8];
            let wts_slice = &got_wts[rr * 8..(rr + 1) * 8];
            if cands.is_empty() {
                assert_eq!(ids_slice, &[mask_id; 8]);
                assert_eq!(wts_slice[0], 1.0);
                for &w in &wts_slice[1..] {
                    assert_eq!(w, 0.0);
                }
            } else {
                let m = cands[0].0;
                let exps: Vec<f32> = cands.iter().map(|&(v, _)| (v - m).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for k in 0..8 {
                    if k < cands.len() {
                        assert_eq!(ids_slice[k], cands[k].1, "row={src_r} k={k}");
                        assert!(
                            (wts_slice[k] - exps[k] / sum).abs() < 1e-6,
                            "row={src_r} k={k} got={} exp={}",
                            wts_slice[k],
                            exps[k] / sum
                        );
                    } else {
                        assert_eq!(ids_slice[k], mask_id, "row={src_r} pad k={k}");
                        assert_eq!(wts_slice[k], 0.0, "row={src_r} pad k={k}");
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_solospec_tree_kernels_match_sequential_ar() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();
        let mut seed = 0x74ee_5010u64;

        // 16-node branching tree with depth up to 6 and multiple siblings/branches.
        let parents: [i32; 16] = [-1, 0, 0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 8, 10, 11, 13];
        let rows = parents.len();
        let mut depths = vec![0i32; rows];
        let mut anc_mask = vec![0u32; rows];
        let mut paths: Vec<Vec<usize>> = Vec::with_capacity(rows);
        for i in 0..rows {
            if parents[i] < 0 {
                depths[i] = 0;
                anc_mask[i] = 1u32 << i;
                paths.push(vec![i]);
            } else {
                let p = parents[i] as usize;
                depths[i] = depths[p] + 1;
                anc_mask[i] = anc_mask[p] | (1u32 << i);
                let mut v = paths[p].clone();
                v.push(i);
                paths.push(v);
            }
        }

        let d_parents = ctx.alloc_device(rows * 4).unwrap();
        let d_depths = ctx.alloc_device(rows * 4).unwrap();
        let d_anc = ctx.alloc_device(rows * 4).unwrap();
        unsafe {
            stream.htod_async(d_parents.ptr(), parents.as_ptr() as *const u8, rows * 4).unwrap();
            stream.htod_async(d_depths.ptr(), depths.as_ptr() as *const u8, rows * 4).unwrap();
            stream.htod_async(d_anc.ptr(), anc_mask.as_ptr() as *const u8, rows * 4).unwrap();
        }

        // --- 1. conv1d_silu_tree + gdn_verify_wy_tree vs sequential branch-by-branch AR ---
        let nh_k = 2usize;
        let nh_v = 4usize;
        let key_dim = nh_k * 128;
        let val_dim = nh_v * 128;
        let c_dim = 2 * key_dim + val_dim;
        let qkvz_stride = c_dim + 64;
        let ab_stride = nh_v + 4;

        let qkv_raw: Vec<u16> = (0..rows * qkvz_stride).map(|_| f32_to_bf16(lcg(&mut seed) * 0.5)).collect();
        let conv_w: Vec<u16> = (0..c_dim * 4).map(|_| f32_to_bf16(lcg(&mut seed) * 0.4)).collect();
        let conv_st0: Vec<u16> = (0..3 * c_dim).map(|_| f32_to_bf16(lcg(&mut seed) * 0.5)).collect();
        let a_f32: Vec<f32> = (0..rows * ab_stride).map(|_| lcg(&mut seed) * 0.8 - 0.3).collect();
        let b_f32: Vec<f32> = (0..rows * ab_stride).map(|_| lcg(&mut seed) * 1.2).collect();
        let a_log: Vec<f32> = (0..nh_v).map(|_| lcg(&mut seed) * 0.4 - 0.6).collect();
        let dt_bias: Vec<f32> = (0..nh_v).map(|_| lcg(&mut seed) * 0.3).collect();
        let s_init: Vec<f32> = (0..nh_v * 128 * 128).map(|_| lcg(&mut seed) * 0.08).collect();

        let d_qkv_raw = ctx.alloc_device(qkv_raw.len() * 2).unwrap();
        let d_conv_w = ctx.alloc_device(conv_w.len() * 2).unwrap();
        let d_conv_st = ctx.alloc_device(conv_st0.len() * 2).unwrap();
        let d_conv_tree = ctx.alloc_device(rows * c_dim * 2).unwrap();
        let d_a = ctx.alloc_device(a_f32.len() * 4).unwrap();
        let d_b = ctx.alloc_device(b_f32.len() * 4).unwrap();
        let d_alog = ctx.alloc_device(a_log.len() * 4).unwrap();
        let d_dtb = ctx.alloc_device(dt_bias.len() * 4).unwrap();
        let d_s0 = ctx.alloc_device(s_init.len() * 4).unwrap();
        let d_gdn_tree = ctx.alloc_device(rows * nh_v * 128 * 4).unwrap();

        unsafe {
            stream.htod_async(d_qkv_raw.ptr(), qkv_raw.as_ptr() as *const u8, qkv_raw.len() * 2).unwrap();
            stream.htod_async(d_conv_w.ptr(), conv_w.as_ptr() as *const u8, conv_w.len() * 2).unwrap();
            stream.htod_async(d_conv_st.ptr(), conv_st0.as_ptr() as *const u8, conv_st0.len() * 2).unwrap();
            stream.htod_async(d_a.ptr(), a_f32.as_ptr() as *const u8, a_f32.len() * 4).unwrap();
            stream.htod_async(d_b.ptr(), b_f32.as_ptr() as *const u8, b_f32.len() * 4).unwrap();
            stream.htod_async(d_alog.ptr(), a_log.as_ptr() as *const u8, a_log.len() * 4).unwrap();
            stream.htod_async(d_dtb.ptr(), dt_bias.as_ptr() as *const u8, dt_bias.len() * 4).unwrap();
            stream.htod_async(d_s0.ptr(), s_init.as_ptr() as *const u8, s_init.len() * 4).unwrap();
        }

        ops.conv1d_silu_tree(
            &stream, d_qkv_raw.ptr(), d_conv_w.ptr(), d_conv_st.ptr(),
            d_conv_tree.ptr(), d_parents.ptr(), rows, c_dim, qkvz_stride,
        ).unwrap();
        ops.gdn_verify_wy_tree(
            &stream, d_conv_tree.ptr(), d_a.ptr(), d_b.ptr(), d_alog.ptr(), d_dtb.ptr(),
            d_s0.ptr(), d_gdn_tree.ptr(), d_parents.ptr(), d_anc.ptr(),
            rows, nh_k, nh_v, ab_stride,
        ).unwrap();

        let mut got_conv_tree = vec![0u16; rows * c_dim];
        let mut got_gdn_tree = vec![0.0f32; rows * nh_v * 128];
        let mut got_conv_st_after = vec![0u16; 3 * c_dim];
        unsafe {
            stream.dtoh_async(got_conv_tree.as_mut_ptr() as *mut u8, d_conv_tree.ptr(), got_conv_tree.len() * 2).unwrap();
            stream.dtoh_async(got_gdn_tree.as_mut_ptr() as *mut u8, d_gdn_tree.ptr(), got_gdn_tree.len() * 4).unwrap();
            stream.dtoh_async(got_conv_st_after.as_mut_ptr() as *mut u8, d_conv_st.ptr(), got_conv_st_after.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        // conv_state must stay untouched.
        assert_eq!(got_conv_st_after, conv_st0);

        // Verify every node by running sequential conv1d_silu + gdn_step along its root-to-node path.
        let d_seq_qkv = ctx.alloc_device(rows * qkvz_stride * 2).unwrap();
        let d_seq_conv = ctx.alloc_device(rows * c_dim * 2).unwrap();
        let d_seq_st = ctx.alloc_device(3 * c_dim * 2).unwrap();
        let d_seq_a = ctx.alloc_device(rows * ab_stride * 4).unwrap();
        let d_seq_b = ctx.alloc_device(rows * ab_stride * 4).unwrap();
        let d_seq_s = ctx.alloc_device(s_init.len() * 4).unwrap();
        let d_seq_out = ctx.alloc_device(rows * nh_v * 128 * 4).unwrap();

        for node in 0..rows {
            let path = &paths[node];
            let plen = path.len();
            let mut p_qkv = vec![0u16; plen * qkvz_stride];
            let mut p_a = vec![0.0f32; plen * ab_stride];
            let mut p_b = vec![0.0f32; plen * ab_stride];
            for (k, &n) in path.iter().enumerate() {
                p_qkv[k * qkvz_stride..(k + 1) * qkvz_stride]
                    .copy_from_slice(&qkv_raw[n * qkvz_stride..(n + 1) * qkvz_stride]);
                p_a[k * ab_stride..(k + 1) * ab_stride]
                    .copy_from_slice(&a_f32[n * ab_stride..(n + 1) * ab_stride]);
                p_b[k * ab_stride..(k + 1) * ab_stride]
                    .copy_from_slice(&b_f32[n * ab_stride..(n + 1) * ab_stride]);
            }
            unsafe {
                stream.htod_async(d_seq_qkv.ptr(), p_qkv.as_ptr() as *const u8, p_qkv.len() * 2).unwrap();
                stream.htod_async(d_seq_st.ptr(), conv_st0.as_ptr() as *const u8, conv_st0.len() * 2).unwrap();
                stream.htod_async(d_seq_a.ptr(), p_a.as_ptr() as *const u8, p_a.len() * 4).unwrap();
                stream.htod_async(d_seq_b.ptr(), p_b.as_ptr() as *const u8, p_b.len() * 4).unwrap();
                stream.htod_async(d_seq_s.ptr(), s_init.as_ptr() as *const u8, s_init.len() * 4).unwrap();
            }
            ops.conv1d_silu_strided(
                &stream, d_seq_qkv.ptr(), d_conv_w.ptr(), d_seq_st.ptr(),
                d_seq_conv.ptr(), plen, c_dim, qkvz_stride, true,
            ).unwrap();
            ops.gdn_step_strided(
                &stream, d_seq_conv.ptr(), d_seq_a.ptr(), d_seq_b.ptr(),
                d_alog.ptr(), d_dtb.ptr(), d_seq_s.ptr(), d_seq_s.ptr(),
                d_seq_out.ptr(), plen, nh_k, nh_v, ab_stride,
            ).unwrap();
            let mut ref_conv = vec![0u16; plen * c_dim];
            let mut ref_gdn = vec![0.0f32; plen * nh_v * 128];
            unsafe {
                stream.dtoh_async(ref_conv.as_mut_ptr() as *mut u8, d_seq_conv.ptr(), ref_conv.len() * 2).unwrap();
                stream.dtoh_async(ref_gdn.as_mut_ptr() as *mut u8, d_seq_out.ptr(), ref_gdn.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(
                &got_conv_tree[node * c_dim..(node + 1) * c_dim],
                &ref_conv[(plen - 1) * c_dim..plen * c_dim],
                "conv1d_silu_tree mismatch at node {node}"
            );
            let got_row = &got_gdn_tree[node * nh_v * 128..(node + 1) * nh_v * 128];
            let ref_row = &ref_gdn[(plen - 1) * nh_v * 128..plen * nh_v * 128];
            let max_diff = got_row.iter().zip(ref_row.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 5e-5, "gdn_verify_wy_tree node {node} max_diff={max_diff}");
            assert!(cos_sim(got_row, ref_row) > 0.999999, "gdn_verify_wy_tree node {node} cos_sim");
        }

        // --- 2. qkv_prep_rope_kv_tree + gqa_split_part_ctrl_tree vs sequential branch AR ---
        let nh_q = 8usize;
        let nh_kv = 2usize;
        let head_dim = 256usize;
        let rotary_dim = 64usize;
        let max_seq = 48usize;
        let pos0 = 20usize;
        let qg_stride = nh_q * 512;
        let kv_stride = nh_kv * 256;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let rope_theta = 10_000_000.0f32;
        let eps = 1e-6f32;

        let qg_raw: Vec<u16> = (0..rows * qg_stride).map(|_| f32_to_bf16(lcg(&mut seed) * 0.5)).collect();
        let k_raw: Vec<u16> = (0..rows * kv_stride).map(|_| f32_to_bf16(lcg(&mut seed) * 0.5)).collect();
        let v_raw: Vec<u16> = (0..rows * kv_stride).map(|_| f32_to_bf16(lcg(&mut seed) * 0.5)).collect();
        let q_nw: Vec<u16> = (0..256).map(|_| f32_to_bf16(lcg(&mut seed) * 0.2)).collect();
        let k_nw: Vec<u16> = (0..256).map(|_| f32_to_bf16(lcg(&mut seed) * 0.2)).collect();
        let kv_init_k: Vec<u16> = (0..max_seq * nh_kv * head_dim).map(|_| f32_to_bf16(lcg(&mut seed) * 0.4)).collect();
        let kv_init_v: Vec<u16> = (0..max_seq * nh_kv * head_dim).map(|_| f32_to_bf16(lcg(&mut seed) * 0.4)).collect();

        let d_qg = ctx.alloc_device(qg_raw.len() * 2).unwrap();
        let d_kr = ctx.alloc_device(k_raw.len() * 2).unwrap();
        let d_vr = ctx.alloc_device(v_raw.len() * 2).unwrap();
        let d_qnw = ctx.alloc_device(q_nw.len() * 2).unwrap();
        let d_knw = ctx.alloc_device(k_nw.len() * 2).unwrap();
        let d_qout = ctx.alloc_device(rows * nh_q * head_dim * 2).unwrap();
        let d_kc = ctx.alloc_device(kv_init_k.len() * 2).unwrap();
        let d_vc = ctx.alloc_device(kv_init_v.len() * 2).unwrap();
        let d_pm = ctx.alloc_device(rows * nh_q * 4 * 4).unwrap();
        let d_pl = ctx.alloc_device(rows * nh_q * 4 * 4).unwrap();
        let d_po = ctx.alloc_device(rows * nh_q * 4 * head_dim * 4).unwrap();
        let d_att_out = ctx.alloc_device(rows * nh_q * head_dim * 2).unwrap();
        let d_ctrl = ctx.alloc_device(32).unwrap();
        let ctrl_host: [i32; 8] = [pos0 as i32, 0, 0, 0, 0, 0, 0, 0];
        unsafe {
            stream.htod_async(d_qg.ptr(), qg_raw.as_ptr() as *const u8, qg_raw.len() * 2).unwrap();
            stream.htod_async(d_kr.ptr(), k_raw.as_ptr() as *const u8, k_raw.len() * 2).unwrap();
            stream.htod_async(d_vr.ptr(), v_raw.as_ptr() as *const u8, v_raw.len() * 2).unwrap();
            stream.htod_async(d_qnw.ptr(), q_nw.as_ptr() as *const u8, q_nw.len() * 2).unwrap();
            stream.htod_async(d_knw.ptr(), k_nw.as_ptr() as *const u8, k_nw.len() * 2).unwrap();
            stream.htod_async(d_kc.ptr(), kv_init_k.as_ptr() as *const u8, kv_init_k.len() * 2).unwrap();
            stream.htod_async(d_vc.ptr(), kv_init_v.as_ptr() as *const u8, kv_init_v.len() * 2).unwrap();
            stream.htod_async(d_ctrl.ptr(), ctrl_host.as_ptr() as *const u8, 32).unwrap();
        }

        // Reference sequential path attention per leaf/node.
        let mut ref_att_by_node = vec![0.0f32; rows * nh_q * head_dim];
        let d_rkc = ctx.alloc_device(kv_init_k.len() * 2).unwrap();
        let d_rvc = ctx.alloc_device(kv_init_v.len() * 2).unwrap();
        let d_rqg = ctx.alloc_device(rows * qg_stride * 2).unwrap();
        let d_rkr = ctx.alloc_device(rows * kv_stride * 2).unwrap();
        let d_rvr = ctx.alloc_device(rows * kv_stride * 2).unwrap();
        let d_rqo = ctx.alloc_device(rows * nh_q * head_dim * 2).unwrap();
        let d_rout = ctx.alloc_device(rows * nh_q * head_dim * 2).unwrap();
        for node in 0..rows {
            let path = &paths[node];
            let plen = path.len();
            let mut pqg = vec![0u16; plen * qg_stride];
            let mut pkr = vec![0u16; plen * kv_stride];
            let mut pvr = vec![0u16; plen * kv_stride];
            for (k, &n) in path.iter().enumerate() {
                pqg[k * qg_stride..(k + 1) * qg_stride].copy_from_slice(&qg_raw[n * qg_stride..(n + 1) * qg_stride]);
                pkr[k * kv_stride..(k + 1) * kv_stride].copy_from_slice(&k_raw[n * kv_stride..(n + 1) * kv_stride]);
                pvr[k * kv_stride..(k + 1) * kv_stride].copy_from_slice(&v_raw[n * kv_stride..(n + 1) * kv_stride]);
            }
            unsafe {
                stream.htod_async(d_rkc.ptr(), kv_init_k.as_ptr() as *const u8, kv_init_k.len() * 2).unwrap();
                stream.htod_async(d_rvc.ptr(), kv_init_v.as_ptr() as *const u8, kv_init_v.len() * 2).unwrap();
                stream.htod_async(d_rqg.ptr(), pqg.as_ptr() as *const u8, pqg.len() * 2).unwrap();
                stream.htod_async(d_rkr.ptr(), pkr.as_ptr() as *const u8, pkr.len() * 2).unwrap();
                stream.htod_async(d_rvr.ptr(), pvr.as_ptr() as *const u8, pvr.len() * 2).unwrap();
            }
            ops.qkv_prep_rope_kv(
                &stream, d_rqg.ptr(), d_rkr.ptr(), d_rvr.ptr(), d_qnw.ptr(), d_knw.ptr(),
                d_rqo.ptr(), d_rkc.ptr(), d_rvc.ptr(), plen, nh_q, nh_kv, rotary_dim,
                pos0, max_seq, rope_theta, eps,
            ).unwrap();
            ops.gqa_split_part(
                &stream, d_rqo.ptr(), d_rkc.ptr(), d_rvc.ptr(), d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                plen, nh_q, nh_kv, 1, pos0, max_seq, scale, 0, 0, 1,
            ).unwrap();
            ops.gqa_split_reduce_gated(
                &stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_rqg.ptr(), d_rout.ptr(),
                plen, nh_q, 1,
            ).unwrap();
            let mut rout_bf16 = vec![0u16; plen * nh_q * head_dim];
            unsafe {
                stream.dtoh_async(rout_bf16.as_mut_ptr() as *mut u8, d_rout.ptr(), rout_bf16.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            let row_start = (plen - 1) * nh_q * head_dim;
            for j in 0..nh_q * head_dim {
                ref_att_by_node[node * nh_q * head_dim + j] = bf16_to_f32(rout_bf16[row_start + j]);
            }
        }

        for &(splits, use_ctrl) in &[(1usize, false), (4usize, true)] {
            let ctrl = if use_ctrl { d_ctrl.ptr() } else { 0 };
            let p0_arg = if use_ctrl { 0 } else { pos0 };
            ops.qkv_prep_rope_kv_tree(
                &stream, d_qg.ptr(), d_kr.ptr(), d_vr.ptr(), d_qnw.ptr(), d_knw.ptr(),
                d_qout.ptr(), d_kc.ptr(), d_vc.ptr(), rows, nh_q, nh_kv, rotary_dim,
                p0_arg, max_seq, rope_theta, eps, qg_stride, kv_stride, ctrl, 0, d_depths.ptr(),
            ).unwrap();
            ops.gqa_split_part_ctrl_tree(
                &stream, d_qout.ptr(), d_kc.ptr(), d_vc.ptr(), d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                rows, nh_q, nh_kv, splits, p0_arg, max_seq, scale, 0, 0, splits, ctrl, false, d_anc.ptr(),
            ).unwrap();
            ops.gqa_split_reduce_gated(
                &stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_qg.ptr(), d_att_out.ptr(),
                rows, nh_q, splits,
            ).unwrap();
            let mut got_bf16 = vec![0u16; rows * nh_q * head_dim];
            unsafe {
                stream.dtoh_async(got_bf16.as_mut_ptr() as *mut u8, d_att_out.ptr(), got_bf16.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            let got: Vec<f32> = got_bf16.into_iter().map(bf16_to_f32).collect();
            let max_diff = got.iter().zip(ref_att_by_node.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 5e-3, "tree GQA (splits={splits}, ctrl={use_ctrl}) max_diff={max_diff}");
            assert!(cos_sim(&got, &ref_att_by_node) > 0.99999);
        }

        // --- 3. gather_tree_verify_multi + kv_compact_tree (with ring wraparound!) ---
        let acc_path: [i32; 6] = [0, 1, 3, 6, 10, 13];
        let acc_len = acc_path.len();
        let d_acc = ctx.alloc_device(acc_len * 4).unwrap();
        let desc = GdnCommitLayerDesc {
            qkv_raw: d_qkv_raw.ptr(),
            conv_state: d_conv_st.ptr(),
            qkv_conv: d_conv_tree.ptr(),
            a_f32: d_a.ptr(),
            b_f32: d_b.ptr(),
            a_log: d_alog.ptr(),
            dt_bias: d_dtb.ptr(),
            s_io: d_s0.ptr(),
        };
        let d_descs = ctx.alloc_device(std::mem::size_of::<GdnCommitLayerDesc>()).unwrap();
        // Compact KV at pos0 = max_seq - 4 so slots wrap around max_seq!
        let wrap_pos0 = max_seq - 4;
        ops.qkv_prep_rope_kv_tree(
            &stream, d_qg.ptr(), d_kr.ptr(), d_vr.ptr(), d_qnw.ptr(), d_knw.ptr(),
            d_qout.ptr(), d_kc.ptr(), d_vc.ptr(), rows, nh_q, nh_kv, rotary_dim,
            wrap_pos0, max_seq, rope_theta, eps, qg_stride, kv_stride, 0, 0, d_depths.ptr(),
        ).unwrap();
        let mut kc_before = vec![0u16; max_seq * nh_kv * head_dim];
        let mut vc_before = vec![0u16; max_seq * nh_kv * head_dim];
        let k_ptrs: [u64; 1] = [d_kc.ptr()];
        let v_ptrs: [u64; 1] = [d_vc.ptr()];
        let d_kptrs = ctx.alloc_device(8).unwrap();
        let d_vptrs = ctx.alloc_device(8).unwrap();
        unsafe {
            stream.dtoh_async(kc_before.as_mut_ptr() as *mut u8, d_kc.ptr(), kc_before.len() * 2).unwrap();
            stream.dtoh_async(vc_before.as_mut_ptr() as *mut u8, d_vc.ptr(), vc_before.len() * 2).unwrap();
            stream.htod_async(d_acc.ptr(), acc_path.as_ptr() as *const u8, acc_len * 4).unwrap();
            stream.htod_async(d_descs.ptr(), &desc as *const _ as *const u8, std::mem::size_of::<GdnCommitLayerDesc>()).unwrap();
            stream.htod_async(d_kptrs.ptr(), k_ptrs.as_ptr() as *const u8, 8).unwrap();
            stream.htod_async(d_vptrs.ptr(), v_ptrs.as_ptr() as *const u8, 8).unwrap();
        }
        ops.gather_tree_verify_multi(
            &stream, d_descs.ptr(), d_acc.ptr(), 1, acc_len, qkvz_stride, c_dim, ab_stride,
        ).unwrap();
        ops.kv_compact_tree(
            &stream, d_kptrs.ptr(), d_vptrs.ptr(), d_acc.ptr(), 1, acc_len, wrap_pos0, max_seq, nh_kv,
        ).unwrap();
        let mut qkv_after = vec![0u16; rows * qkvz_stride];
        let mut conv_after = vec![0u16; rows * c_dim];
        let mut a_after = vec![0.0f32; rows * ab_stride];
        let mut kc_after = vec![0u16; max_seq * nh_kv * head_dim];
        let mut vc_after = vec![0u16; max_seq * nh_kv * head_dim];
        unsafe {
            stream.dtoh_async(qkv_after.as_mut_ptr() as *mut u8, d_qkv_raw.ptr(), qkv_after.len() * 2).unwrap();
            stream.dtoh_async(conv_after.as_mut_ptr() as *mut u8, d_conv_tree.ptr(), conv_after.len() * 2).unwrap();
            stream.dtoh_async(a_after.as_mut_ptr() as *mut u8, d_a.ptr(), a_after.len() * 4).unwrap();
            stream.dtoh_async(kc_after.as_mut_ptr() as *mut u8, d_kc.ptr(), kc_after.len() * 2).unwrap();
            stream.dtoh_async(vc_after.as_mut_ptr() as *mut u8, d_vc.ptr(), vc_after.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        for (k, &src) in acc_path.iter().enumerate() {
            let s = src as usize;
            assert_eq!(&qkv_after[k * qkvz_stride..(k + 1) * qkvz_stride], &qkv_raw[s * qkvz_stride..(s + 1) * qkvz_stride]);
            assert_eq!(&conv_after[k * c_dim..(k + 1) * c_dim], &got_conv_tree[s * c_dim..(s + 1) * c_dim]);
            assert_eq!(&a_after[k * ab_stride..(k + 1) * ab_stride], &a_f32[s * ab_stride..(s + 1) * ab_stride]);
            let dst_slot = (wrap_pos0 + k) % max_seq;
            let src_slot = (wrap_pos0 + s) % max_seq;
            let stride = nh_kv * head_dim;
            assert_eq!(&kc_after[dst_slot * stride..(dst_slot + 1) * stride], &kc_before[src_slot * stride..(src_slot + 1) * stride]);
            assert_eq!(&vc_after[dst_slot * stride..(dst_slot + 1) * stride], &vc_before[src_slot * stride..(src_slot + 1) * stride]);
        }

        // --- 4. solospec_topk20_logp_f32 + solospec_carry_topk8_indexed_f32 ---
        let vocab = 4096usize;
        let mask_id = 333i32;
        let n_lrows = 5usize;
        let mut logits = vec![0.0f32; n_lrows * vocab];
        for v in &mut logits {
            *v = lcg(&mut seed) * 5.0;
        }
        logits[vocab + mask_id as usize] = 50.0; // must be ignored in both topk20 and carry
        for &idx in &[12usize, 268, 524, 780, 1036] {
            logits[2 * vocab + idx] = 11.5; // exact tie -> lowest id first
        }
        logits[2 * vocab + 99] = f32::NAN;
        logits[2 * vocab + 100] = f32::INFINITY;

        let d_logits = ctx.alloc_device(logits.len() * 4).unwrap();
        let d_t20_ids = ctx.alloc_device(4 * 20 * 4).unwrap();
        let d_t20_lp = ctx.alloc_device(4 * 20 * 4).unwrap();
        let d_src_rows = ctx.alloc_device(3 * 4).unwrap();
        let d_cids = ctx.alloc_device(3 * 8 * 4).unwrap();
        let d_cwts = ctx.alloc_device(3 * 8 * 4).unwrap();
        let src_rows_h: [i32; 3] = [4, 1, 2];
        unsafe {
            stream.htod_async(d_logits.ptr(), logits.as_ptr() as *const u8, logits.len() * 4).unwrap();
            stream.htod_async(d_src_rows.ptr(), src_rows_h.as_ptr() as *const u8, 12).unwrap();
        }
        ops.solospec_topk20_logp_f32(&stream, d_logits.ptr(), d_t20_ids.ptr(), d_t20_lp.ptr(), 4, 1, vocab, mask_id).unwrap();
        ops.solospec_carry_topk8_indexed_f32(
            &stream, d_logits.ptr(), d_cids.ptr(), d_cwts.ptr(), 3, 0, vocab, mask_id, d_src_rows.ptr(),
        ).unwrap();
        let mut got_t20_ids = vec![0i32; 4 * 20];
        let mut got_t20_lp = vec![0.0f32; 4 * 20];
        let mut got_cids = vec![0i32; 3 * 8];
        let mut got_cwts = vec![0.0f32; 3 * 8];
        unsafe {
            stream.dtoh_async(got_t20_ids.as_mut_ptr() as *mut u8, d_t20_ids.ptr(), got_t20_ids.len() * 4).unwrap();
            stream.dtoh_async(got_t20_lp.as_mut_ptr() as *mut u8, d_t20_lp.ptr(), got_t20_lp.len() * 4).unwrap();
            stream.dtoh_async(got_cids.as_mut_ptr() as *mut u8, d_cids.ptr(), got_cids.len() * 4).unwrap();
            stream.dtoh_async(got_cwts.as_mut_ptr() as *mut u8, d_cwts.ptr(), got_cwts.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();

        for rr in 0..4usize {
            let row = &logits[(rr + 1) * vocab..(rr + 2) * vocab];
            let mut cands: Vec<(f32, i32)> = row.iter().enumerate()
                .filter(|&(i, &v)| i as i32 != mask_id && v.is_finite())
                .map(|(i, &v)| (v, i as i32))
                .collect();
            let m = cands.iter().map(|&(v, _)| v).fold(f32::NEG_INFINITY, f32::max);
            let lse = m + cands.iter().map(|&(v, _)| (v - m).exp()).sum::<f32>().ln();
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for k in 0..20 {
                assert_eq!(got_t20_ids[rr * 20 + k], cands[k].1, "top20 id rr={rr} k={k}");
                assert!((got_t20_lp[rr * 20 + k] - (cands[k].0 - lse)).abs() < 2e-5, "top20 lp rr={rr} k={k}");
            }
        }
        for (o_idx, &src_r) in src_rows_h.iter().enumerate() {
            let row = &logits[(src_r as usize) * vocab..(src_r as usize + 1) * vocab];
            let mut cands: Vec<(f32, i32)> = row.iter().enumerate()
                .filter(|&(i, &v)| i as i32 != mask_id && v.is_finite())
                .map(|(i, &v)| (v, i as i32))
                .collect();
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let m = cands[0].0;
            let exps: Vec<f32> = cands.iter().take(8).map(|&(v, _)| (v - m).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for k in 0..8 {
                assert_eq!(got_cids[o_idx * 8 + k], cands[k].1);
                assert!((got_cwts[o_idx * 8 + k] - exps[k] / sum).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn gpu_solospec_phase3_packed_sparse_and_block_shared_route() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();

        let mut seed: u64 = 0x5010_59EC_0003u64;
        let lcg = |s: &mut u64| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = ((*s >> 40) as u32) as f32 / (1u32 << 24) as f32;
            bits * 2.0 - 1.0
        };

        // 1. Packed 64-row mixed attention mask (`V[0..32]` tree + `P'[32]` + `D[33..64]` bidir)
        //    AND uniform-BF16 tile-max recording + select_sparse_tiles + sparse draft parity!
        let nh_q = 8usize;
        let nh_kv = 2usize;
        let head_dim = 256usize;
        let pos0 = 64 + 12 * 64 + 128; // 960 prefix tokens: 64 sinks + 12 cold tiles + 128 local window
        let w_v = 32usize;
        let packed_rows = 64usize;
        let max_seq = pos0 + packed_rows + 16;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut q_h = vec![0u16; packed_rows * nh_q * head_dim];
        let mut qg_h = vec![0u16; packed_rows * nh_q * 512];
        let mut k_h = vec![0u16; max_seq * nh_kv * head_dim];
        let mut v_h = vec![0u16; max_seq * nh_kv * head_dim];
        for x in &mut q_h { *x = f32_to_bf16(lcg(&mut seed) * 0.4); }
        for x in &mut qg_h { *x = f32_to_bf16(lcg(&mut seed) * 0.3); }
        for x in &mut k_h { *x = f32_to_bf16(lcg(&mut seed) * 0.4); }
        for x in &mut v_h { *x = f32_to_bf16(lcg(&mut seed) * 0.4); }
        // Inject huge matching keys on cold tile 3 (tokens 64 + 3*64..+64) and tile 9 for kv_head 0,
        // and tile 1 and tile 11 for kv_head 1 so tile_max & select_sparse_tiles are unambiguously tested!
        for d in 0..head_dim {
            let q0 = bf16_to_f32(q_h[d]);
            k_h[((64 + 3 * 64 + 5) * nh_kv + 0) * head_dim + d] = f32_to_bf16(q0 * 12.0);
            k_h[((64 + 9 * 64 + 17) * nh_kv + 0) * head_dim + d] = f32_to_bf16(q0 * 10.0);
            let q1 = bf16_to_f32(q_h[4 * head_dim + d]);
            k_h[((64 + 1 * 64 + 9) * nh_kv + 1) * head_dim + d] = f32_to_bf16(q1 * 12.0);
            k_h[((64 + 11 * 64 + 2) * nh_kv + 1) * head_dim + d] = f32_to_bf16(q1 * 10.0);
        }

        // Build a branching 32-node tree on V[0..32]
        let mut tree_anc32 = [0u32; 32];
        tree_anc32[0] = 1u32;
        for r in 1..32usize {
            let par = if r <= 4 { 0 } else { (r - 1) / 2 };
            tree_anc32[r] = tree_anc32[par] | (1u32 << r);
        }
        let mut packed_mask64 = [0u64; 64];
        for r in 0..32 {
            packed_mask64[r] = tree_anc32[r] as u64;
        }
        packed_mask64[32] = 1u64 << 32;
        let draft_bits: u64 = 0xFFFF_FFFF_u64 | (0xFFFF_FFFE_0000_0000_u64);
        for r in 33..64 {
            packed_mask64[r] = draft_bits;
        }

        let d_q = ctx.alloc_device(q_h.len() * 2).unwrap();
        let d_qg = ctx.alloc_device(qg_h.len() * 2).unwrap();
        let d_k = ctx.alloc_device(k_h.len() * 2).unwrap();
        let d_v = ctx.alloc_device(v_h.len() * 2).unwrap();
        let d_anc32 = ctx.alloc_device(32 * 4).unwrap();
        let d_mask64 = ctx.alloc_device(64 * 8).unwrap();
        let splits = 8usize;
        let d_pm = ctx.alloc_device(packed_rows * nh_q * splits * 4).unwrap();
        let d_pl = ctx.alloc_device(packed_rows * nh_q * splits * 4).unwrap();
        let d_po = ctx.alloc_device(packed_rows * nh_q * splits * head_dim * 4).unwrap();
        let d_out_tree = ctx.alloc_device(w_v * nh_q * head_dim * 2).unwrap();
        let d_out_packed = ctx.alloc_device(packed_rows * nh_q * head_dim * 2).unwrap();
        let max_tiles = 16usize;
        let k_tiles = 2usize;
        let d_tile_max = ctx.alloc_device(nh_kv * max_tiles * 4).unwrap();
        let d_sparse_tiles = ctx.alloc_device(nh_kv * k_tiles * 4).unwrap();
        let init_tm = vec![-1e30f32; nh_kv * max_tiles];
        unsafe {
            stream.htod_async(d_q.ptr(), q_h.as_ptr() as *const u8, q_h.len() * 2).unwrap();
            stream.htod_async(d_qg.ptr(), qg_h.as_ptr() as *const u8, qg_h.len() * 2).unwrap();
            stream.htod_async(d_k.ptr(), k_h.as_ptr() as *const u8, k_h.len() * 2).unwrap();
            stream.htod_async(d_v.ptr(), v_h.as_ptr() as *const u8, v_h.len() * 2).unwrap();
            stream.htod_async(d_anc32.ptr(), tree_anc32.as_ptr() as *const u8, 32 * 4).unwrap();
            stream.htod_async(d_mask64.ptr(), packed_mask64.as_ptr() as *const u8, 64 * 8).unwrap();
            stream.htod_async(d_tile_max.ptr(), init_tm.as_ptr() as *const u8, init_tm.len() * 4).unwrap();
        }

        // Phase 2 tree verify on rows 0..32
        ops.gqa_split_part_ctrl_tree(
            &stream, d_q.ptr(), d_k.ptr(), d_v.ptr(), d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
            w_v, nh_q, nh_kv, splits, pos0, max_seq, scale, 0, 0, splits, 0, false, d_anc32.ptr(),
        ).unwrap();
        ops.gqa_split_reduce_gated_strided(
            &stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_qg.ptr(), d_out_tree.ptr(), w_v, nh_q, splits, nh_q * 512,
        ).unwrap();

        // Phase 3 packed 64-row (verify 0..32 + P' 32 + draft 33..64), recording tile_max on verify!
        ops.gqa_split_part_ctrl_packed_sparse(
            &stream, d_q.ptr(), d_k.ptr(), d_v.ptr(), d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
            packed_rows, nh_q, nh_kv, splits, pos0, max_seq, scale, 0, 0, splits, 0, false, 0,
            d_mask64.ptr(), w_v, d_tile_max.ptr(), max_tiles, 0, 0, 128, w_v,
        ).unwrap();
        ops.gqa_split_reduce_gated_strided(
            &stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_qg.ptr(), d_out_packed.ptr(), packed_rows, nh_q, splits, nh_q * 512,
        ).unwrap();
        ops.select_sparse_tiles(
            &stream, d_tile_max.ptr(), d_sparse_tiles.ptr(), 1, nh_kv, max_tiles, k_tiles, 12, 128, 0, false,
        ).unwrap();

        let mut got_tree = vec![0u16; w_v * nh_q * head_dim];
        let mut got_packed = vec![0u16; packed_rows * nh_q * head_dim];
        let mut got_tiles = vec![0i32; nh_kv * k_tiles];
        let mut got_tm_reset = vec![0.0f32; nh_kv * max_tiles];
        unsafe {
            stream.dtoh_async(got_tree.as_mut_ptr() as *mut u8, d_out_tree.ptr(), got_tree.len() * 2).unwrap();
            stream.dtoh_async(got_packed.as_mut_ptr() as *mut u8, d_out_packed.ptr(), got_packed.len() * 2).unwrap();
            stream.dtoh_async(got_tiles.as_mut_ptr() as *mut u8, d_sparse_tiles.ptr(), got_tiles.len() * 4).unwrap();
            stream.dtoh_async(got_tm_reset.as_mut_ptr() as *mut u8, d_tile_max.ptr(), got_tm_reset.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();

        // Verify rows 0..32 MUST be 0-ULP bit-identical to Phase 2 tree verify!
        assert_eq!(&got_packed[..got_tree.len()], &got_tree[..], "One-Pass packed verify rows must be 0-ULP identical to Phase 2 tree verify");
        // Selected top-2 tiles (sorted ascending!) must match our injected spikes!
        assert_eq!(&got_tiles[0..2], &[3, 9], "kv_head 0 sparse tiles mismatch");
        assert_eq!(&got_tiles[2..4], &[1, 11], "kv_head 1 sparse tiles mismatch");
        // tile_max must have been cleanly reset to -1e30f!
        assert!(got_tm_reset.iter().all(|&x| x == -1e30f32));

        // Now run packed 64-row WITH sparse draft on rows 32..64 (`sparse_row_start = 32`, `k_tiles = 2`, `local_win = 128`)
        // and verify rows 0..32 STAY 0-ULP identical while row 33 matches exact CPU sparse attention!
        let d_out_sp = ctx.alloc_device(packed_rows * nh_q * head_dim * 2).unwrap();
        ops.gqa_split_part_ctrl_packed_sparse(
            &stream, d_q.ptr(), d_k.ptr(), d_v.ptr(), d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
            packed_rows, nh_q, nh_kv, splits, pos0, max_seq, scale, 0, 0, splits, 0, false, 0,
            d_mask64.ptr(), w_v, 0, 0, d_sparse_tiles.ptr(), k_tiles, 128, w_v,
        ).unwrap();
        ops.gqa_split_reduce_gated_strided(
            &stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_qg.ptr(), d_out_sp.ptr(), packed_rows, nh_q, splits, nh_q * 512,
        ).unwrap();
        let mut got_sp = vec![0u16; packed_rows * nh_q * head_dim];
        unsafe {
            stream.dtoh_async(got_sp.as_mut_ptr() as *mut u8, d_out_sp.ptr(), got_sp.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(&got_sp[..got_tree.len()], &got_tree[..], "Sparse draft must NOT alter verify rows 0..32");

        // Exact CPU check for draft row 33, head 0 (kh=0, tiles=[3,9], local=[832..960), intra=V[0..32]+D[33..64])
        let r_chk = 33usize;
        let h_chk = 0usize;
        let kh_chk = 0usize;
        let mut vis_ts: Vec<usize> = (0..64).collect();
        for &tid in &[3usize, 9usize] {
            for off in 0..64 { vis_ts.push(64 + tid * 64 + off); }
        }
        for t in (pos0 - 128)..pos0 { vis_ts.push(t); }
        for rel in 0..64usize {
            if ((packed_mask64[r_chk] >> rel) & 1) != 0 { vis_ts.push(pos0 + rel); }
        }
        let q_vec: Vec<f64> = (0..head_dim).map(|d| bf16_to_f32(q_h[(r_chk * nh_q + h_chk) * head_dim + d]) as f64).collect();
        let mut scores = Vec::with_capacity(vis_ts.len());
        let mut max_s = f64::NEG_INFINITY;
        for &t in &vis_ts {
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot += q_vec[d] * bf16_to_f32(k_h[(t * nh_kv + kh_chk) * head_dim + d]) as f64;
            }
            let s = dot * (scale as f64);
            if s > max_s { max_s = s; }
            scores.push(s);
        }
        let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let mut max_err = 0.0f32;
        for d in 0..head_dim {
            let mut acc = 0.0f64;
            for (i, &t) in vis_ts.iter().enumerate() {
                acc += (exps[i] / sum_e) * bf16_to_f32(v_h[(t * nh_kv + kh_chk) * head_dim + d]) as f64;
            }
            let g_raw = bf16_to_f32(qg_h[r_chk * nh_q * 512 + h_chk * 512 + 256 + d]) as f64;
            let ref_v = (acc / (1.0 + (-g_raw).exp())) as f32;
            let got_v = bf16_to_f32(got_sp[(r_chk * nh_q + h_chk) * head_dim + d]);
            max_err = max_err.max((ref_v - got_v).abs());
        }
        assert!(max_err < 1.5e-2, "sparse draft row 33 CPU parity error={max_err}");

        // 2. MoE Block-Shared & VRAM-Only Lossy Draft Router (`App A.3 Eq. 9`) parity!
        for &vram_only in &[false, true] {
            let m = 8usize;
            let e_cnt = 64usize;
            let top_k = 8usize;
            let draft_k = 6usize;
            let vram_slots = 32usize;
            let eta = 0.8f32;
            let mut r_logits = vec![0.0f32; m * (e_cnt + 1)];
            for v in &mut r_logits { *v = lcg(&mut seed) * 2.5; }
            let mut lmap = vec![-2i32; e_cnt];
            // Only odd experts in [0..32) are VRAM-resident (16 VRAM experts total).
            let mut vslot = 0i32;
            for e in 0..32usize {
                if e % 2 == 1 {
                    lmap[e] = vslot;
                    vslot += 1;
                }
            }
            let d_rl = ctx.alloc_device(r_logits.len() * 4).unwrap();
            let d_lm = ctx.alloc_device(lmap.len() * 4).unwrap();
            let d_picks = ctx.alloc_device(m * top_k * 4).unwrap();
            let d_mapped = ctx.alloc_device(m * top_k * 4).unwrap();
            let d_wts = ctx.alloc_device(m * top_k * 4).unwrap();
            let d_uids = ctx.alloc_device(top_k * 4).unwrap();
            let d_ucnt = ctx.alloc_device(4).unwrap();
            let d_mem = ctx.alloc_device(top_k * m * 4).unwrap();
            let d_shg = ctx.alloc_device(m * 4).unwrap();
            unsafe {
                stream.htod_async(d_rl.ptr(), r_logits.as_ptr() as *const u8, r_logits.len() * 4).unwrap();
                stream.htod_async(d_lm.ptr(), lmap.as_ptr() as *const u8, lmap.len() * 4).unwrap();
            }
            ops.block_shared_route(
                &stream, d_rl.ptr(), e_cnt + 1, d_lm.ptr(),
                d_picks.ptr(), d_mapped.ptr(), d_wts.ptr(),
                d_uids.ptr(), d_ucnt.ptr(), d_mem.ptr(), d_shg.ptr(),
                m, e_cnt, top_k, draft_k, vram_slots, vram_only, eta,
            ).unwrap();
            let mut h_picks = vec![0i32; m * top_k];
            let mut h_mapped = vec![0i32; m * top_k];
            let mut h_wts = vec![0.0f32; m * top_k];
            let mut h_uids = vec![0i32; top_k];
            let mut h_ucnt = [0i32; 1];
            let mut h_mem = vec![0i32; top_k * m];
            let mut h_shg = vec![0.0f32; m];
            unsafe {
                stream.dtoh_async(h_picks.as_mut_ptr() as *mut u8, d_picks.ptr(), h_picks.len() * 4).unwrap();
                stream.dtoh_async(h_mapped.as_mut_ptr() as *mut u8, d_mapped.ptr(), h_mapped.len() * 4).unwrap();
                stream.dtoh_async(h_wts.as_mut_ptr() as *mut u8, d_wts.ptr(), h_wts.len() * 4).unwrap();
                stream.dtoh_async(h_uids.as_mut_ptr() as *mut u8, d_uids.ptr(), h_uids.len() * 4).unwrap();
                stream.dtoh_async(h_ucnt.as_mut_ptr() as *mut u8, d_ucnt.ptr(), 4).unwrap();
                stream.dtoh_async(h_mem.as_mut_ptr() as *mut u8, d_mem.ptr(), h_mem.len() * 4).unwrap();
                stream.dtoh_async(h_shg.as_mut_ptr() as *mut u8, d_shg.ptr(), h_shg.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();

            // Exact CPU Eq. (9) mirror
            let nu8 = [0.0f64, 10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0];
            let mut probs = vec![vec![0.0f64; e_cnt]; m];
            let mut pool = vec![0.0f64; e_cnt];
            let elig = |e: usize| !vram_only || (lmap[e] >= 0 && (lmap[e] as usize) < vram_slots);
            for r in 0..m {
                assert_eq!(h_shg[r], r_logits[r * (e_cnt + 1) + e_cnt]);
                let row = &r_logits[r * (e_cnt + 1)..r * (e_cnt + 1) + e_cnt];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let ex: Vec<f64> = row.iter().map(|&v| ((v as f64) - mx).exp()).collect();
                let s: f64 = ex.iter().sum();
                for e in 0..e_cnt {
                    probs[r][e] = ex[e] / s;
                    pool[e] += nu8[r] * probs[r][e];
                }
            }
            let top_e = |arr: &[f64], ex0: Option<usize>| -> usize {
                (0..e_cnt)
                    .filter(|&e| elig(e) && Some(e) != ex0)
                    .max_by(|&a, &b| arr[a].total_cmp(&arr[b]).then_with(|| b.cmp(&a)))
                    .unwrap()
            };
            let mut sel: Vec<usize> = Vec::new();
            let r1a = top_e(&probs[1], None);
            let r1b = top_e(&probs[1], Some(r1a));
            let r0a = top_e(&probs[0], None);
            let r0b = top_e(&probs[0], Some(r0a));
            let r2a = top_e(&probs[2], None);
            let r3a = top_e(&probs[3], None);
            for c in [r1a, r1b, r0a, r0b, r2a, r3a] {
                if sel.len() < draft_k && !sel.contains(&c) { sel.push(c); }
            }
            while sel.len() < draft_k {
                let next = (0..e_cnt)
                    .filter(|&e| elig(e) && !sel.contains(&e))
                    .max_by(|&a, &b| pool[a].total_cmp(&pool[b]).then_with(|| b.cmp(&a)))
                    .unwrap();
                sel.push(next);
            }
            for r in 0..m {
                let raw: Vec<f64> = sel.iter().map(|&e| probs[r][e].max(1e-30).powf(eta as f64)).collect();
                let s: f64 = raw.iter().sum();
                for k in 0..top_k {
                    if k < draft_k {
                        assert_eq!(h_picks[r * top_k + k], sel[k] as i32, "vram_only={vram_only} r={r} k={k}");
                        if vram_only {
                            assert!(h_mapped[r * top_k + k] >= 0 && (h_mapped[r * top_k + k] as usize) < vram_slots);
                        }
                        assert!((h_wts[r * top_k + k] - (raw[k] / s) as f32).abs() < 1e-5);
                    } else {
                        assert_eq!(h_picks[r * top_k + k], -1);
                        assert_eq!(h_mapped[r * top_k + k], vram_slots as i32);
                        assert_eq!(h_wts[r * top_k + k], 0.0);
                    }
                }
            }
            if vram_only {
                assert_eq!(h_ucnt[0], draft_k as i32);
                for u in 0..draft_k {
                    assert_eq!(h_uids[u], lmap[sel[u]]);
                    for r in 0..m {
                        assert_eq!(h_mem[u * m + r], (r * 32 + u) as i32);
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_solospec_onepass_litetree_scorer_parity() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let ops = Qwen35Ops::load(&ctx).unwrap();

        let d_pos = 31usize;
        let k_cand = 20usize;
        let ns = 21usize;
        let r_dim = 256usize;
        let mh = 32usize;
        let hid = 256usize;
        let no = 22usize;
        let in_dim = 147usize;
        let u_cnt = 128usize;
        let root_id = 7i32;
        let u_root = 0i32;
        let mask_id = 999i32;

        let mut seed: u64 = 0x1111_2222_3333_4444u64;
        let lcg = |s: &mut u64| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = ((*s >> 40) as u32) as f32 / (1u32 << 24) as f32;
            bits * 2.0 - 1.0
        };

        let mut ids = vec![0i32; d_pos * k_cand];
        let mut uids = vec![0i32; d_pos * k_cand];
        let mut lp = vec![0.0f32; d_pos * k_cand];
        let mut none_lp = vec![0.0f32; d_pos];
        for j in 0..d_pos {
            let mut sum = 0.0f64;
            for c in 0..k_cand {
                let u = ((j * 7 + c * 3 + 1) % (u_cnt - 1)) + 1;
                uids[j * k_cand + c] = u as i32;
                ids[j * k_cand + c] = (u as i32) + 10;
                let p = 0.045 - (c as f64) * 0.0015;
                lp[j * k_cand + c] = p.ln() as f32;
                sum += p;
            }
            none_lp[j] = (1.0 - sum).max(1e-7).ln() as f32;
        }
        let mut hm = vec![0.0f32; d_pos * mh];
        let mut proj_h = vec![0.0f32; d_pos * r_dim];
        let mut m_proj_h = vec![0.0f32; d_pos * r_dim];
        let mut w1_t = vec![0.0f32; in_dim * hid];
        let mut b1 = vec![0.0f32; hid];
        let mut w2 = vec![0.0f32; no * hid];
        let mut b2 = vec![0.0f32; no];
        let mut cross_w = vec![0.0f32; 2 * ns];
        let mut g = vec![0.0f32; d_pos * r_dim];
        let mut gh = vec![0.0f32; d_pos * r_dim];
        let mut log_a = vec![0.0f32; d_pos];
        let mut tlat = vec![0.0f32; d_pos * ns * k_cand];
        let mut eqw = vec![0.0f32; d_pos];
        let mut bn = vec![0.0f32; d_pos];
        let mut unary_u = vec![0.0f32; u_cnt];
        let mut parent_u = vec![0.0f32; u_cnt * r_dim];
        let mut child_u = vec![0.0f32; u_cnt * r_dim];
        for buf in [
            &mut hm[..], &mut proj_h[..], &mut m_proj_h[..], &mut w1_t[..], &mut b1[..],
            &mut w2[..], &mut b2[..], &mut cross_w[..], &mut g[..], &mut gh[..],
            &mut log_a[..], &mut tlat[..], &mut eqw[..], &mut bn[..],
            &mut unary_u[..], &mut parent_u[..], &mut child_u[..],
        ] {
            for v in buf.iter_mut() { *v = lcg(&mut seed) * 0.2; }
        }

        let upload = |v: &[f32]| -> crate::DeviceBuf {
            let b = ctx.alloc_device(v.len() * 4).unwrap();
            unsafe { stream.htod_async(b.ptr(), v.as_ptr() as *const u8, v.len() * 4).unwrap(); }
            b
        };
        let d_ids = ctx.alloc_device(ids.len() * 4).unwrap();
        let d_uids = ctx.alloc_device(uids.len() * 4).unwrap();
        unsafe {
            stream.htod_async(d_ids.ptr(), ids.as_ptr() as *const u8, ids.len() * 4).unwrap();
            stream.htod_async(d_uids.ptr(), uids.as_ptr() as *const u8, uids.len() * 4).unwrap();
        }
        let d_lp = upload(&lp);
        let d_none = upload(&none_lp);
        let d_hm = upload(&hm);
        let d_ph = upload(&proj_h);
        let d_mph = upload(&m_proj_h);
        let d_w1t = upload(&w1_t);
        let d_b1 = upload(&b1);
        let d_w2 = upload(&w2);
        let d_b2 = upload(&b2);
        let d_cross = upload(&cross_w);
        let d_g = upload(&g);
        let d_gh = upload(&gh);
        let d_loga = upload(&log_a);
        let d_tlat = upload(&tlat);
        let d_eqw = upload(&eqw);
        let d_bn = upload(&bn);
        let d_un = upload(&unary_u);
        let d_pu = upload(&parent_u);
        let d_cu = upload(&child_u);
        let d_out = ctx.alloc_device(d_pos * ns * k_cand * 4).unwrap();

        ops.litetree_onepass_score_f32(
            &stream, d_ids.ptr(), d_uids.ptr(), d_lp.ptr(), d_none.ptr(), d_hm.ptr(),
            d_ph.ptr(), d_mph.ptr(), d_w1t.ptr(), d_b1.ptr(), d_w2.ptr(), d_b2.ptr(),
            d_cross.ptr(), d_g.ptr(), d_gh.ptr(), d_loga.ptr(), d_tlat.ptr(), d_eqw.ptr(),
            d_bn.ptr(), d_un.ptr(), d_pu.ptr(), d_cu.ptr(), d_out.ptr(),
            hid, root_id, u_root, mask_id,
        ).unwrap();
        let mut got = vec![0.0f32; d_pos * ns * k_cand];
        unsafe { stream.dtoh_async(got.as_mut_ptr() as *mut u8, d_out.ptr(), got.len() * 4).unwrap(); }
        stream.synchronize().unwrap();

        let mut max_err = 0.0f32;
        for j in 0..d_pos {
            let sum8: f64 = (0..8).map(|c| (lp[j * k_cand + c] as f64).exp()).sum();
            let soft_miss = (1.0 - sum8).max(1e-7).ln() as f32;
            for s in 0..ns {
                let valid_slot = (j == 0) == (s == k_cand);
                if !valid_slot {
                    for c in 0..k_cand {
                        assert_eq!(got[(j * ns + s) * k_cand + c], -1e9f32);
                    }
                    continue;
                }
                let has_par = j >= 1 && s < k_cand;
                let ptok = if has_par { ids[(j - 1) * k_cand + s] } else { root_id };
                let uptok = if has_par { uids[(j - 1) * k_cand + s] as usize } else { u_root as usize };
                let plp = if has_par { lp[(j - 1) * k_cand + s] } else { 0.0 };
                let pin = (0..k_cand).position(|c| ids[j * k_cand + c] == ptok).unwrap_or(k_cand);
                let mut act = vec![0.0f64; hid];
                for h in 0..hid {
                    let mut pre = b1[h] as f64
                        + (soft_miss as f64) * w1_t[40 * hid + h] as f64
                        + w1_t[(41 + j) * hid + h] as f64
                        + w1_t[(72 + s) * hid + h] as f64
                        + (plp as f64) * w1_t[93 * hid + h] as f64
                        + w1_t[(94 + pin) * hid + h] as f64;
                    for c in 0..k_cand {
                        pre += lp[j * k_cand + c] as f64 * w1_t[c * hid + h] as f64;
                        if j >= 1 {
                            pre += lp[(j - 1) * k_cand + c] as f64 * w1_t[(k_cand + c) * hid + h] as f64;
                        }
                    }
                    for im in 0..mh {
                        pre += hm[j * mh + im] as f64 * w1_t[(115 + im) * hid + h] as f64;
                    }
                    act[h] = pre / (1.0 + (-pre).exp());
                }
                let mut o = [0.0f64; 22];
                for oo in 0..no {
                    let mut a = b2[oo] as f64;
                    for h in 0..hid { a += act[h] * w2[oo * hid + h] as f64; }
                    o[oo] = a;
                }
                let qv_q: Vec<f64> = (0..r_dim)
                    .map(|h| parent_u[uptok * r_dim + h] as f64 * (g[j * r_dim + h] as f64 + m_proj_h[j * r_dim + h] as f64)
                        + gh[j * r_dim + h] as f64 * proj_h[j * r_dim + h] as f64)
                    .collect();
                let temp = (log_a[j] as f64 + o[k_cand + 1]).exp();
                let zn = none_lp[j] as f64 + bn[j] as f64 + o[k_cand];
                let mut zc = [0.0f64; 20];
                let mut mx = zn;
                for c in 0..k_cand {
                    let id_c = ids[j * k_cand + c];
                    let uc = uids[j * k_cand + c] as usize;
                    let rp = if j == 0 {
                        if id_c == root_id { 0 } else if id_c == mask_id { 1 } else { k_cand }
                    } else {
                        (0..k_cand).position(|cc| ids[(j - 1) * k_cand + cc] == id_c).unwrap_or(k_cand)
                    };
                    let rn = if j + 1 < d_pos {
                        (0..k_cand).position(|cc| ids[(j + 1) * k_cand + cc] == id_c).unwrap_or(k_cand)
                    } else { k_cand };
                    let sim: f64 = (0..r_dim).map(|h| qv_q[h] * child_u[uc * r_dim + h] as f64).sum::<f64>() / 16.0;
                    zc[c] = temp * lp[j * k_cand + c] as f64
                        + o[c]
                        + tlat[(j * ns + s) * k_cand + c] as f64
                        + unary_u[uc] as f64
                        + cross_w[rp] as f64 + cross_w[ns + rn] as f64
                        + eqw[j] as f64 * if id_c == ptok { 1.0 } else { 0.0 }
                        + sim;
                    if zc[c] > mx { mx = zc[c]; }
                }
                let lse = mx + (zc.iter().map(|&z| (z - mx).exp()).sum::<f64>() + (zn - mx).exp()).ln();
                for c in 0..k_cand {
                    let ref_v = (zc[c] - lse) as f32;
                    let got_v = got[(j * ns + s) * k_cand + c];
                    max_err = max_err.max((ref_v - got_v).abs());
                }
            }
        }
        assert!(max_err < 2e-5, "OnePassScorer GPU parity error={max_err}");

        // 4. Verify One-Pass `rms_bf16` (`eps=1e-6`, BF16-rounded inv, `none_floor=1e-7`) on
        //    realistic small-norm embeddings (`ms ~ 1e-4`, where `1e-5` vs `1e-6` differs by >3%)
        //    and confident top-20 log-probs (`none0` hits `log(1e-7)` floor, not `log(1e-6)`).
        let rms_rows = 4usize;
        let rms_dim = 256usize;
        let mut rms_in_f32 = vec![0.0f32; rms_rows * rms_dim];
        for (i, v) in rms_in_f32.iter_mut().enumerate() {
            // Typical BF16 embedding scale (~0.01 -> ms ~ 1e-4).
            let raw = ((((i * 37 + 11) % 97) as f32) / 48.0 - 1.0) * 0.017;
            *v = bf16_to_f32(f32_to_bf16(raw));
        }
        let mut lp_conf = vec![-25.0f32; rms_rows * k_cand];
        for r in 0..rms_rows {
            // Confident row: sum(exp(lp)) ~= 1 - 1e-8 -> clamped by `none_floor` (`1e-7` vs `1e-6`).
            lp_conf[r * k_cand] = -1e-8f32;
        }
        let d_rms_in = ctx.alloc_device(rms_in_f32.len() * 4).unwrap();
        let d_rms_out = ctx.alloc_device(rms_in_f32.len() * 2).unwrap();
        let d_lp_conf = ctx.alloc_device(lp_conf.len() * 4).unwrap();
        let d_none_conf = ctx.alloc_device(rms_rows * 4).unwrap();
        unsafe {
            stream.htod_async(d_rms_in.ptr(), rms_in_f32.as_ptr() as *const u8, rms_in_f32.len() * 4).unwrap();
            stream.htod_async(d_lp_conf.ptr(), lp_conf.as_ptr() as *const u8, lp_conf.len() * 4).unwrap();
        }
        ops.litetree_rmsnorm_bf16_ext(
            &stream, d_rms_in.ptr(), d_rms_out.ptr(), d_lp_conf.ptr(), d_none_conf.ptr(),
            rms_rows, rms_dim, true, k_cand, 1e-6f32, true, 1e-7f32,
        ).unwrap();
        let mut got_rms = vec![0u16; rms_rows * rms_dim];
        let mut got_none = vec![0.0f32; rms_rows];
        unsafe {
            stream.dtoh_async(got_rms.as_mut_ptr() as *mut u8, d_rms_out.ptr(), got_rms.len() * 2).unwrap();
            stream.dtoh_async(got_none.as_mut_ptr() as *mut u8, d_none_conf.ptr(), got_none.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        for r in 0..rms_rows {
            let ms: f32 = rms_in_f32[r * rms_dim..(r + 1) * rms_dim].iter().map(|&v| v * v).sum::<f32>() / (rms_dim as f32);
            let inv_ref = bf16_to_f32(f32_to_bf16(1.0f32 / (ms + 1e-6f32).sqrt()));
            for c in 0..rms_dim {
                let ref_bits = f32_to_bf16(rms_in_f32[r * rms_dim + c] * inv_ref);
                let got_bits = got_rms[r * rms_dim + c];
                assert_eq!(got_bits, ref_bits, "One-Pass rms_bf16 mismatch at ({r},{c})");
            }
            assert!(
                (got_none[r] - (1e-7f32).ln()).abs() < 1e-4,
                "One-Pass none_floor mismatch: got={}, expected={}",
                got_none[r],
                (1e-7f32).ln()
            );
        }
    }

    #[test]
    fn reap_router_mask_excludes_pruned_experts_even_under_underflow_and_matches_sliced_softmax() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let stream = ctx.stream().expect("stream");
        let ops = Qwen35Ops::load(&ctx).expect("load Qwen35Ops");
        let rr = crate::RouterRemapKernels::load(&ctx).expect("load RouterRemapKernels");

        // 256-expert Qwen3.5 softmax routing: prune half (including 0, 1, 2 with huge logits + underflow row!).
        let (rows, e_cnt, top_k) = (2usize, 256usize, 8usize);
        let mut live_mask = vec![1u8; e_cnt];
        for e in (0..e_cnt).step_by(2) {
            live_mask[e] = 0; // prune all even experts (128 live odd experts)
        }
        let mut logits = vec![0.0f32; rows * e_cnt];
        for e in 0..e_cnt {
            // Row 0: normal logits with pruned evens having huge +100.0 logits!
            logits[e] = if live_mask[e] == 0 { 100.0 } else { (e as f32) * 0.03 - 4.0 };
            // Row 1: extreme underflow! Only 1 live expert has logit +200.0; all other live experts
            // are -200.0 so expf(-400) == 0.0 — pruned even experts must STILL never tie or get picked!
            logits[e_cnt + e] = if live_mask[e] == 0 {
                500.0
            } else if e == 255 {
                200.0
            } else {
                -200.0
            };
        }
        let d_log = ctx.alloc_device(logits.len() * 4).unwrap();
        let d_mask = ctx.alloc_device(e_cnt).unwrap();
        let d_picks = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_wts = ctx.alloc_device(rows * top_k * 4).unwrap();
        unsafe {
            stream.htod_async(d_log.ptr(), logits.as_ptr() as *const u8, logits.len() * 4).unwrap();
            stream.htod_async(d_mask.ptr(), live_mask.as_ptr(), e_cnt).unwrap();
        }
        ops.mask_router_logits(&stream, d_log.ptr(), d_mask.ptr(), rows, e_cnt, e_cnt).unwrap();

        // 1. softmax_topk_calibrated (256 experts, top_k=8)
        ops.softmax_topk_calibrated(&stream, d_log.ptr(), d_picks.ptr(), d_wts.ptr(), rows, e_cnt, top_k, 0)
            .unwrap();
        let mut got_p = vec![0i32; rows * top_k];
        let mut got_w = vec![0.0f32; rows * top_k];
        unsafe {
            stream.dtoh_async(got_p.as_mut_ptr() as *mut u8, d_picks.ptr(), got_p.len() * 4).unwrap();
            stream.dtoh_async(got_w.as_mut_ptr() as *mut u8, d_wts.ptr(), got_w.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        for (i, &p) in got_p.iter().enumerate() {
            assert_eq!(live_mask[p as usize], 1, "softmax_topk picked pruned expert {p} at {i}");
        }
        // Row 0 must match exact sliced softmax over live experts!
        let live_ids: Vec<usize> = (0..e_cnt).filter(|&e| live_mask[e] == 1).collect();
        let mut sl_log = vec![0.0f32; live_ids.len()];
        for (idx, &e) in live_ids.iter().enumerate() {
            sl_log[idx] = logits[e];
        }
        let d_sl_log = ctx.alloc_device(sl_log.len() * 4).unwrap();
        let d_sl_p = ctx.alloc_device(top_k * 4).unwrap();
        let d_sl_w = ctx.alloc_device(top_k * 4).unwrap();
        unsafe {
            stream.htod_async(d_sl_log.ptr(), sl_log.as_ptr() as *const u8, sl_log.len() * 4).unwrap();
        }
        ops.softmax_topk_calibrated(&stream, d_sl_log.ptr(), d_sl_p.ptr(), d_sl_w.ptr(), 1, live_ids.len(), top_k, 0)
            .unwrap();
        let mut sl_p = vec![0i32; top_k];
        let mut sl_w = vec![0.0f32; top_k];
        unsafe {
            stream.dtoh_async(sl_p.as_mut_ptr() as *mut u8, d_sl_p.ptr(), sl_p.len() * 4).unwrap();
            stream.dtoh_async(sl_w.as_mut_ptr() as *mut u8, d_sl_w.ptr(), sl_w.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        for k in 0..top_k {
            assert_eq!(got_p[k] as usize, live_ids[sl_p[k] as usize]);
            assert_eq!(got_w[k].to_bits(), sl_w[k].to_bits());
        }

        // 2. softmax_topk_biased_calibrated (even with residency_bias > 0!)
        let mut h_map = vec![-1i32; e_cnt];
        for (slot, &e) in live_ids.iter().enumerate() {
            h_map[e] = slot as i32;
        }
        let d_map = ctx.alloc_device(e_cnt * 4).unwrap();
        unsafe { stream.htod_async(d_map.ptr(), h_map.as_ptr() as *const u8, e_cnt * 4).unwrap(); }
        ops.softmax_topk_biased_calibrated(
            &stream, d_log.ptr(), d_map.ptr(), d_picks.ptr(), d_wts.ptr(),
            rows, e_cnt, top_k, 0.25, 2, 0.0, 4, 0,
        ).unwrap();
        unsafe { stream.dtoh_async(got_p.as_mut_ptr() as *mut u8, d_picks.ptr(), got_p.len() * 4).unwrap(); }
        stream.synchronize().unwrap();
        for &p in &got_p {
            assert_eq!(live_mask[p as usize], 1, "softmax_topk_biased picked pruned expert {p}");
        }

        // 3. route_remap_group_calibrated (0-sync all-VRAM path!)
        let d_uids = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_ucnt = ctx.alloc_device(4).unwrap();
        let d_mem = ctx.alloc_device(rows * top_k * rows * 4).unwrap();
        ops.route_remap_group_calibrated(
            &stream, d_log.ptr(), e_cnt, d_map.ptr(), d_picks.ptr(), d_wts.ptr(),
            d_uids.ptr(), d_ucnt.ptr(), d_mem.ptr(), 0, rows, e_cnt, top_k, live_ids.len(), 0,
        ).unwrap();
        unsafe { stream.dtoh_async(got_p.as_mut_ptr() as *mut u8, d_picks.ptr(), got_p.len() * 4).unwrap(); }
        stream.synchronize().unwrap();
        for &slot in &got_p {
            assert!((0..live_ids.len() as i32).contains(&slot), "route_remap_group emitted invalid slot {slot}");
        }

        // 4. RouterRemapKernels::sigmoid_topk_residency with -INFINITY bias (GLM-5.3 / Inkling-2-Small)
        let mut sbias = vec![0.05f32; e_cnt];
        for e in (0..e_cnt).step_by(2) {
            sbias[e] = f32::NEG_INFINITY;
        }
        let d_sbias = ctx.alloc_device(e_cnt * 4).unwrap();
        let d_sp = ctx.alloc_device(rows * (top_k + 1) * 4).unwrap();
        let d_sw = ctx.alloc_device(rows * (top_k + 1) * 4).unwrap();
        unsafe {
            stream.htod_async(d_log.ptr(), logits.as_ptr() as *const u8, logits.len() * 4).unwrap();
            stream.htod_async(d_sbias.ptr(), sbias.as_ptr() as *const u8, e_cnt * 4).unwrap();
        }
        rr.sigmoid_topk_residency(
            &stream, d_log.ptr(), d_sbias.ptr(), d_sp.ptr(), d_sw.ptr(),
            rows as i32, e_cnt as i32, top_k as i32, 1.0, 0.0, 4, -1, d_map.ptr(), 0.25, 2,
        ).unwrap();
        let mut got_sp = vec![0i32; rows * (top_k + 1)];
        unsafe { stream.dtoh_async(got_sp.as_mut_ptr() as *mut u8, d_sp.ptr(), got_sp.len() * 4).unwrap(); }
        stream.synchronize().unwrap();
        for r in 0..rows {
            for k in 0..top_k {
                let p = got_sp[r * (top_k + 1) + k];
                assert_eq!(live_mask[p as usize], 1, "sigmoid_topk_residency picked pruned expert {p} on row {r}");
            }
        }
    }

    #[test]
    fn reap_q4_route_one_excludes_pruned_experts_512_and_256_and_matches_masked_softmax() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let stream = ctx.stream().expect("stream");
        let f32_to_f16 = |x: f32| -> u16 {
            let b = x.to_bits();
            let sign = ((b >> 16) & 0x8000) as u16;
            let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
            let mant = (b >> 13) & 0x03ff;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7c00
            } else {
                sign | ((exp as u16) << 10) | (mant as u16)
            }
        };
        for &(nh_q, k_dim, e_cnt, top_k) in &[(24usize, 2560usize, 512usize, 10usize), (16usize, 2048usize, 256usize, 8usize)] {
            let ops = Qwen35Ops::load_fp16_attention_heads(&ctx, nh_q).expect("load q4 ops");
            // Prune all even experts, giving them huge positive dot products while leaving 1 live expert
            // huge (+200) and all other live experts strongly negative (-200) to also test underflow!
            let mut live_mask = vec![1u8; e_cnt];
            for e in (0..e_cnt).step_by(2) {
                live_mask[e] = 0;
            }
            for underflow in [false, true] {
                let mut x = vec![0.0f32; k_dim];
                x[0] = 1.0;
                x[1] = 0.5;
                let mut w_fp16 = vec![0u16; e_cnt * k_dim];
                for e in 0..e_cnt {
                    let target = if live_mask[e] == 0 {
                        400.0f32
                    } else if underflow {
                        if e == e_cnt - 1 { 200.0 } else { -200.0 }
                    } else {
                        (e as f32) * 0.02 - 3.0
                    };
                    w_fp16[e * k_dim] = f32_to_f16(target);
                }
                let h_map: Vec<i32> = (0..e_cnt as i32).map(|e| if e % 2 == 1 { e } else { -1 }).collect();

                let d_x = ctx.alloc_device(k_dim * 4).unwrap();
                let d_w = ctx.alloc_device(w_fp16.len() * 2).unwrap();
                let d_logits = ctx.alloc_device(e_cnt * 4).unwrap();
                let d_picks = ctx.alloc_device(top_k * 4).unwrap();
                let d_wts = ctx.alloc_device(top_k * 4).unwrap();
                let d_map = ctx.alloc_device(e_cnt * 4).unwrap();
                let d_miss = ctx.alloc_device(4).unwrap();
                let d_cnt = ctx.alloc_device(4).unwrap();
                let d_mask = ctx.alloc_device(e_cnt).unwrap();
                let d_ref_picks = ctx.alloc_device(top_k * 4).unwrap();
                let d_ref_wts = ctx.alloc_device(top_k * 4).unwrap();
                let d_ref_miss = ctx.alloc_device(4).unwrap();

                unsafe {
                    stream.htod_async(d_x.ptr(), x.as_ptr() as *const u8, k_dim * 4).unwrap();
                    stream.htod_async(d_w.ptr(), w_fp16.as_ptr() as *const u8, w_fp16.len() * 2).unwrap();
                    stream.htod_async(d_map.ptr(), h_map.as_ptr() as *const u8, e_cnt * 4).unwrap();
                    stream.htod_async(d_mask.ptr(), live_mask.as_ptr(), e_cnt).unwrap();
                }
                stream.memset_d32_async(d_cnt.ptr(), 0, 1).unwrap();

                ops.q4_route_one(
                    &stream, d_x.ptr(), d_w.ptr(), d_logits.ptr(), d_picks.ptr(), d_wts.ptr(),
                    d_map.ptr(), d_miss.ptr(), d_cnt.ptr(), None, d_mask.ptr(),
                ).unwrap();
                // `d_logits` now contains the exact projected+masked logits; run `softmax_topk_missing` on them.
                ops.softmax_topk_missing(
                    &stream, d_logits.ptr(), d_ref_picks.ptr(), d_ref_wts.ptr(), 1, e_cnt, top_k,
                    Some((d_map.ptr(), d_ref_miss.ptr())),
                ).unwrap();

                let mut got_p = vec![0i32; top_k];
                let mut got_w = vec![0.0f32; top_k];
                let mut ref_p = vec![0i32; top_k];
                let mut ref_w = vec![0.0f32; top_k];
                let mut got_miss = [0u32; 1];
                let mut ref_miss = [0u32; 1];
                unsafe {
                    stream.dtoh_async(got_p.as_mut_ptr() as *mut u8, d_picks.ptr(), top_k * 4).unwrap();
                    stream.dtoh_async(got_w.as_mut_ptr() as *mut u8, d_wts.ptr(), top_k * 4).unwrap();
                    stream.dtoh_async(ref_p.as_mut_ptr() as *mut u8, d_ref_picks.ptr(), top_k * 4).unwrap();
                    stream.dtoh_async(ref_w.as_mut_ptr() as *mut u8, d_ref_wts.ptr(), top_k * 4).unwrap();
                    stream.dtoh_async(got_miss.as_mut_ptr() as *mut u8, d_miss.ptr(), 4).unwrap();
                    stream.dtoh_async(ref_miss.as_mut_ptr() as *mut u8, d_ref_miss.ptr(), 4).unwrap();
                }
                stream.synchronize().unwrap();

                assert_eq!(got_p, ref_p, "E={e_cnt} underflow={underflow}: q4_route_one picks mismatch");
                assert_eq!(
                    got_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "E={e_cnt} underflow={underflow}: q4_route_one weights mismatch"
                );
                assert_eq!(got_miss[0], 0, "E={e_cnt} underflow={underflow}: unexpected miss mask");
                assert_eq!(got_miss[0], ref_miss[0]);
                for &p in &got_p {
                    assert_eq!(live_mask[p as usize], 1, "E={e_cnt} underflow={underflow}: selected pruned expert {p}");
                }
            }
        }
    }

    #[test]
    fn gpu_qwen35_argmax_prob_f32_parity_and_edge_cases() {
        let ctx = CudaContext::new(0).expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let ops = Qwen35Ops::load(&ctx).expect("qwen35 ops");

        // Test 6 rows at realistic Qwen4 vocab = 152_064 covering:
        // 0: normal peaked distribution
        // 1: exact tie at distant indices (lowest ID must win, p_max ~= 0.5)
        // 2: large positive shift (+1000.0) + NaN + -Inf
        // 3: all -Inf (valid=false -> id=0, p_max=0.0)
        // 4: all NaN (valid=false -> id=0, p_max=0.0)
        // 5: +Inf tie (lowest ID wins, p_max=0.5)
        let vocab = 152_064usize;
        let rows = 6usize;
        let mut h_logits = vec![-20.0f32; rows * vocab];
        // Row 0: varied logits with peak at 98_765
        for c in 0..vocab {
            h_logits[c] = -12.0 + ((c * 37) % 1000) as f32 * 0.005;
        }
        h_logits[98_765] = 4.5;
        h_logits[12_345] = 3.2;
        // Row 1: exact 2-way tie at 7_001 and 140_009
        for c in 0..vocab {
            h_logits[vocab + c] = -50.0;
        }
        h_logits[vocab + 7_001] = 10.0;
        h_logits[vocab + 140_009] = 10.0;
        // Row 2: large shift +1000 with NaN and -Inf
        for c in 0..vocab {
            h_logits[2 * vocab + c] = f32::NEG_INFINITY;
        }
        h_logits[2 * vocab + 42] = 1000.0;
        h_logits[2 * vocab + 43] = 999.0;
        h_logits[2 * vocab + 44] = f32::NAN;
        // Row 3: all -Inf
        for c in 0..vocab {
            h_logits[3 * vocab + c] = f32::NEG_INFINITY;
        }
        // Row 4: all NaN
        for c in 0..vocab {
            h_logits[4 * vocab + c] = f32::NAN;
        }
        // Row 5: two +Inf values
        for c in 0..vocab {
            h_logits[5 * vocab + c] = 0.0;
        }
        h_logits[5 * vocab + 500] = f32::INFINITY;
        h_logits[5 * vocab + 90_000] = f32::INFINITY;

        let d_logits = ctx.alloc_device(h_logits.len() * 4).unwrap();
        let d_pv = ctx.alloc_device(rows * 32 * 4).unwrap();
        let d_pi = ctx.alloc_device(rows * 32 * 4).unwrap();
        let d_ps = ctx.alloc_device(rows * 32 * 4).unwrap();
        let d_out = ctx.alloc_device(rows * 8).unwrap();
        let d_ref_out = ctx.alloc_device(rows * 4).unwrap();
        unsafe {
            stream
                .htod_async(d_logits.ptr(), h_logits.as_ptr() as *const u8, h_logits.len() * 4)
                .unwrap();
        }
        ops.argmax_prob_f32(
            &stream, d_logits.ptr(), d_pv.ptr(), d_pi.ptr(), d_ps.ptr(), d_out.ptr(), rows, vocab,
        )
        .unwrap();
        ops.argmax_f32(&stream, d_logits.ptr(), d_pv.ptr(), d_pi.ptr(), d_ref_out.ptr(), rows, vocab)
            .unwrap();

        let mut got_pairs = vec![0u64; rows];
        let mut ref_ids = vec![0i32; rows];
        unsafe {
            stream
                .dtoh_async(got_pairs.as_mut_ptr() as *mut u8, d_out.ptr(), rows * 8)
                .unwrap();
            stream
                .dtoh_async(ref_ids.as_mut_ptr() as *mut u8, d_ref_out.ptr(), rows * 4)
                .unwrap();
        }
        stream.synchronize().unwrap();

        // CPU FP64 reference for finite rows 0..3
        for r in 0..3 {
            let row = &h_logits[r * vocab..(r + 1) * vocab];
            let mut mx = f32::NEG_INFINITY;
            let mut best_i = 0i32;
            for (i, &v) in row.iter().enumerate() {
                if !v.is_nan() && v > mx {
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
            let got_id = got_pairs[r] as i32;
            let got_p = f32::from_bits((got_pairs[r] >> 32) as u32);
            assert_eq!(got_id, best_i, "row {r} id mismatch");
            assert_eq!(got_id, ref_ids[r], "row {r} diverged from argmax_f32");
            assert!(
                (got_p - want_p).abs() < 1e-5,
                "row {r} p_max mismatch: got {got_p} vs want {want_p}"
            );
        }
        // Row 3 (all -Inf) & Row 4 (all NaN) -> (0, 0.0)
        for r in [3usize, 4] {
            assert_eq!(got_pairs[r] as i32, 0);
            assert_eq!(f32::from_bits((got_pairs[r] >> 32) as u32), 0.0);
        }
        // Row 5 (+Inf tie at 500 & 90_000 -> id=500, p_max=0.5)
        assert_eq!(got_pairs[5] as i32, 500);
        assert!((f32::from_bits((got_pairs[5] >> 32) as u32) - 0.5).abs() < 1e-6);
    }
}
