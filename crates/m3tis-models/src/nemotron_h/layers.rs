//! Forward execution for Nemotron-H (chunked prefill + serial 1-token CUDA Driver Graph decode).

use super::config::{BlockKind, NemotronHConfig};
use super::state::NemotronHState;
use super::weights::{MixerWeights, NemotronHWeights, RoutedExperts};
use m3tis_cuda::exl3::{Exl3MoeKernels, Exl3MoeScratch, InputDType, MoePart};
use m3tis_cuda::exl3_dense::{Exl3DenseKernels, Exl3DenseScratch};
use m3tis_cuda::glm_ops::GlmOpsKernels;
use m3tis_cuda::inkling2_ops::Inkling2OpsKernels;
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::nemotron_h_ops::{CONV_DIM, INNER, NemotronHOps, SsdParams};
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use m3tis_format::reap::{ReapProfile, write_trace_frame};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Bounded prefill chunk size (keeps scratch VRAM tiny and stays within `run_moe_relu2_resident`'s 128-row cap).
pub const MAX_PREFILL_CHUNK: usize = 64;

pub(super) struct Scratch {
    pub(super) hidden: DeviceBuf,          // [chunk, H] BF16
    pub(super) normed: DeviceBuf,          // [chunk, H] BF16
    pub(super) mixer_out: DeviceBuf,       // [chunk, H] BF16
    pub(super) mamba_proj: DeviceBuf,      // [chunk, max_in_proj_stride] FP32
    pub(super) mamba_xbc: DeviceBuf,       // [chunk, 6144] FP32
    pub(super) mamba_y: DeviceBuf,         // [chunk, 4096] FP32
    pub(super) mamba_gated: DeviceBuf,     // [chunk, 4096] BF16 (also reused as GQA attn output)
    pub(super) attn_q: DeviceBuf,          // [chunk, 4096] BF16
    pub(super) attn_k: DeviceBuf,          // [chunk, 256] BF16
    pub(super) attn_v: DeviceBuf,          // [chunk, 256] BF16
    pub(super) gqa_scratch: DeviceBuf,     // split-KV scratch for rows=1 decode
    pub(super) router_logits: DeviceBuf,   // [chunk, E] FP32
    pub(super) router_picks: DeviceBuf,    // [chunk, top_k] i32
    pub(super) router_weights: DeviceBuf,  // [chunk, top_k] FP32
    pub(super) routed_out_f32: DeviceBuf,  // [chunk, H] FP32
    pub(super) routed_out_bf16: DeviceBuf, // [chunk, H] BF16
    pub(super) shared_mid: DeviceBuf,      // [chunk, max_shared_inter] BF16
    pub(super) shared_out_bf16: DeviceBuf, // [chunk, H] BF16
    pub(super) exl3_dense: Option<Exl3DenseScratch>,
    pub(super) exl3_moe: Option<Exl3MoeScratch>,
    // Lazy small buffers for non-EXL3 routed MoE (0 B on EXL3 Cascade 3 30B).
    pub(super) dense_moe_mid: Option<DeviceBuf>, // [max_expert_inter] BF16
    pub(super) dense_moe_out: Option<DeviceBuf>, // [H] FP32
    pub(super) d_ctrl: DeviceBuf,                // [1] i32 position override for CUDA graph decode
    pub(super) greedy_id: DeviceBuf,             // [1] i32
    pub(super) greedy_val: DeviceBuf,            // [1] f32
    pub(super) h_embed_stage: Vec<u16>,
    pub(super) h_logits: Vec<f32>,
    pub(super) vram_bytes: usize,
}

impl Scratch {
    pub(super) fn new(
        ctx: &Arc<CudaContext>,
        cfg: &NemotronHConfig,
        weights: &NemotronHWeights,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let chunk = MAX_PREFILL_CHUNK;
        let mut vram_bytes = 0usize;
        let mut alloc = |bytes: usize| -> Result<DeviceBuf> {
            let b = ctx.alloc_device(bytes.max(4))?;
            vram_bytes += b.len();
            Ok(b)
        };

        let hidden = alloc(chunk * h * 2)?;
        let normed = alloc(chunk * h * 2)?;
        let mixer_out = alloc(chunk * h * 2)?;
        let mamba_proj = alloc(chunk * weights.max_in_proj_stride * 4)?;
        let mamba_xbc = alloc(chunk * CONV_DIM * 4)?;
        let mamba_y = alloc(chunk * INNER * 4)?;
        let mamba_gated = alloc(chunk * INNER * 2)?;
        let attn_q = alloc(chunk * cfg.attn_q_dim().max(1) * 2)?;
        let attn_k = alloc(chunk * cfg.attn_kv_dim().max(1) * 2)?;
        let attn_v = alloc(chunk * cfg.attn_kv_dim().max(1) * 2)?;
        let gqa_scratch = alloc(NemotronHOps::gqa_decode_scratch_bytes(1))?;

        let max_e = cfg.n_routed_experts.max(1);
        let top_k = cfg.num_experts_per_tok.max(1);
        let router_logits = alloc(chunk * max_e * 4)?;
        let router_picks = alloc(chunk * top_k * 4)?;
        let router_weights = alloc(chunk * top_k * 4)?;
        let routed_out_f32 = alloc(chunk * h * 4)?;
        let routed_out_bf16 = alloc(chunk * h * 2)?;
        let shared_mid = alloc(chunk * weights.max_shared_inter.max(1) * 2)?;
        let shared_out_bf16 = alloc(chunk * h * 2)?;

        let (dense_moe_mid, dense_moe_out) = if cfg.num_moe_layers > 0 && !weights.all_experts_exl3 {
            (
                Some(alloc(weights.max_expert_inter * 2)?),
                Some(alloc(h * 4)?),
            )
        } else {
            (None, None)
        };

        let d_ctrl = alloc(4)?;
        let greedy_id = alloc(4)?;
        let greedy_val = alloc(4)?;

        let exl3_dense = if weights.has_any_exl3_dense() {
            let max_k = weights.max_exl3_k.next_multiple_of(128);
            let sc = Exl3DenseScratch::alloc(ctx, chunk, max_k)?;
            vram_bytes += sc.vram_bytes();
            Some(sc)
        } else {
            None
        };

        let exl3_moe = if weights.has_any_exl3_moe() {
            let sc = Exl3MoeScratch::alloc(ctx, chunk, top_k, h, weights.max_expert_inter, 4)?;
            vram_bytes += sc.uids.len()
                + sc.ucount.len()
                + sc.members.len()
                + sc.xg.len()
                + sc.xu.len()
                + sc.xd.len()
                + sc.z.len()
                + sc.slot_y.len();
            Some(sc)
        } else {
            None
        };

        Ok(Self {
            hidden,
            normed,
            mixer_out,
            mamba_proj,
            mamba_xbc,
            mamba_y,
            mamba_gated,
            attn_q,
            attn_k,
            attn_v,
            gqa_scratch,
            router_logits,
            router_picks,
            router_weights,
            routed_out_f32,
            routed_out_bf16,
            shared_mid,
            shared_out_bf16,
            exl3_dense,
            exl3_moe,
            dense_moe_mid,
            dense_moe_out,
            d_ctrl,
            greedy_id,
            greedy_val,
            h_embed_stage: Vec::with_capacity(chunk * h),
            h_logits: Vec::new(),
            vram_bytes,
        })
    }

    fn read_routes(
        &self,
        stream: &Stream,
        cfg: &NemotronHConfig,
        rows: usize,
        moe_idx: usize,
        trace_dir: Option<&Path>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let top_k = cfg.num_experts_per_tok;
        let mut picks = vec![0i32; rows * top_k];
        let mut weights = vec![0.0f32; rows * top_k];
        let mut input = trace_dir.map(|_| vec![0u16; rows * cfg.hidden_size]);
        let copies = (|| -> m3tis_cuda::Result<()> {
            unsafe {
                stream.dtoh_async(picks.as_mut_ptr().cast(), self.router_picks.ptr(), picks.len() * 4)?;
                stream.dtoh_async(weights.as_mut_ptr().cast(), self.router_weights.ptr(), weights.len() * 4)?;
                if let Some(x) = &mut input {
                    stream.dtoh_async(x.as_mut_ptr().cast(), self.normed.ptr(), x.len() * 2)?;
                }
            }
            Ok(())
        })();
        // Drain earlier copies before releasing their destinations on a submission error.
        stream.synchronize()?;
        copies?;
        if let (Some(dir), Some(x)) = (trace_dir, input) {
            let mut out = std::fs::OpenOptions::new().create(true).append(true)
                .open(dir.join(format!("layer_{moe_idx:02}.bin")))?;
            // sigmoid_router_topk already multiplies by routed_scaling_factor.
            write_trace_frame(&mut out, moe_idx, cfg.hidden_size, top_k, &x, &picks, &weights)?;
        }
        Ok((picks, weights))
    }
}

fn observe_expert(profile: &mut ReapProfile, key: usize, weight: f32, output: &[f32]) {
    let mut sq = 0.0;
    let mut max = f32::NEG_INFINITY;
    for &v in output {
        sq += v * v;
        max = max.max(v);
    }
    profile.observe(key, weight, sq.sqrt(), max);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_forward_rows(
    stream: &Stream,
    cfg: &NemotronHConfig,
    weights: &NemotronHWeights,
    state: &mut NemotronHState,
    sc: &Scratch,
    nh_ops: &NemotronHOps,
    glm_ops: &GlmOpsKernels,
    inkling_ops: &Inkling2OpsKernels,
    linear: &LinearKernels,
    exl3_dense: Option<&Exl3DenseKernels>,
    exl3_moe: Option<&Exl3MoeKernels>,
    reap_trace_dir: Option<&Path>,
    mut reap_profile: Option<&mut ReapProfile>,
    rows: usize,
    pos0: usize,
    use_ctrl: bool,
    run_last_logits: bool,
) -> Result<()> {
    debug_assert!((1..=MAX_PREFILL_CHUNK).contains(&rows));
    let h = cfg.hidden_size;
    let eps = cfg.layer_norm_epsilon;
    let ctrl_ptr = if use_ctrl { sc.d_ctrl.ptr() } else { 0 };
    let exl3_d_sc = sc.exl3_dense.as_ref();

    let mut moe_idx = 0;
    for (li, &kind) in cfg.layers.iter().enumerate() {
        let lw = &weights.layers[li];
        glm_ops.rmsnorm_bf16(
            stream,
            sc.hidden.ptr(),
            h,
            lw.norm_w.ptr(),
            sc.normed.ptr(),
            h,
            rows,
            h,
            eps,
        )?;

        match (&lw.mixer, kind) {
            (MixerWeights::Mamba(mw), BlockKind::Mamba { mamba_idx }) => {
                let stride = mw.in_proj.n();
                mw.in_proj.project(
                    stream,
                    linear,
                    exl3_dense,
                    exl3_d_sc,
                    sc.normed.ptr(),
                    h,
                    sc.mamba_proj.ptr(),
                    stride,
                    rows,
                    true,
                )?;
                let ms = &state.mamba_layers[mamba_idx];
                let ssd_p = SsdParams {
                    a_log: mw.a_log.ptr(),
                    d: mw.d.ptr(),
                    dt_bias: mw.dt_bias.ptr(),
                    dt_min: cfg.time_step_limit.0,
                    dt_max: cfg.time_step_limit.1,
                };
                if rows == 1 {
                    nh_ops.conv1d_silu_step(
                        stream,
                        sc.mamba_proj.ptr(),
                        mw.conv_w.ptr(),
                        mw.conv_bias.ptr(),
                        ms.conv_state.ptr(),
                        sc.mamba_xbc.ptr(),
                        stride,
                    )?;
                    nh_ops.ssd_step(
                        stream,
                        sc.mamba_proj.ptr(),
                        sc.mamba_xbc.ptr(),
                        ssd_p,
                        ms.ssm_state.ptr(),
                        sc.mamba_y.ptr(),
                        stride,
                    )?;
                } else {
                    nh_ops.conv1d_silu_prefill(
                        stream,
                        sc.mamba_proj.ptr(),
                        mw.conv_w.ptr(),
                        mw.conv_bias.ptr(),
                        ms.conv_state.ptr(),
                        sc.mamba_xbc.ptr(),
                        stride,
                        rows,
                    )?;
                    nh_ops.ssd_prefill(
                        stream,
                        sc.mamba_proj.ptr(),
                        sc.mamba_xbc.ptr(),
                        ssd_p,
                        ms.ssm_state.ptr(),
                        sc.mamba_y.ptr(),
                        stride,
                        rows,
                    )?;
                }
                nh_ops.rmsnorm_gated(
                    stream,
                    sc.mamba_y.ptr(),
                    sc.mamba_proj.ptr(),
                    mw.norm_w.ptr(),
                    sc.mamba_gated.ptr(),
                    stride,
                    rows,
                    eps,
                )?;
                mw.out_proj.project(
                    stream,
                    linear,
                    exl3_dense,
                    exl3_d_sc,
                    sc.mamba_gated.ptr(),
                    INNER,
                    sc.mixer_out.ptr(),
                    h,
                    rows,
                    false,
                )?;
                nh_ops.residual_add_bf16(stream, sc.hidden.ptr(), sc.mixer_out.ptr(), 0, rows * h)?;
            }
            (MixerWeights::Attention(aw), BlockKind::Attention { attn_idx }) => {
                let q_dim = cfg.attn_q_dim();
                let kv_dim = cfg.attn_kv_dim();
                aw.q_proj.project(
                    stream,
                    linear,
                    exl3_dense,
                    exl3_d_sc,
                    sc.normed.ptr(),
                    h,
                    sc.attn_q.ptr(),
                    q_dim,
                    rows,
                    false,
                )?;
                aw.k_proj.project(
                    stream,
                    linear,
                    exl3_dense,
                    exl3_d_sc,
                    sc.normed.ptr(),
                    h,
                    sc.attn_k.ptr(),
                    kv_dim,
                    rows,
                    false,
                )?;
                aw.v_proj.project(
                    stream,
                    linear,
                    exl3_dense,
                    exl3_d_sc,
                    sc.normed.ptr(),
                    h,
                    sc.attn_v.ptr(),
                    kv_dim,
                    rows,
                    false,
                )?;
                let kv = state.attn_layers[attn_idx].view(state.max_ctx);
                nh_ops.nope_gqa_kv_write(
                    stream,
                    sc.attn_k.ptr(),
                    sc.attn_v.ptr(),
                    kv,
                    rows,
                    pos0,
                    ctrl_ptr,
                )?;
                if rows == 1 {
                    nh_ops.nope_gqa_decode(
                        stream,
                        sc.attn_q.ptr(),
                        kv,
                        sc.mamba_gated.ptr(),
                        &sc.gqa_scratch,
                        1,
                        pos0,
                        ctrl_ptr,
                    )?;
                } else {
                    debug_assert!(!use_ctrl);
                    nh_ops.nope_gqa_prefill(
                        stream,
                        sc.attn_q.ptr(),
                        kv,
                        sc.mamba_gated.ptr(),
                        rows,
                        pos0,
                    )?;
                }
                aw.o_proj.project(
                    stream,
                    linear,
                    exl3_dense,
                    exl3_d_sc,
                    sc.mamba_gated.ptr(),
                    q_dim,
                    sc.mixer_out.ptr(),
                    h,
                    rows,
                    false,
                )?;
                nh_ops.residual_add_bf16(stream, sc.hidden.ptr(), sc.mixer_out.ptr(), 0, rows * h)?;
            }
            (MixerWeights::Moe(mw), BlockKind::Moe) => {
                let e_cnt = cfg.n_routed_experts;
                let top_k = cfg.num_experts_per_tok;
                linear.linear_bf16(
                    stream,
                    sc.normed.ptr(),
                    h,
                    mw.gate_w.ptr(),
                    sc.router_logits.ptr(),
                    e_cnt,
                    rows,
                    e_cnt,
                    h,
                    true,
                )?;
                nh_ops.sigmoid_router_topk(
                    stream,
                    sc.router_logits.ptr(),
                    mw.gate_bias.ptr(),
                    sc.router_picks.ptr(),
                    sc.router_weights.ptr(),
                    rows,
                    e_cnt,
                    top_k,
                    cfg.routed_scaling_factor,
                )?;
                let base = moe_idx * e_cnt;
                let host_routes = reap_trace_dir.is_some() || reap_profile.is_some()
                    || matches!(&mw.routed, RoutedExperts::Dense { .. });
                let (h_picks, h_wts) = if host_routes {
                    sc.read_routes(stream, cfg, rows, moe_idx, reap_trace_dir)?
                } else {
                    (Vec::new(), Vec::new())
                };
                moe_idx += 1;
                match &mw.routed {
                    RoutedExperts::Exl3Resident(ex) => {
                        let moe_k = exl3_moe.ok_or("missing Exl3MoeKernels for EXL3 MoE")?;
                        let moe_sc = sc.exl3_moe.as_ref().ok_or("missing Exl3MoeScratch")?;
                        moe_k.run_moe_relu2_resident(
                            stream,
                            &ex.view,
                            moe_sc,
                            sc.normed.ptr(),
                            h,
                            InputDType::Bf16,
                            sc.router_picks.ptr(),
                            sc.router_weights.ptr(),
                            sc.routed_out_f32.ptr(),
                            rows,
                            top_k,
                            Some(ex.logical_inter),
                        )?;
                        if let Some(profile) = reap_profile.as_deref_mut() {
                            // Reuse the resident down GEMM in z. With null weights the common
                            // epilogue writes unweighted slot_y and leaves routed_out_f32 intact.
                            moe_k.run_moe_ext_part(
                                stream, &ex.view, moe_sc, sc.normed.ptr(), h, InputDType::Bf16,
                                sc.router_picks.ptr(), 0, sc.routed_out_f32.ptr(), rows, top_k,
                                true, rows * top_k, false, MoePart::Combine(moe_sc.slot_y.ptr()),
                            )?;
                            let mut slots = vec![0.0f32; rows * top_k * h];
                            unsafe {
                                stream.dtoh_async(slots.as_mut_ptr().cast(), moe_sc.slot_y.ptr(), slots.len() * 4)?;
                            }
                            stream.synchronize()?;
                            for (p, output) in slots.chunks_exact(h).enumerate() {
                                observe_expert(profile, base + h_picks[p] as usize, h_wts[p], output);
                            }
                        }
                    }
                    RoutedExperts::Dense {
                        up,
                        down,
                        logical_inter,
                        padded_inter,
                        ..
                    } => {
                        debug_assert!(!use_ctrl, "dense non-EXL3 MoE path cannot be graph-captured");
                        let mid = sc.dense_moe_mid.as_ref().ok_or("missing dense_moe_mid")?;
                        let out_row = sc.dense_moe_out.as_ref().ok_or("missing dense_moe_out")?;
                        let mut acc = vec![0.0f32; rows * h];
                        let mut row_tmp = vec![0.0f32; h];
                        for r in 0..rows {
                            let xr = sc.normed.at(r * h * 2);
                            for s in 0..top_k {
                                let e = h_picks[r * top_k + s] as usize;
                                let wt = h_wts[r * top_k + s];
                                up[e].project(
                                    stream,
                                    linear,
                                    exl3_dense,
                                    exl3_d_sc,
                                    xr,
                                    h,
                                    mid.ptr(),
                                    *padded_inter,
                                    1,
                                    false,
                                )?;
                                nh_ops.relu2_bf16(
                                    stream,
                                    mid.ptr(),
                                    mid.ptr(),
                                    1,
                                    *logical_inter,
                                    *padded_inter,
                                )?;
                                down[e].project(
                                    stream,
                                    linear,
                                    exl3_dense,
                                    exl3_d_sc,
                                    mid.ptr(),
                                    *padded_inter,
                                    out_row.ptr(),
                                    h,
                                    1,
                                    true,
                                )?;
                                unsafe {
                                    stream.dtoh_async(
                                        row_tmp.as_mut_ptr().cast(),
                                        out_row.ptr(),
                                        h * 4,
                                    )?;
                                }
                                stream.synchronize()?;
                                if let Some(profile) = reap_profile.as_deref_mut() {
                                    observe_expert(profile, base + e, wt, &row_tmp);
                                }
                                let dst = &mut acc[r * h..(r + 1) * h];
                                for j in 0..h {
                                    dst[j] += wt * row_tmp[j];
                                }
                            }
                        }
                        unsafe {
                            stream.htod_async(
                                sc.routed_out_f32.ptr(),
                                acc.as_ptr().cast(),
                                acc.len() * 4,
                            )?;
                        }
                        stream.synchronize()?;
                    }
                }
                inkling_ops.f32_to_bf16(
                    stream,
                    sc.routed_out_f32.ptr(),
                    sc.routed_out_bf16.ptr(),
                    rows * h,
                )?;
                if let (Some(su), Some(sd)) = (&mw.shared_up, &mw.shared_down) {
                    let s_stride = su.n();
                    su.project(
                        stream,
                        linear,
                        exl3_dense,
                        exl3_d_sc,
                        sc.normed.ptr(),
                        h,
                        sc.shared_mid.ptr(),
                        s_stride,
                        rows,
                        false,
                    )?;
                    nh_ops.relu2_bf16(
                        stream,
                        sc.shared_mid.ptr(),
                        sc.shared_mid.ptr(),
                        rows,
                        cfg.moe_shared_expert_intermediate_size,
                        s_stride,
                    )?;
                    sd.project(
                        stream,
                        linear,
                        exl3_dense,
                        exl3_d_sc,
                        sc.shared_mid.ptr(),
                        s_stride,
                        sc.shared_out_bf16.ptr(),
                        h,
                        rows,
                        false,
                    )?;
                    nh_ops.residual_add_bf16(
                        stream,
                        sc.hidden.ptr(),
                        sc.routed_out_bf16.ptr(),
                        sc.shared_out_bf16.ptr(),
                        rows * h,
                    )?;
                } else {
                    nh_ops.residual_add_bf16(
                        stream,
                        sc.hidden.ptr(),
                        sc.routed_out_bf16.ptr(),
                        0,
                        rows * h,
                    )?;
                }
            }
            (MixerWeights::Mlp(mw), BlockKind::Mlp) => {
                let stride = mw.up_proj.n();
                mw.up_proj.project(
                    stream,
                    linear,
                    exl3_dense,
                    exl3_d_sc,
                    sc.normed.ptr(),
                    h,
                    sc.shared_mid.ptr(),
                    stride,
                    rows,
                    false,
                )?;
                nh_ops.relu2_bf16(
                    stream,
                    sc.shared_mid.ptr(),
                    sc.shared_mid.ptr(),
                    rows,
                    cfg.intermediate_size,
                    stride,
                )?;
                mw.down_proj.project(
                    stream,
                    linear,
                    exl3_dense,
                    exl3_d_sc,
                    sc.shared_mid.ptr(),
                    stride,
                    sc.mixer_out.ptr(),
                    h,
                    rows,
                    false,
                )?;
                nh_ops.residual_add_bf16(stream, sc.hidden.ptr(), sc.mixer_out.ptr(), 0, rows * h)?;
            }
            _ => return Err("nemotron_h layer weight/config mismatch".into()),
        }
    }

    if run_last_logits {
        let last_h_ptr = sc.hidden.at((rows - 1) * h * 2);
        glm_ops.rmsnorm_bf16(
            stream,
            last_h_ptr,
            h,
            weights.norm_f.ptr(),
            sc.normed.ptr(),
            h,
            1,
            h,
            eps,
        )?;
        weights.lm_head.project(
            stream,
            linear,
            exl3_dense,
            exl3_d_sc,
            sc.normed.ptr(),
            h,
            state.last_logits.ptr(),
            cfg.vocab_size,
            1,
            true,
        )?;
    }
    Ok(())
}

#[test]
fn calibration_uses_unweighted_norm_and_signed_max() {
    let mut profile = ReapProfile::new(2, 3);
    observe_expert(&mut profile, 4, 2.5, &[-3., -4.]);
    let stats = profile.stats[4];
    assert_eq!(stats.count, 1);
    assert_eq!(stats.ean_sum, 5.);
    assert_eq!(stats.weighted_ean_sum, 12.5);
    assert_eq!(stats.max_activation, -3.);
}
