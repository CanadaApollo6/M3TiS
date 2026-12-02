//! Clean-room Apache-2.0 Inkling-2-Mini (`inkling2_loop`) inference engine for M3TiS.
//!
//! Architecture highlights (`thinkingmachines/Inkling-2-Mini`, 26.4B total / 24 physical layers):
//! - Looped Transformer: 6 prelude layers (`0..6`), 12 core layers (`6..18`) executed 3 times with
//!   cross-pass AttnRes messages & rank-64 gated controllers, and 6 coda layers (`18..24`) -> 48 logical visits.
//! - Block Attention Residuals (`AttnRes`, block size 6, `normalize_values = true`).
//! - Hybrid Attention: 20/24 physical (40/48 logical) SWA-1024 local layers with static W=4 short-convs;
//!   4/24 physical (8/48 logical) global layers (`5, 11, 17, 23`) with dynamic W=4 K/V short-convs
//!   and logarithmic position scaling (`tau = 1 + 0.1 * ln(max((pos+1)/8192, 1))`).
//! - Relative position bias (`d_rel = 16, rel_extent = 1024`), Q/K/R L2 clipping, per-token per-head sinks,
//!   and sigmoid-gated attention output (NO RoPE in the main backbone).
//! - Sparse MoE (`128` routed experts, `top_k = 8`, sigmoid+bias router, `route_scale = 8.0`, softcapped SwiGLU):
//!   native NVFP4 on layers `0..19` (`10.66 GiB`) and native MXFP8 on layers `20..23` (`3.91 GiB`) —
//!   100% VRAM-resident on a single RTX 3090 with zero CPU/NVMe streaming!
//! - Zero-overhead load-time PEFT LoRA GPU fusion (`harness-hub/Inkling-2-Mini-pi-adapted` default).

use crate::dflash_gen::{is_dflash_dir, DFlashGenDrafter};
use crate::engine::{ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions, ModelArch};
use crate::glm53::{GenerateResult, LoadSummary, SpecDecodeStats};
use crate::inkling2_dspark::{DraftKvSnapshot, Inkling2DSparkConfig, Inkling2DSparkDrafter};
use crate::vision::{
    detect_vision_spec, encode_images_on_demand, validate_vision_spans, vision_prefix_compatible,
    EncodedImage, VisionEmbedSpan, VisionSpanKey, VisionSpec,
};
use m3tis_cache::PoolStats;
use m3tis_cuda::inkling2_dspark::Inkling2DSparkKernels;
use m3tis_cuda::inkling2_ops::Inkling2OpsKernels;
use m3tis_cuda::linear::{LinearKernels, Q4Weight};
use m3tis_cuda::nvfp4_moe::Nvfp4MoeKernels;
use m3tis_cuda::tiered_kv::{ColdKvFormat, TieredKvConfig, TieredKvKernels, TieredKvLayer, TieredKvSnapshot};
use m3tis_cuda::{CuDevicePtr, CudaContext, CudaGraphExec, DeviceBuf, Event, PinnedHostBuf, Stream};
use m3tis_format::image::DecodedImage;
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::lora::PeftLoraAdapter;
use m3tis_format::safetensors::SafetensorsIndex;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub hidden: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub nh_q: usize,
    pub nh_kv: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window: usize,
    pub sconv_k: usize,
    pub rms_eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_n_floor: f32,
    pub log_alpha: f32,
    pub n_layers_per_block: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub route_scale: f32,
    pub final_logit_softcap: f32,
    pub eos_token_id: i32,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_local: Vec<bool>,
    pub is_mxfp8: Vec<bool>,
}

impl Inkling2Config {
    pub fn from_ckpt_dir(ckpt_dir: &Path) -> Result<Self, Box<dyn Error>> {
        let cfg_raw = fs::read(ckpt_dir.join("config.json"))?;
        let root = parse_json(&cfg_raw).map_err(|e| format!("invalid config.json: {e}"))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let num_layers = tc.get_i64("num_hidden_layers").unwrap_or(24) as usize;
        let hidden = tc.get_i64("hidden_size").unwrap_or(2304) as usize;
        let vocab_size = tc.get_i64("vocab_size").unwrap_or(201024) as usize;
        let unpadded_vocab_size = tc
            .get_i64("unpadded_vocab_size")
            .unwrap_or(vocab_size as i64) as usize;
        let nh_q = tc.get_i64("num_attention_heads").unwrap_or(24) as usize;
        let nh_kv = tc.get_i64("num_key_value_heads").unwrap_or(8) as usize;
        let head_dim = tc.get_i64("head_dim").unwrap_or(128) as usize;
        let d_rel = tc.get_i64("d_rel").unwrap_or(16) as usize;
        let rel_extent = tc.get_i64("rel_extent").unwrap_or(1024) as usize;
        let sliding_window = tc.get_i64("sliding_window_size").unwrap_or(1024) as usize;
        let sconv_k = tc.get_i64("sconv_kernel_size").unwrap_or(4) as usize;
        let rms_eps = tc.get_f64("rms_norm_eps").unwrap_or(1e-6) as f32;
        let qk_clip = tc.get_f64("qk_l2_clip_threshold").unwrap_or(22.627416997969522) as f32;
        let rel_clip = tc.get_f64("rel_l2_clip_threshold").unwrap_or(8.0) as f32;
        let log_n_floor = tc.get_f64("log_scaling_n_floor").unwrap_or(8192.0) as f32;
        let log_alpha = tc.get_f64("log_scaling_alpha").unwrap_or(0.1) as f32;
        let n_layers_per_block = tc.get_i64("n_layers_per_attn_res_block").unwrap_or(6) as usize;
        let num_experts = tc.get_i64("n_routed_experts").unwrap_or(128) as usize;
        let top_k = tc.get_i64("num_experts_per_tok").unwrap_or(8) as usize;
        let inter = tc.get_i64("intermediate_size").unwrap_or(1152) as usize;
        let gate_softcap = tc.get_f64("mlp_gate_softcap").unwrap_or(4.0) as f32;
        let up_softcap = tc.get_f64("mlp_up_softcap").unwrap_or(25.0) as f32;
        let route_scale = tc.get_f64("route_scale").unwrap_or(8.0) as f32;
        let final_logit_softcap = tc.get_f64("final_logit_softcapping").unwrap_or(30.0) as f32;
        let eos_token_id = root
            .get_i64("eos_token_id")
            .or_else(|| tc.get_i64("eos_token_id"))
            .unwrap_or(200006) as i32;

        let lc = tc.get("loop_config");
        let core_start = lc.and_then(|v| v.get_i64("core_start")).unwrap_or(6) as usize;
        let core_end = lc.and_then(|v| v.get_i64("core_end")).unwrap_or(18) as usize;
        let num_passes = lc.and_then(|v| v.get_i64("num_passes")).unwrap_or(3) as usize;
        let gate_rank = lc.and_then(|v| v.get_i64("gate_rank")).unwrap_or(64) as usize;

        let mut is_local = vec![false; num_layers];
        if let Some(arr) = tc.get("local_layer_ids").and_then(JsonVal::as_arr) {
            for item in arr {
                if let Some(id) = item.as_i64() {
                    if (id as usize) < num_layers {
                        is_local[id as usize] = true;
                    }
                }
            }
        } else {
            for l in 0..num_layers {
                is_local[l] = (l + 1) % n_layers_per_block != 0;
            }
        }

        // Parse hf_quant_config.json to determine which MoE layers are MXFP8 vs NVFP4.
        let mut is_mxfp8 = vec![false; num_layers];
        let qcfg_path = ckpt_dir.join("hf_quant_config.json");
        if qcfg_path.is_file() {
            let qraw = fs::read(&qcfg_path)?;
            let qval = parse_json(&qraw).map_err(|e| format!("invalid hf_quant_config.json: {e}"))?;
            if let Some(groups) = qval
                .get("model")
                .and_then(|m| m.get("parameter_groups"))
                .and_then(JsonVal::as_arr)
            {
                for g in groups {
                    if g.get_str("compute_dtype") == Some("mxfp8") {
                        if let Some(ts) = g.get("tensors").and_then(JsonVal::as_arr) {
                            for t in ts {
                                if let Some(name) = t.as_str() {
                                    for l in 0..num_layers {
                                        if name == format!("model.llm.layers.{l}.mlp.experts.w13_weight") {
                                            is_mxfp8[l] = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if num_experts == 0 || num_experts > 256 {
            return Err(format!(
                "inkling2 config n_routed_experts={num_experts} out of supported range 1..=256"
            )
            .into());
        }
        if top_k == 0 || top_k > 16 || top_k > num_experts {
            return Err(format!(
                "inkling2 config num_experts_per_tok={top_k} out of supported range 1..={} (num_experts={num_experts})",
                16.min(num_experts)
            )
            .into());
        }

        Ok(Self {
            hidden,
            num_layers,
            vocab_size,
            unpadded_vocab_size,
            nh_q,
            nh_kv,
            head_dim,
            d_rel,
            rel_extent,
            sliding_window,
            sconv_k,
            rms_eps,
            qk_clip,
            rel_clip,
            log_n_floor,
            log_alpha,
            n_layers_per_block,
            num_experts,
            top_k,
            inter,
            gate_softcap,
            up_softcap,
            route_scale,
            final_logit_softcap,
            eos_token_id,
            core_start,
            core_end,
            num_passes,
            gate_rank,
            is_local,
            is_mxfp8,
        })
    }

    /// Ordered `(physical_layer, pass_idx)` execution schedule (`48` logical visits for Inkling-2-Mini).
    pub fn visits(&self) -> Vec<(usize, usize)> {
        let mut v = Vec::with_capacity(
            self.num_layers + (self.num_passes.saturating_sub(1)) * (self.core_end - self.core_start),
        );
        for l in 0..self.core_start {
            v.push((l, 0));
        }
        for p in 0..self.num_passes {
            for l in self.core_start..self.core_end {
                v.push((l, p));
            }
        }
        for l in self.core_end..self.num_layers {
            v.push((l, 0));
        }
        v
    }
}

enum DenseLinear {
    Bf16 { buf: DeviceBuf, n: usize, k: usize },
    Q4(Q4Weight),
}

impl DenseLinear {
    fn vram_bytes(&self) -> usize {
        match self {
            DenseLinear::Bf16 { buf, .. } => buf.len(),
            DenseLinear::Q4(q) => q.vram_bytes(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        lin: &LinearKernels,
        stream: &Stream,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> m3tis_cuda::Result<()> {
        match self {
            DenseLinear::Bf16 { buf, n, k } => {
                lin.linear_bf16(stream, x_ptr, x_stride, buf.ptr(), out_ptr, out_stride, rows, *n, *k, out_f32)
            }
            DenseLinear::Q4(q) => {
                lin.linear_q4(stream, x_ptr, x_stride, q, out_ptr, out_stride, rows, out_f32)
            }
        }
    }
}

enum ShortConvWeight {
    Static {
        w: DeviceBuf, // [C, 4] BF16
    },
    Dynamic {
        static_w: DeviceBuf,    // [4, C] BF16
        weight_proj: DeviceBuf, // [nh_kv * 4, D] BF16
    },
}

impl ShortConvWeight {
    fn vram_bytes(&self) -> usize {
        match self {
            ShortConvWeight::Static { w } => w.len(),
            ShortConvWeight::Dynamic { static_w, weight_proj } => static_w.len() + weight_proj.len(),
        }
    }
}

struct LoopControllerWeights {
    // 4 streams in order: 0=attn, 1=k, 2=v, 3=mlp
    down: [DeviceBuf; 4],        // each [gate_rank, 2*D] BF16
    gain_forget: [DeviceBuf; 4], // each [2*D, gate_rank] BF16 (stacked [gain; forget])
}

impl LoopControllerWeights {
    fn vram_bytes(&self) -> usize {
        self.down.iter().map(|b| b.len()).sum::<usize>()
            + self.gain_forget.iter().map(|b| b.len()).sum::<usize>()
    }
}

enum ExpertWeights {
    Nvfp4 {
        w13_u8: DeviceBuf,
        w13_scale: DeviceBuf,
        w13_gs: DeviceBuf,
        w13_gs_host: Vec<f32>,
        w2_u8: DeviceBuf,
        w2_scale: DeviceBuf,
        w2_gs: DeviceBuf,
        w2_gs_host: Vec<f32>,
    },
    Mxfp8 {
        w13_fp8: DeviceBuf,
        w13_scale: DeviceBuf,
        w2_fp8: DeviceBuf,
        w2_scale: DeviceBuf,
    },
    /// Graceful Pinned-RAM fallback when GPU VRAM is shared or < 18 GiB (e.g., 16 GiB RTX 4080/5080).
    Nvfp4Pinned {
        w13_u8: PinnedHostBuf,
        w13_scale: PinnedHostBuf,
        w13_gs_host: Vec<f32>,
        w2_u8: PinnedHostBuf,
        w2_scale: PinnedHostBuf,
        w2_gs_host: Vec<f32>,
    },
    Mxfp8Pinned {
        w13_fp8: PinnedHostBuf,
        w13_scale: PinnedHostBuf,
        w2_fp8: PinnedHostBuf,
        w2_scale: PinnedHostBuf,
    },
}

impl ExpertWeights {
    fn is_pinned(&self) -> bool {
        matches!(self, ExpertWeights::Nvfp4Pinned { .. } | ExpertWeights::Mxfp8Pinned { .. })
    }

    fn vram_bytes(&self) -> usize {
        match self {
            ExpertWeights::Nvfp4 {
                w13_u8,
                w13_scale,
                w13_gs,
                w2_u8,
                w2_scale,
                w2_gs,
                ..
            } => {
                w13_u8.len()
                    + w13_scale.len()
                    + w13_gs.len()
                    + w2_u8.len()
                    + w2_scale.len()
                    + w2_gs.len()
            }
            ExpertWeights::Mxfp8 {
                w13_fp8,
                w13_scale,
                w2_fp8,
                w2_scale,
            } => w13_fp8.len() + w13_scale.len() + w2_fp8.len() + w2_scale.len(),
            ExpertWeights::Nvfp4Pinned { .. } | ExpertWeights::Mxfp8Pinned { .. } => 0,
        }
    }
}

struct Inkling2Layer {
    is_local: bool,
    // Norms: for local layers `[1, D]` (`attn_norm`); for full layers `[3, D]` (`[q, k, v]_input_norm`)
    attn_norm: DeviceBuf,
    mlp_norm: DeviceBuf,
    // Attention projections
    wq: DenseLinear,
    wk: DenseLinear,
    wv: DenseLinear,
    wo: DenseLinear,
    wr: DenseLinear,
    gate_attn: DenseLinear,
    sink_proj: DeviceBuf, // [nh_q, D] BF16 (tiny)
    q_scale: DeviceBuf,   // [nh_q, head_dim] BF16
    r_scale: DeviceBuf,   // [nh_q, d_rel] BF16
    rel_proj_t: DeviceBuf, // [rel_extent, d_rel] BF16 (transposed at load time)
    // Short convolutions
    k_sconv: ShortConvWeight,
    v_sconv: ShortConvWeight,
    attn_sconv: DeviceBuf, // [D, 4] BF16
    mlp_sconv: DeviceBuf,  // [D, 4] BF16
    // Loop message controllers (present for layers `core_start..core_end`)
    controllers: Option<LoopControllerWeights>,
    // MoE router + experts
    router_w: DeviceBuf,    // [E, D] BF16
    router_bias: DeviceBuf, // [E] F32
    experts: ExpertWeights,
}

struct VisitCache {
    kv: TieredKvLayer,
    k_conv: DeviceBuf,    // [3, nh_kv * head_dim] BF16
    v_conv: DeviceBuf,    // [3, nh_kv * head_dim] BF16
    attn_conv: DeviceBuf, // [3, D] BF16
    mlp_conv: DeviceBuf,  // [3, D] BF16
}

/// Per-visit 11-slot SConv history ring (`[3 + 8, C]` BF16) for O(1) bit-exact speculative rollback.
struct VisitSconvHist {
    k_hist: DeviceBuf,    // [11, nh_kv * head_dim] BF16
    v_hist: DeviceBuf,    // [11, nh_kv * head_dim] BF16
    attn_hist: DeviceBuf, // [11, D] BF16
    mlp_hist: DeviceBuf,  // [11, D] BF16
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogitsMode {
    None,
    LastOnly,
    AllRows,
}

struct Scratch {
    max_rows: usize,
    // AttnRes residual block stack: [5, max_rows, D] BF16
    stack: DeviceBuf,
    prelude_partial: DeviceBuf, // [max_rows, D] BF16
    bank: DeviceBuf,            // [2, max_rows, D] BF16
    // Loop message / AttnRes F32 buffers
    dest_f32: DeviceBuf,     // [3, max_rows, D] F32
    msg_f32: DeviceBuf,      // [4, max_rows, D] F32
    pair_bf16: DeviceBuf,    // [3, max_rows, 2*D] BF16
    ctrl_h_bf16: DeviceBuf,  // [max_rows, gate_rank] BF16
    ctrl_gf_f32: DeviceBuf,  // [3, max_rows, 2*D] F32
    // Sublayer activations
    x_qkv: DeviceBuf,     // [3, max_rows, D] BF16
    q_buf: DeviceBuf,     // [max_rows, nh_q * head_dim] BF16
    r_buf: DeviceBuf,     // [max_rows, nh_q * d_rel] BF16
    gate_buf: DeviceBuf,  // [max_rows, nh_q * head_dim] BF16
    sink_buf: DeviceBuf,  // [max_rows, nh_q] BF16
    k_buf: DeviceBuf,     // [max_rows, nh_kv * head_dim] BF16
    v_buf: DeviceBuf,     // [max_rows, nh_kv * head_dim] BF16
    k_dyn: DeviceBuf,     // [max_rows, nh_kv * 4] BF16
    v_dyn: DeviceBuf,     // [max_rows, nh_kv * 4] BF16
    kv_conv_tmp: DeviceBuf, // [max_rows, nh_kv * head_dim] BF16
    attn_out: DeviceBuf,  // [max_rows, nh_q * head_dim] BF16
    o_proj: DeviceBuf,    // [max_rows, D] BF16
    attn_conv: DeviceBuf, // [max_rows, D] BF16
    mlp_in: DeviceBuf,    // [max_rows, D] BF16
    moe_out: DeviceBuf,   // [max_rows, D] BF16
    mlp_conv: DeviceBuf,  // [max_rows, D] BF16
    // MoE decode & router scratch
    router_logits: DeviceBuf, // [max_rows, E] F32
    expert_ids: DeviceBuf,    // [max_rows, top_k] I32
    route_w: DeviceBuf,       // [max_rows, top_k] F32
    moe_mid: DeviceBuf,       // [max_rows, top_k, inter] BF16 (decode & prefill sorted mid)
    // Zero-sync GPU small-batch expert grouper buffers (used for 2 <= rows <= 256!)
    moe_unique_experts: DeviceBuf, // [E] I32
    moe_expert_offsets: DeviceBuf, // [E + 1] I32
    moe_num_active: DeviceBuf,     // [1] I32
    // MoE grouped-expert prefill scratch (single reusable expert BF16 buffer = 10.6 MiB!)
    exp_w_bf16: DeviceBuf,     // [2*inter, D] BF16
    stage_exp_w: DeviceBuf,    // [2*inter * D] U8 (5.3 MiB single-expert DMA staging for pinned overflow)
    stage_exp_s: DeviceBuf,    // [2*inter * (D / 16)] U8 (332 KiB scale DMA staging)
    sorted_x: DeviceBuf,       // [max_rows * top_k, D] BF16
    sorted_gu: DeviceBuf,      // [max_rows * top_k, 2*inter] BF16 (or per-expert max)
    sorted_y: DeviceBuf,       // [max_rows * top_k, D] BF16
    sorted_src_rows: DeviceBuf, // [max_rows * top_k] I32
    sorted_gammas: DeviceBuf,  // [max_rows * top_k] F32
    tok_slot_pos: DeviceBuf,   // [max_rows * top_k] I32
    // Split-K FlashDecoding scratch (rows <= 8 x 16 splits, OR prefill multi-split cold attention)
    sk_slots: usize,
    sk_m: DeviceBuf,
    sk_l: DeviceBuf,
    sk_o: DeviceBuf,
    // Prefill cold+sink initial softmax state (`[max_rows, nh_q]` + `[max_rows, nh_q, 128]`, only when tiered KV active)
    cold_init_m: Option<DeviceBuf>,
    cold_init_l: Option<DeviceBuf>,
    cold_init_o: Option<DeviceBuf>,
    // Logits scratch (`[8, unpadded_vocab_size]` F32 so both 1-row decode & 8-row MTP verify fit!)
    logits_f32: DeviceBuf,
    argmax_part_val: DeviceBuf, // [8, 32] F32
    argmax_part_idx: DeviceBuf, // [8, 32] I32
    d_argmax: DeviceBuf,        // [8] I32
    h_argmax: PinnedHostBuf,    // [8] I32 (32-byte greedy verify D2H!)
    embed_tmp: DeviceBuf,       // [max_rows, D] BF16
}

enum PrefixDraftSnapshot {
    DSpark(DraftKvSnapshot),
    DFlash { ctx_log: Vec<u16>, ctx_log_start: usize },
}

struct PrefixSnapshot {
    tokens: Vec<i32>,
    vision_spans: Vec<VisionSpanKey>,
    // Packed host copy of all 48 visits' active KV + sconv states (for instant multi-turn reuse!)
    visit_kv: Vec<TieredKvSnapshot>,
    visit_sconv: Vec<Vec<u8>>,
    draft_kv: Option<PrefixDraftSnapshot>,
}

struct Inkling2DFlashRuntime {
    drafter: DFlashGenDrafter,
    taps_buf: DeviceBuf, // [max_rows, n_taps, D] BF16
    ctx_log: Vec<u16>,
    ctx_log_start: usize,
    ctx_log_cap: Option<usize>, // Some(max_sliding_window) when all layers are SWA; bounds host RAM!
}

impl Inkling2DFlashRuntime {
    fn trim_ctx_log(&mut self, exact: bool) {
        let Some(cap) = self.ctx_log_cap else {
            return;
        };
        let d = self.drafter.cfg.hidden_size;
        let rows = self.ctx_log.len() / d;
        let limit = if exact { cap } else { cap.saturating_mul(2) };
        if rows > limit {
            let drop_rows = rows - cap;
            self.ctx_log.drain(..drop_rows * d);
            self.ctx_log_start += drop_rows;
        }
    }
}

enum Inkling2Drafter {
    DSpark(Inkling2DSparkDrafter),
    DFlash(Inkling2DFlashRuntime),
}

impl Inkling2Drafter {
    fn vram_bytes(&self) -> usize {
        match self {
            Self::DSpark(dr) => dr.vram_bytes(),
            Self::DFlash(rt) => rt.drafter.vram_bytes + rt.taps_buf.len(),
        }
    }

    fn block_size(&self) -> usize {
        match self {
            Self::DSpark(dr) => dr.cfg.block_size,
            Self::DFlash(rt) => rt.drafter.cfg.block_size,
        }
    }

    fn target_layer_ids(&self) -> &[usize] {
        match self {
            Self::DSpark(dr) => &dr.cfg.target_layer_ids,
            Self::DFlash(rt) => &rt.drafter.cfg.target_layer_ids,
        }
    }

    fn taps_ptr(&self) -> CuDevicePtr {
        match self {
            Self::DSpark(dr) => dr.taps_buf.ptr(),
            Self::DFlash(rt) => rt.taps_buf.ptr(),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::DSpark(dr) => dr.reset(),
            Self::DFlash(rt) => {
                rt.drafter.reset(0);
                rt.ctx_log.clear();
                rt.ctx_log_start = 0;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct InklingGraphKey {
    rows: usize,
    capture_taps: bool,
    save_sconv_hist: bool,
    logits_mode: u8,
    with_argmax: bool,
    attn_regime: u8, // 0 = short (cold=0, pos0<=256), 1 = long (cold=0, pos0>256), 2 = tiered (cold>0)
}

pub struct Inkling2LoopEngine {
    ctx: Arc<CudaContext>,
    ckpt_dir: PathBuf,
    vision_spec: Option<VisionSpec>,
    stream: Stream,
    pub cfg: Inkling2Config,
    lin: LinearKernels,
    moe: Nvfp4MoeKernels,
    ops: Inkling2OpsKernels,
    tkv: TieredKvKernels,
    dspark_util: Option<Inkling2DSparkKernels>,
    visits: Vec<(usize, usize)>,
    first_global_visit: Option<usize>,
    any_pinned: bool,
    graphs_enabled: bool,
    // Host-resident token embeddings (0 VRAM!)
    embed_host: Vec<u16>,
    embed_norm: DeviceBuf,
    final_norm: DeviceBuf,
    lm_head: DenseLinear,
    // AttnRes queries (pre-scaled by D^-0.5, F32)
    attn_queries: Vec<DeviceBuf>, // 23 entries for physical layers 1..23
    mlp_queries: Vec<DeviceBuf>,  // 24 entries for physical layers 0..23
    output_query: DeviceBuf,      // [1, D] F32
    message_queries: Vec<DeviceBuf>, // 12 entries [4, D] F32 for core layers 6..17
    layers: Vec<Inkling2Layer>,
    caches: Vec<VisitCache>,
    sconv_hists: Vec<VisitSconvHist>,
    drafter: Option<Inkling2Drafter>,
    scratch: Scratch,
    // CUDA Driver Graph controls + async pinned host staging
    h_emb_stage: PinnedHostBuf,
    d_step_ctrl: DeviceBuf,      // [8] i32: [pos0, cold_len, hot_start, n_sink, 0, 0, 0, 0]
    h_step_ctrl: PinnedHostBuf,
    step_copy_done: Event,
    step_copy_pending: bool,
    d_commit_ctrl: DeviceBuf,    // [4] i32: [n_acc, 0, 0, 0]
    h_commit_ctrl: PinnedHostBuf,
    commit_copy_done: Event,
    commit_copy_pending: bool,
    forward_graphs: HashMap<InklingGraphKey, CudaGraphExec>,
    commit_graph: Option<CudaGraphExec>,
    max_ctx: usize,
    cur_pos: usize,
    cached_tokens: Vec<i32>,
    cached_vision: Vec<VisionSpanKey>,
    prefix_slots: usize,
    prefix_cache: Vec<PrefixSnapshot>,
    pub load_summary: LoadSummary,
    pub lora_applied: usize,
    empty_hits: Vec<u64>,
}

impl Inkling2LoopEngine {
    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        opts: &LoadOptions,
    ) -> Result<Self, Box<dyn Error>> {
        let t0 = Instant::now();
        let cfg = Inkling2Config::from_ckpt_dir(ckpt_dir)?;
        let vision_spec = detect_vision_spec(ckpt_dir)?;
        let stream = ctx.stream()?;
        let lin = LinearKernels::load(ctx)?;
        let moe = Nvfp4MoeKernels::load(ctx)?;
        let ops = Inkling2OpsKernels::load(ctx)?;
        let tkv = TieredKvKernels::load(ctx)?;
        // Enforce `hot_window >= rel_extent (1024)` so cold/sink tokens never require RelSink bias!
        let tiered_kv = opts.tiered_kv.with_min_hot_window(cfg.rel_extent);

        let idx = SafetensorsIndex::open_dir(ckpt_dir)?;

        let lora = match opts.lora_dir.as_deref() {
            Some(dir) => {
                let a = PeftLoraAdapter::open(dir)?;
                println!(
                    "[inkling2] loading PEFT LoRA {} ({} modules, r={}, alpha={}) for zero-overhead GPU fusion",
                    a.dir.display(),
                    a.len(),
                    a.default_rank,
                    a.default_alpha
                );
                Some(a)
            }
            None => None,
        };
        let mut matched_lora: HashSet<String> = HashSet::new();

        // Reusable staging buffers for dense upload + LoRA merge + Q4 pack (peak ~128 MiB).
        let max_dense_elems = (cfg.unpadded_vocab_size * cfg.hidden).min(4096 * cfg.hidden);
        let d_stage_bf16 = ctx.alloc_device(max_dense_elems * 2)?;
        let (max_lora_a_elems, max_lora_b_elems) = lora
            .as_ref()
            .map_or((1, 1), |a| {
                let (ma, mb) = a.max_ab_elems();
                (ma.max(1), mb.max(1))
            });
        let d_lora_a = ctx.alloc_device(max_lora_a_elems * 4)?;
        let d_lora_b = ctx.alloc_device(max_lora_b_elems * 4)?;

        let mut dense_vram_bytes = 0usize;
        let mut expert_vram_bytes = 0usize;

        // 1. Host-resident embeddings (`0 VRAM`!) + `embed_norm` + `norm`
        let embed_bytes = idx.read_vec("model.llm.embed.weight")?;
        let embed_host: Vec<u16> = embed_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        drop(embed_bytes);

        let embed_norm = upload_raw(ctx, &stream, &idx, "model.llm.embed_norm.weight")?;
        let final_norm = upload_raw(ctx, &stream, &idx, "model.llm.norm.weight")?;
        dense_vram_bytes += embed_norm.len() + final_norm.len();

        // 2. AttnRes queries (pre-scaled by 1 / sqrt(D) in F32)
        let q_scale_factor = (cfg.hidden as f32).powf(-0.5);
        let mut attn_queries = Vec::with_capacity(cfg.num_layers - 1);
        for i in 0..(cfg.num_layers - 1) {
            let name = format!("model.llm.attn_res.attn_queries.{i}");
            let b = upload_scaled_f32(ctx, &stream, &idx, &name, q_scale_factor)?;
            dense_vram_bytes += b.len();
            attn_queries.push(b);
        }
        let mut mlp_queries = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let name = format!("model.llm.attn_res.mlp_queries.{i}");
            let b = upload_scaled_f32(ctx, &stream, &idx, &name, q_scale_factor)?;
            dense_vram_bytes += b.len();
            mlp_queries.push(b);
        }
        let output_query = upload_scaled_f32(
            ctx,
            &stream,
            &idx,
            "model.llm.attn_res.output_query",
            q_scale_factor,
        )?;
        dense_vram_bytes += output_query.len();

        // Cross-pass message queries: assemble `[4, D]` = `(attn, k, v, mlp)` per core layer `6..18`
        let raw_q = read_f32_vec(&idx, "model.llm.middle_cycle_cross_pass_queries")?;
        let raw_kv = read_f32_vec(&idx, "model.llm.middle_cycle_cross_pass_kv_queries")?;
        let n_core = cfg.core_end - cfg.core_start;
        let mut message_queries = Vec::with_capacity(n_core);
        for lc in 0..n_core {
            let mut stacked = vec![0.0f32; 4 * cfg.hidden];
            let q_off = lc * 2 * cfg.hidden;
            for d in 0..cfg.hidden {
                stacked[0 * cfg.hidden + d] = raw_q[q_off + d] * q_scale_factor; // attn
                stacked[1 * cfg.hidden + d] = raw_kv[q_off + d] * q_scale_factor; // k
                stacked[2 * cfg.hidden + d] = raw_kv[q_off + cfg.hidden + d] * q_scale_factor; // v
                stacked[3 * cfg.hidden + d] = raw_q[q_off + cfg.hidden + d] * q_scale_factor; // mlp
            }
            let buf = ctx.alloc_device(stacked.len() * 4)?;
            unsafe {
                stream.htod_async(buf.ptr(), stacked.as_ptr() as *const u8, stacked.len() * 4)?;
            }
            dense_vram_bytes += buf.len();
            message_queries.push(buf);
        }

        // 3. LM Head (`model.llm.unembed.weight` sliced to `unpadded_vocab_size = 200058`!)
        let lm_head = load_lm_head(
            ctx,
            &stream,
            &lin,
            &idx,
            "model.llm.unembed.weight",
            cfg.unpadded_vocab_size,
            cfg.hidden,
            opts.pack_head_q4,
            &d_stage_bf16,
        )?;
        dense_vram_bytes += lm_head.vram_bytes();

        // 4. Load all 24 physical layers.
        // 3-level automatic placement:
        //   - VramNative: 100% native NVFP4 (L0..19) + lossless MXFP8 (L20..23) when >= 17.2 GiB VRAM free
        //   - VramCompactNvfp4: on-GPU MXFP8 -> NVFP4 (saves 1.78 GiB) so 24/24 layers fit 100% in VRAM on 16 GiB / shared 24 GiB!
        //   - PinnedRam: graceful PCIe DMA overflow if < 14.0 GiB VRAM free (e.g. 12 GiB GPUs).
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum LayerPlace {
            VramNative,
            VramCompactNvfp4,
            PinnedRam,
        }
        let (free_for_layers, _) = ctx.mem_info()?;
        let dense_per_layer_est = if opts.pack_dense_q4 { 20usize } else { 70usize } * 1024 * 1024;
        let has_dflash_dir = opts.drafter_dir.as_deref().is_some_and(is_dflash_dir);
        let has_mtp_file = !has_dflash_dir
            && opts
                .drafter_dir
                .as_deref()
                .is_some_and(|d| d.join("mtp.safetensors").exists());
        let mtp_est = if has_dflash_dir {
            (if opts.pack_drafter_q3 {
                260usize
            } else if opts.pack_drafter_q4 {
                320usize
            } else {
                820usize
            }) * 1024
                * 1024
        } else if has_mtp_file {
            (if opts.pack_drafter_q4 { 250usize } else { 650usize }) * 1024 * 1024
        } else {
            0
        };
        let max_ctx_est = opts.max_ctx.max(2048);
        let max_rows_est = opts.max_chunk_rows.clamp(64, 512);
        let kv_dim_est = cfg.nh_kv * cfg.head_dim;
        let swa_cap_est = (cfg.sliding_window + max_rows_est).max(2048);
        let visit_sched = cfg.visits();
        let n_global_v = visit_sched.iter().filter(|&&(l, _)| !cfg.is_local[l]).count();
        let n_local_v = visit_sched.len() - n_global_v;
        let global_layer_bytes =
            tiered_kv.estimate_layer_vram_bytes(max_ctx_est, cfg.nh_kv, cfg.head_dim, max_rows_est);
        let n_global_all = n_global_v + usize::from(has_mtp_file);
        let kv_and_scratch_est = n_global_all * global_layer_bytes
            + n_local_v * swa_cap_est * kv_dim_est * 4
            + 512usize * 1024 * 1024;
        let non_expert_reserve = cfg.num_layers * dense_per_layer_est + mtp_est + kv_and_scratch_est;
        let mut expert_vram_budget = free_for_layers.saturating_sub(non_expert_reserve);
        let nvfp4_layer_bytes = cfg.num_experts
            * (2 * cfg.inter * (cfg.hidden / 2 + cfg.hidden / 16)
                + cfg.hidden * (cfg.inter / 2 + cfg.inter / 16));
        let mxfp8_layer_bytes = cfg.num_experts
            * (2 * cfg.inter * (cfg.hidden + cfg.hidden / 32)
                + cfg.hidden * (cfg.inter + cfg.inter / 32));
        let mut layer_place = vec![LayerPlace::PinnedRam; cfg.num_layers];
        // First assign core layers (3x/token) and NVFP4 prelude/coda layers in VRAM
        for l in cfg.core_start..cfg.core_end {
            if expert_vram_budget >= nvfp4_layer_bytes {
                layer_place[l] = LayerPlace::VramNative;
                expert_vram_budget -= nvfp4_layer_bytes;
            }
        }
        for l in 0..cfg.num_layers {
            if (l < cfg.core_start || l >= cfg.core_end) && !cfg.is_mxfp8[l] {
                if expert_vram_budget >= nvfp4_layer_bytes {
                    layer_place[l] = LayerPlace::VramNative;
                    expert_vram_budget -= nvfp4_layer_bytes;
                }
            }
        }
        // Now place MXFP8 coda layers: keep lossless MXFP8 if ALL remaining fit natively, else compact to NVFP4 to keep 24/24 in VRAM!
        let mxfp8_layers: Vec<usize> = (0..cfg.num_layers).filter(|&l| cfg.is_mxfp8[l]).collect();
        let all_mxfp8_native_need = mxfp8_layers.len() * mxfp8_layer_bytes;
        if expert_vram_budget >= all_mxfp8_native_need {
            for &l in &mxfp8_layers {
                layer_place[l] = LayerPlace::VramNative;
            }
        } else {
            for &l in &mxfp8_layers {
                if expert_vram_budget >= nvfp4_layer_bytes {
                    layer_place[l] = LayerPlace::VramCompactNvfp4;
                    expert_vram_budget -= nvfp4_layer_bytes;
                }
            }
        }
        let n_vram_layers = layer_place.iter().filter(|&&p| p != LayerPlace::PinnedRam).count();
        let n_compact_layers = layer_place.iter().filter(|&&p| p == LayerPlace::VramCompactNvfp4).count();
        let n_ram_layers = cfg.num_layers - n_vram_layers;
        if n_compact_layers > 0 || n_ram_layers > 0 {
            println!(
                "[inkling2] adaptive placement ({:.2} GiB VRAM free): {n_vram_layers}/{} expert layers in VRAM ({n_compact_layers} MXFP8->NVFP4 compacted), {n_ram_layers} in Pinned Host RAM",
                free_for_layers as f64 / (1u64 << 30) as f64,
                cfg.num_layers
            );
        }

        // Tiny reusable staging buffers if any MXFP8 coda layer is compacted to NVFP4 on GPU (5.5 MiB!)
        let d_mx_stage_w = if n_compact_layers > 0 {
            Some(ctx.alloc_device(2 * cfg.inter * cfg.hidden)?)
        } else {
            None
        };
        let d_mx_stage_s = if n_compact_layers > 0 {
            Some(ctx.alloc_device(2 * cfg.inter * (cfg.hidden / 32))?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let rel_tmp = ctx.alloc_device(cfg.d_rel * cfg.rel_extent * 2)?;

        for l in 0..cfg.num_layers {
            let is_local = cfg.is_local[l];
            let pfx = format!("model.llm.layers.{l}");

            let attn_norm = if is_local {
                upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn_norm.weight"))?
            } else {
                // Stack [q_input_norm, k_input_norm, v_input_norm] into [3, D] BF16
                let mut combined = Vec::with_capacity(3 * cfg.hidden * 2);
                for sub in ["q_input_norm", "k_input_norm", "v_input_norm"] {
                    combined.extend_from_slice(&idx.read_vec(&format!("{pfx}.{sub}.weight"))?);
                }
                let buf = ctx.alloc_device(combined.len())?;
                unsafe {
                    stream.htod_async(buf.ptr(), combined.as_ptr(), combined.len())?;
                }
                buf
            };
            let mlp_norm = upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp_norm.weight"))?;

            let q_dim = cfg.nh_q * cfg.head_dim;
            let kv_dim = cfg.nh_kv * cfg.head_dim;
            let r_dim = cfg.nh_q * cfg.d_rel;

            let wq = load_dense_linear(
                ctx, &stream, &lin, &idx, lora.as_ref(), &mut matched_lora,
                &format!("{pfx}.attn.wq_du.weight"), q_dim, cfg.hidden, opts.pack_dense_q4,
                &d_stage_bf16, &d_lora_a, &d_lora_b,
            )?;
            let wk = load_dense_linear(
                ctx, &stream, &lin, &idx, lora.as_ref(), &mut matched_lora,
                &format!("{pfx}.attn.wk_dv.weight"), kv_dim, cfg.hidden, opts.pack_dense_q4,
                &d_stage_bf16, &d_lora_a, &d_lora_b,
            )?;
            let wv = load_dense_linear(
                ctx, &stream, &lin, &idx, lora.as_ref(), &mut matched_lora,
                &format!("{pfx}.attn.wv_dv.weight"), kv_dim, cfg.hidden, opts.pack_dense_q4,
                &d_stage_bf16, &d_lora_a, &d_lora_b,
            )?;
            let wo = load_dense_linear(
                ctx, &stream, &lin, &idx, lora.as_ref(), &mut matched_lora,
                &format!("{pfx}.attn.wo_ud.weight"), cfg.hidden, q_dim, opts.pack_dense_q4,
                &d_stage_bf16, &d_lora_a, &d_lora_b,
            )?;
            let wr = load_dense_linear(
                ctx, &stream, &lin, &idx, lora.as_ref(), &mut matched_lora,
                &format!("{pfx}.attn.wr_du.weight"), r_dim, cfg.hidden, opts.pack_dense_q4,
                &d_stage_bf16, &d_lora_a, &d_lora_b,
            )?;
            let gate_attn = load_dense_linear(
                ctx, &stream, &lin, &idx, lora.as_ref(), &mut matched_lora,
                &format!("{pfx}.attn.gate_attn.weight"), q_dim, cfg.hidden, opts.pack_dense_q4,
                &d_stage_bf16, &d_lora_a, &d_lora_b,
            )?;

            let sink_proj = upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn.attn_sink_proj.weight"))?;
            let q_scale = upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn.q_l2_clip.scale"))?;
            let r_scale = upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn.rel_l2_clip.scale"))?;

            // Transpose rel_logits_proj [d_rel, rel_extent] -> [rel_extent, d_rel] on GPU
            let rel_raw = idx.read_vec(&format!("{pfx}.attn.rel_logits_proj.proj"))?;
            unsafe {
                stream.htod_async(rel_tmp.ptr(), rel_raw.as_ptr(), rel_raw.len())?;
            }
            let rel_proj_t = ctx.alloc_device(rel_raw.len())?;
            ops.transpose_bf16(&stream, rel_tmp.ptr(), rel_proj_t.ptr(), cfg.d_rel, cfg.rel_extent)?;

            let (k_sconv, v_sconv) = if is_local {
                (
                    ShortConvWeight::Static {
                        w: upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn.k_sconv.weight"))?,
                    },
                    ShortConvWeight::Static {
                        w: upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn.v_sconv.weight"))?,
                    },
                )
            } else {
                (
                    ShortConvWeight::Dynamic {
                        static_w: upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn.k_sconv.static_w"))?,
                        weight_proj: upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn.k_sconv.weight_proj"))?,
                    },
                    ShortConvWeight::Dynamic {
                        static_w: upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn.v_sconv.static_w"))?,
                        weight_proj: upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn.v_sconv.weight_proj"))?,
                    },
                )
            };

            let attn_sconv = upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn_sconv.weight"))?;
            let mlp_sconv = upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp_sconv.weight"))?;

            // Looped message controllers (only on core layers `core_start..core_end`)
            let controllers = if l >= cfg.core_start && l < cfg.core_end {
                let names = ["attn", "k", "v", "mlp"];
                let mut down_v = Vec::with_capacity(4);
                let mut gf_v = Vec::with_capacity(4);
                for cname in names {
                    let d_buf = upload_raw(
                        ctx, &stream, &idx,
                        &format!("{pfx}.controllers.{cname}.down_weight"),
                    )?;
                    let g_raw = idx.read_vec(&format!("{pfx}.controllers.{cname}.gain_weight"))?;
                    let f_raw = idx.read_vec(&format!("{pfx}.controllers.{cname}.forget_weight"))?;
                    let mut gf = Vec::with_capacity(g_raw.len() + f_raw.len());
                    gf.extend_from_slice(&g_raw);
                    gf.extend_from_slice(&f_raw);
                    let gf_buf = ctx.alloc_device(gf.len())?;
                    unsafe {
                        stream.htod_async(gf_buf.ptr(), gf.as_ptr(), gf.len())?;
                    }
                    down_v.push(d_buf);
                    gf_v.push(gf_buf);
                }
                let down: [DeviceBuf; 4] = down_v.try_into().ok().unwrap();
                let gain_forget: [DeviceBuf; 4] = gf_v.try_into().ok().unwrap();
                Some(LoopControllerWeights { down, gain_forget })
            } else {
                None
            };

            let router_w = upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp.gate.weight"))?;
            let router_bias = upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp.gate.bias"))?;

            // Routed Experts: native NVFP4 (L0..19) or MXFP8 / compacted NVFP4 (L20..23) or Pinned RAM fallback
            let experts = if cfg.is_mxfp8[l] {
                match layer_place[l] {
                    LayerPlace::VramNative => ExpertWeights::Mxfp8 {
                        w13_fp8: upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp.experts.w13_weight"))?,
                        w13_scale: upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp.experts.w13_weight_scale"))?,
                        w2_fp8: upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp.experts.w2_weight"))?,
                        w2_scale: upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp.experts.w2_weight_scale"))?,
                    },
                    LayerPlace::VramCompactNvfp4 => {
                        let st_w = d_mx_stage_w.as_ref().unwrap();
                        let st_s = d_mx_stage_s.as_ref().unwrap();
                        let e_cnt = cfg.num_experts;
                        let (d_h, inter_h) = (cfg.hidden, cfg.inter);

                        // Compact w13 [E, 2*inter, D] MXFP8 -> NVFP4
                        let w13_raw = idx.read_vec(&format!("{pfx}.mlp.experts.w13_weight"))?;
                        let s13_raw = idx.read_vec(&format!("{pfx}.mlp.experts.w13_weight_scale"))?;
                        let w13_u8 = ctx.alloc_device(e_cnt * 2 * inter_h * (d_h / 2))?;
                        let w13_scale = ctx.alloc_device(e_cnt * 2 * inter_h * (d_h / 16))?;
                        let w13_gs = ctx.alloc_device(e_cnt * 4)?;
                        let mx_w13_stride = 2 * inter_h * d_h;
                        let mx_s13_stride = 2 * inter_h * (d_h / 32);
                        let nv_w13_stride = 2 * inter_h * (d_h / 2);
                        let nv_s13_stride = 2 * inter_h * (d_h / 16);
                        for e in 0..e_cnt {
                            unsafe {
                                stream.htod_async(st_w.ptr(), w13_raw[e * mx_w13_stride..].as_ptr(), mx_w13_stride)?;
                                stream.htod_async(st_s.ptr(), s13_raw[e * mx_s13_stride..].as_ptr(), mx_s13_stride)?;
                            }
                            moe.requant_mxfp8_to_nvfp4_expert(
                                &stream,
                                st_w.ptr(),
                                st_s.ptr(),
                                w13_u8.at(e * nv_w13_stride),
                                w13_scale.at(e * nv_s13_stride),
                                w13_gs.at(e * 4),
                                2 * inter_h,
                                d_h,
                            )?;
                        }
                        let mut w13_gs_host = vec![0.0f32; e_cnt];
                        unsafe {
                            stream.dtoh_async(w13_gs_host.as_mut_ptr() as *mut u8, w13_gs.ptr(), e_cnt * 4)?;
                        }
                        stream.synchronize()?;
                        drop(w13_raw);
                        drop(s13_raw);

                        // Compact w2 [E, D, inter] MXFP8 -> NVFP4
                        let w2_raw = idx.read_vec(&format!("{pfx}.mlp.experts.w2_weight"))?;
                        let s2_raw = idx.read_vec(&format!("{pfx}.mlp.experts.w2_weight_scale"))?;
                        let w2_u8 = ctx.alloc_device(e_cnt * d_h * (inter_h / 2))?;
                        let w2_scale = ctx.alloc_device(e_cnt * d_h * (inter_h / 16))?;
                        let w2_gs = ctx.alloc_device(e_cnt * 4)?;
                        let mx_w2_stride = d_h * inter_h;
                        let mx_s2_stride = d_h * (inter_h / 32);
                        let nv_w2_stride = d_h * (inter_h / 2);
                        let nv_s2_stride = d_h * (inter_h / 16);
                        for e in 0..e_cnt {
                            unsafe {
                                stream.htod_async(st_w.ptr(), w2_raw[e * mx_w2_stride..].as_ptr(), mx_w2_stride)?;
                                stream.htod_async(st_s.ptr(), s2_raw[e * mx_s2_stride..].as_ptr(), mx_s2_stride)?;
                            }
                            moe.requant_mxfp8_to_nvfp4_expert(
                                &stream,
                                st_w.ptr(),
                                st_s.ptr(),
                                w2_u8.at(e * nv_w2_stride),
                                w2_scale.at(e * nv_s2_stride),
                                w2_gs.at(e * 4),
                                d_h,
                                inter_h,
                            )?;
                        }
                        let mut w2_gs_host = vec![0.0f32; e_cnt];
                        unsafe {
                            stream.dtoh_async(w2_gs_host.as_mut_ptr() as *mut u8, w2_gs.ptr(), e_cnt * 4)?;
                        }
                        stream.synchronize()?;
                        drop(w2_raw);
                        drop(s2_raw);

                        ExpertWeights::Nvfp4 {
                            w13_u8,
                            w13_scale,
                            w13_gs,
                            w13_gs_host,
                            w2_u8,
                            w2_scale,
                            w2_gs,
                            w2_gs_host,
                        }
                    }
                    LayerPlace::PinnedRam => ExpertWeights::Mxfp8Pinned {
                        w13_fp8: load_pinned(ctx, &idx, &format!("{pfx}.mlp.experts.w13_weight"))?,
                        w13_scale: load_pinned(ctx, &idx, &format!("{pfx}.mlp.experts.w13_weight_scale"))?,
                        w2_fp8: load_pinned(ctx, &idx, &format!("{pfx}.mlp.experts.w2_weight"))?,
                        w2_scale: load_pinned(ctx, &idx, &format!("{pfx}.mlp.experts.w2_weight_scale"))?,
                    },
                }
            } else {
                let w13_amax = read_f32_vec(&idx, &format!("{pfx}.mlp.experts.w13_weight_amax"))?;
                let w13_den = read_f32_vec(&idx, &format!("{pfx}.mlp.experts.w13_weight_outer_scale_denominator"))?;
                let w13_gs_host: Vec<f32> = w13_amax.iter().map(|&a| a / w13_den[0]).collect();
                let w2_amax = read_f32_vec(&idx, &format!("{pfx}.mlp.experts.w2_weight_amax"))?;
                let w2_den = read_f32_vec(&idx, &format!("{pfx}.mlp.experts.w2_weight_outer_scale_denominator"))?;
                let w2_gs_host: Vec<f32> = w2_amax.iter().map(|&a| a / w2_den[0]).collect();
                if layer_place[l] != LayerPlace::PinnedRam {
                    let w13_u8 = upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp.experts.w13_weight"))?;
                    let w13_scale = upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp.experts.w13_weight_scale"))?;
                    let w13_gs = ctx.alloc_device(w13_gs_host.len() * 4)?;
                    unsafe {
                        stream.htod_async(w13_gs.ptr(), w13_gs_host.as_ptr() as *const u8, w13_gs_host.len() * 4)?;
                    }
                    let w2_u8 = upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp.experts.w2_weight"))?;
                    let w2_scale = upload_raw(ctx, &stream, &idx, &format!("{pfx}.mlp.experts.w2_weight_scale"))?;
                    let w2_gs = ctx.alloc_device(w2_gs_host.len() * 4)?;
                    unsafe {
                        stream.htod_async(w2_gs.ptr(), w2_gs_host.as_ptr() as *const u8, w2_gs_host.len() * 4)?;
                    }
                    ExpertWeights::Nvfp4 {
                        w13_u8,
                        w13_scale,
                        w13_gs,
                        w13_gs_host,
                        w2_u8,
                        w2_scale,
                        w2_gs,
                        w2_gs_host,
                    }
                } else {
                    ExpertWeights::Nvfp4Pinned {
                        w13_u8: load_pinned(ctx, &idx, &format!("{pfx}.mlp.experts.w13_weight"))?,
                        w13_scale: load_pinned(ctx, &idx, &format!("{pfx}.mlp.experts.w13_weight_scale"))?,
                        w13_gs_host,
                        w2_u8: load_pinned(ctx, &idx, &format!("{pfx}.mlp.experts.w2_weight"))?,
                        w2_scale: load_pinned(ctx, &idx, &format!("{pfx}.mlp.experts.w2_weight_scale"))?,
                        w2_gs_host,
                    }
                }
            };

            dense_vram_bytes += attn_norm.len()
                + mlp_norm.len()
                + wq.vram_bytes()
                + wk.vram_bytes()
                + wv.vram_bytes()
                + wo.vram_bytes()
                + wr.vram_bytes()
                + gate_attn.vram_bytes()
                + sink_proj.len()
                + q_scale.len()
                + r_scale.len()
                + rel_proj_t.len()
                + k_sconv.vram_bytes()
                + v_sconv.vram_bytes()
                + attn_sconv.len()
                + mlp_sconv.len()
                + controllers.as_ref().map_or(0, |c| c.vram_bytes())
                + router_w.len()
                + router_bias.len();
            expert_vram_bytes += experts.vram_bytes();

            layers.push(Inkling2Layer {
                is_local,
                attn_norm,
                mlp_norm,
                wq,
                wk,
                wv,
                wo,
                wr,
                gate_attn,
                sink_proj,
                q_scale,
                r_scale,
                rel_proj_t,
                k_sconv,
                v_sconv,
                attn_sconv,
                mlp_sconv,
                controllers,
                router_w,
                router_bias,
                experts,
            });
            stream.synchronize()?;
        }

        // Fail loud if ANY LoRA tensor did not match a loaded weight!
        let lora_applied = matched_lora.len();
        if let Some(ref adapter) = lora {
            let unmatched = adapter.unmatched_keys(&matched_lora);
            if !unmatched.is_empty() {
                return Err(format!(
                    "PEFT LoRA adapter has {} unmatched module(s) (first 4: {:?})",
                    unmatched.len(),
                    &unmatched[..unmatched.len().min(4)]
                )
                .into());
            }
            println!(
                "[inkling2] fused {lora_applied}/{} PEFT LoRA modules on GPU (0 bytes runtime VRAM overhead)",
                adapter.len()
            );
        }

        // Free temporary staging buffers before sizing KV caches & loading MTP drafter!
        drop(d_stage_bf16);
        drop(d_lora_a);
        drop(d_lora_b);
        drop(rel_tmp);
        drop(d_mx_stage_w);
        drop(d_mx_stage_s);

        // 5. Detect optional drafter (DFlash2 standalone OR native `mtp.safetensors` DSpark) & size KV caches!
        let dflash_dir = opts.drafter_dir.as_deref().filter(|d| is_dflash_dir(d));
        let mtp_dir = if dflash_dir.is_none() {
            opts.drafter_dir
                .as_deref()
                .filter(|d| d.join("mtp.safetensors").exists())
        } else {
            None
        };
        let mtp_cfg = match mtp_dir {
            Some(dir) => Inkling2DSparkConfig::from_config_json(
                dir,
                cfg.unpadded_vocab_size,
                cfg.final_logit_softcap,
            )?,
            None => None,
        };
        let has_dflash = dflash_dir.is_some();
        let has_mtp = mtp_cfg.is_some();

        let visits = cfg.visits();
        let first_global_visit = visits.iter().position(|&(l, _)| !cfg.is_local[l]);
        let max_rows = opts.max_chunk_rows.clamp(64, 512);
        let swa_kv_cap = (cfg.sliding_window + max_rows).max(2048);
        let (free_before_kv, _) = ctx.mem_info()?;
        let n_global_visits = visits.iter().filter(|&&(l, _)| !cfg.is_local[l]).count();
        let n_local_visits = visits.len() - n_global_visits;
        let kv_dim = cfg.nh_kv * cfg.head_dim;
        let swa_bytes_total = n_local_visits * 2 * swa_kv_cap * kv_dim * 2;
        let sconv_bytes_total = visits.len() * 3 * (2 * kv_dim + 2 * cfg.hidden) * 2;
        let drafter_fixed_reserve = if has_dflash {
            let weights_est = if opts.pack_drafter_q3 {
                230usize
            } else if opts.pack_drafter_q4 {
                290usize
            } else {
                780usize
            };
            (weights_est + 50) * 1024 * 1024
        } else if has_mtp {
            let weights_est = if opts.pack_drafter_q4 { 210usize } else { 580usize };
            let head_est = if opts.pack_head_q4 { 32usize } else { 105usize };
            (weights_est + head_est + 60) * 1024 * 1024
        } else {
            0
        };
        // Reserve activation scratch + optional drafter fixed footprint + safety headroom
        let scratch_and_headroom =
            220usize * 1024 * 1024 + swa_bytes_total + sconv_bytes_total + drafter_fixed_reserve;
        // 8 global target visits (+1 global draft layer only for native MTP DSpark; DFlash2 uses sliding_window=2048!)
        let n_global_all = n_global_visits + usize::from(has_mtp);
        let avail_for_global = free_before_kv.saturating_sub(scratch_and_headroom);
        let max_fitting_ctx = if tiered_kv.cold_fmt != ColdKvFormat::Bf16 {
            let fixed_per_layer = tiered_kv.estimate_layer_vram_bytes(
                tiered_kv.n_sink + tiered_kv.hot_window + tiered_kv.flush_block + 1,
                cfg.nh_kv,
                cfg.head_dim,
                max_rows,
            );
            let fixed_total = n_global_all * fixed_per_layer;
            if avail_for_global > fixed_total {
                let extra_per_tok = n_global_all * tiered_kv.bytes_per_extra_tok(cfg.nh_kv, cfg.head_dim);
                let cold_fit = (avail_for_global - fixed_total) / extra_per_tok.max(1);
                (tiered_kv.n_sink + tiered_kv.hot_window + tiered_kv.flush_block + cold_fit).max(512)
            } else {
                let bf16_per_tok = n_global_all * 2 * kv_dim * 2;
                (avail_for_global / bf16_per_tok.max(1)).max(512)
            }
        } else {
            let bytes_per_global_tok = n_global_all * 2 * kv_dim * 2;
            (avail_for_global / bytes_per_global_tok.max(1)).max(512)
        };
        let max_ctx = opts.max_ctx.min(max_fitting_ctx);
        if max_ctx < opts.max_ctx {
            println!(
                "[inkling2] clamping max_ctx {} -> {} to fit free VRAM ({:.2} GiB free after weights)",
                opts.max_ctx,
                max_ctx,
                free_before_kv as f64 / (1u64 << 30) as f64
            );
        }
        if tiered_kv.is_active_for(max_ctx) {
            println!(
                "[inkling2] tiered KV enabled on {} global visits (+{} draft): sinks={} BF16 | hot={} BF16 | cold={} (max_ctx={})",
                n_global_visits,
                usize::from(has_mtp),
                tiered_kv.n_sink,
                tiered_kv.hot_window,
                tiered_kv.cold_fmt.as_str(),
                max_ctx
            );
        }

        // Load optional drafter (DFlash2 preferred over native `mtp.safetensors` DSpark) BEFORE releasing idx page cache
        let (drafter, dspark_util) = if let Some(dir) = dflash_dir {
            let mut dr = DFlashGenDrafter::load(
                ctx,
                &stream,
                &lin,
                dir,
                opts.pack_drafter_q4,
                opts.pack_drafter_q3,
                max_ctx,
                max_rows,
            )?;
            if dr.cfg.hidden_size != cfg.hidden {
                return Err(format!(
                    "DFlash2 hidden_size={} does not match Inkling-2 hidden_size={}",
                    dr.cfg.hidden_size, cfg.hidden
                )
                .into());
            }
            if dr.cfg.target_layer_ids.iter().any(|&id| id > visits.len()) {
                return Err(format!(
                    "DFlash2 target_layer_ids {:?} exceeds Inkling-2 visits={}",
                    dr.cfg.target_layer_ids,
                    visits.len()
                )
                .into());
            }
            if dr.cfg.vocab_size < cfg.unpadded_vocab_size {
                return Err(format!(
                    "DFlash2 vocab_size={} is smaller than Inkling-2 unpadded_vocab_size={}",
                    dr.cfg.vocab_size, cfg.unpadded_vocab_size
                )
                .into());
            }
            dr.set_valid_vocab_size(cfg.unpadded_vocab_size);
            let has_full = dr.cfg.layer_sliding_windows.iter().any(|&w| w == 0);
            let max_win = dr.cfg.layer_sliding_windows.iter().copied().max().unwrap_or(0);
            let ctx_log_cap = if !has_full && max_win > 0 { Some(max_win) } else { None };
            let taps_buf = ctx.alloc_device(max_rows * dr.cfg.target_layer_ids.len() * cfg.hidden * 2)?;
            let util = Inkling2DSparkKernels::load(ctx)?;
            println!(
                "[inkling2] loaded DFlash2 drafter ({:.1} MiB VRAM, layers={}, block={}, targets={:?}, softcap={:?}/{})",
                (dr.vram_bytes + taps_buf.len()) as f64 / (1024.0 * 1024.0),
                dr.cfg.num_layers,
                dr.cfg.block_size,
                dr.cfg.target_layer_ids,
                dr.cfg.final_logit_softcapping,
                if dr.cfg.selector_softcap_after_correction { "after" } else { "before" },
            );
            (
                Some(Inkling2Drafter::DFlash(Inkling2DFlashRuntime {
                    drafter: dr,
                    taps_buf,
                    ctx_log: Vec::new(),
                    ctx_log_start: 0,
                    ctx_log_cap,
                })),
                Some(util),
            )
        } else if let (Some(dir), Some(dcfg)) = (mtp_dir, mtp_cfg) {
            let dr = Inkling2DSparkDrafter::load(
                ctx,
                &stream,
                &lin,
                dir,
                dcfg,
                &idx,
                "model.llm.unembed.weight",
                max_ctx,
                max_rows,
                opts.pack_drafter_q4,
                opts.pack_head_q4,
                tiered_kv,
            )?;
            let util = Inkling2DSparkKernels::load(ctx)?;
            println!(
                "[inkling2] loaded native MTP DSpark+Markov drafter ({:.1} MiB VRAM, block_size={}, targets={:?}, markov_w1 host-RAM)",
                dr.vram_bytes() as f64 / (1024.0 * 1024.0),
                dr.cfg.block_size,
                dr.cfg.target_layer_ids,
            );
            (Some(Inkling2Drafter::DSpark(dr)), Some(util))
        } else {
            (None, None)
        };
        idx.release_page_cache();

        let mut state_vram_bytes = 0usize;
        let mut caches = Vec::with_capacity(visits.len());
        let mut sconv_hists = Vec::with_capacity(if drafter.is_some() { visits.len() } else { 0 });
        for &(l, _) in &visits {
            let kv = if cfg.is_local[l] {
                TieredKvLayer::alloc(
                    ctx,
                    TieredKvConfig::bf16(),
                    swa_kv_cap,
                    cfg.nh_kv,
                    cfg.head_dim,
                    max_rows,
                )?
            } else {
                TieredKvLayer::alloc(
                    ctx,
                    tiered_kv,
                    max_ctx,
                    cfg.nh_kv,
                    cfg.head_dim,
                    max_rows,
                )?
            };
            let k_conv = ctx.alloc_device(3 * kv_dim * 2)?;
            let v_conv = ctx.alloc_device(3 * kv_dim * 2)?;
            let attn_conv = ctx.alloc_device(3 * cfg.hidden * 2)?;
            let mlp_conv = ctx.alloc_device(3 * cfg.hidden * 2)?;
            state_vram_bytes += kv.vram_bytes()
                + k_conv.len()
                + v_conv.len()
                + attn_conv.len()
                + mlp_conv.len();
            caches.push(VisitCache {
                kv,
                k_conv,
                v_conv,
                attn_conv,
                mlp_conv,
            });
            if drafter.is_some() {
                let k_hist = ctx.alloc_device(11 * kv_dim * 2)?;
                let v_hist = ctx.alloc_device(11 * kv_dim * 2)?;
                let attn_hist = ctx.alloc_device(11 * cfg.hidden * 2)?;
                let mlp_hist = ctx.alloc_device(11 * cfg.hidden * 2)?;
                state_vram_bytes += k_hist.len() + v_hist.len() + attn_hist.len() + mlp_hist.len();
                sconv_hists.push(VisitSconvHist {
                    k_hist,
                    v_hist,
                    attn_hist,
                    mlp_hist,
                });
            }
        }

        // 6. Allocate reusable activation & MoE scratch buffers
        let d = cfg.hidden;
        let q_dim = cfg.nh_q * cfg.head_dim;
        let r_dim = cfg.nh_q * cfg.d_rel;
        let sk_splits = 16usize;
        let tiered_active = tiered_kv.is_active_for(max_ctx);
        let sk_slots = (8 * sk_splits).max(if tiered_active { 32 * 8 } else { 0 });
        let (cold_init_m, cold_init_l, cold_init_o) = if tiered_active {
            (
                Some(ctx.alloc_device(max_rows * cfg.nh_q * 4)?),
                Some(ctx.alloc_device(max_rows * cfg.nh_q * 4)?),
                Some(ctx.alloc_device(max_rows * cfg.nh_q * cfg.head_dim * 4)?),
            )
        } else {
            (None, None, None)
        };
        let logits_rows = if drafter.is_some() { 8usize } else { 1usize };
        let scratch = Scratch {
            max_rows,
            stack: ctx.alloc_device(5 * max_rows * d * 2)?,
            prelude_partial: ctx.alloc_device(max_rows * d * 2)?,
            bank: ctx.alloc_device(2 * max_rows * d * 2)?,
            dest_f32: ctx.alloc_device(3 * max_rows * d * 4)?,
            msg_f32: ctx.alloc_device(4 * max_rows * d * 4)?,
            pair_bf16: ctx.alloc_device(3 * max_rows * 2 * d * 2)?,
            ctrl_h_bf16: ctx.alloc_device(max_rows * cfg.gate_rank * 2)?,
            ctrl_gf_f32: ctx.alloc_device(3 * max_rows * 2 * d * 4)?,
            x_qkv: ctx.alloc_device(3 * max_rows * d * 2)?,
            q_buf: ctx.alloc_device(max_rows * q_dim * 2)?,
            r_buf: ctx.alloc_device(max_rows * r_dim * 2)?,
            gate_buf: ctx.alloc_device(max_rows * q_dim * 2)?,
            sink_buf: ctx.alloc_device(max_rows * cfg.nh_q * 2)?,
            k_buf: ctx.alloc_device(max_rows * kv_dim * 2)?,
            v_buf: ctx.alloc_device(max_rows * kv_dim * 2)?,
            k_dyn: ctx.alloc_device(max_rows * cfg.nh_kv * 4 * 2)?,
            v_dyn: ctx.alloc_device(max_rows * cfg.nh_kv * 4 * 2)?,
            kv_conv_tmp: ctx.alloc_device(max_rows * kv_dim * 2)?,
            attn_out: ctx.alloc_device(max_rows * q_dim * 2)?,
            o_proj: ctx.alloc_device(max_rows * d * 2)?,
            attn_conv: ctx.alloc_device(max_rows * d * 2)?,
            mlp_in: ctx.alloc_device(max_rows * d * 2)?,
            moe_out: ctx.alloc_device(max_rows * d * 2)?,
            mlp_conv: ctx.alloc_device(max_rows * d * 2)?,
            router_logits: ctx.alloc_device(max_rows * cfg.num_experts * 4)?,
            expert_ids: ctx.alloc_device(max_rows * cfg.top_k * 4)?,
            route_w: ctx.alloc_device(max_rows * cfg.top_k * 4)?,
            moe_mid: ctx.alloc_device(max_rows * cfg.top_k * cfg.inter * 2)?,
            moe_unique_experts: ctx.alloc_device(cfg.num_experts * 4)?,
            moe_expert_offsets: ctx.alloc_device((cfg.num_experts + 1) * 4)?,
            moe_num_active: ctx.alloc_device(4)?,
            exp_w_bf16: ctx.alloc_device(2 * cfg.inter * d * 2)?,
            stage_exp_w: ctx.alloc_device(2 * cfg.inter * d)?,
            stage_exp_s: ctx.alloc_device(2 * cfg.inter * (d / 16))?,
            sorted_x: ctx.alloc_device(max_rows * cfg.top_k * d * 2)?,
            sorted_gu: ctx.alloc_device(max_rows * cfg.top_k * 2 * cfg.inter * 2)?,
            sorted_y: ctx.alloc_device(max_rows * cfg.top_k * d * 2)?,
            sorted_src_rows: ctx.alloc_device(max_rows * cfg.top_k * 4)?,
            sorted_gammas: ctx.alloc_device(max_rows * cfg.top_k * 4)?,
            tok_slot_pos: ctx.alloc_device(max_rows * cfg.top_k * 4)?,
            sk_slots,
            sk_m: ctx.alloc_device(sk_slots * cfg.nh_q * 4)?,
            sk_l: ctx.alloc_device(sk_slots * cfg.nh_q * 4)?,
            sk_o: ctx.alloc_device(sk_slots * cfg.nh_q * 128 * 4)?,
            cold_init_m,
            cold_init_l,
            cold_init_o,
            logits_f32: ctx.alloc_device(logits_rows * cfg.unpadded_vocab_size * 4)?,
            argmax_part_val: ctx.alloc_device(logits_rows * 32 * 4)?,
            argmax_part_idx: ctx.alloc_device(logits_rows * 32 * 4)?,
            d_argmax: ctx.alloc_device(logits_rows * 4)?,
            h_argmax: ctx.alloc_pinned(logits_rows * 4)?,
            embed_tmp: ctx.alloc_device(max_rows * d * 2)?,
        };

        let drafter_vram_mib = drafter
            .as_ref()
            .map_or(0.0, |dr| dr.vram_bytes() as f64 / (1024.0 * 1024.0));
        let load_summary = LoadSummary {
            load_secs: t0.elapsed().as_secs_f64(),
            dense_vram_mib: dense_vram_bytes as f64 / (1024.0 * 1024.0),
            drafter_vram_mib,
            state_vram_mib: state_vram_bytes as f64 / (1024.0 * 1024.0),
            expert_vram_mib: expert_vram_bytes as f64 / (1024.0 * 1024.0),
            vram_slots: n_vram_layers * cfg.num_experts,
            vram_hot_slots: n_vram_layers * cfg.num_experts,
            vram_cold_slots: 0,
            ram_slots: n_ram_layers * cfg.num_experts,
            ram_hot_slots: n_ram_layers * cfg.num_experts,
            ram_cold_slots: 0,
            direct_io: false,
            fixed_io: false,
            prewarm_loaded: n_vram_layers * cfg.num_experts,
            prewarm_ram_loaded: n_ram_layers * cfg.num_experts,
            prewarm_secs: 0.0,
        };

        let any_pinned = layers.iter().any(|l| l.experts.is_pinned());
        let graphs_enabled = std::env::var_os("M3TIS_NO_GRAPH").is_none();
        let h_emb_stage = ctx.alloc_pinned(max_rows * d * 2)?;
        let d_step_ctrl = ctx.alloc_device(8 * 4)?;
        let mut h_step_ctrl = ctx.alloc_pinned(8 * 4)?;
        h_step_ctrl.as_mut_slice().fill(0);
        stream.memset_d32_async(d_step_ctrl.ptr(), 0, 8)?;
        let d_commit_ctrl = ctx.alloc_device(4 * 4)?;
        let mut h_commit_ctrl = ctx.alloc_pinned(4 * 4)?;
        h_commit_ctrl.as_mut_slice().fill(0);
        stream.memset_d32_async(d_commit_ctrl.ptr(), 0, 4)?;
        let step_copy_done = ctx.event()?;
        let commit_copy_done = ctx.event()?;

        let mut engine = Self {
            ctx: Arc::clone(ctx),
            ckpt_dir: ckpt_dir.to_path_buf(),
            vision_spec,
            stream,
            cfg,
            lin,
            moe,
            ops,
            tkv,
            dspark_util,
            visits,
            first_global_visit,
            any_pinned,
            graphs_enabled,
            embed_host,
            embed_norm,
            final_norm,
            lm_head,
            attn_queries,
            mlp_queries,
            output_query,
            message_queries,
            layers,
            caches,
            sconv_hists,
            drafter,
            scratch,
            h_emb_stage,
            d_step_ctrl,
            h_step_ctrl,
            step_copy_done,
            step_copy_pending: false,
            d_commit_ctrl,
            h_commit_ctrl,
            commit_copy_done,
            commit_copy_pending: false,
            forward_graphs: HashMap::new(),
            commit_graph: None,
            max_ctx,
            cur_pos: 0,
            cached_tokens: Vec::new(),
            cached_vision: Vec::new(),
            prefix_slots: opts.prefix_cache_slots,
            prefix_cache: Vec::new(),
            load_summary,
            lora_applied,
            empty_hits: Vec::new(),
        };
        engine.reset_state()?;
        Ok(engine)
    }

    pub fn reset_state(&mut self) -> Result<(), Box<dyn Error>> {
        for c in &mut self.caches {
            c.kv.reset();
            self.stream.memset_d32_async(c.k_conv.ptr(), 0, c.k_conv.len() / 4)?;
            self.stream.memset_d32_async(c.v_conv.ptr(), 0, c.v_conv.len() / 4)?;
            self.stream.memset_d32_async(c.attn_conv.ptr(), 0, c.attn_conv.len() / 4)?;
            self.stream.memset_d32_async(c.mlp_conv.ptr(), 0, c.mlp_conv.len() / 4)?;
        }
        if let Some(dr) = self.drafter.as_mut() {
            dr.reset();
        }
        self.stream.synchronize()?;
        self.step_copy_pending = false;
        self.commit_copy_pending = false;
        self.cur_pos = 0;
        self.cached_tokens.clear();
        self.cached_vision.clear();
        Ok(())
    }

    fn maybe_evict_tiered_kv(&mut self, committed_pos: usize) -> Result<(), Box<dyn Error>> {
        for c in &mut self.caches {
            c.kv.maybe_evict(&self.tkv, &self.stream, committed_pos)?;
        }
        Ok(())
    }

    fn ingest_drafter_context(
        &mut self,
        rows: usize,
        pos0: usize,
        update_f_rnn: bool,
        async_decode: bool,
    ) -> Result<(), Box<dyn Error>> {
        match self.drafter.as_mut() {
            Some(Inkling2Drafter::DSpark(dr)) => {
                dr.ingest_context(&self.stream, &self.lin, rows, pos0, update_f_rnn)?;
            }
            Some(Inkling2Drafter::DFlash(rt)) => {
                let save_log = self.prefix_slots > 0;
                if async_decode {
                    rt.drafter.ingest_taps_async(
                        &self.stream,
                        &self.lin,
                        rt.taps_buf.ptr(),
                        rows,
                        pos0,
                        if save_log { Some(&mut rt.ctx_log) } else { None },
                    )?;
                } else {
                    rt.drafter.ingest_taps(
                        &self.stream,
                        &self.lin,
                        rt.taps_buf.ptr(),
                        rows,
                        pos0,
                        if save_log { Some(&mut rt.ctx_log) } else { None },
                    )?;
                }
                if save_log {
                    rt.trim_ctx_log(false);
                }
            }
            None => {}
        }
        Ok(())
    }

    fn save_prefix_snapshot(&mut self) -> Result<(), Box<dyn Error>> {
        if self.prefix_slots == 0 || self.cur_pos < 32 {
            return Ok(());
        }
        self.stream.synchronize()?;
        if let Some(Inkling2Drafter::DFlash(rt)) = self.drafter.as_mut() {
            rt.drafter.flush_ctx_log(&mut rt.ctx_log);
            rt.trim_ctx_log(true);
        }
        let mut visit_kv = Vec::with_capacity(self.caches.len());
        let mut visit_sconv = Vec::with_capacity(self.caches.len());

        for (v_idx, c) in self.caches.iter().enumerate() {
            let is_local = self.cfg.is_local[self.visits[v_idx].0];
            let snap_pos = if is_local { c.kv.hot_cap } else { self.cur_pos };
            visit_kv.push(c.kv.snapshot(&self.stream, snap_pos)?);
            let sc_bytes = c.k_conv.len() + c.v_conv.len() + c.attn_conv.len() + c.mlp_conv.len();
            let mut sc = vec![0u8; sc_bytes];
            unsafe {
                let mut off = 0usize;
                for buf in [&c.k_conv, &c.v_conv, &c.attn_conv, &c.mlp_conv] {
                    self.stream.dtoh_async(sc[off..].as_mut_ptr(), buf.ptr(), buf.len())?;
                    off += buf.len();
                }
            }
            visit_sconv.push(sc);
        }
        let draft_kv = match self.drafter.as_ref() {
            Some(Inkling2Drafter::DSpark(dr)) => {
                Some(PrefixDraftSnapshot::DSpark(dr.snapshot_kv(&self.stream, self.cur_pos)?))
            }
            Some(Inkling2Drafter::DFlash(rt)) => Some(PrefixDraftSnapshot::DFlash {
                ctx_log: rt.ctx_log.clone(),
                ctx_log_start: rt.ctx_log_start,
            }),
            None => None,
        };
        self.stream.synchronize()?;

        let snap = PrefixSnapshot {
            tokens: self.cached_tokens.clone(),
            vision_spans: self.cached_vision.clone(),
            visit_kv,
            visit_sconv,
            draft_kv,
        };
        if let Some(pos) = self
            .prefix_cache
            .iter()
            .position(|s| s.tokens == snap.tokens && s.vision_spans == snap.vision_spans)
        {
            self.prefix_cache.remove(pos);
        }
        if self.prefix_cache.len() >= self.prefix_slots {
            self.prefix_cache.remove(0);
        }
        self.prefix_cache.push(snap);
        Ok(())
    }

    fn try_restore_prefix(
        &mut self,
        prompt: &[i32],
        vision_spans: &[VisionEmbedSpan<'_>],
    ) -> Result<usize, Box<dyn Error>> {
        if prompt.len() < 2 {
            return Ok(0);
        }
        // Only exact, vision-compatible prefix match (sconv + SWA state is exact at snapshot end).
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, snap) in self.prefix_cache.iter().enumerate() {
            let n = snap.tokens.len();
            if n < prompt.len()
                && n > best_len
                && prompt[..n] == snap.tokens[..]
                && vision_prefix_compatible(n, &snap.vision_spans, vision_spans)
            {
                best_len = n;
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else {
            return Ok(0);
        };
        let snap = &self.prefix_cache[idx];
        for (v_idx, c) in self.caches.iter_mut().enumerate() {
            c.kv.restore(&self.stream, &snap.visit_kv[v_idx])?;
            unsafe {
                let sc = &snap.visit_sconv[v_idx];
                let mut off = 0usize;
                for buf in [&c.k_conv, &c.v_conv, &c.attn_conv, &c.mlp_conv] {
                    self.stream.htod_async(buf.ptr(), sc[off..].as_ptr(), buf.len())?;
                    off += buf.len();
                }
            }
        }
        match (self.drafter.as_mut(), snap.draft_kv.as_ref()) {
            (Some(Inkling2Drafter::DSpark(dr)), Some(PrefixDraftSnapshot::DSpark(dkv))) => {
                dr.restore_kv(&self.stream, dkv)?;
            }
            (Some(Inkling2Drafter::DFlash(rt)), Some(PrefixDraftSnapshot::DFlash { ctx_log, ctx_log_start })) => {
                let d = rt.drafter.cfg.hidden_size;
                let total_rows = ctx_log.len() / d;
                let (start_idx, start_pos) = if let Some(cap) = rt.ctx_log_cap {
                    if total_rows > cap {
                        let s = total_rows - cap;
                        (s, *ctx_log_start + s)
                    } else {
                        (0, *ctx_log_start)
                    }
                } else {
                    (0, *ctx_log_start)
                };
                rt.drafter.reset(start_pos as i64);
                rt.drafter.ingest_saved_ctx_host(
                    &self.stream,
                    &self.lin,
                    &ctx_log[start_idx * d..],
                    start_pos,
                )?;
                rt.ctx_log = ctx_log[start_idx * d..].to_vec();
                rt.ctx_log_start = start_pos;
            }
            _ => {}
        }
        self.stream.synchronize()?;
        self.cur_pos = best_len;
        self.cached_tokens = snap.tokens.clone();
        self.cached_vision = snap.vision_spans.clone();
        Ok(best_len)
    }

    fn commit_sconv_history(&mut self, n_acc: usize) -> Result<(), Box<dyn Error>> {
        let util = self.dspark_util.as_ref().ok_or("commit_sconv_history requires drafter")?;
        let kv_dim = self.cfg.nh_kv * self.cfg.head_dim;
        let d = self.cfg.hidden;
        if self.graphs_enabled {
            if self.commit_copy_pending {
                self.commit_copy_done.synchronize()?;
                self.commit_copy_pending = false;
            }
            self.h_commit_ctrl.as_i32_mut()[0] = n_acc as i32;
            unsafe {
                self.stream.htod_async(self.d_commit_ctrl.ptr(), self.h_commit_ctrl.as_ptr(), 4)?;
            }
            self.commit_copy_done.record(&self.stream)?;
            self.commit_copy_pending = true;
            if self.commit_graph.is_none() {
                let ctrl_ptr = self.d_commit_ctrl.ptr();
                self.stream.begin_capture()?;
                let cap_res: Result<(), Box<dyn Error>> = (|| {
                    for (c, h) in self.caches.iter().zip(self.sconv_hists.iter()) {
                        util.sconv_commit_history_ctrl(&self.stream, h.k_hist.ptr(), c.k_conv.ptr(), n_acc, kv_dim, ctrl_ptr)?;
                        util.sconv_commit_history_ctrl(&self.stream, h.v_hist.ptr(), c.v_conv.ptr(), n_acc, kv_dim, ctrl_ptr)?;
                        util.sconv_commit_history_ctrl(&self.stream, h.attn_hist.ptr(), c.attn_conv.ptr(), n_acc, d, ctrl_ptr)?;
                        util.sconv_commit_history_ctrl(&self.stream, h.mlp_hist.ptr(), c.mlp_conv.ptr(), n_acc, d, ctrl_ptr)?;
                    }
                    Ok(())
                })();
                if let Err(e) = cap_res {
                    self.stream.abort_capture();
                    return Err(e);
                }
                self.commit_graph = Some(self.stream.end_capture_instantiate()?);
            }
            self.commit_graph.as_ref().unwrap().launch(&self.stream)?;
        } else {
            for (c, h) in self.caches.iter().zip(self.sconv_hists.iter()) {
                util.sconv_commit_history(&self.stream, h.k_hist.ptr(), c.k_conv.ptr(), n_acc, kv_dim)?;
                util.sconv_commit_history(&self.stream, h.v_hist.ptr(), c.v_conv.ptr(), n_acc, kv_dim)?;
                util.sconv_commit_history(&self.stream, h.attn_hist.ptr(), c.attn_conv.ptr(), n_acc, d)?;
                util.sconv_commit_history(&self.stream, h.mlp_hist.ptr(), c.mlp_conv.ptr(), n_acc, d)?;
            }
        }
        Ok(())
    }

    /// Run one chunk of `tokens` (`1 <= tokens.len() <= scratch.max_rows`) starting at `self.cur_pos`.
    pub fn forward_chunk(
        &mut self,
        tokens: &[i32],
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>, Box<dyn Error>> {
        self.forward_chunk_mm(tokens, compute_logits, &[])
    }

    pub fn forward_chunk_mm(
        &mut self,
        tokens: &[i32],
        compute_logits: bool,
        vision_spans: &[VisionEmbedSpan<'_>],
    ) -> Result<Option<Vec<f32>>, Box<dyn Error>> {
        let mode = if compute_logits {
            LogitsMode::LastOnly
        } else {
            LogitsMode::None
        };
        let capture_taps = self.drafter.is_some();
        let pos0 = self.cur_pos;
        let out = self.forward_chunk_internal_mm(tokens, capture_taps, false, mode, vision_spans)?;
        let committed_pos = self.cur_pos;
        self.maybe_evict_tiered_kv(committed_pos)?;
        self.ingest_drafter_context(tokens.len(), pos0, compute_logits, false)?;
        Ok(out)
    }

    fn forward_chunk_argmax(
        &mut self,
        tokens: &[i32],
        save_sconv_hist: bool,
        all_rows: bool,
    ) -> Result<Vec<i32>, Box<dyn Error>> {
        let mode = if all_rows {
            LogitsMode::AllRows
        } else {
            LogitsMode::LastOnly
        };
        let out_rows = if all_rows { tokens.len() } else { 1usize };
        let pos0 = self.cur_pos;
        let capture_taps = self.drafter.is_some();
        self.forward_chunk_to_logits_mm(tokens, capture_taps, save_sconv_hist, mode, true, &[])?;
        unsafe {
            self.stream.dtoh_async(
                self.scratch.h_argmax.as_mut_ptr(),
                self.scratch.d_argmax.ptr(),
                out_rows * 4,
            )?;
        }
        if !save_sconv_hist {
            let committed_pos = self.cur_pos;
            self.maybe_evict_tiered_kv(committed_pos)?;
            self.ingest_drafter_context(tokens.len(), pos0, false, true)?;
        }
        self.stream.synchronize()?;
        Ok(self.scratch.h_argmax.as_i32_mut()[..out_rows].to_vec())
    }

    fn forward_chunk_internal(
        &mut self,
        tokens: &[i32],
        capture_taps: bool,
        save_sconv_hist: bool,
        logits_mode: LogitsMode,
    ) -> Result<Option<Vec<f32>>, Box<dyn Error>> {
        self.forward_chunk_internal_mm(tokens, capture_taps, save_sconv_hist, logits_mode, &[])
    }

    fn forward_chunk_internal_mm(
        &mut self,
        tokens: &[i32],
        capture_taps: bool,
        save_sconv_hist: bool,
        logits_mode: LogitsMode,
        vision_spans: &[VisionEmbedSpan<'_>],
    ) -> Result<Option<Vec<f32>>, Box<dyn Error>> {
        let out_rows = match self.forward_chunk_to_logits_mm(
            tokens,
            capture_taps,
            save_sconv_hist,
            logits_mode,
            false,
            vision_spans,
        )? {
            Some(r) => r,
            None => return Ok(None),
        };
        let vocab = self.cfg.unpadded_vocab_size;
        let mut logits = vec![0.0f32; out_rows * vocab];
        unsafe {
            self.stream.dtoh_async(
                logits.as_mut_ptr() as *mut u8,
                self.scratch.logits_f32.ptr(),
                logits.len() * 4,
            )?;
        }
        self.stream.synchronize()?;
        Ok(Some(logits))
    }

    fn forward_chunk_to_logits_mm(
        &mut self,
        tokens: &[i32],
        capture_taps: bool,
        save_sconv_hist: bool,
        logits_mode: LogitsMode,
        run_argmax: bool,
        vision_spans: &[VisionEmbedSpan<'_>],
    ) -> Result<Option<usize>, Box<dyn Error>> {
        let rows = tokens.len();
        assert!(rows > 0 && rows <= self.scratch.max_rows);
        let pos0 = self.cur_pos;
        if pos0 + rows > self.max_ctx {
            return Err(format!(
                "context length {} exceeds max_ctx {}",
                pos0 + rows,
                self.max_ctx
            )
            .into());
        }

        let d = self.cfg.hidden;
        let pos1 = pos0 + rows;
        validate_vision_spans(self.max_ctx, d, vision_spans)?;
        if self.step_copy_pending {
            self.step_copy_done.synchronize()?;
            self.step_copy_pending = false;
        }
        // 1. Gather embeddings into pinned staging buffer -> async H2D (zero pageable stall!)
        let emb_dst = unsafe {
            std::slice::from_raw_parts_mut(self.h_emb_stage.as_mut_ptr() as *mut u16, rows * d)
        };
        for (r, &tid) in tokens.iter().enumerate() {
            let tid_u = (tid.max(0) as usize).min(self.cfg.vocab_size - 1);
            let src = &self.embed_host[tid_u * d..(tid_u + 1) * d];
            emb_dst[r * d..(r + 1) * d].copy_from_slice(src);
        }
        unsafe {
            self.stream.htod_async(
                self.scratch.embed_tmp.ptr(),
                self.h_emb_stage.as_ptr(),
                rows * d * 2,
            )?;
        }

        let has_vision_in_chunk = vision_spans
            .iter()
            .any(|sp| sp.token_start < pos1 && sp.token_start + sp.token_len > pos0);

        let (cold_len, hot_start, n_sink, tiered_active) = match self.first_global_visit {
            Some(vi) => {
                let kv = &self.caches[vi].kv;
                (kv.cold_len(), kv.hot_start(), kv.cfg.n_sink, kv.is_tiered())
            }
            None => (0, 0, 0, false),
        };
        let attn_regime: u8 = if cold_len > 0 {
            2
        } else if rows <= 8 && pos0 > 256 {
            1
        } else {
            0
        };
        let can_graph = self.graphs_enabled
            && !self.any_pinned
            && !has_vision_in_chunk
            && rows <= 8
            && (!tiered_active || pos0 >= n_sink);

        if can_graph {
            let ctrl = self.h_step_ctrl.as_i32_mut();
            ctrl[0] = pos0 as i32;
            ctrl[1] = cold_len as i32;
            ctrl[2] = hot_start as i32;
            ctrl[3] = n_sink as i32;
            unsafe {
                self.stream.htod_async(self.d_step_ctrl.ptr(), self.h_step_ctrl.as_ptr(), 32)?;
            }
            self.step_copy_done.record(&self.stream)?;
            self.step_copy_pending = true;

            let gkey = InklingGraphKey {
                rows,
                capture_taps,
                save_sconv_hist,
                logits_mode: match logits_mode {
                    LogitsMode::None => 0,
                    LogitsMode::LastOnly => 1,
                    LogitsMode::AllRows => 2,
                },
                with_argmax: run_argmax,
                attn_regime,
            };
            if !self.forward_graphs.contains_key(&gkey) {
                let ctrl_ptr = self.d_step_ctrl.ptr();
                self.stream.begin_capture()?;
                let cap_res = self.launch_forward_body(
                    rows,
                    pos0,
                    capture_taps,
                    save_sconv_hist,
                    logits_mode,
                    run_argmax,
                    attn_regime,
                    ctrl_ptr,
                    false,
                );
                if let Err(e) = cap_res {
                    self.stream.abort_capture();
                    return Err(e);
                }
                let exec = self.stream.end_capture_instantiate()?;
                self.forward_graphs.insert(gkey, exec);
            }
            self.forward_graphs[&gkey].launch(&self.stream)?;
        } else {
            if has_vision_in_chunk {
                // Exact match to HF `Inkling2LoopModel.forward`: apply `embed_norm` to text token
                // embeddings into `stack[0]`, then overwrite vision token rows with raw (un-normed)
                // `proj_out` BF16 vision embeddings!
                self.ops.rmsnorm_bf16(
                    &self.stream,
                    self.scratch.embed_tmp.ptr(),
                    self.embed_norm.ptr(),
                    self.scratch.stack.ptr(),
                    rows,
                    d,
                    self.cfg.rms_eps,
                )?;
                for sp in vision_spans {
                    let s0 = sp.token_start.max(pos0);
                    let s1 = (sp.token_start + sp.token_len).min(pos1);
                    if s0 >= s1 {
                        continue;
                    }
                    let count_rows = s1 - s0;
                    let src_off = (s0 - sp.token_start) * d;
                    let src_end = src_off + count_rows * d;
                    let src = sp
                        .embeds_bf16
                        .get(src_off..src_end)
                        .ok_or("vision span embeds_bf16 slice out of bounds")?;
                    let dst_byte_off = (s0 - pos0) * d * 2;
                    unsafe {
                        self.stream.htod_async(
                            self.scratch.stack.at(dst_byte_off),
                            src.as_ptr() as *const u8,
                            src.len() * 2,
                        )?;
                    }
                }
            }
            self.step_copy_done.record(&self.stream)?;
            self.step_copy_pending = true;
            self.launch_forward_body(
                rows,
                pos0,
                capture_taps,
                save_sconv_hist,
                logits_mode,
                run_argmax,
                attn_regime,
                0,
                has_vision_in_chunk,
            )?;
            if has_vision_in_chunk {
                self.stream.synchronize()?;
                self.step_copy_pending = false;
            }
        }

        if !save_sconv_hist {
            self.cur_pos += rows;
            self.cached_tokens.extend_from_slice(tokens);
            // Record every vision span that has started (with its full length) so even an interrupted
            // mid-image chunk cannot match a future text-only prefix.
            for sp in vision_spans {
                if sp.token_start < self.cur_pos {
                    let key = VisionSpanKey::from_span(sp);
                    if !self.cached_vision.contains(&key) {
                        self.cached_vision.push(key);
                    }
                }
            }
        }
        Ok(match logits_mode {
            LogitsMode::None => None,
            LogitsMode::LastOnly => Some(1),
            LogitsMode::AllRows => Some(rows),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_forward_body(
        &self,
        rows: usize,
        pos0: usize,
        capture_taps: bool,
        save_sconv_hist: bool,
        logits_mode: LogitsMode,
        run_argmax: bool,
        attn_regime: u8,
        ctrl_ptr: CuDevicePtr,
        skip_embed_norm: bool,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden;
        let q_dim = self.cfg.nh_q * self.cfg.head_dim;
        let kv_dim = self.cfg.nh_kv * self.cfg.head_dim;
        let r_dim = self.cfg.nh_q * self.cfg.d_rel;
        let stack_stride_elems = (rows * d) as i64;
        let stack_stride_bytes = rows * d * 2;
        let f32_stream_bytes = rows * d * 4;
        let bf16_stream_bytes = rows * d * 2;

        if !skip_embed_norm {
            self.ops.rmsnorm_bf16(
                &self.stream,
                self.scratch.embed_tmp.ptr(),
                self.embed_norm.ptr(),
                self.scratch.stack.ptr(), // stack[0]
                rows,
                d,
                self.cfg.rms_eps,
            )?;
        }

        let mut num_blocks = 0usize;
        let mut prelude_blocks = 0usize;
        let attn_scale = (self.cfg.head_dim as f32).powf(-0.5);

        // 2. Execute all 48 logical layer visits
        for visit_idx in 0..self.visits.len() {
            let (layer_idx, pass_idx) = self.visits[visit_idx];

            // Loop pass boundary handling (`i == core_start`)
            if layer_idx == self.cfg.core_start {
                if pass_idx == 0 {
                    prelude_blocks = num_blocks;
                    self.stream.dtod_async(
                        self.scratch.prelude_partial.ptr(),
                        self.scratch.stack.at(num_blocks * stack_stride_bytes),
                        stack_stride_bytes,
                    )?;
                } else {
                    // bank[0] = stack[prelude_blocks + 1], bank[1] = stack[num_blocks]
                    self.stream.dtod_async(
                        self.scratch.bank.ptr(),
                        self.scratch.stack.at((prelude_blocks + 1) * stack_stride_bytes),
                        stack_stride_bytes,
                    )?;
                    self.stream.dtod_async(
                        self.scratch.bank.at(stack_stride_bytes),
                        self.scratch.stack.at(num_blocks * stack_stride_bytes),
                        stack_stride_bytes,
                    )?;
                    num_blocks = prelude_blocks;
                    self.stream.dtod_async(
                        self.scratch.stack.at(num_blocks * stack_stride_bytes),
                        self.scratch.prelude_partial.ptr(),
                        stack_stride_bytes,
                    )?;
                }
            }

            let layer = &self.layers[layer_idx];
            let cache = &self.caches[visit_idx];
            let partial_ptr = self.scratch.stack.at(num_blocks * stack_stride_bytes);

            // Capture target hidden-state taps BEFORE running target layer visits `[5, 23, 41]`!
            if capture_taps {
                if let (Some(dr), Some(util)) = (self.drafter.as_ref(), self.dspark_util.as_ref()) {
                    let tids = dr.target_layer_ids();
                    if let Some(tap_idx) = tids.iter().position(|&id| id == visit_idx) {
                        util.store_tap(
                            &self.stream,
                            partial_ptr,
                            dr.taps_ptr(),
                            rows,
                            tids.len(),
                            tap_idx,
                            d,
                        )?;
                    }
                }
            }

            // --- A. Attention Inputs (AttnRes + optional Cross-Pass Loop Message Blending) ---
            let (x_q_ptr, x_k_ptr, x_v_ptr);
            if pass_idx > 0 {
                // Compute 4 cross-pass messages from `bank` ([bank[0], bank[1]]) in FP32
                let lc = layer_idx - self.cfg.core_start;
                self.ops.attn_res(
                    &self.stream,
                    self.scratch.bank.ptr(),
                    stack_stride_elems,
                    self.scratch.bank.at(stack_stride_bytes),
                    0,
                    self.message_queries[lc].ptr(),
                    0, // F32 unnormalized
                    self.scratch.msg_f32.ptr(),
                    4,
                    rows,
                    d,
                    1,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
                // Compute unnormalized F32 AttnRes dest (1 stream if local, 3 streams if full)
                let n_dest = if layer.is_local { 1 } else { 3 };
                self.ops.attn_res(
                    &self.stream,
                    self.scratch.stack.ptr(),
                    stack_stride_elems,
                    partial_ptr,
                    0,
                    self.attn_queries[layer_idx - 1].ptr(),
                    0, // F32 unnormalized
                    self.scratch.dest_f32.ptr(),
                    n_dest,
                    rows,
                    d,
                    num_blocks,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
                // Pair RMSNorm for streams 0, 1, 2 (attn, k, v)
                self.ops.pair_rmsnorm_bf16(
                    &self.stream,
                    self.scratch.dest_f32.ptr(),
                    self.scratch.msg_f32.ptr(),
                    self.scratch.pair_bf16.ptr(),
                    3,
                    rows,
                    d,
                    layer.is_local,
                    self.cfg.rms_eps,
                )?;
                let ctrl = layer.controllers.as_ref().unwrap();
                for s in 0..3 {
                    let p_s = self.scratch.pair_bf16.at(s * rows * 2 * d * 2);
                    let gf_s = self.scratch.ctrl_gf_f32.at(s * rows * 2 * d * 4);
                    self.lin.linear_bf16(
                        &self.stream,
                        p_s,
                        2 * d,
                        ctrl.down[s].ptr(),
                        self.scratch.ctrl_h_bf16.ptr(),
                        self.cfg.gate_rank,
                        rows,
                        self.cfg.gate_rank,
                        2 * d,
                        false,
                    )?;
                    self.lin.linear_bf16(
                        &self.stream,
                        self.scratch.ctrl_h_bf16.ptr(),
                        self.cfg.gate_rank,
                        ctrl.gain_forget[s].ptr(),
                        gf_s,
                        2 * d,
                        rows,
                        2 * d,
                        self.cfg.gate_rank,
                        true,
                    )?;
                }
                self.ops.blend_rmsnorm_bf16(
                    &self.stream,
                    self.scratch.dest_f32.ptr(),
                    self.scratch.msg_f32.ptr(),
                    self.scratch.ctrl_gf_f32.ptr(),
                    layer.attn_norm.ptr(),
                    self.scratch.x_qkv.ptr(),
                    3,
                    rows,
                    d,
                    layer.is_local,
                    layer.is_local,
                    self.cfg.rms_eps,
                )?;
                x_q_ptr = self.scratch.x_qkv.at(0);
                x_k_ptr = self.scratch.x_qkv.at(bf16_stream_bytes);
                x_v_ptr = self.scratch.x_qkv.at(2 * bf16_stream_bytes);
            } else if num_blocks == 0 {
                // Layer 0: direct RMSNorm of stack[0]
                self.ops.rmsnorm_bf16(
                    &self.stream,
                    partial_ptr,
                    layer.attn_norm.ptr(),
                    self.scratch.x_qkv.ptr(),
                    rows,
                    d,
                    self.cfg.rms_eps,
                )?;
                x_q_ptr = self.scratch.x_qkv.ptr();
                x_k_ptr = x_q_ptr;
                x_v_ptr = x_q_ptr;
            } else if layer.is_local {
                self.ops.attn_res(
                    &self.stream,
                    self.scratch.stack.ptr(),
                    stack_stride_elems,
                    partial_ptr,
                    0,
                    self.attn_queries[layer_idx - 1].ptr(),
                    layer.attn_norm.ptr(),
                    self.scratch.x_qkv.ptr(),
                    1,
                    rows,
                    d,
                    num_blocks,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
                x_q_ptr = self.scratch.x_qkv.ptr();
                x_k_ptr = x_q_ptr;
                x_v_ptr = x_q_ptr;
            } else {
                // Full layer, pass 0: 3 separate AttnRes queries + 3 input norms
                self.ops.attn_res(
                    &self.stream,
                    self.scratch.stack.ptr(),
                    stack_stride_elems,
                    partial_ptr,
                    0,
                    self.attn_queries[layer_idx - 1].ptr(),
                    layer.attn_norm.ptr(),
                    self.scratch.x_qkv.ptr(),
                    3,
                    rows,
                    d,
                    num_blocks,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
                x_q_ptr = self.scratch.x_qkv.at(0);
                x_k_ptr = self.scratch.x_qkv.at(bf16_stream_bytes);
                x_v_ptr = self.scratch.x_qkv.at(2 * bf16_stream_bytes);
            }

            // --- B. Attention Projections, Clips, K/V ShortConv, KV Store, RelSink GQA ---
            layer.wq.forward(&self.lin, &self.stream, x_q_ptr, d, self.scratch.q_buf.ptr(), q_dim, rows, false)?;
            layer.wr.forward(&self.lin, &self.stream, x_q_ptr, d, self.scratch.r_buf.ptr(), r_dim, rows, false)?;
            layer.gate_attn.forward(&self.lin, &self.stream, x_q_ptr, d, self.scratch.gate_buf.ptr(), q_dim, rows, false)?;
            self.lin.linear_bf16(
                &self.stream, x_q_ptr, d, layer.sink_proj.ptr(),
                self.scratch.sink_buf.ptr(), self.cfg.nh_q, rows, self.cfg.nh_q, d, false,
            )?;
            layer.wk.forward(&self.lin, &self.stream, x_k_ptr, d, self.scratch.k_buf.ptr(), kv_dim, rows, false)?;
            layer.wv.forward(&self.lin, &self.stream, x_v_ptr, d, self.scratch.v_buf.ptr(), kv_dim, rows, false)?;

            self.ops.q_r_clip_logscale_ctrl(
                &self.stream,
                self.scratch.q_buf.ptr(),
                self.scratch.r_buf.ptr(),
                layer.q_scale.ptr(),
                layer.r_scale.ptr(),
                rows,
                self.cfg.nh_q,
                self.cfg.head_dim,
                self.cfg.d_rel,
                pos0,
                self.cfg.qk_clip,
                self.cfg.rel_clip,
                !layer.is_local,
                self.cfg.log_n_floor,
                self.cfg.log_alpha,
                ctrl_ptr,
            )?;

            let update_sconv = !save_sconv_hist;
            if save_sconv_hist {
                let util = self.dspark_util.as_ref().unwrap();
                let sh = &self.sconv_hists[visit_idx];
                util.sconv_save_history(&self.stream, cache.k_conv.ptr(), self.scratch.k_buf.ptr(), sh.k_hist.ptr(), rows, kv_dim)?;
                util.sconv_save_history(&self.stream, cache.v_conv.ptr(), self.scratch.v_buf.ptr(), sh.v_hist.ptr(), rows, kv_dim)?;
            }
            match (&layer.k_sconv, &layer.v_sconv) {
                (ShortConvWeight::Static { w: kw }, ShortConvWeight::Static { w: vw }) => {
                    self.ops.sconv_static_bf16(
                        &self.stream, self.scratch.k_buf.ptr(), kw.ptr(),
                        cache.k_conv.ptr(), self.scratch.kv_conv_tmp.ptr(), rows, kv_dim, update_sconv,
                    )?;
                    // Copy convolved K back to k_buf or pass kv_conv_tmp directly for K and reuse k_buf for V!
                    self.ops.sconv_static_bf16(
                        &self.stream, self.scratch.v_buf.ptr(), vw.ptr(),
                        cache.v_conv.ptr(), self.scratch.k_buf.ptr(), rows, kv_dim, update_sconv,
                    )?;
                }
                (
                    ShortConvWeight::Dynamic { static_w: ksw, weight_proj: kwp },
                    ShortConvWeight::Dynamic { static_w: vsw, weight_proj: vwp },
                ) => {
                    let dyn_dim = self.cfg.nh_kv * 4;
                    self.lin.linear_bf16(
                        &self.stream, x_k_ptr, d, kwp.ptr(),
                        self.scratch.k_dyn.ptr(), dyn_dim, rows, dyn_dim, d, false,
                    )?;
                    self.lin.linear_bf16(
                        &self.stream, x_v_ptr, d, vwp.ptr(),
                        self.scratch.v_dyn.ptr(), dyn_dim, rows, dyn_dim, d, false,
                    )?;
                    self.ops.sconv_dynamic_bf16(
                        &self.stream, self.scratch.k_buf.ptr(), ksw.ptr(), self.scratch.k_dyn.ptr(),
                        cache.k_conv.ptr(), self.scratch.kv_conv_tmp.ptr(),
                        rows, kv_dim, self.cfg.nh_kv, self.cfg.head_dim, update_sconv,
                    )?;
                    self.ops.sconv_dynamic_bf16(
                        &self.stream, self.scratch.v_buf.ptr(), vsw.ptr(), self.scratch.v_dyn.ptr(),
                        cache.v_conv.ptr(), self.scratch.k_buf.ptr(),
                        rows, kv_dim, self.cfg.nh_kv, self.cfg.head_dim, update_sconv,
                    )?;
                }
                _ => unreachable!(),
            }

            // Note: convolved K is in `kv_conv_tmp`, convolved V is in `k_buf`!
            self.ops.kv_norm_store_ctrl(
                &self.stream,
                self.scratch.kv_conv_tmp.ptr(),
                self.scratch.k_buf.ptr(),
                cache.kv.hot_k_ptr(),
                cache.kv.hot_v_ptr(),
                rows,
                self.cfg.nh_kv,
                self.cfg.head_dim,
                pos0,
                cache.kv.hot_cap,
                self.cfg.qk_clip,
                self.cfg.rms_eps,
                ctrl_ptr,
            )?;
            if ctrl_ptr == 0 {
                cache.kv.on_kv_written(&self.tkv, &self.stream, pos0, rows)?;
            }

            let win = if layer.is_local { self.cfg.sliding_window } else { 0 };
            if !layer.is_local && (attn_regime == 2 || (ctrl_ptr == 0 && cache.kv.cold_len() > 0)) {
                let hot_start = cache.kv.hot_start();
                if rows <= 8 {
                    let n_hot_splits = 4usize;
                    let n_cold_splits = 12usize;
                    let total_splits = 16usize;
                    cache.kv.attend_cold_splitk_ctrl(
                        &self.tkv,
                        &self.stream,
                        self.scratch.q_buf.ptr(),
                        q_dim,
                        self.scratch.sk_m.ptr(),
                        self.scratch.sk_l.ptr(),
                        self.scratch.sk_o.ptr(),
                        rows,
                        self.cfg.nh_q,
                        n_cold_splits,
                        total_splits,
                        attn_scale,
                        ctrl_ptr,
                    )?;
                    self.ops.attn_rel_sink_splitk_part_ctrl(
                        &self.stream,
                        self.scratch.q_buf.ptr(),
                        self.scratch.r_buf.ptr(),
                        cache.kv.hot_k_ptr(),
                        cache.kv.hot_v_ptr(),
                        layer.rel_proj_t.ptr(),
                        self.scratch.sk_m.ptr(),
                        self.scratch.sk_l.ptr(),
                        self.scratch.sk_o.ptr(),
                        rows,
                        self.cfg.nh_q,
                        self.cfg.nh_kv,
                        pos0,
                        cache.kv.hot_cap,
                        0,
                        self.cfg.rel_extent,
                        n_hot_splits,
                        attn_scale,
                        if ctrl_ptr != 0 { -1 } else { hot_start as i32 },
                        n_cold_splits,
                        total_splits,
                        ctrl_ptr,
                    )?;
                    self.ops.attn_rel_sink_splitk_reduce(
                        &self.stream,
                        self.scratch.sk_m.ptr(),
                        self.scratch.sk_l.ptr(),
                        self.scratch.sk_o.ptr(),
                        self.scratch.gate_buf.ptr(),
                        self.scratch.sink_buf.ptr(),
                        self.scratch.attn_out.ptr(),
                        rows,
                        self.cfg.nh_q,
                        total_splits,
                    )?;
                } else {
                    // Chunked prefill (`rows > 8`): compute cold+sink initial softmax into `cold_init_{m,l,o}`,
                    // then merge seamlessly inside `attn_rel_sink_with_init` over `hot_start .. pos0+rows`!
                    let cm = self.scratch.cold_init_m.as_ref().unwrap().ptr();
                    let cl = self.scratch.cold_init_l.as_ref().unwrap().ptr();
                    let co = self.scratch.cold_init_o.as_ref().unwrap().ptr();
                    let max_splits = (self.scratch.sk_slots / rows).min(8);
                    let n_cold_splits = if max_splits > 1 {
                        max_splits.min(((cache.kv.cold_len() + 255) / 256).max(1))
                    } else {
                        1
                    };
                    if n_cold_splits > 1 {
                        cache.kv.attend_cold_splitk(
                            &self.tkv,
                            &self.stream,
                            self.scratch.q_buf.ptr(),
                            q_dim,
                            self.scratch.sk_m.ptr(),
                            self.scratch.sk_l.ptr(),
                            self.scratch.sk_o.ptr(),
                            rows,
                            self.cfg.nh_q,
                            n_cold_splits,
                            n_cold_splits,
                            attn_scale,
                        )?;
                        self.tkv.reduce_splits(
                            &self.stream,
                            self.scratch.sk_m.ptr(),
                            self.scratch.sk_l.ptr(),
                            self.scratch.sk_o.ptr(),
                            cm,
                            cl,
                            co,
                            rows,
                            self.cfg.nh_q,
                            n_cold_splits,
                            self.cfg.head_dim,
                        )?;
                    } else {
                        cache.kv.attend_cold_splitk(
                            &self.tkv,
                            &self.stream,
                            self.scratch.q_buf.ptr(),
                            q_dim,
                            cm,
                            cl,
                            co,
                            rows,
                            self.cfg.nh_q,
                            1,
                            1,
                            attn_scale,
                        )?;
                    }
                    self.ops.attn_rel_sink_with_init(
                        &self.stream,
                        self.scratch.q_buf.ptr(),
                        self.scratch.r_buf.ptr(),
                        self.scratch.gate_buf.ptr(),
                        self.scratch.sink_buf.ptr(),
                        cache.kv.hot_k_ptr(),
                        cache.kv.hot_v_ptr(),
                        layer.rel_proj_t.ptr(),
                        self.scratch.attn_out.ptr(),
                        rows,
                        self.cfg.nh_q,
                        self.cfg.nh_kv,
                        pos0,
                        cache.kv.hot_cap,
                        0,
                        self.cfg.rel_extent,
                        attn_scale,
                        hot_start,
                        cm,
                        cl,
                        co,
                    )?;
                }
            } else if !layer.is_local && rows <= 8 && attn_regime == 1 {
                self.ops.attn_rel_sink_splitk_ctrl(
                    &self.stream,
                    self.scratch.q_buf.ptr(),
                    self.scratch.r_buf.ptr(),
                    self.scratch.gate_buf.ptr(),
                    self.scratch.sink_buf.ptr(),
                    cache.kv.hot_k_ptr(),
                    cache.kv.hot_v_ptr(),
                    layer.rel_proj_t.ptr(),
                    self.scratch.sk_m.ptr(),
                    self.scratch.sk_l.ptr(),
                    self.scratch.sk_o.ptr(),
                    self.scratch.attn_out.ptr(),
                    rows,
                    self.cfg.nh_q,
                    self.cfg.nh_kv,
                    pos0,
                    cache.kv.hot_cap,
                    win,
                    self.cfg.rel_extent,
                    16,
                    attn_scale,
                    ctrl_ptr,
                )?;
            } else {
                self.ops.attn_rel_sink_ctrl(
                    &self.stream,
                    self.scratch.q_buf.ptr(),
                    self.scratch.r_buf.ptr(),
                    self.scratch.gate_buf.ptr(),
                    self.scratch.sink_buf.ptr(),
                    cache.kv.hot_k_ptr(),
                    cache.kv.hot_v_ptr(),
                    layer.rel_proj_t.ptr(),
                    self.scratch.attn_out.ptr(),
                    rows,
                    self.cfg.nh_q,
                    self.cfg.nh_kv,
                    pos0,
                    cache.kv.hot_cap,
                    win,
                    self.cfg.rel_extent,
                    attn_scale,
                    ctrl_ptr,
                )?;
            }

            layer.wo.forward(
                &self.lin, &self.stream, self.scratch.attn_out.ptr(), q_dim,
                self.scratch.o_proj.ptr(), d, rows, false,
            )?;
            if save_sconv_hist {
                let util = self.dspark_util.as_ref().unwrap();
                let sh = &self.sconv_hists[visit_idx];
                util.sconv_save_history(&self.stream, cache.attn_conv.ptr(), self.scratch.o_proj.ptr(), sh.attn_hist.ptr(), rows, d)?;
            }
            self.ops.sconv_static_bf16(
                &self.stream,
                self.scratch.o_proj.ptr(),
                layer.attn_sconv.ptr(),
                cache.attn_conv.ptr(),
                self.scratch.attn_conv.ptr(),
                rows,
                d,
                update_sconv,
            )?;

            // --- C. Block Boundary + MLP AttnRes (+ optional Loop MLP Controller) ---
            let is_boundary = layer_idx % self.cfg.n_layers_per_block == 0;
            let (mlp_n_stack, mlp_last_ptr, mlp_addend_ptr) = if is_boundary {
                (num_blocks + 1, self.scratch.attn_conv.ptr(), 0u64)
            } else {
                (num_blocks, partial_ptr, self.scratch.attn_conv.ptr())
            };

            if pass_idx > 0 {
                self.ops.attn_res(
                    &self.stream,
                    self.scratch.stack.ptr(),
                    stack_stride_elems,
                    mlp_last_ptr,
                    mlp_addend_ptr,
                    self.mlp_queries[layer_idx].ptr(),
                    0, // F32 unnormalized
                    self.scratch.dest_f32.ptr(),
                    1,
                    rows,
                    d,
                    mlp_n_stack,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
                let mlp_msg_ptr = self.scratch.msg_f32.at(3 * f32_stream_bytes);
                self.ops.pair_rmsnorm_bf16(
                    &self.stream,
                    self.scratch.dest_f32.ptr(),
                    mlp_msg_ptr,
                    self.scratch.pair_bf16.ptr(),
                    1,
                    rows,
                    d,
                    false,
                    self.cfg.rms_eps,
                )?;
                let ctrl = layer.controllers.as_ref().unwrap();
                self.lin.linear_bf16(
                    &self.stream,
                    self.scratch.pair_bf16.ptr(),
                    2 * d,
                    ctrl.down[3].ptr(),
                    self.scratch.ctrl_h_bf16.ptr(),
                    self.cfg.gate_rank,
                    rows,
                    self.cfg.gate_rank,
                    2 * d,
                    false,
                )?;
                self.lin.linear_bf16(
                    &self.stream,
                    self.scratch.ctrl_h_bf16.ptr(),
                    self.cfg.gate_rank,
                    ctrl.gain_forget[3].ptr(),
                    self.scratch.ctrl_gf_f32.ptr(),
                    2 * d,
                    rows,
                    2 * d,
                    self.cfg.gate_rank,
                    true,
                )?;
                self.ops.blend_rmsnorm_bf16(
                    &self.stream,
                    self.scratch.dest_f32.ptr(),
                    mlp_msg_ptr,
                    self.scratch.ctrl_gf_f32.ptr(),
                    layer.mlp_norm.ptr(),
                    self.scratch.mlp_in.ptr(),
                    1,
                    rows,
                    d,
                    false,
                    false,
                    self.cfg.rms_eps,
                )?;
            } else {
                self.ops.attn_res(
                    &self.stream,
                    self.scratch.stack.ptr(),
                    stack_stride_elems,
                    mlp_last_ptr,
                    mlp_addend_ptr,
                    self.mlp_queries[layer_idx].ptr(),
                    layer.mlp_norm.ptr(),
                    self.scratch.mlp_in.ptr(),
                    1,
                    rows,
                    d,
                    mlp_n_stack,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
            }

            // --- D. Sparse MoE MLP (Router + Native NVFP4 / MXFP8) ---
            self.lin.linear_bf16(
                &self.stream,
                self.scratch.mlp_in.ptr(),
                d,
                layer.router_w.ptr(),
                self.scratch.router_logits.ptr(),
                self.cfg.num_experts,
                rows,
                self.cfg.num_experts,
                d,
                true,
            )?;
            self.moe.moe_router(
                &self.stream,
                self.scratch.router_logits.ptr(),
                layer.router_bias.ptr(),
                self.scratch.expert_ids.ptr(),
                self.scratch.route_w.ptr(),
                rows,
                self.cfg.num_experts,
                self.cfg.top_k,
                self.cfg.route_scale,
            )?;

            if layer.experts.is_pinned() {
                // Pinned-RAM overflow layer: stream active experts via PCIe DMA + Tensor Core GEMM!
                self.run_grouped_moe_prefill(layer_idx, rows)?;
            } else if rows == 1 {
                match &layer.experts {
                    ExpertWeights::Nvfp4 {
                        w13_u8,
                        w13_scale,
                        w13_gs,
                        w2_u8,
                        w2_scale,
                        w2_gs,
                        ..
                    } => {
                        self.moe.nvfp4_gate_up_situ(
                            &self.stream,
                            self.scratch.mlp_in.ptr(),
                            self.scratch.expert_ids.ptr(),
                            self.scratch.route_w.ptr(),
                            w13_u8.ptr(),
                            w13_scale.ptr(),
                            w13_gs.ptr(),
                            self.scratch.moe_mid.ptr(),
                            rows,
                            self.cfg.top_k,
                            self.cfg.inter,
                            d,
                            self.cfg.gate_softcap,
                            self.cfg.up_softcap,
                        )?;
                        self.moe.nvfp4_down_reduce(
                            &self.stream,
                            self.scratch.moe_mid.ptr(),
                            self.scratch.expert_ids.ptr(),
                            w2_u8.ptr(),
                            w2_scale.ptr(),
                            w2_gs.ptr(),
                            self.scratch.moe_out.ptr(),
                            rows,
                            self.cfg.top_k,
                            d,
                            self.cfg.inter,
                        )?;
                    }
                    ExpertWeights::Mxfp8 {
                        w13_fp8,
                        w13_scale,
                        w2_fp8,
                        w2_scale,
                    } => {
                        self.moe.mxfp8_gate_up_situ(
                            &self.stream,
                            self.scratch.mlp_in.ptr(),
                            self.scratch.expert_ids.ptr(),
                            self.scratch.route_w.ptr(),
                            w13_fp8.ptr(),
                            w13_scale.ptr(),
                            self.scratch.moe_mid.ptr(),
                            rows,
                            self.cfg.top_k,
                            self.cfg.inter,
                            d,
                            self.cfg.gate_softcap,
                            self.cfg.up_softcap,
                        )?;
                        self.moe.mxfp8_down_reduce(
                            &self.stream,
                            self.scratch.moe_mid.ptr(),
                            self.scratch.expert_ids.ptr(),
                            w2_fp8.ptr(),
                            w2_scale.ptr(),
                            self.scratch.moe_out.ptr(),
                            rows,
                            self.cfg.top_k,
                            d,
                            self.cfg.inter,
                        )?;
                    }
                    ExpertWeights::Nvfp4Pinned { .. } | ExpertWeights::Mxfp8Pinned { .. } => {
                        unreachable!()
                    }
                }
            } else if rows < 32 || (d % 64 == 0 && self.cfg.inter % 64 == 0) {
                let use_tc_prefill = rows >= 32 && d % 64 == 0 && self.cfg.inter % 64 == 0;
                let max_active = (rows * self.cfg.top_k).min(self.cfg.num_experts);
                self.moe.group_small_batch(
                    &self.stream,
                    self.scratch.expert_ids.ptr(),
                    self.scratch.route_w.ptr(),
                    self.scratch.moe_unique_experts.ptr(),
                    self.scratch.moe_expert_offsets.ptr(),
                    self.scratch.moe_num_active.ptr(),
                    self.scratch.sorted_src_rows.ptr(),
                    self.scratch.sorted_gammas.ptr(),
                    self.scratch.tok_slot_pos.ptr(),
                    rows,
                    self.cfg.top_k,
                    self.cfg.num_experts,
                )?;
                match &layer.experts {
                    ExpertWeights::Nvfp4 {
                        w13_u8,
                        w13_scale,
                        w13_gs,
                        w2_u8,
                        w2_scale,
                        w2_gs,
                        ..
                    } => {
                        if use_tc_prefill {
                            self.moe.nvfp4_pf_gate_up_situ(
                                &self.stream,
                                self.scratch.mlp_in.ptr(),
                                self.scratch.moe_unique_experts.ptr(),
                                self.scratch.moe_expert_offsets.ptr(),
                                self.scratch.moe_num_active.ptr(),
                                self.scratch.sorted_src_rows.ptr(),
                                self.scratch.sorted_gammas.ptr(),
                                w13_u8.ptr(),
                                w13_scale.ptr(),
                                w13_gs.ptr(),
                                self.scratch.moe_mid.ptr(),
                                max_active,
                                self.cfg.inter,
                                d,
                                self.cfg.gate_softcap,
                                self.cfg.up_softcap,
                            )?;
                            self.moe.nvfp4_pf_down(
                                &self.stream,
                                self.scratch.moe_mid.ptr(),
                                self.scratch.moe_unique_experts.ptr(),
                                self.scratch.moe_expert_offsets.ptr(),
                                self.scratch.moe_num_active.ptr(),
                                w2_u8.ptr(),
                                w2_scale.ptr(),
                                w2_gs.ptr(),
                                self.scratch.sorted_y.ptr(),
                                max_active,
                                d,
                                self.cfg.inter,
                            )?;
                        } else {
                            self.moe.nvfp4_gate_up_situ_batched(
                                &self.stream,
                                self.scratch.mlp_in.ptr(),
                                self.scratch.moe_unique_experts.ptr(),
                                self.scratch.moe_expert_offsets.ptr(),
                                self.scratch.moe_num_active.ptr(),
                                self.scratch.sorted_src_rows.ptr(),
                                self.scratch.sorted_gammas.ptr(),
                                w13_u8.ptr(),
                                w13_scale.ptr(),
                                w13_gs.ptr(),
                                self.scratch.moe_mid.ptr(),
                                max_active,
                                self.cfg.inter,
                                d,
                                self.cfg.gate_softcap,
                                self.cfg.up_softcap,
                            )?;
                            self.moe.nvfp4_down_batched(
                                &self.stream,
                                self.scratch.moe_mid.ptr(),
                                self.scratch.moe_unique_experts.ptr(),
                                self.scratch.moe_expert_offsets.ptr(),
                                self.scratch.moe_num_active.ptr(),
                                w2_u8.ptr(),
                                w2_scale.ptr(),
                                w2_gs.ptr(),
                                self.scratch.sorted_y.ptr(),
                                max_active,
                                d,
                                self.cfg.inter,
                            )?;
                        }
                    }
                    ExpertWeights::Mxfp8 {
                        w13_fp8,
                        w13_scale,
                        w2_fp8,
                        w2_scale,
                    } => {
                        if use_tc_prefill {
                            self.moe.mxfp8_pf_gate_up_situ(
                                &self.stream,
                                self.scratch.mlp_in.ptr(),
                                self.scratch.moe_unique_experts.ptr(),
                                self.scratch.moe_expert_offsets.ptr(),
                                self.scratch.moe_num_active.ptr(),
                                self.scratch.sorted_src_rows.ptr(),
                                self.scratch.sorted_gammas.ptr(),
                                w13_fp8.ptr(),
                                w13_scale.ptr(),
                                self.scratch.moe_mid.ptr(),
                                max_active,
                                self.cfg.inter,
                                d,
                                self.cfg.gate_softcap,
                                self.cfg.up_softcap,
                            )?;
                            self.moe.mxfp8_pf_down(
                                &self.stream,
                                self.scratch.moe_mid.ptr(),
                                self.scratch.moe_unique_experts.ptr(),
                                self.scratch.moe_expert_offsets.ptr(),
                                self.scratch.moe_num_active.ptr(),
                                w2_fp8.ptr(),
                                w2_scale.ptr(),
                                self.scratch.sorted_y.ptr(),
                                max_active,
                                d,
                                self.cfg.inter,
                            )?;
                        } else {
                            self.moe.mxfp8_gate_up_situ_batched(
                                &self.stream,
                                self.scratch.mlp_in.ptr(),
                                self.scratch.moe_unique_experts.ptr(),
                                self.scratch.moe_expert_offsets.ptr(),
                                self.scratch.moe_num_active.ptr(),
                                self.scratch.sorted_src_rows.ptr(),
                                self.scratch.sorted_gammas.ptr(),
                                w13_fp8.ptr(),
                                w13_scale.ptr(),
                                self.scratch.moe_mid.ptr(),
                                max_active,
                                self.cfg.inter,
                                d,
                                self.cfg.gate_softcap,
                                self.cfg.up_softcap,
                            )?;
                            self.moe.mxfp8_down_batched(
                                &self.stream,
                                self.scratch.moe_mid.ptr(),
                                self.scratch.moe_unique_experts.ptr(),
                                self.scratch.moe_expert_offsets.ptr(),
                                self.scratch.moe_num_active.ptr(),
                                w2_fp8.ptr(),
                                w2_scale.ptr(),
                                self.scratch.sorted_y.ptr(),
                                max_active,
                                d,
                                self.cfg.inter,
                            )?;
                        }
                    }
                    ExpertWeights::Nvfp4Pinned { .. } | ExpertWeights::Mxfp8Pinned { .. } => {
                        unreachable!()
                    }
                }
                self.moe.reduce_sorted_slots_bf16(
                    &self.stream,
                    self.scratch.sorted_y.ptr(),
                    self.scratch.tok_slot_pos.ptr(),
                    self.scratch.moe_out.ptr(),
                    rows,
                    self.cfg.top_k,
                    d,
                )?;
            } else {
                // Fallback for unaligned expert dimensions (`d % 64 != 0` or `inter % 64 != 0`).
                self.run_grouped_moe_prefill(layer_idx, rows)?;
            }

            // --- E. Post-MLP ShortConv + Residual Update ---
            if save_sconv_hist {
                let util = self.dspark_util.as_ref().unwrap();
                let sh = &self.sconv_hists[visit_idx];
                util.sconv_save_history(&self.stream, cache.mlp_conv.ptr(), self.scratch.moe_out.ptr(), sh.mlp_hist.ptr(), rows, d)?;
            }
            self.ops.sconv_static_bf16(
                &self.stream,
                self.scratch.moe_out.ptr(),
                layer.mlp_sconv.ptr(),
                cache.mlp_conv.ptr(),
                self.scratch.mlp_conv.ptr(),
                rows,
                d,
                update_sconv,
            )?;

            if is_boundary {
                num_blocks += 1;
                self.ops.add_bf16(
                    &self.stream,
                    self.scratch.attn_conv.ptr(),
                    self.scratch.mlp_conv.ptr(),
                    self.scratch.stack.at(num_blocks * stack_stride_bytes),
                    rows * d,
                )?;
            } else {
                let dst = self.scratch.stack.at(num_blocks * stack_stride_bytes);
                self.ops.add3_bf16(
                    &self.stream,
                    dst,
                    self.scratch.attn_conv.ptr(),
                    self.scratch.mlp_conv.ptr(),
                    dst,
                    rows * d,
                )?;
            }
        }

        if logits_mode == LogitsMode::None && !capture_taps {
            return Ok(());
        }

        // 3. Final AttnRes + Final RMSNorm (needed for logits AND/OR final tap `visit == 48`!)
        let final_partial = self.scratch.stack.at(num_blocks * stack_stride_bytes);
        self.ops.attn_res(
            &self.stream,
            self.scratch.stack.ptr(),
            stack_stride_elems,
            final_partial,
            0,
            self.output_query.ptr(),
            self.final_norm.ptr(),
            self.scratch.mlp_in.ptr(), // reuse mlp_in [rows, D] BF16 for final_h
            1,
            rows,
            d,
            num_blocks,
            self.cfg.rms_eps,
            self.cfg.rms_eps,
        )?;

        if capture_taps {
            if let (Some(dr), Some(util)) = (self.drafter.as_ref(), self.dspark_util.as_ref()) {
                let final_visit = self.visits.len();
                let tids = dr.target_layer_ids();
                if let Some(tap_idx) = tids.iter().position(|&id| id == final_visit) {
                    util.store_tap(
                        &self.stream,
                        self.scratch.mlp_in.ptr(),
                        dr.taps_ptr(),
                        rows,
                        tids.len(),
                        tap_idx,
                        d,
                    )?;
                }
            }
        }

        let out_rows = match logits_mode {
            LogitsMode::None => return Ok(()),
            LogitsMode::LastOnly => 1usize,
            LogitsMode::AllRows => rows,
        };
        let h_ptr = if logits_mode == LogitsMode::LastOnly {
            self.scratch.mlp_in.at((rows - 1) * d * 2)
        } else {
            self.scratch.mlp_in.ptr()
        };
        let vocab = self.cfg.unpadded_vocab_size;
        self.lm_head.forward(
            &self.lin,
            &self.stream,
            h_ptr,
            d,
            self.scratch.logits_f32.ptr(),
            vocab,
            out_rows,
            true,
        )?;
        self.ops.softcap_f32(
            &self.stream,
            self.scratch.logits_f32.ptr(),
            out_rows * vocab,
            self.cfg.final_logit_softcap,
        )?;
        if run_argmax {
            self.ops.argmax_f32(
                &self.stream,
                self.scratch.logits_f32.ptr(),
                self.scratch.argmax_part_val.ptr(),
                self.scratch.argmax_part_idx.ptr(),
                self.scratch.d_argmax.ptr(),
                out_rows,
                vocab,
            )?;
        }
        Ok(())
    }

    fn run_grouped_moe_prefill(&self, layer_idx: usize, rows: usize) -> Result<(), Box<dyn Error>> {
        let layer = &self.layers[layer_idx];
        let e_cnt = self.cfg.num_experts;
        let top_k = self.cfg.top_k;
        let total = rows * top_k;
        let d = self.cfg.hidden;
        let inter = self.cfg.inter;

        let mut h_ids = vec![0i32; total];
        let mut h_rw = vec![0.0f32; total];
        unsafe {
            self.stream.dtoh_async(h_ids.as_mut_ptr() as *mut u8, self.scratch.expert_ids.ptr(), total * 4)?;
            self.stream.dtoh_async(h_rw.as_mut_ptr() as *mut u8, self.scratch.route_w.ptr(), total * 4)?;
        }
        self.stream.synchronize()?;

        let mut counts = vec![0usize; e_cnt];
        for (i, &eid) in h_ids.iter().enumerate() {
            if eid < 0 || (eid as usize) >= e_cnt {
                let mut h_rl = vec![0.0f32; rows * e_cnt];
                unsafe {
                    self.stream.dtoh_async(
                        h_rl.as_mut_ptr() as *mut u8,
                        self.scratch.router_logits.ptr(),
                        h_rl.len() * 4,
                    )?;
                }
                self.stream.synchronize()?;
                let r = i / top_k;
                let sample = &h_rl[r * e_cnt..(r * e_cnt + 8).min(h_rl.len())];
                return Err(format!(
                    "inkling2 moe router invalid expert id {eid} at layer={layer_idx} rows={rows} tok={r} slot={} sample_logits={sample:?}",
                    i % top_k
                ).into());
            }
            counts[eid as usize] += 1;
        }
        let mut offsets = vec![0usize; e_cnt + 1];
        for e in 0..e_cnt {
            offsets[e + 1] = offsets[e] + counts[e];
        }
        let mut cursor = offsets[..e_cnt].to_vec();
        let mut src_rows = vec![0i32; total];
        let mut sorted_gammas = vec![0.0f32; total];
        let mut tok_slot_pos = vec![0i32; total];
        for t in 0..rows {
            for s in 0..top_k {
                let idx = t * top_k + s;
                let e = h_ids[idx] as usize;
                let m = cursor[e];
                cursor[e] += 1;
                src_rows[m] = t as i32;
                sorted_gammas[m] = h_rw[idx];
                tok_slot_pos[idx] = m as i32;
            }
        }

        unsafe {
            self.stream.htod_async(self.scratch.sorted_src_rows.ptr(), src_rows.as_ptr() as *const u8, total * 4)?;
            self.stream.htod_async(self.scratch.sorted_gammas.ptr(), sorted_gammas.as_ptr() as *const u8, total * 4)?;
            self.stream.htod_async(self.scratch.tok_slot_pos.ptr(), tok_slot_pos.as_ptr() as *const u8, total * 4)?;
        }
        self.moe.gather_rows_bf16(
            &self.stream,
            self.scratch.mlp_in.ptr(),
            self.scratch.sorted_src_rows.ptr(),
            self.scratch.sorted_x.ptr(),
            total,
            d,
        )?;

        for e in 0..e_cnt {
            let off = offsets[e];
            let cnt = counts[e];
            if cnt == 0 {
                continue;
            }
            // Dequantize expert `e` w13 -> `exp_w_bf16 [2*inter, d]`
            match &layer.experts {
                ExpertWeights::Nvfp4 { w13_u8, w13_scale, w13_gs_host, .. } => {
                    let w_stride = 2 * inter * (d / 2);
                    let s_stride = 2 * inter * (d / 16);
                    self.moe.dequant_nvfp4_to_bf16(
                        &self.stream,
                        w13_u8.at(e * w_stride),
                        w13_scale.at(e * s_stride),
                        w13_gs_host[e],
                        self.scratch.exp_w_bf16.ptr(),
                        2 * inter,
                        d,
                    )?;
                }
                ExpertWeights::Mxfp8 { w13_fp8, w13_scale, .. } => {
                    let w_stride = 2 * inter * d;
                    let s_stride = 2 * inter * (d / 32);
                    self.moe.dequant_mxfp8_to_bf16(
                        &self.stream,
                        w13_fp8.at(e * w_stride),
                        w13_scale.at(e * s_stride),
                        self.scratch.exp_w_bf16.ptr(),
                        2 * inter,
                        d,
                    )?;
                }
                ExpertWeights::Nvfp4Pinned { w13_u8, w13_scale, w13_gs_host, .. } => {
                    let w_stride = 2 * inter * (d / 2);
                    let s_stride = 2 * inter * (d / 16);
                    unsafe {
                        self.stream.htod_async(self.scratch.stage_exp_w.ptr(), w13_u8.as_ptr().add(e * w_stride), w_stride)?;
                        self.stream.htod_async(self.scratch.stage_exp_s.ptr(), w13_scale.as_ptr().add(e * s_stride), s_stride)?;
                    }
                    self.moe.dequant_nvfp4_to_bf16(
                        &self.stream,
                        self.scratch.stage_exp_w.ptr(),
                        self.scratch.stage_exp_s.ptr(),
                        w13_gs_host[e],
                        self.scratch.exp_w_bf16.ptr(),
                        2 * inter,
                        d,
                    )?;
                }
                ExpertWeights::Mxfp8Pinned { w13_fp8, w13_scale, .. } => {
                    let w_stride = 2 * inter * d;
                    let s_stride = 2 * inter * (d / 32);
                    unsafe {
                        self.stream.htod_async(self.scratch.stage_exp_w.ptr(), w13_fp8.as_ptr().add(e * w_stride), w_stride)?;
                        self.stream.htod_async(self.scratch.stage_exp_s.ptr(), w13_scale.as_ptr().add(e * s_stride), s_stride)?;
                    }
                    self.moe.dequant_mxfp8_to_bf16(
                        &self.stream,
                        self.scratch.stage_exp_w.ptr(),
                        self.scratch.stage_exp_s.ptr(),
                        self.scratch.exp_w_bf16.ptr(),
                        2 * inter,
                        d,
                    )?;
                }
            }
            self.lin.linear_bf16(
                &self.stream,
                self.scratch.sorted_x.at(off * d * 2),
                d,
                self.scratch.exp_w_bf16.ptr(),
                self.scratch.sorted_gu.at(off * 2 * inter * 2),
                2 * inter,
                cnt,
                2 * inter,
                d,
                false,
            )?;
            self.moe.situ_interleaved_bf16(
                &self.stream,
                self.scratch.sorted_gu.at(off * 2 * inter * 2),
                self.scratch.sorted_gammas.at(off * 4),
                self.scratch.moe_mid.at(off * inter * 2),
                cnt,
                inter,
                self.cfg.gate_softcap,
                self.cfg.up_softcap,
            )?;

            // Dequantize expert `e` w2 -> `exp_w_bf16 [d, inter]`
            match &layer.experts {
                ExpertWeights::Nvfp4 { w2_u8, w2_scale, w2_gs_host, .. } => {
                    let w_stride = d * (inter / 2);
                    let s_stride = d * (inter / 16);
                    self.moe.dequant_nvfp4_to_bf16(
                        &self.stream,
                        w2_u8.at(e * w_stride),
                        w2_scale.at(e * s_stride),
                        w2_gs_host[e],
                        self.scratch.exp_w_bf16.ptr(),
                        d,
                        inter,
                    )?;
                }
                ExpertWeights::Mxfp8 { w2_fp8, w2_scale, .. } => {
                    let w_stride = d * inter;
                    let s_stride = d * (inter / 32);
                    self.moe.dequant_mxfp8_to_bf16(
                        &self.stream,
                        w2_fp8.at(e * w_stride),
                        w2_scale.at(e * s_stride),
                        self.scratch.exp_w_bf16.ptr(),
                        d,
                        inter,
                    )?;
                }
                ExpertWeights::Nvfp4Pinned { w2_u8, w2_scale, w2_gs_host, .. } => {
                    let w_stride = d * (inter / 2);
                    let s_stride = d * (inter / 16);
                    unsafe {
                        self.stream.htod_async(self.scratch.stage_exp_w.ptr(), w2_u8.as_ptr().add(e * w_stride), w_stride)?;
                        self.stream.htod_async(self.scratch.stage_exp_s.ptr(), w2_scale.as_ptr().add(e * s_stride), s_stride)?;
                    }
                    self.moe.dequant_nvfp4_to_bf16(
                        &self.stream,
                        self.scratch.stage_exp_w.ptr(),
                        self.scratch.stage_exp_s.ptr(),
                        w2_gs_host[e],
                        self.scratch.exp_w_bf16.ptr(),
                        d,
                        inter,
                    )?;
                }
                ExpertWeights::Mxfp8Pinned { w2_fp8, w2_scale, .. } => {
                    let w_stride = d * inter;
                    let s_stride = d * (inter / 32);
                    unsafe {
                        self.stream.htod_async(self.scratch.stage_exp_w.ptr(), w2_fp8.as_ptr().add(e * w_stride), w_stride)?;
                        self.stream.htod_async(self.scratch.stage_exp_s.ptr(), w2_scale.as_ptr().add(e * s_stride), s_stride)?;
                    }
                    self.moe.dequant_mxfp8_to_bf16(
                        &self.stream,
                        self.scratch.stage_exp_w.ptr(),
                        self.scratch.stage_exp_s.ptr(),
                        self.scratch.exp_w_bf16.ptr(),
                        d,
                        inter,
                    )?;
                }
            }
            self.lin.linear_bf16(
                &self.stream,
                self.scratch.moe_mid.at(off * inter * 2),
                inter,
                self.scratch.exp_w_bf16.ptr(),
                self.scratch.sorted_y.at(off * d * 2),
                d,
                cnt,
                d,
                inter,
                false,
            )?;
        }

        self.moe.reduce_sorted_slots_bf16(
            &self.stream,
            self.scratch.sorted_y.ptr(),
            self.scratch.tok_slot_pos.ptr(),
            self.scratch.moe_out.ptr(),
            rows,
            top_k,
            d,
        )?;
        Ok(())
    }
}

impl InferenceEngine for Inkling2LoopEngine {
    fn arch(&self) -> ModelArch {
        ModelArch::Inkling2Loop
    }

    fn chat_template(&self) -> ChatTemplateKind {
        ChatTemplateKind::Inkling2
    }

    fn load_summary(&self) -> &LoadSummary {
        &self.load_summary
    }

    fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    fn vision_spec(&self) -> Option<VisionSpec> {
        self.vision_spec.clone()
    }

    fn encode_images(&mut self, images: &[DecodedImage]) -> Result<Vec<EncodedImage>, Box<dyn Error>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let Some(ref spec) = self.vision_spec else {
            return Err("this Inkling-2 checkpoint does not have vision encoder weights".into());
        };
        encode_images_on_demand(
            spec,
            &self.ctx,
            &self.stream,
            &self.lin,
            None,
            &self.ckpt_dir,
            images,
        )
    }

    fn pool_stats(&self) -> PoolStats {
        PoolStats::default()
    }

    fn expert_hits(&self) -> &[u64] {
        &self.empty_hits
    }

    fn health(&self) -> EngineHealth {
        let ls = &self.load_summary;
        EngineHealth {
            arch: self.arch().as_str(),
            drafter: self.has_drafter(),
            vision: self.vision_spec.is_some(),
            max_ctx: self.max_ctx,
            vram_slots: ls.vram_slots,
            ram_slots: 0,
            vram_am_pinned: ls.vram_slots,
            ram_am_pinned: 0,
        }
    }

    fn think_token_ids(&self) -> Option<(i32, i32)> {
        None
    }

    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        let prompt = req.prompt_tokens;
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt.len() > self.max_ctx {
            return Err(format!(
                "prompt length {} > max_ctx {}",
                prompt.len(),
                self.max_ctx
            )
            .into());
        }
        validate_vision_spans(prompt.len(), self.cfg.hidden, req.vision_spans)?;

        let t_pf = Instant::now();
        let restored = self.try_restore_prefix(prompt, req.vision_spans)?;
        if restored == 0 {
            self.reset_state()?;
        }

        let remaining = &prompt[restored..];
        let max_rows = self.scratch.max_rows;
        let last_logits = if remaining.len() > 1 {
            // Prefill `prompt[restored .. prompt.len() - 1]` and snapshot right before the final token so
            // repeated or branching prompts reuse the compressed tiered KV prefix cache (`n < prompt.len()`).
            let body = &remaining[..remaining.len() - 1];
            let mut off = 0usize;
            while off < body.len() {
                let chunk_len = (body.len() - off).min(max_rows);
                self.forward_chunk_mm(&body[off..off + chunk_len], false, req.vision_spans)?;
                off += chunk_len;
            }
            let last_body_pos = restored + body.len();
            let splits_vision = req
                .vision_spans
                .iter()
                .any(|sp| sp.token_start < last_body_pos && last_body_pos < sp.token_start + sp.token_len);
            if !splits_vision {
                let _ = self.save_prefix_snapshot();
            }
            self.forward_chunk_mm(&remaining[remaining.len() - 1..], true, req.vision_spans)?
        } else {
            self.forward_chunk_mm(remaining, true, req.vision_spans)?
        };
        let prefill_secs = t_pf.elapsed().as_secs_f64();
        let logits = last_logits.ok_or("prefill produced no logits")?;

        let mut rng_state = req.seed ^ 0x9E37_79B9_7F4A_7C15u64;
        let mut generated = Vec::with_capacity(req.max_tokens);
        let mut next_tok = sample_logits(&logits, req.temperature, req.top_p, &mut rng_state);
        let mut finish_reason = "length";
        let mut spec_stats = SpecDecodeStats::default();
        let vocab = self.cfg.unpadded_vocab_size;

        let t_dec = Instant::now();
        if self.drafter.is_some() && req.max_drafts > 0 {
            let is_greedy = req.temperature <= 1e-5;
            let eos = self.cfg.eos_token_id;

            // Emit the first token sampled from prefill logits (`anchor_tok`)
            if next_tok == eos || next_tok == 199999 {
                finish_reason = "stop";
            } else {
                generated.push(next_tok);
                if !on_token(next_tok) {
                    finish_reason = "stop";
                } else {
                    let mut anchor_tok = next_tok;
                    let draft_bs = self.drafter.as_ref().map_or(1, Inkling2Drafter::block_size);
                    while generated.len() < req.max_tokens && self.cur_pos < self.max_ctx {
                        let rem_tokens = req.max_tokens - generated.len();
                        let rem_ctx = self.max_ctx - self.cur_pos;
                        let max_verify = rem_tokens.min(rem_ctx).min(8);
                        if max_verify <= 1 || rem_ctx < draft_bs {
                            // Final single token or near context boundary (avoid wrapping full draft block onto prefix slots 0..)
                            let t = if is_greedy {
                                self.forward_chunk_argmax(&[anchor_tok], false, false)?[0]
                            } else {
                                let logits = self
                                    .forward_chunk(&[anchor_tok], true)?
                                    .ok_or("decode produced no logits")?;
                                sample_logits(&logits, req.temperature, req.top_p, &mut rng_state)
                            };
                            if t == eos || t == 199999 {
                                finish_reason = "stop";
                                break;
                            }
                            generated.push(t);
                            if !on_token(t) {
                                finish_reason = "stop";
                                break;
                            }
                            anchor_tok = t;
                            continue;
                        }

                        // 1. Draft `k_draft` tokens with DFlash2 OR native DSpark + Markov RNN head
                        let t_dr = Instant::now();
                        let pos0 = self.cur_pos;
                        let k_draft = (max_verify - 1).min(req.max_drafts).min(draft_bs.saturating_sub(1)).min(7);
                        let mut draft_dists: Vec<Vec<(usize, f32)>> = Vec::new();
                        let drafted = match self.drafter.as_mut().unwrap() {
                            Inkling2Drafter::DFlash(rt) => {
                                let d_hidden = self.cfg.hidden;
                                let rms_eps = self.cfg.rms_eps;
                                let embed_vocab = self.cfg.vocab_size;
                                let embed_host = &self.embed_host;
                                let embed_norm_ptr = self.embed_norm.ptr();
                                let mask_id = rt.drafter.cfg.mask_token_id;
                                let ops = &self.ops;
                                let lm_head = &self.lm_head;
                                let lin = &self.lin;
                                let stream = &self.stream;
                                let conf = req.conf_threshold;
                                let gather_fn = |toks: &[i32], mask_ov: Option<&[u16]>, dst: &mut [u16]| {
                                    gather_raw_bf16(
                                        embed_host,
                                        embed_vocab,
                                        d_hidden,
                                        toks,
                                        mask_id,
                                        mask_ov,
                                        dst,
                                    );
                                };
                                // Run the target's exact 256-thread GPU `rmsnorm_bf16` inside the draft CUDA Graph!
                                let prep_x_fn = |s: &Stream, src_y: CuDevicePtr, dst_x: CuDevicePtr, block: usize, has_mask_ov: bool| -> Result<(), Box<dyn Error>> {
                                    if !has_mask_ov {
                                        ops.rmsnorm_bf16(s, src_y, embed_norm_ptr, dst_x, block, d_hidden, rms_eps)?;
                                    } else {
                                        ops.rmsnorm_bf16(s, src_y, embed_norm_ptr, dst_x, 1, d_hidden, rms_eps)?;
                                        if block > 1 {
                                            let row_bytes = d_hidden * 2;
                                            s.dtod_async(
                                                dst_x + row_bytes as u64,
                                                src_y + row_bytes as u64,
                                                (block - 1) * row_bytes,
                                            )?;
                                        }
                                    }
                                    Ok(())
                                };
                                // Raw un-softcapped F32 logits (`vocab = unpadded_vocab_size`); DFlash2 applies
                                // `final_logit_softcapping = 30.0` per `selector_softcap_mode` ("after_correction").
                                let lm_head_f32 = |s: &Stream, hn_ptr: CuDevicePtr, logits_ptr: CuDevicePtr, rows: usize| -> Result<(), Box<dyn Error>> {
                                    lm_head.forward(lin, s, hn_ptr, d_hidden, logits_ptr, vocab, rows, true)?;
                                    Ok(())
                                };
                                let (toks, dists) = rt.drafter.propose_with_x_prep(
                                    stream,
                                    lin,
                                    gather_fn,
                                    prep_x_fn,
                                    lm_head_f32,
                                    anchor_tok,
                                    pos0,
                                    k_draft,
                                    conf,
                                    if is_greedy { 0.0 } else { req.temperature },
                                    if is_greedy { 1.0 } else { req.top_p },
                                    if is_greedy { None } else { Some(&mut rng_state) },
                                )?;
                                draft_dists = dists;
                                toks
                            }
                            Inkling2Drafter::DSpark(dr) => {
                                let d_hidden = self.cfg.hidden;
                                let lm_head = &self.lm_head;
                                let lin = &self.lin;
                                let stream = &self.stream;
                                let lm_head_bf16 = |x_ptr: CuDevicePtr, out_ptr: CuDevicePtr, rows: usize| -> Result<(), Box<dyn Error>> {
                                    lm_head.forward(lin, stream, x_ptr, d_hidden, out_ptr, vocab, rows, false)?;
                                    Ok(())
                                };
                                if is_greedy {
                                    dr.propose::<_, fn(&[f32]) -> i32>(
                                        &self.stream,
                                        &self.lin,
                                        &self.ops,
                                        anchor_tok,
                                        pos0,
                                        k_draft,
                                        &self.embed_host,
                                        self.cfg.vocab_size,
                                        self.embed_norm.ptr(),
                                        lm_head_bf16,
                                        None,
                                    )?
                                } else {
                                    let temp = req.temperature;
                                    let top_p = req.top_p;
                                    let sampler = |step_logits: &[f32]| -> i32 {
                                        let dist = build_top_p_dist(step_logits, temp, top_p);
                                        let tok = sample_dist(&dist, &mut rng_state);
                                        draft_dists.push(dist);
                                        tok
                                    };
                                    dr.propose(
                                        &self.stream,
                                        &self.lin,
                                        &self.ops,
                                        anchor_tok,
                                        pos0,
                                        k_draft,
                                        &self.embed_host,
                                        self.cfg.vocab_size,
                                        self.embed_norm.ptr(),
                                        lm_head_bf16,
                                        Some(sampler),
                                    )?
                                }
                            }
                        };
                        spec_stats.draft_secs += t_dr.elapsed().as_secs_f64();

                        // 2. Verify `[anchor_tok, drafted[0..n_draft]]` in ONE target forward pass!
                        let n_draft = drafted.len();
                        let mut verify_tokens = Vec::with_capacity(1 + n_draft);
                        verify_tokens.push(anchor_tok);
                        verify_tokens.extend_from_slice(&drafted[..n_draft]);
                        let t_len = verify_tokens.len();

                        let t_ver = Instant::now();
                        let mut n_accepted = 0usize;
                        let mut final_tok = 0i32;
                        if is_greedy {
                            let argmax_ids = self.forward_chunk_argmax(&verify_tokens, true, true)?;
                            spec_stats.verify_secs += t_ver.elapsed().as_secs_f64();
                            let mut matched_all = true;
                            for k in 0..n_draft {
                                let target_tok = argmax_ids[k];
                                if target_tok == drafted[k] {
                                    n_accepted += 1;
                                } else {
                                    final_tok = target_tok;
                                    matched_all = false;
                                    break;
                                }
                            }
                            if matched_all {
                                final_tok = argmax_ids[n_draft];
                            }
                        } else {
                            let all_logits = self
                                .forward_chunk_internal(&verify_tokens, true, true, LogitsMode::AllRows)?
                                .ok_or("spec verify produced no logits")?;
                            spec_stats.verify_secs += t_ver.elapsed().as_secs_f64();
                            let mut matched_all = true;
                            for k in 0..n_draft {
                                let row = &all_logits[k * vocab..(k + 1) * vocab];
                                let p_dist = build_top_p_dist(row, req.temperature, req.top_p);
                                let q_dist = &draft_dists[k];
                                let dk = drafted[k] as usize;
                                let p_dk = lookup_dist(&p_dist, dk);
                                let q_dk = lookup_dist(q_dist, dk);
                                let u = xorshift_f32(&mut rng_state);
                                if q_dk > 0.0 && u * q_dk <= p_dk {
                                    n_accepted += 1;
                                } else {
                                    final_tok = sample_residual(&p_dist, q_dist, &mut rng_state);
                                    matched_all = false;
                                    break;
                                }
                            }
                            if matched_all {
                                let last_row = &all_logits[n_draft * vocab..(n_draft + 1) * vocab];
                                let p_dist = build_top_p_dist(last_row, req.temperature, req.top_p);
                                final_tok = sample_dist(&p_dist, &mut rng_state);
                            }
                        }

                        spec_stats.rounds += 1;
                        spec_stats.total_drafted += n_draft;
                        spec_stats.total_accepted += n_accepted;

                        // 4. Emit accepted tokens + final/bonus token, tracking exact stop boundary!
                        let mut emitted_this_round = 0usize;
                        let mut stopped = false;
                        for k in 0..n_accepted {
                            let tok = drafted[k];
                            if tok == eos || tok == 199999 {
                                finish_reason = "stop";
                                stopped = true;
                                break;
                            }
                            generated.push(tok);
                            emitted_this_round += 1;
                            if !on_token(tok) {
                                finish_reason = "stop";
                                stopped = true;
                                break;
                            }
                            if generated.len() >= req.max_tokens {
                                stopped = true;
                                break;
                            }
                        }
                        if !stopped {
                            if final_tok == eos || final_tok == 199999 {
                                finish_reason = "stop";
                                stopped = true;
                            } else {
                                generated.push(final_tok);
                                emitted_this_round += 1;
                                if !on_token(final_tok) {
                                    finish_reason = "stop";
                                    stopped = true;
                                } else if generated.len() >= req.max_tokens {
                                    stopped = true;
                                }
                            }
                        }

                        // 5. Commit exact target SConv + KV + draft context KV for committed prefix!
                        // `verify_tokens[0]` is `anchor_tok`; `verify_tokens[1..1+n_accepted]` are accepted drafts.
                        // If we stopped early after `emitted_this_round` tokens, commit at most `1 + n_accepted`.
                        let n_commit = if stopped {
                            (1 + emitted_this_round.min(n_accepted)).min(t_len)
                        } else {
                            1 + n_accepted
                        };
                        let t_com = Instant::now();
                        self.commit_sconv_history(n_commit)?;
                        self.cur_pos = pos0 + n_commit;
                        self.maybe_evict_tiered_kv(self.cur_pos)?;
                        self.cached_tokens.extend_from_slice(&verify_tokens[..n_commit]);
                        self.ingest_drafter_context(n_commit, pos0, true, true)?;
                        spec_stats.commit_secs += t_com.elapsed().as_secs_f64();

                        if stopped {
                            break;
                        }
                        anchor_tok = final_tok;
                    }
                }
            }
        } else {
            let is_greedy = req.temperature <= 1e-5;
            for step in 0..req.max_tokens {
                if next_tok == self.cfg.eos_token_id || next_tok == 199999 {
                    finish_reason = "stop";
                    break;
                }
                generated.push(next_tok);
                if !on_token(next_tok) {
                    finish_reason = "stop";
                    break;
                }
                if step + 1 == req.max_tokens || self.cur_pos >= self.max_ctx {
                    break;
                }
                next_tok = if is_greedy {
                    self.forward_chunk_argmax(&[next_tok], false, false)?[0]
                } else {
                    let logits = self
                        .forward_chunk(&[next_tok], true)?
                        .ok_or("decode produced no logits")?;
                    sample_logits(&logits, req.temperature, req.top_p, &mut rng_state)
                };
            }
        }
        let decode_secs = t_dec.elapsed().as_secs_f64();
        let _ = self.save_prefix_snapshot();

        Ok(GenerateResult {
            generated_tokens: generated,
            prompt_tokens: prompt.len(),
            prefix_cached_tokens: restored,
            prefill_secs,
            decode_secs,
            finish_reason,
            spec_stats,
        })
    }
}

// ============================================================================
// Loading & Sampling Helpers
// ============================================================================

/// Gather raw BF16 token embeddings from host table (or pre-normalized mask override) for DFlash2.
fn gather_raw_bf16(
    embed_host: &[u16],
    vocab_size: usize,
    d: usize,
    toks: &[i32],
    mask_id: i32,
    mask_ov: Option<&[u16]>,
    dst: &mut [u16],
) {
    for (r, &tid) in toks.iter().enumerate() {
        let out = &mut dst[r * d..(r + 1) * d];
        if tid == mask_id {
            if let Some(m) = mask_ov {
                out.copy_from_slice(&m[..d]);
                continue;
            }
        }
        let tid_u = (tid.max(0) as usize).min(vocab_size - 1);
        out.copy_from_slice(&embed_host[tid_u * d..(tid_u + 1) * d]);
    }
}

fn upload_raw(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    idx: &SafetensorsIndex,
    name: &str,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let raw = idx.read_vec(name)?;
    let buf = ctx.alloc_device(raw.len())?;
    unsafe {
        stream.htod_async(buf.ptr(), raw.as_ptr(), raw.len())?;
    }
    Ok(buf)
}

fn load_pinned(
    ctx: &Arc<CudaContext>,
    idx: &SafetensorsIndex,
    name: &str,
) -> Result<PinnedHostBuf, Box<dyn Error>> {
    let meta = idx.get(name)?;
    let mut buf = ctx.alloc_pinned(meta.nbytes)?;
    idx.read_range(name, 0, buf.as_mut_slice())?;
    Ok(buf)
}

fn read_f32_vec(idx: &SafetensorsIndex, name: &str) -> Result<Vec<f32>, Box<dyn Error>> {
    let raw = idx.read_vec(name)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn upload_scaled_f32(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    idx: &SafetensorsIndex,
    name: &str,
    scale: f32,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let mut vals = read_f32_vec(idx, name)?;
    for v in &mut vals {
        *v *= scale;
    }
    let buf = ctx.alloc_device(vals.len() * 4)?;
    unsafe {
        stream.htod_async(buf.ptr(), vals.as_ptr() as *const u8, vals.len() * 4)?;
    }
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn load_dense_linear(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    lin: &LinearKernels,
    idx: &SafetensorsIndex,
    lora: Option<&PeftLoraAdapter>,
    matched_lora: &mut HashSet<String>,
    name: &str,
    n: usize,
    k: usize,
    pack_q4: bool,
    d_stage_bf16: &DeviceBuf,
    d_lora_a: &DeviceBuf,
    d_lora_b: &DeviceBuf,
) -> Result<DenseLinear, Box<dyn Error>> {
    let raw = idx.read_vec(name)?;
    let expected = n * k * 2;
    if raw.len() != expected {
        return Err(format!("{name}: expected {expected} bytes ([{n}, {k}] BF16), got {}", raw.len()).into());
    }
    let use_stage = pack_q4 && k % 64 == 0 && expected <= d_stage_bf16.len();
    let owned_buf: Option<DeviceBuf> = if use_stage {
        unsafe {
            stream.htod_async(d_stage_bf16.ptr(), raw.as_ptr(), expected)?;
        }
        None
    } else {
        let buf = ctx.alloc_device(expected)?;
        unsafe {
            stream.htod_async(buf.ptr(), raw.as_ptr(), expected)?;
        }
        Some(buf)
    };
    let d_w_ptr = owned_buf
        .as_ref()
        .map_or(d_stage_bf16.ptr(), |b| b.ptr());

    if let Some(adapter) = lora {
        if let Some(pair) = adapter.find_for_weight(name) {
            if pair.out_features != n || pair.in_features != k {
                return Err(format!(
                    "LoRA shape mismatch for {name}: adapter=({}, {}), base=({n}, {k})",
                    pair.out_features, pair.in_features
                )
                .into());
            }
            let (a_f32, b_f32) = adapter.read_ab_f32(pair)?;
            let a_bytes = a_f32.len() * 4;
            let b_bytes = b_f32.len() * 4;
            if a_bytes > d_lora_a.len() || b_bytes > d_lora_b.len() {
                let _ = stream.synchronize();
                return Err(format!(
                    "LoRA staging overflow for {name}: A={a_bytes}B (cap {}), B={b_bytes}B (cap {})",
                    d_lora_a.len(),
                    d_lora_b.len()
                )
                .into());
            }
            unsafe {
                stream.htod_async(d_lora_a.ptr(), a_f32.as_ptr() as *const u8, a_bytes)?;
                stream.htod_async(d_lora_b.ptr(), b_f32.as_ptr() as *const u8, b_bytes)?;
            }
            let merge_res = lin.lora_merge_bf16(
                stream,
                d_w_ptr,
                d_lora_a.ptr(),
                d_lora_b.ptr(),
                n,
                k,
                pair.rank,
                pair.scale,
            );
            stream.synchronize()?;
            merge_res?;
            matched_lora.insert(pair.module_key.clone());
        }
    }

    if let Some(buf) = owned_buf {
        stream.synchronize()?;
        Ok(DenseLinear::Bf16 { buf, n, k })
    } else {
        let q4 = lin.pack_bf16_to_q4(ctx, stream, d_stage_bf16.ptr(), n, k)?;
        stream.synchronize()?;
        Ok(DenseLinear::Q4(q4))
    }
}

#[allow(clippy::too_many_arguments)]
fn load_lm_head(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    lin: &LinearKernels,
    idx: &SafetensorsIndex,
    name: &str,
    unpadded_vocab: usize,
    hidden: usize,
    pack_q4: bool,
    d_stage_bf16: &DeviceBuf,
) -> Result<DenseLinear, Box<dyn Error>> {
    let row_bytes = hidden * 2;
    let total_bytes = unpadded_vocab * row_bytes;
    if pack_q4 && hidden % 64 == 0 {
        let qdata = ctx.alloc_device(unpadded_vocab * (hidden / 8) * 4)?;
        let scales = ctx.alloc_device(unpadded_vocab * (hidden / 64) * 4)?;
        let chunk_rows = (d_stage_bf16.len() / row_bytes).max(1);
        let mut host_chunk = vec![0u8; chunk_rows * row_bytes];
        let mut r0 = 0usize;
        while r0 < unpadded_vocab {
            let n_chunk = (unpadded_vocab - r0).min(chunk_rows);
            let slice_bytes = n_chunk * row_bytes;
            idx.read_range(name, r0 * row_bytes, &mut host_chunk[..slice_bytes])?;
            unsafe {
                stream.htod_async(d_stage_bf16.ptr(), host_chunk.as_ptr(), slice_bytes)?;
            }
            lin.pack_bf16_to_q4_into(
                stream,
                d_stage_bf16.ptr(),
                qdata.at(r0 * (hidden / 8) * 4),
                scales.at(r0 * (hidden / 64) * 4),
                n_chunk,
                hidden,
            )?;
            stream.synchronize()?;
            r0 += n_chunk;
        }
        Ok(DenseLinear::Q4(Q4Weight {
            qdata,
            scales,
            n: unpadded_vocab,
            k: hidden,
        }))
    } else {
        let mut raw = vec![0u8; total_bytes];
        idx.read_range(name, 0, &mut raw)?;
        let buf = ctx.alloc_device(total_bytes)?;
        unsafe {
            stream.htod_async(buf.ptr(), raw.as_ptr(), total_bytes)?;
        }
        stream.synchronize()?;
        Ok(DenseLinear::Bf16 {
            buf,
            n: unpadded_vocab,
            k: hidden,
        })
    }
}

fn argmax_logits(logits: &[f32]) -> i32 {
    let (best_id, _) = logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        });
    best_id as i32
}

fn xorshift_f32(rng_state: &mut u64) -> f32 {
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15u64;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let r = ((x.wrapping_mul(0x2545_F491_4F6C_DD1Du64) >> 11) as f64)
        * (1.0 / ((1u64 << 53) as f64));
    r as f32
}

fn build_top_p_dist(logits: &[f32], temperature: f32, top_p: f32) -> Vec<(usize, f32)> {
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, ((v - max_l) * inv_t).exp()))
        .filter(|&(_, p)| p > 1e-9)
        .collect();
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    let inv_sum = 1.0f32 / sum.max(1e-20);
    let mut cum = 0.0f32;
    let mut kept = Vec::with_capacity(probs.len().min(256));
    for (i, p) in probs {
        let pn = p * inv_sum;
        kept.push((i, pn));
        cum += pn;
        if cum >= top_p {
            break;
        }
    }
    let renorm = 1.0f32 / cum.max(1e-20);
    for &mut (_, ref mut pn) in &mut kept {
        *pn *= renorm;
    }
    kept
}

fn lookup_dist(dist: &[(usize, f32)], tok: usize) -> f32 {
    dist.iter()
        .find_map(|&(i, p)| if i == tok { Some(p) } else { None })
        .unwrap_or(0.0)
}

fn sample_dist(dist: &[(usize, f32)], rng_state: &mut u64) -> i32 {
    let target = xorshift_f32(rng_state);
    let mut acc = 0.0f32;
    for &(i, pn) in dist {
        acc += pn;
        if acc >= target {
            return i as i32;
        }
    }
    dist.last().map_or(0, |&(i, _)| i as i32)
}

fn sample_residual(p: &[(usize, f32)], q: &[(usize, f32)], rng_state: &mut u64) -> i32 {
    let mut res = Vec::with_capacity(p.len());
    let mut sum = 0.0f32;
    for &(i, pv) in p {
        let diff = (pv - lookup_dist(q, i)).max(0.0);
        if diff > 0.0 {
            res.push((i, diff));
            sum += diff;
        }
    }
    if sum <= 1e-20 {
        return sample_dist(p, rng_state);
    }
    let inv = 1.0f32 / sum;
    for &mut (_, ref mut d) in &mut res {
        *d *= inv;
    }
    sample_dist(&res, rng_state)
}

fn sample_logits(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> i32 {
    if temperature <= 1e-5 {
        return argmax_logits(logits);
    }
    let dist = build_top_p_dist(logits, temperature, top_p);
    sample_dist(&dist, rng_state)
}
