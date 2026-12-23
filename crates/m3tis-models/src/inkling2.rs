//! Shared Inkling-2-Mini and Inkling-2-Small inference engine.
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
use crate::engine::{
    aggregate_batch_metrics, alloc_wave_with_oom_backoff, branch_max_suffix_steps, pool_stats_delta, BatchEvent,
    BatchSeqResult, BatchSeqSpec, ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine,
    LoadOptions, ModelArch, SharedPrefixBatchRequest, SharedPrefixBatchResult, WaveAllocOutcome,
    MAX_SHARED_PREFIX_BATCH,
};
use crate::glm53::{ForwardOpts, GenerateResult, LoadSummary, SpecDecodeStats};
use crate::inkling2_dspark::{DraftKvSnapshot, Inkling2DSparkConfig, Inkling2DSparkDrafter};
use crate::inkling2_exl3::{Inkling2Exl3Moe, block_cache_tag};
use crate::prefix_disk::{
    fnv1a_u64, max_bytes_from_gib, read_blob, read_f32_vec as read_disk_f32_vec,
    read_tiered_kv_snapshot, read_u16_vec, read_u32_le, read_u64_le, read_u8, write_blob,
    write_f32_slice, write_tiered_kv_snapshot, write_u16_slice, write_u32_le, write_u64_le,
    write_u8, DiskEngineKind, DiskPrefixMeta, DiskPrefixStore, PayloadReader, MAX_DISK_BLOB_BYTES,
};
use crate::vision::{
    detect_vision_spec_from_loaded, encode_images_on_demand, validate_vision_span_keys, validate_vision_spans,
    vision_prefix_keys_compatible, EncodedImage, VisionEmbedSpan, VisionSpanKey, VisionSpec,
};
use crate::weight_cache::{
    compute_weight_fingerprint, is_cache_data_error, weight_cache_data_err, PinnedUploader,
    WeightCacheReader, WeightCacheStore, WeightCacheWriter,
};
use m3tis_cache::scales::{Exl3HostScales, NUM_SCALES};
use m3tis_cache::PoolStats;
use m3tis_cuda::dice::{dice_sample_host_f32, DiceOpsKernels};
use m3tis_cuda::inkling2_dspark::Inkling2DSparkKernels;
use m3tis_cuda::inkling2_ops::Inkling2OpsKernels;
use m3tis_cuda::linear::{LinearKernels, Q4Weight};
use m3tis_cuda::nvfp4_moe::Nvfp4MoeKernels;
use m3tis_cuda::tiered_kv::{ColdKvFormat, TieredKvConfig, TieredKvKernels, TieredKvLayer, TieredKvSnapshot};
use m3tis_cuda::{CuDevicePtr, CudaContext, CudaGraphExec, DeviceBuf, Event, PinnedHostBuf, Stream};
use m3tis_format::image::DecodedImage;
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::lora::PeftLoraAdapter;
use m3tis_format::safetensors::{fast_digest_bytes, SafetensorsIndex};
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
    pub config_digest: u64,
    pub quant_config_digest: u64,
}

impl Inkling2Config {
    pub fn from_ckpt_dir(ckpt_dir: &Path) -> Result<Self, Box<dyn Error>> {
        let cfg_raw = fs::read(ckpt_dir.join("config.json"))?;
        let config_digest = fast_digest_bytes(0xcbf2_9ce4_8422_2325, &cfg_raw);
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

        let model_type = tc.get_str("model_type").or_else(|| root.get_str("model_type"));
        let (core_start, core_end, num_passes, gate_rank) = match tc.get("loop_config") {
            None | Some(JsonVal::Null) if matches!(model_type, Some("inkling2" | "inkling2_text")) => {
                (0, 0, 1, 0)
            }
            None | Some(JsonVal::Null) => (6, 18, 3, 64),
            Some(lc) => (
                lc.get_i64("core_start").unwrap_or(6) as usize,
                lc.get_i64("core_end").unwrap_or(18) as usize,
                lc.get_i64("num_passes").unwrap_or(3) as usize,
                lc.get_i64("gate_rank").unwrap_or(64) as usize,
            ),
        };
        if core_end > num_layers || core_start > core_end {
            return Err("inkling2 loop range is outside the physical layers".into());
        }
        if num_layers == 0 || n_layers_per_block == 0 || num_layers.div_ceil(n_layers_per_block) >= 16 {
            return Err("inkling2 layer/block counts exceed AttnRes capacity".into());
        }
        if tc.get_i64("n_shared_experts").unwrap_or(0) != 0 {
            return Err("inkling2 shared experts are not supported".into());
        }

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
        let mut quant_config_digest = 0u64;
        let qcfg_path = ckpt_dir.join("hf_quant_config.json");
        if qcfg_path.is_file() {
            let qraw = fs::read(&qcfg_path)?;
            quant_config_digest = fast_digest_bytes(0xcbf2_9ce4_8422_2325, &qraw);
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

        if num_experts == 0 || num_experts > 512 {
            return Err(format!(
                "inkling2 config n_routed_experts={num_experts} out of supported range 1..=512"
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
            config_digest,
            quant_config_digest,
        })
    }

    pub fn has_loop(&self) -> bool {
        self.num_passes > 1 && self.core_end > self.core_start
    }

    fn core_layers(&self) -> std::ops::Range<usize> {
        if self.has_loop() { self.core_start..self.core_end } else { 0..0 }
    }

    /// Ordered `(physical_layer, pass_idx)` execution schedule (`48` logical visits for Inkling-2-Mini).
    pub fn visits(&self) -> Vec<(usize, usize)> {
        if !self.has_loop() {
            return (0..self.num_layers).map(|l| (l, 0)).collect();
        }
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

    fn quant_tag(&self) -> &'static str {
        match self {
            ExpertWeights::Nvfp4 { .. } => "nv4",
            ExpertWeights::Mxfp8 { .. } => "mx8",
            ExpertWeights::Nvfp4Pinned { .. } => "nv4p",
            ExpertWeights::Mxfp8Pinned { .. } => "mx8p",
        }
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

enum Inkling2MoeBackend {
    ResidentNvfp4 { moe: Nvfp4MoeKernels, layers: Vec<ExpertWeights> },
    TieredExl3(Box<Inkling2Exl3Moe>),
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
    // AttnRes residual block stack: [completed blocks + current block, max_rows, D] BF16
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
    last_logits: Option<Vec<f32>>,
}

fn write_inkling_snapshot_payload(
    w: &mut dyn std::io::Write,
    snap: &PrefixSnapshot,
) -> std::io::Result<()> {
    let draft_tag: u8 = match snap.draft_kv.as_ref() {
        None => 0,
        Some(PrefixDraftSnapshot::DSpark(_)) => 1,
        Some(PrefixDraftSnapshot::DFlash { .. }) => 2,
    };
    let flags: u8 = u8::from(snap.last_logits.is_some());
    write_u8(w, flags)?;
    write_u8(w, draft_tag)?;
    write_u32_le(w, snap.visit_kv.len() as u32)?;
    for kv in &snap.visit_kv {
        write_tiered_kv_snapshot(w, kv)?;
    }
    for sc in &snap.visit_sconv {
        write_blob(w, sc)?;
    }
    match snap.draft_kv.as_ref() {
        None => {}
        Some(PrefixDraftSnapshot::DSpark(dkv)) => {
            write_u32_le(w, dkv.kv_layers.len() as u32)?;
            for kv in &dkv.kv_layers {
                write_tiered_kv_snapshot(w, kv)?;
            }
            write_blob(w, &dkv.f_rnn)?;
        }
        Some(PrefixDraftSnapshot::DFlash {
            ctx_log,
            ctx_log_start,
        }) => {
            write_u64_le(w, *ctx_log_start as u64)?;
            write_u16_slice(w, ctx_log)?;
        }
    }
    if let Some(ref logits) = snap.last_logits {
        write_f32_slice(w, logits)?;
    }
    Ok(())
}

struct InklingDiskBody {
    visit_kv: Vec<TieredKvSnapshot>,
    visit_sconv: Vec<Vec<u8>>,
    draft_kv: Option<PrefixDraftSnapshot>,
    last_logits: Option<Vec<f32>>,
}

fn read_inkling_snapshot_payload(r: &mut PayloadReader<'_>) -> std::io::Result<InklingDiskBody> {
    let flags = read_u8(r)?;
    let has_logits = (flags & 1) != 0;
    let draft_tag = read_u8(r)?;
    let n_visits = read_u32_le(r)? as usize;
    if n_visits > 256 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid Inkling snapshot visit count {n_visits}"),
        ));
    }
    let mut visit_kv = Vec::with_capacity(n_visits);
    for _ in 0..n_visits {
        visit_kv.push(read_tiered_kv_snapshot(r)?);
    }
    let mut visit_sconv = Vec::with_capacity(n_visits);
    for _ in 0..n_visits {
        visit_sconv.push(read_blob(r, MAX_DISK_BLOB_BYTES)?);
    }
    let draft_kv = match draft_tag {
        0 => None,
        1 => {
            let nl = read_u32_le(r)? as usize;
            if nl > 64 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("invalid DSpark kv_layers count {nl}"),
                ));
            }
            let mut kv_layers = Vec::with_capacity(nl);
            for _ in 0..nl {
                kv_layers.push(read_tiered_kv_snapshot(r)?);
            }
            let f_rnn = read_blob(r, MAX_DISK_BLOB_BYTES)?;
            Some(PrefixDraftSnapshot::DSpark(DraftKvSnapshot {
                kv_layers,
                f_rnn,
            }))
        }
        2 => {
            let ctx_log_start = usize::try_from(read_u64_le(r)?).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "ctx_log_start overflow")
            })?;
            let ctx_log = read_u16_vec(r, MAX_DISK_BLOB_BYTES / 2)?;
            Some(PrefixDraftSnapshot::DFlash {
                ctx_log,
                ctx_log_start,
            })
        }
        other => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unknown Inkling draft snapshot tag {other}"),
            ));
        }
    };
    let last_logits = if has_logits {
        Some(read_disk_f32_vec(r, 1_048_576)?)
    } else {
        None
    };
    Ok(InklingDiskBody {
        visit_kv,
        visit_sconv,
        draft_kv,
        last_logits,
    })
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

    fn reset(&mut self, stream: &Stream) -> m3tis_cuda::Result<()> {
        match self {
            Self::DSpark(dr) => dr.reset(stream)?,
            Self::DFlash(rt) => {
                rt.drafter.reset(0);
                rt.ctx_log.clear();
                rt.ctx_log_start = 0;
            }
        }
        Ok(())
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
    moe_backend: Inkling2MoeBackend,
    ops: Inkling2OpsKernels,
    tkv: TieredKvKernels,
    dice: DiceOpsKernels,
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
    layers: Vec<Inkling2LayerDense>,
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
    live_state_valid: bool,
    cached_tokens: Vec<i32>,
    cached_vision: Vec<VisionSpanKey>,
    live_logits_tokens: Vec<i32>,
    live_logits: Option<Vec<f32>>,
    prefix_slots: usize,
    prefix_cache: Vec<PrefixSnapshot>,
    prefix_disk: Option<DiskPrefixStore>,
    pub load_summary: LoadSummary,
    pub lora_applied: usize,
}

struct Inkling2LayerDense {
    is_local: bool,
    attn_norm: DeviceBuf,
    mlp_norm: DeviceBuf,
    wq: DenseLinear,
    wk: DenseLinear,
    wv: DenseLinear,
    wo: DenseLinear,
    wr: DenseLinear,
    gate_attn: DenseLinear,
    sink_proj: DeviceBuf,
    q_scale: DeviceBuf,
    r_scale: DeviceBuf,
    rel_proj_t: DeviceBuf,
    k_sconv: ShortConvWeight,
    v_sconv: ShortConvWeight,
    attn_sconv: DeviceBuf,
    mlp_sconv: DeviceBuf,
    controllers: Option<LoopControllerWeights>,
    router_w: DeviceBuf,
    router_bias: DeviceBuf,
}

impl Inkling2LayerDense {
    fn vram_bytes(&self) -> usize {
        self.attn_norm.len()
            + self.mlp_norm.len()
            + self.wq.vram_bytes()
            + self.wk.vram_bytes()
            + self.wv.vram_bytes()
            + self.wo.vram_bytes()
            + self.wr.vram_bytes()
            + self.gate_attn.vram_bytes()
            + self.sink_proj.len()
            + self.q_scale.len()
            + self.r_scale.len()
            + self.rel_proj_t.len()
            + self.k_sconv.vram_bytes()
            + self.v_sconv.vram_bytes()
            + self.attn_sconv.len()
            + self.mlp_sconv.len()
            + self.controllers.as_ref().map_or(0, |c| c.vram_bytes())
            + self.router_w.len()
            + self.router_bias.len()
    }
}

struct Inkling2DenseBundle {
    embed_norm: DeviceBuf,
    final_norm: DeviceBuf,
    attn_queries: Vec<DeviceBuf>,
    mlp_queries: Vec<DeviceBuf>,
    output_query: DeviceBuf,
    message_queries: Vec<DeviceBuf>,
    lm_head: DenseLinear,
    layer_dense: Vec<Inkling2LayerDense>,
    dense_vram_bytes: usize,
    raw_after_top_dense: u64,
    layer_dense_hashes: Vec<Vec<u64>>,
    lora_cid: u64,
    lora_applied: usize,
}

fn encode_layer_dense_hashes(layers: &[Vec<u64>]) -> Vec<u8> {
    let total_hashes: usize = layers.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(4 + layers.len() * 4 + total_hashes * 8);
    out.extend_from_slice(&(layers.len() as u32).to_le_bytes());
    for v in layers {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for &h in v {
            out.extend_from_slice(&h.to_le_bytes());
        }
    }
    out
}

fn decode_layer_dense_hashes(
    bytes: &[u8],
    expected_layers: usize,
) -> Result<Vec<Vec<u64>>, Box<dyn Error>> {
    if bytes.len() < 4 {
        return Err(weight_cache_data_err("truncated inkling2 layer_dense_hashes header"));
    }
    let n_layers = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    if n_layers != expected_layers {
        return Err(weight_cache_data_err(format!(
            "inkling2 layer_dense_hashes count mismatch: got {n_layers}, expected {expected_layers}"
        )));
    }
    let mut pos = 4usize;
    let mut out = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        if pos + 4 > bytes.len() {
            return Err(weight_cache_data_err("truncated inkling2 layer hash count"));
        }
        let cnt = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if cnt == 0 {
            return Err(weight_cache_data_err("empty inkling2 layer hash list"));
        }
        let need = cnt
            .checked_mul(8)
            .ok_or_else(|| weight_cache_data_err("inkling2 layer hash count overflow"))?;
        if pos.checked_add(need).is_none_or(|end| end > bytes.len()) {
            return Err(weight_cache_data_err("truncated inkling2 layer hash payload"));
        }
        let mut layer = Vec::with_capacity(cnt);
        for _ in 0..cnt {
            layer.push(u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()));
            pos += 8;
        }
        out.push(layer);
    }
    if pos != bytes.len() {
        return Err(weight_cache_data_err("trailing bytes in inkling2 layer_dense_hashes"));
    }
    Ok(out)
}

fn write_inkling_dense_linear(
    w: &mut WeightCacheWriter<'_>,
    stream: &Stream,
    key: &str,
    lin: &DenseLinear,
) -> Result<(), Box<dyn Error>> {
    match lin {
        DenseLinear::Q4(q) => w.write_q4(stream, key, q),
        DenseLinear::Bf16 { buf, .. } => w.write_raw_buf(stream, key, buf),
    }
}

#[allow(clippy::too_many_arguments)]
fn read_inkling_dense_linear(
    r: &mut WeightCacheReader,
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    key: &str,
    n: usize,
    k: usize,
    expect_q4: bool,
) -> Result<DenseLinear, Box<dyn Error>> {
    if expect_q4 {
        Ok(DenseLinear::Q4(r.read_q4(ctx, stream, key, n, k)?))
    } else {
        let buf = r.read_raw_buf(ctx, stream, key, Some(n * k * 2))?;
        Ok(DenseLinear::Bf16 { buf, n, k })
    }
}

fn save_inkling_dense_to_cache(
    w: &mut WeightCacheWriter<'_>,
    stream: &Stream,
    b: &Inkling2DenseBundle,
) -> Result<(), Box<dyn Error>> {
    w.write_raw_buf(stream, "embed_norm", &b.embed_norm)?;
    w.write_raw_buf(stream, "final_norm", &b.final_norm)?;
    for (i, q) in b.attn_queries.iter().enumerate() {
        w.write_raw_buf(stream, &format!("attn_q.{i}"), q)?;
    }
    for (i, q) in b.mlp_queries.iter().enumerate() {
        w.write_raw_buf(stream, &format!("mlp_q.{i}"), q)?;
    }
    w.write_raw_buf(stream, "output_query", &b.output_query)?;
    for (i, q) in b.message_queries.iter().enumerate() {
        w.write_raw_buf(stream, &format!("msg_q.{i}"), q)?;
    }
    write_inkling_dense_linear(w, stream, "lm_head", &b.lm_head)?;
    for (l, ld) in b.layer_dense.iter().enumerate() {
        let lp = format!("l{l}");
        w.write_raw_buf(stream, &format!("{lp}.attn_norm"), &ld.attn_norm)?;
        w.write_raw_buf(stream, &format!("{lp}.mlp_norm"), &ld.mlp_norm)?;
        write_inkling_dense_linear(w, stream, &format!("{lp}.wq"), &ld.wq)?;
        write_inkling_dense_linear(w, stream, &format!("{lp}.wk"), &ld.wk)?;
        write_inkling_dense_linear(w, stream, &format!("{lp}.wv"), &ld.wv)?;
        write_inkling_dense_linear(w, stream, &format!("{lp}.wo"), &ld.wo)?;
        write_inkling_dense_linear(w, stream, &format!("{lp}.wr"), &ld.wr)?;
        write_inkling_dense_linear(w, stream, &format!("{lp}.gate_attn"), &ld.gate_attn)?;
        w.write_raw_buf(stream, &format!("{lp}.sink_proj"), &ld.sink_proj)?;
        w.write_raw_buf(stream, &format!("{lp}.q_scale"), &ld.q_scale)?;
        w.write_raw_buf(stream, &format!("{lp}.r_scale"), &ld.r_scale)?;
        w.write_raw_buf(stream, &format!("{lp}.rel_proj_t"), &ld.rel_proj_t)?;
        match &ld.k_sconv {
            ShortConvWeight::Static { w: bw } => w.write_raw_buf(stream, &format!("{lp}.k_sconv.w"), bw)?,
            ShortConvWeight::Dynamic { static_w, weight_proj } => {
                w.write_raw_buf(stream, &format!("{lp}.k_sconv.sw"), static_w)?;
                w.write_raw_buf(stream, &format!("{lp}.k_sconv.wp"), weight_proj)?;
            }
        }
        match &ld.v_sconv {
            ShortConvWeight::Static { w: bw } => w.write_raw_buf(stream, &format!("{lp}.v_sconv.w"), bw)?,
            ShortConvWeight::Dynamic { static_w, weight_proj } => {
                w.write_raw_buf(stream, &format!("{lp}.v_sconv.sw"), static_w)?;
                w.write_raw_buf(stream, &format!("{lp}.v_sconv.wp"), weight_proj)?;
            }
        }
        w.write_raw_buf(stream, &format!("{lp}.attn_sconv"), &ld.attn_sconv)?;
        w.write_raw_buf(stream, &format!("{lp}.mlp_sconv"), &ld.mlp_sconv)?;
        if let Some(ref c) = ld.controllers {
            for s in 0..4 {
                w.write_raw_buf(stream, &format!("{lp}.ctrl.{s}.down"), &c.down[s])?;
                w.write_raw_buf(stream, &format!("{lp}.ctrl.{s}.gf"), &c.gain_forget[s])?;
            }
        }
        w.write_raw_buf(stream, &format!("{lp}.router_w"), &ld.router_w)?;
        w.write_raw_buf(stream, &format!("{lp}.router_bias"), &ld.router_bias)?;
    }
    let hash_blob = encode_layer_dense_hashes(&b.layer_dense_hashes);
    w.write_host_bytes("layer_dense_hashes", &hash_blob)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn try_load_inkling_dense_from_cache(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    idx: &SafetensorsIndex,
    cfg: &Inkling2Config,
    opts: &LoadOptions,
    max_stage_bytes: usize,
    r: &mut WeightCacheReader,
) -> Result<Inkling2DenseBundle, Box<dyn Error>> {
    let hdr = r.header();
    let d = cfg.hidden;
    let q_dim = cfg.nh_q * cfg.head_dim;
    let kv_dim = cfg.nh_kv * cfg.head_dim;
    let r_dim = cfg.nh_q * cfg.d_rel;
    let n_core = cfg.core_layers().len();

    let embed_norm = r.read_raw_buf(ctx, stream, "embed_norm", Some(d * 2))?;
    let final_norm = r.read_raw_buf(ctx, stream, "final_norm", Some(d * 2))?;
    let mut dense_vram_bytes = embed_norm.len() + final_norm.len();

    let mut attn_queries = Vec::with_capacity(cfg.num_layers - 1);
    for i in 0..(cfg.num_layers - 1) {
        let exp_b = idx.get(&format!("model.llm.attn_res.attn_queries.{i}"))?.nbytes;
        let q = r.read_raw_buf(ctx, stream, &format!("attn_q.{i}"), Some(exp_b))?;
        dense_vram_bytes += q.len();
        attn_queries.push(q);
    }
    let mut mlp_queries = Vec::with_capacity(cfg.num_layers);
    for i in 0..cfg.num_layers {
        let exp_b = idx.get(&format!("model.llm.attn_res.mlp_queries.{i}"))?.nbytes;
        let q = r.read_raw_buf(ctx, stream, &format!("mlp_q.{i}"), Some(exp_b))?;
        dense_vram_bytes += q.len();
        mlp_queries.push(q);
    }
    let out_q_b = idx.get("model.llm.attn_res.output_query")?.nbytes;
    let output_query = r.read_raw_buf(ctx, stream, "output_query", Some(out_q_b))?;
    dense_vram_bytes += output_query.len();

    let mut message_queries = Vec::with_capacity(n_core);
    for i in 0..n_core {
        let q = r.read_raw_buf(ctx, stream, &format!("msg_q.{i}"), Some(4 * d * 4))?;
        dense_vram_bytes += q.len();
        message_queries.push(q);
    }

    let lm_head = read_inkling_dense_linear(
        r,
        ctx,
        stream,
        "lm_head",
        cfg.unpadded_vocab_size,
        d,
        opts.pack_head_q4 && d % 64 == 0,
    )?;
    dense_vram_bytes += lm_head.vram_bytes();

    let lin_expect_q4 = |n: usize, k: usize| -> bool {
        opts.pack_dense_q4 && k % 64 == 0 && n * k * 2 <= max_stage_bytes
    };

    let mut layer_dense = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let is_local = cfg.is_local[l];
        let lp = format!("l{l}");
        let attn_norm_bytes = if is_local { d * 2 } else { 3 * d * 2 };
        let attn_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.attn_norm"), Some(attn_norm_bytes))?;
        let mlp_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.mlp_norm"), Some(d * 2))?;
        let wq = read_inkling_dense_linear(r, ctx, stream, &format!("{lp}.wq"), q_dim, d, lin_expect_q4(q_dim, d))?;
        let wk = read_inkling_dense_linear(r, ctx, stream, &format!("{lp}.wk"), kv_dim, d, lin_expect_q4(kv_dim, d))?;
        let wv = read_inkling_dense_linear(r, ctx, stream, &format!("{lp}.wv"), kv_dim, d, lin_expect_q4(kv_dim, d))?;
        let wo = read_inkling_dense_linear(r, ctx, stream, &format!("{lp}.wo"), d, q_dim, lin_expect_q4(d, q_dim))?;
        let wr = read_inkling_dense_linear(r, ctx, stream, &format!("{lp}.wr"), r_dim, d, lin_expect_q4(r_dim, d))?;
        let gate_attn = read_inkling_dense_linear(
            r,
            ctx,
            stream,
            &format!("{lp}.gate_attn"),
            q_dim,
            d,
            lin_expect_q4(q_dim, d),
        )?;
        let sink_proj = r.read_raw_buf(ctx, stream, &format!("{lp}.sink_proj"), Some(cfg.nh_q * d * 2))?;
        let q_scale = r.read_raw_buf(ctx, stream, &format!("{lp}.q_scale"), Some(q_dim * 2))?;
        let r_scale = r.read_raw_buf(ctx, stream, &format!("{lp}.r_scale"), Some(r_dim * 2))?;
        let rel_proj_t = r.read_raw_buf(
            ctx,
            stream,
            &format!("{lp}.rel_proj_t"),
            Some(cfg.rel_extent * cfg.d_rel * 2),
        )?;
        let (k_sconv, v_sconv) = if is_local {
            (
                ShortConvWeight::Static {
                    w: r.read_raw_buf(ctx, stream, &format!("{lp}.k_sconv.w"), Some(kv_dim * cfg.sconv_k * 2))?,
                },
                ShortConvWeight::Static {
                    w: r.read_raw_buf(ctx, stream, &format!("{lp}.v_sconv.w"), Some(kv_dim * cfg.sconv_k * 2))?,
                },
            )
        } else {
            let sw_b = cfg.sconv_k * kv_dim * 2;
            let wp_b = cfg.nh_kv * cfg.sconv_k * d * 2;
            (
                ShortConvWeight::Dynamic {
                    static_w: r.read_raw_buf(ctx, stream, &format!("{lp}.k_sconv.sw"), Some(sw_b))?,
                    weight_proj: r.read_raw_buf(ctx, stream, &format!("{lp}.k_sconv.wp"), Some(wp_b))?,
                },
                ShortConvWeight::Dynamic {
                    static_w: r.read_raw_buf(ctx, stream, &format!("{lp}.v_sconv.sw"), Some(sw_b))?,
                    weight_proj: r.read_raw_buf(ctx, stream, &format!("{lp}.v_sconv.wp"), Some(wp_b))?,
                },
            )
        };
        let attn_sconv = r.read_raw_buf(ctx, stream, &format!("{lp}.attn_sconv"), Some(d * cfg.sconv_k * 2))?;
        let mlp_sconv = r.read_raw_buf(ctx, stream, &format!("{lp}.mlp_sconv"), Some(d * cfg.sconv_k * 2))?;
        let controllers = if cfg.core_layers().contains(&l) {
            let ctrl_b = cfg.gate_rank * 2 * d * 2;
            let mut down_v = Vec::with_capacity(4);
            let mut gf_v = Vec::with_capacity(4);
            for s in 0..4 {
                down_v.push(r.read_raw_buf(ctx, stream, &format!("{lp}.ctrl.{s}.down"), Some(ctrl_b))?);
                gf_v.push(r.read_raw_buf(ctx, stream, &format!("{lp}.ctrl.{s}.gf"), Some(ctrl_b))?);
            }
            Some(LoopControllerWeights {
                down: down_v.try_into().ok().unwrap(),
                gain_forget: gf_v.try_into().ok().unwrap(),
            })
        } else {
            None
        };
        let router_w = r.read_raw_buf(ctx, stream, &format!("{lp}.router_w"), Some(cfg.num_experts * d * 2))?;
        let router_bias = r.read_raw_buf(ctx, stream, &format!("{lp}.router_bias"), Some(cfg.num_experts * 4))?;
        let ld = Inkling2LayerDense {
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
        };
        dense_vram_bytes += ld.vram_bytes();
        layer_dense.push(ld);
    }

    let hash_blob = r.read_host_bytes("layer_dense_hashes", 1024 * 1024)?;
    let layer_dense_hashes = decode_layer_dense_hashes(&hash_blob, cfg.num_layers)?;

    Ok(Inkling2DenseBundle {
        embed_norm,
        final_norm,
        attn_queries,
        mlp_queries,
        output_query,
        message_queries,
        lm_head,
        layer_dense,
        dense_vram_bytes,
        raw_after_top_dense: hdr.source_content_digest,
        layer_dense_hashes,
        lora_cid: hdr.lora_content_digest,
        lora_applied: hdr.flags as usize,
    })
}

impl Inkling2LoopEngine {
    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        opts: &LoadOptions,
    ) -> Result<Self, Box<dyn Error>> {
        Self::load_with_pack(ctx, ckpt_dir, Path::new(""), opts)
    }

    pub fn load_with_pack(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
    ) -> Result<Self, Box<dyn Error>> {
        opts.reject_weight_patch()?;
        let t0 = Instant::now();
        let cfg = Inkling2Config::from_ckpt_dir(ckpt_dir)?;
        let stream = ctx.stream()?;
        let lin = LinearKernels::load(ctx)?;
        let ops = Inkling2OpsKernels::load(ctx)?;
        let tkv = TieredKvKernels::load(ctx)?;
        let dice = DiceOpsKernels::load(ctx)?;
        // Enforce `hot_window >= rel_extent (1024)` so cold/sink tokens never require RelSink bias!
        let tiered_kv = opts.tiered_kv.with_min_hot_window(cfg.rel_extent);

        let mut idx = SafetensorsIndex::open_dir(ckpt_dir)?;
        let vision_spec = detect_vision_spec_from_loaded(ckpt_dir, &fs::read(ckpt_dir.join("config.json"))?, &idx)?;
        let expert_prefix = "model.llm.layers.0.mlp.experts.0.gate_proj";
        let tiered_exl3 = !cfg.has_loop() || idx.tensors.contains_key(&format!("{expert_prefix}.suh"))
            || idx.tensors.contains_key(&format!("{expert_prefix}.trellis"));
        let pack_path = if pack_path.as_os_str().is_empty() {
            ckpt_dir.join("experts.m3tis")
        } else {
            pack_path.to_path_buf()
        };
        let (pack, block_map) = if tiered_exl3 {
            let pack = m3tis_format::PackCatalog::open(&pack_path)
                .map_err(|e| format!("cannot open Inkling-2 expert pack {} ({e})", pack_path.display()))?;
            let blocks = crate::inkling2_exl3::validate_pack(ckpt_dir, &idx, &pack_path, &pack, &cfg)?;
            (Some(pack), blocks)
        } else {
            (None, None)
        };
        let routed_inter = block_map.as_ref().map_or(cfg.inter, |m| m.kept_inter);
        let block_tag = block_cache_tag(block_map.as_ref());
        let arch_tag = if cfg.has_loop() { "inkling2_loop" } else { "inkling2" };

        if opts.prefix_cache_dir.is_some() || opts.weight_cache_dir.is_some() {
            idx.enable_content_digest();
        }

        let lora = match opts.lora_dir.as_deref() {
            Some(dir) => {
                let mut a = PeftLoraAdapter::open(dir)?;
                if opts.prefix_cache_dir.is_some() || opts.weight_cache_dir.is_some() {
                    a.enable_content_digest();
                }
                Some(a)
            }
            None => None,
        };

        // 1. Host-resident embeddings (`0 VRAM`, single allocation directly via O_DIRECT!)
        // Includes all open expert shard identities, including the source of the EXL3 scale slabs.
        let st_meta_pre_embed = if opts.weight_cache_dir.is_some() {
            idx.shards_meta_digest().ok()
        } else {
            None
        };
        let emb_loc = idx.get("model.llm.embed.weight")?;
        if emb_loc.nbytes % 2 != 0 {
            return Err("model.llm.embed.weight byte length is not even".into());
        }
        let mut embed_host = vec![0u16; emb_loc.nbytes / 2];
        if cfg!(target_endian = "little") {
            let dst = unsafe {
                std::slice::from_raw_parts_mut(embed_host.as_mut_ptr() as *mut u8, emb_loc.nbytes)
            };
            idx.read_into("model.llm.embed.weight", dst)?;
        } else {
            let embed_bytes = idx.read_vec("model.llm.embed.weight")?;
            for (dst, c) in embed_host.iter_mut().zip(embed_bytes.chunks_exact(2)) {
                *dst = u16::from_le_bytes([c[0], c[1]]);
            }
        }
        let raw_after_embed = idx.raw_read_digest();

        // Optional persistent M3TISWGT v1 pre-packed NVMe dense weight cache (skips LoRA fusion + Q4 packing!)
        let stage_rows = 4096.max(cfg.nh_q * cfg.head_dim);
        let max_stage_bytes = cfg.unpadded_vocab_size.min(stage_rows) * cfg.hidden * 2;
        let mut wgt_source_meta: Option<(u64, u64)> = None;
        let wgt_store: Option<WeightCacheStore> = if let Some(ref wdir) = opts.weight_cache_dir {
            let fp_res: std::io::Result<(u64, u64, u64)> = (|| {
                let st_meta = idx.shards_meta_digest()?;
                if st_meta_pre_embed != Some(st_meta) {
                    return Err(std::io::Error::other(
                        "checkpoint shards changed during embedding load",
                    ));
                }
                let lora_meta = match &lora {
                    Some(ad) => ad.meta_digest()?,
                    None => 0u64,
                };
                let scale_tag = format!("exl3-scales{block_tag}");
                let fp_fields: &[&[u8]] = &[
                    arch_tag.as_bytes(),
                    &cfg.config_digest.to_le_bytes(),
                    &cfg.quant_config_digest.to_le_bytes(),
                    &st_meta.to_le_bytes(),
                    &raw_after_embed.to_le_bytes(),
                    &lora_meta.to_le_bytes(),
                    &[opts.pack_dense_q4 as u8, opts.pack_head_q4 as u8],
                    scale_tag.as_bytes(),
                ];
                let fp = compute_weight_fingerprint(if tiered_exl3 {
                    fp_fields
                } else {
                    &fp_fields[..fp_fields.len() - 1]
                });
                Ok((fp, st_meta, lora_meta))
            })();
            match fp_res {
                Ok((fp, st_meta, lora_meta)) => {
                    wgt_source_meta = Some((st_meta, lora_meta));
                    match WeightCacheStore::open(wdir, arch_tag, fp, opts.weight_cache_max_gib) {
                        Ok(store) => store,
                        Err(e) => {
                            eprintln!("[weight-cache] warning: could not open {}: {e}", wdir.display());
                            None
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[weight-cache] warning: inkling2 fingerprint failed ({e}); disabling weight cache");
                    None
                }
            }
        } else {
            None
        };

        let mut exl3_scales = if tiered_exl3 {
            Some(Exl3HostScales::alloc(ctx, cfg.num_layers * cfg.num_experts, cfg.hidden, routed_inter)?)
        } else {
            None
        };

        // 2. Phase A: Load ALL dense weights (top-level + 24 layers' attention/norms/sconv/controllers/routers)
        let cached_dense = if let Some(ref store) = wgt_store {
            let t_wc = Instant::now();
            match store.open_reader(ctx) {
                Ok(Some(mut reader)) => {
                    let flen = reader.file_len();
                    let (rdev, rino) = reader.file_identity();
                    let load_res = try_load_inkling_dense_from_cache(ctx, &stream, &idx, &cfg, opts, max_stage_bytes, &mut reader)
                        .and_then(|res| {
                            if let Some(scales) = &mut exl3_scales {
                                for sc in 0..NUM_SCALES {
                                    reader.read_host_bytes_into(&format!("scales.ram.{sc}"), scales.ram_slice_mut(sc))?;
                                }
                            }
                            reader.finish_verify(&stream)?;
                            Ok(res)
                        });
                    match load_res {
                        Ok(bundle) => {
                            eprintln!(
                                "[weight-cache] HIT {} ({:.1} MiB in {:.2}s)",
                                store.filename(),
                                flen as f64 / (1024.0 * 1024.0),
                                t_wc.elapsed().as_secs_f64(),
                            );
                            Some(bundle)
                        }
                        Err(e) => {
                            if is_cache_data_error(e.as_ref()) {
                                eprintln!(
                                    "[weight-cache] invalid entry {} ({e}); rebuilding from safetensors",
                                    store.filename()
                                );
                                store.invalidate_if_same(rdev, rino);
                            } else {
                                eprintln!(
                                    "[weight-cache] warm load aborted by runtime error ({e}); falling back without deleting cache"
                                );
                            }
                            drop(reader);
                            idx.set_raw_read_digest(raw_after_embed);
                            None
                        }
                    }
                }
                Ok(None) => None,
                Err(e) => {
                    eprintln!("[weight-cache] warning: read open failed ({e}); using cold load");
                    None
                }
            }
        } else {
            None
        };

        let bundle = if let Some(hit) = cached_dense {
            hit
        } else {
            if let Some(ref a) = lora {
                println!(
                    "[inkling2] loading PEFT LoRA {} ({} modules, r={}, alpha={}) for zero-overhead GPU fusion",
                    a.dir.display(),
                    a.len(),
                    a.default_rank,
                    a.default_alpha
                );
            }
            let mut matched_lora: HashSet<String> = HashSet::new();
            let d_stage_bf16 = ctx.alloc_device(max_stage_bytes)?;
            let (max_lora_a_elems, max_lora_b_elems) = lora
                .as_ref()
                .map_or((1, 1), |a| {
                    let (ma, mb) = a.max_ab_elems();
                    (ma.max(1), mb.max(1))
                });
            let d_lora_a = ctx.alloc_device(max_lora_a_elems * 4)?;
            let d_lora_b = ctx.alloc_device(max_lora_b_elems * 4)?;
            let rel_tmp = ctx.alloc_device(cfg.d_rel * cfg.rel_extent * 2)?;

            let mut dense_vram_bytes = 0usize;
            let embed_norm = upload_raw(ctx, &stream, &idx, "model.llm.embed_norm.weight")?;
            let final_norm = upload_raw(ctx, &stream, &idx, "model.llm.norm.weight")?;
            dense_vram_bytes += embed_norm.len() + final_norm.len();

            // AttnRes queries (pre-scaled by 1 / sqrt(D) in F32)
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
            let n_core = cfg.core_layers().len();
            let mut message_queries = Vec::with_capacity(n_core);
            if cfg.has_loop() {
                let raw_q = read_f32_vec(&idx, "model.llm.middle_cycle_cross_pass_queries")?;
                let raw_kv = read_f32_vec(&idx, "model.llm.middle_cycle_cross_pass_kv_queries")?;
                for lc in 0..n_core {
                    let mut stacked = vec![0.0f32; 4 * cfg.hidden];
                    let q_off = lc * 2 * cfg.hidden;
                    for d in 0..cfg.hidden {
                        stacked[d] = raw_q[q_off + d] * q_scale_factor; // attn
                        stacked[cfg.hidden + d] = raw_kv[q_off + d] * q_scale_factor; // k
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
            }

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
            let raw_after_top_dense = idx.raw_read_digest();

            let q_dim = cfg.nh_q * cfg.head_dim;
            let kv_dim = cfg.nh_kv * cfg.head_dim;
            let r_dim = cfg.nh_q * cfg.d_rel;
            let mut layer_dense = Vec::with_capacity(cfg.num_layers);
            let mut layer_dense_hashes = Vec::with_capacity(cfg.num_layers);
            for l in 0..cfg.num_layers {
                idx.begin_read_hash_log();
                let is_local = cfg.is_local[l];
                let pfx = format!("model.llm.layers.{l}");

                let attn_norm = if is_local {
                    upload_raw(ctx, &stream, &idx, &format!("{pfx}.attn_norm.weight"))?
                } else {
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

                let controllers = if cfg.core_layers().contains(&l) {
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

                let ld = Inkling2LayerDense {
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
                };
                dense_vram_bytes += ld.vram_bytes();
                layer_dense.push(ld);
                layer_dense_hashes.push(idx.take_read_hash_log());
            }
            stream.synchronize()?;

            // Fail loud if ANY LoRA tensor did not match a loaded weight!
            let lora_applied = matched_lora.len();
            let lora_cid = if let Some(ref adapter) = lora {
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
                adapter.content_digest()
            } else {
                0u64
            };

            drop(d_stage_bf16);
            drop(d_lora_a);
            drop(d_lora_b);
            drop(rel_tmp);

            let bundle = Inkling2DenseBundle {
                embed_norm,
                final_norm,
                attn_queries,
                mlp_queries,
                output_query,
                message_queries,
                lm_head,
                layer_dense,
                dense_vram_bytes,
                raw_after_top_dense,
                layer_dense_hashes,
                lora_cid,
                lora_applied,
            };

            // Keep the checkpoint digest identical across a cache miss and hit. The expert
            // shard identities are included separately in the weight and prefix fingerprints.
            if let Some(scales) = &mut exl3_scales {
                let digest = idx.raw_read_digest();
                let mut scratch = vec![0; block_map.as_ref().map_or(0, |m| m.orig_inter * 2)];
                for layer in 0..cfg.num_layers {
                    for expert in 0..cfg.num_experts {
                        let key = layer * cfg.num_experts + expert;
                        if let Some(map) = &block_map {
                            scales.load_expert_masked(
                                &idx, "model.llm.", layer, expert, key, map, &mut scratch,
                            )?;
                        } else {
                            scales.load_expert_from_safetensors(
                                &idx, "model.llm.", layer, expert, key,
                            )?;
                        }
                    }
                }
                idx.set_raw_read_digest(digest);
            }

            if let Some(ref store) = wgt_store {
                let cur_st_meta = idx.shards_meta_digest().ok();
                let cur_lora_meta = match &lora {
                    Some(ad) => ad.meta_digest().ok(),
                    None => Some(0u64),
                };
                let meta_unchanged = match (wgt_source_meta, cur_st_meta, cur_lora_meta) {
                    (Some((es, el)), Some(cs), Some(cl)) => es == cs && el == cl,
                    _ => false,
                };
                if !meta_unchanged {
                    eprintln!(
                        "[weight-cache] warning: checkpoint shards changed during cold load; skipping save of {}",
                        store.filename()
                    );
                } else {
                    let t_save = Instant::now();
                    match store.begin_writer(ctx).and_then(|mut w| {
                        save_inkling_dense_to_cache(&mut w, &stream, &bundle)
                            .and_then(|()| {
                                if let Some(scales) = &exl3_scales {
                                    for sc in 0..NUM_SCALES {
                                        w.write_host_bytes(&format!("scales.ram.{sc}"), scales.ram_slice(sc))?;
                                    }
                                }
                                w.finish(raw_after_top_dense, lora_cid, lora_applied as u32)
                            })
                            .map_err(|e| std::io::Error::other(e.to_string()))
                    }) {
                        Ok((true, bytes)) => {
                            eprintln!(
                                "[weight-cache] saved {} ({:.1} MiB in {:.2}s)",
                                store.filename(),
                                bytes as f64 / (1024.0 * 1024.0),
                                t_save.elapsed().as_secs_f64(),
                            );
                        }
                        Ok((false, bytes)) => {
                            eprintln!(
                                "[weight-cache] skipped saving {} ({:.1} MiB exceeds {:.1} GiB cap)",
                                store.filename(),
                                bytes as f64 / (1024.0 * 1024.0),
                                opts.weight_cache_max_gib,
                            );
                        }
                        Err(e) => {
                            eprintln!("[weight-cache] warning: failed saving {}: {e}", store.filename());
                        }
                    }
                }
            }
            bundle
        };

        let Inkling2DenseBundle {
            embed_norm,
            final_norm,
            attn_queries,
            mlp_queries,
            output_query,
            message_queries,
            lm_head,
            layer_dense,
            dense_vram_bytes,
            raw_after_top_dense,
            layer_dense_hashes,
            lora_cid,
            lora_applied,
        } = bundle;

        let native_moe = if tiered_exl3 {
            None
        } else {
            Some(Self::load_native_experts(
                ctx, &stream, &idx, &cfg, opts, tiered_kv, raw_after_top_dense, &layer_dense_hashes,
            )?)
        };

        if tiered_exl3 {
            idx.set_raw_read_digest(raw_after_top_dense);
            for hashes in &layer_dense_hashes {
                idx.replay_read_hashes(hashes);
            }
        }

        // 5. Detect optional drafter (DFlash2 standalone OR native `mtp.safetensors` DSpark) & size KV caches!
        let drafter_dir = (!opts.disable_drafter).then_some(opts.drafter_dir.as_deref()).flatten();
        let dflash_dir = drafter_dir.filter(|d| is_dflash_dir(d));
        let mtp_dir = if dflash_dir.is_none() {
            drafter_dir.or_else(|| (tiered_exl3 && !opts.disable_drafter).then_some(ckpt_dir))
                .filter(|d| d.join("mtp.safetensors").is_file())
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
        let draft_global_layers = mtp_cfg.as_ref().map_or(0, |cfg| {
            cfg.is_local.iter().filter(|&&local| !local).count()
        });
        let pack_dspark_q4 = opts.pack_drafter_q4;

        let visits = cfg.visits();
        let first_global_visit = visits
            .iter()
            .position(|&(l, _)| !cfg.is_local[l] || cfg.sliding_window == 0);
        let max_rows = opts.max_chunk_rows.clamp(64, 512);
        let (free_before_kv, _) = ctx.mem_info()?;
        let n_global_visits = visits.iter().filter(|&&(l, _)| !cfg.is_local[l]).count();
        let n_local_visits = visits.len() - n_global_visits;
        let (swa_kv_cap, n_full_visits, n_swa_visits) =
            inkling2_shared_kv_plan(max_rows, cfg.sliding_window, n_global_visits, n_local_visits);
        let kv_dim = cfg.nh_kv * cfg.head_dim;
        let swa_bytes_total = n_swa_visits * 2 * swa_kv_cap * kv_dim * 2;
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
            let weights_est = match (tiered_exl3, pack_dspark_q4) {
                (true, true) => 930,
                (true, false) => 3500,
                (false, true) => 210,
                (false, false) => 580,
            };
            let head_est = if opts.pack_head_q4 { 32usize } else { 105usize };
            (weights_est + head_est + 60) * 1024 * 1024
        } else {
            0
        };
        // Reserve activation scratch + optional drafter fixed footprint + safety headroom
        let expert_reserve = if tiered_exl3 {
            let expert_gib = opts.vram_gib.filter(|gib| *gib > 0.0).unwrap_or(4.0);
            ((expert_gib + opts.vram_headroom_gib.max(1.2)) * (1u64 << 30) as f64) as usize
        } else {
            0
        };
        let scratch_and_headroom = 220usize * 1024 * 1024
            + swa_bytes_total + sconv_bytes_total + drafter_fixed_reserve + expert_reserve;
        let n_global_all = n_full_visits + draft_global_layers;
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
                opts.weight_cache_dir.as_deref(),
                opts.weight_cache_max_gib,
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
            if dcfg.hidden != cfg.hidden || dcfg.target_layer_ids.iter().any(|&id| id > visits.len()) {
                return Err("Inkling-2 DSpark hidden size or target layers do not match the backbone".into());
            }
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
                pack_dspark_q4,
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
        let weights_cid = idx.content_digest();
        let shards_meta_cid = idx.shards_meta_digest();
        idx.release_page_cache();

        let mut state_vram_bytes = 0usize;
        let mut caches = Vec::with_capacity(visits.len());
        let mut sconv_hists = Vec::with_capacity(if drafter.is_some() { visits.len() } else { 0 });
        for &(l, _) in &visits {
            let kv = if cfg.is_local[l] && cfg.sliding_window > 0 {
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
        let loop_alloc = |bytes| ctx.alloc_device(if cfg.has_loop() { bytes } else { 4 });
        let native_alloc = |bytes| ctx.alloc_device(if tiered_exl3 { 4 } else { bytes });
        let scratch = Scratch {
            max_rows,
            // Loop passes restore the prelude at each restart. The physical schedule
            // bounds the number of simultaneously live completed blocks in both variants.
            stack: ctx.alloc_device((1 + cfg.num_layers.div_ceil(cfg.n_layers_per_block)) * max_rows * d * 2)?,
            prelude_partial: loop_alloc(max_rows * d * 2)?,
            bank: loop_alloc(2 * max_rows * d * 2)?,
            dest_f32: loop_alloc(3 * max_rows * d * 4)?,
            msg_f32: loop_alloc(4 * max_rows * d * 4)?,
            pair_bf16: loop_alloc(3 * max_rows * 2 * d * 2)?,
            ctrl_h_bf16: loop_alloc(max_rows * cfg.gate_rank * 2)?,
            ctrl_gf_f32: loop_alloc(3 * max_rows * 2 * d * 4)?,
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
            expert_ids: native_alloc(max_rows * cfg.top_k * 4)?,
            route_w: native_alloc(max_rows * cfg.top_k * 4)?,
            moe_mid: native_alloc(max_rows * cfg.top_k * cfg.inter * 2)?,
            moe_unique_experts: native_alloc(cfg.num_experts * 4)?,
            moe_expert_offsets: native_alloc((cfg.num_experts + 1) * 4)?,
            moe_num_active: native_alloc(4)?,
            exp_w_bf16: native_alloc(2 * cfg.inter * d * 2)?,
            stage_exp_w: native_alloc(2 * cfg.inter * d)?,
            stage_exp_s: native_alloc(2 * cfg.inter * (d / 16))?,
            sorted_x: native_alloc(max_rows * cfg.top_k * d * 2)?,
            sorted_gu: native_alloc(max_rows * cfg.top_k * 2 * cfg.inter * 2)?,
            sorted_y: native_alloc(max_rows * cfg.top_k * d * 2)?,
            sorted_src_rows: native_alloc(max_rows * cfg.top_k * 4)?,
            sorted_gammas: native_alloc(max_rows * cfg.top_k * 4)?,
            tok_slot_pos: native_alloc(max_rows * cfg.top_k * 4)?,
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
        let mut load_summary = LoadSummary {
            dense_vram_mib: dense_vram_bytes as f64 / (1024.0 * 1024.0),
            drafter_vram_mib,
            state_vram_mib: state_vram_bytes as f64 / (1024.0 * 1024.0),
            ..LoadSummary::default()
        };
        let moe_backend = if let Some((scales, pack)) = exl3_scales.zip(pack) {
            let mut moe = Inkling2Exl3Moe::open(
                ctx, &stream, &pack_path, &pack, &cfg, opts, max_rows, scales, block_map.as_ref(),
            )?;
            let (prewarm_vram, prewarm_ram, prewarm_secs) = moe.prewarm(&stream, opts)?;
            let (vh, vc) = moe.pool.vram_hot_cold_slots();
            let (rh, rc) = moe.pool.ram_hot_cold_slots();
            load_summary.vram_slots = vh + vc;
            load_summary.vram_hot_slots = vh;
            load_summary.vram_cold_slots = vc;
            load_summary.ram_slots = rh + rc;
            load_summary.ram_hot_slots = rh;
            load_summary.ram_cold_slots = rc;
            load_summary.direct_io = moe.pool.is_direct();
            load_summary.fixed_io = moe.pool.is_registered_bufs();
            load_summary.expert_vram_mib = moe.expert_vram_bytes() as f64 / (1024.0 * 1024.0);
            load_summary.prewarm_loaded = prewarm_vram;
            load_summary.prewarm_ram_loaded = prewarm_ram;
            load_summary.prewarm_secs = prewarm_secs;
            moe.reset_stats();
            Inkling2MoeBackend::TieredExl3(Box::new(moe))
        } else {
            let backend = native_moe.expect("native experts loaded");
            let Inkling2MoeBackend::ResidentNvfp4 { layers, .. } = &backend else { unreachable!() };
            let pinned = layers.iter().filter(|l| l.is_pinned()).count();
            let expert_vram_bytes: usize = layers.iter().map(ExpertWeights::vram_bytes).sum();
            load_summary.expert_vram_mib = expert_vram_bytes as f64 / (1024.0 * 1024.0);
            load_summary.vram_slots = (layers.len() - pinned) * cfg.num_experts;
            load_summary.vram_hot_slots = load_summary.vram_slots;
            load_summary.ram_slots = pinned * cfg.num_experts;
            load_summary.ram_hot_slots = load_summary.ram_slots;
            load_summary.prewarm_loaded = load_summary.vram_slots;
            load_summary.prewarm_ram_loaded = load_summary.ram_slots;
            backend
        };
        // Mask pruned experts in router bias AFTER M3TISWGT load/save so disk weight caches stay unmutated.
        if let Inkling2MoeBackend::TieredExl3(ref moe) = moe_backend {
            if moe.pool.catalog.has_pruned() {
                let mut host_bias = vec![0.0f32; cfg.num_experts];
                for (l, ld) in layer_dense.iter().enumerate() {
                    unsafe {
                        stream.dtoh_async(
                            host_bias.as_mut_ptr() as *mut u8,
                            ld.router_bias.ptr(),
                            cfg.num_experts * 4,
                        )?;
                    }
                    stream.synchronize()?;
                    let base = l * cfg.num_experts;
                    for e in 0..cfg.num_experts {
                        if moe.pool.catalog.entries[base + e].is_pruned() {
                            host_bias[e] = f32::NEG_INFINITY;
                        }
                    }
                    unsafe {
                        stream.htod_async(
                            ld.router_bias.ptr(),
                            host_bias.as_ptr() as *const u8,
                            cfg.num_experts * 4,
                        )?;
                    }
                    stream.synchronize()?;
                }
            }
        }
        load_summary.load_secs = t0.elapsed().as_secs_f64();
        let any_pinned = matches!(&moe_backend, Inkling2MoeBackend::ResidentNvfp4 { layers, .. }
            if layers.iter().any(ExpertWeights::is_pinned));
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

        let prefix_disk = if let (Some(pdir), Some(max_bytes)) = (
            opts.prefix_cache_dir.as_ref(),
            max_bytes_from_gib(opts.prefix_cache_max_gib),
        ) {
            let fp_res: std::io::Result<u64> = (|| {
                let smeta_cid = shards_meta_cid?;
                let dr_tag = match drafter.as_ref() {
                    None => "none".to_owned(),
                    Some(Inkling2Drafter::DFlash(rt)) => {
                        format!(
                            "dflash:{}:{:016x}:{:016x}:cap={:?}",
                            rt.drafter.pack_mode,
                            rt.drafter.content_digest,
                            rt.drafter.cfg.config_digest,
                            rt.ctx_log_cap
                        )
                    }
                    Some(Inkling2Drafter::DSpark(dr)) => {
                        format!(
                            "dspark:{}:{:016x}:{:016x}:kv={}",
                            dr.pack_mode,
                            dr.content_digest,
                            dr.cfg.config_digest,
                            dr.kv_layout_tag()
                        )
                    }
                };
                let global_kv_tag = if let Some(g_idx) = first_global_visit {
                    let gkv = &caches[g_idx].kv;
                    if gkv.is_tiered() {
                        format!(
                            "1:{}:{}:{}:{}:{}",
                            gkv.cfg.cold_fmt.as_str(),
                            gkv.cfg.n_sink,
                            gkv.cfg.hot_window,
                            gkv.cfg.flush_block,
                            gkv.hot_cap,
                        )
                    } else {
                        "0".to_owned()
                    }
                } else {
                    "none".to_owned()
                };
                let swa_tag = if cfg.sliding_window > 0 {
                    format!("{}:{}", cfg.sliding_window, swa_kv_cap)
                } else {
                    "0".to_owned()
                };
                let efmt = match &moe_backend {
                    Inkling2MoeBackend::ResidentNvfp4 { layers, .. } => layers
                        .iter().map(ExpertWeights::quant_tag).collect::<Vec<_>>().join(","),
                    Inkling2MoeBackend::TieredExl3(moe) => {
                        use std::os::fd::BorrowedFd;
                        use std::os::unix::fs::MetadataExt;
                        // The pool owns the descriptor for the loaded pack.
                        let fd = unsafe { BorrowedFd::borrow_raw(moe.pool.pack_fd()) };
                        let meta = fs::File::from(fd.try_clone_to_owned()?).metadata()?;
                        let mut tag = format!("exl3-mcg:{}:{}:{}:{}:{}:{}:{}", meta.dev(), meta.ino(),
                            meta.len(), meta.mtime(), meta.mtime_nsec(), meta.ctime(), meta.ctime_nsec());
                        tag.push_str(&block_tag);
                        let ph = moe.pool.catalog.pruned_mask_hash();
                        if ph != 0 {
                            tag.push_str(&format!(":reap={ph:016x}"));
                        }
                        tag
                    }
                };
                let vis_tag = vision_spec
                    .as_ref()
                    .map_or_else(|| "none".to_owned(), VisionSpec::fingerprint_tag);
                let fp_str = format!(
                    "inkling2v2:l={}:v={}:d={}:hq={}:hkv={}:hd={}:cfg={:016x}:qcfg={:016x}:w={:016x}:sm={:016x}:efmt={}:dm={}{}{}:lora={}:{:016x}:dr={}:swa={}:gkv={}:vis={}",
                    cfg.num_layers,
                    cfg.unpadded_vocab_size,
                    cfg.hidden,
                    cfg.nh_q,
                    cfg.nh_kv,
                    cfg.head_dim,
                    cfg.config_digest,
                    cfg.quant_config_digest,
                    weights_cid,
                    smeta_cid,
                    efmt,
                    opts.pack_dense_q4 as u8,
                    opts.pack_dense_q3 as u8,
                    opts.pack_head_q4 as u8,
                    lora_applied,
                    lora_cid,
                    dr_tag,
                    swa_tag,
                    global_kv_tag,
                    vis_tag,
                );
                Ok(fnv1a_u64(fp_str.as_bytes()))
            })();
            match fp_res {
                Ok(fp) => {
                    match DiskPrefixStore::open(pdir.clone(), DiskEngineKind::Inkling2, fp, max_bytes) {
                        Ok(store) => {
                            eprintln!(
                                "[prefix-disk] opened {} ({} cached prefixes, {:.2} MiB / {:.1} GiB cap)",
                                pdir.display(),
                                store.len(),
                                store.total_bytes() as f64 / (1024.0 * 1024.0),
                                opts.prefix_cache_max_gib
                            );
                            Some(store)
                        }
                        Err(e) => {
                            eprintln!("[prefix-disk] warning: could not open {}: {e}", pdir.display());
                            None
                        }
                    }
                }
                Err(e) => {
                    eprintln!(
                        "[prefix-disk] warning: could not fingerprint Inkling-2 checkpoint ({e}); disabling disk prefix cache"
                    );
                    None
                }
            }
        } else {
            None
        };

        let mut engine = Self {
            ctx: Arc::clone(ctx),
            ckpt_dir: ckpt_dir.to_path_buf(),
            vision_spec,
            stream,
            cfg,
            lin,
            moe_backend,
            ops,
            tkv,
            dice,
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
            layers: layer_dense,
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
            live_state_valid: false,
            cached_tokens: Vec::new(),
            cached_vision: Vec::new(),
            live_logits_tokens: Vec::new(),
            live_logits: None,
            prefix_slots: opts.prefix_cache_slots,
            prefix_cache: Vec::new(),
            prefix_disk,
            load_summary,
            lora_applied,
        };
        engine.reset_state()?;
        Ok(engine)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_native_experts(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        idx: &SafetensorsIndex,
        cfg: &Inkling2Config,
        opts: &LoadOptions,
        tiered_kv: TieredKvConfig,
        raw_after_top_dense: u64,
        layer_dense_hashes: &[Vec<u64>],
    ) -> Result<Inkling2MoeBackend, Box<dyn Error>> {
        let moe = Nvfp4MoeKernels::load(ctx)?;
        // 3. Phase B: Adaptive placement & double-buffered pinned DMA streaming for all 24 MoE expert layers!
        // All dense weights are already resident, so `ctx.mem_info()` reflects exact remaining VRAM.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum LayerPlace {
            VramNative,
            VramCompactNvfp4,
            PinnedRam,
        }
        let (free_for_layers, _) = ctx.mem_info()?;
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
        let visit_sched = cfg.visits();
        let n_global_v = visit_sched.iter().filter(|&&(l, _)| !cfg.is_local[l]).count();
        let n_local_v = visit_sched.len() - n_global_v;
        let (swa_cap_est, n_full_v_est, n_swa_v_est) =
            inkling2_shared_kv_plan(max_rows_est, cfg.sliding_window, n_global_v, n_local_v);
        let global_layer_bytes =
            tiered_kv.estimate_layer_vram_bytes(max_ctx_est, cfg.nh_kv, cfg.head_dim, max_rows_est);
        let n_global_all = n_full_v_est + usize::from(has_mtp_file);
        let kv_and_scratch_est = n_global_all * global_layer_bytes
            + n_swa_v_est * swa_cap_est * kv_dim_est * 4
            + 512usize * 1024 * 1024;
        let non_expert_reserve = mtp_est + kv_and_scratch_est;
        let mut expert_vram_budget = free_for_layers.saturating_sub(non_expert_reserve);
        let nvfp4_layer_bytes = cfg.num_experts
            * (2 * cfg.inter * (cfg.hidden / 2 + cfg.hidden / 16)
                + cfg.hidden * (cfg.inter / 2 + cfg.inter / 16));
        let mxfp8_layer_bytes = cfg.num_experts
            * (2 * cfg.inter * (cfg.hidden + cfg.hidden / 32)
                + cfg.hidden * (cfg.inter + cfg.inter / 32));
        let mut layer_place = vec![LayerPlace::PinnedRam; cfg.num_layers];
        // First assign core layers (3x/token) and NVFP4 prelude/coda layers in VRAM
        for l in cfg.core_layers() {
            if expert_vram_budget >= nvfp4_layer_bytes {
                layer_place[l] = LayerPlace::VramNative;
                expert_vram_budget -= nvfp4_layer_bytes;
            }
        }
        for l in 0..cfg.num_layers {
            if !cfg.core_layers().contains(&l) && !cfg.is_mxfp8[l] {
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

        let mut uploader = PinnedUploader::new(ctx)?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        // Restore post-top-dense digest state and replay each layer's dense hashes right before
        // streaming its experts so `idx.content_digest()` matches the base interleaved order bit-for-bit.
        idx.set_raw_read_digest(raw_after_top_dense);

        for l in 0..cfg.num_layers {
            idx.replay_read_hashes(&layer_dense_hashes[l]);
            let pfx = format!("model.llm.layers.{l}");
            // Routed Experts: native NVFP4 (L0..19) or MXFP8 / compacted NVFP4 (L20..23) or Pinned RAM fallback
            let experts = if cfg.is_mxfp8[l] {
                match layer_place[l] {
                    LayerPlace::VramNative => ExpertWeights::Mxfp8 {
                        w13_fp8: uploader.upload_tensor(ctx, stream, idx, &format!("{pfx}.mlp.experts.w13_weight"))?,
                        w13_scale: uploader.upload_tensor(ctx, stream, idx, &format!("{pfx}.mlp.experts.w13_weight_scale"))?,
                        w2_fp8: uploader.upload_tensor(ctx, stream, idx, &format!("{pfx}.mlp.experts.w2_weight"))?,
                        w2_scale: uploader.upload_tensor(ctx, stream, idx, &format!("{pfx}.mlp.experts.w2_weight_scale"))?,
                    },
                    LayerPlace::VramCompactNvfp4 => {
                        uploader.sync(stream)?;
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
                                stream,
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
                                stream,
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
                        w13_fp8: load_pinned(ctx, idx, &format!("{pfx}.mlp.experts.w13_weight"))?,
                        w13_scale: load_pinned(ctx, idx, &format!("{pfx}.mlp.experts.w13_weight_scale"))?,
                        w2_fp8: load_pinned(ctx, idx, &format!("{pfx}.mlp.experts.w2_weight"))?,
                        w2_scale: load_pinned(ctx, idx, &format!("{pfx}.mlp.experts.w2_weight_scale"))?,
                    },
                }
            } else {
                let w13_amax = read_f32_vec(idx, &format!("{pfx}.mlp.experts.w13_weight_amax"))?;
                let w13_den = read_f32_vec(idx, &format!("{pfx}.mlp.experts.w13_weight_outer_scale_denominator"))?;
                let w13_gs_host: Vec<f32> = w13_amax.iter().map(|&a| a / w13_den[0]).collect();
                let w2_amax = read_f32_vec(idx, &format!("{pfx}.mlp.experts.w2_weight_amax"))?;
                let w2_den = read_f32_vec(idx, &format!("{pfx}.mlp.experts.w2_weight_outer_scale_denominator"))?;
                let w2_gs_host: Vec<f32> = w2_amax.iter().map(|&a| a / w2_den[0]).collect();
                if layer_place[l] != LayerPlace::PinnedRam {
                    let w13_u8 = uploader.upload_tensor(ctx, stream, idx, &format!("{pfx}.mlp.experts.w13_weight"))?;
                    let w13_scale = uploader.upload_tensor(ctx, stream, idx, &format!("{pfx}.mlp.experts.w13_weight_scale"))?;
                    let w13_gs_bytes = unsafe {
                        std::slice::from_raw_parts(w13_gs_host.as_ptr() as *const u8, w13_gs_host.len() * 4)
                    };
                    let w13_gs = uploader.upload_bytes(ctx, stream, w13_gs_bytes)?;
                    let w2_u8 = uploader.upload_tensor(ctx, stream, idx, &format!("{pfx}.mlp.experts.w2_weight"))?;
                    let w2_scale = uploader.upload_tensor(ctx, stream, idx, &format!("{pfx}.mlp.experts.w2_weight_scale"))?;
                    let w2_gs_bytes = unsafe {
                        std::slice::from_raw_parts(w2_gs_host.as_ptr() as *const u8, w2_gs_host.len() * 4)
                    };
                    let w2_gs = uploader.upload_bytes(ctx, stream, w2_gs_bytes)?;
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
                        w13_u8: load_pinned(ctx, idx, &format!("{pfx}.mlp.experts.w13_weight"))?,
                        w13_scale: load_pinned(ctx, idx, &format!("{pfx}.mlp.experts.w13_weight_scale"))?,
                        w13_gs_host,
                        w2_u8: load_pinned(ctx, idx, &format!("{pfx}.mlp.experts.w2_weight"))?,
                        w2_scale: load_pinned(ctx, idx, &format!("{pfx}.mlp.experts.w2_weight_scale"))?,
                        w2_gs_host,
                    }
                }
            };

            layers.push(experts);
        }
        uploader.sync(stream)?;
        drop(uploader);
        drop(d_mx_stage_w);
        drop(d_mx_stage_s);
        Ok(Inkling2MoeBackend::ResidentNvfp4 { moe, layers })
    }

    pub fn reset_state(&mut self) -> Result<(), Box<dyn Error>> {
        self.live_state_valid = false;
        for c in &mut self.caches {
            c.kv.reset();
            self.stream.memset_d32_async(c.k_conv.ptr(), 0, c.k_conv.len() / 4)?;
            self.stream.memset_d32_async(c.v_conv.ptr(), 0, c.v_conv.len() / 4)?;
            self.stream.memset_d32_async(c.attn_conv.ptr(), 0, c.attn_conv.len() / 4)?;
            self.stream.memset_d32_async(c.mlp_conv.ptr(), 0, c.mlp_conv.len() / 4)?;
        }
        if let Some(dr) = self.drafter.as_mut() {
            dr.reset(&self.stream)?;
        }
        self.stream.synchronize()?;
        self.step_copy_pending = false;
        self.commit_copy_pending = false;
        self.cur_pos = 0;
        self.cached_tokens.clear();
        self.cached_vision.clear();
        self.live_logits_tokens.clear();
        self.live_logits = None;
        self.live_state_valid = true;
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
                let save_log = self.prefix_slots > 0 || self.prefix_disk.is_some();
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

    fn persist_snapshot_to_disk(&mut self, snap: &PrefixSnapshot) {
        if let Some(ref mut disk) = self.prefix_disk {
            if snap.tokens.len() >= 16 {
                let has_tiered = self
                    .first_global_visit
                    .is_some_and(|gi| self.caches[gi].kv.is_tiered());
                let meta = DiskPrefixMeta {
                    tokens: &snap.tokens,
                    vision_spans: &snap.vision_spans,
                    pos: snap.tokens.len(),
                    has_logits: snap.last_logits.is_some(),
                    has_drafter: snap.draft_kv.is_some(),
                    has_tiered_kv: has_tiered,
                };
                if let Err(e) =
                    disk.save_stream(&meta, |w| write_inkling_snapshot_payload(w, snap))
                {
                    eprintln!("[prefix-disk] warning: failed to persist Inkling-2 snapshot: {e}");
                }
            }
        }
    }

    fn push_ram_snapshot(&mut self, snap: PrefixSnapshot, is_turn_end: bool) {
        if self.prefix_slots == 0 {
            return;
        }
        if let Some(pos) = self
            .prefix_cache
            .iter()
            .position(|s| s.tokens == snap.tokens && s.vision_spans == snap.vision_spans)
        {
            if snap.last_logits.is_none() && self.prefix_cache[pos].last_logits.is_some() {
                return;
            }
            self.prefix_cache.remove(pos);
        }
        if self.prefix_cache.len() >= self.prefix_slots {
            let entries: Vec<(&[i32], &[VisionSpanKey])> = self
                .prefix_cache
                .iter()
                .map(|s| (s.tokens.as_slice(), s.vision_spans.as_slice()))
                .collect();
            let evict_idx = select_inkling_ram_evict_idx(
                &entries,
                &snap.tokens,
                &snap.vision_spans,
                is_turn_end,
            );
            self.prefix_cache.remove(evict_idx);
        }
        self.prefix_cache.push(snap);
    }

    fn save_prefix_snapshot(&mut self, last_logits: Option<Vec<f32>>) -> Result<(), Box<dyn Error>> {
        self.save_prefix_snapshot_inner(last_logits, true, false)
    }

    fn save_turn_end_snapshot(&mut self) -> Result<(), Box<dyn Error>> {
        self.save_prefix_snapshot_inner(None, true, true)
    }

    fn save_prefix_snapshot_ram_only(
        &mut self,
        last_logits: Option<Vec<f32>>,
    ) -> Result<(), Box<dyn Error>> {
        self.save_prefix_snapshot_inner(last_logits, false, false)
    }

    fn save_prefix_snapshot_inner(
        &mut self,
        last_logits: Option<Vec<f32>>,
        persist_disk: bool,
        is_turn_end: bool,
    ) -> Result<(), Box<dyn Error>> {
        if !self.live_state_valid
            || (self.prefix_slots == 0 && (!persist_disk || self.prefix_disk.is_none()))
            || self.cur_pos < 16
            || self.cached_tokens.len() != self.cur_pos
        {
            return Ok(());
        }
        // Fast path: if this exact prefix is already in RAM, upgrade logits (and refresh live
        // DSpark drafter state when upgrading!) and ensure disk copy.
        if let Some(idx) = self
            .prefix_cache
            .iter()
            .position(|s| s.tokens == self.cached_tokens && s.vision_spans == self.cached_vision)
        {
            if self.prefix_cache[idx].last_logits.is_none() && last_logits.is_some() {
                if let Some(Inkling2Drafter::DSpark(dr)) = self.drafter.as_ref() {
                    self.stream.synchronize()?;
                    let fresh_dkv = dr.snapshot_kv(&self.stream, self.cur_pos)?;
                    self.stream.synchronize()?;
                    self.prefix_cache[idx].draft_kv = Some(PrefixDraftSnapshot::DSpark(fresh_dkv));
                }
                self.prefix_cache[idx].last_logits = last_logits;
            }
            if persist_disk && self.prefix_disk.is_some() {
                let has_tiered = self
                    .first_global_visit
                    .is_some_and(|gi| self.caches[gi].kv.is_tiered());
                let snap_ref = &self.prefix_cache[idx];
                if let Some(ref mut disk) = self.prefix_disk {
                    let meta = DiskPrefixMeta {
                        tokens: &snap_ref.tokens,
                        vision_spans: &snap_ref.vision_spans,
                        pos: snap_ref.tokens.len(),
                        has_logits: snap_ref.last_logits.is_some(),
                        has_drafter: snap_ref.draft_kv.is_some(),
                        has_tiered_kv: has_tiered,
                    };
                    if let Err(e) =
                        disk.save_stream(&meta, |w| write_inkling_snapshot_payload(w, snap_ref))
                    {
                        eprintln!(
                            "[prefix-disk] warning: failed to persist Inkling-2 snapshot: {e}"
                        );
                    }
                }
            }
            return Ok(());
        }

        self.stream.synchronize()?;
        if let Some(Inkling2Drafter::DFlash(rt)) = self.drafter.as_mut() {
            rt.drafter.flush_ctx_log(&mut rt.ctx_log);
            rt.trim_ctx_log(true);
        }
        let mut visit_kv = Vec::with_capacity(self.caches.len());
        let mut visit_sconv = Vec::with_capacity(self.caches.len());
        let mut draft_kv: Option<PrefixDraftSnapshot> = None;

        let copy_res: Result<(), Box<dyn Error>> = (|| {
            for c in &self.caches {
                visit_kv.push(c.kv.snapshot(&self.stream, self.cur_pos)?);
                let sc_bytes = c.k_conv.len() + c.v_conv.len() + c.attn_conv.len() + c.mlp_conv.len();
                visit_sconv.push(vec![0u8; sc_bytes]);
                let sc = visit_sconv.last_mut().unwrap();
                unsafe {
                    let mut off = 0usize;
                    for buf in [&c.k_conv, &c.v_conv, &c.attn_conv, &c.mlp_conv] {
                        self.stream.dtoh_async(sc[off..].as_mut_ptr(), buf.ptr(), buf.len())?;
                        off += buf.len();
                    }
                }
            }
            draft_kv = match self.drafter.as_ref() {
                Some(Inkling2Drafter::DSpark(dr)) => {
                    Some(PrefixDraftSnapshot::DSpark(dr.snapshot_kv(&self.stream, self.cur_pos)?))
                }
                Some(Inkling2Drafter::DFlash(rt)) => Some(PrefixDraftSnapshot::DFlash {
                    ctx_log: rt.ctx_log.clone(),
                    ctx_log_start: rt.ctx_log_start,
                }),
                None => None,
            };
            Ok(())
        })();
        let sync_res = self.stream.synchronize();
        copy_res?;
        sync_res?;

        let snap = PrefixSnapshot {
            tokens: self.cached_tokens.clone(),
            vision_spans: self.cached_vision.clone(),
            visit_kv,
            visit_sconv,
            draft_kv,
            last_logits,
        };
        if persist_disk {
            self.persist_snapshot_to_disk(&snap);
        }
        self.push_ram_snapshot(snap, is_turn_end);
        Ok(())
    }

    fn validate_prefix_snapshot(&self, snap: &PrefixSnapshot) -> Result<(), String> {
        if snap.tokens.is_empty() || snap.tokens.len() > self.max_ctx {
            return Err(format!(
                "invalid Inkling-2 snapshot len {} for max_ctx {}",
                snap.tokens.len(),
                self.max_ctx
            ));
        }
        validate_vision_span_keys(snap.tokens.len(), &snap.vision_spans)?;
        if snap.visit_kv.len() != self.caches.len() || snap.visit_sconv.len() != self.caches.len() {
            return Err("Inkling-2 snapshot visit count mismatch".to_owned());
        }
        for (v_idx, c) in self.caches.iter().enumerate() {
            c.kv.validate_snapshot(&snap.visit_kv[v_idx], snap.tokens.len())
                .map_err(|e| format!("Inkling-2 snapshot visit_kv[{v_idx}] invalid: {e}"))?;
            let exp_sc = c.k_conv.len() + c.v_conv.len() + c.attn_conv.len() + c.mlp_conv.len();
            if snap.visit_sconv[v_idx].len() != exp_sc {
                return Err(format!(
                    "Inkling-2 snapshot visit_sconv[{v_idx}] len {} != expected {exp_sc}",
                    snap.visit_sconv[v_idx].len()
                ));
            }
        }
        match (self.drafter.as_ref(), snap.draft_kv.as_ref()) {
            (None, None) => {}
            (Some(Inkling2Drafter::DSpark(dr)), Some(PrefixDraftSnapshot::DSpark(dkv))) => {
                dr.validate_kv(dkv, snap.tokens.len())?;
            }
            (
                Some(Inkling2Drafter::DFlash(rt)),
                Some(PrefixDraftSnapshot::DFlash {
                    ctx_log,
                    ctx_log_start,
                }),
            ) => {
                let d = rt.drafter.cfg.hidden_size;
                if ctx_log.is_empty() || ctx_log.len() % d != 0 {
                    return Err("Inkling-2 DFlash ctx_log invalid or empty".to_owned());
                }
                let rows = ctx_log.len() / d;
                let end = ctx_log_start
                    .checked_add(rows)
                    .ok_or_else(|| "Inkling-2 DFlash ctx_log span overflow".to_owned())?;
                if end != snap.tokens.len() {
                    return Err(format!(
                        "Inkling-2 DFlash ctx_log span {ctx_log_start}..{end} != tokens.len() {}",
                        snap.tokens.len()
                    ));
                }
            }
            _ => {
                return Err("Inkling-2 snapshot drafter variant mismatch".to_owned());
            }
        }
        if let Some(ref logits) = snap.last_logits {
            if logits.len() != self.cfg.unpadded_vocab_size {
                return Err(format!(
                    "Inkling-2 snapshot logits len {} != vocab {}",
                    logits.len(),
                    self.cfg.unpadded_vocab_size
                ));
            }
        }
        Ok(())
    }

    fn restore_prefix_snapshot_ref(
        &mut self,
        snap: &PrefixSnapshot,
    ) -> Result<(usize, Option<Vec<f32>>), Box<dyn Error>> {
        self.validate_prefix_snapshot(snap)?;
        self.live_state_valid = false;
        let res = (|| -> Result<(), Box<dyn Error>> {
            for (v_idx, c) in self.caches.iter_mut().enumerate() {
                c.kv.restore(&self.stream, &snap.visit_kv[v_idx], snap.tokens.len())?;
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
                    dr.restore_kv(&self.stream, dkv, snap.tokens.len())?;
                }
                (
                    Some(Inkling2Drafter::DFlash(rt)),
                    Some(PrefixDraftSnapshot::DFlash {
                        ctx_log,
                        ctx_log_start,
                    }),
                ) => {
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
            Ok(())
        })();
        if let Err(e) = res {
            let _ = self.stream.synchronize();
            self.cur_pos = 0;
            self.cached_tokens.clear();
            self.cached_vision.clear();
            self.live_logits_tokens.clear();
            self.live_logits = None;
            return Err(e);
        }
        let n = snap.tokens.len();
        self.cur_pos = n;
        self.cached_tokens = snap.tokens.clone();
        self.cached_vision = snap.vision_spans.clone();
        if self.prefix_slots > 0 && snap.last_logits.is_some() {
            self.live_logits_tokens = snap.tokens.clone();
            self.live_logits = snap.last_logits.clone();
        } else {
            self.live_logits_tokens.clear();
            self.live_logits = None;
        }
        self.live_state_valid = true;
        Ok((n, snap.last_logits.clone()))
    }

    fn restore_ram_snapshot(
        &mut self,
        idx: usize,
    ) -> Result<(usize, Option<Vec<f32>>), Box<dyn Error>> {
        let mut tmp = PrefixSnapshot {
            tokens: Vec::new(),
            vision_spans: Vec::new(),
            visit_kv: Vec::new(),
            visit_sconv: Vec::new(),
            draft_kv: None,
            last_logits: None,
        };
        std::mem::swap(&mut self.prefix_cache[idx], &mut tmp);
        let res = self.restore_prefix_snapshot_ref(&tmp);
        std::mem::swap(&mut self.prefix_cache[idx], &mut tmp);
        if res.is_ok() && idx + 1 < self.prefix_cache.len() {
            let used = self.prefix_cache.remove(idx);
            self.prefix_cache.push(used);
        }
        res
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
        self.forward_chunk_mm_with_keys(tokens, compute_logits, vision_spans, None, false)
    }

    fn forward_chunk_mm_with_keys(
        &mut self,
        tokens: &[i32],
        compute_logits: bool,
        vision_spans: &[VisionEmbedSpan<'_>],
        vision_keys: Option<&[VisionSpanKey]>,
        is_decode_step: bool,
    ) -> Result<Option<Vec<f32>>, Box<dyn Error>> {
        let mode = if compute_logits {
            LogitsMode::LastOnly
        } else {
            LogitsMode::None
        };
        let capture_taps = self.drafter.is_some();
        let pos0 = self.cur_pos;
        self.live_state_valid = false;
        let out = self.forward_chunk_internal_mm(
            tokens,
            capture_taps,
            false,
            mode,
            vision_spans,
            vision_keys,
            is_decode_step,
        )?;
        let committed_pos = self.cur_pos;
        self.maybe_evict_tiered_kv(committed_pos)?;
        // Always update DSpark `f_rnn` at every committed chunk boundary so any pre-final or
        // turn-end snapshot carries exact drafter recurrent state.
        self.ingest_drafter_context(tokens.len(), pos0, true, false)?;
        self.stream.synchronize()?;
        self.live_state_valid = true;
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
        if !save_sconv_hist {
            self.live_state_valid = false;
        }
        self.forward_chunk_to_logits_mm(tokens, capture_taps, save_sconv_hist, mode, true, true, &[], None)?;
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
            self.ingest_drafter_context(tokens.len(), pos0, true, true)?;
        }
        self.stream.synchronize()?;
        if !save_sconv_hist {
            self.live_state_valid = true;
        }
        Ok(self.scratch.h_argmax.as_i32_mut()[..out_rows].to_vec())
    }

    fn forward_chunk_dice(
        &mut self,
        tokens: &[i32],
        save_sconv_hist: bool,
        all_rows: bool,
        dcfg: crate::dice::DiceConfig,
    ) -> Result<Vec<i32>, Box<dyn Error>> {
        let mode = if all_rows {
            LogitsMode::AllRows
        } else {
            LogitsMode::LastOnly
        };
        let out_rows = if all_rows { tokens.len() } else { 1usize };
        let pos0 = self.cur_pos;
        let pos_base = if all_rows {
            (pos0 + 1) as u64
        } else {
            (pos0 + tokens.len()) as u64
        };
        let capture_taps = self.drafter.is_some();
        if !save_sconv_hist {
            self.live_state_valid = false;
        }
        self.forward_chunk_to_logits_mm(tokens, capture_taps, save_sconv_hist, mode, true, true, &[], None)?;
        let vocab = self.cfg.unpadded_vocab_size;
        self.dice.sample_f32(
            &self.stream,
            self.scratch.logits_f32.ptr(),
            self.scratch.d_argmax.ptr(),
            0,
            0,
            out_rows,
            vocab,
            vocab,
            dcfg.seed,
            pos_base,
            dcfg.temperature,
            dcfg.top_p,
            0.0,
        )?;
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
            self.ingest_drafter_context(tokens.len(), pos0, true, true)?;
        }
        self.stream.synchronize()?;
        if !save_sconv_hist {
            self.live_state_valid = true;
        }
        Ok(self.scratch.h_argmax.as_i32_mut()[..out_rows].to_vec())
    }

    fn forward_chunk_internal(
        &mut self,
        tokens: &[i32],
        capture_taps: bool,
        save_sconv_hist: bool,
        logits_mode: LogitsMode,
    ) -> Result<Option<Vec<f32>>, Box<dyn Error>> {
        self.forward_chunk_internal_mm(tokens, capture_taps, save_sconv_hist, logits_mode, &[], None, true)
    }

    fn forward_chunk_internal_mm(
        &mut self,
        tokens: &[i32],
        capture_taps: bool,
        save_sconv_hist: bool,
        logits_mode: LogitsMode,
        vision_spans: &[VisionEmbedSpan<'_>],
        vision_keys: Option<&[VisionSpanKey]>,
        is_decode_step: bool,
    ) -> Result<Option<Vec<f32>>, Box<dyn Error>> {
        let out_rows = match self.forward_chunk_to_logits_mm(
            tokens,
            capture_taps,
            save_sconv_hist,
            logits_mode,
            false,
            is_decode_step,
            vision_spans,
            vision_keys,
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

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_to_logits_mm(
        &mut self,
        tokens: &[i32],
        capture_taps: bool,
        save_sconv_hist: bool,
        logits_mode: LogitsMode,
        run_argmax: bool,
        is_decode_step: bool,
        vision_spans: &[VisionEmbedSpan<'_>],
        vision_keys: Option<&[VisionSpanKey]>,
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
        self.live_state_valid = false;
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
            && matches!(self.moe_backend, Inkling2MoeBackend::ResidentNvfp4 { .. })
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
                    is_decode_step,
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
                is_decode_step,
            )?;
            if has_vision_in_chunk {
                self.stream.synchronize()?;
                self.step_copy_pending = false;
            }
        }

        if !save_sconv_hist {
            self.cur_pos += rows;
            self.cached_tokens.extend_from_slice(tokens);
            self.live_logits_tokens.clear();
            self.live_logits = None;
            // Record every vision span that has started (with its full length) so even an interrupted
            // mid-image chunk cannot match a future text-only prefix, reusing precomputed keys when provided.
            if let Some(keys) = vision_keys {
                for &key in keys {
                    if key.token_start < self.cur_pos && !self.cached_vision.contains(&key) {
                        self.cached_vision.push(key);
                    }
                }
            } else {
                for sp in vision_spans {
                    if sp.token_start < self.cur_pos
                        && !self
                            .cached_vision
                            .iter()
                            .any(|k| k.token_start == sp.token_start && k.token_len == sp.token_len)
                    {
                        self.cached_vision.push(VisionSpanKey::from_span(sp));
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
        &mut self,
        rows: usize,
        pos0: usize,
        capture_taps: bool,
        save_sconv_hist: bool,
        logits_mode: LogitsMode,
        run_argmax: bool,
        attn_regime: u8,
        ctrl_ptr: CuDevicePtr,
        skip_embed_norm: bool,
        is_decode_step: bool,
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
            if self.cfg.has_loop() && layer_idx == self.cfg.core_start {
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
            if win == 0 && (attn_regime == 2 || (ctrl_ptr == 0 && cache.kv.cold_len() > 0)) {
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
            } else if win == 0 && rows <= 8 && attn_regime == 1 {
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

            Self::forward_moe_layer(
                &mut self.moe_backend, &self.cfg, &self.scratch, &self.lin, &self.ops,
                &self.stream, layer, layer_idx, rows, is_decode_step, false,
            )?;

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

    #[allow(clippy::too_many_arguments)]
    fn forward_moe_layer(
        backend: &mut Inkling2MoeBackend,
        cfg: &Inkling2Config,
        scratch: &Scratch,
        lin: &LinearKernels,
        ops: &Inkling2OpsKernels,
        stream: &Stream,
        layer: &Inkling2LayerDense,
        layer_idx: usize,
        rows: usize,
        is_decode_step: bool,
        batched: bool,
    ) -> Result<(), Box<dyn Error>> {
        let d = cfg.hidden;
        lin.linear_bf16(
            stream,
            scratch.mlp_in.ptr(),
            d,
            layer.router_w.ptr(),
            scratch.router_logits.ptr(),
            cfg.num_experts,
            rows,
            cfg.num_experts,
            d,
            true,
        )?;
        let (moe, experts) = match backend {
            Inkling2MoeBackend::ResidentNvfp4 { moe, layers } => (moe, &layers[layer_idx]),
            Inkling2MoeBackend::TieredExl3(moe) => {
                return moe.forward(
                    cfg, stream, ops, layer_idx, scratch.router_logits.ptr(), layer.router_bias.ptr(),
                    scratch.mlp_in.ptr(), scratch.moe_out.ptr(), rows, is_decode_step,
                );
            }
        };
        moe.moe_router(
            stream,
            scratch.router_logits.ptr(),
            layer.router_bias.ptr(),
            scratch.expert_ids.ptr(),
            scratch.route_w.ptr(),
            rows,
            cfg.num_experts,
            cfg.top_k,
            cfg.route_scale,
        )?;

        if experts.is_pinned() {
            // Pinned-RAM overflow layer: stream active experts via PCIe DMA + Tensor Core GEMM!
            Self::run_grouped_moe_prefill(moe, experts, cfg, scratch, stream, lin, layer_idx, rows)?;
        } else if rows == 1 && !batched {
            match experts {
                ExpertWeights::Nvfp4 {
                    w13_u8,
                    w13_scale,
                    w13_gs,
                    w2_u8,
                    w2_scale,
                    w2_gs,
                    ..
                } => {
                    moe.nvfp4_gate_up_situ(
                        stream,
                        scratch.mlp_in.ptr(),
                        scratch.expert_ids.ptr(),
                        scratch.route_w.ptr(),
                        w13_u8.ptr(),
                        w13_scale.ptr(),
                        w13_gs.ptr(),
                        scratch.moe_mid.ptr(),
                        rows,
                        cfg.top_k,
                        cfg.inter,
                        d,
                        cfg.gate_softcap,
                        cfg.up_softcap,
                    )?;
                    moe.nvfp4_down_reduce(
                        stream,
                        scratch.moe_mid.ptr(),
                        scratch.expert_ids.ptr(),
                        w2_u8.ptr(),
                        w2_scale.ptr(),
                        w2_gs.ptr(),
                        scratch.moe_out.ptr(),
                        rows,
                        cfg.top_k,
                        d,
                        cfg.inter,
                    )?;
                }
                ExpertWeights::Mxfp8 {
                    w13_fp8,
                    w13_scale,
                    w2_fp8,
                    w2_scale,
                } => {
                    moe.mxfp8_gate_up_situ(
                        stream,
                        scratch.mlp_in.ptr(),
                        scratch.expert_ids.ptr(),
                        scratch.route_w.ptr(),
                        w13_fp8.ptr(),
                        w13_scale.ptr(),
                        scratch.moe_mid.ptr(),
                        rows,
                        cfg.top_k,
                        cfg.inter,
                        d,
                        cfg.gate_softcap,
                        cfg.up_softcap,
                    )?;
                    moe.mxfp8_down_reduce(
                        stream,
                        scratch.moe_mid.ptr(),
                        scratch.expert_ids.ptr(),
                        w2_fp8.ptr(),
                        w2_scale.ptr(),
                        scratch.moe_out.ptr(),
                        rows,
                        cfg.top_k,
                        d,
                        cfg.inter,
                    )?;
                }
                ExpertWeights::Nvfp4Pinned { .. } | ExpertWeights::Mxfp8Pinned { .. } => {
                    unreachable!()
                }
            }
        } else if rows < 32 || (d % 64 == 0 && cfg.inter % 64 == 0) {
            let use_tc_prefill = rows >= 32 && d % 64 == 0 && cfg.inter % 64 == 0;
            let max_active = (rows * cfg.top_k).min(cfg.num_experts);
            moe.group_small_batch(
                stream,
                scratch.expert_ids.ptr(),
                scratch.route_w.ptr(),
                scratch.moe_unique_experts.ptr(),
                scratch.moe_expert_offsets.ptr(),
                scratch.moe_num_active.ptr(),
                scratch.sorted_src_rows.ptr(),
                scratch.sorted_gammas.ptr(),
                scratch.tok_slot_pos.ptr(),
                rows,
                cfg.top_k,
                cfg.num_experts,
            )?;
            match experts {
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
                        moe.nvfp4_pf_gate_up_situ(
                            stream,
                            scratch.mlp_in.ptr(),
                            scratch.moe_unique_experts.ptr(),
                            scratch.moe_expert_offsets.ptr(),
                            scratch.moe_num_active.ptr(),
                            scratch.sorted_src_rows.ptr(),
                            scratch.sorted_gammas.ptr(),
                            w13_u8.ptr(),
                            w13_scale.ptr(),
                            w13_gs.ptr(),
                            scratch.moe_mid.ptr(),
                            max_active,
                            cfg.inter,
                            d,
                            cfg.gate_softcap,
                            cfg.up_softcap,
                        )?;
                        moe.nvfp4_pf_down(
                            stream,
                            scratch.moe_mid.ptr(),
                            scratch.moe_unique_experts.ptr(),
                            scratch.moe_expert_offsets.ptr(),
                            scratch.moe_num_active.ptr(),
                            w2_u8.ptr(),
                            w2_scale.ptr(),
                            w2_gs.ptr(),
                            scratch.sorted_y.ptr(),
                            max_active,
                            d,
                            cfg.inter,
                        )?;
                    } else {
                        moe.nvfp4_gate_up_situ_batched(
                            stream,
                            scratch.mlp_in.ptr(),
                            scratch.moe_unique_experts.ptr(),
                            scratch.moe_expert_offsets.ptr(),
                            scratch.moe_num_active.ptr(),
                            scratch.sorted_src_rows.ptr(),
                            scratch.sorted_gammas.ptr(),
                            w13_u8.ptr(),
                            w13_scale.ptr(),
                            w13_gs.ptr(),
                            scratch.moe_mid.ptr(),
                            max_active,
                            cfg.inter,
                            d,
                            cfg.gate_softcap,
                            cfg.up_softcap,
                        )?;
                        moe.nvfp4_down_batched(
                            stream,
                            scratch.moe_mid.ptr(),
                            scratch.moe_unique_experts.ptr(),
                            scratch.moe_expert_offsets.ptr(),
                            scratch.moe_num_active.ptr(),
                            w2_u8.ptr(),
                            w2_scale.ptr(),
                            w2_gs.ptr(),
                            scratch.sorted_y.ptr(),
                            max_active,
                            d,
                            cfg.inter,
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
                        moe.mxfp8_pf_gate_up_situ(
                            stream,
                            scratch.mlp_in.ptr(),
                            scratch.moe_unique_experts.ptr(),
                            scratch.moe_expert_offsets.ptr(),
                            scratch.moe_num_active.ptr(),
                            scratch.sorted_src_rows.ptr(),
                            scratch.sorted_gammas.ptr(),
                            w13_fp8.ptr(),
                            w13_scale.ptr(),
                            scratch.moe_mid.ptr(),
                            max_active,
                            cfg.inter,
                            d,
                            cfg.gate_softcap,
                            cfg.up_softcap,
                        )?;
                        moe.mxfp8_pf_down(
                            stream,
                            scratch.moe_mid.ptr(),
                            scratch.moe_unique_experts.ptr(),
                            scratch.moe_expert_offsets.ptr(),
                            scratch.moe_num_active.ptr(),
                            w2_fp8.ptr(),
                            w2_scale.ptr(),
                            scratch.sorted_y.ptr(),
                            max_active,
                            d,
                            cfg.inter,
                        )?;
                    } else {
                        moe.mxfp8_gate_up_situ_batched(
                            stream,
                            scratch.mlp_in.ptr(),
                            scratch.moe_unique_experts.ptr(),
                            scratch.moe_expert_offsets.ptr(),
                            scratch.moe_num_active.ptr(),
                            scratch.sorted_src_rows.ptr(),
                            scratch.sorted_gammas.ptr(),
                            w13_fp8.ptr(),
                            w13_scale.ptr(),
                            scratch.moe_mid.ptr(),
                            max_active,
                            cfg.inter,
                            d,
                            cfg.gate_softcap,
                            cfg.up_softcap,
                        )?;
                        moe.mxfp8_down_batched(
                            stream,
                            scratch.moe_mid.ptr(),
                            scratch.moe_unique_experts.ptr(),
                            scratch.moe_expert_offsets.ptr(),
                            scratch.moe_num_active.ptr(),
                            w2_fp8.ptr(),
                            w2_scale.ptr(),
                            scratch.sorted_y.ptr(),
                            max_active,
                            d,
                            cfg.inter,
                        )?;
                    }
                }
                ExpertWeights::Nvfp4Pinned { .. } | ExpertWeights::Mxfp8Pinned { .. } => {
                    unreachable!()
                }
            }
            moe.reduce_sorted_slots_bf16(
                stream,
                scratch.sorted_y.ptr(),
                scratch.tok_slot_pos.ptr(),
                scratch.moe_out.ptr(),
                rows,
                cfg.top_k,
                d,
            )?;
        } else {
            // Fallback for unaligned expert dimensions (`d % 64 != 0` or `inter % 64 != 0`).
            Self::run_grouped_moe_prefill(moe, experts, cfg, scratch, stream, lin, layer_idx, rows)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_grouped_moe_prefill(
        moe: &Nvfp4MoeKernels,
        experts: &ExpertWeights,
        cfg: &Inkling2Config,
        scratch: &Scratch,
        stream: &Stream,
        lin: &LinearKernels,
        layer_idx: usize,
        rows: usize,
    ) -> Result<(), Box<dyn Error>> {
        let e_cnt = cfg.num_experts;
        let top_k = cfg.top_k;
        let total = rows * top_k;
        let d = cfg.hidden;
        let inter = cfg.inter;

        let mut h_ids = vec![0i32; total];
        let mut h_rw = vec![0.0f32; total];
        unsafe {
            stream.dtoh_async(h_ids.as_mut_ptr() as *mut u8, scratch.expert_ids.ptr(), total * 4)?;
            stream.dtoh_async(h_rw.as_mut_ptr() as *mut u8, scratch.route_w.ptr(), total * 4)?;
        }
        stream.synchronize()?;

        let mut counts = vec![0usize; e_cnt];
        for (i, &eid) in h_ids.iter().enumerate() {
            if eid < 0 || (eid as usize) >= e_cnt {
                let mut h_rl = vec![0.0f32; rows * e_cnt];
                unsafe {
                    stream.dtoh_async(
                        h_rl.as_mut_ptr() as *mut u8,
                        scratch.router_logits.ptr(),
                        h_rl.len() * 4,
                    )?;
                }
                stream.synchronize()?;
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
            stream.htod_async(scratch.sorted_src_rows.ptr(), src_rows.as_ptr() as *const u8, total * 4)?;
            stream.htod_async(scratch.sorted_gammas.ptr(), sorted_gammas.as_ptr() as *const u8, total * 4)?;
            stream.htod_async(scratch.tok_slot_pos.ptr(), tok_slot_pos.as_ptr() as *const u8, total * 4)?;
        }
        moe.gather_rows_bf16(
            stream,
            scratch.mlp_in.ptr(),
            scratch.sorted_src_rows.ptr(),
            scratch.sorted_x.ptr(),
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
            match experts {
                ExpertWeights::Nvfp4 { w13_u8, w13_scale, w13_gs_host, .. } => {
                    let w_stride = 2 * inter * (d / 2);
                    let s_stride = 2 * inter * (d / 16);
                    moe.dequant_nvfp4_to_bf16(
                        stream,
                        w13_u8.at(e * w_stride),
                        w13_scale.at(e * s_stride),
                        w13_gs_host[e],
                        scratch.exp_w_bf16.ptr(),
                        2 * inter,
                        d,
                    )?;
                }
                ExpertWeights::Mxfp8 { w13_fp8, w13_scale, .. } => {
                    let w_stride = 2 * inter * d;
                    let s_stride = 2 * inter * (d / 32);
                    moe.dequant_mxfp8_to_bf16(
                        stream,
                        w13_fp8.at(e * w_stride),
                        w13_scale.at(e * s_stride),
                        scratch.exp_w_bf16.ptr(),
                        2 * inter,
                        d,
                    )?;
                }
                ExpertWeights::Nvfp4Pinned { w13_u8, w13_scale, w13_gs_host, .. } => {
                    let w_stride = 2 * inter * (d / 2);
                    let s_stride = 2 * inter * (d / 16);
                    unsafe {
                        stream.htod_async(scratch.stage_exp_w.ptr(), w13_u8.as_ptr().add(e * w_stride), w_stride)?;
                        stream.htod_async(scratch.stage_exp_s.ptr(), w13_scale.as_ptr().add(e * s_stride), s_stride)?;
                    }
                    moe.dequant_nvfp4_to_bf16(
                        stream,
                        scratch.stage_exp_w.ptr(),
                        scratch.stage_exp_s.ptr(),
                        w13_gs_host[e],
                        scratch.exp_w_bf16.ptr(),
                        2 * inter,
                        d,
                    )?;
                }
                ExpertWeights::Mxfp8Pinned { w13_fp8, w13_scale, .. } => {
                    let w_stride = 2 * inter * d;
                    let s_stride = 2 * inter * (d / 32);
                    unsafe {
                        stream.htod_async(scratch.stage_exp_w.ptr(), w13_fp8.as_ptr().add(e * w_stride), w_stride)?;
                        stream.htod_async(scratch.stage_exp_s.ptr(), w13_scale.as_ptr().add(e * s_stride), s_stride)?;
                    }
                    moe.dequant_mxfp8_to_bf16(
                        stream,
                        scratch.stage_exp_w.ptr(),
                        scratch.stage_exp_s.ptr(),
                        scratch.exp_w_bf16.ptr(),
                        2 * inter,
                        d,
                    )?;
                }
            }
            lin.linear_bf16(
                stream,
                scratch.sorted_x.at(off * d * 2),
                d,
                scratch.exp_w_bf16.ptr(),
                scratch.sorted_gu.at(off * 2 * inter * 2),
                2 * inter,
                cnt,
                2 * inter,
                d,
                false,
            )?;
            moe.situ_interleaved_bf16(
                stream,
                scratch.sorted_gu.at(off * 2 * inter * 2),
                scratch.sorted_gammas.at(off * 4),
                scratch.moe_mid.at(off * inter * 2),
                cnt,
                inter,
                cfg.gate_softcap,
                cfg.up_softcap,
            )?;

            // Dequantize expert `e` w2 -> `exp_w_bf16 [d, inter]`
            match experts {
                ExpertWeights::Nvfp4 { w2_u8, w2_scale, w2_gs_host, .. } => {
                    let w_stride = d * (inter / 2);
                    let s_stride = d * (inter / 16);
                    moe.dequant_nvfp4_to_bf16(
                        stream,
                        w2_u8.at(e * w_stride),
                        w2_scale.at(e * s_stride),
                        w2_gs_host[e],
                        scratch.exp_w_bf16.ptr(),
                        d,
                        inter,
                    )?;
                }
                ExpertWeights::Mxfp8 { w2_fp8, w2_scale, .. } => {
                    let w_stride = d * inter;
                    let s_stride = d * (inter / 32);
                    moe.dequant_mxfp8_to_bf16(
                        stream,
                        w2_fp8.at(e * w_stride),
                        w2_scale.at(e * s_stride),
                        scratch.exp_w_bf16.ptr(),
                        d,
                        inter,
                    )?;
                }
                ExpertWeights::Nvfp4Pinned { w2_u8, w2_scale, w2_gs_host, .. } => {
                    let w_stride = d * (inter / 2);
                    let s_stride = d * (inter / 16);
                    unsafe {
                        stream.htod_async(scratch.stage_exp_w.ptr(), w2_u8.as_ptr().add(e * w_stride), w_stride)?;
                        stream.htod_async(scratch.stage_exp_s.ptr(), w2_scale.as_ptr().add(e * s_stride), s_stride)?;
                    }
                    moe.dequant_nvfp4_to_bf16(
                        stream,
                        scratch.stage_exp_w.ptr(),
                        scratch.stage_exp_s.ptr(),
                        w2_gs_host[e],
                        scratch.exp_w_bf16.ptr(),
                        d,
                        inter,
                    )?;
                }
                ExpertWeights::Mxfp8Pinned { w2_fp8, w2_scale, .. } => {
                    let w_stride = d * inter;
                    let s_stride = d * (inter / 32);
                    unsafe {
                        stream.htod_async(scratch.stage_exp_w.ptr(), w2_fp8.as_ptr().add(e * w_stride), w_stride)?;
                        stream.htod_async(scratch.stage_exp_s.ptr(), w2_scale.as_ptr().add(e * s_stride), s_stride)?;
                    }
                    moe.dequant_mxfp8_to_bf16(
                        stream,
                        scratch.stage_exp_w.ptr(),
                        scratch.stage_exp_s.ptr(),
                        scratch.exp_w_bf16.ptr(),
                        d,
                        inter,
                    )?;
                }
            }
            lin.linear_bf16(
                stream,
                scratch.moe_mid.at(off * inter * 2),
                inter,
                scratch.exp_w_bf16.ptr(),
                scratch.sorted_y.at(off * d * 2),
                d,
                cnt,
                d,
                inter,
                false,
            )?;
        }

        moe.reduce_sorted_slots_bf16(
            stream,
            scratch.sorted_y.ptr(),
            scratch.tok_slot_pos.ptr(),
            scratch.moe_out.ptr(),
            rows,
            top_k,
            d,
        )?;
        Ok(())
    }

    fn reap_calibration_active(&self) -> bool {
        matches!(&self.moe_backend, Inkling2MoeBackend::TieredExl3(moe) if moe.reap_active())
    }

    /// Prefill `prompt` leveraging live GPU state, Host-RAM snapshots, and optional NVMe disk
    /// prefix cache, returning `(last_logits, cached_tokens, loaded_from_disk)`.
    fn prefill_prompt_cached(
        &mut self,
        prompt: &[i32],
        vision_spans: &[VisionEmbedSpan<'_>],
    ) -> Result<(Vec<f32>, usize, bool), Box<dyn Error>> {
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
        validate_vision_spans(prompt.len(), self.cfg.hidden, vision_spans)?;

        // Compare Live GPU > Host-RAM snapshots > NVMe disk snapshots (tie preference: Live > RAM > Disk).
        let reap_active = self.reap_calibration_active();
        let req_vision_keys: Vec<VisionSpanKey> =
            vision_spans.iter().map(VisionSpanKey::from_span).collect();
        let mut best_len = 0usize;
        let mut best_ram_idx: Option<usize> = None;
        let mut live_selected = false;

        if !reap_active
            && self.prefix_slots > 0
            && self.live_state_valid
            && !self.cached_tokens.is_empty()
            && self.cur_pos == self.cached_tokens.len()
            && self.cached_tokens.len() <= prompt.len()
            && prompt.starts_with(&self.cached_tokens)
            && vision_prefix_keys_compatible(
                self.cached_tokens.len(),
                &self.cached_vision,
                &req_vision_keys,
            )
        {
            let live_usable = self.cached_tokens.len() < prompt.len()
                || (self.live_logits_tokens == prompt && self.live_logits.is_some());
            if live_usable {
                best_len = self.cached_tokens.len();
                live_selected = true;
            }
        }
        if !reap_active {
            for (i, snap) in self.prefix_cache.iter().enumerate() {
                let n = snap.tokens.len();
                let usable = n < prompt.len() || (n == prompt.len() && snap.last_logits.is_some());
                if usable
                    && n > best_len
                    && prompt.starts_with(&snap.tokens)
                    && vision_prefix_keys_compatible(n, &snap.vision_spans, &req_vision_keys)
                {
                    best_len = n;
                    best_ram_idx = Some(i);
                    live_selected = false;
                }
            }
        }
        let disk_best = if !reap_active {
            self.prefix_disk
                .as_ref()
                .and_then(|d| d.find_best_keys(prompt, &req_vision_keys, self.max_ctx, true))
        } else {
            None
        };
        let disk_len = disk_best.map_or(0, |(_, n)| n);

        let mut restored = 0usize;
        let mut restored_logits: Option<Vec<f32>> = None;
        let mut from_disk = false;

        if disk_len > best_len {
            let (d_idx, _) = disk_best.unwrap();
            let t_disk = Instant::now();
            let load_res = self
                .prefix_disk
                .as_mut()
                .unwrap()
                .load_stream(d_idx, read_inkling_snapshot_payload);
            match load_res {
                Ok((meta, body)) => {
                    let snap = PrefixSnapshot {
                        tokens: meta.tokens,
                        vision_spans: meta.vision_spans,
                        visit_kv: body.visit_kv,
                        visit_sconv: body.visit_sconv,
                        draft_kv: body.draft_kv,
                        last_logits: body.last_logits,
                    };
                    if let Err(v_err) = self.validate_prefix_snapshot(&snap) {
                        eprintln!(
                            "[prefix-disk] warning: ignoring invalid Inkling-2 snapshot: {v_err}"
                        );
                        if let Some(d) = self.prefix_disk.as_mut() {
                            d.drop_entry(d_idx);
                        }
                    } else if snap.tokens.len() == prompt.len() && snap.last_logits.is_none() {
                        eprintln!(
                            "[prefix-disk] warning: exact-length Inkling-2 snapshot missing logits on disk; falling back"
                        );
                        if let Some(d) = self.prefix_disk.as_mut() {
                            d.set_entry_has_logits(d_idx, false);
                        }
                    } else {
                        let (n, rl) = self.restore_prefix_snapshot_ref(&snap)?;
                        restored = n;
                        restored_logits = rl;
                        from_disk = true;
                        eprintln!(
                            "[prefix-disk] hit {}/{} tok ({:.1} ms, {:.1} MiB)",
                            restored,
                            prompt.len(),
                            t_disk.elapsed().as_secs_f64() * 1e3,
                            meta.file_size as f64 / (1024.0 * 1024.0),
                        );
                        self.push_ram_snapshot(snap, false);
                    }
                }
                Err(e) => {
                    eprintln!("[prefix-disk] warning: failed to load Inkling-2 prefix: {e}");
                }
            }
        }

        if !from_disk {
            if live_selected && best_len > 0 {
                restored = best_len;
                if restored == prompt.len() {
                    restored_logits = self.live_logits.clone();
                }
            } else if let Some(r_idx) = best_ram_idx {
                let (n, rl) = self.restore_ram_snapshot(r_idx)?;
                restored = n;
                restored_logits = rl;
            } else {
                self.reset_state()?;
                restored = 0;
            }
        }

        if restored == prompt.len() {
            if let Some(logits) = restored_logits {
                return Ok((logits, restored, from_disk));
            }
            self.reset_state()?;
            restored = 0;
            from_disk = false;
        }

        let remaining = &prompt[restored..];
        let max_rows = self.scratch.max_rows;
        // Preserve a RAM-only pre-final-token snapshot when `prefix_slots >= 2` so follow-ups
        // diverging at the final token keep a warm RAM prefix hit with zero extra NVMe writes.
        let split_body = !reap_active
            && self.prefix_slots >= 2
            && remaining.len() > 1
            && prompt.len() >= 17
            && !vision_spans.iter().any(|sp| {
                let end = sp.token_start + sp.token_len;
                sp.token_start < prompt.len() - 1 && prompt.len() - 1 < end
            });
        let (body, tail_last) = if split_body {
            (
                &remaining[..remaining.len() - 1],
                Some(&remaining[remaining.len() - 1..]),
            )
        } else {
            (remaining, None)
        };
        let mut off = 0usize;
        let mut last_logits = None;
        while off < body.len() {
            let abs_pos = restored + off;
            let mut chunk_len = (body.len() - off).min(max_rows);
            if let Some(ev_pos) = self
                .first_global_visit
                .and_then(|gi| self.caches[gi].kv.next_eviction_boundary(abs_pos))
            {
                chunk_len = chunk_len.min(ev_pos - abs_pos);
            }
            let is_last = tail_last.is_none() && off + chunk_len == body.len();
            last_logits = self.forward_chunk_mm_with_keys(
                &body[off..off + chunk_len],
                is_last,
                vision_spans,
                Some(&req_vision_keys),
                false,
            )?;
            off += chunk_len;
        }
        if let Some(last_tok) = tail_last {
            if self.cur_pos >= 16 {
                let _ = self.save_prefix_snapshot_ram_only(None);
            }
            last_logits = self.forward_chunk_mm_with_keys(
                last_tok,
                true,
                vision_spans,
                Some(&req_vision_keys),
                false,
            )?;
        }
        let logits = last_logits.ok_or("prefill produced no logits")?;
        if self.prefix_slots > 0 {
            self.live_logits_tokens = prompt.to_vec();
            self.live_logits = Some(logits.clone());
        } else {
            self.live_logits_tokens.clear();
            self.live_logits = None;
        }
        if !reap_active && prompt.len() >= 16 {
            let _ = self.save_prefix_snapshot(Some(logits.clone()));
        }
        Ok((logits, restored, from_disk))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch_step(
        &mut self,
        ws: &mut Inkling2BatchWorkspace,
        tokens: &[i32],
        slot_map: &[i32],
        row_pos: &[i32],
        row_suffix_idx: &[i32],
        row_suffix_len: &[i32],
        prefix_len: usize,
        max_suffix_len: usize,
        min_pos: usize,
        compute_logits: bool,
        all_greedy: bool,
        is_decode_step: bool,
    ) -> Result<(), Box<dyn Error>> {
        let b = tokens.len();
        assert!(b > 0 && b <= ws.wave_b && b <= self.scratch.max_rows);
        let local_need = inkling2_local_suffix_cap(max_suffix_len, self.cfg.sliding_window);
        if max_suffix_len > ws.global_cap || local_need > ws.local_cap {
            return Err(format!(
                "Inkling-2 batched suffix length {max_suffix_len} exceeds workspace caps (global={}, local={}, swa={})",
                ws.global_cap, ws.local_cap, self.cfg.sliding_window
            )
            .into());
        }
        let d = self.cfg.hidden;
        let q_dim = self.cfg.nh_q * self.cfg.head_dim;
        let kv_dim = self.cfg.nh_kv * self.cfg.head_dim;
        let r_dim = self.cfg.nh_q * self.cfg.d_rel;
        let stack_stride_elems = (b * d) as i64;
        let stack_stride_bytes = b * d * 2;
        let f32_stream_bytes = b * d * 4;
        let bf16_stream_bytes = b * d * 2;
        let attn_scale = (self.cfg.head_dim as f32).powf(-0.5);

        if self.step_copy_pending {
            self.step_copy_done.synchronize()?;
            self.step_copy_pending = false;
        }
        // 1. Gather embeddings into pinned staging buffer + pack metadata `[slot_map, row_pos, sidx, slen]`
        {
            let emb_dst = unsafe {
                std::slice::from_raw_parts_mut(self.h_emb_stage.as_mut_ptr() as *mut u16, b * d)
            };
            for (r, &tid) in tokens.iter().enumerate() {
                let tid_u = (tid.max(0) as usize).min(self.cfg.vocab_size - 1);
                let src = &self.embed_host[tid_u * d..(tid_u + 1) * d];
                emb_dst[r * d..(r + 1) * d].copy_from_slice(src);
            }
            let meta = ws.h_meta.as_i32_mut();
            let stride = MAX_SHARED_PREFIX_BATCH;
            meta[..b].copy_from_slice(slot_map);
            meta[stride..stride + b].copy_from_slice(row_pos);
            meta[2 * stride..2 * stride + b].copy_from_slice(row_suffix_idx);
            meta[3 * stride..3 * stride + b].copy_from_slice(row_suffix_len);
        }
        unsafe {
            self.stream.htod_async(
                self.scratch.embed_tmp.ptr(),
                self.h_emb_stage.as_ptr(),
                b * d * 2,
            )?;
            self.stream.htod_async(
                ws.d_meta.ptr(),
                ws.h_meta.as_ptr(),
                4 * MAX_SHARED_PREFIX_BATCH * 4,
            )?;
        }
        let d_slot_map = ws.d_meta.ptr();
        let d_row_pos = ws.d_meta.at(MAX_SHARED_PREFIX_BATCH * 4);
        let d_row_suffix_idx = ws.d_meta.at(2 * MAX_SHARED_PREFIX_BATCH * 4);
        let d_row_suffix_len = ws.d_meta.at(3 * MAX_SHARED_PREFIX_BATCH * 4);

        self.ops.rmsnorm_bf16(
            &self.stream,
            self.scratch.embed_tmp.ptr(),
            self.embed_norm.ptr(),
            self.scratch.stack.ptr(),
            b,
            d,
            self.cfg.rms_eps,
        )?;

        let mut num_blocks = 0usize;
        let mut prelude_blocks = 0usize;

        // 2. All 48 logical layer visits (reusing read-only shared prefix KV + per-branch SConv & suffix KV)
        for visit_idx in 0..self.visits.len() {
            let (layer_idx, pass_idx) = self.visits[visit_idx];

            if self.cfg.has_loop() && layer_idx == self.cfg.core_start {
                if pass_idx == 0 {
                    prelude_blocks = num_blocks;
                    self.stream.dtod_async(
                        self.scratch.prelude_partial.ptr(),
                        self.scratch.stack.at(num_blocks * stack_stride_bytes),
                        stack_stride_bytes,
                    )?;
                } else {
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
            let bvisit = &ws.visits[visit_idx];
            let partial_ptr = self.scratch.stack.at(num_blocks * stack_stride_bytes);

            // --- A. Attention Inputs (AttnRes + optional Cross-Pass Loop Message Blending) ---
            let (x_q_ptr, x_k_ptr, x_v_ptr);
            if pass_idx > 0 {
                let lc = layer_idx - self.cfg.core_start;
                self.ops.attn_res(
                    &self.stream,
                    self.scratch.bank.ptr(),
                    stack_stride_elems,
                    self.scratch.bank.at(stack_stride_bytes),
                    0,
                    self.message_queries[lc].ptr(),
                    0,
                    self.scratch.msg_f32.ptr(),
                    4,
                    b,
                    d,
                    1,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
                let n_dest = if layer.is_local { 1 } else { 3 };
                self.ops.attn_res(
                    &self.stream,
                    self.scratch.stack.ptr(),
                    stack_stride_elems,
                    partial_ptr,
                    0,
                    self.attn_queries[layer_idx - 1].ptr(),
                    0,
                    self.scratch.dest_f32.ptr(),
                    n_dest,
                    b,
                    d,
                    num_blocks,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
                self.ops.pair_rmsnorm_bf16(
                    &self.stream,
                    self.scratch.dest_f32.ptr(),
                    self.scratch.msg_f32.ptr(),
                    self.scratch.pair_bf16.ptr(),
                    3,
                    b,
                    d,
                    layer.is_local,
                    self.cfg.rms_eps,
                )?;
                let ctrl = layer.controllers.as_ref().unwrap();
                for s in 0..3 {
                    let p_s = self.scratch.pair_bf16.at(s * b * 2 * d * 2);
                    let gf_s = self.scratch.ctrl_gf_f32.at(s * b * 2 * d * 4);
                    self.lin.linear_bf16(
                        &self.stream,
                        p_s,
                        2 * d,
                        ctrl.down[s].ptr(),
                        self.scratch.ctrl_h_bf16.ptr(),
                        self.cfg.gate_rank,
                        b,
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
                        b,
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
                    b,
                    d,
                    layer.is_local,
                    layer.is_local,
                    self.cfg.rms_eps,
                )?;
                x_q_ptr = self.scratch.x_qkv.at(0);
                x_k_ptr = self.scratch.x_qkv.at(bf16_stream_bytes);
                x_v_ptr = self.scratch.x_qkv.at(2 * bf16_stream_bytes);
            } else if num_blocks == 0 {
                self.ops.rmsnorm_bf16(
                    &self.stream,
                    partial_ptr,
                    layer.attn_norm.ptr(),
                    self.scratch.x_qkv.ptr(),
                    b,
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
                    b,
                    d,
                    num_blocks,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
                x_q_ptr = self.scratch.x_qkv.ptr();
                x_k_ptr = x_q_ptr;
                x_v_ptr = x_q_ptr;
            } else {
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
                    b,
                    d,
                    num_blocks,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
                x_q_ptr = self.scratch.x_qkv.at(0);
                x_k_ptr = self.scratch.x_qkv.at(bf16_stream_bytes);
                x_v_ptr = self.scratch.x_qkv.at(2 * bf16_stream_bytes);
            }

            // --- B. Attention Projections, Batched Clips, Batched K/V ShortConv, Suffix KV Store, Shared-Prefix RelSink GQA ---
            layer.wq.forward(&self.lin, &self.stream, x_q_ptr, d, self.scratch.q_buf.ptr(), q_dim, b, false)?;
            layer.wr.forward(&self.lin, &self.stream, x_q_ptr, d, self.scratch.r_buf.ptr(), r_dim, b, false)?;
            layer.gate_attn.forward(&self.lin, &self.stream, x_q_ptr, d, self.scratch.gate_buf.ptr(), q_dim, b, false)?;
            self.lin.linear_bf16(
                &self.stream,
                x_q_ptr,
                d,
                layer.sink_proj.ptr(),
                self.scratch.sink_buf.ptr(),
                self.cfg.nh_q,
                b,
                self.cfg.nh_q,
                d,
                false,
            )?;
            layer.wk.forward(&self.lin, &self.stream, x_k_ptr, d, self.scratch.k_buf.ptr(), kv_dim, b, false)?;
            layer.wv.forward(&self.lin, &self.stream, x_v_ptr, d, self.scratch.v_buf.ptr(), kv_dim, b, false)?;

            self.ops.q_r_clip_logscale_batched(
                &self.stream,
                self.scratch.q_buf.ptr(),
                self.scratch.r_buf.ptr(),
                layer.q_scale.ptr(),
                layer.r_scale.ptr(),
                d_row_pos,
                b,
                self.cfg.nh_q,
                self.cfg.head_dim,
                self.cfg.d_rel,
                self.cfg.qk_clip,
                self.cfg.rel_clip,
                !layer.is_local,
                self.cfg.log_n_floor,
                self.cfg.log_alpha,
            )?;

            match (&layer.k_sconv, &layer.v_sconv) {
                (ShortConvWeight::Static { w: kw }, ShortConvWeight::Static { w: vw }) => {
                    self.ops.sconv_static_batched(
                        &self.stream,
                        self.scratch.k_buf.ptr(),
                        kw.ptr(),
                        bvisit.k_conv.ptr(),
                        self.scratch.kv_conv_tmp.ptr(),
                        d_slot_map,
                        b,
                        kv_dim,
                    )?;
                    self.ops.sconv_static_batched(
                        &self.stream,
                        self.scratch.v_buf.ptr(),
                        vw.ptr(),
                        bvisit.v_conv.ptr(),
                        self.scratch.k_buf.ptr(),
                        d_slot_map,
                        b,
                        kv_dim,
                    )?;
                }
                (
                    ShortConvWeight::Dynamic {
                        static_w: ksw,
                        weight_proj: kwp,
                    },
                    ShortConvWeight::Dynamic {
                        static_w: vsw,
                        weight_proj: vwp,
                    },
                ) => {
                    let dyn_dim = self.cfg.nh_kv * 4;
                    self.lin.linear_bf16(
                        &self.stream,
                        x_k_ptr,
                        d,
                        kwp.ptr(),
                        self.scratch.k_dyn.ptr(),
                        dyn_dim,
                        b,
                        dyn_dim,
                        d,
                        false,
                    )?;
                    self.lin.linear_bf16(
                        &self.stream,
                        x_v_ptr,
                        d,
                        vwp.ptr(),
                        self.scratch.v_dyn.ptr(),
                        dyn_dim,
                        b,
                        dyn_dim,
                        d,
                        false,
                    )?;
                    self.ops.sconv_dynamic_batched(
                        &self.stream,
                        self.scratch.k_buf.ptr(),
                        ksw.ptr(),
                        self.scratch.k_dyn.ptr(),
                        bvisit.k_conv.ptr(),
                        self.scratch.kv_conv_tmp.ptr(),
                        d_slot_map,
                        b,
                        kv_dim,
                        self.cfg.nh_kv,
                        self.cfg.head_dim,
                    )?;
                    self.ops.sconv_dynamic_batched(
                        &self.stream,
                        self.scratch.v_buf.ptr(),
                        vsw.ptr(),
                        self.scratch.v_dyn.ptr(),
                        bvisit.v_conv.ptr(),
                        self.scratch.k_buf.ptr(),
                        d_slot_map,
                        b,
                        kv_dim,
                        self.cfg.nh_kv,
                        self.cfg.head_dim,
                    )?;
                }
                _ => unreachable!(),
            }

            let suf_cap = if layer.is_local { ws.local_cap } else { ws.global_cap };
            self.ops.kv_norm_store_batched(
                &self.stream,
                self.scratch.kv_conv_tmp.ptr(),
                self.scratch.k_buf.ptr(),
                bvisit.suffix_k.ptr(),
                bvisit.suffix_v.ptr(),
                d_slot_map,
                d_row_suffix_idx,
                b,
                self.cfg.nh_kv,
                self.cfg.head_dim,
                suf_cap,
                self.cfg.qk_clip,
                self.cfg.rms_eps,
            )?;

            // Shared-prefix attention precision invariant:
            // Global `cache.kv` stays read-only at its post-prefill quantization boundary (WHT-Q4 cold +
            // BF16 sink/hot) while per-branch suffix tokens live in full BF16 inside `bvisit.suffix_k/v`.
            // We intentionally avoid evicting prefix hot rows mid-batch so shared prefix state is never
            // mutated or duplicated per branch (yielding equal or strictly higher BF16 precision than
            // mid-decode WHT-Q4 eviction).
            let win = if layer.is_local { self.cfg.sliding_window } else { 0 };
            let max_total = (self.scratch.sk_slots / b).min(16);
            let total_splits = if win == 0 && cache.kv.cold_len() > 0 {
                let cold_len = cache.kv.cold_len();
                let hot_start = cache.kv.hot_start();
                let hot_len = prefix_len.saturating_sub(hot_start);
                let n_suffix_splits = ((max_suffix_len + 127) / 128).clamp(1, 4).min(max_total.saturating_sub(2).max(1));
                let n_hot_splits = if hot_len > 0 {
                    ((hot_len + 255) / 256).clamp(1, 4).min(max_total - n_suffix_splits - 1)
                } else {
                    0
                };
                let n_cold_splits = (max_total - n_hot_splits - n_suffix_splits)
                    .min(((cold_len + 255) / 256).max(1))
                    .max(1);
                let tot = n_cold_splits + n_hot_splits + n_suffix_splits;
                cache.kv.attend_cold_splitk(
                    &self.tkv,
                    &self.stream,
                    self.scratch.q_buf.ptr(),
                    q_dim,
                    self.scratch.sk_m.ptr(),
                    self.scratch.sk_l.ptr(),
                    self.scratch.sk_o.ptr(),
                    b,
                    self.cfg.nh_q,
                    n_cold_splits,
                    tot,
                    attn_scale,
                )?;
                if n_hot_splits > 0 {
                    self.ops.attn_splitk_shared_prefix(
                        &self.stream,
                        self.scratch.q_buf.ptr(),
                        self.scratch.r_buf.ptr(),
                        cache.kv.hot_k_ptr(),
                        cache.kv.hot_v_ptr(),
                        layer.rel_proj_t.ptr(),
                        self.scratch.sk_m.ptr(),
                        self.scratch.sk_l.ptr(),
                        self.scratch.sk_o.ptr(),
                        d_row_pos,
                        b,
                        self.cfg.nh_q,
                        self.cfg.nh_kv,
                        prefix_len,
                        cache.kv.hot_cap,
                        0,
                        self.cfg.rel_extent,
                        n_hot_splits,
                        attn_scale,
                        hot_start,
                        n_cold_splits,
                        tot,
                    )?;
                }
                self.ops.attn_splitk_branch_suffix(
                    &self.stream,
                    self.scratch.q_buf.ptr(),
                    self.scratch.r_buf.ptr(),
                    bvisit.suffix_k.ptr(),
                    bvisit.suffix_v.ptr(),
                    layer.rel_proj_t.ptr(),
                    self.scratch.sk_m.ptr(),
                    self.scratch.sk_l.ptr(),
                    self.scratch.sk_o.ptr(),
                    d_slot_map,
                    d_row_pos,
                    d_row_suffix_len,
                    b,
                    self.cfg.nh_q,
                    self.cfg.nh_kv,
                    prefix_len,
                    suf_cap,
                    0,
                    self.cfg.rel_extent,
                    n_suffix_splits,
                    attn_scale,
                    n_cold_splits + n_hot_splits,
                    tot,
                )?;
                tot
            } else {
                let effective_suf = if win > 0 { max_suffix_len.min(win) } else { max_suffix_len };
                let n_suffix_splits = ((effective_suf + 127) / 128).clamp(1, 4).min(max_total.saturating_sub(1).max(1));
                let prefix_visible = if win > 0 {
                    let earliest = min_pos.saturating_sub(win.saturating_sub(1));
                    prefix_len.saturating_sub(earliest)
                } else {
                    prefix_len
                };
                let n_hot_splits = if prefix_visible > 0 {
                    ((prefix_visible + 127) / 128).clamp(1, (max_total - n_suffix_splits).max(1))
                } else {
                    0
                };
                let tot = n_hot_splits + n_suffix_splits;
                if n_hot_splits > 0 {
                    self.ops.attn_splitk_shared_prefix(
                        &self.stream,
                        self.scratch.q_buf.ptr(),
                        self.scratch.r_buf.ptr(),
                        cache.kv.hot_k_ptr(),
                        cache.kv.hot_v_ptr(),
                        layer.rel_proj_t.ptr(),
                        self.scratch.sk_m.ptr(),
                        self.scratch.sk_l.ptr(),
                        self.scratch.sk_o.ptr(),
                        d_row_pos,
                        b,
                        self.cfg.nh_q,
                        self.cfg.nh_kv,
                        prefix_len,
                        cache.kv.hot_cap,
                        win,
                        self.cfg.rel_extent,
                        n_hot_splits,
                        attn_scale,
                        0,
                        0,
                        tot,
                    )?;
                }
                self.ops.attn_splitk_branch_suffix(
                    &self.stream,
                    self.scratch.q_buf.ptr(),
                    self.scratch.r_buf.ptr(),
                    bvisit.suffix_k.ptr(),
                    bvisit.suffix_v.ptr(),
                    layer.rel_proj_t.ptr(),
                    self.scratch.sk_m.ptr(),
                    self.scratch.sk_l.ptr(),
                    self.scratch.sk_o.ptr(),
                    d_slot_map,
                    d_row_pos,
                    d_row_suffix_len,
                    b,
                    self.cfg.nh_q,
                    self.cfg.nh_kv,
                    prefix_len,
                    suf_cap,
                    win,
                    self.cfg.rel_extent,
                    n_suffix_splits,
                    attn_scale,
                    n_hot_splits,
                    tot,
                )?;
                tot
            };
            self.ops.attn_rel_sink_splitk_reduce(
                &self.stream,
                self.scratch.sk_m.ptr(),
                self.scratch.sk_l.ptr(),
                self.scratch.sk_o.ptr(),
                self.scratch.gate_buf.ptr(),
                self.scratch.sink_buf.ptr(),
                self.scratch.attn_out.ptr(),
                b,
                self.cfg.nh_q,
                total_splits,
            )?;

            layer.wo.forward(
                &self.lin,
                &self.stream,
                self.scratch.attn_out.ptr(),
                q_dim,
                self.scratch.o_proj.ptr(),
                d,
                b,
                false,
            )?;
            self.ops.sconv_static_batched(
                &self.stream,
                self.scratch.o_proj.ptr(),
                layer.attn_sconv.ptr(),
                bvisit.attn_conv.ptr(),
                self.scratch.attn_conv.ptr(),
                d_slot_map,
                b,
                d,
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
                    0,
                    self.scratch.dest_f32.ptr(),
                    1,
                    b,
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
                    b,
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
                    b,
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
                    b,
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
                    b,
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
                    b,
                    d,
                    mlp_n_stack,
                    self.cfg.rms_eps,
                    self.cfg.rms_eps,
                )?;
            }

            Self::forward_moe_layer(
                &mut self.moe_backend, &self.cfg, &self.scratch, &self.lin, &self.ops,
                &self.stream, layer, layer_idx, b, is_decode_step, true,
            )?;

            // --- E. Batched Post-MLP ShortConv + Residual Update ---
            self.ops.sconv_static_batched(
                &self.stream,
                self.scratch.moe_out.ptr(),
                layer.mlp_sconv.ptr(),
                bvisit.mlp_conv.ptr(),
                self.scratch.mlp_conv.ptr(),
                d_slot_map,
                b,
                d,
            )?;

            if is_boundary {
                num_blocks += 1;
                self.ops.add_bf16(
                    &self.stream,
                    self.scratch.attn_conv.ptr(),
                    self.scratch.mlp_conv.ptr(),
                    self.scratch.stack.at(num_blocks * stack_stride_bytes),
                    b * d,
                )?;
            } else {
                let dst = self.scratch.stack.at(num_blocks * stack_stride_bytes);
                self.ops.add3_bf16(
                    &self.stream,
                    dst,
                    self.scratch.attn_conv.ptr(),
                    self.scratch.mlp_conv.ptr(),
                    dst,
                    b * d,
                )?;
            }
        }

        // 3. Final AttnRes + Final Norm + LM Head + Softcap (skipped on pure prompt-suffix steps)
        if compute_logits {
            let final_partial = self.scratch.stack.at(num_blocks * stack_stride_bytes);
            self.ops.attn_res(
                &self.stream,
                self.scratch.stack.ptr(),
                stack_stride_elems,
                final_partial,
                0,
                self.output_query.ptr(),
                self.final_norm.ptr(),
                self.scratch.mlp_in.ptr(),
                1,
                b,
                d,
                num_blocks,
                self.cfg.rms_eps,
                self.cfg.rms_eps,
            )?;

            let vocab = self.cfg.unpadded_vocab_size;
            let (d_logits, apv, api, d_am, h_am_ptr) = if let Some(ref mut bl) = ws.extra_logits {
                (
                    bl.logits_f32.ptr(),
                    bl.argmax_part_val.ptr(),
                    bl.argmax_part_idx.ptr(),
                    bl.d_argmax.ptr(),
                    bl.h_argmax.as_mut_ptr(),
                )
            } else {
                (
                    self.scratch.logits_f32.ptr(),
                    self.scratch.argmax_part_val.ptr(),
                    self.scratch.argmax_part_idx.ptr(),
                    self.scratch.d_argmax.ptr(),
                    self.scratch.h_argmax.as_mut_ptr(),
                )
            };
            self.lm_head.forward(
                &self.lin,
                &self.stream,
                self.scratch.mlp_in.ptr(),
                d,
                d_logits,
                vocab,
                b,
                true,
            )?;
            self.ops
                .softcap_f32(&self.stream, d_logits, b * vocab, self.cfg.final_logit_softcap)?;
            if all_greedy {
                self.ops
                    .argmax_f32(&self.stream, d_logits, apv, api, d_am, b, vocab)?;
                unsafe {
                    self.stream.dtoh_async(h_am_ptr, d_am, b * 4)?;
                }
            } else {
                ws.h_logits_tmp.resize(b * vocab, 0.0f32);
                unsafe {
                    self.stream.dtoh_async(
                        ws.h_logits_tmp.as_mut_ptr() as *mut u8,
                        d_logits,
                        b * vocab * 4,
                    )?;
                }
            }
        }
        self.stream.synchronize()?;
        Ok(())
    }
}

struct Inkling2BatchVisit {
    k_conv: DeviceBuf,    // [wave_b, 3, kv_dim] BF16
    v_conv: DeviceBuf,    // [wave_b, 3, kv_dim] BF16
    attn_conv: DeviceBuf, // [wave_b, 3, D] BF16
    mlp_conv: DeviceBuf,  // [wave_b, 3, D] BF16
    suffix_k: DeviceBuf,  // [wave_b, cap, nh_kv, head_dim] BF16
    suffix_v: DeviceBuf,  // [wave_b, cap, nh_kv, head_dim] BF16
}

struct Inkling2BatchLogits {
    logits_f32: DeviceBuf,
    argmax_part_val: DeviceBuf,
    argmax_part_idx: DeviceBuf,
    d_argmax: DeviceBuf,
    h_argmax: PinnedHostBuf,
}

/// Ephemeral GPU workspace for one Inkling-2 shared-prefix batch wave (0 MiB retained idle).
struct Inkling2BatchWorkspace {
    wave_b: usize,
    global_cap: usize,
    local_cap: usize,
    visits: Vec<Inkling2BatchVisit>,
    extra_logits: Option<Inkling2BatchLogits>,
    d_meta: DeviceBuf,     // [4, MAX_SHARED_PREFIX_BATCH] i32
    h_meta: PinnedHostBuf, // [4, MAX_SHARED_PREFIX_BATCH] i32
    h_logits_tmp: Vec<f32>,
}

impl Inkling2BatchWorkspace {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        caches: &[VisitCache],
        visits_cfg: &[(usize, usize)],
        is_local_layer: &[bool],
        wave_b: usize,
        global_cap: usize,
        local_cap: usize,
        kv_row_bytes: usize,
        vocab: usize,
        need_extra_logits: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let mut visits = Vec::with_capacity(caches.len());
        for (vi, c) in caches.iter().enumerate() {
            let is_local = is_local_layer[visits_cfg[vi].0];
            let kc_b = c.k_conv.len();
            let vc_b = c.v_conv.len();
            let ac_b = c.attn_conv.len();
            let mc_b = c.mlp_conv.len();
            let k_conv = ctx.alloc_device(wave_b * kc_b)?;
            let v_conv = ctx.alloc_device(wave_b * vc_b)?;
            let attn_conv = ctx.alloc_device(wave_b * ac_b)?;
            let mlp_conv = ctx.alloc_device(wave_b * mc_b)?;
            for s in 0..wave_b {
                stream.dtod_async(k_conv.at(s * kc_b), c.k_conv.ptr(), kc_b)?;
                stream.dtod_async(v_conv.at(s * vc_b), c.v_conv.ptr(), vc_b)?;
                stream.dtod_async(attn_conv.at(s * ac_b), c.attn_conv.ptr(), ac_b)?;
                stream.dtod_async(mlp_conv.at(s * mc_b), c.mlp_conv.ptr(), mc_b)?;
            }
            let cap = if is_local { local_cap } else { global_cap };
            let kv_bytes = (wave_b * cap * kv_row_bytes).max(4);
            let suffix_k = ctx.alloc_device(kv_bytes)?;
            let suffix_v = ctx.alloc_device(kv_bytes)?;
            visits.push(Inkling2BatchVisit {
                k_conv,
                v_conv,
                attn_conv,
                mlp_conv,
                suffix_k,
                suffix_v,
            });
        }
        let extra_logits = if need_extra_logits {
            Some(Inkling2BatchLogits {
                logits_f32: ctx.alloc_device(wave_b * vocab * 4)?,
                argmax_part_val: ctx.alloc_device(wave_b * 32 * 4)?,
                argmax_part_idx: ctx.alloc_device(wave_b * 32 * 4)?,
                d_argmax: ctx.alloc_device(wave_b * 4)?,
                h_argmax: ctx.alloc_pinned(wave_b * 4)?,
            })
        } else {
            None
        };
        let meta_bytes = 4 * MAX_SHARED_PREFIX_BATCH * 4;
        let d_meta = ctx.alloc_device(meta_bytes)?;
        let h_meta = ctx.alloc_pinned(meta_bytes)?;
        stream.synchronize()?;
        Ok(Self {
            wave_b,
            global_cap,
            local_cap,
            visits,
            extra_logits,
            d_meta,
            h_meta,
            h_logits_tmp: Vec::new(),
        })
    }
}

impl InferenceEngine for Inkling2LoopEngine {
    fn arch(&self) -> ModelArch {
        if self.cfg.has_loop() { ModelArch::Inkling2Loop } else { ModelArch::Inkling2 }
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
        match &self.moe_backend {
            Inkling2MoeBackend::ResidentNvfp4 { .. } => PoolStats::default(),
            Inkling2MoeBackend::TieredExl3(moe) => moe.stats(),
        }
    }

    fn reset_pool_stats(&mut self) {
        if let Inkling2MoeBackend::TieredExl3(moe) = &mut self.moe_backend {
            moe.reset_stats();
        }
    }

    fn apply_forward_options(&mut self, opts: ForwardOpts) {
        if let Inkling2MoeBackend::TieredExl3(moe) = &mut self.moe_backend {
            moe.apply_forward_options(opts);
        }
    }

    fn expert_hits(&self) -> &[u64] {
        match &self.moe_backend {
            Inkling2MoeBackend::ResidentNvfp4 { .. } => &[],
            Inkling2MoeBackend::TieredExl3(moe) => &moe.pool.expert_hits,
        }
    }

    fn set_reap_trace_dir(&mut self, dir: Option<&Path>) -> Result<(), Box<dyn Error>> {
        match &mut self.moe_backend {
            Inkling2MoeBackend::TieredExl3(moe) if !self.cfg.has_loop() => {
                if let Some(dir) = dir {
                    fs::create_dir_all(dir)?;
                }
                moe.reap_trace_dir = dir.map(Path::to_owned);
                Ok(())
            }
            _ if dir.is_none() => Ok(()),
            _ => Err("REAP traces require non-looped Inkling-2 with a tiered EXL3 pack".into()),
        }
    }

    fn set_reap_calibration(&mut self, enable: bool) -> Result<(), Box<dyn Error>> {
        match &mut self.moe_backend {
            Inkling2MoeBackend::ResidentNvfp4 { .. } => {
                Err("REAP calibration requires a tiered EXL3 pack on Inkling-2".into())
            }
            Inkling2MoeBackend::TieredExl3(moe) => {
                if enable {
                    moe.reap_profile = Some(
                        m3tis_format::reap::ReapProfile::new(
                            moe.pool.catalog.layers,
                            moe.pool.catalog.experts_per_layer,
                        )
                        .with_top_k(self.cfg.top_k),
                    );
                } else {
                    moe.reap_profile = None;
                }
                Ok(())
            }
        }
    }

    fn take_reap_profile(&mut self) -> Option<m3tis_format::reap::ReapProfile> {
        match &mut self.moe_backend {
            Inkling2MoeBackend::ResidentNvfp4 { .. } => None,
            Inkling2MoeBackend::TieredExl3(moe) => moe.reap_profile.take(),
        }
    }

    fn health(&self) -> EngineHealth {
        let ls = &self.load_summary;
        let (ram_slots, vram_am_pinned, ram_am_pinned) = match &self.moe_backend {
            Inkling2MoeBackend::ResidentNvfp4 { .. } => (0, ls.vram_slots, 0),
            Inkling2MoeBackend::TieredExl3(moe) => (
                ls.ram_slots, moe.pool.vram_cache.protected_count(), moe.pool.ram_cache.protected_count(),
            ),
        };
        EngineHealth {
            arch: self.arch().as_str(),
            pure_attention: false,
            drafter: self.has_drafter(),
            vision: self.vision_spec.is_some(),
            max_ctx: self.max_ctx,
            vram_slots: ls.vram_slots,
            ram_slots,
            vram_am_pinned,
            ram_am_pinned,
            address_protected_layers: {
                let g = m3tis_format::moe_guardrail::MoEAddressGuardrail::for_num_layers(
                    self.cfg.num_layers,
                );
                match &self.moe_backend {
                    Inkling2MoeBackend::ResidentNvfp4 { .. } => g.protected_layers().to_vec(),
                    Inkling2MoeBackend::TieredExl3(moe) => {
                        g.effective_protected_layers(&moe.pool.catalog, 0)
                    }
                }
            },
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
        let reap_active = self.reap_calibration_active();
        if req.max_tokens == 0 && !reap_active {
            return Ok(GenerateResult {
                generated_tokens: Vec::new(),
                decode_steps: 0,
                prompt_tokens: prompt.len(),
                prefix_cached_tokens: 0,
                prefix_from_disk: false,
                prefill_secs: 0.0,
                decode_secs: 0.0,
                finish_reason: "length",
                spec_stats: SpecDecodeStats::default(),
            });
        }
        self.apply_forward_options(req.fwd_opts);
        let t_pf = Instant::now();
        let (logits, restored, prefix_from_disk) =
            self.prefill_prompt_cached(prompt, req.vision_spans)?;
        let prefill_secs = t_pf.elapsed().as_secs_f64();
        if req.max_tokens == 0 {
            return Ok(GenerateResult {
                generated_tokens: Vec::new(),
                decode_steps: 0,
                prompt_tokens: prompt.len(),
                prefix_cached_tokens: restored,
                prefix_from_disk,
                prefill_secs,
                decode_secs: 0.0,
                finish_reason: "length",
                spec_stats: SpecDecodeStats::default(),
            });
        }

        let dice_seed = if req.seed == 0 {
            0x9E37_79B9_7F4A_7C15u64
        } else {
            req.seed
        };
        let mut rng_state = req.seed ^ 0x9E37_79B9_7F4A_7C15u64;
        let dice_cfg = crate::dice::dice_config(dice_seed, req.temperature, req.top_p);
        let mut generated = Vec::with_capacity(req.max_tokens.min(self.max_ctx).min(4096));
        let vocab = self.cfg.unpadded_vocab_size;
        let mut next_tok = if let Some(dcfg) = dice_cfg {
            dice_sample_host_f32(
                &logits,
                vocab,
                dcfg.seed,
                prompt.len() as u64,
                dcfg.temperature,
                dcfg.top_p,
                0.0,
            )
        } else {
            sample_logits(&logits, req.temperature, req.top_p, &mut rng_state)
        };
        let mut finish_reason = "length";
        let mut spec_stats = SpecDecodeStats::default();
        let mut decode_steps = 0usize;

        let t_dec = Instant::now();
        if self.drafter.is_some() && req.max_drafts > 0 {
            let is_greedy = crate::dice::is_effective_greedy(req.temperature, req.top_p);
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
                    let use_hs = (is_greedy || dice_cfg.is_some())
                        && crate::hybridspec::hybridspec_enabled();
                    let mut hs_ctrl = crate::hybridspec::HybridSpecController::new(
                        8,
                        crate::hybridspec::VerifyCostTier::VramResident,
                    );
                    while generated.len() < req.max_tokens && self.cur_pos < self.max_ctx {
                        let rem_tokens = req.max_tokens - generated.len();
                        let rem_ctx = self.max_ctx - self.cur_pos;
                        let mut max_verify = rem_tokens.min(rem_ctx).min(8);
                        if let Some(ev_pos) = self
                            .first_global_visit
                            .and_then(|gi| self.caches[gi].kv.next_eviction_boundary(self.cur_pos))
                        {
                            max_verify = max_verify.min(ev_pos - self.cur_pos);
                        }
                        if max_verify <= 1 || rem_ctx < draft_bs {
                            // Final single token or near context boundary (avoid wrapping full draft block onto prefix slots 0..)
                            let t = if is_greedy {
                                self.forward_chunk_argmax(&[anchor_tok], false, false)?[0]
                            } else if let Some(dcfg) = dice_cfg {
                                self.forward_chunk_dice(&[anchor_tok], false, false, dcfg)?[0]
                            } else {
                                let logits = self
                                    .forward_chunk_mm_with_keys(&[anchor_tok], true, &[], None, true)?
                                    .ok_or("decode produced no logits")?;
                                sample_logits(&logits, req.temperature, req.top_p, &mut rng_state)
                            };
                            decode_steps += 1;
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
                        let t_round = Instant::now();
                        let t_dr = Instant::now();
                        let pos0 = self.cur_pos;
                        let k_draft = (max_verify - 1).min(req.max_drafts).min(draft_bs.saturating_sub(1)).min(7);
                        let mut draft_dists: Vec<Vec<(usize, f32)>> = Vec::new();
                        let mut hs_pred_accept: Option<f64> = None;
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
                                let conf = if use_hs { 0.0 } else { req.conf_threshold };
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
                                let (mut toks, mut dists, slot_probs) = if let Some(dcfg) = dice_cfg {
                                    let (ts, sp) = rt.drafter.propose_dice_with_x_prep(
                                        stream,
                                        lin,
                                        gather_fn,
                                        prep_x_fn,
                                        lm_head_f32,
                                        anchor_tok,
                                        pos0,
                                        k_draft,
                                        conf,
                                        dcfg,
                                    )?;
                                    (ts, Vec::new(), sp)
                                } else {
                                    rt.drafter.propose_with_x_prep_and_probs(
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
                                    )?
                                };
                                if use_hs && !toks.is_empty() {
                                    let cum = crate::hybridspec::HybridSpecController::marginals_to_cumulative(&slot_probs);
                                    let chosen_k = hs_ctrl
                                        .choose_draft_len_from_cumulative(&cum, 1, toks.len())
                                        .max(1)
                                        .min(toks.len());
                                    toks.truncate(chosen_k);
                                    if !dists.is_empty() {
                                        dists.truncate(chosen_k);
                                    }
                                    hs_pred_accept = Some(
                                        crate::hybridspec::HybridSpecController::expected_accept_raw(&cum, chosen_k),
                                    );
                                }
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
                                } else if let Some(dcfg) = dice_cfg {
                                    let mut step_idx = 0u64;
                                    let eff_temp = crate::dice::dice_draft_eff_temp(dcfg);
                                    let eff_top_p = if dcfg.top_p > 0.0 && dcfg.top_p < 1.0 {
                                        (dcfg.top_p + 0.03).min(1.0)
                                    } else {
                                        dcfg.top_p
                                    };
                                    let sampler = |step_logits: &[f32]| -> i32 {
                                        let dp = (pos0 + 1) as u64 + step_idx;
                                        step_idx += 1;
                                        dice_sample_host_f32(
                                            step_logits,
                                            vocab,
                                            dcfg.seed,
                                            dp,
                                            eff_temp,
                                            eff_top_p,
                                            0.0,
                                        )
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
                        if is_greedy || dice_cfg.is_some() {
                            let argmax_ids = if let Some(dcfg) = dice_cfg {
                                self.forward_chunk_dice(&verify_tokens, true, true, dcfg)?
                            } else {
                                self.forward_chunk_argmax(&verify_tokens, true, true)?
                            };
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
                        self.live_state_valid = false;
                        self.commit_sconv_history(n_commit)?;
                        self.cur_pos = pos0 + n_commit;
                        self.maybe_evict_tiered_kv(self.cur_pos)?;
                        self.cached_tokens.extend_from_slice(&verify_tokens[..n_commit]);
                        self.ingest_drafter_context(n_commit, pos0, true, true)?;
                        decode_steps += n_commit;
                        spec_stats.commit_secs += t_com.elapsed().as_secs_f64();
                        if let Some(pred_acc) = hs_pred_accept {
                            if !stopped {
                                hs_ctrl.observe_round(
                                    t_len,
                                    pred_acc,
                                    n_accepted,
                                    t_round.elapsed().as_secs_f64() * 1000.0,
                                );
                            }
                        }

                        if stopped {
                            break;
                        }
                        anchor_tok = final_tok;
                    }
                }
            }
        } else {
            let is_greedy = crate::dice::is_effective_greedy(req.temperature, req.top_p);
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
                } else if let Some(dcfg) = dice_cfg {
                    self.forward_chunk_dice(&[next_tok], false, false, dcfg)?[0]
                } else {
                    let logits = self
                        .forward_chunk_mm_with_keys(&[next_tok], true, &[], None, true)?
                        .ok_or("decode produced no logits")?;
                    sample_logits(&logits, req.temperature, req.top_p, &mut rng_state)
                };
                decode_steps += 1;
            }
        }
        // Wait for any asynchronous speculative commit/drafter kernels before declaring live state
        // reusable; propagate any delayed CUDA error while leaving `live_state_valid = false`.
        if !self.live_state_valid {
            self.stream.synchronize()?;
            self.live_state_valid = true;
        }
        let decode_secs = t_dec.elapsed().as_secs_f64();
        if self.cur_pos > prompt.len() {
            // Later prompt prefill must start from an exact-routing prefix.
            let approximate = matches!(self.moe_backend, Inkling2MoeBackend::TieredExl3(_))
                && !req.fwd_opts.is_exact_routing(self.cfg.top_k);
            if approximate || self.save_turn_end_snapshot().is_err() {
                self.live_state_valid = false;
            }
        }

        Ok(GenerateResult {
            generated_tokens: generated,
            decode_steps,
            prompt_tokens: prompt.len(),
            prefix_cached_tokens: restored,
            prefix_from_disk,
            prefill_secs,
            decode_secs,
            finish_reason,
            spec_stats,
        })
    }

    fn generate_batch_shared_prefix(
        &mut self,
        req: &SharedPrefixBatchRequest<'_>,
        on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool,
    ) -> Result<SharedPrefixBatchResult, Box<dyn Error>> {
        if req.seqs.is_empty() {
            return Err("empty shared-prefix batch request".into());
        }
        self.apply_forward_options(req.fwd_opts);
        if req.shared_prefix_tokens.is_empty() {
            return Err("empty shared_prefix_tokens".into());
        }
        validate_vision_spans(
            req.shared_prefix_tokens.len(),
            self.cfg.hidden,
            req.shared_vision_spans,
        )?;
        if req.seqs.len() == 1 {
            let spec = req.seqs[0];
            let owned_prompt: Vec<i32>;
            let prompt_slice: &[i32] = if spec.suffix_tokens.is_empty() {
                req.shared_prefix_tokens
            } else {
                owned_prompt = [req.shared_prefix_tokens, spec.suffix_tokens].concat();
                &owned_prompt
            };
            let gen_req = GenerateRequest {
                prompt_tokens: prompt_slice,
                vision_spans: req.shared_vision_spans,
                max_tokens: spec.max_tokens,
                max_drafts: req.max_drafts,
                conf_threshold: req.conf_threshold,
                temperature: spec.temperature,
                top_p: spec.top_p,
                min_p: spec.min_p,
                seed: spec.seed,
                fwd_opts: req.fwd_opts,
            };
            let pool_stats_start = self.pool_stats();
            let res = self.generate_stream(&gen_req, &mut |tok| {
                on_event(BatchEvent::Token {
                    seq_idx: 0,
                    token: tok,
                })
            })?;
            let agg_cached = res
                .prefix_cached_tokens
                .min(req.shared_prefix_tokens.len());
            let pf_toks = if spec.max_tokens == 0 {
                0
            } else {
                res.prompt_tokens
            };
            let seq_res = BatchSeqResult {
                executed_steps: res.decode_steps,
                generated_tokens: res.generated_tokens,
                finish_reason: res.finish_reason,
                prompt_tokens: res.prompt_tokens,
                prefix_cached_tokens: res.prefix_cached_tokens,
                prefix_from_disk: res.prefix_from_disk,
                shared_prefill_tokens: 0,
                shared_prefill_secs: 0.0,
                shared_prefill_cached_tokens: None,
                shared_prefill_pool_delta: PoolStats::default(),
                wave_prefill_tokens: 0,
                wave_prefill_secs: 0.0,
                scalar_prefill_tokens: pf_toks,
                scalar_prefill_secs: res.prefill_secs,
                decode_secs: res.decode_secs,
                spec_stats: res.spec_stats,
                wave_id: 1,
                pool_stats_start,
                pool_stats: self.pool_stats(),
                native_batched: false,
            };
            let _ = on_event(BatchEvent::BranchDone {
                seq_idx: 0,
                result: &seq_res,
            });
            return Ok(SharedPrefixBatchResult {
                seqs: vec![seq_res],
                shared_prefix_tokens: req.shared_prefix_tokens.len(),
                prefill_tokens: pf_toks,
                prefix_cached_tokens: agg_cached,
                prefix_from_disk: res.prefix_from_disk,
                prefill_secs: res.prefill_secs,
                decode_secs: res.decode_secs,
                native_batched: false,
                wave_count: usize::from(spec.max_tokens > 0),
            });
        }

        let prefix_len = req.shared_prefix_tokens.len();
        for (i, spec) in req.seqs.iter().enumerate() {
            let full_len = prefix_len.saturating_add(spec.suffix_tokens.len());
            if full_len > self.max_ctx {
                return Err(format!(
                    "batch sequence {i} prompt length {full_len} > max_ctx {}",
                    self.max_ctx
                )
                .into());
            }
        }
        if req.seqs.iter().all(|s| s.max_tokens == 0) {
            let mut seqs = Vec::with_capacity(req.seqs.len());
            for (idx, spec) in req.seqs.iter().enumerate() {
                let seq_res = BatchSeqResult {
                    generated_tokens: Vec::new(),
                    finish_reason: "length",
                    prompt_tokens: prefix_len + spec.suffix_tokens.len(),
                    prefix_cached_tokens: 0,
                    prefix_from_disk: false,
                    executed_steps: 0,
                    shared_prefill_tokens: 0,
                    shared_prefill_secs: 0.0,
                    shared_prefill_cached_tokens: None,
                    shared_prefill_pool_delta: PoolStats::default(),
                    wave_prefill_tokens: 0,
                    wave_prefill_secs: 0.0,
                    scalar_prefill_tokens: 0,
                    scalar_prefill_secs: 0.0,
                    decode_secs: 0.0,
                    spec_stats: SpecDecodeStats::default(),
                    wave_id: 0,
                    pool_stats_start: PoolStats::default(),
                    pool_stats: PoolStats::default(),
                    native_batched: false,
                };
                let _ = on_event(BatchEvent::BranchDone {
                    seq_idx: idx,
                    result: &seq_res,
                });
                seqs.push(seq_res);
            }
            return Ok(SharedPrefixBatchResult {
                seqs,
                shared_prefix_tokens: prefix_len,
                prefill_tokens: 0,
                prefix_cached_tokens: 0,
                prefix_from_disk: false,
                prefill_secs: 0.0,
                decode_secs: 0.0,
                native_batched: false,
                wave_count: 0,
            });
        }

        let kv_dim = self.cfg.nh_kv * self.cfg.head_dim;
        let kv_row_bytes = kv_dim * 2;
        let n_visits = self.visits.len();
        let n_global = self
            .visits
            .iter()
            .filter(|&&(l, _)| !self.cfg.is_local[l])
            .count();
        let n_local = n_visits - n_global;
        let sconv_per_slot = n_visits * 3 * (2 * kv_dim + 2 * self.cfg.hidden) * 2;
        let global_kv_per_slot_tok = n_global * 2 * kv_row_bytes;
        let local_kv_per_slot_tok = n_local * 2 * kv_row_bytes;
        let vocab = self.cfg.unpadded_vocab_size;
        let swa_win = self.cfg.sliding_window;

        // Check before running shared prefill whether every branch needing a GPU wave fits in at
        // least a 1-branch ephemeral workspace at its worst-case growth cap. Checking before prefill
        // avoids both wasted prefill work and self-cached `cached_tokens` inflation on cold prompts.
        let (free_vram_pre, _) = self.ctx.mem_info()?;
        let hard_floor_pre = free_vram_pre.saturating_sub(64 << 20);
        let extra_log_1 = if self.scratch.logits_f32.len() < vocab * 4 {
            vocab * 4
        } else {
            0
        };
        let single_slot_fits_all = req.seqs.iter().all(|spec| {
            let needs_wave = spec.max_tokens > 0
                && !(spec.suffix_tokens.is_empty()
                    && (spec.max_tokens <= 1 || prefix_len >= self.max_ctx));
            if !needs_wave {
                return true;
            }
            let init_gen = usize::from(spec.suffix_tokens.is_empty());
            let need = branch_max_suffix_steps(
                prefix_len,
                spec.suffix_tokens.len(),
                spec.max_tokens,
                init_gen,
                self.max_ctx,
            );
            inkling2_wave_peak_vram_bytes(
                1,
                need,
                swa_win,
                sconv_per_slot,
                global_kv_per_slot_tok,
                local_kv_per_slot_tok,
                extra_log_1,
            ) <= hard_floor_pre
        });
        if !single_slot_fits_all {
            let mut results = Vec::with_capacity(req.seqs.len());
            let mut executed_waves = 0usize;
            for (idx, spec) in req.seqs.iter().enumerate() {
                let owned_prompt: Vec<i32>;
                let prompt_slice: &[i32] = if spec.suffix_tokens.is_empty() {
                    req.shared_prefix_tokens
                } else {
                    owned_prompt = [req.shared_prefix_tokens, spec.suffix_tokens].concat();
                    &owned_prompt
                };
                let gen_req = GenerateRequest {
                    prompt_tokens: prompt_slice,
                    vision_spans: req.shared_vision_spans,
                    max_tokens: spec.max_tokens,
                    max_drafts: req.max_drafts,
                    conf_threshold: req.conf_threshold,
                    temperature: spec.temperature,
                    top_p: spec.top_p,
                    min_p: spec.min_p,
                    seed: spec.seed,
                    fwd_opts: req.fwd_opts,
                };
                let pool_stats_start = self.pool_stats();
                let res = match self.generate_stream(&gen_req, &mut |tok| {
                    on_event(BatchEvent::Token {
                        seq_idx: idx,
                        token: tok,
                    })
                }) {
                    Ok(r) => r,
                    Err(e) => {
                        self.live_state_valid = false;
                        return Err(e);
                    }
                };
                if spec.max_tokens > 0 {
                    executed_waves += 1;
                }
                let seq_res = BatchSeqResult {
                    executed_steps: res.decode_steps,
                    generated_tokens: res.generated_tokens,
                    finish_reason: res.finish_reason,
                    prompt_tokens: res.prompt_tokens,
                    prefix_cached_tokens: res.prefix_cached_tokens,
                    prefix_from_disk: res.prefix_from_disk,
                    shared_prefill_tokens: 0,
                    shared_prefill_secs: 0.0,
                    shared_prefill_cached_tokens: None,
                    shared_prefill_pool_delta: PoolStats::default(),
                    wave_prefill_tokens: 0,
                    wave_prefill_secs: 0.0,
                    scalar_prefill_tokens: if spec.max_tokens == 0 {
                        0
                    } else {
                        res.prompt_tokens
                    },
                    scalar_prefill_secs: res.prefill_secs,
                    decode_secs: res.decode_secs,
                    spec_stats: res.spec_stats,
                    wave_id: idx + 1,
                    pool_stats_start,
                    pool_stats: self.pool_stats(),
                    native_batched: false,
                };
                let _ = on_event(BatchEvent::BranchDone {
                    seq_idx: idx,
                    result: &seq_res,
                });
                results.push(seq_res);
            }
            let agg = aggregate_batch_metrics(&results);
            return Ok(SharedPrefixBatchResult {
                seqs: results,
                shared_prefix_tokens: prefix_len,
                prefill_tokens: agg.prefill_tokens,
                prefix_cached_tokens: agg.prefix_cached_tokens.min(prefix_len),
                prefix_from_disk: agg.prefix_from_disk,
                prefill_secs: agg.prefill_secs,
                decode_secs: agg.decode_secs,
                native_batched: agg.native_batched,
                wave_count: executed_waves,
            });
        }

        let t_pf = Instant::now();
        let prefill_pool_start = self.pool_stats();
        let (first_logits, prefix_cached_tokens, prefix_from_disk) =
            self.prefill_prompt_cached(req.shared_prefix_tokens, req.shared_vision_spans)?;
        let prefill_secs = t_pf.elapsed().as_secs_f64();
        let shared_prefill_pool_delta = pool_stats_delta(self.pool_stats(), prefill_pool_start);

        let eos_id = self.cfg.eos_token_id;
        let is_stop = |tok: i32| tok == eos_id || tok == 199999;

        struct BranchState<'a> {
            orig_idx: usize,
            spec: BatchSeqSpec<'a>,
            rng_state: u64,
            generated: Vec<i32>,
            finish_reason: &'static str,
            suffix_consumed: usize,
            pending_first_tok: Option<i32>,
            next_input_tok: i32,
            pos: usize,
            suffix_written: usize,
            executed_steps: usize,
            done: bool,
        }

        let mut branches: Vec<BranchState<'_>> = req
            .seqs
            .iter()
            .enumerate()
            .map(|(orig_idx, &spec)| BranchState {
                orig_idx,
                spec,
                rng_state: spec.seed ^ 0x9E37_79B9_7F4A_7C15u64,
                generated: Vec::with_capacity(spec.max_tokens.min(4096)),
                finish_reason: "length",
                suffix_consumed: 0,
                pending_first_tok: None,
                next_input_tok: 0,
                pos: prefix_len,
                suffix_written: 0,
                executed_steps: 0,
                done: false,
            })
            .collect();
        let mut finalized: Vec<Option<BatchSeqResult>> = vec![None; req.seqs.len()];

        let finalize_branch = |br: &mut BranchState<'_>,
                               wave_prefill_tokens: usize,
                               wave_prefill_secs: f64,
                               branch_decode_secs: f64,
                               wave_id: usize,
                               native_batched: bool,
                               pool_range: (PoolStats, PoolStats),
                               finalized: &mut [Option<BatchSeqResult>],
                               on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool| {
            let res = BatchSeqResult {
                generated_tokens: std::mem::take(&mut br.generated),
                finish_reason: br.finish_reason,
                prompt_tokens: prefix_len + br.spec.suffix_tokens.len(),
                prefix_cached_tokens,
                prefix_from_disk,
                executed_steps: br.executed_steps,
                shared_prefill_tokens: prefix_len,
                shared_prefill_secs: prefill_secs,
                shared_prefill_cached_tokens: Some(prefix_cached_tokens),
                shared_prefill_pool_delta,
                wave_prefill_tokens,
                wave_prefill_secs,
                scalar_prefill_tokens: 0,
                scalar_prefill_secs: 0.0,
                decode_secs: branch_decode_secs,
                spec_stats: SpecDecodeStats::default(),
                wave_id,
                pool_stats_start: pool_range.0,
                pool_stats: pool_range.1,
                native_batched,
            };
            let idx = br.orig_idx;
            finalized[idx] = Some(res);
            br.done = true;
            let _ = on_event(BatchEvent::BranchDone {
                seq_idx: idx,
                result: finalized[idx].as_ref().unwrap(),
            });
        };

        // Complete zero-wave branches right away; defer emitting the first token of multi-token
        // empty-suffix branches until their wave workspace is admitted so a dynamic low-VRAM
        // fallback can execute cleanly via scalar `generate_stream` with zero duplicate tokens.
        for br in &mut branches {
            if br.spec.max_tokens == 0 {
                br.finish_reason = "length";
                finalize_branch(br, 0, 0.0, 0.0, 0, false, (PoolStats::default(), PoolStats::default()), &mut finalized, on_event);
                continue;
            }
            if br.spec.suffix_tokens.is_empty() {
                let dice_seed = if br.spec.seed == 0 {
                    0x9E37_79B9_7F4A_7C15u64
                } else {
                    br.spec.seed
                };
                let tok = if let Some(dcfg) =
                    crate::dice::dice_config(dice_seed, br.spec.temperature, br.spec.top_p)
                {
                    dice_sample_host_f32(
                        &first_logits,
                        self.cfg.unpadded_vocab_size,
                        dcfg.seed,
                        req.shared_prefix_tokens.len() as u64,
                        dcfg.temperature,
                        dcfg.top_p,
                        0.0,
                    )
                } else {
                    sample_logits(
                        &first_logits,
                        br.spec.temperature,
                        br.spec.top_p,
                        &mut br.rng_state,
                    )
                };
                if is_stop(tok) {
                    br.finish_reason = "stop";
                    finalize_branch(br, 0, 0.0, 0.0, 0, false, (PoolStats::default(), PoolStats::default()), &mut finalized, on_event);
                } else if br.spec.max_tokens <= 1 || br.pos >= self.max_ctx {
                    br.generated.push(tok);
                    let keep = on_event(BatchEvent::Token {
                        seq_idx: br.orig_idx,
                        token: tok,
                    });
                    br.finish_reason = if keep { "length" } else { "stop" };
                    finalize_branch(br, 0, 0.0, 0.0, 0, false, (PoolStats::default(), PoolStats::default()), &mut finalized, on_event);
                } else {
                    br.pending_first_tok = Some(tok);
                }
            }
        }

        let pending_indices: Vec<usize> = branches
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.done)
            .map(|(i, _)| i)
            .collect();

        let mut wave_count = 0usize;
        let mut next_metric_wave_id = 0usize;
        let mut live_at_prefix = true;
        if !pending_indices.is_empty() {
            let mut cursor = 0usize;
            while cursor < pending_indices.len() {
                let rem = &pending_indices[cursor..];
                let (free_vram, _) = self.ctx.mem_info()?;
                let budget = free_vram.saturating_sub(256 << 20);
                let hard_floor = free_vram.saturating_sub(64 << 20);
                let max_ctx = self.max_ctx;
                let calc_wave_max = |wb: usize| -> usize {
                    rem[..wb]
                        .iter()
                        .map(|&bi| {
                            let br = &branches[bi];
                            let init_gen =
                                br.generated.len() + usize::from(br.pending_first_tok.is_some());
                            branch_max_suffix_steps(
                                prefix_len,
                                br.spec.suffix_tokens.len(),
                                br.spec.max_tokens,
                                init_gen,
                                max_ctx,
                            )
                        })
                        .max()
                        .unwrap_or(1)
                };
                let mut wave_b = rem.len().min(MAX_SHARED_PREFIX_BATCH);
                let peak_est = loop {
                    let needed = calc_wave_max(wave_b);
                    let extra_log = if self.scratch.logits_f32.len() < wave_b * vocab * 4 {
                        wave_b * vocab * 4
                    } else {
                        0
                    };
                    let est = inkling2_wave_peak_vram_bytes(
                        wave_b,
                        needed,
                        swa_win,
                        sconv_per_slot,
                        global_kv_per_slot_tok,
                        local_kv_per_slot_tok,
                        extra_log,
                    );
                    if wave_b == 1 || est <= budget {
                        break est;
                    }
                    wave_b -= 1;
                };

                // Reserve the admitted wave's FULL suffix KV capacity upfront inside the OOM backoff
                // loop (halving `wave_b` down to 1, then falling back to zero-extra-VRAM scalar
                // generation) BEFORE any first token of this wave is emitted -> zero mid-stream
                // reallocation/growth OOM is possible once a wave starts streaming!
                let wave_pool_start = self.pool_stats();
                let mut wave_restore_tokens = 0usize;
                let mut wave_restore_secs = 0.0f64;
                let alloc_outcome = if wave_b == 1 && peak_est > hard_floor {
                    WaveAllocOutcome::FallbackScalar
                } else {
                    if !live_at_prefix {
                        let t_restore = Instant::now();
                        let _ = self.prefill_prompt_cached(
                            req.shared_prefix_tokens,
                            req.shared_vision_spans,
                        )?;
                        wave_restore_secs = t_restore.elapsed().as_secs_f64();
                        wave_restore_tokens = prefix_len;
                        live_at_prefix = true;
                    }
                    let ctx_ref = &self.ctx;
                    let stream_ref = &self.stream;
                    let caches_ref = &self.caches;
                    let visits_ref = &self.visits;
                    let is_local_ref = &self.cfg.is_local;
                    let scratch_logits_len = self.scratch.logits_f32.len();
                    alloc_wave_with_oom_backoff(wave_b, |wb| {
                        let full_gcap = calc_wave_max(wb).max(1);
                        let full_lcap = inkling2_local_suffix_cap(full_gcap, swa_win);
                        let need_extra_logits = scratch_logits_len < wb * vocab * 4;
                        let res = Inkling2BatchWorkspace::alloc(
                            ctx_ref,
                            stream_ref,
                            caches_ref,
                            visits_ref,
                            is_local_ref,
                            wb,
                            full_gcap,
                            full_lcap,
                            kv_row_bytes,
                            vocab,
                            need_extra_logits,
                        );
                        if res.is_err() {
                            let _ = stream_ref.synchronize();
                        }
                        res
                    })?
                };

                next_metric_wave_id += 1;
                let this_wave_id = next_metric_wave_id;
                let mut ws = match alloc_outcome {
                    WaveAllocOutcome::Allocated { ws, wave_b: wb } => {
                        wave_b = wb;
                        ws
                    }
                    WaveAllocOutcome::FallbackScalar => {
                        let bi = rem[0];
                        let orig_idx = branches[bi].orig_idx;
                        let spec = branches[bi].spec;
                        let owned_prompt: Vec<i32>;
                        let prompt_slice: &[i32] = if spec.suffix_tokens.is_empty() {
                            req.shared_prefix_tokens
                        } else {
                            owned_prompt = [req.shared_prefix_tokens, spec.suffix_tokens].concat();
                            &owned_prompt
                        };
                        let gen_req = GenerateRequest {
                            prompt_tokens: prompt_slice,
                            vision_spans: req.shared_vision_spans,
                            max_tokens: spec.max_tokens,
                            max_drafts: req.max_drafts,
                            conf_threshold: req.conf_threshold,
                            temperature: spec.temperature,
                            top_p: spec.top_p,
                            min_p: spec.min_p,
                            seed: spec.seed,
                            fwd_opts: req.fwd_opts,
                        };
                        wave_count += 1;
                        let res = match self.generate_stream(&gen_req, &mut |tok| {
                            on_event(BatchEvent::Token {
                                seq_idx: orig_idx,
                                token: tok,
                            })
                        }) {
                            Ok(r) => r,
                            Err(e) => {
                                self.live_state_valid = false;
                                return Err(e);
                            }
                        };
                        live_at_prefix = false;
                        let seq_res = BatchSeqResult {
                            executed_steps: res.decode_steps,
                            generated_tokens: res.generated_tokens,
                            finish_reason: res.finish_reason,
                            prompt_tokens: res.prompt_tokens,
                            prefix_cached_tokens,
                            prefix_from_disk,
                            shared_prefill_tokens: prefix_len,
                            shared_prefill_secs: prefill_secs,
                            shared_prefill_cached_tokens: Some(prefix_cached_tokens),
                            shared_prefill_pool_delta,
                            wave_prefill_tokens: wave_restore_tokens,
                            wave_prefill_secs: wave_restore_secs,
                            scalar_prefill_tokens: if spec.max_tokens == 0 {
                                0
                            } else {
                                res.prompt_tokens
                            },
                            scalar_prefill_secs: res.prefill_secs,
                            decode_secs: res.decode_secs,
                            spec_stats: res.spec_stats,
                            wave_id: this_wave_id,
                            pool_stats_start: wave_pool_start,
                            pool_stats: self.pool_stats(),
                            native_batched: false,
                        };
                        finalized[orig_idx] = Some(seq_res);
                        branches[bi].done = true;
                        let _ = on_event(BatchEvent::BranchDone {
                            seq_idx: orig_idx,
                            result: finalized[orig_idx].as_ref().unwrap(),
                        });
                        cursor += 1;
                        continue;
                    }
                };

                let wave_slice = &rem[..wave_b];

                // Emit deferred first tokens ONLY after `ws` is allocated!
                let mut active: Vec<(i32, usize)> = Vec::with_capacity(wave_b);
                for (slot, &bi) in wave_slice.iter().enumerate() {
                    let br = &mut branches[bi];
                    if let Some(tok) = br.pending_first_tok.take() {
                        br.generated.push(tok);
                        let keep = on_event(BatchEvent::Token {
                            seq_idx: br.orig_idx,
                            token: tok,
                        });
                        if !keep {
                            br.finish_reason = "stop";
                            finalize_branch(
                                br,
                                wave_restore_tokens,
                                wave_restore_secs,
                                0.0,
                                this_wave_id,
                                false,
                                (wave_pool_start, self.pool_stats()),
                                &mut finalized,
                                on_event,
                            );
                            continue;
                        }
                        br.next_input_tok = tok;
                    }
                    active.push((slot as i32, bi));
                }

                if !active.is_empty() {
                    wave_count += 1;
                }
                let t_wave = Instant::now();

                let mut step_toks = Vec::with_capacity(wave_b);
                let mut step_slots = Vec::with_capacity(wave_b);
                let mut step_pos = Vec::with_capacity(wave_b);
                let mut step_sidx = Vec::with_capacity(wave_b);
                let mut step_slen = Vec::with_capacity(wave_b);
                let mut needs_logits_mask = Vec::with_capacity(wave_b);

                let wave_res: Result<(), Box<dyn Error>> = (|| {
                    while !active.is_empty() {
                        let max_next_len = active
                            .iter()
                            .map(|&(_, bi)| branches[bi].suffix_written + 1)
                            .max()
                            .unwrap_or(1);
                        let min_pos = active
                            .iter()
                            .map(|&(_, bi)| branches[bi].pos)
                            .min()
                            .unwrap_or(prefix_len);

                        step_toks.clear();
                        step_slots.clear();
                        step_pos.clear();
                        step_sidx.clear();
                        step_slen.clear();
                        needs_logits_mask.clear();

                        let mut any_needs_logits = false;
                        let mut all_greedy = true;
                        for &(slot, bi) in &active {
                            let br = &branches[bi];
                            let (in_tok, needs_l) =
                                if br.suffix_consumed < br.spec.suffix_tokens.len() {
                                    (
                                        br.spec.suffix_tokens[br.suffix_consumed],
                                        br.suffix_consumed + 1 == br.spec.suffix_tokens.len(),
                                    )
                                } else {
                                    (br.next_input_tok, true)
                                };
                            if needs_l {
                                any_needs_logits = true;
                                if !crate::dice::is_effective_greedy(br.spec.temperature, br.spec.top_p) {
                                    all_greedy = false;
                                }
                            }
                            step_toks.push(in_tok);
                            step_slots.push(slot);
                            step_pos.push(br.pos as i32);
                            step_sidx.push(br.suffix_written as i32);
                            step_slen.push((br.suffix_written + 1) as i32);
                            needs_logits_mask.push(needs_l);
                        }

                        let is_decode_step = active.iter().all(|&(_, bi)| {
                            let br = &branches[bi];
                            br.suffix_consumed == br.spec.suffix_tokens.len()
                        });
                        self.forward_batch_step(
                            &mut ws,
                            &step_toks,
                            &step_slots,
                            &step_pos,
                            &step_sidx,
                            &step_slen,
                            prefix_len,
                            max_next_len,
                            min_pos,
                            any_needs_logits,
                            all_greedy,
                            is_decode_step,
                        )?;

                        let mut next_active = Vec::with_capacity(active.len());
                        for (row_i, &(slot, bi)) in active.iter().enumerate() {
                            let br = &mut branches[bi];
                            br.pos += 1;
                            br.suffix_written += 1;
                            br.executed_steps += 1;
                            if br.suffix_consumed < br.spec.suffix_tokens.len() {
                                br.suffix_consumed += 1;
                            }
                            if !needs_logits_mask[row_i] {
                                next_active.push((slot, bi));
                                continue;
                            }
                            let tok = if all_greedy {
                                if let Some(ref mut bl) = ws.extra_logits {
                                    bl.h_argmax.as_i32_mut()[row_i]
                                } else {
                                    self.scratch.h_argmax.as_i32_mut()[row_i]
                                }
                            } else {
                                let logits = &ws.h_logits_tmp[row_i * vocab..(row_i + 1) * vocab];
                                sample_logits(
                                    logits,
                                    br.spec.temperature,
                                    br.spec.top_p,
                                    &mut br.rng_state,
                                )
                            };
                            if is_stop(tok) {
                                br.finish_reason = "stop";
                                finalize_branch(
                                    br,
                                    wave_restore_tokens,
                                    wave_restore_secs,
                                    t_wave.elapsed().as_secs_f64(),
                                    this_wave_id,
                                    true,
                                    (wave_pool_start, self.pool_stats()),
                                    &mut finalized,
                                    on_event,
                                );
                            } else {
                                br.generated.push(tok);
                                let keep = on_event(BatchEvent::Token {
                                    seq_idx: br.orig_idx,
                                    token: tok,
                                });
                                if !keep {
                                    br.finish_reason = "stop";
                                    finalize_branch(
                                        br,
                                        wave_restore_tokens,
                                        wave_restore_secs,
                                        t_wave.elapsed().as_secs_f64(),
                                        this_wave_id,
                                        true,
                                        (wave_pool_start, self.pool_stats()),
                                        &mut finalized,
                                        on_event,
                                    );
                                } else if br.generated.len() >= br.spec.max_tokens
                                    || br.pos >= self.max_ctx
                                {
                                    br.finish_reason = "length";
                                    finalize_branch(
                                        br,
                                        wave_restore_tokens,
                                        wave_restore_secs,
                                        t_wave.elapsed().as_secs_f64(),
                                        this_wave_id,
                                        true,
                                        (wave_pool_start, self.pool_stats()),
                                        &mut finalized,
                                        on_event,
                                    );
                                } else {
                                    br.next_input_tok = tok;
                                    next_active.push((slot, bi));
                                }
                            }
                        }
                        active = next_active;
                    }
                    Ok(())
                })();

                // Always drain GPU stream before releasing ephemeral workspace buffers!
                let _ = self.stream.synchronize();
                drop(ws);
                wave_res?;
                cursor += wave_b;
            }
        }
        let seqs: Vec<BatchSeqResult> = finalized
            .into_iter()
            .map(|opt| opt.expect("every batch branch must be finalized"))
            .collect();
        let agg = aggregate_batch_metrics(&seqs);
        Ok(SharedPrefixBatchResult {
            seqs,
            shared_prefix_tokens: prefix_len,
            prefill_tokens: agg.prefill_tokens,
            prefix_cached_tokens: agg.prefix_cached_tokens.min(prefix_len),
            prefix_from_disk: agg.prefix_from_disk,
            prefill_secs: agg.prefill_secs,
            decode_secs: agg.decode_secs,
            native_batched: agg.native_batched,
            wave_count,
        })
    }
}

/// Plan shared-prefix KV layout across full-context vs sliding-window visits:
/// when `swa_win == 0`, local layers have no sliding window so ALL visits use full `max_ctx` KV.
fn inkling2_shared_kv_plan(
    max_rows: usize,
    swa_win: usize,
    n_global_visits: usize,
    n_local_visits: usize,
) -> (usize, usize, usize) {
    if swa_win > 0 {
        ((swa_win + max_rows).max(2048), n_global_visits, n_local_visits)
    } else {
        (0, n_global_visits + n_local_visits, 0)
    }
}

/// Effective local-layer suffix KV ring capacity: `swa_win == 0` disables sliding-window clamping,
/// so local layers need full `global_cap` capacity to avoid overwriting earlier suffix KV rows.
fn inkling2_local_suffix_cap(global_cap: usize, swa_win: usize) -> usize {
    if swa_win > 0 {
        global_cap.min(swa_win).max(1)
    } else {
        global_cap.max(1)
    }
}

#[allow(clippy::too_many_arguments)]
fn inkling2_wave_peak_vram_bytes(
    wave_b: usize,
    wave_max_needed: usize,
    swa_win: usize,
    sconv_per_slot: usize,
    global_kv_per_slot_tok: usize,
    local_kv_per_slot_tok: usize,
    extra_logits_bytes: usize,
) -> usize {
    let local_max = inkling2_local_suffix_cap(wave_max_needed, swa_win);
    let per_slot = sconv_per_slot
        .saturating_add(wave_max_needed.saturating_mul(global_kv_per_slot_tok))
        .saturating_add(local_max.saturating_mul(local_kv_per_slot_tok));
    wave_b
        .saturating_mul(per_slot)
        .saturating_add(extra_logits_bytes)
        .saturating_add(16 << 20)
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
    if crate::dice::is_effective_greedy(temperature, top_p) {
        return argmax_logits(logits);
    }
    let dist = build_top_p_dist(logits, temperature, top_p);
    sample_dist(&dist, rng_state)
}

/// Choose which RAM prefix snapshot slot to evict when inserting `(new_tokens, new_vision)`.
///
/// Only on turn-end insertions (`is_turn_end == true`): when `entries` holds >= 2 strict prefixes
/// of the incoming turn-end snapshot (e.g. both the current turn's pre-final branching prefix `N-1`
/// and full prompt `N` when saving `N+K` with `prefix_slots == 2`), evict the longest strict
/// prefix (`N`) so the branching pre-final prefix (`N-1`) survives alongside `N+K`. For non-turn-end
/// inserts (pre-final and full-prompt snapshots), evict the least-recently-used oldest slot (`0`)
/// so multi-turn sequences (`20, 21, 28, 40, 41, 48`) always end at `[pre_final_t, turn_end_t]`.
fn select_inkling_ram_evict_idx(
    entries: &[(&[i32], &[VisionSpanKey])],
    new_tokens: &[i32],
    new_vision: &[VisionSpanKey],
    is_turn_end: bool,
) -> usize {
    if !is_turn_end {
        return 0;
    }
    let mut strict_prefixes: Vec<(usize, usize)> = Vec::new();
    for (i, &(toks, vis)) in entries.iter().enumerate() {
        let n = toks.len();
        if n < new_tokens.len()
            && new_tokens.starts_with(toks)
            && vision_prefix_keys_compatible(n, vis, new_vision)
        {
            strict_prefixes.push((i, n));
        }
    }
    if strict_prefixes.len() >= 2 {
        strict_prefixes
            .into_iter()
            .max_by_key(|&(_, n)| n)
            .map_or(0, |(i, _)| i)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omitted_loop_config_uses_model_type_defaults() {
        let dir = std::env::temp_dir().join(format!("m3tis-inkling-loop-defaults-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        for (config, has_loop) in [
            (r#"{"model_type":"inkling2_loop","num_hidden_layers":24}"#, true),
            (r#"{"model_type":"inkling2_loop","text_config":{"num_hidden_layers":24}}"#, true),
            (r#"{"num_hidden_layers":24}"#, true),
            (r#"{"model_type":"inkling2","num_hidden_layers":48}"#, false),
            (r#"{"text_config":{"model_type":"inkling2_text","num_hidden_layers":48}}"#, false),
        ] {
            fs::write(dir.join("config.json"), config).unwrap();
            let cfg = Inkling2Config::from_ckpt_dir(&dir).unwrap();
            assert_eq!(cfg.has_loop(), has_loop, "{config}");
            assert_eq!(cfg.visits().len(), 48, "{config}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn inkling2_ram_evict_retains_pre_final_branch_prefix_across_turn_end_with_two_slots() {
        let push = |slots: &mut Vec<(Vec<i32>, Vec<VisionSpanKey>)>,
                    toks: Vec<i32>,
                    is_turn_end: bool| {
            if slots.len() >= 2 {
                let refs: Vec<(&[i32], &[VisionSpanKey])> =
                    slots.iter().map(|(t, v)| (t.as_slice(), v.as_slice())).collect();
                let ev = select_inkling_ram_evict_idx(&refs, &toks, &[], is_turn_end);
                slots.remove(ev);
            }
            slots.push((toks, Vec::new()));
        };

        let mut slots: Vec<(Vec<i32>, Vec<VisionSpanKey>)> = Vec::new();
        // Turn 1: pre-final (20), full prompt (21), turn-end (28) -> [20, 28]
        push(&mut slots, (0..20).collect(), false);
        push(&mut slots, (0..21).collect(), false);
        push(&mut slots, (0..28).collect(), true);
        assert_eq!(
            slots.iter().map(|(t, _)| t.len()).collect::<Vec<_>>(),
            vec![20, 28]
        );

        // Turn 2 continuation: pre-final (40), full prompt (41), turn-end (48) -> [40, 48]
        push(&mut slots, (0..40).collect(), false);
        push(&mut slots, (0..41).collect(), false);
        push(&mut slots, (0..48).collect(), true);
        assert_eq!(
            slots.iter().map(|(t, _)| t.len()).collect::<Vec<_>>(),
            vec![40, 48],
            "Turn 2 must retain Turn 2's pre-final (40) alongside turn-end (48)"
        );

        // Branching at Turn 2's final prompt token (index 40) hits the 40-token prefix!
        let mut divergent: Vec<i32> = (0..40).collect();
        divergent.push(9999);
        let best_hit = slots
            .iter()
            .filter(|(t, _)| t.len() < divergent.len() && divergent.starts_with(t))
            .map(|(t, _)| t.len())
            .max();
        assert_eq!(best_hit, Some(40));
    }

    #[test]
    fn inkling2_local_suffix_cap_preserves_full_capacity_when_sliding_window_is_zero() {
        // swa_win == 0 disables sliding-window clamping -> must reserve full global_cap, never 1.
        assert_eq!(inkling2_local_suffix_cap(128, 0), 128);
        assert_eq!(inkling2_local_suffix_cap(2048, 0), 2048);
        assert_eq!(inkling2_local_suffix_cap(0, 0), 1);
        // Active sliding window caps local suffix ring at swa_win.
        assert_eq!(inkling2_local_suffix_cap(2048, 1024), 1024);
        assert_eq!(inkling2_local_suffix_cap(64, 1024), 64);

        let est_zero_win = inkling2_wave_peak_vram_bytes(2, 128, 0, 1024, 512, 2048, 0);
        let est_unclamped = (16 << 20) + 2 * (1024 + 128 * 512 + 128 * 2048);
        assert_eq!(est_zero_win, est_unclamped);

        // Shared prefix KV plan also routes all visits to full-context KV when swa_win == 0.
        assert_eq!(inkling2_shared_kv_plan(256, 0, 8, 40), (0, 48, 0));
        assert_eq!(inkling2_shared_kv_plan(256, 1024, 8, 40), (2048, 8, 40));
    }

    #[test]
    #[ignore]
    fn s2_eviction_boundary_full_logits_parity_gpu() {
        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let ckpt = Path::new("/home/riels/models/Inkling-2-Mini-M3TiS-v2");
        let drafter = Path::new("/home/riels/models/Inkling-2-Mini-DFlash2");
        assert!(
            ckpt.is_dir(),
            "missing required GPU parity checkpoint: {}",
            ckpt.display()
        );
        assert!(
            drafter.is_dir(),
            "missing required GPU parity drafter: {}",
            drafter.display()
        );
        let toks_2240: Vec<i32> = (0..2240).map(|i| ((i * 131 + 17) % 10000) + 100).collect();
        let mut toks_2241 = toks_2240.clone();
        toks_2241.push(4242);

        let tiered = TieredKvConfig {
            cold_fmt: ColdKvFormat::WhtQ4,
            n_sink: 64,
            hot_window: 2048,
            flush_block: 128,
            ..TieredKvConfig::default()
        };
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_owned());
        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let cdir = CleanupDir(
            PathBuf::from(&home).join(format!(
                ".cache/m3tis/s2_logit_parity_inkling_{}_{}",
                std::process::id(),
                uniq
            )),
        );

        let opts = LoadOptions {
            ram_gib: 1.0,
            max_ctx: 8192,
            max_chunk_rows: 256,
            tiered_kv: tiered,
            drafter_dir: Some(drafter.to_path_buf()),
            prefix_cache_slots: 0,
            prefix_cache_dir: Some(cdir.0.clone()),
            ..Default::default()
        };
        let ctx = CudaContext::new(0).expect("cuda ctx");
        let mut eng = Inkling2LoopEngine::load(&ctx, ckpt, &opts).expect("load inkling2");

        let saved_disk = eng.prefix_disk.take();
        let (cold_a, c0, d0) = eng.prefill_prompt_cached(&toks_2241, &[]).expect("cold A");
        assert_eq!((c0, d0), (0, false));
        eng.reset_state().expect("reset");
        let (cold_b, c1, d1) = eng.prefill_prompt_cached(&toks_2241, &[]).expect("cold B");
        assert_eq!((c1, d1), (0, false));

        eng.prefix_disk = saved_disk;
        eng.reset_state().expect("reset");
        let (_seed_l, cs, ds) = eng.prefill_prompt_cached(&toks_2240, &[]).expect("seed 2240");
        assert_eq!((cs, ds), (0, false));
        eng.reset_state().expect("reset");
        let (res_l, cr, dr) = eng.prefill_prompt_cached(&toks_2241, &[]).expect("resumed 2240+1");
        assert_eq!((cr, dr), (2240, true));

        let stats = |a: &[f32], b: &[f32]| -> (f32, f32, i32, i32) {
            assert_eq!(a.len(), b.len(), "logit length mismatch");
            assert!(!a.is_empty(), "empty logits");
            let mut max_d = 0.0f32;
            let mut sum_sq = 0.0f64;
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "non-finite logit at idx {i}: cold={x}, other={y}"
                );
                let d = (x - y).abs();
                if d > max_d {
                    max_d = d;
                }
                sum_sq += (d as f64) * (d as f64);
            }
            let rmse = (sum_sq / a.len() as f64).sqrt() as f32;
            assert!(max_d.is_finite() && rmse.is_finite(), "non-finite error metrics");
            (max_d, rmse, argmax_logits(a), argmax_logits(b))
        };
        let (ab_max, ab_rmse, ab_t1, ab_t2) = stats(&cold_a, &cold_b);
        let (ar_max, ar_rmse, ar_t1, ar_t2) = stats(&cold_a, &res_l);
        println!(
            "[S2 FULL LOGITS] Inkling-2-Mini + DFlash2:\n  coldA vs coldB : max_abs={ab_max:.6} rmse={ab_rmse:.6} top1=({ab_t1},{ab_t2})\n  coldA vs resume: max_abs={ar_max:.6} rmse={ar_rmse:.6} top1=({ar_t1},{ar_t2})"
        );
        assert!(ar_max <= 1e-4, "Inkling-2 S2 boundary logit max_abs_diff {ar_max} > 1e-4");
        assert_eq!(ar_t1, ar_t2);
    }
}
