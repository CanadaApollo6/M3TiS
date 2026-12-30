//! Clean-room M3TiS Qwen3.5 / Qwen3.8 (`Qwen3.8-27B` Dense, `Ornith-1.5-35B-A3B`, `122B`, `397B` MoE) engine on `sm_86`.
//!
//! Dynamically parameterized from `config.json` (`text_config`) — zero hardcoded model dimensions:
//! - Hybrid 3:1 GatedDeltaNet (`linear_attention`) + Gated GQA (`full_attention`, partial RoPE)
//! - Dense SwiGLU MLP (`qwen3_5`, e.g. `Qwen3.8-27B`) OR EXL3 `mul1`/`mcg` routed MoE (`qwen3_5_moe`)
//!   - 100% VRAM-resident CUDA Driver Graph fast path for Dense (`27B`) and small MoE (`35B`)
//!   - 2-tier/3-tier streaming decode + Expert-Major flat-tile prefill for larger MoE (`122B`, `397B`)
//! - On-GPU chunked EXL3->BF16 -> optional PEFT LoRA GPU fusion -> Q4/Q3 (`gs=64`) weight packing
//! - PEFT LoRA on native EXL3 projections as unmerged side-branches, plus full router / shared-gate overrides
//! - Shared Tiered WHT-Q4 / INT8 / BF16 KV cache (`head_dim = 256`) for 64K-128K context on 24 GB GPUs
//! - Host-RAM `embed_tokens` supporting BF16, F16, grouped INT4 (`vllm-quantpack`), and INT8
//! - Exact multi-slot in-RAM prefix cache (system boundary + prompt + turn continuation)
//! - Zero-copy speculative verification hooks (`forward_chunk` + `commit_verify`) for DFlash v1 / DFlash2

use crate::dflash_gen::DFlashGenDrafter;
use crate::engine::{
    aggregate_batch_metrics, alloc_wave_with_oom_backoff, branch_max_suffix_steps,
    pool_stats_delta, BatchEvent, BatchSeqResult, BatchSeqSpec, ChatTemplateKind, EngineHealth,
    GenerateRequest, InferenceEngine, LoadOptions, ModelArch, SharedPrefixBatchRequest,
    SharedPrefixBatchResult, WaveAllocOutcome, MAX_SHARED_PREFIX_BATCH,
};
use crate::glm53::{DenseExl3Mode, ForwardOpts, GenerateResult, LoadSummary, SpecDecodeStats};
use crate::hybridspec::{hybridspec_enabled, hybridspec_wy_enabled, HybridSpecController, VerifyCostTier};
use crate::prefix_disk::{
    digest_pack_identity, fnv1a_u64, max_bytes_from_gib, read_blob, read_f32_vec, read_i32_le,
    read_tiered_kv_snapshot, read_u16_vec, read_u32_le, read_u64_le, read_u8, write_blob,
    write_f32_slice, write_i32_le, write_tiered_kv_snapshot, write_u16_slice, write_u32_le,
    write_u64_le, write_u8, DiskEngineKind, DiskPrefixMeta, DiskPrefixStore, PayloadReader,
    MAX_DISK_BLOB_BYTES,
};
use crate::rt_lora::{check_lora_shape, RtLora};
use crate::vision::qwen3_vl::compute_qwen3_mrope_positions;
use crate::vision::{
    bf16_to_f32, detect_vision_spec, encode_images_on_demand, validate_vision_span_keys,
    validate_vision_spans, vision_prefix_keys_compatible, EncodedImage, VisionEmbedSpan,
    VisionSpanKey, VisionSpec,
};
use crate::weight_cache::{
    compute_weight_fingerprint, is_cache_data_error, PinnedUploader, WeightCacheReader,
    WeightCacheStore, WeightCacheWriter, WeightEntryKind,
};
use m3tis_cache::cpu_mul1::{Batch, CpuMul1Engine, CpuMul1Job, Guard, MAX_JOBS};
use m3tis_cache::cpu_mxfp4::Miss;
use m3tis_cache::scales::{Exl3ScaleBank, PF_SCALE_SLOTS};
use m3tis_cache::{PoolStats, TieredExpertPool, PF_RING_BUFS, PF_WAVE_SLOTS};
use m3tis_cuda::ark_gdn::{
    ArkGdnForceMode, ArkGdnLayerState, ArkGdnLayerWeights, ArkGdnOps, ArkGdnParams, ArkGdnScratch,
    ArkGdnVerifyBufs,
};
use m3tis_cuda::dice::{dice_sample_host_f32, DiceOpsKernels};
use m3tis_cuda::exl3::{
    Codebook, Exl3ExpertsView, Exl3MoeKernels, Exl3MoeScratch, Exl3PrefillScratch, InputDType, MoePart,
};
use m3tis_cuda::exl3_dense::{Exl3DenseKernels, Exl3DenseScratch, Exl3Weight, M1F_MAX_PROJ};
use m3tis_cuda::linear::{LinearKernels, Q3Weight, Q4Weight};
use m3tis_cuda::qwen35_ops::{GdnCommitLayerDesc, Qwen35Ops};
use m3tis_cuda::tiered_kv::{ColdKvFormat, TieredKvConfig, TieredKvKernels, TieredKvLayer, TieredKvSnapshot};
use m3tis_cuda::{
    CuDevicePtr, CudaContext, CudaGraphExec, DeviceBuf, Event, PinnedHostBuf, RouterRemapKernels, Stream,
};
use m3tis_format::ark_gdn::ArkGdnAdapter;
use m3tis_format::exl3_ref::{f16_to_f32, f32_to_bf16};
use m3tis_format::image::DecodedImage;
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::lora::PeftLoraAdapter;
use m3tis_format::safetensors::{fast_digest_bytes, SafetensorsIndex};
use m3tis_format::{Exl3BlockMap, PackCatalog};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone)]
pub struct Qwen35MoeConfig {
    pub is_dense: bool,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_experts: usize,
    pub k_train: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub rope_theta: f32,
    pub rotary_dim: usize,
    pub mrope_section: [i32; 3],
    pub layer_types: Vec<LayerKind>,
    pub stop_token_ids: Vec<i32>,
    pub prefix: String,
    pub codebook: Codebook,
    pub config_digest: u64,
}

impl Qwen35MoeConfig {
    pub fn from_checkpoint(ckpt_dir: &Path, st: &SafetensorsIndex) -> Result<Self, Box<dyn Error>> {
        let cfg_raw = fs::read(ckpt_dir.join("config.json"))?;
        let config_digest = fast_digest_bytes(0xcbf2_9ce4_8422_2325, &cfg_raw);
        let root = parse_json(&cfg_raw)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_u = |k: &str, def: usize| -> usize {
            tc.get_i64(k)
                .or_else(|| root.get_i64(k))
                .map(|v| v as usize)
                .unwrap_or(def)
        };
        let get_f = |k: &str, def: f32| -> f32 {
            tc.get_f64(k)
                .or_else(|| root.get_f64(k))
                .map(|v| v as f32)
                .unwrap_or(def)
        };

        let prefix = if st
            .tensors
            .contains_key("model.language_model.layers.0.input_layernorm.weight")
        {
            "model.language_model.".to_string()
        } else {
            "model.".to_string()
        };

        let cfg_str = std::str::from_utf8(&cfg_raw)?;
        let arch = crate::engine::detect_model_arch_from_json(cfg_str)?;
        let is_dense = match arch {
            ModelArch::Qwen35Dense => true,
            ModelArch::Qwen35Moe => false,
            other => {
                return Err(format!(
                    "Qwen35MoeModel cannot load architecture '{}' from {}",
                    other.as_str(),
                    ckpt_dir.display()
                )
                .into());
            }
        };

        let num_hidden_layers = get_u("num_hidden_layers", if is_dense { 64 } else { 40 });
        let hidden_size = get_u("hidden_size", if is_dense { 5120 } else { 2048 });
        let intermediate_size = if is_dense {
            get_u("intermediate_size", 17_408)
        } else {
            0
        };
        let num_experts = if is_dense { 0 } else { get_u("num_experts", 256) };
        let num_experts_per_tok = if is_dense { 0 } else { get_u("num_experts_per_tok", 8) };
        let moe_intermediate_size = if is_dense {
            0
        } else {
            get_u("moe_intermediate_size", 512)
        };
        let shared_expert_intermediate_size = if is_dense {
            0
        } else {
            get_u("shared_expert_intermediate_size", moe_intermediate_size)
        };
        let num_attention_heads = get_u("num_attention_heads", if is_dense { 24 } else { 16 });
        let num_key_value_heads = get_u("num_key_value_heads", if is_dense { 4 } else { 2 });
        let head_dim = get_u("head_dim", 256);
        let linear_num_key_heads = get_u("linear_num_key_heads", 16);
        let linear_num_value_heads = get_u("linear_num_value_heads", if is_dense { 48 } else { 32 });
        let linear_key_head_dim = get_u("linear_key_head_dim", 128);
        let linear_value_head_dim = get_u("linear_value_head_dim", 128);
        let linear_conv_kernel_dim = get_u("linear_conv_kernel_dim", 4);
        let rms_norm_eps = get_f("rms_norm_eps", 1e-6);
        let vocab_size = get_u("vocab_size", 248_320);

        let rope_params = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = rope_params
            .and_then(|rp| rp.get_f64("rope_theta"))
            .map(|v| v as f32)
            .unwrap_or_else(|| get_f("rope_theta", 10_000_000.0));
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get_f64("partial_rotary_factor"))
            .map(|v| v as f32)
            .unwrap_or_else(|| get_f("partial_rotary_factor", 0.25));
        let rotary_dim = ((head_dim as f32) * partial_rotary_factor).round() as usize;
        let mut mrope_section = [11i32, 11i32, 10i32];
        if let Some(arr) = rope_params
            .and_then(|rp| rp.get("mrope_section"))
            .and_then(JsonVal::as_arr)
        {
            if arr.len() == 3 {
                for i in 0..3 {
                    if let Some(v) = arr[i].as_i64() {
                        mrope_section[i] = v as i32;
                    }
                }
            }
        }

        let full_attn_interval = get_u("full_attention_interval", 4);
        let layer_types: Vec<LayerKind> = if let Some(arr) = tc.get("layer_types").and_then(JsonVal::as_arr) {
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("full_attention") => LayerKind::FullAttention,
                    _ => LayerKind::LinearAttention,
                })
                .collect()
        } else {
            (0..num_hidden_layers)
                .map(|l| {
                    if (l + 1) % full_attn_interval == 0 {
                        LayerKind::FullAttention
                    } else {
                        LayerKind::LinearAttention
                    }
                })
                .collect()
        };

        // Always include standard Qwen3.5 EOS tokens (<|endoftext|>=248044, <|im_end|>=248046)
        let mut stop_token_ids = vec![248_044i32, 248_046i32];
        for src in [tc.get("eos_token_id"), root.get("eos_token_id")] {
            match src {
                Some(JsonVal::Num(n)) => {
                    let id = *n as i32;
                    if !stop_token_ids.contains(&id) {
                        stop_token_ids.push(id);
                    }
                }
                Some(JsonVal::Arr(arr)) => {
                    for v in arr {
                        if let Some(id) = v.as_i64() {
                            let id = id as i32;
                            if !stop_token_ids.contains(&id) {
                                stop_token_ids.push(id);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // A pruned expert may have no tensors, so expert 0 alone cannot tell.
        let mul1 = |module: String| st.tensors.contains_key(&format!("{prefix}layers.0.mlp.{module}gate_proj.mul1"));
        let codebook = if (0..num_experts).any(|e| mul1(format!("experts.{e}."))) || mul1(String::new()) {
            Codebook::Mul1
        } else {
            Codebook::Mcg
        };

        if head_dim != 256 || linear_key_head_dim != 128 || linear_value_head_dim != 128 || linear_conv_kernel_dim != 4
        {
            return Err(format!(
                "unsupported Qwen3.5 geometry: head_dim={head_dim} lk={linear_key_head_dim} lv={linear_value_head_dim} conv={linear_conv_kernel_dim}"
            )
            .into());
        }

        Ok(Self {
            is_dense,
            num_hidden_layers,
            hidden_size,
            intermediate_size,
            num_experts,
            k_train: num_experts_per_tok,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            rms_norm_eps,
            vocab_size,
            rope_theta,
            rotary_dim,
            mrope_section,
            layer_types,
            stop_token_ids,
            prefix,
            codebook,
            config_digest,
        })
    }

    #[inline]
    pub fn arch(&self) -> ModelArch {
        if self.is_dense {
            ModelArch::Qwen35Dense
        } else {
            ModelArch::Qwen35Moe
        }
    }

    #[inline]
    pub fn ffn_scratch_inter(&self) -> usize {
        if self.is_dense {
            self.intermediate_size
        } else {
            self.shared_expert_intermediate_size
        }
    }

    #[inline]
    pub fn linear_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    #[inline]
    pub fn linear_val_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn linear_qkv_dim(&self) -> usize {
        2 * self.linear_key_dim() + self.linear_val_dim()
    }

    #[inline]
    pub fn is_stop(&self, tok: i32) -> bool {
        self.stop_token_ids.contains(&tok)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WeightPack {
    Bf16,
    Q4,
    Q3,
}

/// Dense projection stored on GPU in affine Q4 (`gs=64`), affine Q3 (`gs=64`), full BF16,
/// native EXL3 trellis (`cp.async` direct kernel), or a logical multi-part stack. `Lora` adds
/// unmerged PEFT deltas to the output of any of these, so an EXL3 base keeps its trellis bits.
enum DenseWeight {
    Q4(Q4Weight),
    Q3(Q3Weight),
    Bf16 { buf: DeviceBuf, n: usize, k: usize },
    Exl3(Exl3Weight),
    Stacked(Vec<DenseWeight>),
    Lora { base: Box<DenseWeight>, parts: Vec<RtLora> },
}

/// What a [`DenseWeight`] may need besides [`LinearKernels`].
#[derive(Clone, Copy, Default)]
struct DenseCtx<'a> {
    exl3: Option<(&'a Exl3DenseKernels, &'a Exl3DenseScratch)>,
    /// FP32 `[rows, rank]` scratch between the two LoRA kernels.
    lora_mid: Option<&'a DeviceBuf>,
}

impl DenseWeight {
    fn vram_bytes(&self) -> usize {
        match self {
            DenseWeight::Q4(w) => w.vram_bytes(),
            DenseWeight::Q3(w) => w.vram_bytes(),
            DenseWeight::Bf16 { buf, .. } => buf.len(),
            DenseWeight::Exl3(w) => w.vram_bytes(),
            DenseWeight::Stacked(parts) => parts.iter().map(DenseWeight::vram_bytes).sum(),
            DenseWeight::Lora { base, parts } => {
                base.vram_bytes() + parts.iter().map(RtLora::vram_bytes).sum::<usize>()
            }
        }
    }

    fn out_dim(&self) -> usize {
        match self {
            DenseWeight::Q4(w) => w.n,
            DenseWeight::Q3(w) => w.n,
            DenseWeight::Bf16 { n, .. } => *n,
            DenseWeight::Exl3(w) => w.n,
            DenseWeight::Stacked(parts) => parts.iter().map(DenseWeight::out_dim).sum(),
            DenseWeight::Lora { base, .. } => base.out_dim(),
        }
    }

    fn record_exl3_signature(&self, h: &mut u64) {
        let mut mix = |tag: u8, n: usize, k: usize, k2: i32, cb: u8| {
            let mut b = [0u8; 22];
            b[0] = tag;
            b[1] = cb;
            b[2..10].copy_from_slice(&(n as u64).to_le_bytes());
            b[10..18].copy_from_slice(&(k as u64).to_le_bytes());
            b[18..22].copy_from_slice(&k2.to_le_bytes());
            *h = fast_digest_bytes(*h, &b);
        };
        match self {
            Self::Bf16 { n, k, .. } => mix(1, *n, *k, 0, 0),
            Self::Q4(w) => mix(2, w.n, w.k, 0, 0),
            Self::Q3(w) => mix(3, w.n, w.k, 0, 0),
            Self::Exl3(w) => mix(4, w.n, w.k, w.k2, w.cb as u8),
            Self::Stacked(parts) => {
                mix(5, parts.len(), 0, 0, 0);
                for p in parts {
                    p.record_exl3_signature(h);
                }
            }
            Self::Lora { base, parts } => {
                mix(6, parts.len(), 0, 0, 0);
                for p in parts {
                    mix(7, p.n, p.col_off, p.rank as i32, 0);
                }
                base.record_exl3_signature(h);
            }
        }
    }

    fn exl3_stats(&self) -> (usize, usize) {
        match self {
            DenseWeight::Exl3(w) => (1, w.k),
            DenseWeight::Stacked(parts) => {
                let mut cnt = 0usize;
                let mut mk = 0usize;
                for p in parts {
                    let (c, k) = p.exl3_stats();
                    cnt += c;
                    mk = mk.max(k);
                }
                (cnt, mk)
            }
            DenseWeight::Lora { base, .. } => base.exl3_stats(),
            _ => (0, 0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        lin: &LinearKernels,
        cx: DenseCtx<'_>,
        stream: &Stream,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> Result<(), Box<dyn Error>> {
        match self {
            DenseWeight::Q4(w) => {
                lin.linear_q4(stream, x_ptr, x_stride, w, out_ptr, out_stride, rows, out_f32)?;
            }
            DenseWeight::Q3(w) => {
                lin.linear_q3(stream, x_ptr, x_stride, w, out_ptr, out_stride, rows, out_f32)?;
            }
            DenseWeight::Bf16 { buf, n, k } => {
                lin.linear_bf16(stream, x_ptr, x_stride, buf.ptr(), out_ptr, out_stride, rows, *n, *k, out_f32)?;
            }
            DenseWeight::Exl3(w) => {
                let (kern, scratch) = cx.exl3.ok_or("Exl3DenseKernels missing for DenseWeight::Exl3")?;
                kern.linear_exl3(stream, scratch, x_ptr, x_stride, w, out_ptr, out_stride, rows, out_f32)?;
            }
            DenseWeight::Stacked(parts) => {
                let elem_bytes = if out_f32 { 4 } else { 2 };
                let mut col_off = 0usize;
                let mut i = 0usize;
                while i < parts.len() {
                    // One-row neighbours that share a width run as one fused launch
                    // (GDN qkv + z, attention k + v, shared gate + up).
                    let fused = match cx.exl3 {
                        Some((_, scratch)) if rows == 1 => Self::fused_run(&parts[i..], scratch),
                        _ => Vec::new(),
                    };
                    if let (Some((kern, scratch)), true) = (cx.exl3, fused.len() > 1) {
                        let mut outs = [0; M1F_MAX_PROJ];
                        for (out, w) in outs.iter_mut().zip(&fused) {
                            *out = out_ptr + (col_off * elem_bytes) as u64;
                            col_off += w.n;
                        }
                        let output = if out_f32 { InputDType::F32 } else { InputDType::Bf16 };
                        kern.linear_multi(stream, scratch, x_ptr, InputDType::Bf16, &fused,
                            &outs[..fused.len()], output, None)?;
                        i += fused.len();
                        continue;
                    }
                    parts[i].forward(
                        lin,
                        cx,
                        stream,
                        x_ptr,
                        x_stride,
                        out_ptr + (col_off * elem_bytes) as u64,
                        out_stride,
                        rows,
                        out_f32,
                    )?;
                    col_off += parts[i].out_dim();
                    i += 1;
                }
            }
            DenseWeight::Lora { base, parts } => {
                base.forward(lin, cx, stream, x_ptr, x_stride, out_ptr, out_stride, rows, out_f32)?;
                let mid = cx.lora_mid.ok_or("LoRA scratch missing for DenseWeight::Lora")?;
                for p in parts {
                    p.add_to(lin, stream, mid, x_ptr, x_stride, out_ptr, out_stride, rows, out_f32)?;
                }
            }
        }
        Ok(())
    }

    /// The leading EXL3 parts that `Exl3DenseKernels::linear_multi` can run in one launch.
    fn fused_run<'a>(parts: &'a [DenseWeight], scratch: &Exl3DenseScratch) -> Vec<&'a Exl3Weight> {
        let mut run: Vec<&Exl3Weight> = Vec::new();
        for part in parts.iter().take(M1F_MAX_PROJ) {
            match part {
                DenseWeight::Exl3(w)
                    if Exl3DenseKernels::fuses(w, scratch)
                        && run.first().is_none_or(|first| first.k == w.k && first.k2 == w.k2) => run.push(w),
                _ => break,
            }
        }
        run
    }

    /// Stack multiple same-K `DenseWeight` matrices vertically into one `[sum(N_i), K]` weight.
    ///
    /// LoRA side-branches move to one outer `Lora`, so the bases still stack and fuse as if they
    /// had none.
    fn stack_rows(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        parts: Vec<DenseWeight>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut bases = Vec::with_capacity(parts.len());
        let mut lora = Vec::new();
        let mut col_off = 0usize;
        for part in parts {
            let n = part.out_dim();
            match part {
                DenseWeight::Lora { base, parts } => {
                    lora.extend(parts.into_iter().map(|p| RtLora { col_off: p.col_off + col_off, ..p }));
                    bases.push(*base);
                }
                other => bases.push(other),
            }
            col_off += n;
        }
        Ok(Self::stack_bases(ctx, stream, bases)?.with_lora(lora))
    }

    /// `self` with `parts` added to its output, or `self` unchanged when there are none.
    fn with_lora(self, parts: Vec<RtLora>) -> Self {
        if parts.is_empty() {
            return self;
        }
        DenseWeight::Lora { base: Box::new(self), parts }
    }

    /// The weight that computes projection `i` of a stack: its own part, or the one packed matrix
    /// that holds them all.
    fn stacked_part(&self, i: usize) -> &DenseWeight {
        match self {
            DenseWeight::Stacked(parts) => &parts[i],
            whole => whole,
        }
    }

    /// One `[sum(N_i), K]` matrix on GPU, or a zero-copy logical `Stacked` list when any part is
    /// native EXL3 or mixed.
    fn stack_bases(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        parts: Vec<DenseWeight>,
    ) -> Result<Self, Box<dyn Error>> {
        assert!(!parts.is_empty());
        if parts.len() == 1 {
            return Ok(parts.into_iter().next().unwrap());
        }
        let all_q4 = parts.iter().all(|p| matches!(p, DenseWeight::Q4(_)));
        let all_q3 = parts.iter().all(|p| matches!(p, DenseWeight::Q3(_)));
        let all_bf16 = parts.iter().all(|p| matches!(p, DenseWeight::Bf16 { .. }));
        if all_q4 {
            let k = match &parts[0] {
                DenseWeight::Q4(w) => w.k,
                _ => unreachable!(),
            };
            let total_n: usize = parts
                .iter()
                .map(|p| match p {
                    DenseWeight::Q4(w) => {
                        assert_eq!(w.k, k);
                        w.n
                    }
                    _ => unreachable!(),
                })
                .sum();
            let qdata = ctx.alloc_device(total_n * (k / 8) * 4)?;
            let scales = ctx.alloc_device(total_n * (k / 64) * 4)?;
            let mut n_off = 0usize;
            for p in &parts {
                if let DenseWeight::Q4(w) = p {
                    stream.dtod_async(qdata.at(n_off * (k / 8) * 4), w.qdata.ptr(), w.qdata.len())?;
                    stream.dtod_async(scales.at(n_off * (k / 64) * 4), w.scales.ptr(), w.scales.len())?;
                    n_off += w.n;
                }
            }
            stream.synchronize()?;
            Ok(DenseWeight::Q4(Q4Weight { qdata, scales, n: total_n, k }))
        } else if all_q3 {
            let k = match &parts[0] {
                DenseWeight::Q3(w) => w.k,
                _ => unreachable!(),
            };
            let total_n: usize = parts
                .iter()
                .map(|p| match p {
                    DenseWeight::Q3(w) => {
                        assert_eq!(w.k, k);
                        w.n
                    }
                    _ => unreachable!(),
                })
                .sum();
            let qdata = ctx.alloc_device(total_n * (k / 64) * 6 * 4)?;
            let scales = ctx.alloc_device(total_n * (k / 64) * 4)?;
            let mut n_off = 0usize;
            for p in &parts {
                if let DenseWeight::Q3(w) = p {
                    stream.dtod_async(qdata.at(n_off * (k / 64) * 6 * 4), w.qdata.ptr(), w.qdata.len())?;
                    stream.dtod_async(scales.at(n_off * (k / 64) * 4), w.scales.ptr(), w.scales.len())?;
                    n_off += w.n;
                }
            }
            stream.synchronize()?;
            Ok(DenseWeight::Q3(Q3Weight { qdata, scales, n: total_n, k }))
        } else if all_bf16 {
            let k = match &parts[0] {
                DenseWeight::Bf16 { k, .. } => *k,
                _ => unreachable!(),
            };
            let total_n: usize = parts
                .iter()
                .map(|p| match p {
                    DenseWeight::Bf16 { n, k: kp, .. } => {
                        assert_eq!(*kp, k);
                        *n
                    }
                    _ => unreachable!(),
                })
                .sum();
            let buf = ctx.alloc_device(total_n * k * 2)?;
            let mut n_off = 0usize;
            for p in &parts {
                if let DenseWeight::Bf16 { buf: b, n, .. } = p {
                    stream.dtod_async(buf.at(n_off * k * 2), b.ptr(), b.len())?;
                    n_off += *n;
                }
            }
            stream.synchronize()?;
            Ok(DenseWeight::Bf16 { buf, n: total_n, k })
        } else {
            Ok(DenseWeight::Stacked(parts))
        }
    }

    fn write_to_cache(
        &self,
        writer: &mut WeightCacheWriter<'_>,
        stream: &Stream,
        key: &str,
    ) -> Result<(), Box<dyn Error>> {
        match self {
            DenseWeight::Q4(w) => writer.write_q4(stream, key, w),
            DenseWeight::Q3(w) => writer.write_q3(stream, key, w),
            DenseWeight::Bf16 { buf, .. } => writer.write_raw_buf(stream, key, buf),
            // Native EXL3 tensors already live compactly in safetensors; stream via PinnedUploader on warm load.
            DenseWeight::Exl3(_) => Ok(()),
            DenseWeight::Stacked(parts) => {
                for (i, p) in parts.iter().enumerate() {
                    p.write_to_cache(writer, stream, &format!("{key}.p{i}"))?;
                }
                Ok(())
            }
            // The factors stay out of the cache: `attach_adapter` reads them from the adapter again.
            DenseWeight::Lora { base, .. } => base.write_to_cache(writer, stream, key),
        }
    }
}

/// Host-RAM embedding table supporting BF16, EXL3 trellis rings (`embed_tokens.trellis` + `.signs`),
/// grouped INT4 (`vllm-quantpack`), and per-row INT8.
pub(crate) enum EmbedTable {
    Bf16 {
        data: Vec<u16>,
        hidden: usize,
        vocab: usize,
    },
    Exl3Trellis {
        /// Packed little-endian `u16` words (`[vocab, row_words]`, `I16` in safetensors).
        trellis: Vec<u16>,
        /// Per-group sign vectors (`[groups, 256]`, `F32`).
        signs: Vec<f32>,
        /// Precomputed 65,536-entry MUL1 codebook (`decode_mul1_state`).
        codebook: Box<[f32; 65536]>,
        hidden: usize,
        vocab: usize,
        groups: usize,
        words_per_group: usize,
        k_bits: usize,
    },
    Int4 {
        qweight: Vec<u8>,
        scales_f32: Vec<f32>,
        hidden: usize,
        vocab: usize,
        groups: usize,
        group_size: usize,
    },
    Int8 {
        qweight: Vec<i8>,
        scales_f32: Vec<f32>,
        hidden: usize,
        vocab: usize,
    },
}

impl EmbedTable {
    pub(crate) fn load(st: &SafetensorsIndex, prefix: &str, vocab: usize, hidden: usize) -> Result<Self, Box<dyn Error>> {
        let w_name = format!("{prefix}embed_tokens.weight");
        if let Ok(loc) = st.get(&w_name) {
            if loc.shape != [vocab, hidden] {
                return Err(format!(
                    "invalid {w_name} shape {:?}, expected [{vocab}, {hidden}]",
                    loc.shape
                )
                .into());
            }
            if loc.dtype == "BF16" && loc.nbytes % 2 == 0 && cfg!(target_endian = "little") {
                let mut data = vec![0u16; loc.nbytes / 2];
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, loc.nbytes)
                };
                st.read_into(&w_name, dst)?;
                return Ok(EmbedTable::Bf16 { data, hidden, vocab });
            }
            let raw = st.read_vec(&w_name)?;
            let data = bytes_to_bf16_vec(&raw, &loc.dtype)?;
            return Ok(EmbedTable::Bf16 { data, hidden, vocab });
        }

        let tr_name = format!("{prefix}embed_tokens.trellis");
        let sg_name = format!("{prefix}embed_tokens.signs");
        if let Ok(tr_loc) = st.get(&tr_name) {
            let sg_loc = st.get(&sg_name)?;
            if tr_loc.dtype != "I16"
                || tr_loc.shape.len() != 2
                || tr_loc.shape[0] != vocab
                || sg_loc.shape.len() != 2
                || sg_loc.shape[1] != 256
            {
                return Err(format!(
                    "invalid EXL3 embedding tensors: {tr_name} {:?} {}, {sg_name} {:?} {}",
                    tr_loc.shape, tr_loc.dtype, sg_loc.shape, sg_loc.dtype
                )
                .into());
            }
            let groups = sg_loc.shape[0];
            let row_words = tr_loc.shape[1];
            let expected_signs = groups
                .checked_mul(256)
                .ok_or("EXL3 embedding signs element count overflow")?;
            if groups == 0 || expected_signs < hidden || row_words % groups != 0 {
                return Err(format!(
                    "incompatible EXL3 embedding geometry: groups={groups} row_words={row_words} hidden={hidden}"
                )
                .into());
            }
            let words_per_group = row_words / groups;
            if words_per_group < 17 || (words_per_group - 1) % 16 != 0 {
                return Err(format!(
                    "invalid EXL3 embedding ring words_per_group={words_per_group}"
                )
                .into());
            }
            let k_bits = (words_per_group - 1) / 16;
            if !(1..=8).contains(&k_bits) {
                return Err(format!("unsupported EXL3 embedding k_bits={k_bits}").into());
            }
            let expected_trellis_elems = vocab
                .checked_mul(row_words)
                .ok_or("EXL3 embedding trellis element count overflow")?;
            let expected_trellis_bytes = expected_trellis_elems
                .checked_mul(std::mem::size_of::<u16>())
                .ok_or("EXL3 embedding trellis byte size overflow")?;
            if tr_loc.nbytes != expected_trellis_bytes {
                return Err(format!(
                    "EXL3 embedding trellis byte count mismatch: metadata has {} bytes, expected {} ({}x{} I16)",
                    tr_loc.nbytes, expected_trellis_bytes, vocab, row_words
                )
                .into());
            }
            let sg_elem_bytes: usize = match sg_loc.dtype.as_str() {
                "F16" | "BF16" => 2,
                "F32" => 4,
                other => {
                    return Err(format!("unsupported EXL3 embedding signs dtype: {other}").into());
                }
            };
            let expected_sg_bytes = expected_signs
                .checked_mul(sg_elem_bytes)
                .ok_or("EXL3 embedding signs byte size overflow")?;
            if sg_loc.nbytes != expected_sg_bytes {
                return Err(format!(
                    "EXL3 embedding signs byte count mismatch: metadata has {} bytes, expected {} ({}x256 {})",
                    sg_loc.nbytes, expected_sg_bytes, groups, sg_loc.dtype
                )
                .into());
            }
            let mut trellis = vec![0u16; expected_trellis_elems];
            if cfg!(target_endian = "little") {
                let dst_bytes = trellis.len() * std::mem::size_of::<u16>();
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(trellis.as_mut_ptr() as *mut u8, dst_bytes)
                };
                st.read_into(&tr_name, dst)?;
            } else {
                let raw = st.read_vec(&tr_name)?;
                if raw.len() != expected_trellis_bytes {
                    return Err("EXL3 embedding trellis short read".into());
                }
                for (dst, chunk) in trellis.iter_mut().zip(raw.chunks_exact(2)) {
                    *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
                }
            }
            let sg_raw = st.read_vec(&sg_name)?;
            if sg_raw.len() != expected_sg_bytes {
                return Err("EXL3 embedding signs short read".into());
            }
            let signs = bytes_to_f32_vec(&sg_raw, &sg_loc.dtype)?;
            if signs.len() != expected_signs {
                return Err(format!(
                    "EXL3 embedding signs decoded len {} != expected {}",
                    signs.len(),
                    expected_signs
                )
                .into());
            }
            let mut codebook = vec![0.0f32; 65536].into_boxed_slice();
            for s in 0..65536u32 {
                codebook[s as usize] = m3tis_format::exl3_ref::decode_mul1_state(s);
            }
            let codebook: Box<[f32; 65536]> = codebook.try_into().unwrap();
            return Ok(EmbedTable::Exl3Trellis {
                trellis,
                signs,
                codebook,
                hidden,
                vocab,
                groups,
                words_per_group,
                k_bits,
            });
        }

        let qw_name = format!("{prefix}embed_tokens.qweight");
        let sc_name = format!("{prefix}embed_tokens.scales");
        let qw_loc = st.get(&qw_name)?;
        let sc_loc = st.get(&sc_name)?;
        let qw_raw = st.read_vec(&qw_name)?;
        let sc_raw = st.read_vec(&sc_name)?;
        let scales_f32 = bytes_to_f32_vec(&sc_raw, &sc_loc.dtype)?;

        if qw_loc.dtype == "U8" {
            let groups = if sc_loc.shape.len() >= 2 { sc_loc.shape[1] } else { 1 };
            let group_size = hidden / groups.max(1);
            Ok(EmbedTable::Int4 {
                qweight: qw_raw,
                scales_f32,
                hidden,
                vocab,
                groups,
                group_size,
            })
        } else if qw_loc.dtype == "I8" {
            let qweight: Vec<i8> = qw_raw.into_iter().map(|b| b as i8).collect();
            Ok(EmbedTable::Int8 {
                qweight,
                scales_f32,
                hidden,
                vocab,
            })
        } else {
            Err(format!("unsupported embed_tokens.qweight dtype: {}", qw_loc.dtype).into())
        }
    }

    pub(crate) fn gather_f32(&self, tokens: &[i32], dst: &mut [f32]) {
        match self {
            EmbedTable::Bf16 { data, hidden, vocab } => {
                let h = *hidden;
                for (r, &tok) in tokens.iter().enumerate() {
                    let tid = (tok.max(0) as usize).min(vocab - 1);
                    let src = &data[tid * h..(tid + 1) * h];
                    let out = &mut dst[r * h..(r + 1) * h];
                    for i in 0..h {
                        out[i] = f32::from_bits((src[i] as u32) << 16);
                    }
                }
            }
            EmbedTable::Exl3Trellis {
                trellis,
                signs,
                codebook,
                hidden,
                vocab,
                groups,
                words_per_group,
                k_bits,
            } => {
                let h = *hidden;
                let gcnt = *groups;
                let wpg = *words_per_group;
                let row_words = gcnt * wpg;
                let k = *k_bits;
                let stream_words = 16 * k;
                let mask = (1u32 << k) - 1;
                let steps = (15 + k) / k;
                let mut syms = [0u32; 256];
                let mut buf = [0.0f32; 256];
                for (r, &tok) in tokens.iter().enumerate() {
                    let tid = (tok.max(0) as usize).min(vocab - 1);
                    let trow = &trellis[tid * row_words..(tid + 1) * row_words];
                    let out = &mut dst[r * h..(r + 1) * h];
                    for g in 0..gcnt {
                        let ring = &trow[g * wpg..(g + 1) * wpg];
                        let scale = m3tis_format::exl3_ref::f16_to_f32(ring[0]);
                        let stream = &ring[1..];
                        for i in 0..256usize {
                            let bit = i * k;
                            let w_idx = bit >> 4;
                            let w0 = stream[w_idx] as u32;
                            let w1 = stream[(w_idx + 1) % stream_words] as u32;
                            syms[i] = ((w0 | (w1 << 16)) >> (bit & 15)) & mask;
                        }
                        for i in 0..256usize {
                            let mut state = 0u32;
                            for j in 0..steps {
                                state |= syms[(i + 256 - j) & 255] << (j * k);
                            }
                            buf[i] = codebook[(state & 0xFFFF) as usize] * scale;
                        }
                        let mut step = 1usize;
                        while step < 256 {
                            let mut base = 0usize;
                            while base < 256 {
                                for j in 0..step {
                                    let a = buf[base + j];
                                    let b = buf[base + step + j];
                                    buf[base + j] = a + b;
                                    buf[base + step + j] = a - b;
                                }
                                base += 2 * step;
                            }
                            step <<= 1;
                        }
                        let svec = &signs[g * 256..(g + 1) * 256];
                        let col0 = g * 256;
                        let take = (h - col0).min(256);
                        for i in 0..take {
                            let v = buf[i] * (1.0f32 / 16.0f32) * svec[i];
                            out[col0 + i] = m3tis_format::exl3_ref::f32_to_f16_round(v);
                        }
                    }
                }
            }
            EmbedTable::Int4 {
                qweight,
                scales_f32,
                hidden,
                vocab,
                groups,
                group_size,
            } => {
                let h = *hidden;
                let half_h = h / 2;
                let gs = *group_size;
                let gcnt = *groups;
                for (r, &tok) in tokens.iter().enumerate() {
                    let tid = (tok.max(0) as usize).min(vocab - 1);
                    let qrow = &qweight[tid * half_h..(tid + 1) * half_h];
                    let srow = &scales_f32[tid * gcnt..(tid + 1) * gcnt];
                    let out = &mut dst[r * h..(r + 1) * h];
                    for g in 0..gcnt {
                        let s = srow[g];
                        let col0 = g * gs;
                        let b0 = col0 / 2;
                        let nb = gs / 2;
                        for j in 0..nb {
                            let byte = qrow[b0 + j];
                            let q0 = ((byte & 0x0F) as i32) - 8;
                            let q1 = ((byte >> 4) as i32) - 8;
                            out[col0 + 2 * j] = (q0 as f32) * s;
                            out[col0 + 2 * j + 1] = (q1 as f32) * s;
                        }
                    }
                }
            }
            EmbedTable::Int8 {
                qweight,
                scales_f32,
                hidden,
                vocab,
            } => {
                let h = *hidden;
                for (r, &tok) in tokens.iter().enumerate() {
                    let tid = (tok.max(0) as usize).min(vocab - 1);
                    let qrow = &qweight[tid * h..(tid + 1) * h];
                    let s = scales_f32[tid];
                    let out = &mut dst[r * h..(r + 1) * h];
                    for i in 0..h {
                        out[i] = (qrow[i] as f32) * s;
                    }
                }
            }
        }
    }

    pub(crate) fn hidden_size(&self) -> usize {
        match self {
            EmbedTable::Bf16 { hidden, .. }
            | EmbedTable::Exl3Trellis { hidden, .. }
            | EmbedTable::Int4 { hidden, .. }
            | EmbedTable::Int8 { hidden, .. } => *hidden,
        }
    }

    /// Gather top-`k` soft-weighted FP32 embeddings (`ids[rows * k]`, `wts[rows * k]` -> `dst[rows * H]`)
    /// for SoloSpec Prediction Carry, fast-pathing one-hot mask and pending-token rows.
    pub(crate) fn gather_weighted_f32(
        &self,
        ids: &[i32],
        wts: &[f32],
        rows: usize,
        k: usize,
        mask_id: i32,
        mask_embed: &[f32],
        dst: &mut [f32],
    ) {
        let h = self.hidden_size();
        debug_assert_eq!(ids.len(), rows * k);
        debug_assert_eq!(wts.len(), rows * k);
        debug_assert_eq!(mask_embed.len(), h);
        debug_assert_eq!(dst.len(), rows * h);
        let mut tmp: Vec<f32> = Vec::new();
        for r in 0..rows {
            let r_ids = &ids[r * k..(r + 1) * k];
            let r_wts = &wts[r * k..(r + 1) * k];
            let out = &mut dst[r * h..(r + 1) * h];
            let is_one_hot = r_wts[0] == 1.0 && r_wts[1..].iter().all(|&w| w == 0.0);
            if is_one_hot {
                if r_ids[0] == mask_id {
                    out.copy_from_slice(mask_embed);
                } else {
                    self.gather_f32(&[r_ids[0]], out);
                }
                continue;
            }
            out.fill(0.0);
            match self {
                EmbedTable::Bf16 { data, hidden, vocab } => {
                    let h = *hidden;
                    for j in 0..k {
                        let w = r_wts[j];
                        if w == 0.0 {
                            continue;
                        }
                        let tid = (r_ids[j].max(0) as usize).min(vocab - 1);
                        let src = &data[tid * h..(tid + 1) * h];
                        for i in 0..h {
                            out[i] += w * f32::from_bits((src[i] as u32) << 16);
                        }
                    }
                }
                _ => {
                    if tmp.len() != h {
                        tmp.resize(h, 0.0);
                    }
                    for j in 0..k {
                        let w = r_wts[j];
                        if w == 0.0 {
                            continue;
                        }
                        if r_ids[j] == mask_id {
                            for i in 0..h {
                                out[i] += w * mask_embed[i];
                            }
                        } else {
                            self.gather_f32(&[r_ids[j]], &mut tmp);
                            for i in 0..h {
                                out[i] += w * tmp[i];
                            }
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn gather_bf16(
        &self,
        tokens: &[i32],
        mask_id: i32,
        mask_override: Option<&[u16]>,
        dst: &mut [u16],
    ) {
        let h = match self {
            EmbedTable::Bf16 { hidden, .. }
            | EmbedTable::Exl3Trellis { hidden, .. }
            | EmbedTable::Int4 { hidden, .. }
            | EmbedTable::Int8 { hidden, .. } => *hidden,
        };
        let mut tmp = vec![0.0f32; h];
        for (r, &tok) in tokens.iter().enumerate() {
            let out = &mut dst[r * h..(r + 1) * h];
            if tok == mask_id {
                if let Some(ov) = mask_override {
                    out.copy_from_slice(ov);
                    continue;
                }
            }
            match self {
                EmbedTable::Bf16 { data, vocab, .. } => {
                    let tid = (tok.max(0) as usize).min(vocab - 1);
                    out.copy_from_slice(&data[tid * h..(tid + 1) * h]);
                }
                _ => {
                    self.gather_f32(&[tok], &mut tmp);
                    for i in 0..h {
                        out[i] = f32_to_bf16(tmp[i]);
                    }
                }
            }
        }
    }
}

struct LinearAttnWeights {
    lin_idx: usize,
    in_proj_qkvz: DenseWeight, // stacked [c_dim + val_dim, D]
    in_proj_ab: DeviceBuf,     // stacked [2 * nh_v, D] BF16
    conv1d_w: DeviceBuf,       // [C, 4] BF16
    a_log: DeviceBuf,          // [nh_v] FP32
    dt_bias: DeviceBuf,        // [nh_v] FP32
    norm_w: DeviceBuf,         // [128] BF16
    out_proj: DenseWeight,
}

struct FullAttnWeights {
    full_idx: usize,
    qkv_proj: DenseWeight, // stacked [nh_q * 512 + 2 * nh_kv * 256, D]
    o_proj: DenseWeight,
    q_norm_w: DeviceBuf,   // [256] BF16
    k_norm_w: DeviceBuf,   // [256] BF16
}

enum LayerAttn {
    Linear(LinearAttnWeights),
    Full(FullAttnWeights),
}

enum LayerFfn {
    Dense {
        gate_up_proj: DenseWeight, // stacked [2 * intermediate_size, D]
        down_proj: DenseWeight,    // [D, intermediate_size]
    },
    Moe {
        router_shgate_w: DeviceBuf,    // stacked [E + 1, D] BF16 (first E = router, last 1 = shared gate)
        shared_gu_proj: DenseWeight,   // stacked [2 * shared_inter, D]
        shared_down_proj: DenseWeight, // [D, shared_inter]
    },
}

struct Qwen35Layer {
    input_layernorm: DeviceBuf,          // [D] BF16
    post_attention_layernorm: DeviceBuf, // [D] BF16
    attn: LayerAttn,
    ffn: LayerFfn,
}

/// Reusable on-GPU EXL3 -> BF16 dequant workspace used only during checkpoint load.
struct DequantScratch {
    tmp_f32: DeviceBuf,
    out_bf16: DeviceBuf,
    chunk_n: usize,
}

struct SoloSpecLoraFactor {
    lora_a: DeviceBuf,        // [rank, in_dim] BF16 (rank padded to multiple of 8)
    lora_b_scaled: DeviceBuf, // [out_dim, rank] BF16 (pre-scaled by alpha / orig_rank)
    rank: usize,
    in_dim: usize,
    out_dim: usize,
}

#[derive(Default)]
struct SoloSpecLayerLoras {
    // LinearAttention (GDN) projections
    in_proj_qkv: Option<SoloSpecLoraFactor>,
    in_proj_z: Option<SoloSpecLoraFactor>,
    in_proj_qkvz: Option<SoloSpecLoraFactor>,
    in_proj_a: Option<SoloSpecLoraFactor>,
    in_proj_b: Option<SoloSpecLoraFactor>,
    // FullAttention projections
    q_proj: Option<SoloSpecLoraFactor>,
    k_proj: Option<SoloSpecLoraFactor>,
    v_proj: Option<SoloSpecLoraFactor>,
    // Output projection (`linear_attn.out_proj` or `self_attn.o_proj`)
    out_proj: Option<SoloSpecLoraFactor>,
}

/// Learned LiteTree candidate scorer variant (`TwoPass` r=512 or `OnePass` r=256 `head.py::OnePassScorer`).
pub(crate) enum SoloSpecTreeHead {
    TwoPass(LiteTreeHead),
    OnePass(OnePassLiteTreeHead),
}

impl SoloSpecTreeHead {
    fn vram_bytes(&self) -> usize {
        match self {
            SoloSpecTreeHead::TwoPass(h) => h.vram_bytes,
            SoloSpecTreeHead::OnePass(h) => h.vram_bytes,
        }
    }

    fn is_onepass(&self) -> bool {
        matches!(self, SoloSpecTreeHead::OnePass(_))
    }

    fn label(&self) -> &'static str {
        match self {
            SoloSpecTreeHead::TwoPass(_) => "LiteTree",
            SoloSpecTreeHead::OnePass(_) => "OnePass-LiteTree",
        }
    }
}

/// Unmerged draft-only PEFT LoRA adapter for SoloSpec two-pass & one-pass self-speculative decoding.
/// Applied exclusively to draft rows so verifier weights and verify rows stay 0-ULP untouched.
pub(crate) struct SoloSpecAdapter {
    layers: Vec<SoloSpecLayerLoras>,
    max_rank: usize,
    max_out_dim: usize,
    pub width: usize,
    pub mask_token_id: i32,
    pub checkpoint_onepass: bool,
    mask_embed_f32: Vec<f32>,
    pub litetree: Option<SoloSpecTreeHead>,
    pub vram_bytes: usize,
    pub applied_modules: usize,
}

const SOLOSPEC_DEFAULT_WIDTH: usize = 32;
const SOLOSPEC_CARRY_TOPK: usize = 8;
const SOLOSPEC_SPARSE_LOCAL_WIN: usize = 2048;
const SOLOSPEC_SPARSE_TILE_KEYS: usize = 64;
const SOLOSPEC_SPARSE_MAX_TILES: usize = 128;

const LITETREE_D: usize = 31;
const LITETREE_K: usize = 20;
const LITETREE_NS: usize = LITETREE_K + 1;
const LITETREE_HID: usize = 512;
const LITETREE_R: usize = 512;
const LITETREE_OP_R: usize = 256;
const LITETREE_MH: usize = 32;
const LITETREE_NO: usize = LITETREE_K + 2;
const LITETREE_IN_DIM: usize = 2 * LITETREE_K + 1 + LITETREE_D + LITETREE_NS + 1 + LITETREE_NS + LITETREE_MH; // 147
const LITETREE_MAX_UNIQUE: usize = LITETREE_D * LITETREE_K + 2; // 622 (root + mask + 31*20)
const LITETREE_BUDGET: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SoloSpecOnePassPref {
    Auto,
    ForceOn,
    ForceOff,
}

fn solospec_onepass_pref() -> SoloSpecOnePassPref {
    match std::env::var("M3TIS_SOLOSPEC_ONEPASS").as_deref() {
        Ok("1") | Ok("true") | Ok("TRUE") | Ok("on") => SoloSpecOnePassPref::ForceOn,
        Ok("0") | Ok("false") | Ok("FALSE") | Ok("off") => SoloSpecOnePassPref::ForceOff,
        _ => SoloSpecOnePassPref::Auto,
    }
}

fn solospec_width_override() -> Option<usize> {
    std::env::var("M3TIS_SOLOSPEC_WIDTH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&w| (2..=SOLOSPEC_DEFAULT_WIDTH).contains(&w))
}

fn solospec_sparse_tiles() -> usize {
    std::env::var("M3TIS_SOLOSPEC_SPARSE_TILES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(64)
        .min(SOLOSPEC_SPARSE_MAX_TILES)
}

fn solospec_moe_block_shared_enabled() -> bool {
    std::env::var("M3TIS_SOLOSPEC_MOE_BLOCK_SHARED")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

fn solospec_moe_draft_experts(top_k: usize) -> usize {
    std::env::var("M3TIS_SOLOSPEC_DRAFT_EXPERTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&k| k >= 1)
        .unwrap_or(top_k)
        .min(top_k)
        .min(16)
}

fn solospec_moe_draft_vram_only(all_experts_in_vram: bool) -> bool {
    match std::env::var("M3TIS_SOLOSPEC_DRAFT_VRAM_ONLY").as_deref() {
        Ok("1") | Ok("true") | Ok("TRUE") => true,
        Ok("0") | Ok("false") | Ok("FALSE") => false,
        _ => !all_experts_in_vram,
    }
}

fn solospec_moe_draft_eta() -> f32 {
    std::env::var("M3TIS_SOLOSPEC_DRAFT_ETA")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.8)
}

fn solospec_litetree_enabled() -> bool {
    std::env::var("M3TIS_SOLOSPEC_LITETREE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Engine switches that default to on; `NAME=0` turns one off.
fn env_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v != "0")
}

fn solospec_carry_enabled() -> bool {
    std::env::var("M3TIS_SOLOSPEC_CARRY")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Learned LiteTree candidate scorer (`arXiv:2612.23239`, `NVlabs/SoloSpec`).
/// Keeps `Wh, Wu, Wv, w` compact in BF16 (~17 MiB total) and projects only the `U <= 621` unique
/// candidate IDs per round on the fly instead of materializing a 1.05 GiB vocab table.
pub(crate) struct LiteTreeHead {
    d_embed: usize,
    wh_bf16: DeviceBuf,  // [512, d_embed] BF16
    wu_bf16: DeviceBuf,  // [512, d_embed] BF16
    wv_bf16: DeviceBuf,  // [512, d_embed] BF16
    w_bf16: DeviceBuf,   // [1, d_embed] BF16
    mix_f32: DeviceBuf,  // [544, 512] FP32 = [M.weight(512,512); Wm.weight(32,512)]
    w1_t_f32: DeviceBuf, // [147, 512] FP32 = mlp.0.weight^T
    b1_f32: DeviceBuf,   // [512] FP32
    w2_f32: DeviceBuf,   // [22, 512] FP32 = mlp.2.weight
    b2_f32: DeviceBuf,   // [22] FP32
    q_w_f32: DeviceBuf,  // [42] FP32 = q.weight[0]
    g_f32: DeviceBuf,    // [31, 512] FP32
    gh_f32: DeviceBuf,   // [31, 512] FP32
    log_a_f32: DeviceBuf,// [31] FP32
    tlat_f32: DeviceBuf, // [31, 21, 20] FP32
    eqw_f32: DeviceBuf,  // [31] FP32
    bn_f32: DeviceBuf,   // [31] FP32
    pub vram_bytes: usize,
}

impl LiteTreeHead {
    pub(crate) fn load_if_present(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        d_embed: usize,
        solospec_dir: &Path,
        width: usize,
    ) -> Result<Option<Self>, Box<dyn Error>> {
        let lt_dir = solospec_dir.join("litetree");
        let cfg_path = lt_dir.join("config.json");
        let weights_path = lt_dir.join("head.safetensors");
        if !cfg_path.is_file() && !weights_path.is_file() {
            return Ok(None);
        }
        if !solospec_litetree_enabled() {
            return Ok(None);
        }
        if !cfg_path.is_file() || !weights_path.is_file() {
            return Err(format!(
                "incomplete SoloSpec LiteTree directory {}: expected both config.json and head.safetensors",
                lt_dir.display()
            )
            .into());
        }
        if width != LITETREE_BUDGET {
            return Err(format!(
                "SoloSpec LiteTree requires width={LITETREE_BUDGET}, got {width} in {}",
                solospec_dir.display()
            )
            .into());
        }
        let raw_cfg = fs::read(&cfg_path)?;
        let j = parse_json(&raw_cfg).map_err(|e| format!("invalid {}: {e}", cfg_path.display()))?;
        let expect_i64 = |key: &str, want: usize| -> Result<(), Box<dyn Error>> {
            let got = j.get_i64(key).ok_or_else(|| {
                format!("missing `{key}` in {}", cfg_path.display())
            })?;
            if got != want as i64 {
                return Err(format!(
                    "SoloSpec LiteTree `{key}` mismatch in {}: got {got}, expected {want}",
                    cfg_path.display()
                )
                .into());
            }
            Ok(())
        };
        expect_i64("d_embed", d_embed)?;
        expect_i64("d_h", d_embed)?;
        expect_i64("depth", LITETREE_D)?;
        expect_i64("K", LITETREE_K)?;
        expect_i64("r", LITETREE_R)?;
        expect_i64("hid", LITETREE_HID)?;
        expect_i64("m_h", LITETREE_MH)?;
        if d_embed % 8 != 0 {
            return Err(format!(
                "SoloSpec LiteTree requires hidden_size % 8 == 0, got {d_embed}"
            )
            .into());
        }

        let st = SafetensorsIndex::open_file(&weights_path)?;
        let read_f32_checked = |name: &str, expected_shape: &[usize]| -> Result<Vec<f32>, Box<dyn Error>> {
            let loc = st.get(name)?;
            if loc.shape.as_slice() != expected_shape {
                return Err(format!(
                    "LiteTree tensor `{name}` shape mismatch: got {:?}, expected {:?}",
                    loc.shape, expected_shape
                )
                .into());
            }
            let raw = st.read_vec(name)?;
            bytes_to_f32_vec(&raw, &loc.dtype)
        };
        let upload_f32_slice = |data: &[f32]| -> Result<DeviceBuf, Box<dyn Error>> {
            let buf = ctx.alloc_device(data.len() * 4)?;
            unsafe {
                stream.htod_async(buf.ptr(), data.as_ptr() as *const u8, data.len() * 4)?;
            }
            Ok(buf)
        };
        let upload_bf16_from_f32 = |data: &[f32]| -> Result<DeviceBuf, Box<dyn Error>> {
            let bf16: Vec<u16> = data.iter().map(|&v| f32_to_bf16(v)).collect();
            let buf = ctx.alloc_device(bf16.len() * 2)?;
            unsafe {
                stream.htod_async(buf.ptr(), bf16.as_ptr() as *const u8, bf16.len() * 2)?;
            }
            Ok(buf)
        };

        let wh_bf16 = upload_bf16_from_f32(&read_f32_checked("Wh.weight", &[LITETREE_R, d_embed])?)?;
        let wu_bf16 = upload_bf16_from_f32(&read_f32_checked("Wu.weight", &[LITETREE_R, d_embed])?)?;
        let wv_bf16 = upload_bf16_from_f32(&read_f32_checked("Wv.weight", &[LITETREE_R, d_embed])?)?;
        let w_bf16 = upload_bf16_from_f32(&read_f32_checked("w.weight", &[1, d_embed])?)?;

        let m_w = read_f32_checked("M.weight", &[LITETREE_R, LITETREE_R])?;
        let wm_w = read_f32_checked("Wm.weight", &[LITETREE_MH, LITETREE_R])?;
        let mut mix = Vec::with_capacity((LITETREE_R + LITETREE_MH) * LITETREE_R);
        mix.extend_from_slice(&m_w);
        mix.extend_from_slice(&wm_w);
        let mix_f32 = upload_f32_slice(&mix)?;

        let w1_orig = read_f32_checked("mlp.0.weight", &[LITETREE_HID, LITETREE_IN_DIM])?;
        let mut w1_t = vec![0.0f32; LITETREE_IN_DIM * LITETREE_HID];
        for h in 0..LITETREE_HID {
            for f in 0..LITETREE_IN_DIM {
                w1_t[f * LITETREE_HID + h] = w1_orig[h * LITETREE_IN_DIM + f];
            }
        }
        let w1_t_f32 = upload_f32_slice(&w1_t)?;
        let b1_f32 = upload_f32_slice(&read_f32_checked("mlp.0.bias", &[LITETREE_HID])?)?;
        let w2_f32 = upload_f32_slice(&read_f32_checked("mlp.2.weight", &[LITETREE_NO, LITETREE_HID])?)?;
        let b2_f32 = upload_f32_slice(&read_f32_checked("mlp.2.bias", &[LITETREE_NO])?)?;
        let q_w_f32 = upload_f32_slice(&read_f32_checked("q.weight", &[1, 2 * LITETREE_NS])?)?;
        let g_f32 = upload_f32_slice(&read_f32_checked("g", &[LITETREE_D, LITETREE_R])?)?;
        let gh_f32 = upload_f32_slice(&read_f32_checked("gh", &[LITETREE_D, LITETREE_R])?)?;
        let log_a_f32 = upload_f32_slice(&read_f32_checked("log_a", &[LITETREE_D])?)?;
        let tlat_f32 = upload_f32_slice(&read_f32_checked("T", &[LITETREE_D, LITETREE_NS, LITETREE_K])?)?;
        let eqw_f32 = upload_f32_slice(&read_f32_checked("eq", &[LITETREE_D])?)?;
        let bn_f32 = upload_f32_slice(&read_f32_checked("bn", &[LITETREE_D])?)?;
        let vram_bytes = wh_bf16.len()
            + wu_bf16.len()
            + wv_bf16.len()
            + w_bf16.len()
            + mix_f32.len()
            + w1_t_f32.len()
            + b1_f32.len()
            + w2_f32.len()
            + b2_f32.len()
            + q_w_f32.len()
            + g_f32.len()
            + gh_f32.len()
            + log_a_f32.len()
            + tlat_f32.len()
            + eqw_f32.len()
            + bn_f32.len();
        stream.synchronize()?;

        Ok(Some(Self {
            d_embed,
            wh_bf16,
            wu_bf16,
            wv_bf16,
            w_bf16,
            mix_f32,
            w1_t_f32,
            b1_f32,
            w2_f32,
            b2_f32,
            q_w_f32,
            g_f32,
            gh_f32,
            log_a_f32,
            tlat_f32,
            eqw_f32,
            bn_f32,
            vram_bytes,
        }))
    }

    /// Score all `[31, 21, 20]` candidate edges given already-populated `ws.d_top20_ids[0..live_rows]`,
    /// `ws.d_top20_lp[0..live_rows]`, and `d_hidden_bf16[0..live_rows, d_embed]`.
    /// Masks rows `live_rows..31` when `live_rows < 31` (for one-pass packed schedules).
    /// Synchronizes `stream` and populates `ws.h_scores[31 * 21 * 20]` and `ws.h_top20_ids[31 * 20]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_from_top20_gpu(
        &self,
        ops: &Qwen35Ops,
        linear: &LinearKernels,
        stream: &Stream,
        embed: &EmbedTable,
        ws: &mut LiteTreeWorkspace,
        d_hidden_bf16: CuDevicePtr,
        live_rows: usize,
        root_id: i32,
        mask_id: i32,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.d_embed;
        let live_rows = live_rows.min(LITETREE_D);
        // 1. RMSNorm live hidden rows + compute `none0`, then mask tail `live_rows..31` if needed.
        if live_rows > 0 {
            ops.litetree_rmsnorm_bf16(
                stream,
                d_hidden_bf16,
                ws.d_h_norm_bf16.ptr(),
                ws.d_top20_lp.ptr(),
                ws.d_none0.ptr(),
                live_rows,
                d,
                false,
                LITETREE_K,
            )?;
        }
        if live_rows < LITETREE_D {
            ops.litetree_mask_tail(
                stream,
                ws.d_top20_ids.ptr(),
                ws.d_top20_lp.ptr(),
                ws.d_none0.ptr(),
                ws.d_h_norm_bf16.ptr(),
                LITETREE_D,
                live_rows,
                d,
                mask_id,
                false,
            )?;
        }
        unsafe {
            stream.dtoh_async(
                ws.h_top20_ids.as_mut_ptr(),
                ws.d_top20_ids.ptr(),
                LITETREE_D * LITETREE_K * 4,
            )?;
        }
        stream.synchronize()?;

        // 2. Deduplicate `root_id` + `31 * 20` candidate IDs on host (`u_root = 0`, `U <= 622`).
        let mut unique_ids: Vec<i32> = Vec::with_capacity(LITETREE_MAX_UNIQUE);
        let mut id_to_u: HashMap<i32, i32> = HashMap::with_capacity(LITETREE_MAX_UNIQUE);
        unique_ids.push(root_id);
        id_to_u.insert(root_id, 0);
        {
            let h_ids = &ws.h_top20_ids.as_i32_mut()[..LITETREE_D * LITETREE_K];
            let h_uids = &mut ws.h_uids.as_i32_mut()[..LITETREE_D * LITETREE_K];
            for (dst, &tok) in h_uids.iter_mut().zip(h_ids.iter()) {
                let u = match id_to_u.get(&tok) {
                    Some(&idx) => idx,
                    None => {
                        let idx = unique_ids.len() as i32;
                        unique_ids.push(tok);
                        id_to_u.insert(tok, idx);
                        idx
                    }
                };
                *dst = u;
            }
        }
        let u_cnt = unique_ids.len();
        embed.gather_f32(&unique_ids, &mut ws.h_u_embed_f32.as_f32_mut()[..u_cnt * d]);

        unsafe {
            stream.htod_async(
                ws.d_uids.ptr(),
                ws.h_uids.as_ptr(),
                LITETREE_D * LITETREE_K * 4,
            )?;
            stream.htod_async(
                ws.d_u_embed_f32.ptr(),
                ws.h_u_embed_f32.as_ptr(),
                u_cnt * d * 4,
            )?;
        }

        // 3. Hidden branch: `Wh` -> LayerNorm + `[M; Wm]`.
        linear.linear_bf16(
            stream,
            ws.d_h_norm_bf16.ptr(),
            d,
            self.wh_bf16.ptr(),
            ws.d_hp_raw.ptr(),
            LITETREE_R,
            LITETREE_D,
            LITETREE_R,
            d,
            true,
        )?;
        ops.litetree_ln_mix_f32(
            stream,
            ws.d_hp_raw.ptr(),
            self.mix_f32.ptr(),
            ws.d_hp.ptr(),
            ws.d_mhm.ptr(),
            LITETREE_D,
        )?;

        // 4. On-the-fly unique-ID embedding projection: RMSNorm -> `w`, `Wu` + LN, `Wv`.
        ops.litetree_rmsnorm_bf16(
            stream,
            ws.d_u_embed_f32.ptr(),
            ws.d_u_embed_bf16.ptr(),
            0,
            0,
            u_cnt,
            d,
            true,
            0,
        )?;
        linear.linear_bf16(
            stream,
            ws.d_u_embed_bf16.ptr(),
            d,
            self.w_bf16.ptr(),
            ws.d_u_unary.ptr(),
            1,
            u_cnt,
            1,
            d,
            true,
        )?;
        linear.linear_bf16(
            stream,
            ws.d_u_embed_bf16.ptr(),
            d,
            self.wu_bf16.ptr(),
            ws.d_u_parent_raw.ptr(),
            LITETREE_R,
            u_cnt,
            LITETREE_R,
            d,
            true,
        )?;
        ops.litetree_layernorm_f32(
            stream,
            ws.d_u_parent_raw.ptr(),
            ws.d_u_parent.ptr(),
            u_cnt,
            LITETREE_R,
        )?;
        linear.linear_bf16(
            stream,
            ws.d_u_embed_bf16.ptr(),
            d,
            self.wv_bf16.ptr(),
            ws.d_u_child.ptr(),
            LITETREE_R,
            u_cnt,
            LITETREE_R,
            d,
            true,
        )?;

        // 5. Exact fused LiteTree MLP + bilinear + log-softmax scorer + 52 KB async DtoH.
        ops.litetree_score_f32(
            stream,
            ws.d_top20_ids.ptr(),
            ws.d_uids.ptr(),
            ws.d_top20_lp.ptr(),
            ws.d_none0.ptr(),
            ws.d_mhm.ptr(),
            ws.d_hp.ptr(),
            self.w1_t_f32.ptr(),
            self.b1_f32.ptr(),
            self.w2_f32.ptr(),
            self.b2_f32.ptr(),
            self.q_w_f32.ptr(),
            self.g_f32.ptr(),
            self.gh_f32.ptr(),
            self.log_a_f32.ptr(),
            self.tlat_f32.ptr(),
            self.eqw_f32.ptr(),
            self.bn_f32.ptr(),
            ws.d_u_unary.ptr(),
            ws.d_u_parent.ptr(),
            ws.d_u_child.ptr(),
            ws.d_scores.ptr(),
            root_id,
            0,
        )?;
        unsafe {
            stream.dtoh_async(
                ws.h_scores.as_mut_ptr(),
                ws.d_scores.ptr(),
                LITETREE_D * LITETREE_NS * LITETREE_K * 4,
            )?;
        }
        stream.synchronize()?;
        Ok(())
    }
}

/// Learned One-Pass LiteTree candidate scorer (`NVlabs/SoloSpec/serving/sglang_qwen38_onepass/head.py`,
/// `D=31, K=20, NS=21, R=256, MH=32, HID<=1024`).
pub(crate) struct OnePassLiteTreeHead {
    d_embed: usize,
    hid: usize,
    wh_bf16: DeviceBuf,    // [256, d_embed] BF16
    wm_bf16: DeviceBuf,    // [32, d_embed] BF16
    wu_bf16: DeviceBuf,    // [256, d_embed] BF16
    wv_bf16: DeviceBuf,    // [256, d_embed] BF16
    w_tok_bf16: DeviceBuf, // [1, d_embed] BF16
    m_bf16: DeviceBuf,     // [256, 256] BF16
    ln_h_w_f32: DeviceBuf, // [256] FP32
    ln_h_b_f32: DeviceBuf, // [256] FP32
    ln_u_w_f32: DeviceBuf, // [256] FP32
    ln_u_b_f32: DeviceBuf, // [256] FP32
    w1_t_f32: DeviceBuf,   // [147, hid] FP32 = mlp1.weight^T
    b1_f32: DeviceBuf,     // [hid] FP32
    w2_f32: DeviceBuf,     // [22, hid] FP32 = mlp2.weight
    b2_f32: DeviceBuf,     // [22] FP32
    cross_w_f32: DeviceBuf,// [42] FP32 = cross.weight[0]
    g_f32: DeviceBuf,      // [31, 256] FP32
    gh_f32: DeviceBuf,     // [31, 256] FP32
    log_a_f32: DeviceBuf,  // [31] FP32
    tlat_f32: DeviceBuf,   // [31, 21, 20] FP32
    eqw_f32: DeviceBuf,    // [31] FP32
    bn_f32: DeviceBuf,     // [31] FP32
    pub vram_bytes: usize,
}

impl OnePassLiteTreeHead {
    pub(crate) fn load_from_safetensors(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        d_embed: usize,
        weights_path: &Path,
        width: usize,
    ) -> Result<Self, Box<dyn Error>> {
        if width != LITETREE_BUDGET {
            return Err(format!(
                "SoloSpec OnePass LiteTree requires width={LITETREE_BUDGET}, got {width} in {}",
                weights_path.display()
            )
            .into());
        }
        if d_embed % 8 != 0 {
            return Err(format!(
                "SoloSpec OnePass LiteTree requires hidden_size % 8 == 0, got {d_embed}"
            )
            .into());
        }
        let st = SafetensorsIndex::open_file(weights_path)?;
        let read_f32_checked = |name: &str, expected_shape: &[usize]| -> Result<Vec<f32>, Box<dyn Error>> {
            let loc = st.get(name)?;
            if loc.shape.as_slice() != expected_shape {
                return Err(format!(
                    "OnePass LiteTree tensor `{name}` shape mismatch: got {:?}, expected {:?}",
                    loc.shape, expected_shape
                )
                .into());
            }
            let raw = st.read_vec(name)?;
            bytes_to_f32_vec(&raw, &loc.dtype)
        };
        let upload_f32_slice = |data: &[f32]| -> Result<DeviceBuf, Box<dyn Error>> {
            let buf = ctx.alloc_device(data.len() * 4)?;
            unsafe {
                stream.htod_async(buf.ptr(), data.as_ptr() as *const u8, data.len() * 4)?;
            }
            Ok(buf)
        };
        let upload_bf16_from_f32 = |data: &[f32]| -> Result<DeviceBuf, Box<dyn Error>> {
            let bf16: Vec<u16> = data.iter().map(|&v| f32_to_bf16(v)).collect();
            let buf = ctx.alloc_device(bf16.len() * 2)?;
            unsafe {
                stream.htod_async(buf.ptr(), bf16.as_ptr() as *const u8, bf16.len() * 2)?;
            }
            Ok(buf)
        };

        let mlp1_loc = st.get("mlp1.weight")?;
        if mlp1_loc.shape.len() != 2 || mlp1_loc.shape[1] != LITETREE_IN_DIM {
            return Err(format!(
                "OnePass LiteTree `mlp1.weight` shape mismatch: got {:?}, expected [hid, {LITETREE_IN_DIM}]",
                mlp1_loc.shape
            )
            .into());
        }
        let hid = mlp1_loc.shape[0];
        if hid == 0 || hid > 1024 {
            return Err(format!("OnePass LiteTree unsupported hid={hid} (expected 1..=1024)").into());
        }

        let wh_bf16 = upload_bf16_from_f32(&read_f32_checked("Wh.weight", &[LITETREE_OP_R, d_embed])?)?;
        let wm_bf16 = upload_bf16_from_f32(&read_f32_checked("Wm.weight", &[LITETREE_MH, d_embed])?)?;
        let wu_bf16 = upload_bf16_from_f32(&read_f32_checked("Wu.weight", &[LITETREE_OP_R, d_embed])?)?;
        let wv_bf16 = upload_bf16_from_f32(&read_f32_checked("Wv.weight", &[LITETREE_OP_R, d_embed])?)?;
        let w_tok_bf16 = upload_bf16_from_f32(&read_f32_checked("w_tok.weight", &[1, d_embed])?)?;
        let m_raw = read_f32_checked("M", &[LITETREE_OP_R, LITETREE_OP_R])
            .or_else(|_| read_f32_checked("M.weight", &[LITETREE_OP_R, LITETREE_OP_R]))?;
        let m_bf16 = upload_bf16_from_f32(&m_raw)?;

        let ln_h_w_f32 = upload_f32_slice(&read_f32_checked("ln_h.weight", &[LITETREE_OP_R])?)?;
        let ln_h_b_f32 = upload_f32_slice(&read_f32_checked("ln_h.bias", &[LITETREE_OP_R])?)?;
        let ln_u_w_f32 = upload_f32_slice(&read_f32_checked("ln_u.weight", &[LITETREE_OP_R])?)?;
        let ln_u_b_f32 = upload_f32_slice(&read_f32_checked("ln_u.bias", &[LITETREE_OP_R])?)?;

        let w1_orig = read_f32_checked("mlp1.weight", &[hid, LITETREE_IN_DIM])?;
        let mut w1_t = vec![0.0f32; LITETREE_IN_DIM * hid];
        for h in 0..hid {
            for f in 0..LITETREE_IN_DIM {
                w1_t[f * hid + h] = w1_orig[h * LITETREE_IN_DIM + f];
            }
        }
        let w1_t_f32 = upload_f32_slice(&w1_t)?;
        let b1_f32 = upload_f32_slice(&read_f32_checked("mlp1.bias", &[hid])?)?;
        let w2_f32 = upload_f32_slice(&read_f32_checked("mlp2.weight", &[LITETREE_NO, hid])?)?;
        let b2_f32 = upload_f32_slice(&read_f32_checked("mlp2.bias", &[LITETREE_NO])?)?;
        let cross_w_f32 = upload_f32_slice(&read_f32_checked("cross.weight", &[1, 2 * LITETREE_NS])?)?;
        let g_f32 = upload_f32_slice(&read_f32_checked("g", &[LITETREE_D, LITETREE_OP_R])?)?;
        let gh_f32 = upload_f32_slice(&read_f32_checked("gh", &[LITETREE_D, LITETREE_OP_R])?)?;
        let log_a_f32 = upload_f32_slice(&read_f32_checked("log_a", &[LITETREE_D])?)?;
        let tlat_f32 = upload_f32_slice(&read_f32_checked("T", &[LITETREE_D, LITETREE_NS, LITETREE_K])?)?;
        let eqw_f32 = upload_f32_slice(&read_f32_checked("eq", &[LITETREE_D])?)?;
        let bn_f32 = upload_f32_slice(&read_f32_checked("bn", &[LITETREE_D])?)?;
        let vram_bytes = wh_bf16.len()
            + wm_bf16.len()
            + wu_bf16.len()
            + wv_bf16.len()
            + w_tok_bf16.len()
            + m_bf16.len()
            + ln_h_w_f32.len()
            + ln_h_b_f32.len()
            + ln_u_w_f32.len()
            + ln_u_b_f32.len()
            + w1_t_f32.len()
            + b1_f32.len()
            + w2_f32.len()
            + b2_f32.len()
            + cross_w_f32.len()
            + g_f32.len()
            + gh_f32.len()
            + log_a_f32.len()
            + tlat_f32.len()
            + eqw_f32.len()
            + bn_f32.len();
        stream.synchronize()?;

        Ok(Self {
            d_embed,
            hid,
            wh_bf16,
            wm_bf16,
            wu_bf16,
            wv_bf16,
            w_tok_bf16,
            m_bf16,
            ln_h_w_f32,
            ln_h_b_f32,
            ln_u_w_f32,
            ln_u_b_f32,
            w1_t_f32,
            b1_f32,
            w2_f32,
            b2_f32,
            cross_w_f32,
            g_f32,
            gh_f32,
            log_a_f32,
            tlat_f32,
            eqw_f32,
            bn_f32,
            vram_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_from_top20_gpu(
        &self,
        ops: &Qwen35Ops,
        linear: &LinearKernels,
        stream: &Stream,
        embed: &EmbedTable,
        ws: &mut LiteTreeWorkspace,
        d_hidden_bf16: CuDevicePtr,
        live_rows: usize,
        root_id: i32,
        mask_id: i32,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.d_embed;
        let live_rows = live_rows.min(LITETREE_D);
        // 1. RMSNorm live hidden rows (`head.py:16-18` `rms_bf16`: eps=1e-6, BF16-rounded inv) +
        //    `none0` (`1e-7` floor per `qwen_onepass_runtime.py:136`), then mask tail and zero `h[16..31]`.
        if live_rows > 0 {
            ops.litetree_rmsnorm_bf16_ext(
                stream,
                d_hidden_bf16,
                ws.d_h_norm_bf16.ptr(),
                ws.d_top20_lp.ptr(),
                ws.d_none0.ptr(),
                live_rows,
                d,
                false,
                LITETREE_K,
                1e-6f32,
                true,
                1e-7f32,
            )?;
        }
        ops.litetree_mask_tail(
            stream,
            ws.d_top20_ids.ptr(),
            ws.d_top20_lp.ptr(),
            ws.d_none0.ptr(),
            ws.d_h_norm_bf16.ptr(),
            LITETREE_D,
            live_rows,
            d,
            mask_id,
            true,
        )?;
        unsafe {
            stream.dtoh_async(
                ws.h_top20_ids.as_mut_ptr(),
                ws.d_top20_ids.ptr(),
                LITETREE_D * LITETREE_K * 4,
            )?;
        }
        stream.synchronize()?;

        // 2. Deduplicate `root_id` + `31 * 20` candidate IDs on host (`u_root = 0`, `U <= 622`).
        let mut unique_ids: Vec<i32> = Vec::with_capacity(LITETREE_MAX_UNIQUE);
        let mut id_to_u: HashMap<i32, i32> = HashMap::with_capacity(LITETREE_MAX_UNIQUE);
        unique_ids.push(root_id);
        id_to_u.insert(root_id, 0);
        {
            let h_ids = &ws.h_top20_ids.as_i32_mut()[..LITETREE_D * LITETREE_K];
            let h_uids = &mut ws.h_uids.as_i32_mut()[..LITETREE_D * LITETREE_K];
            for (dst, &tok) in h_uids.iter_mut().zip(h_ids.iter()) {
                let u = match id_to_u.get(&tok) {
                    Some(&idx) => idx,
                    None => {
                        let idx = unique_ids.len() as i32;
                        unique_ids.push(tok);
                        id_to_u.insert(tok, idx);
                        idx
                    }
                };
                *dst = u;
            }
        }
        let u_cnt = unique_ids.len();
        embed.gather_f32(&unique_ids, &mut ws.h_u_embed_f32.as_f32_mut()[..u_cnt * d]);

        unsafe {
            stream.htod_async(
                ws.d_uids.ptr(),
                ws.h_uids.as_ptr(),
                LITETREE_D * LITETREE_K * 4,
            )?;
            stream.htod_async(
                ws.d_u_embed_f32.ptr(),
                ws.h_u_embed_f32.as_ptr(),
                u_cnt * d * 4,
            )?;
        }

        // 3. Hidden branch: `h -> Wh -> ln_h -> M` and `h -> Wm`.
        linear.linear_bf16(
            stream,
            ws.d_h_norm_bf16.ptr(),
            d,
            self.wh_bf16.ptr(),
            ws.d_hp_raw.ptr(),
            LITETREE_OP_R,
            LITETREE_D,
            LITETREE_OP_R,
            d,
            true,
        )?;
        ops.litetree_layernorm_affine_f32(
            stream,
            ws.d_hp_raw.ptr(),
            self.ln_h_w_f32.ptr(),
            self.ln_h_b_f32.ptr(),
            ws.d_hp.ptr(),
            LITETREE_D,
            LITETREE_OP_R,
        )?;
        ops.f32_to_bf16(stream, ws.d_hp.ptr(), ws.d_hp_bf16.ptr(), LITETREE_D * LITETREE_OP_R)?;
        linear.linear_bf16(
            stream,
            ws.d_hp_bf16.ptr(),
            LITETREE_OP_R,
            self.m_bf16.ptr(),
            ws.d_mph_op.ptr(),
            LITETREE_OP_R,
            LITETREE_D,
            LITETREE_OP_R,
            LITETREE_OP_R,
            true,
        )?;
        linear.linear_bf16(
            stream,
            ws.d_h_norm_bf16.ptr(),
            d,
            self.wm_bf16.ptr(),
            ws.d_hm_op.ptr(),
            LITETREE_MH,
            LITETREE_D,
            LITETREE_MH,
            d,
            true,
        )?;

        // 4. Unique-ID embedding branch: `rms_bf16` (`eps=1e-6`, BF16-rounded inv) -> `w_tok`, `Wu` + `ln_u`, `Wv`.
        ops.litetree_rmsnorm_bf16_ext(
            stream,
            ws.d_u_embed_f32.ptr(),
            ws.d_u_embed_bf16.ptr(),
            0,
            0,
            u_cnt,
            d,
            true,
            0,
            1e-6f32,
            true,
            1e-7f32,
        )?;
        linear.linear_bf16(
            stream,
            ws.d_u_embed_bf16.ptr(),
            d,
            self.w_tok_bf16.ptr(),
            ws.d_u_unary.ptr(),
            1,
            u_cnt,
            1,
            d,
            true,
        )?;
        linear.linear_bf16(
            stream,
            ws.d_u_embed_bf16.ptr(),
            d,
            self.wu_bf16.ptr(),
            ws.d_u_parent_raw.ptr(),
            LITETREE_OP_R,
            u_cnt,
            LITETREE_OP_R,
            d,
            true,
        )?;
        ops.litetree_layernorm_affine_f32(
            stream,
            ws.d_u_parent_raw.ptr(),
            self.ln_u_w_f32.ptr(),
            self.ln_u_b_f32.ptr(),
            ws.d_u_parent.ptr(),
            u_cnt,
            LITETREE_OP_R,
        )?;
        linear.linear_bf16(
            stream,
            ws.d_u_embed_bf16.ptr(),
            d,
            self.wv_bf16.ptr(),
            ws.d_u_child.ptr(),
            LITETREE_OP_R,
            u_cnt,
            LITETREE_OP_R,
            d,
            true,
        )?;

        // 5. Fused OnePassScorer MLP + bilinear + neighbor cross + log-softmax (FP32 head over
        //    BF16 linear projections, ~1e-3 rel vs FP32 `head.py`) + 52 KB async DtoH.
        ops.litetree_onepass_score_f32(
            stream,
            ws.d_top20_ids.ptr(),
            ws.d_uids.ptr(),
            ws.d_top20_lp.ptr(),
            ws.d_none0.ptr(),
            ws.d_hm_op.ptr(),
            ws.d_hp.ptr(),
            ws.d_mph_op.ptr(),
            self.w1_t_f32.ptr(),
            self.b1_f32.ptr(),
            self.w2_f32.ptr(),
            self.b2_f32.ptr(),
            self.cross_w_f32.ptr(),
            self.g_f32.ptr(),
            self.gh_f32.ptr(),
            self.log_a_f32.ptr(),
            self.tlat_f32.ptr(),
            self.eqw_f32.ptr(),
            self.bn_f32.ptr(),
            ws.d_u_unary.ptr(),
            ws.d_u_parent.ptr(),
            ws.d_u_child.ptr(),
            ws.d_scores.ptr(),
            self.hid,
            root_id,
            0,
            mask_id,
        )?;
        unsafe {
            stream.dtoh_async(
                ws.h_scores.as_mut_ptr(),
                ws.d_scores.ptr(),
                LITETREE_D * LITETREE_NS * LITETREE_K * 4,
            )?;
        }
        stream.synchronize()?;
        Ok(())
    }
}

impl SoloSpecTreeHead {
    pub(crate) fn load_if_present(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        d_embed: usize,
        solospec_dir: &Path,
        width: usize,
    ) -> Result<Option<Self>, Box<dyn Error>> {
        if !solospec_litetree_enabled() {
            return Ok(None);
        }
        // Check root `head.safetensors` first (NVIDIA One-Pass checkpoint layout),
        // then `litetree/head.safetensors` (which may hold either Two-Pass or One-Pass weights).
        let root_head = solospec_dir.join("head.safetensors");
        if root_head.is_file() {
            let st = SafetensorsIndex::open_file(&root_head)?;
            if st.get("mlp1.weight").is_ok() {
                return Ok(Some(SoloSpecTreeHead::OnePass(
                    OnePassLiteTreeHead::load_from_safetensors(ctx, stream, d_embed, &root_head, width)?,
                )));
            }
        }
        let lt_head = solospec_dir.join("litetree").join("head.safetensors");
        if lt_head.is_file() {
            let st = SafetensorsIndex::open_file(&lt_head)?;
            if st.get("mlp1.weight").is_ok() {
                return Ok(Some(SoloSpecTreeHead::OnePass(
                    OnePassLiteTreeHead::load_from_safetensors(ctx, stream, d_embed, &lt_head, width)?,
                )));
            }
        }
        Ok(LiteTreeHead::load_if_present(ctx, stream, d_embed, solospec_dir, width)?
            .map(SoloSpecTreeHead::TwoPass))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_from_top20_gpu(
        &self,
        ops: &Qwen35Ops,
        linear: &LinearKernels,
        stream: &Stream,
        embed: &EmbedTable,
        ws: &mut LiteTreeWorkspace,
        d_hidden_bf16: CuDevicePtr,
        live_rows: usize,
        root_id: i32,
        mask_id: i32,
    ) -> Result<(), Box<dyn Error>> {
        match self {
            SoloSpecTreeHead::TwoPass(h) => h.score_from_top20_gpu(
                ops,
                linear,
                stream,
                embed,
                ws,
                d_hidden_bf16,
                live_rows,
                root_id,
                mask_id,
            ),
            SoloSpecTreeHead::OnePass(h) => h.score_from_top20_gpu(
                ops,
                linear,
                stream,
                embed,
                ws,
                d_hidden_bf16,
                live_rows,
                root_id,
                mask_id,
            ),
        }
    }
}

/// Exact CPU mirror of NVIDIA `solospec/litetree_kernels.py` (`_lattice_sort_kernel` +
/// `_lattice_tree_lazy_kernel`) with FP64 cumulative log-probabilities and deterministic tie-break.
pub(crate) fn build_litetree_cpu(
    scores: &[f32],
    top20_ids: &[i32],
    root_id: i32,
) -> (
    [i32; LITETREE_BUDGET],
    [i32; LITETREE_BUDGET],
    [i32; LITETREE_BUDGET],
    [u32; LITETREE_BUDGET],
) {
    assert_eq!(scores.len(), LITETREE_D * LITETREE_NS * LITETREE_K);
    assert_eq!(top20_ids.len(), LITETREE_D * LITETREE_K);

    let mut srank = vec![0usize; LITETREE_D * LITETREE_NS * LITETREE_K];
    let mut sscore = vec![f32::NEG_INFINITY; LITETREE_D * LITETREE_NS * LITETREE_K];
    let mut pairs = [(f32::NEG_INFINITY, 0usize); LITETREE_K];
    for j in 0..LITETREE_D {
        for s in 0..LITETREE_NS {
            let base = (j * LITETREE_NS + s) * LITETREE_K;
            for c in 0..LITETREE_K {
                let v = scores[base + c];
                pairs[c] = (if v.is_finite() { v } else { f32::NEG_INFINITY }, c);
            }
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for p in 0..LITETREE_K {
                sscore[base + p] = pairs[p].0;
                srank[base + p] = pairs[p].1;
            }
        }
    }

    let mut tokens = [0i32; LITETREE_BUDGET];
    let mut parents = [-1i32; LITETREE_BUDGET];
    let mut depths = [0i32; LITETREE_BUDGET];
    let mut anc_mask = [0u32; LITETREE_BUDGET];
    tokens[0] = root_id;
    parents[0] = -1;
    depths[0] = 0;
    anc_mask[0] = 1u32;

    let mut sc = [f64::NEG_INFINITY; LITETREE_BUDGET];
    let mut cum = [0.0f64; LITETREE_BUDGET];
    let mut row = [0usize; LITETREE_BUDGET];
    let mut slot = [0usize; LITETREE_BUDGET];
    let mut ptr = [0usize; LITETREE_BUDGET];
    let mut rk = [0usize; LITETREE_BUDGET];

    let root_base = (LITETREE_NS - 1) * LITETREE_K;
    sc[0] = sscore[root_base] as f64;
    cum[0] = 0.0;
    row[0] = 0;
    slot[0] = LITETREE_NS - 1;
    ptr[0] = 0;
    rk[0] = srank[root_base];

    for node in 1..LITETREE_BUDGET {
        let mut mx = f64::NEG_INFINITY;
        for &v in &sc[..node] {
            if v > mx {
                mx = v;
            }
        }
        let mut best_off = usize::MAX;
        let mut w = 0usize;
        for e in 0..node {
            if sc[e] == mx {
                let off = e * LITETREE_K + rk[e];
                if off < best_off {
                    best_off = off;
                    w = e;
                }
            }
        }
        let rank = rk[w];
        let r_w = row[w];
        let s_w = slot[w];
        let p_w = ptr[w];
        let c_w = cum[w];
        let depth = r_w + 1;

        tokens[node] = top20_ids[r_w * LITETREE_K + rank];
        parents[node] = w as i32;
        depths[node] = depth as i32;
        anc_mask[node] = anc_mask[w] | (1u32 << node);

        let nxt = p_w + 1;
        if nxt < LITETREE_K {
            let base = (r_w * LITETREE_NS + s_w) * LITETREE_K;
            sc[w] = c_w + sscore[base + nxt] as f64;
            rk[w] = srank[base + nxt];
            ptr[w] = nxt;
        } else {
            sc[w] = f64::NEG_INFINITY;
            rk[w] = 0;
            ptr[w] = nxt;
        }

        if depth < LITETREE_D {
            let cbase = (depth * LITETREE_NS + rank) * LITETREE_K;
            sc[node] = mx + sscore[cbase] as f64;
            cum[node] = mx;
            row[node] = depth;
            slot[node] = rank;
            ptr[node] = 0;
            rk[node] = srank[cbase];
        } else {
            sc[node] = f64::NEG_INFINITY;
            cum[node] = mx;
            row[node] = depth;
            slot[node] = rank;
            ptr[node] = 0;
            rk[node] = 0;
        }
    }

    (tokens, parents, depths, anc_mask)
}

/// Exact CPU mirror of `NVlabs/SoloSpec/serving/sglang_qwen38_onepass/qwen_onepass_runtime.py::best_first`:
/// expands up to `live_rows` (`0..=31`) live draft rows by cumulative FP64 log-probability
/// (tie-breaking on parent insertion order, then candidate rank) and pads any remaining slots
/// up to `LITETREE_BUDGET` (`32`) with `mask_id` while returning `valid` (`1..=32`).
pub(crate) fn build_litetree_cpu_live(
    scores: &[f32],
    top20_ids: &[i32],
    live_rows: usize,
    root_id: i32,
    mask_id: i32,
) -> (
    [i32; LITETREE_BUDGET],
    [i32; LITETREE_BUDGET],
    [i32; LITETREE_BUDGET],
    [u32; LITETREE_BUDGET],
    usize,
) {
    assert_eq!(scores.len(), LITETREE_D * LITETREE_NS * LITETREE_K);
    assert_eq!(top20_ids.len(), LITETREE_D * LITETREE_K);
    let live_rows = live_rows.min(LITETREE_D);

    #[derive(Clone, Copy)]
    struct HeapEntry {
        cum_lp: f64,
        parent: usize,
        rank: usize,
    }
    impl PartialEq for HeapEntry {
        fn eq(&self, other: &Self) -> bool {
            self.cum_lp.to_bits() == other.cum_lp.to_bits()
                && self.parent == other.parent
                && self.rank == other.rank
        }
    }
    impl Eq for HeapEntry {}
    impl PartialOrd for HeapEntry {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for HeapEntry {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            // Max-heap on `cum_lp`, tie-break smallest `parent`, then smallest `rank`.
            self.cum_lp
                .total_cmp(&other.cum_lp)
                .then_with(|| other.parent.cmp(&self.parent))
                .then_with(|| other.rank.cmp(&self.rank))
        }
    }

    let mut tokens = [mask_id; LITETREE_BUDGET];
    let mut parents = [-1i32; LITETREE_BUDGET];
    let mut depths = [0i32; LITETREE_BUDGET];
    let mut anc_mask = [0u32; LITETREE_BUDGET];
    tokens[0] = root_id;
    parents[0] = -1;
    depths[0] = 0;
    anc_mask[0] = 1u32;

    let mut heap: std::collections::BinaryHeap<HeapEntry> =
        std::collections::BinaryHeap::with_capacity(LITETREE_BUDGET * LITETREE_K);
    let offer = |heap: &mut std::collections::BinaryHeap<HeapEntry>,
                 parent: usize,
                 depth: usize,
                 slot: usize,
                 cum_lp: f64| {
        if depth < live_rows {
            let base = (depth * LITETREE_NS + slot) * LITETREE_K;
            for rank in 0..LITETREE_K {
                let lp = scores[base + rank];
                let lp64 = if lp.is_finite() { lp as f64 } else { -1e30 };
                heap.push(HeapEntry {
                    cum_lp: cum_lp + lp64,
                    parent,
                    rank,
                });
            }
        }
    };
    offer(&mut heap, 0, 0, LITETREE_K, 0.0);

    let mut valid = 1usize;
    while valid < LITETREE_BUDGET {
        let Some(top) = heap.pop() else {
            break;
        };
        let level = depths[top.parent] as usize;
        let node = valid;
        tokens[node] = top20_ids[level * LITETREE_K + top.rank];
        parents[node] = top.parent as i32;
        depths[node] = (level + 1) as i32;
        anc_mask[node] = anc_mask[top.parent] | (1u32 << node);
        valid += 1;
        offer(&mut heap, node, level + 1, top.rank, top.cum_lp);
    }

    for node in valid..LITETREE_BUDGET {
        let parent = (node - 1) / LITETREE_K;
        tokens[node] = mask_id;
        parents[node] = parent as i32;
        depths[node] = depths[parent] + 1;
        anc_mask[node] = anc_mask[parent] | (1u32 << node);
    }
    (tokens, parents, depths, anc_mask, valid)
}

/// Reusable on-GPU + pinned-host scratch for SoloSpec LiteTree scoring & tree verification.
/// Allocated only when `SoloSpecAdapter::litetree` is present (~24 MiB at `d = 5120`, 0 bytes otherwise).
pub(crate) struct LiteTreeWorkspace {
    d_top20_ids: DeviceBuf,
    d_top20_lp: DeviceBuf,
    h_top20_ids: PinnedHostBuf,
    d_uids: DeviceBuf,
    h_uids: PinnedHostBuf,
    h_u_embed_f32: PinnedHostBuf,
    d_u_embed_f32: DeviceBuf,
    d_u_embed_bf16: DeviceBuf,
    d_u_unary: DeviceBuf,
    d_u_parent_raw: DeviceBuf,
    d_u_parent: DeviceBuf,
    d_u_child: DeviceBuf,
    d_h_norm_bf16: DeviceBuf,
    d_hp_raw: DeviceBuf,
    d_hp: DeviceBuf,
    d_hp_bf16: DeviceBuf,
    d_mhm: DeviceBuf,
    d_hm_op: DeviceBuf,
    d_mph_op: DeviceBuf,
    d_none0: DeviceBuf,
    d_scores: DeviceBuf,
    h_scores: PinnedHostBuf,
    d_tree_parents: DeviceBuf,
    d_tree_depths: DeviceBuf,
    d_tree_anc_mask: DeviceBuf,
    d_accepted_nodes: DeviceBuf,
    d_carry_src_rows: DeviceBuf,
    d_full_k_ptrs: DeviceBuf,
    d_full_v_ptrs: DeviceBuf,
    num_full_kv: usize,
    vram_bytes: usize,
}

impl LiteTreeWorkspace {
    pub(crate) fn alloc(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        d_embed: usize,
        full_k_ptrs: &[u64],
        full_v_ptrs: &[u64],
    ) -> Result<Self, Box<dyn Error>> {
        assert_eq!(full_k_ptrs.len(), full_v_ptrs.len());
        let mut vram_bytes = 0usize;
        let mut alloc_d = |bytes: usize| -> Result<DeviceBuf, Box<dyn Error>> {
            let b = ctx.alloc_device(bytes.max(8))?;
            vram_bytes += b.len();
            Ok(b)
        };
        let d_top20_ids = alloc_d(LITETREE_D * LITETREE_K * 4)?;
        let d_top20_lp = alloc_d(LITETREE_D * LITETREE_K * 4)?;
        let h_top20_ids = ctx.alloc_pinned(LITETREE_D * LITETREE_K * 4)?;
        let d_uids = alloc_d(LITETREE_D * LITETREE_K * 4)?;
        let h_uids = ctx.alloc_pinned(LITETREE_D * LITETREE_K * 4)?;
        let h_u_embed_f32 = ctx.alloc_pinned(LITETREE_MAX_UNIQUE * d_embed * 4)?;
        let d_u_embed_f32 = alloc_d(LITETREE_MAX_UNIQUE * d_embed * 4)?;
        let d_u_embed_bf16 = alloc_d(LITETREE_MAX_UNIQUE * d_embed * 2)?;
        let d_u_unary = alloc_d(LITETREE_MAX_UNIQUE * 4)?;
        let d_u_parent_raw = alloc_d(LITETREE_MAX_UNIQUE * LITETREE_R * 4)?;
        let d_u_parent = alloc_d(LITETREE_MAX_UNIQUE * LITETREE_R * 4)?;
        let d_u_child = alloc_d(LITETREE_MAX_UNIQUE * LITETREE_R * 4)?;
        let d_h_norm_bf16 = alloc_d(LITETREE_D * d_embed * 2)?;
        let d_hp_raw = alloc_d(LITETREE_D * LITETREE_R * 4)?;
        let d_hp = alloc_d(LITETREE_D * LITETREE_R * 4)?;
        let d_hp_bf16 = alloc_d(LITETREE_D * LITETREE_OP_R * 2)?;
        let d_mhm = alloc_d(LITETREE_D * (LITETREE_R + LITETREE_MH) * 4)?;
        let d_hm_op = alloc_d(LITETREE_D * LITETREE_MH * 4)?;
        let d_mph_op = alloc_d(LITETREE_D * LITETREE_OP_R * 4)?;
        let d_none0 = alloc_d(LITETREE_D * 4)?;
        let d_scores = alloc_d(LITETREE_D * LITETREE_NS * LITETREE_K * 4)?;
        let h_scores = ctx.alloc_pinned(LITETREE_D * LITETREE_NS * LITETREE_K * 4)?;
        let d_tree_parents = alloc_d(LITETREE_BUDGET * 4)?;
        let d_tree_depths = alloc_d(LITETREE_BUDGET * 4)?;
        let d_tree_anc_mask = alloc_d(LITETREE_BUDGET * 4)?;
        let d_accepted_nodes = alloc_d(LITETREE_BUDGET * 4)?;
        let d_carry_src_rows = alloc_d(LITETREE_BUDGET * 4)?;
        let num_full_kv = full_k_ptrs.len();
        let d_full_k_ptrs = alloc_d(num_full_kv.max(1) * 8)?;
        let d_full_v_ptrs = alloc_d(num_full_kv.max(1) * 8)?;
        if num_full_kv > 0 {
            unsafe {
                stream.htod_async(
                    d_full_k_ptrs.ptr(),
                    full_k_ptrs.as_ptr() as *const u8,
                    num_full_kv * 8,
                )?;
                stream.htod_async(
                    d_full_v_ptrs.ptr(),
                    full_v_ptrs.as_ptr() as *const u8,
                    num_full_kv * 8,
                )?;
            }
        }
        Ok(Self {
            d_top20_ids,
            d_top20_lp,
            h_top20_ids,
            d_uids,
            h_uids,
            h_u_embed_f32,
            d_u_embed_f32,
            d_u_embed_bf16,
            d_u_unary,
            d_u_parent_raw,
            d_u_parent,
            d_u_child,
            d_h_norm_bf16,
            d_hp_raw,
            d_hp,
            d_hp_bf16,
            d_mhm,
            d_hm_op,
            d_mph_op,
            d_none0,
            d_scores,
            h_scores,
            d_tree_parents,
            d_tree_depths,
            d_tree_anc_mask,
            d_accepted_nodes,
            d_carry_src_rows,
            d_full_k_ptrs,
            d_full_v_ptrs,
            num_full_kv,
            vram_bytes,
        })
    }
}

fn resolve_solospec_mask_and_width(
    ckpt_dir: &Path,
    solospec_dir: &Path,
    vocab_size: usize,
) -> Result<(i32, usize, bool), Box<dyn Error>> {
    let mut cfg_mask_id: Option<i64> = None;
    let mut width_i64: i64 = SOLOSPEC_DEFAULT_WIDTH as i64;
    let mut checkpoint_onepass = false;
    let ss_cfg_path = solospec_dir.join("solospec_config.json");
    if ss_cfg_path.is_file() {
        let raw = fs::read(&ss_cfg_path)?;
        let j = parse_json(&raw).map_err(|e| format!("invalid {}: {e}", ss_cfg_path.display()))?;
        if let Some(mid) = j.get_i64("mask_token_id") {
            cfg_mask_id = Some(mid);
        }
        if let Some(w) = j.get_i64("width").or_else(|| j.get_i64("block_size")) {
            width_i64 = w;
        }
        if j.get_bool("one_pass").unwrap_or(false)
            || matches!(j.get_str("schedule"), Some("one_pass" | "onepass" | "one-pass"))
        {
            checkpoint_onepass = true;
        }
    }
    if !(2..=SOLOSPEC_DEFAULT_WIDTH as i64).contains(&width_i64) {
        return Err(format!(
            "unsupported SoloSpec block width {width_i64} (expected 2..={SOLOSPEC_DEFAULT_WIDTH})"
        )
        .into());
    }
    let width = width_i64 as usize;
    let check_mask_id = |mid: i64| -> Option<i32> {
        (mid >= 0 && mid <= i32::MAX as i64 && (mid as u64) < (vocab_size as u64))
            .then_some(mid as i32)
    };
    if let Some(mid) = cfg_mask_id {
        let Some(mid_i32) = check_mask_id(mid) else {
            return Err(format!(
                "invalid SoloSpec mask_token_id={mid} for vocab_size={vocab_size}"
            )
            .into());
        };
        return Ok((mid_i32, width, checkpoint_onepass));
    }

    // Fast path (~18 KiB): tokenizer_config.json `added_tokens_decoder`
    let tok_cfg_path = ckpt_dir.join("tokenizer_config.json");
    if tok_cfg_path.is_file() {
        let raw = fs::read(&tok_cfg_path)?;
        if let Ok(j) = parse_json(&raw) {
            if let Some(dec) = j.get("added_tokens_decoder").and_then(JsonVal::as_obj) {
                for (id_str, entry) in dec {
                    if entry.get_str("content") == Some("<|fim_pad|>") {
                        if let Ok(mid) = id_str.parse::<i64>() {
                            if let Some(mid_i32) = check_mask_id(mid) {
                                return Ok((mid_i32, width, checkpoint_onepass));
                            }
                        }
                    }
                }
            }
        }
    }

    // Fallback: tokenizer.json `added_tokens`
    let tok_json_path = ckpt_dir.join("tokenizer.json");
    if tok_json_path.is_file() {
        let raw = fs::read(&tok_json_path)?;
        if let Ok(j) = parse_json(&raw) {
            if let Some(arr) = j.get("added_tokens").and_then(JsonVal::as_arr) {
                for entry in arr {
                    if entry.get_str("content") == Some("<|fim_pad|>") {
                        if let Some(mid) = entry.get_i64("id") {
                            if let Some(mid_i32) = check_mask_id(mid) {
                                return Ok((mid_i32, width, checkpoint_onepass));
                            }
                        }
                    }
                }
            }
        }
    }

    Err(format!(
        "SoloSpec requires `<|fim_pad|>` in {}/tokenizer_config.json or tokenizer.json (or `mask_token_id` in solospec_config.json)",
        ckpt_dir.display()
    )
    .into())
}

/// Supported attention & GDN SoloSpec draft LoRA targets for a single decoder layer.
fn solospec_layer_target_specs(
    cfg: &Qwen35MoeConfig,
    l: usize,
) -> Vec<(String, usize, usize)> {
    let pfx = cfg.prefix.as_str();
    let d = cfg.hidden_size;
    let c_dim = cfg.linear_qkv_dim();
    let val_dim = cfg.linear_val_dim();
    let nh_v = cfg.linear_num_value_heads;
    let qg_dim = cfg.num_attention_heads * 2 * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let full_in_dim = cfg.num_attention_heads * cfg.head_dim;
    match cfg.layer_types[l] {
        LayerKind::LinearAttention => vec![
            (format!("{pfx}layers.{l}.linear_attn.in_proj_qkv.weight"), d, c_dim),
            (format!("{pfx}layers.{l}.linear_attn.in_proj_z.weight"), d, val_dim),
            (format!("{pfx}layers.{l}.linear_attn.in_proj_qkvz.weight"), d, c_dim + val_dim),
            (format!("{pfx}layers.{l}.linear_attn.in_proj_a.weight"), d, nh_v),
            (format!("{pfx}layers.{l}.linear_attn.in_proj_b.weight"), d, nh_v),
            (format!("{pfx}layers.{l}.linear_attn.out_proj.weight"), val_dim, d),
        ],
        LayerKind::FullAttention => vec![
            (format!("{pfx}layers.{l}.self_attn.q_proj.weight"), d, qg_dim),
            (format!("{pfx}layers.{l}.self_attn.k_proj.weight"), d, kv_dim),
            (format!("{pfx}layers.{l}.self_attn.v_proj.weight"), d, kv_dim),
            (format!("{pfx}layers.{l}.self_attn.o_proj.weight"), full_in_dim, d),
        ],
    }
}

/// CPU-only validation of a SoloSpec adapter directory against a Qwen3.5/Qwen3.8 config.
pub(crate) fn validate_solospec_cpu(
    ckpt_dir: &Path,
    cfg: &Qwen35MoeConfig,
    solospec_dir: &Path,
) -> Result<(PeftLoraAdapter, i32, usize, bool), Box<dyn Error>> {
    let adapter = PeftLoraAdapter::open(solospec_dir)?;
    if adapter.fan_in_fan_out {
        return Err("SoloSpec does not support fan_in_fan_out=true LoRA adapters".into());
    }
    let (mask_token_id, width, checkpoint_onepass) =
        resolve_solospec_mask_and_width(ckpt_dir, solospec_dir, cfg.vocab_size)?;

    let mut matched: HashSet<String> = HashSet::new();
    for l in 0..cfg.num_hidden_layers {
        for (w_name, expected_in, expected_out) in solospec_layer_target_specs(cfg, l) {
            if let Some(pair) = adapter.find_for_weight(&w_name) {
                if pair.rank == 0 {
                    return Err(format!(
                        "SoloSpec LoRA rank must be >= 1 on layer {l} ({})",
                        pair.module_key
                    )
                    .into());
                }
                if expected_in > 8 && expected_in % 8 != 0 {
                    return Err(format!(
                        "SoloSpec LoRA input dimension {expected_in} on layer {l} ({}) must be a multiple of 8 for 16-byte BF16 GEMM loads",
                        pair.module_key
                    )
                    .into());
                }
                if pair.in_features != expected_in || pair.out_features != expected_out {
                    return Err(format!(
                        "SoloSpec LoRA shape mismatch on layer {l} ({}): got [{}, {}], expected [{expected_out}, {expected_in}]",
                        pair.module_key, pair.out_features, pair.in_features
                    )
                    .into());
                }
                matched.insert(pair.module_key.clone());
            }
        }
    }
    if matched.is_empty() {
        return Err(format!(
            "SoloSpec adapter {} matched 0 supported attention/GDN layers in model",
            solospec_dir.display()
        )
        .into());
    }
    let unmatched = adapter.unmatched_keys(&matched);
    if !unmatched.is_empty() {
        return Err(format!(
            "SoloSpec adapter {} has {} unsupported/unmatched LoRA target(s) (supported: self_attn.{{q,k,v,o}}_proj and linear_attn.{{in_proj_qkv,in_proj_z,in_proj_qkvz,in_proj_a,in_proj_b,out_proj}}): {:?}",
            solospec_dir.display(),
            unmatched.len(),
            &unmatched[..unmatched.len().min(6)]
        )
        .into());
    }
    Ok((adapter, mask_token_id, width, checkpoint_onepass))
}

impl SoloSpecAdapter {
    fn upload_factor(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        adapter: &PeftLoraAdapter,
        w_name: &str,
        expected_in: usize,
        expected_out: usize,
        max_rank: &mut usize,
        max_out_dim: &mut usize,
        vram_bytes: &mut usize,
        applied_modules: &mut usize,
    ) -> Result<Option<SoloSpecLoraFactor>, Box<dyn Error>> {
        let Some(pair) = adapter.find_for_weight(w_name) else {
            return Ok(None);
        };
        let (a_f32, b_f32) = adapter.read_ab_f32(pair)?;
        // Pad rank up to a multiple of 8 so `m3tis_linear_bf16`'s 16-byte (`uint4`)
        // row loads on `lora_B[out_dim, K]` and `d_lora_mid[m, K]` are always aligned for
        // arbitrary PEFT ranks (e.g. rank 12 or 20), with exact zero contribution.
        let padded_rank = pair.rank.div_ceil(8) * 8;
        let mut a_bf16 = vec![0u16; padded_rank * expected_in];
        for (dst, &v) in a_bf16[..pair.rank * expected_in].iter_mut().zip(a_f32.iter()) {
            *dst = f32_to_bf16(v);
        }
        let mut b_bf16 = vec![0u16; expected_out * padded_rank];
        for row in 0..expected_out {
            let src_row = &b_f32[row * pair.rank..(row + 1) * pair.rank];
            let dst_row = &mut b_bf16[row * padded_rank..row * padded_rank + pair.rank];
            for (dst, &v) in dst_row.iter_mut().zip(src_row.iter()) {
                *dst = f32_to_bf16(v * pair.scale);
            }
        }
        let lora_a = ctx.alloc_device(a_bf16.len() * 2)?;
        let lora_b_scaled = ctx.alloc_device(b_bf16.len() * 2)?;
        unsafe {
            stream.htod_async(lora_a.ptr(), a_bf16.as_ptr() as *const u8, a_bf16.len() * 2)?;
            stream.htod_async(
                lora_b_scaled.ptr(),
                b_bf16.as_ptr() as *const u8,
                b_bf16.len() * 2,
            )?;
        }
        *vram_bytes += lora_a.len() + lora_b_scaled.len();
        *max_rank = (*max_rank).max(padded_rank);
        *max_out_dim = (*max_out_dim).max(expected_out);
        *applied_modules += 1;
        Ok(Some(SoloSpecLoraFactor {
            lora_a,
            lora_b_scaled,
            rank: padded_rank,
            in_dim: expected_in,
            out_dim: expected_out,
        }))
    }

    fn load(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        cfg: &Qwen35MoeConfig,
        embed: &EmbedTable,
        ckpt_dir: &Path,
        solospec_dir: &Path,
        pfx: &str,
    ) -> Result<Self, Box<dyn Error>> {
        let (adapter, mask_token_id, width, mut checkpoint_onepass) =
            validate_solospec_cpu(ckpt_dir, cfg, solospec_dir)?;

        let d = cfg.hidden_size;
        let c_dim = cfg.linear_qkv_dim();
        let val_dim = cfg.linear_val_dim();
        let nh_v = cfg.linear_num_value_heads;
        let qg_dim = cfg.num_attention_heads * 2 * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let full_in_dim = cfg.num_attention_heads * cfg.head_dim;
        let mut layers: Vec<SoloSpecLayerLoras> = Vec::with_capacity(cfg.num_hidden_layers);
        let mut applied_modules = 0usize;
        let mut max_rank = 0usize;
        let mut max_out_dim = d;
        let mut vram_bytes = 0usize;

        for l in 0..cfg.num_hidden_layers {
            let mut ll = SoloSpecLayerLoras::default();
            match cfg.layer_types[l] {
                LayerKind::LinearAttention => {
                    ll.in_proj_qkv = Self::upload_factor(
                        ctx, stream, &adapter,
                        &format!("{pfx}layers.{l}.linear_attn.in_proj_qkv.weight"),
                        d, c_dim, &mut max_rank, &mut max_out_dim, &mut vram_bytes, &mut applied_modules,
                    )?;
                    ll.in_proj_z = Self::upload_factor(
                        ctx, stream, &adapter,
                        &format!("{pfx}layers.{l}.linear_attn.in_proj_z.weight"),
                        d, val_dim, &mut max_rank, &mut max_out_dim, &mut vram_bytes, &mut applied_modules,
                    )?;
                    ll.in_proj_qkvz = Self::upload_factor(
                        ctx, stream, &adapter,
                        &format!("{pfx}layers.{l}.linear_attn.in_proj_qkvz.weight"),
                        d, c_dim + val_dim, &mut max_rank, &mut max_out_dim, &mut vram_bytes, &mut applied_modules,
                    )?;
                    ll.in_proj_a = Self::upload_factor(
                        ctx, stream, &adapter,
                        &format!("{pfx}layers.{l}.linear_attn.in_proj_a.weight"),
                        d, nh_v, &mut max_rank, &mut max_out_dim, &mut vram_bytes, &mut applied_modules,
                    )?;
                    ll.in_proj_b = Self::upload_factor(
                        ctx, stream, &adapter,
                        &format!("{pfx}layers.{l}.linear_attn.in_proj_b.weight"),
                        d, nh_v, &mut max_rank, &mut max_out_dim, &mut vram_bytes, &mut applied_modules,
                    )?;
                    ll.out_proj = Self::upload_factor(
                        ctx, stream, &adapter,
                        &format!("{pfx}layers.{l}.linear_attn.out_proj.weight"),
                        val_dim, d, &mut max_rank, &mut max_out_dim, &mut vram_bytes, &mut applied_modules,
                    )?;
                }
                LayerKind::FullAttention => {
                    ll.q_proj = Self::upload_factor(
                        ctx, stream, &adapter,
                        &format!("{pfx}layers.{l}.self_attn.q_proj.weight"),
                        d, qg_dim, &mut max_rank, &mut max_out_dim, &mut vram_bytes, &mut applied_modules,
                    )?;
                    ll.k_proj = Self::upload_factor(
                        ctx, stream, &adapter,
                        &format!("{pfx}layers.{l}.self_attn.k_proj.weight"),
                        d, kv_dim, &mut max_rank, &mut max_out_dim, &mut vram_bytes, &mut applied_modules,
                    )?;
                    ll.v_proj = Self::upload_factor(
                        ctx, stream, &adapter,
                        &format!("{pfx}layers.{l}.self_attn.v_proj.weight"),
                        d, kv_dim, &mut max_rank, &mut max_out_dim, &mut vram_bytes, &mut applied_modules,
                    )?;
                    ll.out_proj = Self::upload_factor(
                        ctx, stream, &adapter,
                        &format!("{pfx}layers.{l}.self_attn.o_proj.weight"),
                        full_in_dim, d, &mut max_rank, &mut max_out_dim, &mut vram_bytes, &mut applied_modules,
                    )?;
                }
            }
            layers.push(ll);
        }
        stream.synchronize()?;

        let mut mask_embed_f32 = vec![0.0f32; d];
        embed.gather_f32(&[mask_token_id], &mut mask_embed_f32);

        let litetree = SoloSpecTreeHead::load_if_present(ctx, stream, d, solospec_dir, width)?;
        if let Some(ref lt) = litetree {
            vram_bytes += lt.vram_bytes();
            if lt.is_onepass() {
                checkpoint_onepass = true;
            }
        }

        Ok(Self {
            layers,
            max_rank,
            max_out_dim,
            width,
            mask_token_id,
            checkpoint_onepass,
            mask_embed_f32,
            litetree,
            vram_bytes,
            applied_modules,
        })
    }
}

/// Reusable on-GPU FP32 LoRA `(A, B)` staging buffers used only during checkpoint load.
struct LoraScratch {
    d_a: DeviceBuf,
    d_b: DeviceBuf,
}

fn bytes_to_f32_vec(raw: &[u8], dtype: &str) -> Result<Vec<f32>, Box<dyn Error>> {
    match dtype {
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(format!("unsupported float tensor dtype: {other}").into()),
    }
}

fn bytes_to_bf16_vec(raw: &[u8], dtype: &str) -> Result<Vec<u16>, Box<dyn Error>> {
    match dtype {
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect()),
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32_to_bf16(f32::from_le_bytes(c.try_into().unwrap())))
            .collect()),
        other => Err(format!("unsupported bf16-convertible dtype: {other}").into()),
    }
}

fn upload_bf16_tensor(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    uploader: &mut PinnedUploader,
    name: &str,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let loc = st.get(name)?;
    let raw = st.read_vec(name)?;
    let bf16 = bytes_to_bf16_vec(&raw, &loc.dtype)?;
    let bytes = unsafe { std::slice::from_raw_parts(bf16.as_ptr() as *const u8, bf16.len() * 2) };
    Ok(uploader.upload_bytes(ctx, stream, bytes)?)
}

fn upload_stacked_bf16_tensors(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    uploader: &mut PinnedUploader,
    names: &[&str],
) -> Result<DeviceBuf, Box<dyn Error>> {
    let mut all = Vec::new();
    for &name in names {
        let loc = st.get(name)?;
        let raw = st.read_vec(name)?;
        all.extend_from_slice(&bytes_to_bf16_vec(&raw, &loc.dtype)?);
    }
    let bytes = unsafe { std::slice::from_raw_parts(all.as_ptr() as *const u8, all.len() * 2) };
    Ok(uploader.upload_bytes(ctx, stream, bytes)?)
}

pub(crate) fn upload_f32_tensor(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    uploader: &mut PinnedUploader,
    name: &str,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let loc = st.get(name)?;
    let raw = st.read_vec(name)?;
    let f32v = bytes_to_f32_vec(&raw, &loc.dtype)?;
    let bytes = unsafe { std::slice::from_raw_parts(f32v.as_ptr() as *const u8, f32v.len() * 4) };
    Ok(uploader.upload_bytes(ctx, stream, bytes)?)
}

fn validate_exl3_dense_headers(
    st: &SafetensorsIndex,
    base_name: &str,
    expect_n: usize,
    expect_k: usize,
) -> Result<(usize, usize, i32, Codebook), Box<dyn Error>> {
    let tr_name = format!("{base_name}.trellis");
    let suh_name = format!("{base_name}.suh");
    let svh_name = format!("{base_name}.svh");
    let mul1_name = format!("{base_name}.mul1");
    let cb = if st.tensors.contains_key(&mul1_name) {
        Codebook::Mul1
    } else {
        Codebook::Mcg
    };
    let tr_loc = st.get(&tr_name)?;
    if tr_loc.shape.len() != 3 {
        return Err(format!(
            "EXL3 trellis rank mismatch for {base_name}: got rank {} (expected 3)",
            tr_loc.shape.len()
        )
        .into());
    }
    let suh_loc = st.get(&suh_name)?;
    let svh_loc = st.get(&svh_name)?;
    let k_dim = tr_loc.shape[0].checked_mul(16).ok_or("EXL3 k_dim overflow")?;
    let n_dim = tr_loc.shape[1].checked_mul(16).ok_or("EXL3 n_dim overflow")?;
    if k_dim == 0 || n_dim == 0 || k_dim % 128 != 0 || n_dim % 128 != 0 {
        return Err(format!(
            "EXL3 dimensions must be positive multiples of 128 for {base_name}: got [{n_dim}, {k_dim}]"
        )
        .into());
    }
    if k_dim != expect_k || n_dim != expect_n {
        return Err(format!(
            "EXL3 shape mismatch for {base_name}: got [{n_dim}, {k_dim}] expected [{expect_n}, {expect_k}]"
        )
        .into());
    }
    if tr_loc.shape[2] == 0 || tr_loc.shape[2] % 8 != 0 {
        return Err(format!(
            "EXL3 invalid trellis pack dim {} for {base_name}",
            tr_loc.shape[2]
        )
        .into());
    }
    let k2 = i32::try_from(tr_loc.shape[2] / 8)?;
    if !(2..=16).contains(&k2) {
        return Err(format!("EXL3 unsupported k2={k2} for {base_name}").into());
    }
    let exp_tr = tr_loc.shape[0]
        .checked_mul(tr_loc.shape[1])
        .and_then(|v| v.checked_mul(16))
        .and_then(|v| v.checked_mul(k2 as usize))
        .ok_or("EXL3 trellis byte size overflow")?;
    if tr_loc.nbytes != exp_tr {
        return Err(format!(
            "EXL3 trellis byte length mismatch for {base_name}: got {}, expected {exp_tr}",
            tr_loc.nbytes
        )
        .into());
    }
    let exp_suh = k_dim.checked_mul(2).ok_or("EXL3 suh byte size overflow")?;
    if suh_loc.dtype != "F16" || suh_loc.nbytes != exp_suh {
        return Err(format!(
            "EXL3 suh mismatch for {base_name}: dtype={} bytes={} (expected F16, {exp_suh} bytes)",
            suh_loc.dtype,
            suh_loc.nbytes,
        )
        .into());
    }
    let exp_svh = n_dim.checked_mul(2).ok_or("EXL3 svh byte size overflow")?;
    if svh_loc.dtype != "F16" || svh_loc.nbytes != exp_svh {
        return Err(format!(
            "EXL3 svh mismatch for {base_name}: dtype={} bytes={} (expected F16, {exp_svh} bytes)",
            svh_loc.dtype,
            svh_loc.nbytes,
        )
        .into());
    }
    Ok((n_dim, k_dim, k2, cb))
}

fn upload_direct_exl3_weight_validated(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    uploader: &mut PinnedUploader,
    base_name: &str,
    n_dim: usize,
    k_dim: usize,
    k2: i32,
    cb: Codebook,
) -> Result<Exl3Weight, Box<dyn Error>> {
    let tr_name = format!("{base_name}.trellis");
    let suh_name = format!("{base_name}.suh");
    let svh_name = format!("{base_name}.svh");
    let trellis = uploader.upload_tensor(ctx, stream, st, &tr_name)?;
    let suh = uploader.upload_tensor(ctx, stream, st, &suh_name)?;
    let svh = uploader.upload_tensor(ctx, stream, st, &svh_name)?;
    Ok(Exl3Weight {
        trellis,
        suh,
        svh,
        n: n_dim,
        k: k_dim,
        k2,
        cb,
    })
}

pub(crate) fn upload_direct_exl3_weight(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    uploader: &mut PinnedUploader,
    base_name: &str,
    expect_n: usize,
    expect_k: usize,
) -> Result<Exl3Weight, Box<dyn Error>> {
    let (n_dim, k_dim, k2, cb) = validate_exl3_dense_headers(st, base_name, expect_n, expect_k)?;
    upload_direct_exl3_weight_validated(ctx, stream, st, uploader, base_name, n_dim, k_dim, k2, cb)
}

fn read_single_cached_dense(
    reader: &mut WeightCacheReader,
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    key: &str,
    expect_n: usize,
    expect_k: usize,
) -> Result<Option<DenseWeight>, Box<dyn Error>> {
    match reader.peek_kind(key) {
        Some(WeightEntryKind::Q4) => Ok(Some(DenseWeight::Q4(
            reader.read_q4(ctx, stream, key, expect_n, expect_k)?,
        ))),
        Some(WeightEntryKind::Q3) => Ok(Some(DenseWeight::Q3(
            reader.read_q3(ctx, stream, key, expect_n, expect_k)?,
        ))),
        Some(WeightEntryKind::RawDeviceBuf) => Ok(Some(DenseWeight::Bf16 {
            buf: reader.read_raw_buf(ctx, stream, key, Some(expect_n * expect_k * 2))?,
            n: expect_n,
            k: expect_k,
        })),
        Some(WeightEntryKind::HostBlob) => Err(crate::weight_cache::weight_cache_data_err(
            format!("M3TISWGT unexpected HostBlob for dense tensor '{key}'"),
        )),
        None => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn read_or_upload_cached_dense(
    reader: &mut WeightCacheReader,
    uploader: &mut PinnedUploader,
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    key: &str,
    parts: &[(&str, usize, usize)],
) -> Result<DenseWeight, Box<dyn Error>> {
    let total_n: usize = parts.iter().map(|p| p.1).sum();
    let k = parts[0].2;
    if let Some(w) = read_single_cached_dense(reader, ctx, stream, key, total_n, k)? {
        return Ok(w);
    }
    if parts.len() == 1 {
        let (base_name, pn, pk) = parts[0];
        return Ok(DenseWeight::Exl3(upload_direct_exl3_weight(
            ctx, stream, st, uploader, base_name, pn, pk,
        )?));
    }
    let mut out = Vec::with_capacity(parts.len());
    for (i, &(base_name, pn, pk)) in parts.iter().enumerate() {
        let pkey = format!("{key}.p{i}");
        if let Some(w) = read_single_cached_dense(reader, ctx, stream, &pkey, pn, pk)? {
            out.push(w);
        } else {
            out.push(DenseWeight::Exl3(upload_direct_exl3_weight(
                ctx, stream, st, uploader, base_name, pn, pk,
            )?));
        }
    }
    Ok(DenseWeight::Stacked(out))
}

fn try_load_qwen_dense_from_cache(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    cfg: &Qwen35MoeConfig,
    reader: &mut WeightCacheReader,
    uploader: &mut PinnedUploader,
) -> Result<(Vec<Qwen35Layer>, DeviceBuf, DenseWeight, usize), Box<dyn Error>> {
    let pfx = &cfg.prefix;
    let d = cfg.hidden_size;
    let c_dim = cfg.linear_qkv_dim();
    let val_dim = cfg.linear_val_dim();
    let nh_q = cfg.num_attention_heads;
    let nh_kv = cfg.num_key_value_heads;
    let sh_i = cfg.shared_expert_intermediate_size;
    let dense_i = cfg.intermediate_size;
    let mut dense_vram_bytes = 0usize;
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    let mut lin_idx = 0usize;
    let mut full_idx = 0usize;

    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{pfx}layers.{l}");
        let input_layernorm = reader.read_raw_buf(ctx, stream, &format!("l{l}.in_norm"), Some(d * 2))?;
        let post_attention_layernorm = reader.read_raw_buf(ctx, stream, &format!("l{l}.post_norm"), Some(d * 2))?;
        dense_vram_bytes += input_layernorm.len() + post_attention_layernorm.len();

        let attn = match cfg.layer_types[l] {
            LayerKind::LinearAttention => {
                let qkv_name = format!("{lp}.linear_attn.in_proj_qkv");
                let z_name = format!("{lp}.linear_attn.in_proj_z");
                let out_name = format!("{lp}.linear_attn.out_proj");
                let in_proj_qkvz = read_or_upload_cached_dense(
                    reader, uploader, ctx, stream, st,
                    &format!("l{l}.lin.qkvz"),
                    &[(&qkv_name, c_dim, d), (&z_name, val_dim, d)],
                )?;
                let in_proj_ab = reader.read_raw_buf(
                    ctx,
                    stream,
                    &format!("l{l}.lin.ab"),
                    Some(2 * cfg.linear_num_value_heads * d * 2),
                )?;
                let conv1d_w = reader.read_raw_buf(
                    ctx,
                    stream,
                    &format!("l{l}.lin.conv"),
                    Some(c_dim * cfg.linear_conv_kernel_dim * 2),
                )?;
                let a_log = reader.read_raw_buf(
                    ctx,
                    stream,
                    &format!("l{l}.lin.alog"),
                    Some(cfg.linear_num_value_heads * 4),
                )?;
                let dt_bias = reader.read_raw_buf(
                    ctx,
                    stream,
                    &format!("l{l}.lin.dt"),
                    Some(cfg.linear_num_value_heads * 4),
                )?;
                let norm_w = reader.read_raw_buf(
                    ctx,
                    stream,
                    &format!("l{l}.lin.norm"),
                    Some(cfg.linear_value_head_dim * 2),
                )?;
                let out_proj = read_or_upload_cached_dense(
                    reader, uploader, ctx, stream, st,
                    &format!("l{l}.lin.out"),
                    &[(&out_name, d, val_dim)],
                )?;
                dense_vram_bytes += in_proj_qkvz.vram_bytes()
                    + in_proj_ab.len()
                    + conv1d_w.len()
                    + a_log.len()
                    + dt_bias.len()
                    + norm_w.len()
                    + out_proj.vram_bytes();
                let w = LinearAttnWeights {
                    lin_idx,
                    in_proj_qkvz,
                    in_proj_ab,
                    conv1d_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out_proj,
                };
                lin_idx += 1;
                LayerAttn::Linear(w)
            }
            LayerKind::FullAttention => {
                let q_name = format!("{lp}.self_attn.q_proj");
                let k_name = format!("{lp}.self_attn.k_proj");
                let v_name = format!("{lp}.self_attn.v_proj");
                let o_name = format!("{lp}.self_attn.o_proj");
                let qkv_proj = read_or_upload_cached_dense(
                    reader, uploader, ctx, stream, st,
                    &format!("l{l}.full.qkv"),
                    &[
                        (&q_name, nh_q * 2 * cfg.head_dim, d),
                        (&k_name, nh_kv * cfg.head_dim, d),
                        (&v_name, nh_kv * cfg.head_dim, d),
                    ],
                )?;
                let o_proj = read_or_upload_cached_dense(
                    reader, uploader, ctx, stream, st,
                    &format!("l{l}.full.o"),
                    &[(&o_name, d, nh_q * cfg.head_dim)],
                )?;
                let q_norm_w = reader.read_raw_buf(ctx, stream, &format!("l{l}.full.qn"), Some(cfg.head_dim * 2))?;
                let k_norm_w = reader.read_raw_buf(ctx, stream, &format!("l{l}.full.kn"), Some(cfg.head_dim * 2))?;
                dense_vram_bytes += qkv_proj.vram_bytes()
                    + o_proj.vram_bytes()
                    + q_norm_w.len()
                    + k_norm_w.len();
                let w = FullAttnWeights {
                    full_idx,
                    qkv_proj,
                    o_proj,
                    q_norm_w,
                    k_norm_w,
                };
                full_idx += 1;
                LayerAttn::Full(w)
            }
        };

        let ffn = if cfg.is_dense {
            let g_name = format!("{lp}.mlp.gate_proj");
            let u_name = format!("{lp}.mlp.up_proj");
            let d_name = format!("{lp}.mlp.down_proj");
            let gate_up_proj = read_or_upload_cached_dense(
                reader, uploader, ctx, stream, st,
                &format!("l{l}.mlp.gu"),
                &[(&g_name, dense_i, d), (&u_name, dense_i, d)],
            )?;
            let down_proj = read_or_upload_cached_dense(
                reader, uploader, ctx, stream, st,
                &format!("l{l}.mlp.down"),
                &[(&d_name, d, dense_i)],
            )?;
            dense_vram_bytes += gate_up_proj.vram_bytes() + down_proj.vram_bytes();
            LayerFfn::Dense {
                gate_up_proj,
                down_proj,
            }
        } else {
            let router_shgate_w = reader.read_raw_buf(
                ctx,
                stream,
                &format!("l{l}.moe.rsg"),
                Some((cfg.num_experts + 1) * d * 2),
            )?;
            let g_name = format!("{lp}.mlp.shared_expert.gate_proj");
            let u_name = format!("{lp}.mlp.shared_expert.up_proj");
            let d_name = format!("{lp}.mlp.shared_expert.down_proj");
            let shared_gu_proj = read_or_upload_cached_dense(
                reader, uploader, ctx, stream, st,
                &format!("l{l}.moe.sgu"),
                &[(&g_name, sh_i, d), (&u_name, sh_i, d)],
            )?;
            let shared_down_proj = read_or_upload_cached_dense(
                reader, uploader, ctx, stream, st,
                &format!("l{l}.moe.sdown"),
                &[(&d_name, d, sh_i)],
            )?;
            dense_vram_bytes += router_shgate_w.len()
                + shared_gu_proj.vram_bytes()
                + shared_down_proj.vram_bytes();
            LayerFfn::Moe {
                router_shgate_w,
                shared_gu_proj,
                shared_down_proj,
            }
        };

        layers.push(Qwen35Layer {
            input_layernorm,
            post_attention_layernorm,
            attn,
            ffn,
        });
    }

    let final_norm = reader.read_raw_buf(ctx, stream, "final_norm", Some(d * 2))?;
    let lm_head = read_or_upload_cached_dense(
        reader, uploader, ctx, stream, st,
        "lm_head",
        &[("lm_head", cfg.vocab_size, d)],
    )?;
    dense_vram_bytes += final_norm.len() + lm_head.vram_bytes();
    uploader.sync(stream)?;
    Ok((layers, final_norm, lm_head, dense_vram_bytes))
}

fn save_qwen_dense_to_cache(
    writer: &mut WeightCacheWriter<'_>,
    stream: &Stream,
    layers: &[Qwen35Layer],
    final_norm: &DeviceBuf,
    lm_head: &DenseWeight,
) -> Result<(), Box<dyn Error>> {
    for (l, layer) in layers.iter().enumerate() {
        writer.write_raw_buf(stream, &format!("l{l}.in_norm"), &layer.input_layernorm)?;
        writer.write_raw_buf(stream, &format!("l{l}.post_norm"), &layer.post_attention_layernorm)?;
        match &layer.attn {
            LayerAttn::Linear(la) => {
                la.in_proj_qkvz.write_to_cache(writer, stream, &format!("l{l}.lin.qkvz"))?;
                writer.write_raw_buf(stream, &format!("l{l}.lin.ab"), &la.in_proj_ab)?;
                writer.write_raw_buf(stream, &format!("l{l}.lin.conv"), &la.conv1d_w)?;
                writer.write_raw_buf(stream, &format!("l{l}.lin.alog"), &la.a_log)?;
                writer.write_raw_buf(stream, &format!("l{l}.lin.dt"), &la.dt_bias)?;
                writer.write_raw_buf(stream, &format!("l{l}.lin.norm"), &la.norm_w)?;
                la.out_proj.write_to_cache(writer, stream, &format!("l{l}.lin.out"))?;
            }
            LayerAttn::Full(fa) => {
                fa.qkv_proj.write_to_cache(writer, stream, &format!("l{l}.full.qkv"))?;
                fa.o_proj.write_to_cache(writer, stream, &format!("l{l}.full.o"))?;
                writer.write_raw_buf(stream, &format!("l{l}.full.qn"), &fa.q_norm_w)?;
                writer.write_raw_buf(stream, &format!("l{l}.full.kn"), &fa.k_norm_w)?;
            }
        }
        match &layer.ffn {
            LayerFfn::Dense { gate_up_proj, down_proj } => {
                gate_up_proj.write_to_cache(writer, stream, &format!("l{l}.mlp.gu"))?;
                down_proj.write_to_cache(writer, stream, &format!("l{l}.mlp.down"))?;
            }
            LayerFfn::Moe {
                router_shgate_w,
                shared_gu_proj,
                shared_down_proj,
            } => {
                writer.write_raw_buf(stream, &format!("l{l}.moe.rsg"), router_shgate_w)?;
                shared_gu_proj.write_to_cache(writer, stream, &format!("l{l}.moe.sgu"))?;
                shared_down_proj.write_to_cache(writer, stream, &format!("l{l}.moe.sdown"))?;
            }
        }
    }
    writer.write_raw_buf(stream, "final_norm", final_norm)?;
    lm_head.write_to_cache(writer, stream, "lm_head")?;
    Ok(())
}

/// What a PEFT adapter did to the dense weights, counted in target modules.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct AdapterStats {
    /// LoRA fused into packed Q4 / Q3 / BF16 weights.
    merged: usize,
    /// LoRA kept beside native EXL3 weights.
    runtime: usize,
    /// Whole router or shared-gate weights replaced.
    full: usize,
    max_runtime_rank: usize,
    runtime_vram_bytes: usize,
}

impl AdapterStats {
    fn modules(&self) -> usize {
        self.merged + self.runtime + self.full
    }
}

/// Applies the parts of a PEFT adapter that live outside the packed weights: runtime LoRA on native
/// EXL3 projections, and full router / shared-gate overrides. Cold and warm loads both end with it.
///
/// `matched` holds the modules `load_dense_weight` merged on a cold load. A warm load passes
/// `merged_in_cache` instead, because the weight cache stores those weights already merged.
/// Errors if any module of the adapter was not used.
#[allow(clippy::too_many_arguments)]
fn attach_adapter(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    uploader: &mut PinnedUploader,
    adapter: &PeftLoraAdapter,
    cfg: &Qwen35MoeConfig,
    layers: &mut [Qwen35Layer],
    lm_head: &mut DenseWeight,
    mut matched: HashSet<String>,
    merged_in_cache: bool,
) -> Result<AdapterStats, Box<dyn Error>> {
    let d = cfg.hidden_size;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let (dense_i, sh_i) = (cfg.intermediate_size, cfg.shared_expert_intermediate_size);
    let mut stats = AdapterStats::default();

    // `parts` lists the projections stacked in `weight` as `(base name, n, k)`.
    let mut attach = |weight: &mut DenseWeight, parts: &[(String, usize, usize)]| -> Result<(), Box<dyn Error>> {
        let mut lora = Vec::new();
        let mut col_off = 0usize;
        for (i, (base_name, n, k)) in parts.iter().enumerate() {
            if let Some(pair) = adapter.find_for_weight(base_name) {
                check_lora_shape(pair, base_name, *n, *k)?;
                if matches!(weight.stacked_part(i), DenseWeight::Exl3(_)) {
                    lora.push(RtLora::upload(ctx, stream, uploader, adapter, pair, col_off)?);
                    matched.insert(pair.module_key.clone());
                } else if merged_in_cache {
                    matched.insert(pair.module_key.clone());
                }
            }
            col_off += n;
        }
        stats.runtime += lora.len();
        for p in &lora {
            stats.max_runtime_rank = stats.max_runtime_rank.max(p.rank);
            stats.runtime_vram_bytes += p.vram_bytes();
        }
        let base = std::mem::replace(weight, DenseWeight::Stacked(Vec::new()));
        *weight = base.with_lora(lora);
        Ok(())
    };
    for (l, layer) in layers.iter_mut().enumerate() {
        let part = |name: &str, n: usize, k: usize| (format!("{}layers.{l}.{name}", cfg.prefix), n, k);
        match &mut layer.attn {
            LayerAttn::Linear(la) => {
                let (c_dim, val_dim) = (cfg.linear_qkv_dim(), cfg.linear_val_dim());
                attach(&mut la.in_proj_qkvz, &[
                    part("linear_attn.in_proj_qkv", c_dim, d),
                    part("linear_attn.in_proj_z", val_dim, d),
                ])?;
                attach(&mut la.out_proj, &[part("linear_attn.out_proj", d, val_dim)])?;
            }
            LayerAttn::Full(fa) => {
                attach(&mut fa.qkv_proj, &[
                    part("self_attn.q_proj", 2 * q_dim, d),
                    part("self_attn.k_proj", kv_dim, d),
                    part("self_attn.v_proj", kv_dim, d),
                ])?;
                attach(&mut fa.o_proj, &[part("self_attn.o_proj", d, q_dim)])?;
            }
        }
        match &mut layer.ffn {
            LayerFfn::Dense { gate_up_proj, down_proj } => {
                attach(gate_up_proj, &[part("mlp.gate_proj", dense_i, d), part("mlp.up_proj", dense_i, d)])?;
                attach(down_proj, &[part("mlp.down_proj", d, dense_i)])?;
            }
            LayerFfn::Moe { shared_gu_proj, shared_down_proj, .. } => {
                attach(shared_gu_proj, &[
                    part("mlp.shared_expert.gate_proj", sh_i, d),
                    part("mlp.shared_expert.up_proj", sh_i, d),
                ])?;
                attach(shared_down_proj, &[part("mlp.shared_expert.down_proj", d, sh_i)])?;
            }
        }
    }
    attach(lm_head, &[("lm_head".to_owned(), cfg.vocab_size, d)])?;
    uploader.sync(stream)?;
    stats.merged = matched.len() - stats.runtime;

    // Writing a slice twice is harmless, so a warm load may repeat what its cached router holds.
    for (l, layer) in layers.iter().enumerate() {
        let LayerFfn::Moe { router_shgate_w, .. } = &layer.ffn else { continue };
        for (name, first_row, n) in [("gate", 0, cfg.num_experts), ("shared_expert_gate", cfg.num_experts, 1)] {
            let w_name = format!("{}layers.{l}.mlp.{name}.weight", cfg.prefix);
            let Some(ov) = adapter.find_full_for_weight(&w_name) else { continue };
            if ov.shape != [n, d] {
                return Err(format!(
                    "full override '{}' has shape {:?}, but {w_name} needs [{n}, {d}]: \
                     one row per checkpoint expert, in checkpoint order, pruned experts included",
                    ov.tensor, ov.shape
                )
                .into());
            }
            let w = adapter.load_full_bf16(ov)?;
            unsafe {
                stream.htod_async(router_shgate_w.at(first_row * d * 2), w.as_ptr() as *const u8, w.len() * 2)?;
            }
            stream.synchronize()?;
            matched.insert(ov.module_key.clone());
            stats.full += 1;
        }
    }

    let unmatched = adapter.unmatched_keys(&matched);
    if !unmatched.is_empty() {
        return Err(format!(
            "PEFT LoRA adapter {} had {} unmatched target module(s) (first: {:?})",
            adapter.dir.display(),
            unmatched.len(),
            &unmatched[..unmatched.len().min(6)]
        )
        .into());
    }
    println!(
        "[{}] PEFT LoRA: {} modules merged, {} beside EXL3 weights ({:.1} MiB), {} full overrides (rank={}, alpha={}) from {}",
        cfg.arch().as_str(),
        stats.merged,
        stats.runtime,
        stats.runtime_vram_bytes as f64 / (1024.0 * 1024.0),
        stats.full,
        adapter.default_rank,
        adapter.default_alpha,
        adapter.dir.display(),
    );
    Ok(stats)
}

#[allow(clippy::too_many_arguments)]
fn load_dense_weight(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    exl3: &Exl3MoeKernels,
    linear: &LinearKernels,
    deq_slot: &mut Option<DequantScratch>,
    deq_k_max: usize,
    uploader: &mut PinnedUploader,
    lora: Option<(&PeftLoraAdapter, &LoraScratch)>,
    matched_lora: &mut HashSet<String>,
    base_name: &str,
    expect_n: usize,
    expect_k: usize,
    pack: WeightPack,
    dense_exl3: DenseExl3Mode,
) -> Result<DenseWeight, Box<dyn Error>> {
    // Fast direct cp.async EXL3 dense path: zero EXL3 dequant, zero Q4 repack, native trellis fidelity!
    // It leaves a matching LoRA unmerged and unmatched, for `attach_adapter` to add as a side-branch.
    let tr_name = format!("{base_name}.trellis");
    let exl3_hdr = if st.tensors.contains_key(&tr_name) {
        let (n_dim, k_dim, k2, cb) = validate_exl3_dense_headers(st, base_name, expect_n, expect_k)?;
        let direct = match dense_exl3 {
            DenseExl3Mode::Force => true,
            DenseExl3Mode::Auto => pack == WeightPack::Q4 && k2 <= 8,
            DenseExl3Mode::Off => false,
        };
        if direct {
            return Ok(DenseWeight::Exl3(upload_direct_exl3_weight_validated(
                ctx, stream, st, uploader, base_name, n_dim, k_dim, k2, cb,
            )?));
        }
        Some((n_dim, k_dim, k2, cb))
    } else {
        None
    };
    // Stage matching PEFT LoRA `(A [r, K], B [N, r])` on GPU once so chunked EXL3 or BF16 load can merge in-place.
    let staged_lora: Option<(usize, f32, CuDevicePtr, CuDevicePtr, String)> =
        if let Some((adapter, ls)) = lora {
            if let Some(pair) = adapter.find_for_weight(base_name) {
                check_lora_shape(pair, base_name, expect_n, expect_k)?;
                let (a_f32, b_f32) = adapter.read_ab_f32(pair)?;
                let a_bytes = a_f32.len() * 4;
                let b_bytes = b_f32.len() * 4;
                if a_bytes > ls.d_a.len() || b_bytes > ls.d_b.len() {
                    return Err(format!(
                        "LoRA staging overflow for {base_name}: A={a_bytes}B (cap {}), B={b_bytes}B (cap {})",
                        ls.d_a.len(),
                        ls.d_b.len()
                    )
                    .into());
                }
                unsafe {
                    stream.htod_async(ls.d_a.ptr(), a_f32.as_ptr() as *const u8, a_bytes)?;
                    stream.htod_async(ls.d_b.ptr(), b_f32.as_ptr() as *const u8, b_bytes)?;
                }
                stream.synchronize()?;
                Some((pair.rank, pair.scale, ls.d_a.ptr(), ls.d_b.ptr(), pair.module_key.clone()))
            } else {
                None
            }
        } else {
            None
        };

    let weight = if let Some((n_dim, k_dim, k2_i32, cb)) = exl3_hdr {
        let suh_name = format!("{base_name}.suh");
        let svh_name = format!("{base_name}.svh");
        let k2 = k2_i32 as usize;

        let deq = if let Some(d) = deq_slot.as_ref() {
            d
        } else {
            let deq_chunk = if deq_k_max > 8192 { 2048usize } else { 4096usize };
            *deq_slot = Some(DequantScratch {
                tmp_f32: ctx.alloc_device(deq_k_max * deq_chunk * 4)?,
                out_bf16: ctx.alloc_device(deq_chunk * deq_k_max * 2)?,
                chunk_n: deq_chunk,
            });
            deq_slot.as_ref().unwrap()
        };
        let d_suh = uploader.upload_tensor(ctx, stream, st, &suh_name)?;
        let d_svh = uploader.upload_tensor(ctx, stream, st, &svh_name)?;
        let d_tr = uploader.upload_tensor(ctx, stream, st, &tr_name)?;

        let eff_pack = if k_dim % 64 == 0 { pack } else { WeightPack::Bf16 };
        match eff_pack {
            WeightPack::Q4 => {
                let qdata = ctx.alloc_device(n_dim * (k_dim / 8) * 4)?;
                let scales = ctx.alloc_device(n_dim * (k_dim / 64) * 4)?;
                let mut n0 = 0usize;
                while n0 < n_dim {
                    let nc = (n_dim - n0).min(deq.chunk_n);
                    exl3.dequant_to_bf16_chunk(
                        stream,
                        d_tr.ptr(),
                        d_suh.ptr(),
                        d_svh.ptr(),
                        deq.tmp_f32.ptr(),
                        deq.out_bf16.ptr(),
                        k_dim,
                        n_dim,
                        n0,
                        nc,
                        k2,
                        cb,
                    )?;
                    if let Some((rank, scale, d_a, d_b, _)) = &staged_lora {
                        linear.lora_merge_bf16(
                            stream,
                            deq.out_bf16.ptr(),
                            *d_a,
                            *d_b + (n0 * *rank * 4) as u64,
                            nc,
                            k_dim,
                            *rank,
                            *scale,
                        )?;
                    }
                    linear.pack_bf16_to_q4_into(
                        stream,
                        deq.out_bf16.ptr(),
                        qdata.at(n0 * (k_dim / 8) * 4),
                        scales.at(n0 * (k_dim / 64) * 4),
                        nc,
                        k_dim,
                    )?;
                    n0 += nc;
                }
                stream.synchronize()?;
                DenseWeight::Q4(Q4Weight {
                    qdata,
                    scales,
                    n: n_dim,
                    k: k_dim,
                })
            }
            WeightPack::Q3 => {
                let qdata = ctx.alloc_device(n_dim * (k_dim / 64) * 6 * 4)?;
                let scales = ctx.alloc_device(n_dim * (k_dim / 64) * 4)?;
                let mut n0 = 0usize;
                while n0 < n_dim {
                    let nc = (n_dim - n0).min(deq.chunk_n);
                    exl3.dequant_to_bf16_chunk(
                        stream,
                        d_tr.ptr(),
                        d_suh.ptr(),
                        d_svh.ptr(),
                        deq.tmp_f32.ptr(),
                        deq.out_bf16.ptr(),
                        k_dim,
                        n_dim,
                        n0,
                        nc,
                        k2,
                        cb,
                    )?;
                    if let Some((rank, scale, d_a, d_b, _)) = &staged_lora {
                        linear.lora_merge_bf16(
                            stream,
                            deq.out_bf16.ptr(),
                            *d_a,
                            *d_b + (n0 * *rank * 4) as u64,
                            nc,
                            k_dim,
                            *rank,
                            *scale,
                        )?;
                    }
                    linear.pack_bf16_to_q3_into(
                        stream,
                        deq.out_bf16.ptr(),
                        qdata.at(n0 * (k_dim / 64) * 6 * 4),
                        scales.at(n0 * (k_dim / 64) * 4),
                        nc,
                        k_dim,
                    )?;
                    n0 += nc;
                }
                stream.synchronize()?;
                DenseWeight::Q3(Q3Weight {
                    qdata,
                    scales,
                    n: n_dim,
                    k: k_dim,
                })
            }
            WeightPack::Bf16 => {
                let buf = ctx.alloc_device(n_dim * k_dim * 2)?;
                let mut n0 = 0usize;
                while n0 < n_dim {
                    let nc = (n_dim - n0).min(deq.chunk_n);
                    let dst = buf.at(n0 * k_dim * 2);
                    exl3.dequant_to_bf16_chunk(
                        stream,
                        d_tr.ptr(),
                        d_suh.ptr(),
                        d_svh.ptr(),
                        deq.tmp_f32.ptr(),
                        dst,
                        k_dim,
                        n_dim,
                        n0,
                        nc,
                        k2,
                        cb,
                    )?;
                    if let Some((rank, scale, d_a, d_b, _)) = &staged_lora {
                        linear.lora_merge_bf16(
                            stream,
                            dst,
                            *d_a,
                            *d_b + (n0 * *rank * 4) as u64,
                            nc,
                            k_dim,
                            *rank,
                            *scale,
                        )?;
                    }
                    n0 += nc;
                }
                stream.synchronize()?;
                DenseWeight::Bf16 {
                    buf,
                    n: n_dim,
                    k: k_dim,
                }
            }
        }
    } else {
        let w_name = format!("{base_name}.weight");
        let loc = st.get(&w_name)?;
        let n_dim = loc.shape[0];
        let k_dim = loc.shape[1];
        if k_dim != expect_k || n_dim != expect_n {
            return Err(format!(
                "Dense shape mismatch for {w_name}: got [{n_dim}, {k_dim}] expected [{expect_n}, {expect_k}]"
            )
            .into());
        }
        let raw = st.read_vec(&w_name)?;
        let bf16 = bytes_to_bf16_vec(&raw, &loc.dtype)?;
        let d_bf16 = ctx.alloc_device(bf16.len() * 2)?;
        unsafe {
            stream.htod_async(d_bf16.ptr(), bf16.as_ptr() as *const u8, bf16.len() * 2)?;
        }
        if let Some((rank, scale, d_a, d_b, _)) = &staged_lora {
            linear.lora_merge_bf16(stream, d_bf16.ptr(), *d_a, *d_b, n_dim, k_dim, *rank, *scale)?;
        }
        let eff_pack = if k_dim % 64 == 0 { pack } else { WeightPack::Bf16 };
        match eff_pack {
            WeightPack::Q4 => {
                let q4 = linear.pack_bf16_to_q4(ctx, stream, d_bf16.ptr(), n_dim, k_dim)?;
                stream.synchronize()?;
                DenseWeight::Q4(q4)
            }
            WeightPack::Q3 => {
                let q3 = linear.pack_bf16_to_q3(ctx, stream, d_bf16.ptr(), n_dim, k_dim)?;
                stream.synchronize()?;
                DenseWeight::Q3(q3)
            }
            WeightPack::Bf16 => {
                stream.synchronize()?;
                DenseWeight::Bf16 {
                    buf: d_bf16,
                    n: n_dim,
                    k: k_dim,
                }
            }
        }
    };
    if let Some((_, _, _, _, mod_key)) = staged_lora {
        matched_lora.insert(mod_key);
    }
    Ok(weight)
}

/// Snapshot of Qwen3.5-MoE recurrent + full-attention KV state at an exact prefix token boundary.
struct PrefixSnapshot {
    tokens: Vec<i32>,
    vision_spans: Vec<VisionSpanKey>,
    rope_delta: i32,
    conv_states: Vec<Vec<u8>>, // [n_lin][3 * C * 2]
    gdn_states: Vec<Vec<u8>>,  // [n_lin][nh_v * 128 * 128 * 4]
    kv_caches: Vec<TieredKvSnapshot>,
    drafter_ctx: Vec<u16>,     // tail [saved_rows * D] BF16 fused ctx for instant drafter restore
    drafter_from_pos: usize,
    last_logits: Option<Vec<f32>>,
}

fn write_qwen_snapshot_payload(w: &mut dyn std::io::Write, snap: &PrefixSnapshot) -> std::io::Result<()> {
    let flags: u8 = u8::from(snap.last_logits.is_some());
    write_u8(w, flags)?;
    write_i32_le(w, snap.rope_delta)?;
    write_u32_le(w, snap.conv_states.len() as u32)?;
    write_u32_le(w, snap.kv_caches.len() as u32)?;
    for cb in &snap.conv_states {
        write_blob(w, cb)?;
    }
    for gb in &snap.gdn_states {
        write_blob(w, gb)?;
    }
    for kv in &snap.kv_caches {
        write_tiered_kv_snapshot(w, kv)?;
    }
    write_u64_le(w, snap.drafter_from_pos as u64)?;
    write_u16_slice(w, &snap.drafter_ctx)?;
    if let Some(ref logits) = snap.last_logits {
        write_f32_slice(w, logits)?;
    }
    Ok(())
}

struct QwenDiskBody {
    rope_delta: i32,
    conv_states: Vec<Vec<u8>>,
    gdn_states: Vec<Vec<u8>>,
    kv_caches: Vec<TieredKvSnapshot>,
    drafter_ctx: Vec<u16>,
    drafter_from_pos: usize,
    last_logits: Option<Vec<f32>>,
}

fn read_qwen_snapshot_payload(r: &mut PayloadReader<'_>) -> std::io::Result<QwenDiskBody> {
    let flags = read_u8(r)?;
    let has_logits = (flags & 1) != 0;
    let rope_delta = read_i32_le(r)?;
    let n_lin = read_u32_le(r)? as usize;
    let n_full = read_u32_le(r)? as usize;
    if n_lin > 256 || n_full > 256 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid Qwen snapshot layer counts lin={n_lin} full={n_full}"),
        ));
    }
    let mut conv_states = Vec::with_capacity(n_lin);
    for _ in 0..n_lin {
        conv_states.push(read_blob(r, MAX_DISK_BLOB_BYTES)?);
    }
    let mut gdn_states = Vec::with_capacity(n_lin);
    for _ in 0..n_lin {
        gdn_states.push(read_blob(r, MAX_DISK_BLOB_BYTES)?);
    }
    let mut kv_caches = Vec::with_capacity(n_full);
    for _ in 0..n_full {
        kv_caches.push(read_tiered_kv_snapshot(r)?);
    }
    let drafter_from_pos = usize::try_from(read_u64_le(r)?).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "drafter_from_pos overflow")
    })?;
    let drafter_ctx = read_u16_vec(r, MAX_DISK_BLOB_BYTES / 2)?;
    let last_logits = if has_logits {
        Some(read_f32_vec(r, 1_048_576)?)
    } else {
        None
    };
    Ok(QwenDiskBody {
        rope_delta,
        conv_states,
        gdn_states,
        kv_caches,
        drafter_ctx,
        drafter_from_pos,
        last_logits,
    })
}

/// MoE-only activation & routing scratch (allocated only for `qwen3_5_moe`; `None` for dense `qwen3_5`).
struct MoeState {
    router_logits: DeviceBuf,        // [max_chunk, E + 1] f32 (last col = shared gate logit when stacked)
    d_picks: DeviceBuf,              // [max_chunk, top_k] i32
    d_mapped: DeviceBuf,             // [max_chunk, top_k] i32
    d_wts: DeviceBuf,                // [max_chunk, top_k] f32
    d_wts_tmp: DeviceBuf,            // [VERIFY_MAX_ROWS, top_k] f32 (split-wave weights)
    h_picks: PinnedHostBuf,          // [max_chunk, top_k] i32
    h_wts: PinnedHostBuf,            // [max_chunk, top_k] f32
    h_w1_mapped: PinnedHostBuf,      // [VERIFY_MAX_ROWS, top_k] i32
    h_w2_mapped: PinnedHostBuf,      // [VERIFY_MAX_ROWS, top_k] i32
    h_w1_wts: PinnedHostBuf,         // [VERIFY_MAX_ROWS, top_k] f32
    h_w2_wts: PinnedHostBuf,         // [VERIFY_MAX_ROWS, top_k] f32
    // One map and one weight table per streamed wave, for as many waves as a layer can have, so the
    // host never waits mid-layer to reuse one. Every layer drains the compute stream before it
    // writes them again (the route readback).
    h_st_mapped: PinnedHostBuf,      // [waves][VERIFY_MAX_ROWS, top_k] i32
    h_st_wts: PinnedHostBuf,         // [waves][VERIFY_MAX_ROWS, top_k] f32
    skipped_cold: Vec<usize>,
    sh_out_f32: DeviceBuf,           // [max_chunk, D] f32
    sh_gate_logit: DeviceBuf,        // [max_chunk] f32
    routed_out_f32: DeviceBuf,       // [max_chunk, D] f32
    exl3_sc: Exl3MoeScratch,         // decode/verify (<= 16 rows)
    pf_sc: Exl3PrefillScratch,       // prefill (> 16 rows)
    pf_x_dev: Option<DeviceBuf>,          // [pf_macro_batch, D] f32
    pf_normed_dev: Option<DeviceBuf>,     // [pf_macro_batch, D] bf16
    d_macro_picks: Option<DeviceBuf>,     // [pf_macro_batch, top_k] i32
    d_macro_wts: Option<DeviceBuf>,       // [pf_macro_batch, top_k] f32
    h_macro_picks: Option<PinnedHostBuf>, // [pf_macro_batch, top_k] i32
    h_macro_wts: Option<PinnedHostBuf>,   // [pf_macro_batch, top_k] f32
}

/// What one wave of a layer's routed experts does with its picks' outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaveOut {
    /// Leave them in `slot_y`, one row per pick, for the layer's last wave.
    Keep,
    /// The last wave: sum every pick of the layer in pick order, its own from `z` and earlier waves'
    /// from `slot_y`. That is the sum a single wave computes, so the split does not change a bit.
    Combine,
    /// Sum this wave's own picks, on top of the earlier waves when `onto` is set. The rounding then
    /// depends on which experts share a wave (`M3TIS_Q35_SLOT_COMBINE=0`).
    Add { onto: bool },
}

impl WaveOut {
    fn new(slot_combine: bool, last: bool, onto: bool) -> Self {
        match (slot_combine, last) {
            (true, true) => WaveOut::Combine,
            (true, false) => WaveOut::Keep,
            (false, _) => WaveOut::Add { onto },
        }
    }
}

/// One layer's picks and weights, split into waves by where each expert lives.
struct SplitPicks<'a> {
    picks: &'a [i32],
    wts: &'a [f32],
    experts: usize,
    /// Picks some wave has run so far. A pick no wave runs weighs zero.
    ran: Vec<bool>,
}

impl<'a> SplitPicks<'a> {
    fn new(picks: &'a [i32], wts: &'a [f32], experts: usize) -> Self {
        Self { picks, wts, experts, ran: vec![false; picks.len()] }
    }

    /// Whether pick `i` counts at all.
    fn valid(&self, i: usize) -> bool {
        self.picks[i] >= 0 && (self.picks[i] as usize) < self.experts && self.wts[i] != 0.0
    }

    /// The picks of one expert.
    fn picks_of(&self, expert: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.picks.len()).filter(move |&i| self.valid(i) && self.picks[i] as usize == expert)
    }

    /// Fill one wave's tables: `slot_of(expert)` for its own picks, `skip` for the others. A pick
    /// an earlier wave ran is never this wave's.
    fn fill(
        &mut self,
        out: WaveOut,
        skip: i32,
        map: &mut [i32],
        wts: &mut [f32],
        slot_of: impl Fn(usize) -> Option<usize>,
    ) {
        for i in 0..self.picks.len() {
            let w = self.wts[i];
            let slot = if self.valid(i) && !self.ran[i] { slot_of(self.picks[i] as usize) } else { None };
            self.ran[i] |= slot.is_some();
            map[i] = slot.map_or(skip, |s| s as i32);
            let weighed = if out == WaveOut::Combine { self.ran[i] } else { slot.is_some() };
            wts[i] = if weighed { w } else { 0.0 };
        }
    }
}

/// Launches the waves of one layer: `rows` rows of `x`, `slots` picks each.
struct WaveLauncher<'a> {
    exl3: &'a Exl3MoeKernels,
    stream: &'a Stream,
    sc: &'a Exl3MoeScratch,
    x: CuDevicePtr,
    d_mapped: CuDevicePtr,
    d_wts: CuDevicePtr,
    d_out: CuDevicePtr,
    rows: usize,
    slots: usize,
}

impl WaveLauncher<'_> {
    /// `map` and `wts` are the pinned tables [`SplitPicks::fill`] wrote; they must keep their
    /// contents until the stream has drained.
    fn run(
        &self,
        view: &Exl3ExpertsView,
        map: *const u8,
        wts: *const u8,
        experts: usize,
        out: WaveOut,
    ) -> Result<(), m3tis_cuda::CudaError> {
        let bytes = self.rows * self.slots * 4;
        let (d_wts, onto) = match out {
            WaveOut::Keep => (0, false),
            WaveOut::Combine => (self.d_wts, false),
            WaveOut::Add { onto } => (self.d_wts, onto),
        };
        unsafe {
            self.stream.htod_async(self.d_mapped, map, bytes)?;
            if d_wts != 0 {
                self.stream.htod_async(d_wts, wts, bytes)?;
            }
        }
        self.exl3.run_moe_ext(
            self.stream,
            view,
            self.sc,
            self.x,
            view.dims,
            InputDType::Bf16,
            self.d_mapped,
            d_wts,
            self.d_out,
            self.rows,
            self.slots,
            true,
            experts,
            onto,
        )
    }

    /// Sum the layer's picks from `slot_y` alone, with tables a [`WaveOut::Combine`] fill without
    /// slots wrote. The last wave does this itself unless some outputs come from the CPU.
    fn sum(&self, view: &Exl3ExpertsView, map: *const u8, wts: *const u8) -> Result<(), m3tis_cuda::CudaError> {
        let bytes = self.rows * self.slots * 4;
        unsafe {
            self.stream.htod_async(self.d_mapped, map, bytes)?;
            self.stream.htod_async(self.d_wts, wts, bytes)?;
        }
        self.exl3.run_moe_ext_part(
            self.stream,
            view,
            self.sc,
            self.x,
            view.dims,
            InputDType::Bf16,
            self.d_mapped,
            self.d_wts,
            self.d_out,
            self.rows,
            self.slots,
            true,
            1,
            false,
            MoePart::Combine(self.sc.slot_y.ptr()),
        )
    }
}

/// The part of a multi-row wave's RAM misses that P-cores compute where they lie, instead of
/// bringing them over PCIe ([`m3tis_cache::cpu_mul1`]).
struct CpuMul1Route {
    guard: Guard,
    engine: CpuMul1Engine,
    x: PinnedHostBuf,      // [VERIFY_MAX_ROWS, D] bf16, the layer's expert input
    slot_y: PinnedHostBuf, // [VERIFY_MAX_ROWS * top_k, D] f32, one row per pick like the GPU's
    // The tables of the wave that sums the layer's picks.
    mapped: PinnedHostBuf, // [VERIFY_MAX_ROWS, top_k] i32
    wts: PinnedHostBuf,    // [VERIFY_MAX_ROWS, top_k] f32
    // When the GPU had nothing left to do but wait for the CPU, and when it could go on.
    gpu_idle: [Event; 2],
    timed_bytes: Option<usize>, // the CPU's experts in the layer `gpu_idle` last timed, until read
}

impl CpuMul1Route {
    fn new(
        ctx: &Arc<CudaContext>,
        cfg: &Qwen35MoeConfig,
        setting: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>, m3tis_cuda::CudaError> {
        if cfg.codebook != Codebook::Mul1 {
            return Ok(None);
        }
        let Some((policy, engine)) = CpuMul1Engine::configured(setting) else {
            return Ok(None);
        };
        let (d, picks) = (cfg.hidden_size, VERIFY_MAX_ROWS * cfg.num_experts_per_tok);
        Ok(Some(Self {
            guard: Guard::new(policy),
            engine,
            x: ctx.alloc_pinned(VERIFY_MAX_ROWS * d * 2)?,
            slot_y: ctx.alloc_pinned(picks * d * 4)?,
            mapped: ctx.alloc_pinned(picks * 4)?,
            wts: ctx.alloc_pinned(picks * 4)?,
            gpu_idle: [ctx.timing_event()?, ctx.timing_event()?],
            timed_bytes: None,
        }))
    }

    /// Move the CPU's share of `streamed` into jobs, experts with the fewest rows first. The compute
    /// stream must have completed the last layer.
    fn take_share(
        &mut self,
        mr: &MoeRuntime,
        streamed: &mut Vec<usize>,
        promoted: &[usize],
        layer_base: usize,
        split: &SplitPicks,
        top_k: usize,
    ) -> Result<Vec<CpuMul1Job>, m3tis_cuda::CudaError> {
        // The guard only moves in here, so this is also whether the layer's input was downloaded.
        let has_input = self.guard.share() > 0.0;
        if let Some(bytes) = self.timed_bytes.take() {
            self.guard.ran(bytes, self.gpu_idle[0].us_until(&self.gpu_idle[1])?);
        }
        if streamed.len() + promoted.len() < self.guard.policy().min_misses {
            return Ok(Vec::new());
        }
        if !has_input || self.guard.share() == 0.0 {
            self.guard.rested();
            return Ok(Vec::new());
        }
        let bytes = |&key: &usize| mr.pool.expert_aligned_bytes(key);
        let mut misses: Vec<Miss> = streamed
            .iter()
            .map(|&key| {
                let rows = split.picks_of(key - layer_base).count();
                let fits = rows > 0 && CpuMul1Job::is_fast(&mr.pool, key);
                Miss { key, rows: if fits { rows } else { usize::MAX }, bytes: bytes(&key) }
            })
            .collect();
        let selected = self.guard.budget().select(&mut misses, promoted.iter().map(bytes).sum());
        let mut jobs = Vec::with_capacity(selected.len());
        streamed.retain(|&key| {
            if jobs.len() == MAX_JOBS || !selected.contains(&key) {
                return true;
            }
            let Some(mut job) = CpuMul1Job::for_expert(&mr.pool, &mr.scales, key) else {
                return true;
            };
            split.picks_of(key - layer_base).for_each(|p| job.push_row(p / top_k, p));
            jobs.push(job);
            false
        });
        if jobs.is_empty() {
            self.guard.rested();
        }
        Ok(jobs)
    }

    /// # Safety
    /// The RAM slots of the jobs' experts must not change until the batch joins.
    unsafe fn submit<'a>(&'a mut self, jobs: &'a [CpuMul1Job], cfg: &Qwen35MoeConfig, rows: usize) -> CpuWave<'a> {
        let d = cfg.hidden_size;
        let batch = unsafe {
            // The route readback that chose these experts also completed the download of `x`.
            let x = std::slice::from_raw_parts(self.x.as_ptr().cast(), rows * d);
            self.engine.submit_async(x, d, cfg.moe_intermediate_size, 0.0, jobs, self.slot_y.as_f32_mut())
        };
        CpuWave { batch, gpu_idle: &self.gpu_idle }
    }

    /// Copy the joined jobs' outputs into the GPU's `slot_y`. Neighbouring picks share one copy.
    fn upload(&self, stream: &Stream, slot_y: CuDevicePtr, d: usize, jobs: &[CpuMul1Job]) -> Result<(), m3tis_cuda::CudaError> {
        let mut slots: Vec<u32> = jobs.iter().flat_map(|j| j.out_slots()).copied().collect();
        slots.sort_unstable();
        for run in slots.chunk_by(|a, b| a + 1 == *b) {
            let off = run[0] as usize * d * 4;
            unsafe { stream.htod_async(slot_y + off as u64, self.slot_y.as_ptr().add(off), run.len() * d * 4)? };
        }
        Ok(())
    }
}

/// A layer's experts on the CPU. Dropping it joins the workers too.
struct CpuWave<'a> {
    batch: Batch<'a>,
    gpu_idle: &'a [Event; 2],
}

impl CpuWave<'_> {
    /// Wait for the CPU. All other work of the layer must be queued on `stream`, so the GPU has nothing
    /// to do between the two events unless the CPU finishes first.
    fn join(self, stream: &Stream) -> Result<(), m3tis_cuda::CudaError> {
        self.gpu_idle[0].record(stream)?;
        drop(self.batch);
        self.gpu_idle[1].record(stream)
    }
}

/// SoloSpec execution mode for a single forward chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SoloSpecPassMode {
    Normal,
    TwoPassDraft {
        use_sparse_draft: bool,
    },
    TwoPassVerify {
        tree_verify: bool,
        record_tile_max: bool,
    },
    OnePassPacked {
        v_rows: usize,
        tree_verify: bool,
        record_tile_max: bool,
        use_sparse_draft: bool,
    },
}

impl SoloSpecPassMode {
    #[inline]
    fn is_two_pass_draft(self) -> bool {
        matches!(self, SoloSpecPassMode::TwoPassDraft { .. })
    }

    #[inline]
    fn is_onepass(self) -> bool {
        matches!(self, SoloSpecPassMode::OnePassPacked { .. })
    }

    #[inline]
    fn is_tree_verify(self) -> bool {
        matches!(
            self,
            SoloSpecPassMode::TwoPassVerify { tree_verify: true, .. }
                | SoloSpecPassMode::OnePassPacked { tree_verify: true, .. }
        )
    }

    #[inline]
    fn record_tile_max(self) -> bool {
        matches!(
            self,
            SoloSpecPassMode::TwoPassVerify { record_tile_max: true, .. }
                | SoloSpecPassMode::OnePassPacked { record_tile_max: true, .. }
        )
    }

    #[inline]
    fn use_sparse_draft(self) -> bool {
        matches!(
            self,
            SoloSpecPassMode::TwoPassDraft { use_sparse_draft: true }
                | SoloSpecPassMode::OnePassPacked { use_sparse_draft: true, .. }
        )
    }

    /// `(row_off, row_count)` of rows that receive draft-only SoloSpec LoRA.
    #[inline]
    fn lora_row_span(self, m: usize) -> Option<(usize, usize)> {
        match self {
            SoloSpecPassMode::TwoPassDraft { .. } => Some((0, m)),
            SoloSpecPassMode::OnePassPacked { v_rows, .. } => {
                let cnt = m.saturating_sub(v_rows + 1);
                (cnt > 0).then_some((v_rows + 1, cnt))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DecodeGraphKey {
    m: usize,
    commit_state: bool,
    compute_logits_rows: usize,
    greedy_argmax: bool,
    capture_taps: bool,
    has_cold: bool,
    use_wy: bool,
    solospec_mode: SoloSpecPassMode,
}

/// On-GPU scratch for SoloSpec Phase 3 (One-Pass 64-row packed mask/depths + Sparse Draft Attention).
/// Allocated only when a SoloSpec adapter is loaded (~160 KiB at 36K ctx, 0 bytes otherwise).
struct SoloSpecPhase3Scratch {
    d_packed_depths: DeviceBuf, // [64] i32
    d_packed_mask64: DeviceBuf, // [64] u64
    d_tile_max: Option<DeviceBuf>,     // [n_full, nh_kv, max_cold_tiles] f32
    d_sparse_tiles: Option<DeviceBuf>, // [n_full, nh_kv, sparse_k] i32
    num_full_kv: usize,
    nh_kv: usize,
    max_cold_tiles: usize,
    sparse_k: usize,
    allow_sparse_cold: bool,
    sparse_tiles_valid: bool,
    sparse_tiles_was_cold: bool,
    vram_bytes: usize,
}

impl SoloSpecPhase3Scratch {
    fn alloc(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        num_full_kv: usize,
        nh_kv: usize,
        max_ctx: usize,
        allow_sparse_cold: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let mut vram_bytes = 0usize;
        let mut alloc_d = |bytes: usize| -> Result<DeviceBuf, Box<dyn Error>> {
            let b = ctx.alloc_device(bytes.max(8))?;
            vram_bytes += b.len();
            Ok(b)
        };
        let d_packed_depths = alloc_d(64 * 4)?;
        let d_packed_mask64 = alloc_d(64 * 8)?;
        stream.memset_d32_async(d_packed_depths.ptr(), 0, 64)?;
        stream.memset_d32_async(d_packed_mask64.ptr(), 0, 128)?;

        let sparse_k = solospec_sparse_tiles();
        let max_cold_tiles = max_ctx.div_ceil(SOLOSPEC_SPARSE_TILE_KEYS).max(1);
        let (d_tile_max, d_sparse_tiles) = if sparse_k > 0 && num_full_kv > 0 {
            let tm_elems = num_full_kv * nh_kv * max_cold_tiles;
            let st_elems = num_full_kv * nh_kv * sparse_k;
            let tm = alloc_d(tm_elems * 4)?;
            let st = alloc_d(st_elems * 4)?;
            stream.memset_d32_async(tm.ptr(), (-1e30f32).to_bits(), tm_elems)?;
            stream.memset_d32_async(st.ptr(), u32::MAX, st_elems)?;
            (Some(tm), Some(st))
        } else {
            (None, None)
        };
        Ok(Self {
            d_packed_depths,
            d_packed_mask64,
            d_tile_max,
            d_sparse_tiles,
            num_full_kv,
            nh_kv,
            max_cold_tiles,
            sparse_k,
            allow_sparse_cold,
            sparse_tiles_valid: false,
            sparse_tiles_was_cold: false,
            vram_bytes,
        })
    }

    fn reset_sparse(&mut self, stream: &Stream) -> Result<(), Box<dyn Error>> {
        self.sparse_tiles_valid = false;
        self.sparse_tiles_was_cold = false;
        if let Some(ref tm) = self.d_tile_max {
            let elems = self.num_full_kv * self.nh_kv * self.max_cold_tiles;
            stream.memset_d32_async(tm.ptr(), (-1e30f32).to_bits(), elems)?;
        }
        if let Some(ref st) = self.d_sparse_tiles {
            let elems = self.num_full_kv * self.nh_kv * self.sparse_k;
            stream.memset_d32_async(st.ptr(), u32::MAX, elems)?;
        }
        Ok(())
    }

    #[inline]
    fn can_record_tile_max(&self, cold_len: usize, verify_rows: usize, pos0: usize) -> bool {
        if self.sparse_k == 0 || self.d_tile_max.is_none() || self.num_full_kv == 0 {
            return false;
        }
        if cold_len > 0 {
            // Tiered TC cold attend requires >= 16 rows (and 16-aligned sparse_row_start in One-Pass).
            // Never enable on `KVarN2Nested`, which stays on its selective 2-bit+4-bit scalar scan
            // to avoid reading pinned-RAM refinement bytes over PCIe across all cold tokens.
            self.allow_sparse_cold && verify_rows >= 16 && verify_rows % 16 == 0
        } else {
            pos0 > SOLOSPEC_SPARSE_LOCAL_WIN + SOLOSPEC_SPARSE_TILE_KEYS
        }
    }

    #[inline]
    fn can_use_sparse_draft(&self, cold_len: usize, pos0: usize) -> bool {
        if self.sparse_k == 0 || !self.sparse_tiles_valid || self.d_sparse_tiles.is_none() {
            return false;
        }
        if cold_len > 0 {
            self.allow_sparse_cold
                && self.sparse_tiles_was_cold
                && cold_len > self.sparse_k * SOLOSPEC_SPARSE_TILE_KEYS
        } else {
            !self.sparse_tiles_was_cold
                && pos0 > (self.sparse_k + 1) * SOLOSPEC_SPARSE_TILE_KEYS + SOLOSPEC_SPARSE_LOCAL_WIN
        }
    }

    #[inline]
    fn tile_max_layer_ptr(&self, fi: usize) -> CuDevicePtr {
        self.d_tile_max.as_ref().map_or(0, |b| {
            b.ptr() + (fi * self.nh_kv * self.max_cold_tiles * 4) as u64
        })
    }

    #[inline]
    fn sparse_tiles_layer_ptr(&self, fi: usize) -> CuDevicePtr {
        self.d_sparse_tiles.as_ref().map_or(0, |b| {
            b.ptr() + (fi * self.nh_kv * self.sparse_k * 4) as u64
        })
    }
}

pub struct Qwen35MoeState {
    pub max_ctx: usize,
    pub max_chunk: usize,
    scratch_max_rows: usize,
    verify_max_rows: usize,
    logits_max_rows: usize,
    pub pos: usize,
    pub live_tokens: Vec<i32>,
    pub live_vision: Vec<VisionSpanKey>,
    pub rope_delta: i32,
    // Recurrent linear-attention state (per linear layer)
    conv_states: Vec<DeviceBuf>, // [3, C] BF16
    gdn_states: Vec<DeviceBuf>,  // [nh_v, 128, 128] FP32
    // Full-attention KV cache (indexed by `full_idx`: `Some` on unadapted / kept-Reader layers, `None` on Ark-GDN layers)
    kv_caches: Vec<Option<TieredKvLayer>>,
    // Optional Block-Exit Ark-GDN state (empty when Ark-GDN is off; indexed by `full_idx` when on, with `None` on kept Readers)
    ark_states: Vec<Option<ArkGdnLayerState>>,
    ark_verify_bufs: Vec<Option<ArkGdnVerifyBufs>>,
    ark_scratch: Option<ArkGdnScratch>,
    ark_pool_safe_steps: usize,
    // Speculative verify replay buffers (per linear layer, up to VERIFY_MAX = 16 tokens)
    verify_qkvz: Vec<DeviceBuf>,     // [16, C + val_dim] BF16
    verify_qkv_conv: Vec<DeviceBuf>, // [16, C] BF16
    verify_ab: Vec<DeviceBuf>,       // [16, 2 * nh_v] FP32
    // Activation scratch (sized for `max_chunk` rows)
    h_embed: PinnedHostBuf, // [max_chunk, D] f32
    x_f32: DeviceBuf,       // [max_chunk, D] f32
    normed: DeviceBuf,      // [max_chunk, D] bf16
    sub_out_f32: DeviceBuf, // [max_chunk, D] f32
    // Linear attention scratch
    qkvz_raw: DeviceBuf,    // [max_chunk, C + val_dim] bf16
    qkv_conv: DeviceBuf,    // [max_chunk, C] bf16
    ab_f32: DeviceBuf,      // [max_chunk, 2 * nh_v] f32
    gdn_out_f32: DeviceBuf, // [max_chunk, val_dim] f32
    attn_out_bf16: DeviceBuf, // [max_chunk, max(val_dim, nh_q * 256)] bf16
    // Full attention scratch
    qkv_full_raw: DeviceBuf, // [max_chunk, nh_q * 512 + 2 * nh_kv * 256] bf16
    q_rot: DeviceBuf,        // [max_chunk, nh_q * 256] bf16
    part_slots: usize,
    part_m: DeviceBuf,   // [max(16*32, 32*8) * nh_q] f32
    part_l: DeviceBuf,   // [max(16*32, 32*8) * nh_q] f32
    part_o: DeviceBuf,   // [max(16*32, 32*8) * nh_q * 256] f32
    cold_init_m: Option<DeviceBuf>, // [max_chunk, nh_q] f32 (only when tiered KV active)
    cold_init_l: Option<DeviceBuf>, // [max_chunk, nh_q] f32
    cold_init_o: Option<DeviceBuf>, // [max_chunk, nh_q, 256] f32
    // FFN activation scratch (dense MLP or MoE shared expert)
    sh_gu: DeviceBuf,  // [max_chunk, 2 * ffn_inter] bf16 (stacked gate + up)
    sh_act: DeviceBuf, // [max_chunk, ffn_inter] bf16
    // Layer-by-Layer Macro-Batch Prefill (`0` disables macro-batch; always `0` for dense)
    pf_macro_batch: usize,
    moe: Option<MoeState>,
    // Logits & GPU greedy argmax scratch (sized for up to `logits_max_rows` rows, `2 * verify_max_rows` when SoloSpec loaded)
    d_logits: DeviceBuf,        // [logits_max_rows, vocab] f32
    h_logits: PinnedHostBuf,    // [verify_max_rows, vocab] f32
    argmax_part_val: DeviceBuf, // [logits_max_rows, 32] f32
    argmax_part_idx: DeviceBuf, // [logits_max_rows, 32] i32
    d_argmax: DeviceBuf,        // [logits_max_rows] i32
    h_argmax: PinnedHostBuf,    // [logits_max_rows] i32
    // Optional SoloSpec draft-only LoRA, Prediction Carry, LiteTree, & Phase 3 One-Pass/Sparse scratch
    d_lora_mid: Option<DeviceBuf>,      // [verify_max_rows, max_rank] bf16
    d_lora_out: Option<DeviceBuf>,      // [verify_max_rows, max_lora_out] f32
    d_carry_ids: Option<DeviceBuf>,     // [verify_max_rows, 8] i32
    d_carry_wts: Option<DeviceBuf>,     // [verify_max_rows, 8] f32
    h_carry_ids: Option<PinnedHostBuf>, // [verify_max_rows, 8] i32
    h_carry_wts: Option<PinnedHostBuf>, // [verify_max_rows, 8] f32
    litetree: Option<LiteTreeWorkspace>,
    solospec_p3: Option<SoloSpecPhase3Scratch>,
    // CUDA Graph device step-control (`[pos0, cold_len, hot_start, n_sink, accept_len, 0, 0, 0]`) + exec cache
    d_step_ctrl: DeviceBuf,     // [8] i32
    h_step_ctrl: PinnedHostBuf, // [8] i32
    d_commit_ctrl: DeviceBuf,   // [8] i32
    h_commit_ctrl: PinnedHostBuf, // [8] i32
    decode_graphs: HashMap<DecodeGraphKey, CudaGraphExec>,
    commit_graph: Option<(bool, bool, CudaGraphExec)>,
    d_gdn_commit_descs: Option<(usize, DeviceBuf)>,
    // Optional DFlash / DFlash2 target tap buffer (`[max_chunk, n_taps * D]` bf16) + rolling ctx log
    taps_bf16: Option<DeviceBuf>,
    drafter_ctx_log: Vec<u16>,
    /// Maximum history rows retained across active drafter rings (`0` when no drafter loaded).
    drafter_ctx_cap: usize,
    // Prefix snapshots (host RAM + optional persistent NVMe disk store)
    prefix_cache_slots: usize,
    snapshots: Vec<PrefixSnapshot>,
    prefix_disk: Option<DiskPrefixStore>,
    live_logits_tokens: Vec<i32>,
    live_logits: Option<Vec<f32>>,
    /// True only while every committed step since reset/restore used exact top-k routing.
    pub live_is_exact: bool,
    pub state_vram_bytes: usize,
}

const VERIFY_MAX_ROWS: usize = 16;

impl Qwen35MoeState {
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        cfg: &Qwen35MoeConfig,
        max_ctx: usize,
        max_chunk: usize,
        pf_macro_batch: usize,
        pf_max_pairs: usize,
        drafter_taps: usize,
        tiered_kv: TieredKvConfig,
        prefix_cache_slots: usize,
        ark_params: Option<&ArkGdnParams>,
        ark_adapted_full_mask: &[bool],
        ark_initial_blocks: usize,
        verify_max_rows: usize,
        solospec_max_rank: usize,
        solospec_max_out_dim: usize,
        has_solospec: bool,
        has_litetree: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let d = cfg.hidden_size;
        let c_dim = cfg.linear_qkv_dim();
        let val_dim = cfg.linear_val_dim();
        let nh_v = cfg.linear_num_value_heads;
        let nh_q = cfg.num_attention_heads;
        let nh_kv = cfg.num_key_value_heads;
        let ffn_i = cfg.ffn_scratch_inter();
        let verify_max_rows = verify_max_rows.max(VERIFY_MAX_ROWS);
        let logits_max_rows = if has_solospec {
            verify_max_rows * 2
        } else {
            verify_max_rows
        };
        let user_max_chunk = max_chunk.max(verify_max_rows);
        let mc = user_max_chunk.max(logits_max_rows);

        let n_lin = cfg.layer_types.iter().filter(|&&t| t == LayerKind::LinearAttention).count();
        let n_full = cfg.layer_types.iter().filter(|&&t| t == LayerKind::FullAttention).count();

        let mut vram = 0usize;
        let mut alloc_d = |bytes: usize| -> Result<DeviceBuf, Box<dyn Error>> {
            let b = ctx.alloc_device(bytes.max(4))?;
            vram += b.len();
            Ok(b)
        };

        let mut conv_states = Vec::with_capacity(n_lin);
        let mut gdn_states = Vec::with_capacity(n_lin);
        let mut verify_qkvz = Vec::with_capacity(n_lin);
        let mut verify_qkv_conv = Vec::with_capacity(n_lin);
        let mut verify_ab = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            let cs = alloc_d(3 * c_dim * 2)?;
            let gs = alloc_d(nh_v * 128 * 128 * 4)?;
            stream.memset_d32_async(cs.ptr(), 0, cs.len() / 4)?;
            stream.memset_d32_async(gs.ptr(), 0, gs.len() / 4)?;
            conv_states.push(cs);
            gdn_states.push(gs);
            verify_qkvz.push(alloc_d(verify_max_rows * (c_dim + val_dim) * 2)?);
            verify_qkv_conv.push(alloc_d(verify_max_rows * c_dim * 2)?);
            verify_ab.push(alloc_d(verify_max_rows * 2 * nh_v * 4)?);
        }

        let mut kv_caches: Vec<Option<TieredKvLayer>> = Vec::with_capacity(n_full);
        let mut ark_states: Vec<Option<ArkGdnLayerState>> = Vec::new();
        let mut ark_verify_bufs: Vec<Option<ArkGdnVerifyBufs>> = Vec::new();
        let mut ark_scratch = None;
        let mut kv_vram = 0usize;
        let mut kv_layer_count = 0usize;
        if let Some(ap) = ark_params {
            if ark_adapted_full_mask.len() != n_full {
                return Err(format!(
                    "ark_adapted_full_mask length {} != full_attention layer count {n_full}",
                    ark_adapted_full_mask.len()
                )
                .into());
            }
            ark_states.reserve(n_full);
            ark_verify_bufs.reserve(n_full);
            for &is_adapted in ark_adapted_full_mask {
                if is_adapted {
                    let ark_st = ArkGdnLayerState::new(ctx, stream, ap, max_ctx, ark_initial_blocks)?;
                    kv_vram += ark_st.vram_bytes();
                    ark_states.push(Some(ark_st));
                    let vb = ArkGdnVerifyBufs::new(ctx, ap, VERIFY_MAX_ROWS)?;
                    kv_vram += vb.vram_bytes();
                    ark_verify_bufs.push(Some(vb));
                    kv_caches.push(None);
                } else {
                    let kv = TieredKvLayer::alloc(ctx, tiered_kv, max_ctx, nh_kv, 256, mc)?;
                    kv_vram += kv.vram_bytes();
                    kv_caches.push(Some(kv));
                    ark_states.push(None);
                    ark_verify_bufs.push(None);
                    kv_layer_count += 1;
                }
            }
            let sc = ArkGdnScratch::new(ctx, ap, mc)?;
            kv_vram += sc.vram_bytes();
            ark_scratch = Some(sc);
            if kv_layer_count > 0 && tiered_kv.is_active_for(max_ctx) {
                println!(
                    "[{}] tiered KV enabled on {kv_layer_count} kept-Reader full-attn layers: sinks={} BF16 | hot={} BF16 | cold={} (max_ctx={max_ctx})",
                    cfg.arch().as_str(),
                    tiered_kv.n_sink,
                    tiered_kv.hot_window,
                    tiered_kv.cold_fmt.as_str(),
                );
            }
        } else {
            for _ in 0..n_full {
                let kv = TieredKvLayer::alloc(ctx, tiered_kv, max_ctx, nh_kv, 256, mc)?;
                kv_vram += kv.vram_bytes();
                kv_caches.push(Some(kv));
                kv_layer_count += 1;
            }
            if tiered_kv.is_active_for(max_ctx) {
                println!(
                    "[{}] tiered KV enabled on {n_full} full-attn layers: sinks={} BF16 | hot={} BF16 | cold={} (max_ctx={max_ctx})",
                    cfg.arch().as_str(),
                    tiered_kv.n_sink,
                    tiered_kv.hot_window,
                    tiered_kv.cold_fmt.as_str(),
                );
            }
        }
        let has_kv_layers = kv_layer_count > 0;

        let h_embed = ctx.alloc_pinned(mc * d * 4)?;
        let x_f32 = alloc_d(mc * d * 4)?;
        let normed = alloc_d(mc * d * 2)?;
        let sub_out_f32 = alloc_d(mc * d * 4)?;

        let qkvz_raw = alloc_d(mc * (c_dim + val_dim) * 2)?;
        let qkv_conv = alloc_d(mc * c_dim * 2)?;
        let ab_f32 = alloc_d(mc * 2 * nh_v * 4)?;
        let gdn_out_f32 = alloc_d(mc * val_dim * 4)?;
        let attn_out_bf16 = alloc_d(mc * val_dim.max(nh_q * 256) * 2)?;

        let qkv_full_raw = alloc_d(mc * (nh_q * 512 + 2 * nh_kv * 256) * 2)?;
        let (q_rot, part_slots, part_m, part_l, part_o, cold_init_m, cold_init_l, cold_init_o) =
            if !has_kv_layers {
                (
                    alloc_d(4)?,
                    0usize,
                    alloc_d(4)?,
                    alloc_d(4)?,
                    alloc_d(4)?,
                    None,
                    None,
                    None,
                )
            } else {
                let q_rot = alloc_d(mc * nh_q * 256 * 2)?;
                let split_rows = verify_max_rows.min(mc);
                let max_splits = 32usize;
                let tiered_active = tiered_kv.is_active_for(max_ctx);
                let part_slots = (split_rows * max_splits)
                    .max(logits_max_rows * 16)
                    .max(if tiered_active { 32 * 8 } else { 0 });
                let part_m = alloc_d(part_slots * nh_q * 4)?;
                let part_l = alloc_d(part_slots * nh_q * 4)?;
                let part_o = alloc_d(part_slots * nh_q * 256 * 4)?;
                let (cold_init_m, cold_init_l, cold_init_o) = if tiered_active {
                    (
                        Some(alloc_d(mc * nh_q * 4)?),
                        Some(alloc_d(mc * nh_q * 4)?),
                        Some(alloc_d(mc * nh_q * 256 * 4)?),
                    )
                } else {
                    (None, None, None)
                };
                (
                    q_rot,
                    part_slots,
                    part_m,
                    part_l,
                    part_o,
                    cold_init_m,
                    cold_init_l,
                    cold_init_o,
                )
            };

        let sh_gu = alloc_d(mc * 2 * ffn_i * 2)?;
        let sh_act = alloc_d(mc * ffn_i * 2)?;

        let mut moe_extra_vram = 0usize;
        let moe = if cfg.is_dense {
            None
        } else {
            let top_k = cfg.num_experts_per_tok;
            let router_logits = alloc_d(mc * (cfg.num_experts + 1) * 4)?;
            let d_picks = alloc_d(mc * top_k * 4)?;
            let d_mapped = alloc_d(mc * top_k * 4)?;
            let d_wts = alloc_d(mc * top_k * 4)?;
            let moe_small_rows = verify_max_rows;
            let d_wts_tmp = alloc_d(moe_small_rows * top_k * 4)?;
            let h_picks = ctx.alloc_pinned(mc * top_k * 4)?;
            let h_wts = ctx.alloc_pinned(mc * top_k * 4)?;
            let h_w1_mapped = ctx.alloc_pinned(moe_small_rows * top_k * 4)?;
            let h_w2_mapped = ctx.alloc_pinned(moe_small_rows * top_k * 4)?;
            let h_w1_wts = ctx.alloc_pinned(moe_small_rows * top_k * 4)?;
            let h_w2_wts = ctx.alloc_pinned(moe_small_rows * top_k * 4)?;
            let st_waves = (moe_small_rows * top_k).min(cfg.num_experts).div_ceil(PF_WAVE_SLOTS);
            let h_st_mapped = ctx.alloc_pinned(st_waves * moe_small_rows * top_k * 4)?;
            let h_st_wts = ctx.alloc_pinned(st_waves * moe_small_rows * top_k * 4)?;
            let sh_out_f32 = alloc_d(mc * d * 4)?;
            let sh_gate_logit = alloc_d(mc * 4)?;
            let routed_out_f32 = alloc_d(mc * d * 4)?;
            let exl3_sc = Exl3MoeScratch::alloc(ctx, moe_small_rows, top_k, d, cfg.moe_intermediate_size, 4)?;
            stream.memset_d32_async(exl3_sc.slot_y.ptr(), 0, exl3_sc.slot_y.len() / 4)?;
            let max_pairs = pf_max_pairs.max(mc * top_k);
            let max_tiles = max_pairs + cfg.num_experts;
            let pf_sc = Exl3PrefillScratch::alloc(ctx, max_pairs, max_tiles, d, cfg.moe_intermediate_size)?;
            moe_extra_vram += pf_sc.vram_bytes
                + exl3_sc.z.len()
                + exl3_sc.slot_y.len()
                + exl3_sc.xg.len()
                + exl3_sc.xu.len()
                + exl3_sc.xd.len();
            let (pf_x_dev, pf_normed_dev, d_macro_picks, d_macro_wts, h_macro_picks, h_macro_wts) =
                if pf_macro_batch > 0 {
                    (
                        Some(alloc_d(pf_macro_batch * d * 4)?),
                        Some(alloc_d(pf_macro_batch * d * 2)?),
                        Some(alloc_d(pf_macro_batch * top_k * 4)?),
                        Some(alloc_d(pf_macro_batch * top_k * 4)?),
                        Some(ctx.alloc_pinned(pf_macro_batch * top_k * 4)?),
                        Some(ctx.alloc_pinned(pf_macro_batch * top_k * 4)?),
                    )
                } else {
                    (None, None, None, None, None, None)
                };
            Some(MoeState {
                router_logits,
                d_picks,
                d_mapped,
                d_wts,
                d_wts_tmp,
                h_picks,
                h_wts,
                h_w1_mapped,
                h_w2_mapped,
                h_w1_wts,
                h_w2_wts,
                h_st_mapped,
                h_st_wts,
                skipped_cold: Vec::new(),
                sh_out_f32,
                sh_gate_logit,
                routed_out_f32,
                exl3_sc,
                pf_sc,
                pf_x_dev,
                pf_normed_dev,
                d_macro_picks,
                d_macro_wts,
                h_macro_picks,
                h_macro_wts,
            })
        };

        let d_logits = alloc_d(logits_max_rows * cfg.vocab_size * 4)?;
        let h_logits = ctx.alloc_pinned(verify_max_rows * cfg.vocab_size * 4)?;
        let argmax_part_val = alloc_d(logits_max_rows * 32 * 4)?;
        let argmax_part_idx = alloc_d(logits_max_rows * 32 * 4)?;
        let d_argmax = alloc_d(logits_max_rows * 4)?;
        let h_argmax = ctx.alloc_pinned(logits_max_rows * 4)?;
        let lora_out_dim = solospec_max_out_dim.max(d);
        let (d_lora_mid, d_lora_out, d_carry_ids, d_carry_wts, h_carry_ids, h_carry_wts) =
            if solospec_max_rank > 0 {
                (
                    Some(alloc_d(verify_max_rows * solospec_max_rank * 2)?),
                    Some(alloc_d(verify_max_rows * lora_out_dim * 4)?),
                    Some(alloc_d(verify_max_rows * SOLOSPEC_CARRY_TOPK * 4)?),
                    Some(alloc_d(verify_max_rows * SOLOSPEC_CARRY_TOPK * 4)?),
                    Some(ctx.alloc_pinned(verify_max_rows * SOLOSPEC_CARRY_TOPK * 4)?),
                    Some(ctx.alloc_pinned(verify_max_rows * SOLOSPEC_CARRY_TOPK * 4)?),
                )
            } else {
                (None, None, None, None, None, None)
            };
        let d_step_ctrl = alloc_d(8 * 4)?;
        let mut h_step_ctrl = ctx.alloc_pinned(8 * 4)?;
        h_step_ctrl.as_i32_mut().fill(0);
        let d_commit_ctrl = alloc_d(8 * 4)?;
        let mut h_commit_ctrl = ctx.alloc_pinned(8 * 4)?;
        h_commit_ctrl.as_i32_mut().fill(0);
        stream.memset_d32_async(d_step_ctrl.ptr(), 0, 8)?;
        stream.memset_d32_async(d_commit_ctrl.ptr(), 0, 8)?;
        let taps_bf16 = if drafter_taps > 0 {
            Some(alloc_d(mc * drafter_taps * d * 2)?)
        } else {
            None
        };
        drop(alloc_d);
        let litetree = if has_litetree {
            let mut full_k_ptrs = Vec::with_capacity(kv_caches.len());
            let mut full_v_ptrs = Vec::with_capacity(kv_caches.len());
            for kv in kv_caches.iter().flatten() {
                full_k_ptrs.push(kv.hot_k_ptr());
                full_v_ptrs.push(kv.hot_v_ptr());
            }
            let ws = LiteTreeWorkspace::alloc(ctx, stream, d, &full_k_ptrs, &full_v_ptrs)?;
            vram += ws.vram_bytes;
            Some(ws)
        } else {
            None
        };
        let solospec_p3 = if has_solospec {
            let allow_sparse_cold = tiered_kv.cold_fmt != ColdKvFormat::KVarN2Nested;
            let p3 = SoloSpecPhase3Scratch::alloc(
                ctx,
                stream,
                kv_layer_count,
                nh_kv,
                max_ctx,
                allow_sparse_cold,
            )?;
            vram += p3.vram_bytes;
            Some(p3)
        } else {
            None
        };
        vram += kv_vram + moe_extra_vram;
        stream.synchronize()?;

        Ok(Self {
            max_ctx,
            max_chunk: user_max_chunk,
            scratch_max_rows: mc,
            verify_max_rows,
            logits_max_rows,
            pos: 0,
            live_tokens: Vec::new(),
            live_vision: Vec::new(),
            rope_delta: 0,
            conv_states,
            gdn_states,
            kv_caches,
            ark_states,
            ark_verify_bufs,
            ark_scratch,
            ark_pool_safe_steps: 0,
            verify_qkvz,
            verify_qkv_conv,
            verify_ab,
            h_embed,
            x_f32,
            normed,
            sub_out_f32,
            qkvz_raw,
            qkv_conv,
            ab_f32,
            gdn_out_f32,
            attn_out_bf16,
            qkv_full_raw,
            q_rot,
            part_slots,
            part_m,
            part_l,
            part_o,
            cold_init_m,
            cold_init_l,
            cold_init_o,
            sh_gu,
            sh_act,
            pf_macro_batch: if cfg.is_dense { 0 } else { pf_macro_batch },
            moe,
            d_logits,
            h_logits,
            argmax_part_val,
            argmax_part_idx,
            d_argmax,
            h_argmax,
            d_lora_mid,
            d_lora_out,
            d_carry_ids,
            d_carry_wts,
            h_carry_ids,
            h_carry_wts,
            litetree,
            solospec_p3,
            d_step_ctrl,
            h_step_ctrl,
            d_commit_ctrl,
            h_commit_ctrl,
            decode_graphs: HashMap::new(),
            commit_graph: None,
            d_gdn_commit_descs: None,
            taps_bf16,
            drafter_ctx_log: Vec::new(),
            drafter_ctx_cap: 0,
            prefix_cache_slots,
            snapshots: Vec::new(),
            prefix_disk: None,
            live_logits_tokens: Vec::new(),
            live_logits: None,
            live_is_exact: true,
            state_vram_bytes: vram,
        })
    }

    /// Mark live GPU KV/recurrent state unusable without clearing saved snapshots.
    ///
    /// Called before mutating GPU state on snapshot restore and on any post-mutation error in
    /// prefill or decode so a partial CUDA failure can never leave stale `live_tokens` reusable.
    pub fn invalidate_live(&mut self) {
        self.pos = 0;
        self.live_tokens.clear();
        self.live_vision.clear();
        self.rope_delta = 0;
        self.live_logits_tokens.clear();
        self.live_logits = None;
        self.drafter_ctx_log.clear();
        self.live_is_exact = true;
        self.ark_pool_safe_steps = 0;
        if let Some(ref mut p3) = self.solospec_p3 {
            p3.sparse_tiles_valid = false;
        }
    }

    #[inline]
    fn first_kv(&self) -> Option<&TieredKvLayer> {
        self.kv_caches.iter().flatten().next()
    }

    #[inline]
    fn has_ark_gdn(&self) -> bool {
        !self.ark_states.is_empty()
    }

    pub fn reset(&mut self, stream: &Stream) -> Result<(), Box<dyn Error>> {
        self.invalidate_live();
        for cs in &self.conv_states {
            stream.memset_d32_async(cs.ptr(), 0, cs.len() / 4)?;
        }
        for gs in &self.gdn_states {
            stream.memset_d32_async(gs.ptr(), 0, gs.len() / 4)?;
        }
        for kv in self.kv_caches.iter_mut().flatten() {
            kv.reset();
        }
        for ark in self.ark_states.iter().flatten() {
            ark.reset(stream)?;
        }
        if let Some(ref mut p3) = self.solospec_p3 {
            p3.reset_sparse(stream)?;
        }
        Ok(())
    }

    fn persist_snapshot_to_disk(&mut self, snap: &PrefixSnapshot) {
        let has_tiered_kv = self.first_kv().is_some_and(|kv| kv.is_tiered());
        if let Some(ref mut disk) = self.prefix_disk {
            if snap.tokens.len() >= 16 {
                let meta = DiskPrefixMeta {
                    tokens: &snap.tokens,
                    vision_spans: &snap.vision_spans,
                    pos: snap.tokens.len(),
                    has_logits: snap.last_logits.is_some(),
                    has_drafter: !snap.drafter_ctx.is_empty(),
                    has_tiered_kv,
                };
                if let Err(e) = disk.save_stream(&meta, |w| write_qwen_snapshot_payload(w, snap)) {
                    eprintln!("[prefix-disk] warning: failed to persist Qwen snapshot: {e}");
                }
            }
        }
    }

    fn push_ram_snapshot(&mut self, snap: PrefixSnapshot) {
        if self.prefix_cache_slots == 0 || self.has_ark_gdn() {
            return;
        }
        if let Some(existing) = self
            .snapshots
            .iter_mut()
            .find(|s| s.tokens == snap.tokens && s.vision_spans == snap.vision_spans)
        {
            if existing.last_logits.is_none() && snap.last_logits.is_some() {
                existing.last_logits = snap.last_logits;
            }
            return;
        }
        if self.snapshots.len() >= self.prefix_cache_slots {
            // Keep snapshot[0] if it's a shorter system prompt prefix; evict oldest non-zero otherwise
            let evict_idx = if self.snapshots.len() > 1
                && self.snapshots[0].tokens.len() < self.snapshots[1].tokens.len()
            {
                1
            } else {
                0
            };
            self.snapshots.remove(evict_idx);
        }
        self.snapshots.push(snap);
    }

    fn save_snapshot(
        &mut self,
        stream: &Stream,
        cfg: &Qwen35MoeConfig,
        last_logits: Option<Vec<f32>>,
    ) -> Result<(), Box<dyn Error>> {
        if !self.live_is_exact
            || self.has_ark_gdn()
            || (self.prefix_cache_slots == 0 && self.prefix_disk.is_none())
            || self.pos == 0
            || self.live_tokens.len() != self.pos
        {
            return Ok(());
        }
        // Update logits on duplicate RAM snapshot (and upgrade disk copy if present)
        if let Some(idx) = self
            .snapshots
            .iter()
            .position(|s| s.tokens == self.live_tokens && s.vision_spans == self.live_vision)
        {
            if self.snapshots[idx].last_logits.is_none() && last_logits.is_some() {
                self.snapshots[idx].last_logits = last_logits;
            }
            if self.prefix_disk.is_some() && self.snapshots[idx].tokens.len() >= 16 {
                let has_tiered_kv = self.first_kv().is_some_and(|kv| kv.is_tiered());
                let snap_ref = &self.snapshots[idx];
                if let Some(ref mut disk) = self.prefix_disk {
                    let meta = DiskPrefixMeta {
                        tokens: &snap_ref.tokens,
                        vision_spans: &snap_ref.vision_spans,
                        pos: snap_ref.tokens.len(),
                        has_logits: snap_ref.last_logits.is_some(),
                        has_drafter: !snap_ref.drafter_ctx.is_empty(),
                        has_tiered_kv,
                    };
                    if let Err(e) =
                        disk.save_stream(&meta, |w| write_qwen_snapshot_payload(w, snap_ref))
                    {
                        eprintln!("[prefix-disk] warning: failed to persist Qwen snapshot: {e}");
                    }
                }
            }
            return Ok(());
        }
        // When RAM cache is disabled (`prefix_cache_slots == 0`), skip GPU DtoH for short prefixes below disk threshold.
        if self.prefix_cache_slots == 0 && self.pos < 16 {
            return Ok(());
        }
        let mut conv_states = Vec::with_capacity(self.conv_states.len());
        let mut gdn_states = Vec::with_capacity(self.gdn_states.len());
        let mut kv_caches = Vec::with_capacity(self.kv_caches.len());
        let copy_res: Result<(), Box<dyn Error>> = (|| {
            for (cs, gs) in self.conv_states.iter().zip(self.gdn_states.iter()) {
                conv_states.push(vec![0u8; cs.len()]);
                gdn_states.push(vec![0u8; gs.len()]);
                let cb = conv_states.last_mut().unwrap();
                let gb = gdn_states.last_mut().unwrap();
                unsafe {
                    stream.dtoh_async(cb.as_mut_ptr(), cs.ptr(), cs.len())?;
                    stream.dtoh_async(gb.as_mut_ptr(), gs.ptr(), gs.len())?;
                }
            }
            for kv in self.kv_caches.iter().flatten() {
                kv_caches.push(kv.snapshot(stream, self.pos)?);
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        copy_res?;
        sync_res?;

        // Retain the exact maximum history window needed by the active drafter rings (never truncated below ring_cap!)
        let d = cfg.hidden_size;
        let logged_rows = self.drafter_ctx_log.len() / d;
        let keep_rows = if self.drafter_ctx_cap > 0 {
            logged_rows.min(self.drafter_ctx_cap).min(self.pos)
        } else {
            0
        };
        let drafter_ctx = if keep_rows > 0 {
            self.drafter_ctx_log[(logged_rows - keep_rows) * d..].to_vec()
        } else {
            Vec::new()
        };
        let drafter_from_pos = if keep_rows > 0 {
            self.pos - keep_rows
        } else {
            0
        };

        let snap = PrefixSnapshot {
            tokens: self.live_tokens.clone(),
            vision_spans: self.live_vision.clone(),
            rope_delta: self.rope_delta,
            conv_states,
            gdn_states,
            kv_caches,
            drafter_ctx,
            drafter_from_pos,
            last_logits,
        };
        self.persist_snapshot_to_disk(&snap);
        self.push_ram_snapshot(snap);
        Ok(())
    }

    fn validate_snapshot(
        &self,
        cfg: &Qwen35MoeConfig,
        has_drafter: bool,
        snap: &PrefixSnapshot,
    ) -> Result<(), String> {
        if snap.tokens.is_empty() || snap.tokens.len() >= self.max_ctx {
            return Err(format!(
                "invalid Qwen snapshot len {} for max_ctx {}",
                snap.tokens.len(),
                self.max_ctx
            ));
        }
        validate_vision_span_keys(snap.tokens.len(), &snap.vision_spans)?;
        if self.has_ark_gdn() {
            return Err("Qwen prefix snapshots are not supported when Ark-GDN is active".to_owned());
        }
        if snap.conv_states.len() != self.conv_states.len()
            || snap.gdn_states.len() != self.gdn_states.len()
            || snap.kv_caches.len() != self.kv_caches.iter().flatten().count()
        {
            return Err("Qwen snapshot layer count mismatch".to_owned());
        }
        for (i, (cs, sb)) in self.conv_states.iter().zip(snap.conv_states.iter()).enumerate() {
            if sb.len() != cs.len() {
                return Err(format!("Qwen snapshot conv[{i}] len {} != {}", sb.len(), cs.len()));
            }
        }
        for (i, (gs, sb)) in self.gdn_states.iter().zip(snap.gdn_states.iter()).enumerate() {
            if sb.len() != gs.len() {
                return Err(format!("Qwen snapshot gdn[{i}] len {} != {}", sb.len(), gs.len()));
            }
        }
        for (i, (kv, skv)) in self.kv_caches.iter().flatten().zip(snap.kv_caches.iter()).enumerate() {
            kv.validate_snapshot(skv, snap.tokens.len())
                .map_err(|e| format!("Qwen snapshot kv[{i}] invalid: {e}"))?;
        }
        if snap.drafter_ctx.len() % cfg.hidden_size != 0 {
            return Err("Qwen snapshot drafter_ctx length not divisible by hidden_size".to_owned());
        }
        let dr_rows = snap.drafter_ctx.len() / cfg.hidden_size;
        if has_drafter {
            let required_rows = snap.tokens.len().min(self.drafter_ctx_cap.max(1));
            if dr_rows < required_rows {
                return Err(format!(
                    "Qwen snapshot drafter_ctx rows {dr_rows} < required {required_rows} (pos={}, cap={})",
                    snap.tokens.len(),
                    self.drafter_ctx_cap
                ));
            }
            let dr_end = snap
                .drafter_from_pos
                .checked_add(dr_rows)
                .ok_or_else(|| "Qwen snapshot drafter_ctx span overflow".to_owned())?;
            if dr_end != snap.tokens.len() {
                return Err(format!(
                    "Qwen snapshot drafter_ctx span {}..{dr_end} != tokens.len() {}",
                    snap.drafter_from_pos,
                    snap.tokens.len()
                ));
            }
        } else if !snap.drafter_ctx.is_empty() || snap.drafter_from_pos != 0 {
            return Err("Qwen snapshot carries drafter_ctx without active drafter".to_owned());
        }
        if let Some(ref logits) = snap.last_logits {
            if logits.len() != cfg.vocab_size {
                return Err(format!(
                    "Qwen snapshot logits len {} != vocab {}",
                    logits.len(),
                    cfg.vocab_size
                ));
            }
        }
        Ok(())
    }

    fn restore_snapshot_ref(
        &mut self,
        stream: &Stream,
        cfg: &Qwen35MoeConfig,
        has_drafter: bool,
        snap: &PrefixSnapshot,
    ) -> Result<(Option<Vec<f32>>, Vec<u16>, usize), Box<dyn Error>> {
        self.validate_snapshot(cfg, has_drafter, snap)?;
        self.invalidate_live();
        let copy_res = (|| -> Result<(), Box<dyn Error>> {
            for (i, cs) in self.conv_states.iter().enumerate() {
                unsafe {
                    stream.htod_async(cs.ptr(), snap.conv_states[i].as_ptr(), snap.conv_states[i].len())?;
                }
            }
            for (i, gs) in self.gdn_states.iter().enumerate() {
                unsafe {
                    stream.htod_async(gs.ptr(), snap.gdn_states[i].as_ptr(), snap.gdn_states[i].len())?;
                }
            }
            for (i, kv) in self.kv_caches.iter_mut().flatten().enumerate() {
                kv.restore(stream, &snap.kv_caches[i], snap.tokens.len())?;
            }
            if let Some(ref mut p3) = self.solospec_p3 {
                p3.reset_sparse(stream)?;
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        copy_res?;
        sync_res?;
        self.pos = snap.tokens.len();
        self.live_tokens = snap.tokens.clone();
        self.live_vision = snap.vision_spans.clone();
        self.rope_delta = snap.rope_delta;
        self.live_logits_tokens = snap.tokens.clone();
        self.live_logits = snap.last_logits.clone();
        self.drafter_ctx_log = snap.drafter_ctx.clone();
        self.live_is_exact = true;
        Ok((snap.last_logits.clone(), snap.drafter_ctx.clone(), snap.drafter_from_pos))
    }

    fn restore_snapshot(
        &mut self,
        stream: &Stream,
        cfg: &Qwen35MoeConfig,
        has_drafter: bool,
        idx: usize,
    ) -> Result<(Option<Vec<f32>>, Vec<u16>, usize), Box<dyn Error>> {
        let mut tmp = PrefixSnapshot {
            tokens: Vec::new(),
            vision_spans: Vec::new(),
            rope_delta: 0,
            conv_states: Vec::new(),
            gdn_states: Vec::new(),
            kv_caches: Vec::new(),
            drafter_ctx: Vec::new(),
            drafter_from_pos: 0,
            last_logits: None,
        };
        std::mem::swap(&mut self.snapshots[idx], &mut tmp);
        let res = self.restore_snapshot_ref(stream, cfg, has_drafter, &tmp);
        std::mem::swap(&mut self.snapshots[idx], &mut tmp);
        res
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Qwen35Prof {
    calls: usize,
    total_rows: usize,
    attn_lin_secs: f64,
    attn_full_secs: f64,
    shared_mlp_secs: f64,
    moe_secs: f64,
    lm_head_secs: f64,
}

pub struct MoeRuntime {
    pub pool: TieredExpertPool,
    pub(crate) scales: Exl3ScaleBank,
    pub(crate) exl3_ptr_tables: [DeviceBuf; 3],
}

impl MoeRuntime {
    pub(crate) fn view(&self, dims: usize, inter: usize, codebook: Codebook) -> Exl3ExpertsView {
        Exl3ExpertsView {
            gt_ptrs: self.exl3_ptr_tables[0].ptr(),
            ut_ptrs: self.exl3_ptr_tables[1].ptr(),
            dt_ptrs: self.exl3_ptr_tables[2].ptr(),
            k2_g: self.pool.vram_k2_ptr(0),
            k2_u: self.pool.vram_k2_ptr(1),
            k2_d: self.pool.vram_k2_ptr(2),
            suh_g: self.scales.vram_ptr(0),
            suh_u: self.scales.vram_ptr(1),
            svh_g: self.scales.vram_ptr(2),
            svh_u: self.scales.vram_ptr(3),
            suh_d: self.scales.vram_ptr(4),
            svh_d: self.scales.vram_ptr(5),
            experts: self.pool.vram_slots(),
            dims,
            inter,
            inters: self.pool.vram_inter_ptr(),
            swiglu_limit: 0.0,
            up_limit: 0.0,
            act_mode: 1,
            codebook,
        }
    }

}

pub struct Qwen35MoeModel {
    ctx: Arc<CudaContext>,
    ckpt_dir: PathBuf,
    vision_spec: Option<VisionSpec>,
    pub cfg: Qwen35MoeConfig,
    embed: EmbedTable,
    layers: Vec<Qwen35Layer>,
    final_norm: DeviceBuf,
    lm_head: DenseWeight,
    pub moe: Option<MoeRuntime>,
    d_live_mask: Option<DeviceBuf>,
    pub(crate) reap_profile: Option<m3tis_format::reap::ReapProfile>,
    pub all_experts_in_vram: bool,
    pub all_experts_in_vram_plus_ram: bool,
    pub drafter: Option<DFlashGenDrafter>,
    pub(crate) solospec: Option<SoloSpecAdapter>,
    linear: LinearKernels,
    exl3_dense: Option<(Exl3DenseKernels, Exl3DenseScratch)>,
    /// Scratch for [`DenseWeight::Lora`]. Allocated once, so captured graphs can hold its address.
    lora_mid: Option<DeviceBuf>,
    exl3: Exl3MoeKernels,
    /// Combine a layer's expert waves in pick order instead of wave by wave ([`WaveOut`]).
    slot_combine: bool,
    /// Queue a layer's expert uploads before its GPU work, so they overlap all of it.
    copies_first: bool,
    /// Runs part of a wave's RAM misses. `None` when every expert is in VRAM, and when switched off.
    cpu_mul1: Option<CpuMul1Route>,
    ops: Qwen35Ops,
    tkv: TieredKvKernels,
    remap: RouterRemapKernels,
    dice: DiceOpsKernels,
    ark_ops: Option<ArkGdnOps>,
    ark_params: Option<ArkGdnParams>,
    ark_weights: Vec<Option<ArkGdnLayerWeights>>,
    ark_keep_reader_layers: Vec<usize>,
    ark_threshold_scale: f32,
    moe_norm_k: usize,
    moe_norm_cal: crate::engine::MoeTopkNormCalibration,
    compute_stream: Stream,
    graphs_enabled: bool,
    use_ngram_copy: bool,
    ngram_index: crate::ngram_index::FlatNgramIndex,
    prof_enabled: bool,
    prof: Qwen35Prof,
    pub lora_applied: usize,
    pub load_summary: LoadSummary,
}

impl Qwen35MoeModel {
    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
    ) -> Result<(Self, Qwen35MoeState), Box<dyn Error>> {
        opts.reject_weight_patch()?;
        let t0 = Instant::now();
        let mut st = SafetensorsIndex::open_dir(ckpt_dir)?;
        if opts.prefix_cache_dir.is_some() || opts.weight_cache_dir.is_some() {
            st.enable_content_digest();
        }
        let mut cfg = Qwen35MoeConfig::from_checkpoint(ckpt_dir, &st)?;
        let moe_norm_cal = opts.moe_topk_norm_calibration;
        let moe_norm_k = if cfg.is_dense {
            if opts.moe_top_k.is_some()
                || moe_norm_cal != crate::engine::MoeTopkNormCalibration::None
            {
                return Err(
                    "--moe-top-k / --moe-topk-norm-calibration are only supported for MoE checkpoints"
                        .into(),
                );
            }
            0
        } else {
            let (active_top_k, norm_k) =
                crate::engine::resolve_moe_routing(cfg.k_train, cfg.num_experts, opts)?;
            cfg.num_experts_per_tok = active_top_k;
            if active_top_k != cfg.k_train || norm_k != 0 {
                eprintln!(
                    "[qwen35_moe] MoE routing override: top_k={}/{} (norm_calibration={})",
                    active_top_k,
                    cfg.k_train,
                    moe_norm_cal.as_str()
                );
            }
            norm_k
        };
        let vision_spec = detect_vision_spec(ckpt_dir)?;
        let compute_stream = ctx.stream()?;
        let linear = LinearKernels::load(ctx)?;
        let exl3 = Exl3MoeKernels::load(ctx)?;
        let ops = Qwen35Ops::load(ctx)?;
        let tkv = TieredKvKernels::load(ctx)?;
        let dice = DiceOpsKernels::load(ctx)?;
        let remap = RouterRemapKernels::load(ctx)?;

        let weight_pack = if opts.pack_dense_q3 {
            WeightPack::Q3
        } else if opts.pack_dense_q4 {
            WeightPack::Q4
        } else {
            WeightPack::Bf16
        };
        let head_pack = if opts.pack_head_q4 {
            WeightPack::Q4
        } else {
            WeightPack::Bf16
        };
        let wp_byte: u8 = match weight_pack {
            WeightPack::Bf16 => 0,
            WeightPack::Q4 => 1,
            WeightPack::Q3 => 2,
        };
        let hp_byte: u8 = match head_pack {
            WeightPack::Bf16 => 0,
            WeightPack::Q4 => 1,
            WeightPack::Q3 => 2,
        };

        // Optional load-time PEFT LoRA adapter (e.g. harness-hub/Qwen3.8-27B-pi-adapted)
        let lora_adapter: Option<PeftLoraAdapter> = match &opts.lora_dir {
            Some(dir) => {
                let mut adapter = PeftLoraAdapter::open(dir)?;
                if adapter.fan_in_fan_out {
                    return Err("LoRA adapters with fan_in_fan_out=true are not supported".into());
                }
                if opts.prefix_cache_dir.is_some() || opts.weight_cache_dir.is_some() {
                    adapter.enable_content_digest();
                }
                Some(adapter)
            }
            None => None,
        };

        let st_meta_pre_embed = if opts.weight_cache_dir.is_some() {
            st.shards_meta_digest().ok()
        } else {
            None
        };
        let embed = EmbedTable::load(&st, &cfg.prefix, cfg.vocab_size, cfg.hidden_size)?;
        let raw_digest_after_embed = st.raw_read_digest();

        // Optional persistent M3TISWGT v1 pre-packed NVMe dense weight cache
        let mut wgt_source_meta: Option<(u64, u64)> = None;
        let mut wgt_store: Option<WeightCacheStore> = if let Some(ref wdir) = opts.weight_cache_dir {
            let fp_res: std::io::Result<(u64, u64, u64)> = (|| {
                let st_meta = st.shards_meta_digest()?;
                if st_meta_pre_embed != Some(st_meta) {
                    return Err(std::io::Error::other(
                        "checkpoint shards changed during embedding load",
                    ));
                }
                let lora_meta = match &lora_adapter {
                    Some(ad) => ad.meta_digest()?,
                    None => 0u64,
                };
                let fp = compute_weight_fingerprint(&[
                    cfg.arch().as_str().as_bytes(),
                    &cfg.config_digest.to_le_bytes(),
                    &st_meta.to_le_bytes(),
                    &raw_digest_after_embed.to_le_bytes(),
                    &lora_meta.to_le_bytes(),
                    &[wp_byte, hp_byte, opts.dense_exl3.as_u8()],
                ]);
                Ok((fp, st_meta, lora_meta))
            })();
            match fp_res {
                Ok((fp, st_meta, lora_meta)) => {
                    wgt_source_meta = Some((st_meta, lora_meta));
                    match WeightCacheStore::open(wdir, cfg.arch().as_str(), fp, opts.weight_cache_max_gib) {
                        Ok(store) => store,
                        Err(e) => {
                            eprintln!("[weight-cache] warning: could not open {}: {e}", wdir.display());
                            None
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[weight-cache] warning: could not fingerprint checkpoint ({e}); disabling weight cache");
                    None
                }
            }
        } else {
            None
        };

        let mut uploader = PinnedUploader::new(ctx)?;
        let pfx = &cfg.prefix;
        let d = cfg.hidden_size;
        let c_dim = cfg.linear_qkv_dim();
        let val_dim = cfg.linear_val_dim();
        let nh_q = cfg.num_attention_heads;
        let nh_kv = cfg.num_key_value_heads;
        let sh_i = cfg.shared_expert_intermediate_size;
        let dense_i = cfg.intermediate_size;

        // Try warm M3TISWGT v1 pre-packed load first (falls back cleanly to cold load on miss/corruption).
        let mut discard_wgt_store = false;
        let cached_load = if let Some(ref store) = wgt_store {
            let t_wc = Instant::now();
            match store.open_reader(ctx) {
                Ok(Some(mut reader)) => {
                    let hdr = reader.header();
                    let flen = reader.file_len();
                    let (rdev, rino) = reader.file_identity();
                    let load_res = try_load_qwen_dense_from_cache(
                        ctx,
                        &compute_stream,
                        &st,
                        &cfg,
                        &mut reader,
                        &mut uploader,
                    )
                    .and_then(|(mut layers, final_norm, mut lm_head, dense_vram_bytes)| {
                        reader.finish_verify(&compute_stream)?;
                        let adapter_stats = match &lora_adapter {
                            Some(adapter) => attach_adapter(
                                ctx, &compute_stream, &mut uploader, adapter, &cfg, &mut layers, &mut lm_head,
                                HashSet::new(), true,
                            )?,
                            None => AdapterStats::default(),
                        };
                        if adapter_stats.modules() != hdr.flags as usize {
                            return Err(crate::weight_cache::weight_cache_data_err(format!(
                                "M3TISWGT entry was saved with {} LoRA modules, but the adapter has {}",
                                hdr.flags,
                                adapter_stats.modules()
                            )));
                        }
                        Ok((layers, final_norm, lm_head, dense_vram_bytes, adapter_stats))
                    });
                    match load_res {
                        Ok((layers, final_norm, lm_head, dense_vram_bytes, adapter_stats)) => {
                            drop(reader);
                            let cur_st_meta = st.shards_meta_digest().ok();
                            let cur_lora_meta = match &lora_adapter {
                                Some(ad) => ad.meta_digest().ok(),
                                None => Some(0u64),
                            };
                            let meta_unchanged = match (wgt_source_meta, cur_st_meta, cur_lora_meta) {
                                (Some((es, el)), Some(cs), Some(cl)) => es == cs && el == cl,
                                _ => false,
                            };
                            if !meta_unchanged {
                                eprintln!(
                                    "[weight-cache] checkpoint shards changed during warm hybrid load of {}; falling back to cold load",
                                    store.filename()
                                );
                                discard_wgt_store = true;
                                st.set_raw_read_digest(raw_digest_after_embed);
                                None
                            } else {
                                st.set_raw_read_digest(hdr.source_content_digest);
                                eprintln!(
                                    "[weight-cache] HIT {} ({:.1} MiB in {:.2}s)",
                                    store.filename(),
                                    flen as f64 / (1024.0 * 1024.0),
                                    t_wc.elapsed().as_secs_f64(),
                                );
                                Some((
                                    layers,
                                    final_norm,
                                    lm_head,
                                    dense_vram_bytes,
                                    hdr.lora_content_digest,
                                    adapter_stats,
                                ))
                            }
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
                            st.set_raw_read_digest(raw_digest_after_embed);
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
        if discard_wgt_store {
            wgt_store = None;
        }

        let (layers, final_norm, lm_head, mut dense_vram_bytes, lora_cid, adapter_stats) =
            if let Some(hit) = cached_load {
                hit
            } else {
                let lora_scratch: Option<LoraScratch> = match &lora_adapter {
                    Some(ad) => {
                        let (max_a, max_b) = ad.max_ab_elems();
                        Some(LoraScratch {
                            d_a: ctx.alloc_device((max_a * 4).max(4))?,
                            d_b: ctx.alloc_device((max_b * 4).max(4))?,
                        })
                    }
                    None => None,
                };
                let lora_ref = lora_adapter.as_ref().zip(lora_scratch.as_ref());
                let mut matched_lora: HashSet<String> = HashSet::new();

                // Lazily allocated on-GPU EXL3->BF16 dequant workspace (0 bytes if 100% direct EXL3!)
                let k_max = cfg
                    .hidden_size
                    .max(cfg.linear_val_dim())
                    .max(cfg.num_attention_heads * cfg.head_dim)
                    .max(cfg.ffn_scratch_inter());
                let mut deq_slot: Option<DequantScratch> = None;

                let mut dense_vram_bytes = 0usize;
                let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
                let mut lin_idx = 0usize;
                let mut full_idx = 0usize;

                for l in 0..cfg.num_hidden_layers {
                    let lp = format!("{pfx}layers.{l}");
                    let input_layernorm = upload_bf16_tensor(ctx, &compute_stream, &st, &mut uploader, &format!("{lp}.input_layernorm.weight"))?;
                    let post_attention_layernorm =
                        upload_bf16_tensor(ctx, &compute_stream, &st, &mut uploader, &format!("{lp}.post_attention_layernorm.weight"))?;
                    dense_vram_bytes += input_layernorm.len() + post_attention_layernorm.len();

                    let attn = match cfg.layer_types[l] {
                        LayerKind::LinearAttention => {
                            let in_proj_qkv = load_dense_weight(
                                ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                                &mut uploader, lora_ref, &mut matched_lora,
                                &format!("{lp}.linear_attn.in_proj_qkv"), c_dim, d, weight_pack, opts.dense_exl3,
                            )?;
                            let in_proj_z = load_dense_weight(
                                ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                                &mut uploader, lora_ref, &mut matched_lora,
                                &format!("{lp}.linear_attn.in_proj_z"), val_dim, d, weight_pack, opts.dense_exl3,
                            )?;
                            let in_proj_qkvz = DenseWeight::stack_rows(ctx, &compute_stream, vec![in_proj_qkv, in_proj_z])?;
                            let in_proj_ab = upload_stacked_bf16_tensors(
                                ctx,
                                &compute_stream,
                                &st,
                                &mut uploader,
                                &[
                                    &format!("{lp}.linear_attn.in_proj_a.weight"),
                                    &format!("{lp}.linear_attn.in_proj_b.weight"),
                                ],
                            )?;
                            let conv1d_w = upload_bf16_tensor(ctx, &compute_stream, &st, &mut uploader, &format!("{lp}.linear_attn.conv1d.weight"))?;
                            let a_log = upload_f32_tensor(ctx, &compute_stream, &st, &mut uploader, &format!("{lp}.linear_attn.A_log"))?;
                            let dt_bias = upload_f32_tensor(ctx, &compute_stream, &st, &mut uploader, &format!("{lp}.linear_attn.dt_bias"))?;
                            let norm_w = upload_bf16_tensor(ctx, &compute_stream, &st, &mut uploader, &format!("{lp}.linear_attn.norm.weight"))?;
                            let out_proj = load_dense_weight(
                                ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                                &mut uploader, lora_ref, &mut matched_lora,
                                &format!("{lp}.linear_attn.out_proj"), d, val_dim, weight_pack, opts.dense_exl3,
                            )?;
                            dense_vram_bytes += in_proj_qkvz.vram_bytes()
                                + in_proj_ab.len()
                                + conv1d_w.len()
                                + a_log.len()
                                + dt_bias.len()
                                + norm_w.len()
                                + out_proj.vram_bytes();
                            let w = LinearAttnWeights {
                                lin_idx,
                                in_proj_qkvz,
                                in_proj_ab,
                                conv1d_w,
                                a_log,
                                dt_bias,
                                norm_w,
                                out_proj,
                            };
                            lin_idx += 1;
                            LayerAttn::Linear(w)
                        }
                        LayerKind::FullAttention => {
                            let q_proj = load_dense_weight(
                                ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                                &mut uploader, lora_ref, &mut matched_lora,
                                &format!("{lp}.self_attn.q_proj"), nh_q * 2 * cfg.head_dim, d, weight_pack, opts.dense_exl3,
                            )?;
                            let k_proj = load_dense_weight(
                                ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                                &mut uploader, lora_ref, &mut matched_lora,
                                &format!("{lp}.self_attn.k_proj"), nh_kv * cfg.head_dim, d, weight_pack, opts.dense_exl3,
                            )?;
                            let v_proj = load_dense_weight(
                                ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                                &mut uploader, lora_ref, &mut matched_lora,
                                &format!("{lp}.self_attn.v_proj"), nh_kv * cfg.head_dim, d, weight_pack, opts.dense_exl3,
                            )?;
                            let qkv_proj = DenseWeight::stack_rows(ctx, &compute_stream, vec![q_proj, k_proj, v_proj])?;
                            let o_proj = load_dense_weight(
                                ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                                &mut uploader, lora_ref, &mut matched_lora,
                                &format!("{lp}.self_attn.o_proj"), d, nh_q * cfg.head_dim, weight_pack, opts.dense_exl3,
                            )?;
                            let q_norm_w = upload_bf16_tensor(ctx, &compute_stream, &st, &mut uploader, &format!("{lp}.self_attn.q_norm.weight"))?;
                            let k_norm_w = upload_bf16_tensor(ctx, &compute_stream, &st, &mut uploader, &format!("{lp}.self_attn.k_norm.weight"))?;
                            dense_vram_bytes += qkv_proj.vram_bytes()
                                + o_proj.vram_bytes()
                                + q_norm_w.len()
                                + k_norm_w.len();
                            let w = FullAttnWeights {
                                full_idx,
                                qkv_proj,
                                o_proj,
                                q_norm_w,
                                k_norm_w,
                            };
                            full_idx += 1;
                            LayerAttn::Full(w)
                        }
                    };

                    let ffn = if cfg.is_dense {
                        let gate_proj = load_dense_weight(
                            ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                            &mut uploader, lora_ref, &mut matched_lora,
                            &format!("{lp}.mlp.gate_proj"), dense_i, d, weight_pack, opts.dense_exl3,
                        )?;
                        let up_proj = load_dense_weight(
                            ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                            &mut uploader, lora_ref, &mut matched_lora,
                            &format!("{lp}.mlp.up_proj"), dense_i, d, weight_pack, opts.dense_exl3,
                        )?;
                        let gate_up_proj = DenseWeight::stack_rows(ctx, &compute_stream, vec![gate_proj, up_proj])?;
                        let down_proj = load_dense_weight(
                            ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                            &mut uploader, lora_ref, &mut matched_lora,
                            &format!("{lp}.mlp.down_proj"), d, dense_i, weight_pack, opts.dense_exl3,
                        )?;
                        dense_vram_bytes += gate_up_proj.vram_bytes() + down_proj.vram_bytes();
                        LayerFfn::Dense {
                            gate_up_proj,
                            down_proj,
                        }
                    } else {
                        let router_shgate_w = upload_stacked_bf16_tensors(
                            ctx,
                            &compute_stream,
                            &st,
                            &mut uploader,
                            &[
                                &format!("{lp}.mlp.gate.weight"),
                                &format!("{lp}.mlp.shared_expert_gate.weight"),
                            ],
                        )?;
                        let shared_gate_proj = load_dense_weight(
                            ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                            &mut uploader, lora_ref, &mut matched_lora,
                            &format!("{lp}.mlp.shared_expert.gate_proj"), sh_i, d, weight_pack, opts.dense_exl3,
                        )?;
                        let shared_up_proj = load_dense_weight(
                            ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                            &mut uploader, lora_ref, &mut matched_lora,
                            &format!("{lp}.mlp.shared_expert.up_proj"), sh_i, d, weight_pack, opts.dense_exl3,
                        )?;
                        let shared_gu_proj =
                            DenseWeight::stack_rows(ctx, &compute_stream, vec![shared_gate_proj, shared_up_proj])?;
                        let shared_down_proj = load_dense_weight(
                            ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                            &mut uploader, lora_ref, &mut matched_lora,
                            &format!("{lp}.mlp.shared_expert.down_proj"), d, sh_i, weight_pack, opts.dense_exl3,
                        )?;
                        dense_vram_bytes += router_shgate_w.len()
                            + shared_gu_proj.vram_bytes()
                            + shared_down_proj.vram_bytes();
                        LayerFfn::Moe {
                            router_shgate_w,
                            shared_gu_proj,
                            shared_down_proj,
                        }
                    };

                    layers.push(Qwen35Layer {
                        input_layernorm,
                        post_attention_layernorm,
                        attn,
                        ffn,
                    });
                }

                let final_norm = upload_bf16_tensor(ctx, &compute_stream, &st, &mut uploader, &format!("{pfx}norm.weight"))?;
                let mut lm_head = load_dense_weight(
                    ctx, &compute_stream, &st, &exl3, &linear, &mut deq_slot, k_max,
                    &mut uploader, lora_ref, &mut matched_lora,
                    "lm_head", cfg.vocab_size, d, head_pack, opts.dense_exl3,
                )?;
                uploader.sync(&compute_stream)?;
                dense_vram_bytes += final_norm.len() + lm_head.vram_bytes();
                drop(deq_slot);
                drop(lora_scratch);
                // Before the digest and the cache save: both cover what this reads and writes.
                let (adapter_stats, lora_cid) = match &lora_adapter {
                    Some(adapter) => {
                        let stats = attach_adapter(
                            ctx, &compute_stream, &mut uploader, adapter, &cfg, &mut layers, &mut lm_head,
                            matched_lora, false,
                        )?;
                        (stats, adapter.content_digest())
                    }
                    None => (AdapterStats::default(), 0u64),
                };
                let raw_after_dense = st.raw_read_digest();

                if let Some(ref store) = wgt_store {
                    let cur_st_meta = st.shards_meta_digest().ok();
                    let cur_lora_meta = match &lora_adapter {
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
                        match store.begin_writer(ctx).and_then(|mut writer| {
                            save_qwen_dense_to_cache(&mut writer, &compute_stream, &layers, &final_norm, &lm_head)
                                .map_err(|e| std::io::Error::other(e.to_string()))?;
                            writer
                                .finish(raw_after_dense, lora_cid, adapter_stats.modules() as u32)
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
                (layers, final_norm, lm_head, dense_vram_bytes, lora_cid, adapter_stats)
            };
        drop(uploader);
        dense_vram_bytes += adapter_stats.runtime_vram_bytes;

        // Allocate direct cp.async EXL3 dense kernels & scratch ONLY when at least one EXL3 dense tensor is resident.
        let mut exl3_direct_count = 0usize;
        let mut max_exl3_k = 0usize;
        let mut exl3_direct_sig = 0xcbf2_9ce4_8422_2325u64;
        for layer in &layers {
            match &layer.attn {
                LayerAttn::Linear(la) => {
                    let (c1, k1) = la.in_proj_qkvz.exl3_stats();
                    let (c2, k2) = la.out_proj.exl3_stats();
                    exl3_direct_count += c1 + c2;
                    max_exl3_k = max_exl3_k.max(k1).max(k2);
                    la.in_proj_qkvz.record_exl3_signature(&mut exl3_direct_sig);
                    la.out_proj.record_exl3_signature(&mut exl3_direct_sig);
                }
                LayerAttn::Full(fa) => {
                    let (c1, k1) = fa.qkv_proj.exl3_stats();
                    let (c2, k2) = fa.o_proj.exl3_stats();
                    exl3_direct_count += c1 + c2;
                    max_exl3_k = max_exl3_k.max(k1).max(k2);
                    fa.qkv_proj.record_exl3_signature(&mut exl3_direct_sig);
                    fa.o_proj.record_exl3_signature(&mut exl3_direct_sig);
                }
            }
            match &layer.ffn {
                LayerFfn::Dense { gate_up_proj, down_proj } => {
                    let (c1, k1) = gate_up_proj.exl3_stats();
                    let (c2, k2) = down_proj.exl3_stats();
                    exl3_direct_count += c1 + c2;
                    max_exl3_k = max_exl3_k.max(k1).max(k2);
                    gate_up_proj.record_exl3_signature(&mut exl3_direct_sig);
                    down_proj.record_exl3_signature(&mut exl3_direct_sig);
                }
                LayerFfn::Moe { shared_gu_proj, shared_down_proj, .. } => {
                    let (c1, k1) = shared_gu_proj.exl3_stats();
                    let (c2, k2) = shared_down_proj.exl3_stats();
                    exl3_direct_count += c1 + c2;
                    max_exl3_k = max_exl3_k.max(k1).max(k2);
                    shared_gu_proj.record_exl3_signature(&mut exl3_direct_sig);
                    shared_down_proj.record_exl3_signature(&mut exl3_direct_sig);
                }
            }
        }
        {
            let (ch, kh) = lm_head.exl3_stats();
            exl3_direct_count += ch;
            max_exl3_k = max_exl3_k.max(kh);
            lm_head.record_exl3_signature(&mut exl3_direct_sig);
        }
        let exl3_dense = if exl3_direct_count > 0 {
            let kern = Exl3DenseKernels::load(ctx)?;
            let scratch = Exl3DenseScratch::alloc(ctx, 64, max_exl3_k)?;
            eprintln!(
                "[{}] direct cp.async EXL3 dense active ({exl3_direct_count} tensors, scratch={:.2} MiB)",
                cfg.arch().as_str(),
                scratch.vram_bytes() as f64 / (1024.0 * 1024.0),
            );
            Some((kern, scratch))
        } else {
            None
        };

        // Size prefill chunking & optional MoE pack catalog
        let (moe_catalog_info, pf_macro_batch, chunk_rows, pf_max_pairs) = if cfg.is_dense {
            let cr = opts
                .max_chunk_rows
                .clamp(VERIFY_MAX_ROWS, 256)
                .min(opts.max_ctx)
                .max(VERIFY_MAX_ROWS);
            (None, 0usize, cr, 0usize)
        } else {
            let catalog = PackCatalog::open_exl3(pack_path)?;
            let total_experts = catalog.total_experts();
            if catalog.layers != cfg.num_hidden_layers || catalog.experts_per_layer != cfg.num_experts {
                return Err(format!(
                    "pack catalog mismatch: pack={}x{} vs config={}x{}",
                    catalog.layers, catalog.experts_per_layer, cfg.num_hidden_layers, cfg.num_experts
                )
                .into());
            }
            check_expert_widths(pack_path, &catalog, &cfg)?;
            let pack_gib = catalog.file_bytes as f64 / (1u64 << 30) as f64;
            let (free_vram_pre, _) = ctx.mem_info()?;
            let fits_all_vram_est =
                (free_vram_pre as f64 / (1u64 << 30) as f64) > pack_gib + 1.5 && opts.vram_gib.is_none();

            let pf_mb = if opts.prefill_batch > 0 {
                opts.prefill_batch.clamp(256, 8192).min(opts.max_ctx)
            } else {
                0
            };
            let cr = if pf_mb > 0 {
                256usize.min(opts.max_ctx).max(VERIFY_MAX_ROWS)
            } else if opts.max_chunk_rows >= 256 {
                opts.max_chunk_rows.max(512).clamp(16, 1024).min(opts.max_ctx)
            } else {
                opts.max_chunk_rows.clamp(16, 1024).min(opts.max_ctx)
            };
            let pmp = if fits_all_vram_est {
                4096usize.max(cr * cfg.num_experts_per_tok)
            } else {
                2048usize.max(cr * cfg.num_experts_per_tok)
            };
            (Some((total_experts, pack_gib)), pf_mb, cr, pmp)
        };

        // Fail fast on mutually exclusive SoloSpec combinations before uploading a drafter to VRAM.
        if opts.solospec_dir.is_some() {
            if opts.disable_drafter {
                return Err(
                    "--solospec cannot be combined with --no-drafter (--solospec already disables external drafters)"
                        .into(),
                );
            }
            if opts.drafter_dir.is_some() {
                return Err("--solospec cannot be combined with --drafter".into());
            }
            if opts.ark_gdn_dir.is_some() {
                return Err("--solospec is not yet supported together with --ark-gdn".into());
            }
        }

        // Optional DFlash v1 (35B/397B) or DFlash2 (27B/122B) speculative drafter
        let drafter = match &opts.drafter_dir {
            Some(dr_dir) => {
                let dr = DFlashGenDrafter::load(
                    ctx,
                    &compute_stream,
                    &linear,
                    dr_dir,
                    opts.pack_drafter_q4,
                    opts.pack_drafter_q3,
                    opts.max_ctx,
                    chunk_rows.min(128),
                    opts.weight_cache_dir.as_deref(),
                    opts.weight_cache_max_gib,
                )?;
                if dr.cfg.hidden_size != cfg.hidden_size {
                    return Err(format!(
                        "drafter hidden_size={} does not match target hidden_size={}",
                        dr.cfg.hidden_size, cfg.hidden_size
                    )
                    .into());
                }
                if dr.cfg.vocab_size != cfg.vocab_size {
                    return Err(format!(
                        "drafter vocab_size={} does not match target vocab_size={}",
                        dr.cfg.vocab_size, cfg.vocab_size
                    )
                    .into());
                }
                if dr.cfg.target_layer_ids.is_empty() {
                    return Err("drafter target_layer_ids must not be empty".into());
                }
                for (i, &l) in dr.cfg.target_layer_ids.iter().enumerate() {
                    if l >= cfg.num_hidden_layers {
                        return Err(format!(
                            "drafter target_layer_id={l} out of range for target num_hidden_layers={}",
                            cfg.num_hidden_layers
                        )
                        .into());
                    }
                    if dr.cfg.target_layer_ids[..i].contains(&l) {
                        return Err(format!(
                            "drafter target_layer_ids contains duplicate layer {l}"
                        )
                        .into());
                    }
                }
                Some(dr)
            }
            None => None,
        };
        let drafter_vram_mib = drafter
            .as_ref()
            .map(|d| d.vram_bytes as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);
        let drafter_taps = drafter
            .as_ref()
            .map(|d| d.cfg.target_layer_ids.len())
            .unwrap_or(0);

        // Optional SoloSpec draft-only unmerged LoRA adapter (mutually exclusive with DFlash and Ark-GDN)
        let solospec = match opts.solospec_dir.as_deref() {
            Some(ss_dir) => {
                let ss = SoloSpecAdapter::load(
                    ctx,
                    &compute_stream,
                    &cfg,
                    &embed,
                    ckpt_dir,
                    ss_dir,
                    pfx,
                )?;
                println!(
                    "[{}] loaded SoloSpec draft LoRA ({} modules, max_rank={}, width={}, mask_id={}, {:.2} MiB BF16{}{}) from {}",
                    cfg.arch().as_str(),
                    ss.applied_modules,
                    ss.max_rank,
                    ss.width,
                    ss.mask_token_id,
                    ss.vram_bytes as f64 / (1024.0 * 1024.0),
                    if let Some(ref lt) = ss.litetree {
                        format!(
                            ", {} head {:.2} MiB",
                            lt.label(),
                            lt.vram_bytes() as f64 / (1024.0 * 1024.0)
                        )
                    } else {
                        String::new()
                    },
                    if ss.checkpoint_onepass {
                        ", one-pass"
                    } else {
                        ""
                    },
                    ss_dir.display(),
                );
                Some(ss)
            }
            None => None,
        };
        let drafter_vram_mib = drafter_vram_mib
            + solospec
                .as_ref()
                .map(|s| s.vram_bytes as f64 / (1024.0 * 1024.0))
                .unwrap_or(0.0);
        let verify_max_rows = solospec
            .as_ref()
            .map_or(VERIFY_MAX_ROWS, |s| s.width.max(VERIFY_MAX_ROWS));
        // `DenseWeight::forward` splits larger row counts, so this only has to cover the usual ones.
        let lora_mid = if adapter_stats.runtime > 0 {
            let rows = chunk_rows.max(verify_max_rows).max(MAX_SHARED_PREFIX_BATCH);
            Some(ctx.alloc_device(rows * adapter_stats.max_runtime_rank * 4)?)
        } else {
            None
        };
        let solospec_max_rank = solospec.as_ref().map_or(0, |s| s.max_rank);
        let solospec_max_out_dim = solospec.as_ref().map_or(0, |s| s.max_out_dim);
        let has_solospec = solospec.is_some();
        let has_litetree = solospec.as_ref().is_some_and(|s| s.litetree.is_some());

        // Optional Block-Exit Ark-GDN side-adapter (replaces full-attention KV caches on all `full_attention` layers)
        let ark_adapter = match opts.ark_gdn_dir.as_deref() {
            Some(dir) => {
                let ad = ArkGdnAdapter::open(dir)?;
                let full_attn_mask: Vec<bool> = cfg
                    .layer_types
                    .iter()
                    .map(|&t| t == LayerKind::FullAttention)
                    .collect();
                ad.validate_against_qwen35_model(
                    cfg.num_hidden_layers,
                    cfg.hidden_size,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rotary_dim,
                    &full_attn_mask,
                )?;
                crate::engine::validate_ark_gdn_kernel_limits(&ad.config)?;
                if drafter.is_some()
                    && ad.config.local_window.saturating_sub(ad.config.block_span) < VERIFY_MAX_ROWS
                {
                    return Err(format!(
                        "ark_gdn local_window ({}) - block_span ({}) must be >= {} for DFlash speculative verify",
                        ad.config.local_window, ad.config.block_span, VERIFY_MAX_ROWS
                    )
                    .into());
                }
                Some(ad)
            }
            None => None,
        };
        let ark_ops = if ark_adapter.is_some() {
            Some(ArkGdnOps::load(ctx)?)
        } else {
            None
        };
        let ark_params = ark_adapter.as_ref().map(|ad| {
            let ac = &ad.config;
            ArkGdnParams {
                hidden_size: cfg.hidden_size,
                nh_q: cfg.num_attention_heads,
                nh_kv: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                sink_tokens: ac.sink_tokens,
                local_window: ac.local_window,
                block_span: ac.block_span,
                kv_block_size: ac.kv_block_size,
                r_q: ac.gdn_q_lora_rank,
                r_k: ac.gdn_k_lora_rank,
                r_v: ac.gdn_v_lora_rank,
                rope_theta: cfg.rope_theta,
                rope_linear_factor: ac.rope_linear_factor,
                rms_norm_eps: cfg.rms_norm_eps,
                attn_scale: ac
                    .attn_scale
                    .unwrap_or_else(|| 1.0f32 / (cfg.head_dim as f32).sqrt()),
                qk_norm: true,
                add_one_norm: true,
                router_sem_zscore: ac.router_sem_zscore,
                router_sem_scale: ac.router_sem_scale,
                router_hnov_scale: ac.router_hnov_scale,
                rotary_dim: ac.effective_rotary_dim(),
                attn_output_gate: ac.attn_output_gate,
                mrope_h: cfg.mrope_section[1].max(0) as usize,
                mrope_w: cfg.mrope_section[2].max(0) as usize,
                min_evict_pos: opts.ark_gdn_min_evict_pos,
                router_mlp_rank: ac.router_mlp_rank,
                router_prior_count: ac.router_prior_count,
                router_block_carry: ac.router_block_carry,
                allow_neg_eigval: ac.allow_neg_eigval,
            }
        });
        let mut ark_weights: Vec<Option<ArkGdnLayerWeights>> = Vec::new();
        let mut ark_adapted_full_mask: Vec<bool> = Vec::new();
        let mut ark_keep_reader_layers: Vec<usize> = Vec::new();
        if let Some(ad) = ark_adapter.as_ref() {
            for (l, kind) in cfg.layer_types.iter().enumerate() {
                if *kind == LayerKind::FullAttention {
                    if ad.config.is_layer_adapted(l) {
                        let lt = ad.read_layer(l)?;
                        let w = ArkGdnLayerWeights::upload_v5(
                            ctx,
                            &compute_stream,
                            &lt.q_rec_lora_a_bf16,
                            &lt.q_rec_lora_b_t_bf16,
                            &lt.k_rec_lora_a_bf16,
                            &lt.k_rec_lora_b_t_bf16,
                            &lt.v_rec_lora_a_bf16,
                            &lt.v_rec_lora_b_t_bf16,
                            lt.q_norm_rec_bf16.as_deref(),
                            lt.k_norm_rec_bf16.as_deref(),
                            &lt.a_proj_bf16,
                            &lt.a_log_f32,
                            &lt.dt_bias_f32,
                            &lt.b_proj_bf16,
                            &lt.b_proj_bias_f32,
                            &lt.gdn_scale_f32,
                            &lt.router_proj_bf16,
                            &lt.router_proj_bias_f32,
                            &lt.router_stat_weights_f32,
                            &lt.router_threshold_f32,
                            &lt.mass_proj_bf16,
                            &lt.mass_proj_bias_f32,
                            &lt.raw_mass_scale_f32,
                            lt.router_mlp_a_bf16.as_deref(),
                            lt.router_mlp_b_bf16.as_deref(),
                            lt.router_blk_prior_mean_f32.as_deref(),
                            lt.router_blk_prior_std_f32.as_deref(),
                        )?;
                        dense_vram_bytes += w.vram_bytes();
                        ark_weights.push(Some(w));
                        ark_adapted_full_mask.push(true);
                    } else {
                        ark_weights.push(None);
                        ark_adapted_full_mask.push(false);
                        ark_keep_reader_layers.push(l);
                    }
                }
            }
        }
        let ark_initial_blocks =
            if let (Some(ad), Some(ap)) = (ark_adapter.as_ref(), ark_params.as_ref()) {
                let scale = opts.ark_gdn_threshold_scale.clamp(0.5, 2.0);
                let est_frac = ((ad.config.target_global_kv_budget / scale) * 1.5).clamp(0.20, 0.40);
                let min_keep = ap.min_evict_pos.min(opts.max_ctx);
                let est_toks = (((opts.max_ctx as f32) * est_frac).ceil() as usize).max(min_keep);
                let max_blocks_per_head = (opts.max_ctx + ap.kv_block_size - 1) / ap.kv_block_size;
                let blocks_per_head = ((est_toks + ap.kv_block_size - 1) / ap.kv_block_size)
                    .min(max_blocks_per_head);
                (blocks_per_head * ap.nh_kv).max(ap.nh_kv * 4)
            } else {
                0
            };
        if let Some(ap) = ark_params.as_ref() {
            let adapted_cnt = ark_weights.iter().flatten().count();
            let total_full = ark_weights.len();
            let ark_w_mib: f64 = ark_weights
                .iter()
                .flatten()
                .map(|w| w.vram_bytes() as f64)
                .sum::<f64>()
                / (1024.0 * 1024.0);
            let readers_tag = if ark_keep_reader_layers.is_empty() {
                String::new()
            } else {
                format!(", kept_readers={ark_keep_reader_layers:?}")
            };
            println!(
                "[{}] Block-Exit Ark-GDN active on {adapted_cnt}/{total_full} full-attn layers{readers_tag} (adapter {ark_w_mib:.1} MiB, S={} W={} span={} bs={}, thr_scale={:.2}, min_evict={}, sem={}/hnov={:.2}, init_pool={} blks/layer)",
                cfg.arch().as_str(),
                ap.sink_tokens,
                ap.local_window,
                ap.block_span,
                ap.kv_block_size,
                opts.ark_gdn_threshold_scale,
                ap.min_evict_pos,
                if ap.router_sem_zscore { "zscore" } else { "tanh" },
                ap.router_hnov_scale,
                ark_initial_blocks,
            );
        }

        // Allocate sequence state & scratch BEFORE measuring remaining free VRAM for TieredExpertPool
        let mut state = Qwen35MoeState::alloc(
            ctx,
            &compute_stream,
            &cfg,
            opts.max_ctx,
            chunk_rows,
            pf_macro_batch,
            pf_max_pairs,
            drafter_taps,
            opts.tiered_kv,
            opts.prefix_cache_slots,
            ark_params.as_ref(),
            &ark_adapted_full_mask,
            ark_initial_blocks,
            verify_max_rows,
            solospec_max_rank,
            solospec_max_out_dim,
            has_solospec,
            has_litetree,
        )?;

        let mut initial_pack_meta: Option<std::io::Result<std::fs::Metadata>> = None;
        let dense_cid: u64;
        let shards_meta_cid: std::io::Result<u64>;
        let (moe, all_experts_in_vram, all_experts_in_vram_plus_ram, load_summary) =
            if let Some((total_experts, pack_gib)) = moe_catalog_info {
                let (free_vram, _tot_vram) = ctx.mem_info()?;
                let scale_bytes_per_exp = (3 * d + 3 * cfg.moe_intermediate_size) * 2;
                let max_scale_vram = total_experts * scale_bytes_per_exp;
                let base_headroom = (0.35 * (1u64 << 30) as f64) as usize + max_scale_vram.min(256 << 20);
                let fits_all_vram_base =
                    free_vram.saturating_sub(base_headroom) as f64 / (1u64 << 30) as f64 >= pack_gib + 0.12
                        && opts.vram_gib.is_none();
                // Reserve a small dynamic growth margin for Ark-GDN paged pools when experts saturate VRAM.
                let ark_growth_headroom = if ark_params.is_some() && !fits_all_vram_base {
                    256usize << 20
                } else {
                    0
                };
                let headroom = base_headroom + ark_growth_headroom;
                let avail_vram_gib = free_vram.saturating_sub(headroom) as f64 / (1u64 << 30) as f64;
                let vram_gib = match opts.vram_gib {
                    Some(v) => v.min(avail_vram_gib.max(0.5)),
                    None => avail_vram_gib.min(pack_gib + 0.15).max(0.5),
                };
                let fits_all_vram = avail_vram_gib >= pack_gib + 0.12 && opts.vram_gib.is_none();
                // If 100% of experts fit in VRAM, keep pinned RAM bounce buffer tiny (0.5 GiB instead of 10+ GiB!)
                let ram_gib = if fits_all_vram { opts.ram_gib.min(0.6) } else { opts.ram_gib };

                let inter = cfg.moe_intermediate_size;
                let mut pool = TieredExpertPool::open_exl3(
                    ctx, pack_path, vram_gib, ram_gib, opts.ram_policy, opts.sqpoll, d, inter,
                )?;
                pool.set_duplex_swap(pool.duplex_swap() && env_on("M3TIS_Q35_DUPLEX_SWAP"))?;
                pool.catalog.require_exl3()?;
                crate::engine::validate_pack_live_experts(
                    &pool.catalog,
                    cfg.num_experts_per_tok,
                    "Qwen3.5",
                )?;
                let live_experts = pool.catalog.live_experts();
                initial_pack_meta = Some(fs::metadata(format!("/proc/self/fd/{}", pool.pack_fd())));
                let vram_slots = pool.vram_slots();
                let mut scales = Exl3ScaleBank::alloc(ctx, total_experts, vram_slots, d, inter)?;
                let sparse = pool.is_ragged() || pool.catalog.has_pruned();
                for l in 0..cfg.num_hidden_layers {
                    for e in 0..cfg.num_experts {
                        let key = l * cfg.num_experts + e;
                        match pool.inter(key).filter(|_| sparse) {
                            Some(inter_e) => scales.load_expert_ragged(&st, pfx, l, e, key, inter_e)?,
                            None => scales.load_expert_from_safetensors(&st, pfx, l, e, key)?,
                        }
                    }
                }
                if pool.is_ragged() {
                    let widths: Vec<_> = (0..total_experts).filter_map(|key| pool.inter(key)).collect();
                    eprintln!("[qwen3_5_moe] ragged EXL3 pack: {}", describe_expert_widths(&widths, inter));
                }
                dense_cid = st.content_digest();
                shards_meta_cid = st.shards_meta_digest();
                drop(st);

                let (exl3_ptr_tables, _uniform_k2) = pool.build_exl3_slot_tables(ctx, &compute_stream, 6)?;
                compute_stream.synchronize()?;

                let (_vram_hot_slots_pre, _vram_cold_slots_pre) = pool.vram_hot_cold_slots();
                let (ram_hot_slots_pre, ram_cold_slots_pre) = pool.ram_hot_cold_slots();
                let ram_slots_total = ram_hot_slots_pre + ram_cold_slots_pre;
                // With a slot size per width, every width needs enough slots of its own.
                let fits_vram_plus_ram = if pool.is_ragged() {
                    pool.fits_exclusive_vram_plus_ram()
                } else {
                    vram_slots + ram_slots_total >= live_experts
                };
                let do_prewarm_vram = opts.prewarm_vram || vram_slots >= live_experts || fits_vram_plus_ram;
                let do_prewarm_ram = (opts.prewarm_ram || fits_vram_plus_ram) && vram_slots < live_experts;
                let (prewarm_loaded, prewarm_ram_loaded, prewarm_secs) = if do_prewarm_vram {
                    pool.prewarm_vram(&compute_stream, &mut scales, true, do_prewarm_ram)?
                } else {
                    (0, 0, 0.0)
                };

                let all_vram = vram_slots >= live_experts && prewarm_loaded == live_experts;
                let all_vram_ram = !all_vram && (prewarm_loaded + prewarm_ram_loaded == live_experts);

                let (vram_hot_slots, vram_cold_slots) = pool.vram_hot_cold_slots();
                let (ram_hot_slots, ram_cold_slots) = pool.ram_hot_cold_slots();
                let summary = LoadSummary {
                    load_secs: t0.elapsed().as_secs_f64(),
                    dense_vram_mib: dense_vram_bytes as f64 / (1024.0 * 1024.0),
                    drafter_vram_mib,
                    state_vram_mib: state.state_vram_bytes as f64 / (1024.0 * 1024.0),
                    expert_vram_mib: pool.expert_vram_bytes() as f64 / (1024.0 * 1024.0),
                    vram_slots,
                    vram_hot_slots,
                    vram_cold_slots,
                    ram_slots: ram_hot_slots + ram_cold_slots,
                    ram_hot_slots,
                    ram_cold_slots,
                    direct_io: pool.is_direct(),
                    fixed_io: pool.is_registered_bufs(),
                    prewarm_loaded,
                    prewarm_ram_loaded,
                    prewarm_secs,
                };
                (
                    Some(MoeRuntime {
                        pool,
                        scales,
                        exl3_ptr_tables,
                    }),
                    all_vram,
                    all_vram_ram,
                    summary,
                )
            } else {
                dense_cid = st.content_digest();
                shards_meta_cid = st.shards_meta_digest();
                drop(st);
                let summary = LoadSummary {
                    load_secs: t0.elapsed().as_secs_f64(),
                    dense_vram_mib: dense_vram_bytes as f64 / (1024.0 * 1024.0),
                    drafter_vram_mib,
                    state_vram_mib: state.state_vram_bytes as f64 / (1024.0 * 1024.0),
                    expert_vram_mib: 0.0,
                    vram_slots: 0,
                    vram_hot_slots: 0,
                    vram_cold_slots: 0,
                    ram_slots: 0,
                    ram_hot_slots: 0,
                    ram_cold_slots: 0,
                    direct_io: false,
                    fixed_io: false,
                    prewarm_loaded: 0,
                    prewarm_ram_loaded: 0,
                    prewarm_secs: 0.0,
                };
                (None, true, false, summary)
            };

        state.drafter_ctx_cap = if ark_params.is_some() {
            0
        } else {
            drafter.as_ref().map_or(0, DFlashGenDrafter::max_ring_cap)
        };

        if ark_params.is_none() {
            if let (Some(pdir), Some(max_bytes)) = (
                opts.prefix_cache_dir.as_ref(),
                max_bytes_from_gib(opts.prefix_cache_max_gib),
            ) {
            let fp_res: std::io::Result<u64> = (|| {
                let smeta_cid = shards_meta_cid?;
                let (pack_bytes, pack_exps, pack_cid) = if let Some(ref m) = moe {
                    let init_meta = initial_pack_meta
                        .as_ref()
                        .ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::Other,
                                "missing initial pack metadata",
                            )
                        })?
                        .as_ref()
                        .map_err(|e| {
                            std::io::Error::new(
                                e.kind(),
                                format!("failed to stat opened pack fd: {e}"),
                            )
                        })?;
                    let cid = digest_pack_identity(
                        pack_path,
                        m.pool.pack_fd(),
                        init_meta,
                        &m.pool.catalog,
                    )?;
                    (m.pool.catalog.file_bytes, m.pool.catalog.total_experts(), cid)
                } else {
                    (0u64, 0usize, 0u64)
                };
                let (dr_mode, dr_cid, dr_cfg_cid, dr_cap) = if let Some(ref dr) = drafter {
                    (
                        dr.pack_mode,
                        dr.content_digest,
                        dr.cfg.config_digest,
                        dr.max_ring_cap(),
                    )
                } else {
                    (0u8, 0u64, 0u64, 0usize)
                };
                let kv_tag = if let Some(kv0) = state.first_kv() {
                    if kv0.is_tiered() {
                        format!(
                            "1:{}:{}:{}:{}:{}",
                            kv0.cfg.cold_fmt.as_str(),
                            kv0.cfg.n_sink,
                            kv0.cfg.hot_window,
                            kv0.cfg.flush_block,
                            kv0.hot_cap,
                        )
                    } else {
                        "0".to_owned()
                    }
                } else {
                    "none".to_owned()
                };
                let wp: u8 = match weight_pack {
                    WeightPack::Bf16 => 0,
                    WeightPack::Q4 => 1,
                    WeightPack::Q3 => 2,
                };
                let hp: u8 = match head_pack {
                    WeightPack::Bf16 => 0,
                    WeightPack::Q4 => 1,
                    WeightPack::Q3 => 2,
                };
                let vis_tag = vision_spec
                    .as_ref()
                    .map_or_else(|| "none".to_owned(), VisionSpec::fingerprint_tag);
                let dexl3_suffix = if exl3_direct_count > 0 {
                    format!(":dexl3={exl3_direct_count}:{exl3_direct_sig:016x}")
                } else {
                    String::new()
                };
                // Merged LoRA and full-override content are covered by `lora_cid`. Side-branch rounds differently from merge.
                let lora_suffix = if adapter_stats.runtime + adapter_stats.full > 0 {
                    format!(":rtlora={}:full={}", adapter_stats.runtime, adapter_stats.full)
                } else {
                    String::new()
                };
                let pruned_hash = moe
                    .as_ref()
                    .map_or(0u64, |m| m.pool.catalog.pruned_mask_hash());
                let mut moe_route_suffix = if !cfg.is_dense
                    && (cfg.num_experts_per_tok != cfg.k_train || moe_norm_k != 0)
                {
                    format!(":topk={}:nk={}", cfg.num_experts_per_tok, moe_norm_k)
                } else {
                    String::new()
                };
                if pruned_hash != 0 {
                    moe_route_suffix.push_str(&format!(":reap={pruned_hash:016x}"));
                }
                // Full-width packs keep the fingerprint of their existing stores.
                if let Some(m) = moe.as_ref().filter(|m| m.pool.is_ragged()) {
                    let widths = m.pool.catalog.expert_widths_hash(cfg.hidden_size, cfg.moe_intermediate_size)?;
                    moe_route_suffix.push_str(&format!(":widths={widths:016x}"));
                }
                let fp_str = format!(
                    "qwen35v3:dense={}:l={}:d={}:v={}:e={}:hq={}:hkv={}:lkh={}:lvh={}:pack={}:{}:{:016x}:cfg={:016x}:w={:016x}:sm={:016x}:wp={}:hp={}{}{}:lora={}:{:016x}{}:drm={}:dr={:016x}:drcfg={:016x}:drcap={}:kv={}:vis={}",
                    cfg.is_dense as u8,
                    cfg.num_hidden_layers,
                    cfg.hidden_size,
                    cfg.vocab_size,
                    cfg.num_experts,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.linear_num_key_heads,
                    cfg.linear_num_value_heads,
                    pack_bytes,
                    pack_exps,
                    pack_cid,
                    cfg.config_digest,
                    dense_cid,
                    smeta_cid,
                    wp,
                    hp,
                    dexl3_suffix,
                    moe_route_suffix,
                    adapter_stats.modules(),
                    lora_cid,
                    lora_suffix,
                    dr_mode,
                    dr_cid,
                    dr_cfg_cid,
                    dr_cap,
                    kv_tag,
                    vis_tag,
                );
                Ok(fnv1a_u64(fp_str.as_bytes()))
            })();
            match fp_res {
                Ok(fp) => {
                    match DiskPrefixStore::open(pdir.clone(), DiskEngineKind::Qwen35, fp, max_bytes) {
                        Ok(store) => {
                            eprintln!(
                                "[prefix-disk] opened {} ({} cached prefixes, {:.2} MiB / {:.1} GiB cap)",
                                pdir.display(),
                                store.len(),
                                store.total_bytes() as f64 / (1024.0 * 1024.0),
                                opts.prefix_cache_max_gib
                            );
                            state.prefix_disk = Some(store);
                        }
                        Err(e) => {
                            eprintln!("[prefix-disk] warning: could not open {}: {e}", pdir.display());
                        }
                    }
                }
                Err(e) => {
                    eprintln!(
                        "[prefix-disk] warning: could not fingerprint Qwen checkpoint ({e}); disabling disk prefix cache"
                    );
                }
            }
            }
        } else if opts.prefix_cache_dir.is_some() {
            eprintln!("[prefix-disk] disabled while Block-Exit Ark-GDN side-adapter is active");
        }

        let prof_enabled = std::env::var_os("M3TIS_PROF").is_some();
        let graphs_enabled =
            (cfg.is_dense || all_experts_in_vram) && !prof_enabled && std::env::var_os("M3TIS_NO_GRAPH").is_none();
        // On dense Qwen3.8-27B + DFlash2, pure DFlash2 reaches 92% acceptance (7.40 tok/rd) on code-edit
        // whereas blind 6-gram copy overrides DFlash2 across edit boundaries (75% acc, -12% tok/s).
        let use_ngram_copy = if crate::ngram_index::ngram_disabled_from_env() {
            false
        } else if cfg.is_dense {
            std::env::var_os("M3TIS_NGRAM_COPY").is_some()
        } else {
            std::env::var_os("M3TIS_NO_NGRAM_COPY").is_none()
        };
        let d_live_mask = if let Some(ref mr) = moe {
            if mr.pool.catalog.has_pruned() {
                let mask = mr.pool.catalog.live_mask_u8();
                let buf = ctx.alloc_device(mask.len())?;
                unsafe {
                    compute_stream.htod_async(buf.ptr(), mask.as_ptr(), mask.len())?;
                }
                compute_stream.synchronize()?;
                Some(buf)
            } else {
                None
            }
        } else {
            None
        };
        let cpu_mul1 = if all_experts_in_vram_plus_ram && !all_experts_in_vram {
            CpuMul1Route::new(ctx, &cfg, |name| std::env::var(name).ok())?
        } else {
            None
        };
        Ok((
            Self {
                ctx: Arc::clone(ctx),
                ckpt_dir: ckpt_dir.to_path_buf(),
                vision_spec,
                cfg,
                embed,
                layers,
                final_norm,
                lm_head,
                moe,
                d_live_mask,
                reap_profile: None,
                all_experts_in_vram,
                all_experts_in_vram_plus_ram,
                drafter,
                solospec,
                linear,
                exl3_dense,
                lora_mid,
                exl3,
                slot_combine: env_on("M3TIS_Q35_SLOT_COMBINE"),
                copies_first: env_on("M3TIS_Q35_COPIES_FIRST"),
                cpu_mul1,
                ops,
                tkv,
                remap,
                dice,
                ark_ops,
                ark_params,
                ark_weights,
                ark_keep_reader_layers,
                ark_threshold_scale: opts.ark_gdn_threshold_scale,
                moe_norm_k,
                moe_norm_cal,
                compute_stream,
                graphs_enabled,
                use_ngram_copy,
                ngram_index: crate::ngram_index::FlatNgramIndex::new(),
                prof_enabled,
                prof: Qwen35Prof::default(),
                lora_applied: adapter_stats.modules(),
                load_summary,
            },
            state,
        ))
    }

    #[inline]
    pub fn is_ark_gdn(&self) -> bool {
        self.ark_params.is_some()
    }

    #[inline]
    pub fn ark_keep_reader_layers(&self) -> &[usize] {
        &self.ark_keep_reader_layers
    }

    fn ensure_ark_pool_headroom(
        &self,
        st: &mut Qwen35MoeState,
        extra_tokens_worst_case: usize,
    ) -> Result<(), Box<dyn Error>> {
        let Some(ap) = self.ark_params else {
            return Ok(());
        };
        let bs = ap.kv_block_size;
        let extra_blocks = ((extra_tokens_worst_case + bs - 1) / bs + 1) * ap.nh_kv;
        for ark in st.ark_states.iter_mut().flatten() {
            if ark.ensure_pool_blocks(&self.ctx, &self.compute_stream, extra_blocks)? {
                // Invalidate graphs immediately on every pool reallocation so a later layer OOM
                // can never leave cached CUDA graphs referencing a freed pool buffer.
                st.decode_graphs.clear();
                st.commit_graph = None;
            }
        }
        st.ark_pool_safe_steps = extra_tokens_worst_case;
        Ok(())
    }

    /// Return `(per_adapted_layer_mean_kv_len, total_pool_bytes, total_gdn_bytes)` when Ark-GDN is active.
    pub fn ark_kv_stats(
        &self,
        st: &Qwen35MoeState,
    ) -> Result<Option<(Vec<f32>, usize, usize)>, Box<dyn Error>> {
        if !self.is_ark_gdn() {
            return Ok(None);
        }
        let mut means = Vec::with_capacity(st.ark_states.iter().flatten().count());
        let mut pool_bytes = 0usize;
        let mut gdn_bytes = 0usize;
        for ark in st.ark_states.iter().flatten() {
            let lens = ark.read_kv_lens(&self.compute_stream)?;
            let avg = lens.iter().map(|&v| v as f32).sum::<f32>() / lens.len().max(1) as f32;
            means.push(avg);
            pool_bytes += ark.global_kv_pool_bytes();
            gdn_bytes += ark.gdn_state_bytes();
        }
        Ok(Some((means, pool_bytes, gdn_bytes)))
    }

    #[inline]
    fn dense_ctx(&self) -> DenseCtx<'_> {
        DenseCtx {
            exl3: self.exl3_dense.as_ref().map(|(k, s)| (k, s)),
            lora_mid: self.lora_mid.as_ref(),
        }
    }

    fn vram_view_for(mr: &MoeRuntime, cfg: &Qwen35MoeConfig) -> Exl3ExpertsView {
        mr.view(cfg.hidden_size, cfg.moe_intermediate_size, cfg.codebook)
    }

    fn stage_view_for(mr: &MoeRuntime, cfg: &Qwen35MoeConfig) -> Exl3ExpertsView {
        Exl3ExpertsView {
            gt_ptrs: mr.pool.pf_stage_ptr_table(0),
            ut_ptrs: mr.pool.pf_stage_ptr_table(1),
            dt_ptrs: mr.pool.pf_stage_ptr_table(2),
            k2_g: mr.pool.pf_stage_k2_ptr(0),
            k2_u: mr.pool.pf_stage_k2_ptr(1),
            k2_d: mr.pool.pf_stage_k2_ptr(2),
            suh_g: mr.scales.pf_vram_ptr(0),
            suh_u: mr.scales.pf_vram_ptr(1),
            svh_g: mr.scales.pf_vram_ptr(2),
            svh_u: mr.scales.pf_vram_ptr(3),
            suh_d: mr.scales.pf_vram_ptr(4),
            svh_d: mr.scales.pf_vram_ptr(5),
            experts: PF_SCALE_SLOTS,
            dims: cfg.hidden_size,
            inter: cfg.moe_intermediate_size,
            inters: mr.pool.pf_stage_inter_ptr(),
            swiglu_limit: 0.0,
            up_limit: 0.0,
            act_mode: 1,
            codebook: cfg.codebook,
        }
    }

    /// Execute shared expert MLP + optional scalar gate for MoE layer `l` on `m` tokens (`normed_ptr[m, D]` -> `sh_out_f32`).
    fn run_layer_shared_mlp_ptr(
        &self,
        st: &Qwen35MoeState,
        l: usize,
        normed_ptr: CuDevicePtr,
        m: usize,
        skip_sh_gate: bool,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden_size;
        let sh_i = self.cfg.shared_expert_intermediate_size;
        let e_cnt = self.cfg.num_experts;
        let ms = st.moe.as_ref().expect("MoE state required for shared MLP");
        let LayerFfn::Moe {
            router_shgate_w,
            shared_gu_proj,
            shared_down_proj,
        } = &self.layers[l].ffn
        else {
            unreachable!("run_layer_shared_mlp_ptr called on dense layer");
        };
        shared_gu_proj.forward(
            &self.linear, self.dense_ctx(), &self.compute_stream, normed_ptr, d, st.sh_gu.ptr(), 2 * sh_i, m, false,
        )?;
        self.linear.swiglu_split_bf16(
            &self.compute_stream,
            st.sh_gu.ptr(),
            st.sh_act.ptr(),
            m,
            sh_i,
            0.0,
        )?;
        shared_down_proj.forward(
            &self.linear, self.dense_ctx(), &self.compute_stream, st.sh_act.ptr(), sh_i, ms.sh_out_f32.ptr(), d, m, true,
        )?;
        if !skip_sh_gate {
            self.linear.linear_bf16(
                &self.compute_stream,
                normed_ptr,
                d,
                router_shgate_w.at(e_cnt * d * 2),
                ms.sh_gate_logit.ptr(),
                1,
                m,
                1,
                d,
                true,
            )?;
        }
        Ok(())
    }

    fn run_layer_shared_mlp(
        &self,
        st: &Qwen35MoeState,
        l: usize,
        m: usize,
    ) -> Result<(), Box<dyn Error>> {
        self.run_layer_shared_mlp_ptr(st, l, st.normed.ptr(), m, false)
    }

    /// Run EXL3 flat-tile prefill for a list of `(expert_slot, pairs)` into `out_f32` (via atomicAdd),
    /// automatically splitting into sub-waves that respect `pf_sc.max_pairs` and `pf_sc.max_tiles`.
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_exps_subwaved(
        &mut self,
        view: &Exl3ExpertsView,
        pf_sc: &mut Exl3PrefillScratch,
        wave_idx: &mut usize,
        x_bf16: CuDevicePtr,
        out_f32: CuDevicePtr,
        items: &[(i32, usize, &[(i32, f32)])],
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden_size;
        let max_p = pf_sc.max_pairs;
        let max_t = pf_sc.max_tiles;
        let mut p_row: Vec<i32> = Vec::with_capacity(max_p.min(4096));
        let mut p_slot: Vec<i32> = Vec::with_capacity(max_p.min(4096));
        let mut p_key: Vec<usize> = Vec::with_capacity(max_p.min(4096));
        let mut p_wt: Vec<f32> = Vec::with_capacity(max_p.min(4096));
        let mut t_slot: Vec<i32> = Vec::with_capacity(max_t.min(512));
        let mut t_off: Vec<i32> = Vec::with_capacity(max_t.min(512));
        let mut t_cnt: Vec<i32> = Vec::with_capacity(max_t.min(512));
        let mut reap_l2: Vec<f32> = Vec::new();
        let mut reap_max: Vec<f32> = Vec::new();

        let flush = |ctx: &Arc<CudaContext>,
                     exl3: &Exl3MoeKernels,
                     stream: &Stream,
                     reap_profile: &mut Option<m3tis_format::reap::ReapProfile>,
                     pf_sc: &mut Exl3PrefillScratch,
                     wave_idx: &mut usize,
                     p_row: &mut Vec<i32>,
                     p_slot: &mut Vec<i32>,
                     p_key: &mut Vec<usize>,
                     p_wt: &mut Vec<f32>,
                     t_slot: &mut Vec<i32>,
                     t_off: &mut Vec<i32>,
                     t_cnt: &mut Vec<i32>,
                     reap_l2: &mut Vec<f32>,
                     reap_max: &mut Vec<f32>|
         -> Result<(), Box<dyn Error>> {
            if p_row.is_empty() {
                return Ok(());
            }
            if let Some(profile) = reap_profile.as_mut() {
                exl3.run_prefill_wave_reap(
                    ctx,
                    stream,
                    view,
                    pf_sc,
                    *wave_idx,
                    x_bf16,
                    d,
                    out_f32,
                    p_row,
                    p_slot,
                    p_wt,
                    t_slot,
                    t_off,
                    t_cnt,
                    reap_l2,
                    reap_max,
                )?;
                for i in 0..p_key.len() {
                    profile.observe(p_key[i], p_wt[i], reap_l2[i], reap_max[i]);
                }
            } else {
                exl3.run_prefill_wave(
                    stream,
                    view,
                    pf_sc,
                    *wave_idx,
                    x_bf16,
                    d,
                    out_f32,
                    p_row,
                    p_slot,
                    p_wt,
                    t_slot,
                    t_off,
                    t_cnt,
                )?;
            }
            *wave_idx += 1;
            p_row.clear();
            p_slot.clear();
            p_key.clear();
            p_wt.clear();
            t_slot.clear();
            t_off.clear();
            t_cnt.clear();
            Ok(())
        };

        for &(slot, key, list) in items {
            let mut pos = 0usize;
            while pos < list.len() {
                let rem_p = max_p - p_row.len();
                let rem_t = max_t - t_slot.len();
                let left = list.len() - pos;
                if rem_p == 0 || rem_t == 0 || (!p_row.is_empty() && rem_p < 16 && left >= 16) {
                    flush(
                        &self.ctx,
                        &self.exl3,
                        &self.compute_stream,
                        &mut self.reap_profile,
                        pf_sc,
                        wave_idx,
                        &mut p_row,
                        &mut p_slot,
                        &mut p_key,
                        &mut p_wt,
                        &mut t_slot,
                        &mut t_off,
                        &mut t_cnt,
                        &mut reap_l2,
                        &mut reap_max,
                    )?;
                    continue;
                }
                let max_by_tiles = rem_t.saturating_mul(16);
                let mut take = left.min(rem_p).min(max_by_tiles);
                if pos + take < list.len() && take >= 16 {
                    take = (take / 16) * 16;
                }
                if take == 0 {
                    flush(
                        &self.ctx,
                        &self.exl3,
                        &self.compute_stream,
                        &mut self.reap_profile,
                        pf_sc,
                        wave_idx,
                        &mut p_row,
                        &mut p_slot,
                        &mut p_key,
                        &mut p_wt,
                        &mut t_slot,
                        &mut t_off,
                        &mut t_cnt,
                        &mut reap_l2,
                        &mut reap_max,
                    )?;
                    continue;
                }
                let start = p_row.len();
                for &(r, w) in &list[pos..pos + take] {
                    p_row.push(r);
                    p_slot.push(slot);
                    p_key.push(key);
                    p_wt.push(w);
                }
                let mut off = 0usize;
                while off < take {
                    let c = (take - off).min(16);
                    t_slot.push(slot);
                    t_off.push((start + off) as i32);
                    t_cnt.push(c as i32);
                    off += c;
                }
                pos += take;
            }
        }
        flush(
            &self.ctx,
            &self.exl3,
            &self.compute_stream,
            &mut self.reap_profile,
            pf_sc,
            wave_idx,
            &mut p_row,
            &mut p_slot,
            &mut p_key,
            &mut p_wt,
            &mut t_slot,
            &mut t_off,
            &mut t_cnt,
            &mut reap_l2,
            &mut reap_max,
        )?;
        Ok(())
    }

    /// Shared MLP and routed experts of layer `l` when every expert is in VRAM or RAM (Fast Path B).
    /// VRAM hits run in one wave, experts promoted from RAM into VRAM in the next, and the rest
    /// stream through the stage ring, eight per wave, without evicting anything.
    ///
    /// With `copies_first` the promotions and the first two streamed waves are queued on the copy
    /// stream before any GPU work, so PCIe runs under the shared MLP and the hit wave. The compute
    /// stream waits for a copy only right before the wave that reads it. A layer whose hit wave
    /// outlasts its copies keeps the other order: there the copies are done in time anyway, and
    /// queueing them first only leaves the GPU idle. On an error the caller must drain both streams.
    ///
    /// With `cpu`, P-cores compute a share of the experts that were not promoted, from their RAM
    /// slots, while all of that runs. A last launch then sums the layer's picks.
    fn run_exclusive_waves(
        &mut self,
        st: &mut Qwen35MoeState,
        l: usize,
        m: usize,
        vram_slots: usize,
        active_keys: &[usize],
        mut cpu: Option<&mut CpuMul1Route>,
    ) -> Result<(), Box<dyn Error>> {
        const MAX_PROMOTE: usize = 12;
        const MIN_HITS: u64 = 1;
        // Uploading one expert takes as long as computing about this many at 8 rows (150 us over
        // PCIe 4.0 against 6 us, at 3.5 MB each on a 3090). Both follow the expert's size.
        const HITS_PER_COPY: usize = 24;
        let d = self.cfg.hidden_size;
        let e_cnt = self.cfg.num_experts;
        let top_k = self.cfg.num_experts_per_tok;
        let layer_base = l * e_cnt;
        let p_cnt = m * top_k;

        let mr = self.moe.as_mut().unwrap();
        let (vram_hits, ram_misses) =
            mr.pool.prepare_exclusive_demand(&self.compute_stream, active_keys, &mut mr.scales)?;
        let copies_first =
            self.copies_first && vram_hits.len() < HITS_PER_COPY * ram_misses.len();
        let mut cpu_jobs = Vec::new();
        let mut cpu_wave = None;
        let queued = if copies_first {
            // The route readback drained the last layer, so its copies are done and this is free.
            mr.pool.pf_sync_copies()?;
            let (promoted, mut streamed) =
                mr.pool.start_exclusive_promote(&ram_misses, MAX_PROMOTE, MIN_HITS, &mut mr.scales)?;
            // Promotion picked first: a hot expert the CPU ran every time would never reach VRAM.
            if let Some(cpu) = cpu.as_deref_mut() {
                let ms = st.moe.as_mut().unwrap();
                let split =
                    SplitPicks::new(&ms.h_picks.as_i32_mut()[..p_cnt], &ms.h_wts.as_f32_mut()[..p_cnt], e_cnt);
                cpu_jobs = cpu.take_share(mr, &mut streamed, &promoted, layer_base, &split, top_k)?;
                if !cpu_jobs.is_empty() {
                    // The RAM slots stay put: the next swap comes after the batch joins, at the
                    // latest when this function returns.
                    cpu_wave = Some(unsafe { cpu.submit(&cpu_jobs, &self.cfg, m) });
                }
            }
            for (buf, keys) in streamed.chunks(PF_WAVE_SLOTS).take(PF_RING_BUFS).enumerate() {
                mr.pool.pf_copy_wave(buf, keys, true, &mr.scales)?;
            }
            Some((promoted, streamed))
        } else {
            None
        };

        self.run_layer_shared_mlp(st, l, m)?;

        let mr = self.moe.as_mut().unwrap();
        let ms = st.moe.as_mut().unwrap();
        let view = Self::vram_view_for(mr, &self.cfg);
        let waves = WaveLauncher {
            exl3: &self.exl3,
            stream: &self.compute_stream,
            sc: &ms.exl3_sc,
            x: st.normed.ptr(),
            d_mapped: ms.d_mapped.ptr(),
            d_wts: ms.d_wts_tmp.ptr(),
            d_out: ms.routed_out_f32.ptr(),
            rows: m,
            slots: top_k,
        };
        let picks = &ms.h_picks.as_i32_mut()[..p_cnt];
        let mut split = SplitPicks::new(picks, &ms.h_wts.as_f32_mut()[..p_cnt], e_cnt);
        cpu_jobs.iter().flat_map(|j| j.out_slots()).for_each(|&p| split.ran[p as usize] = true);
        // The CPU's outputs come last, so then no GPU wave is the one that sums.
        let gpu_sums = cpu_wave.is_none();
        let skip_v = vram_slots as i32;
        let mut has_run = false;
        if !vram_hits.is_empty() {
            let out = WaveOut::new(self.slot_combine, ram_misses.is_empty(), has_run);
            // Promoted experts already have a slot, but their bytes may still be on the way.
            let arriving = queued.as_ref().map_or(&[][..], |(promoted, _)| promoted);
            let map = &mut ms.h_w1_mapped.as_i32_mut()[..p_cnt];
            split.fill(out, skip_v, map, &mut ms.h_w1_wts.as_f32_mut()[..p_cnt], |e| {
                let key = layer_base + e;
                if arriving.contains(&key) { None } else { mr.pool.vram_cache.peek(key) }
            });
            waves.run(&view, ms.h_w1_mapped.as_ptr(), ms.h_w1_wts.as_ptr(), vram_hits.len(), out)?;
            has_run = true;
        }

        let (promoted, streamed) = match queued {
            Some(q) => {
                mr.pool.fence_promoted(&self.compute_stream)?;
                q
            }
            None => mr.pool.finish_exclusive_promote(
                &self.compute_stream,
                &ram_misses,
                MAX_PROMOTE,
                MIN_HITS,
                &mut mr.scales,
            )?,
        };
        if !promoted.is_empty() {
            let out = WaveOut::new(self.slot_combine, gpu_sums && streamed.is_empty(), has_run);
            let map = &mut ms.h_w2_mapped.as_i32_mut()[..p_cnt];
            split.fill(out, skip_v, map, &mut ms.h_w2_wts.as_f32_mut()[..p_cnt], |e| {
                mr.pool.vram_cache.peek(layer_base + e)
            });
            waves.run(&view, ms.h_w2_mapped.as_ptr(), ms.h_w2_wts.as_ptr(), promoted.len(), out)?;
            has_run = true;
        }
        mr.pool.mark_compute_done(&self.compute_stream)?;

        let stage_view = Self::stage_view_for(mr, &self.cfg);
        let mut chunks = streamed.chunks(PF_WAVE_SLOTS).enumerate().peekable();
        while let Some((i, keys)) = chunks.next() {
            let buf = i % PF_RING_BUFS;
            if copies_first {
                mr.pool.pf_wait_wave_copy(&self.compute_stream, buf)?;
            } else {
                // Retained in the copies_first=false arm for pre-6a mid-layer sync A/B baseline parity.
                if i >= PF_RING_BUFS {
                    self.compute_stream.synchronize()?;
                }
                mr.pool.pf_stage_htod_wave(&self.compute_stream, buf, keys, true, &mr.scales)?;
            }
            let out = WaveOut::new(self.slot_combine, gpu_sums && chunks.peek().is_none(), has_run);
            let table = i * p_cnt..(i + 1) * p_cnt;
            let map = &mut ms.h_st_mapped.as_i32_mut()[table.clone()];
            split.fill(out, PF_SCALE_SLOTS as i32, map, &mut ms.h_st_wts.as_f32_mut()[table.clone()], |e| {
                let pos = keys.iter().position(|&k| k == layer_base + e)?;
                Some(buf * PF_WAVE_SLOTS + pos)
            });
            let (map, wts) = unsafe {
                (ms.h_st_mapped.as_ptr().add(table.start * 4), ms.h_st_wts.as_ptr().add(table.start * 4))
            };
            waves.run(&stage_view, map, wts, keys.len(), out)?;
            mr.pool.pf_mark_wave_compute_done(&self.compute_stream, buf)?;
            has_run = true;
            if copies_first {
                // This wave's buffer is the next free one, once the wave is done with it.
                if let Some(next) = streamed.chunks(PF_WAVE_SLOTS).nth(i + PF_RING_BUFS) {
                    mr.pool.pf_copy_wave(buf, next, true, &mr.scales)?;
                }
            }
        }
        cpu_wave.map(|wave| wave.join(&self.compute_stream)).transpose()?;
        if let Some(cpu) = cpu.filter(|_| !gpu_sums) {
            cpu.timed_bytes = Some(cpu_jobs.iter().map(|j| j.weight_bytes(d)).sum());
            cpu.upload(&self.compute_stream, ms.exl3_sc.slot_y.ptr(), d, &cpu_jobs)?;
            let (map, wts) = (&mut cpu.mapped.as_i32_mut()[..p_cnt], &mut cpu.wts.as_f32_mut()[..p_cnt]);
            split.fill(WaveOut::Combine, skip_v, map, wts, |_| None);
            waves.sum(&view, cpu.mapped.as_ptr(), cpu.wts.as_ptr())?;
            mr.pool.stats.cpu_hits += cpu_jobs.len() as u64;
        } else if !has_run {
            self.compute_stream.memset_d32_async(ms.routed_out_f32.ptr(), 0, m * d)?;
        }
        Ok(())
    }

    /// Whether a wave of `m` rows may hand RAM misses to the CPU. One row never does: serial decode
    /// misses too few experts to pay for it. Neither does a REAP trace, which records GPU outputs.
    /// Outputs of either side reach the sum through `slot_y`, and the batch starts with the copies.
    fn cpu_may_help(&self, m: usize) -> bool {
        (2..=VERIFY_MAX_ROWS).contains(&m)
            && self.cpu_mul1.is_some()
            && self.all_experts_in_vram_plus_ram
            && self.reap_profile.is_none()
            && self.slot_combine
            && self.copies_first
    }

    /// Execute shared + routed MoE for one layer `l` on `m` tokens (`normed[m, D]` -> `sh_out_f32`, `sh_gate_logit`, `routed_out_f32`).
    /// On tiered decode/verify (`!all_experts_in_vram && m <= verify_max_rows`), uses Split-Wave Resident-First Async MoE so
    /// BOTH `shared_expert` AND Wave-1 VRAM-resident experts overlap concurrently with Tier-2 PCIe HtoD / NVMe reads!
    /// On `SoloSpecPassMode::TwoPassDraft`, uses SoloSpec App A.3 Eq. (9) block-shared expert routing (and zero-miss
    /// VRAM-only routing on 3-tier offloaded MoEs) while leaving exact verification and `st.live_is_exact` untouched.
    fn run_layer_moe_block(
        &mut self,
        st: &mut Qwen35MoeState,
        l: usize,
        m: usize,
        fwd_opts: ForwardOpts,
        solospec_mode: SoloSpecPassMode,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden_size;
        let e_cnt = self.cfg.num_experts;
        let top_k = self.cfg.num_experts_per_tok;
        let layer_base = l * e_cnt;
        let (vram_slots, layer_map_ptr) = {
            let mr = self.moe.as_ref().expect("MoE runtime required");
            (mr.pool.vram_slots(), mr.pool.dev_map_ptr() + (layer_base * 4) as u64)
        };
        let router_shgate_ptr = match &self.layers[l].ffn {
            LayerFfn::Moe { router_shgate_w, .. } => router_shgate_w.ptr(),
            LayerFfn::Dense { .. } => unreachable!("run_layer_moe_block called on dense layer"),
        };
        let do_prof = self.prof_enabled && m <= st.verify_max_rows;

        // SoloSpec Lossy Draft Path (App A.3 Eq. 9 Block-Shared + optional Zero-Miss VRAM-Only MoE):
        // Never touches live verifier state (`st.live_is_exact` stays exact!) and on `vram_only` /
        // `all_experts_in_vram` runs 100% on GPU with zero CPU-GPU syncs and zero RAM/NVMe misses.
        let use_solospec_block_shared = solospec_mode.is_two_pass_draft()
            && solospec_moe_block_shared_enabled()
            && m <= st.verify_max_rows
            && e_cnt <= 512
            && top_k <= 16;
        if use_solospec_block_shared {
            let draft_k = solospec_moe_draft_experts(top_k);
            let vram_only = solospec_moe_draft_vram_only(self.all_experts_in_vram);
            let eta = solospec_moe_draft_eta();
            if vram_only || self.all_experts_in_vram {
                let t_sh = if do_prof {
                    self.compute_stream.synchronize()?;
                    Some(Instant::now())
                } else {
                    None
                };
                self.run_layer_shared_mlp_ptr(st, l, st.normed.ptr(), m, true)?;
                if let Some(t) = t_sh {
                    self.compute_stream.synchronize()?;
                    self.prof.shared_mlp_secs += t.elapsed().as_secs_f64();
                }
                let t_moe = if do_prof { Some(Instant::now()) } else { None };
                let view = Self::vram_view_for(self.moe.as_ref().unwrap(), &self.cfg);
                let ms = st.moe.as_ref().expect("MoE state required");
                self.linear.linear_bf16(
                    &self.compute_stream,
                    st.normed.ptr(),
                    d,
                    router_shgate_ptr,
                    ms.router_logits.ptr(),
                    e_cnt + 1,
                    m,
                    e_cnt + 1,
                    d,
                    true,
                )?;
                if let Some(ref d_mask) = self.d_live_mask {
                    self.ops.mask_router_logits(
                        &self.compute_stream,
                        ms.router_logits.ptr(),
                        d_mask.at(l * e_cnt),
                        m,
                        e_cnt + 1,
                        e_cnt,
                    )?;
                }
                self.ops.block_shared_route(
                    &self.compute_stream,
                    ms.router_logits.ptr(),
                    e_cnt + 1,
                    layer_map_ptr,
                    0,
                    ms.d_mapped.ptr(),
                    ms.d_wts.ptr(),
                    ms.exl3_sc.uids.ptr(),
                    ms.exl3_sc.ucount.ptr(),
                    ms.exl3_sc.members.ptr(),
                    ms.sh_gate_logit.ptr(),
                    m,
                    e_cnt,
                    top_k,
                    draft_k,
                    vram_slots,
                    vram_only && !self.all_experts_in_vram,
                    eta,
                )?;
                self.exl3.run_moe_ext_pregrouped(
                    &self.compute_stream,
                    &view,
                    &ms.exl3_sc,
                    st.normed.ptr(),
                    d,
                    InputDType::Bf16,
                    ms.d_mapped.ptr(),
                    ms.d_wts.ptr(),
                    ms.routed_out_f32.ptr(),
                    m,
                    top_k,
                    true,
                    draft_k,
                    false,
                )?;
                if let Some(t) = t_moe {
                    self.compute_stream.synchronize()?;
                    self.prof.moe_secs += t.elapsed().as_secs_f64();
                }
                return Ok(());
            }
        }

        // Fast Path A: 100% VRAM-resident small batch / decode (ZERO CPU-GPU sync!)
        if self.all_experts_in_vram && m <= st.verify_max_rows {
            let can_fuse_route = m <= 16 && e_cnt <= 512 && top_k <= 16 && m * top_k <= 256;
            let t_sh = if do_prof {
                self.compute_stream.synchronize()?;
                Some(Instant::now())
            } else {
                None
            };
            self.run_layer_shared_mlp_ptr(st, l, st.normed.ptr(), m, can_fuse_route)?;
            if let Some(t) = t_sh {
                self.compute_stream.synchronize()?;
                self.prof.shared_mlp_secs += t.elapsed().as_secs_f64();
            }
            let t_moe = if do_prof { Some(Instant::now()) } else { None };
            let view = Self::vram_view_for(self.moe.as_ref().unwrap(), &self.cfg);
            let ms = st.moe.as_ref().expect("MoE state required");
            if can_fuse_route {
                self.linear.linear_bf16(
                    &self.compute_stream,
                    st.normed.ptr(),
                    d,
                    router_shgate_ptr,
                    ms.router_logits.ptr(),
                    e_cnt + 1,
                    m,
                    e_cnt + 1,
                    d,
                    true,
                )?;
                if let Some(ref d_mask) = self.d_live_mask {
                    self.ops.mask_router_logits(
                        &self.compute_stream,
                        ms.router_logits.ptr(),
                        d_mask.at(l * e_cnt),
                        m,
                        e_cnt + 1,
                        e_cnt,
                    )?;
                }
                self.ops.route_remap_group_calibrated(
                    &self.compute_stream,
                    ms.router_logits.ptr(),
                    e_cnt + 1,
                    layer_map_ptr,
                    ms.d_mapped.ptr(),
                    ms.d_wts.ptr(),
                    ms.exl3_sc.uids.ptr(),
                    ms.exl3_sc.ucount.ptr(),
                    ms.exl3_sc.members.ptr(),
                    ms.sh_gate_logit.ptr(),
                    m,
                    e_cnt,
                    top_k,
                    vram_slots,
                    self.moe_norm_k,
                )?;
                self.exl3.run_moe_ext_pregrouped(
                    &self.compute_stream,
                    &view,
                    &ms.exl3_sc,
                    st.normed.ptr(),
                    d,
                    InputDType::Bf16,
                    ms.d_mapped.ptr(),
                    ms.d_wts.ptr(),
                    ms.routed_out_f32.ptr(),
                    m,
                    top_k,
                    true,
                    m * top_k,
                    false,
                )?;
            } else {
                self.linear.linear_bf16(
                    &self.compute_stream,
                    st.normed.ptr(),
                    d,
                    router_shgate_ptr,
                    ms.router_logits.ptr(),
                    e_cnt,
                    m,
                    e_cnt,
                    d,
                    true,
                )?;
                if let Some(ref d_mask) = self.d_live_mask {
                    self.ops.mask_router_logits(
                        &self.compute_stream,
                        ms.router_logits.ptr(),
                        d_mask.at(l * e_cnt),
                        m,
                        e_cnt,
                        e_cnt,
                    )?;
                }
                self.ops.softmax_topk_calibrated(
                    &self.compute_stream,
                    ms.router_logits.ptr(),
                    ms.d_picks.ptr(),
                    ms.d_wts.ptr(),
                    m,
                    e_cnt,
                    top_k,
                    self.moe_norm_k,
                )?;
                self.remap.remap_i32(
                    &self.compute_stream,
                    ms.d_picks.ptr(),
                    ms.d_mapped.ptr(),
                    layer_map_ptr,
                    (m * top_k) as i32,
                    e_cnt as i32,
                    e_cnt as i32,
                    vram_slots as i32,
                )?;
                self.exl3.run_moe_ext(
                    &self.compute_stream,
                    &view,
                    &ms.exl3_sc,
                    st.normed.ptr(),
                    d,
                    InputDType::Bf16,
                    ms.d_mapped.ptr(),
                    ms.d_wts.ptr(),
                    ms.routed_out_f32.ptr(),
                    m,
                    top_k,
                    true,
                    m * top_k,
                    false,
                )?;
            }
            if let Some(t) = t_moe {
                self.compute_stream.synchronize()?;
                self.prof.moe_secs += t.elapsed().as_secs_f64();
            }
            return Ok(());
        }

        // Router logits [m, E] + FP32 Softmax Top-K renormalize
        let t_moe = if do_prof {
            self.compute_stream.synchronize()?;
            Some(Instant::now())
        } else {
            None
        };
        let p_cnt = m * top_k;
        {
            let ms = st.moe.as_mut().expect("MoE state required");
            self.linear.linear_bf16(
                &self.compute_stream,
                st.normed.ptr(),
                d,
                router_shgate_ptr,
                ms.router_logits.ptr(),
                e_cnt,
                m,
                e_cnt,
                d,
                true,
            )?;
            if let Some(ref d_mask) = self.d_live_mask {
                self.ops.mask_router_logits(
                    &self.compute_stream,
                    ms.router_logits.ptr(),
                    d_mask.at(l * e_cnt),
                    m,
                    e_cnt,
                    e_cnt,
                )?;
            }
            let use_biased = !use_solospec_block_shared
                && m <= st.verify_max_rows
                && !self.all_experts_in_vram
                && (fwd_opts.residency_bias > 0.0 || fwd_opts.dyn_topk_mass > 0.0);
            if use_solospec_block_shared {
                // Non-VRAM-only block-shared draft on 3-tier offloaded MoE: limits distinct experts
                // fetched from RAM/NVMe per layer to `<= draft_k` across all `m` draft rows!
                let draft_k = solospec_moe_draft_experts(top_k);
                let eta = solospec_moe_draft_eta();
                self.ops.block_shared_route(
                    &self.compute_stream,
                    ms.router_logits.ptr(),
                    e_cnt,
                    layer_map_ptr,
                    ms.d_picks.ptr(),
                    0,
                    ms.d_wts.ptr(),
                    0,
                    0,
                    0,
                    0,
                    m,
                    e_cnt,
                    top_k,
                    draft_k,
                    vram_slots,
                    false,
                    eta,
                )?;
            } else if use_biased {
                st.live_is_exact = false;
                let biased_norm_k = if self.moe_norm_cal
                    == crate::engine::MoeTopkNormCalibration::TokenAlpha
                {
                    self.cfg.k_train
                } else {
                    0
                };
                self.ops.softmax_topk_biased_calibrated(
                    &self.compute_stream,
                    ms.router_logits.ptr(),
                    layer_map_ptr,
                    ms.d_picks.ptr(),
                    ms.d_wts.ptr(),
                    m,
                    e_cnt,
                    top_k,
                    fwd_opts.residency_bias,
                    fwd_opts.residency_strict_k.min(top_k),
                    fwd_opts.dyn_topk_mass,
                    fwd_opts.dyn_topk_min_k.min(top_k),
                    biased_norm_k,
                )?;
            } else {
                self.ops.softmax_topk_calibrated(
                    &self.compute_stream,
                    ms.router_logits.ptr(),
                    ms.d_picks.ptr(),
                    ms.d_wts.ptr(),
                    m,
                    e_cnt,
                    top_k,
                    self.moe_norm_k,
                )?;
            }

            unsafe {
                self.compute_stream
                    .dtoh_async(ms.h_picks.as_mut_ptr(), ms.d_picks.ptr(), p_cnt * 4)?;
                self.compute_stream
                    .dtoh_async(ms.h_wts.as_mut_ptr(), ms.d_wts.ptr(), p_cnt * 4)?;
                if self.cpu_may_help(m)
                    && let Some(cpu) = &mut self.cpu_mul1
                    && cpu.guard.share() > 0.0
                {
                    self.compute_stream.dtoh_async(cpu.x.as_mut_ptr(), st.normed.ptr(), m * d * 2)?;
                }
            }
        }
        self.compute_stream.synchronize()?;

        // Small-row split-wave paths lease the full distinct expert union in VRAM/RAM caches.
        // If a small prefill/verify chunk routes more distinct experts than any cache partition
        // holds, fall straight through to the unbounded flat-tile streaming prefill path below.
        let mut small_active_keys: Vec<usize> = Vec::new();
        let fits_small_cache = if m <= st.verify_max_rows {
            let cache_safe_cap = small_wave_cap(&self.moe.as_ref().unwrap().pool);
            let ms = st.moe.as_mut().unwrap();
            let picks = &ms.h_picks.as_i32_mut()[..p_cnt];
            small_active_keys.reserve(p_cnt);
            for &pe in picks {
                if pe >= 0 && (pe as usize) < e_cnt {
                    let key = layer_base + pe as usize;
                    if !small_active_keys.contains(&key) {
                        small_active_keys.push(key);
                    }
                }
            }
            small_active_keys.len() <= cache_safe_cap
        } else {
            false
        };

        if fits_small_cache && self.all_experts_in_vram_plus_ram {
            // Fast Path B (122B Exclusive Zero-NVMe Split-Wave + Zero-Eviction Stage-Stream!):
            // 100% of experts live in `VRAM ∪ RAM` (`NVMe = 0` forever!).
            // - Hot VRAM hits run immediately alongside `shared_expert` MLP.
            // - Only genuinely repeated hot RAM experts (`hits >= 2`, up to 4/layer) promote via
            //   exclusive `DtoH(victim -> free_ram_slot) + HtoD(ram -> vram)` swap.
            // - Cold 1-hit tail experts stream straight through `pf_stage` (zero VRAM eviction & zero DtoH!).
            let mut cpu = if self.cpu_may_help(m) { self.cpu_mul1.take() } else { None };
            let res = self.run_exclusive_waves(st, l, m, vram_slots, &small_active_keys, cpu.as_mut());
            if let Some(cpu) = cpu {
                self.cpu_mul1 = Some(cpu);
            }
            if let Err(e) = res {
                // Copies may still be landing in promoted or stage slots, and reading host tables.
                let drained = self.compute_stream.synchronize();
                self.moe.as_mut().unwrap().pool.drain_copies()?;
                drained?;
                return Err(e);
            }
            if let Some(t) = t_moe {
                self.compute_stream.synchronize()?;
                self.prof.moe_secs += t.elapsed().as_secs_f64();
            }
            return Ok(());
        }

        if fits_small_cache {
            // Tiered Split-Wave Resident-First Async MoE (122B / 397B, 100% bit-exact!):
            // Overlaps shared_expert MLP + Wave-1 VRAM-resident EXL3 compute with PCIe HtoD / NVMe reads!
            let active_keys = small_active_keys;
            let (hit_len, miss_len) = {
                let ms = st.moe.as_mut().unwrap();
                let mr = self.moe.as_mut().unwrap();
                mr.pool.prepare_split_demand(
                    &self.compute_stream,
                    &active_keys,
                    &[],
                    false,
                    true,
                    &mut mr.scales,
                    &mut ms.skipped_cold,
                )?
            };

            // Launch shared_expert MLP immediately on compute_stream (overlaps with PCIe HtoD!)
            self.run_layer_shared_mlp(st, l, m)?;

            let mr = self.moe.as_mut().unwrap();
            let ms = st.moe.as_mut().unwrap();
            let view = Self::vram_view_for(mr, &self.cfg);
            if hit_len > 0 && miss_len > 0 {
                let skip_v = vram_slots as i32;
                let waves = WaveLauncher {
                    exl3: &self.exl3,
                    stream: &self.compute_stream,
                    sc: &ms.exl3_sc,
                    x: st.normed.ptr(),
                    d_mapped: ms.d_mapped.ptr(),
                    d_wts: ms.d_wts_tmp.ptr(),
                    d_out: ms.routed_out_f32.ptr(),
                    rows: m,
                    slots: top_k,
                };
                let picks = &ms.h_picks.as_i32_mut()[..p_cnt];
                let mut split = SplitPicks::new(picks, &ms.h_wts.as_f32_mut()[..p_cnt], e_cnt);
                // Wave 1: Resident VRAM experts run IMMEDIATELY alongside PCIe HtoD!
                let out = WaveOut::new(self.slot_combine, false, false);
                let map = &mut ms.h_w1_mapped.as_i32_mut()[..p_cnt];
                split.fill(out, skip_v, map, &mut ms.h_w1_wts.as_f32_mut()[..p_cnt], |e| {
                    mr.pool.vram_cache.peek(layer_base + e)
                });
                waves.run(&view, ms.h_w1_mapped.as_ptr(), ms.h_w1_wts.as_ptr(), hit_len, out)?;
                // Stream missing Tier-2 RAM / NVMe experts on copy_stream CONCURRENTLY with shared_mlp + Wave 1!
                mr.pool.finish_split_demand(&self.compute_stream, &mut mr.scales)?;
                // Wave 2: the newly arrived experts, then the layer's sum into routed_out_f32.
                let out = WaveOut::new(self.slot_combine, true, true);
                let map = &mut ms.h_w2_mapped.as_i32_mut()[..p_cnt];
                split.fill(out, skip_v, map, &mut ms.h_w2_wts.as_f32_mut()[..p_cnt], |e| {
                    mr.pool.vram_cache.peek(layer_base + e)
                });
                waves.run(&view, ms.h_w2_mapped.as_ptr(), ms.h_w2_wts.as_ptr(), miss_len, out)?;
            } else {
                if miss_len > 0 {
                    // Shared MLP runs on compute_stream concurrently while misses stream in!
                    mr.pool.finish_split_demand(&self.compute_stream, &mut mr.scales)?;
                }
                self.remap.remap_i32(
                    &self.compute_stream,
                    ms.d_picks.ptr(),
                    ms.d_mapped.ptr(),
                    layer_map_ptr,
                    p_cnt as i32,
                    e_cnt as i32,
                    e_cnt as i32,
                    vram_slots as i32,
                )?;
                self.exl3.run_moe_ext(
                    &self.compute_stream,
                    &view,
                    &ms.exl3_sc,
                    st.normed.ptr(),
                    d,
                    InputDType::Bf16,
                    ms.d_mapped.ptr(),
                    ms.d_wts.ptr(),
                    ms.routed_out_f32.ptr(),
                    m,
                    top_k,
                    true,
                    active_keys.len().max(1),
                    false,
                )?;
            }
            mr.pool.mark_compute_done(&self.compute_stream)?;
            if let Some(t) = t_moe {
                self.compute_stream.synchronize()?;
                self.prof.moe_secs += t.elapsed().as_secs_f64();
            }
            return Ok(());
        }

        // Prefill path (m > 16): run shared expert MLP then Expert-Major Flat-Tile Streaming Prefill
        self.run_layer_shared_mlp(st, l, m)?;

        let mr = self.moe.as_mut().unwrap();
        let ms = st.moe.as_mut().unwrap();

        // Expert-Major Flat-Tile Streaming Prefill Path (m > 16):
        // Zero Tier-1 VRAM eviction and full M=16 Ampere Tensor Core utilization!
        let picks = &ms.h_picks.as_i32_mut()[..p_cnt];
        let wts = &ms.h_wts.as_f32_mut()[..p_cnt];
        let mut by_exp: HashMap<usize, Vec<(i32, f32)>> = HashMap::new();
        for r in 0..m {
            for k in 0..top_k {
                let pe = picks[r * top_k + k];
                let w = wts[r * top_k + k];
                if pe >= 0 && (pe as usize) < e_cnt && w != 0.0 {
                    by_exp.entry(layer_base + pe as usize).or_default().push((r as i32, w));
                }
            }
        }
        self.compute_stream
            .memset_d32_async(ms.routed_out_f32.ptr(), 0, m * d)?;

        let mut vram_exps: Vec<(usize, usize)> = Vec::new();
        let mut miss_exps: Vec<usize> = Vec::new();
        for (&key, list) in &by_exp {
            if key < mr.pool.zipf_hits.len() {
                mr.pool.zipf_hits[key] += list.len() as u64;
            }
            if let Some(vslot) = mr.pool.vram_cache.peek(key) {
                vram_exps.push((key, vslot));
            } else {
                miss_exps.push(key);
            }
        }
        // The map's order is random. Sorted, every run launches the same waves, but not to the last bit
        // the same sums: the GPU still adds the experts of a row atomically, in whatever order they finish.
        vram_exps.sort_unstable();
        miss_exps.sort_unstable();

        // Wave 0: All VRAM-resident experts in one flat-tile Tensor Core launch
        let mut wave_idx = 0usize;
        if !vram_exps.is_empty() {
            let mut p_row = Vec::new();
            let mut p_slot = Vec::new();
            let mut p_wt = Vec::new();
            let mut t_slot = Vec::new();
            let mut t_off = Vec::new();
            let mut t_cnt = Vec::new();
            let mut vram_keys = Vec::with_capacity(vram_exps.len());
            for &(key, vslot) in &vram_exps {
                vram_keys.push((key, vslot));
                let list = &by_exp[&key];
                let start = p_row.len();
                for &(r, w) in list {
                    p_row.push(r);
                    p_slot.push(vslot as i32);
                    p_wt.push(w);
                }
                let mut off = 0usize;
                while off < list.len() {
                    let c = (list.len() - off).min(16);
                    t_slot.push(vslot as i32);
                    t_off.push((start + off) as i32);
                    t_cnt.push(c as i32);
                    off += c;
                }
            }
            if !self.all_experts_in_vram {
                mr.pool
                    .pf_sync_vram_scales(&self.compute_stream, &vram_keys, &mut mr.scales)?;
            }
            mr.pool.record_pf_vram_hits(vram_exps.len());
            let vram_view = Self::vram_view_for(mr, &self.cfg);
            self.exl3.run_prefill_wave(
                &self.compute_stream,
                &vram_view,
                &mut ms.pf_sc,
                wave_idx,
                st.normed.ptr(),
                d,
                ms.routed_out_f32.ptr(),
                &p_row,
                &p_slot,
                &p_wt,
                &t_slot,
                &t_off,
                &t_cnt,
            )?;
            wave_idx += 1;
        }

        // Waves 1..K: Stream Tier-2 RAM hits (zero NVMe!) then NVMe misses via double-buffered 8-slot staging ring
        if !miss_exps.is_empty() {
            let mut ram_exps: Vec<usize> = Vec::new();
            let mut disk_exps: Vec<usize> = Vec::new();
            for key in miss_exps {
                if mr.pool.ram_cache.peek(key).is_some() {
                    ram_exps.push(key);
                } else {
                    disk_exps.push(key);
                }
            }
            mr.pool.pf_begin(&self.compute_stream)?;
            let stage_view = Self::stage_view_for(mr, &self.cfg);
            let mut stage_idx = 0usize;
            for (from_ram, group) in [(true, &ram_exps), (false, &disk_exps)] {
                for chunk in group.chunks(8) {
                    let buf = stage_idx & 1;
                    if !from_ram {
                        mr.pool.pf_submit_nvme_wave(buf, chunk)?;
                        mr.pool.pf_reap_nvme_wave()?;
                    }
                    mr.pool.pf_stage_htod_wave(
                        &self.compute_stream,
                        buf,
                        chunk,
                        from_ram,
                        &mr.scales,
                    )?;
                    let slot_base = buf * 8;
                    let mut p_row = Vec::new();
                    let mut p_slot = Vec::new();
                    let mut p_wt = Vec::new();
                    let mut t_slot = Vec::new();
                    let mut t_off = Vec::new();
                    let mut t_cnt = Vec::new();
                    for (i, &key) in chunk.iter().enumerate() {
                        let sslot = slot_base + i;
                        let list = &by_exp[&key];
                        let start = p_row.len();
                        for &(r, w) in list {
                            p_row.push(r);
                            p_slot.push(sslot as i32);
                            p_wt.push(w);
                        }
                        let mut off = 0usize;
                        while off < list.len() {
                            let c = (list.len() - off).min(16);
                            t_slot.push(sslot as i32);
                            t_off.push((start + off) as i32);
                            t_cnt.push(c as i32);
                            off += c;
                        }
                    }
                    self.exl3.run_prefill_wave(
                        &self.compute_stream,
                        &stage_view,
                        &mut ms.pf_sc,
                        wave_idx,
                        st.normed.ptr(),
                        d,
                        ms.routed_out_f32.ptr(),
                        &p_row,
                        &p_slot,
                        &p_wt,
                        &t_slot,
                        &t_off,
                        &t_cnt,
                    )?;
                    mr.pool.pf_mark_wave_compute_done(&self.compute_stream, buf)?;
                    wave_idx += 1;
                    stage_idx += 1;
                }
            }
            mr.pool.pf_end()?;
        }
        mr.pool.mark_compute_done(&self.compute_stream)?;
        if let Some(t) = t_moe {
            self.compute_stream.synchronize()?;
            self.prof.moe_secs += t.elapsed().as_secs_f64();
        }
        Ok(())
    }

    /// Execute full-attention GQA over `st.kv_caches[fi]` (uniform BF16 or tiered Sinks+Cold+Hot),
    /// covering prefill (Tensor Core FlashAttn-2 on hot window), decode/verify (4-row split-K + 16-row
    /// TC cold attend), One-Pass packed mixed masks (`packed_mask64`), and Sparse Draft Attention.
    #[allow(clippy::too_many_arguments)]
    fn run_full_attn_kv(
        &self,
        st: &mut Qwen35MoeState,
        fi: usize,
        m: usize,
        pos0: usize,
        scale: f32,
        commit: bool,
        prefer_tc_ge16: bool,
        ctrl_ptr: CuDevicePtr,
        solospec_mode: SoloSpecPassMode,
        tree_anc_mask: CuDevicePtr,
    ) -> Result<(), Box<dyn Error>> {
        let nh_q = self.cfg.num_attention_heads;
        let nh_kv = self.cfg.num_key_value_heads;
        let qkv_stride = nh_q * 512 + 2 * nh_kv * 256;
        let bidirectional = solospec_mode.is_two_pass_draft();
        let (packed_mask64, packed_v_rows, sparse_row_start) = match solospec_mode {
            SoloSpecPassMode::OnePassPacked { v_rows, .. } => {
                let pm = st
                    .solospec_p3
                    .as_ref()
                    .ok_or("missing SoloSpecPhase3Scratch for OnePassPacked")?
                    .d_packed_mask64
                    .ptr();
                (pm, v_rows, v_rows)
            }
            _ => (0, 0, 0),
        };
        let (tile_max_ptr, tile_max_stride, sparse_tiles_ptr, n_sparse_tiles) =
            if let Some(ref p3) = st.solospec_p3 {
                let tm = if solospec_mode.record_tile_max() {
                    p3.tile_max_layer_ptr(fi)
                } else {
                    0
                };
                let (sp, nsp) = if solospec_mode.use_sparse_draft() {
                    (p3.sparse_tiles_layer_ptr(fi), p3.sparse_k)
                } else {
                    (0, 0)
                };
                (tm, p3.max_cold_tiles, sp, nsp)
            } else {
                (0, 0, 0, 0)
            };

        let kv = st.kv_caches[fi]
            .as_mut()
            .ok_or("run_full_attn_kv called on an Ark-GDN-adapted layer")?;
        let cold_len = kv.cold_len();
        if ctrl_ptr != 0 {
            // Graphed fast path: fixed split counts + dynamic `(pos0, cold_len, hot_start, n_sink)` from `ctrl_ptr`.
            // Caller ensures `!tiered || pos0 >= n_sink` (so `on_kv_written` is a no-op) and runs `maybe_evict` after replay.
            if cold_len > 0 {
                // Use 16-row Tensor Core cold attend (`12 cold + 4 hot = 16 splits`) whenever `m >= 16`
                // on `WhtQ4`/`Int8` (or when `m * 32 > st.part_slots`, e.g. `m = 64`), and preserve
                // `28 + 4 = 32` scalar splits for small `m` and graphed `KVarN2Nested` (`m <= 32`) so
                // `KVarN2Nested` keeps its selective 2-bit+4-bit scalar occupancy.
                let use_tc_cold = TieredKvKernels::should_use_tc_cold(
                    kv.cfg.cold_fmt,
                    m,
                    ctrl_ptr,
                    sparse_row_start,
                );
                let (n_cold_splits, n_hot_splits, total_splits) =
                    if use_tc_cold || m * 32 > st.part_slots {
                        (12usize, 4usize, 16usize)
                    } else {
                        (28usize, 4usize, 32usize)
                    };
                kv.attend_cold_splitk_ctrl_sparse(
                    &self.tkv,
                    &self.compute_stream,
                    st.q_rot.ptr(),
                    nh_q * 256,
                    st.part_m.ptr(),
                    st.part_l.ptr(),
                    st.part_o.ptr(),
                    m,
                    nh_q,
                    n_cold_splits,
                    total_splits,
                    scale,
                    ctrl_ptr,
                    tile_max_ptr,
                    tile_max_stride,
                    sparse_tiles_ptr,
                    n_sparse_tiles,
                    sparse_row_start,
                )?;
                self.ops.gqa_split_part_ctrl_packed_sparse(
                    &self.compute_stream,
                    st.q_rot.ptr(),
                    kv.hot_k_ptr(),
                    kv.hot_v_ptr(),
                    st.part_m.ptr(),
                    st.part_l.ptr(),
                    st.part_o.ptr(),
                    m,
                    nh_q,
                    nh_kv,
                    n_hot_splits,
                    pos0,
                    kv.hot_cap,
                    scale,
                    0,
                    n_cold_splits,
                    total_splits,
                    ctrl_ptr,
                    bidirectional,
                    if packed_mask64 != 0 { 0 } else { tree_anc_mask },
                    packed_mask64,
                    packed_v_rows,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )?;
                self.ops.gqa_split_reduce_gated_strided(
                    &self.compute_stream,
                    st.part_m.ptr(),
                    st.part_l.ptr(),
                    st.part_o.ptr(),
                    st.qkv_full_raw.ptr(),
                    st.attn_out_bf16.ptr(),
                    m,
                    nh_q,
                    total_splits,
                    qkv_stride,
                )?;
            } else {
                let splits = if m <= 4 { 24usize } else { 16usize };
                self.ops.gqa_split_part_ctrl_packed_sparse(
                    &self.compute_stream,
                    st.q_rot.ptr(),
                    kv.hot_k_ptr(),
                    kv.hot_v_ptr(),
                    st.part_m.ptr(),
                    st.part_l.ptr(),
                    st.part_o.ptr(),
                    m,
                    nh_q,
                    nh_kv,
                    splits,
                    pos0,
                    kv.hot_cap,
                    scale,
                    0,
                    0,
                    splits,
                    ctrl_ptr,
                    bidirectional,
                    if packed_mask64 != 0 { 0 } else { tree_anc_mask },
                    packed_mask64,
                    packed_v_rows,
                    tile_max_ptr,
                    tile_max_stride,
                    sparse_tiles_ptr,
                    n_sparse_tiles,
                    SOLOSPEC_SPARSE_LOCAL_WIN,
                    sparse_row_start,
                )?;
                self.ops.gqa_split_reduce_gated_strided(
                    &self.compute_stream,
                    st.part_m.ptr(),
                    st.part_l.ptr(),
                    st.part_o.ptr(),
                    st.qkv_full_raw.ptr(),
                    st.attn_out_bf16.ptr(),
                    m,
                    nh_q,
                    splits,
                    qkv_stride,
                )?;
            }
            return Ok(());
        }

        if commit {
            kv.on_kv_written(&self.tkv, &self.compute_stream, pos0, m)?;
        }
        let use_tc = !bidirectional
            && tree_anc_mask == 0
            && packed_mask64 == 0
            && tile_max_ptr == 0
            && sparse_tiles_ptr == 0
            && if prefer_tc_ge16 {
                m >= 16
            } else {
                m > if commit { VERIFY_MAX_ROWS } else { st.verify_max_rows }
            };
        if cold_len > 0 {
            let hot_start = kv.hot_start();
            if use_tc {
                let cm = st.cold_init_m.as_ref().unwrap().ptr();
                let cl = st.cold_init_l.as_ref().unwrap().ptr();
                let co = st.cold_init_o.as_ref().unwrap().ptr();
                let base_ctas = ((m + 15) / 16) * nh_q;
                let eff_part_slots = if commit {
                    st.part_slots.min(VERIFY_MAX_ROWS * 32)
                } else {
                    st.part_slots
                };
                let max_by_buf = (eff_part_slots / m).min(8);
                let n_cold_splits = if m <= 32 {
                    8usize.min(((cold_len + 255) / 256).max(1)).min(max_by_buf).max(1)
                } else if cold_len >= 1024 && base_ctas < 256 {
                    ((256 + base_ctas - 1) / base_ctas)
                        .min(((cold_len + 511) / 512).max(1))
                        .min(max_by_buf)
                        .max(1)
                } else {
                    1
                };
                if n_cold_splits > 1 {
                    kv.attend_cold_splitk(
                        &self.tkv,
                        &self.compute_stream,
                        st.q_rot.ptr(),
                        nh_q * 256,
                        st.part_m.ptr(),
                        st.part_l.ptr(),
                        st.part_o.ptr(),
                        m,
                        nh_q,
                        n_cold_splits,
                        n_cold_splits,
                        scale,
                    )?;
                    self.tkv.reduce_splits(
                        &self.compute_stream,
                        st.part_m.ptr(),
                        st.part_l.ptr(),
                        st.part_o.ptr(),
                        cm,
                        cl,
                        co,
                        m,
                        nh_q,
                        n_cold_splits,
                        256,
                    )?;
                } else {
                    kv.attend_cold_splitk(
                        &self.tkv,
                        &self.compute_stream,
                        st.q_rot.ptr(),
                        nh_q * 256,
                        cm,
                        cl,
                        co,
                        m,
                        nh_q,
                        1,
                        1,
                        scale,
                    )?;
                }
                self.ops.gqa_flash_tc_gated_with_init_strided(
                    &self.compute_stream,
                    st.q_rot.ptr(),
                    st.qkv_full_raw.ptr(),
                    kv.hot_k_ptr(),
                    kv.hot_v_ptr(),
                    st.attn_out_bf16.ptr(),
                    m,
                    nh_q,
                    nh_kv,
                    pos0,
                    kv.hot_cap,
                    scale,
                    hot_start,
                    cm,
                    cl,
                    co,
                    qkv_stride,
                )?;
            } else {
                let hot_len = (pos0 + m).saturating_sub(hot_start);
                let max_total = (st.part_slots / m).clamp(2, 32);
                let n_hot_splits = ((hot_len + 511) / 512).clamp(1, 6.min(max_total - 1));
                let cold_cap = if m >= 16 {
                    (max_total - n_hot_splits).min(12)
                } else {
                    max_total - n_hot_splits
                };
                let n_cold_splits = cold_cap
                    .min(((cold_len + 255) / 256).max(1))
                    .max(1);
                let total_splits = n_cold_splits + n_hot_splits;
                kv.attend_cold_splitk_ctrl_sparse(
                    &self.tkv,
                    &self.compute_stream,
                    st.q_rot.ptr(),
                    nh_q * 256,
                    st.part_m.ptr(),
                    st.part_l.ptr(),
                    st.part_o.ptr(),
                    m,
                    nh_q,
                    n_cold_splits,
                    total_splits,
                    scale,
                    0,
                    tile_max_ptr,
                    tile_max_stride,
                    sparse_tiles_ptr,
                    n_sparse_tiles,
                    sparse_row_start,
                )?;
                self.ops.gqa_split_part_ctrl_packed_sparse(
                    &self.compute_stream,
                    st.q_rot.ptr(),
                    kv.hot_k_ptr(),
                    kv.hot_v_ptr(),
                    st.part_m.ptr(),
                    st.part_l.ptr(),
                    st.part_o.ptr(),
                    m,
                    nh_q,
                    nh_kv,
                    n_hot_splits,
                    pos0,
                    kv.hot_cap,
                    scale,
                    hot_start,
                    n_cold_splits,
                    total_splits,
                    0,
                    bidirectional,
                    if packed_mask64 != 0 { 0 } else { tree_anc_mask },
                    packed_mask64,
                    packed_v_rows,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )?;
                self.ops.gqa_split_reduce_gated_strided(
                    &self.compute_stream,
                    st.part_m.ptr(),
                    st.part_l.ptr(),
                    st.part_o.ptr(),
                    st.qkv_full_raw.ptr(),
                    st.attn_out_bf16.ptr(),
                    m,
                    nh_q,
                    total_splits,
                    qkv_stride,
                )?;
            }
        } else if use_tc {
            self.ops.gqa_flash_tc_gated_with_init_strided(
                &self.compute_stream,
                st.q_rot.ptr(),
                st.qkv_full_raw.ptr(),
                kv.hot_k_ptr(),
                kv.hot_v_ptr(),
                st.attn_out_bf16.ptr(),
                m,
                nh_q,
                nh_kv,
                pos0,
                kv.hot_cap,
                scale,
                0,
                0,
                0,
                0,
                qkv_stride,
            )?;
        } else if prefer_tc_ge16
            && !bidirectional
            && tree_anc_mask == 0
            && packed_mask64 == 0
            && tile_max_ptr == 0
            && sparse_tiles_ptr == 0
        {
            self.ops.gqa_attend_gated_strided(
                &self.compute_stream,
                st.q_rot.ptr(),
                st.qkv_full_raw.ptr(),
                kv.hot_k_ptr(),
                kv.hot_v_ptr(),
                st.attn_out_bf16.ptr(),
                m,
                nh_q,
                nh_kv,
                pos0,
                kv.hot_cap,
                scale,
                qkv_stride,
            )?;
        } else {
            let q_groups = (nh_q + 7) / 8;
            let r_tiles = if m >= 2 { (m + 3) / 4 } else { 1 };
            let max_splits = (st.part_slots / m).clamp(1, 32);
            let splits = if pos0 + m >= 128 {
                (82 / (r_tiles * q_groups).max(1)).clamp(1, max_splits)
            } else {
                1
            };
            if tree_anc_mask == 0
                && packed_mask64 == 0
                && tile_max_ptr == 0
                && sparse_tiles_ptr == 0
                && splits <= 1
                && !bidirectional
            {
                self.ops.gqa_attend_gated_strided(
                    &self.compute_stream,
                    st.q_rot.ptr(),
                    st.qkv_full_raw.ptr(),
                    kv.hot_k_ptr(),
                    kv.hot_v_ptr(),
                    st.attn_out_bf16.ptr(),
                    m,
                    nh_q,
                    nh_kv,
                    pos0,
                    kv.hot_cap,
                    scale,
                    qkv_stride,
                )?;
            } else {
                self.ops.gqa_split_part_ctrl_packed_sparse(
                    &self.compute_stream,
                    st.q_rot.ptr(),
                    kv.hot_k_ptr(),
                    kv.hot_v_ptr(),
                    st.part_m.ptr(),
                    st.part_l.ptr(),
                    st.part_o.ptr(),
                    m,
                    nh_q,
                    nh_kv,
                    splits,
                    pos0,
                    kv.hot_cap,
                    scale,
                    0,
                    0,
                    splits,
                    0,
                    bidirectional,
                    if packed_mask64 != 0 { 0 } else { tree_anc_mask },
                    packed_mask64,
                    packed_v_rows,
                    tile_max_ptr,
                    tile_max_stride,
                    sparse_tiles_ptr,
                    n_sparse_tiles,
                    SOLOSPEC_SPARSE_LOCAL_WIN,
                    sparse_row_start,
                )?;
                self.ops.gqa_split_reduce_gated_strided(
                    &self.compute_stream,
                    st.part_m.ptr(),
                    st.part_l.ptr(),
                    st.part_o.ptr(),
                    st.qkv_full_raw.ptr(),
                    st.attn_out_bf16.ptr(),
                    m,
                    nh_q,
                    splits,
                    qkv_stride,
                )?;
            }
        }

        if commit {
            kv.maybe_evict(&self.tkv, &self.compute_stream, pos0 + m)?;
        }
        Ok(())
    }

    /// Run a chunk of `m` tokens (`m <= st.max_chunk`) starting at `pos0`.
    /// When `commit_state == false` (speculative verify, `m <= 16`), live `conv_state` and `gdn_state`
    /// remain untouched and replay buffers are saved so `commit_verify` can advance by `accept_len`.
    /// When `greedy_argmax == true`, computes exact GPU argmax (`st.h_argmax`) instead of copying full logits!
    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        &mut self,
        st: &mut Qwen35MoeState,
        tokens: &[i32],
        pos0: usize,
        commit_state: bool,
        compute_logits_rows: usize, // 0 = skip lm_head, 1 = last token only, m = all m tokens
        greedy_argmax: bool,
        capture_taps: bool,
        fwd_opts: ForwardOpts,
    ) -> Result<(), Box<dyn Error>> {
        self.forward_chunk_mm(
            st,
            tokens,
            pos0,
            commit_state,
            compute_logits_rows,
            greedy_argmax,
            capture_taps,
            fwd_opts,
            &[],
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_mm(
        &mut self,
        st: &mut Qwen35MoeState,
        tokens: &[i32],
        pos0: usize,
        commit_state: bool,
        compute_logits_rows: usize,
        greedy_argmax: bool,
        capture_taps: bool,
        fwd_opts: ForwardOpts,
        vision_spans: &[VisionEmbedSpan<'_>],
        mrope_ptr: CuDevicePtr, // non-zero [m * 3] i32 device pointer during multimodal prefill
    ) -> Result<(), Box<dyn Error>> {
        let m = tokens.len();
        assert!(m > 0 && m <= st.max_chunk);
        if !commit_state {
            assert!(m <= st.verify_max_rows);
        }
        let d = self.cfg.hidden_size;

        // 1. Gather embeddings on host, splice any overlapping vision spans, upload to GPU x_f32[m, D]
        {
            let emb_dst = &mut st.h_embed.as_f32_mut()[..m * d];
            self.embed.gather_f32(tokens, emb_dst);
            splice_vision_embeds_f32(emb_dst, pos0, m, d, vision_spans)?;
        }
        self.forward_chunk_prepared(
            st,
            m,
            pos0,
            commit_state,
            compute_logits_rows,
            greedy_argmax,
            capture_taps,
            fwd_opts,
            mrope_ptr,
            SoloSpecPassMode::Normal,
            !greedy_argmax,
        )
    }

    /// Run a SoloSpec bidirectional draft pass over `m` soft-weighted embeddings already gathered
    /// into `st.h_embed[..m * D]`. Leaves live KV/GDN/conv state untouched, applies unmerged draft
    /// LoRA on all configured attention/GDN projections, suppresses `mask_token_id` in `st.d_logits`,
    /// optionally uses sparse draft attention (`64 tiles x 64 keys` + sinks + `2048` local window),
    /// and optionally computes GPU greedy argmax into `st.h_argmax`.
    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_solospec_draft(
        &mut self,
        st: &mut Qwen35MoeState,
        m: usize,
        pos0: usize,
        greedy_argmax: bool,
        use_sparse_draft: bool,
        fwd_opts: ForwardOpts,
    ) -> Result<(), Box<dyn Error>> {
        assert!(m > 0 && m <= st.verify_max_rows && m <= st.max_chunk);
        self.forward_chunk_prepared(
            st,
            m,
            pos0,
            false,
            m,
            greedy_argmax,
            false,
            fwd_opts,
            0,
            SoloSpecPassMode::TwoPassDraft { use_sparse_draft },
            false,
        )
    }

    /// Run a SoloSpec Two-Pass target verify pass (chain or LiteTree) over `tokens[0..m]`.
    /// Leaves live GDN/conv state untouched, populates `verify_*` replay buffers, optionally records
    /// per-64-key-tile max logits and updates `sparse_tiles` inside the CUDA Graph, and writes
    /// target logits to `st.d_logits` (plus optional GPU argmax to `st.h_argmax`).
    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_solospec_verify(
        &mut self,
        st: &mut Qwen35MoeState,
        tokens: &[i32],
        pos0: usize,
        greedy_argmax: bool,
        tree_verify: bool,
        record_tile_max: bool,
        fwd_opts: ForwardOpts,
    ) -> Result<(), Box<dyn Error>> {
        let m = tokens.len();
        assert!(m > 0 && m <= st.verify_max_rows && m <= st.max_chunk);
        if tree_verify {
            assert!(m <= LITETREE_BUDGET);
        }
        let d = self.cfg.hidden_size;
        {
            let emb_dst = &mut st.h_embed.as_f32_mut()[..m * d];
            self.embed.gather_f32(tokens, emb_dst);
        }
        self.forward_chunk_prepared(
            st,
            m,
            pos0,
            false,
            m,
            greedy_argmax,
            false,
            fwd_opts,
            0,
            SoloSpecPassMode::TwoPassVerify {
                tree_verify,
                record_tile_max,
            },
            false,
        )
    }

    /// Run a SoloSpec One-Pass packed (`2 * v_rows`, up to 64 rows) verify + redraft pass over
    /// embeddings already populated in `st.h_embed[0 .. 2 * v_rows * D]`:
    /// - Rows `0..v_rows`: causal tree/chain verify (LoRA OFF, dense attention, writes `verify_*`)
    /// - Row `v_rows`: duplicate `P' = cur_tok` at `pos0` (LoRA OFF, starts independent GDN Lane 1)
    /// - Rows `v_rows+1..2*v_rows`: redraft canvas `D[0..v_rows-1]` (row-selective LoRA ON, attends
    ///   to prefix + `V` + `D` excluding `P'`, optional sparse draft attention).
    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_solospec_onepass(
        &mut self,
        st: &mut Qwen35MoeState,
        v_rows: usize,
        pos0: usize,
        greedy_argmax: bool,
        tree_verify: bool,
        record_tile_max: bool,
        use_sparse_draft: bool,
        fwd_opts: ForwardOpts,
    ) -> Result<(), Box<dyn Error>> {
        let m = v_rows * 2;
        assert!(v_rows >= 2 && v_rows <= st.verify_max_rows && m <= st.logits_max_rows && m <= st.scratch_max_rows);
        self.forward_chunk_prepared(
            st,
            m,
            pos0,
            false,
            m,
            greedy_argmax,
            false,
            fwd_opts,
            0,
            SoloSpecPassMode::OnePassPacked {
                v_rows,
                tree_verify,
                record_tile_max,
                use_sparse_draft,
            },
            false,
        )
    }

    /// Score `live_rows` (`0..=31`) draft rows starting at `src_row_offset` inside `st.d_logits`
    /// and `st.normed` using the loaded LiteTree / OnePassLiteTree head and build a 32-node tree.
    /// Returns `(tokens, parents, depths, anc_mask, valid)`.
    fn build_solospec_litetree_from_rows(
        &self,
        st: &mut Qwen35MoeState,
        src_row_offset: usize,
        live_rows: usize,
        root_id: i32,
        use_best_first: bool,
    ) -> Result<
        (
            [i32; LITETREE_BUDGET],
            [i32; LITETREE_BUDGET],
            [i32; LITETREE_BUDGET],
            [u32; LITETREE_BUDGET],
            usize,
        ),
        Box<dyn Error>,
    > {
        let ss = self.solospec.as_ref().ok_or("missing SoloSpec adapter")?;
        let head = ss.litetree.as_ref().ok_or("missing LiteTree head")?;
        let ws = st.litetree.as_mut().ok_or("missing LiteTreeWorkspace")?;
        let d = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let live_rows = live_rows.min(LITETREE_D);

        if live_rows > 0 {
            self.ops.solospec_topk20_logp_f32(
                &self.compute_stream,
                st.d_logits.ptr(),
                ws.d_top20_ids.ptr(),
                ws.d_top20_lp.ptr(),
                live_rows,
                src_row_offset,
                vocab,
                ss.mask_token_id,
            )?;
        }
        head.score_from_top20_gpu(
            &self.ops,
            &self.linear,
            &self.compute_stream,
            &self.embed,
            ws,
            st.normed.at(src_row_offset * d * 2),
            live_rows,
            root_id,
            ss.mask_token_id,
        )?;

        let scores = &ws.h_scores.as_f32_mut()[..LITETREE_D * LITETREE_NS * LITETREE_K];
        let top20_ids = &ws.h_top20_ids.as_i32_mut()[..LITETREE_D * LITETREE_K];
        if use_best_first || live_rows < LITETREE_D || head.is_onepass() {
            Ok(build_litetree_cpu_live(
                scores,
                top20_ids,
                live_rows,
                root_id,
                ss.mask_token_id,
            ))
        } else {
            let (toks, parents, depths, anc) = build_litetree_cpu(scores, top20_ids, root_id);
            Ok((toks, parents, depths, anc, LITETREE_BUDGET))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_prepared(
        &mut self,
        st: &mut Qwen35MoeState,
        m: usize,
        pos0: usize,
        commit_state: bool,
        compute_logits_rows: usize,
        greedy_argmax: bool,
        capture_taps: bool,
        fwd_opts: ForwardOpts,
        mrope_ptr: CuDevicePtr,
        solospec_mode: SoloSpecPassMode,
        copy_logits_to_host: bool,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden_size;
        unsafe {
            self.compute_stream
                .htod_async(st.x_f32.ptr(), st.h_embed.as_ptr(), m * d * 4)?;
        }

        if self.is_ark_gdn() && commit_state && st.ark_pool_safe_steps < m {
            self.ensure_ark_pool_headroom(st, m.max(64))?;
        }

        // For 3-tier offloaded MoEs running Zero-Miss VRAM-Only SoloSpec drafting, sync GPU `dev_map`,
        // `d_k2`, and VRAM scales once before the layer loop so all layers execute 100% asynchronously on GPU.
        let moe_vram_only_draft = !self.cfg.is_dense
            && !self.all_experts_in_vram
            && solospec_mode.is_two_pass_draft()
            && solospec_moe_block_shared_enabled()
            && solospec_moe_draft_vram_only(false)
            && m <= st.verify_max_rows
            && self.cfg.num_experts <= 512
            && self.cfg.num_experts_per_tok <= 16;
        if moe_vram_only_draft {
            if let Some(ref mut mr) = self.moe {
                mr.pool
                    .sync_vram_metadata_for_readonly_gpu(&self.compute_stream, &mut mr.scales)?;
            }
        }

        // 2. Capture/replay CUDA Graph when 100% VRAM-resident small batch (collapses ~700 launches -> 1!)
        let tiered_active = st.first_kv().is_some_and(|kv| kv.is_tiered());
        let n_sink = st.first_kv().map_or(0, |kv| kv.cfg.n_sink);
        let (cold_len, hot_start) = st
            .first_kv()
            .map_or((0, 0), |kv| (kv.cold_len(), kv.hot_start()));
        let has_cold = cold_len > 0;
        let ark_graph_ok = !self.is_ark_gdn() || !commit_state || m == 1;
        let max_graph_rows = if commit_state {
            VERIFY_MAX_ROWS
        } else if solospec_mode.is_onepass() {
            st.logits_max_rows
        } else {
            st.verify_max_rows
        };
        let moe_graph_ok = self.cfg.is_dense
            || (self.all_experts_in_vram
                && ((m <= VERIFY_MAX_ROWS
                    && self.cfg.num_experts <= 512
                    && self.cfg.num_experts_per_tok <= 16
                    && m * self.cfg.num_experts_per_tok <= 256)
                    || (solospec_mode.is_two_pass_draft()
                        && solospec_moe_block_shared_enabled()
                        && m <= st.verify_max_rows
                        && self.cfg.num_experts <= 512
                        && self.cfg.num_experts_per_tok <= 16)));
        let can_graph = self.graphs_enabled
            && ark_graph_ok
            && mrope_ptr == 0
            && m <= max_graph_rows
            && moe_graph_ok
            && (!tiered_active || pos0 >= n_sink);

        if can_graph {
            let ctrl = st.h_step_ctrl.as_i32_mut();
            ctrl[0] = pos0 as i32;
            ctrl[1] = cold_len as i32;
            ctrl[2] = hot_start as i32;
            ctrl[3] = if tiered_active { n_sink as i32 } else { 0 };
            ctrl[4] = m as i32;
            ctrl[5] = st.rope_delta;
            unsafe {
                self.compute_stream
                    .htod_async(st.d_step_ctrl.ptr(), st.h_step_ctrl.as_ptr(), 32)?;
            }
            let use_wy = solospec_mode.is_tree_verify()
                || (!commit_state && m >= 2 && hybridspec_enabled() && hybridspec_wy_enabled());
            let gkey = DecodeGraphKey {
                m,
                commit_state,
                compute_logits_rows,
                greedy_argmax,
                capture_taps,
                has_cold,
                use_wy,
                solospec_mode,
            };
            if !st.decode_graphs.contains_key(&gkey) {
                let ctrl_ptr = st.d_step_ctrl.ptr();
                self.compute_stream.begin_capture()?;
                let cap_res = self.launch_forward_chunk_body(
                    st,
                    m,
                    pos0,
                    commit_state,
                    compute_logits_rows,
                    greedy_argmax,
                    capture_taps,
                    fwd_opts,
                    ctrl_ptr,
                    0,
                    solospec_mode,
                );
                if let Err(e) = cap_res {
                    self.compute_stream.abort_capture();
                    return Err(e);
                }
                let exec = self.compute_stream.end_capture_instantiate()?;
                st.decode_graphs.insert(gkey, exec);
            }
            st.decode_graphs[&gkey].launch(&self.compute_stream)?;
            if commit_state {
                for kv in st.kv_caches.iter_mut().flatten() {
                    kv.maybe_evict(&self.tkv, &self.compute_stream, pos0 + m)?;
                }
            }
        } else {
            self.launch_forward_chunk_body(
                st,
                m,
                pos0,
                commit_state,
                compute_logits_rows,
                greedy_argmax,
                capture_taps,
                fwd_opts,
                0,
                mrope_ptr,
                solospec_mode,
            )?;
        }
        if moe_vram_only_draft {
            if let Some(ref mut mr) = self.moe {
                mr.pool.mark_compute_done(&self.compute_stream)?;
            }
        }
        if solospec_mode.record_tile_max() {
            if let Some(ref mut p3) = st.solospec_p3 {
                p3.sparse_tiles_valid = true;
                p3.sparse_tiles_was_cold = has_cold;
            }
        }
        if self.is_ark_gdn() && commit_state {
            st.ark_pool_safe_steps = st.ark_pool_safe_steps.saturating_sub(m);
        }

        // 3. Async DtoH for logits or greedy argmax token IDs
        if compute_logits_rows > 0 {
            let n_rows = if compute_logits_rows == 1 { 1 } else { m };
            if greedy_argmax {
                let argmax_rows = match solospec_mode {
                    SoloSpecPassMode::OnePassPacked {
                        v_rows,
                        tree_verify: true,
                        ..
                    } => v_rows,
                    _ => n_rows,
                };
                unsafe {
                    self.compute_stream.dtoh_async(
                        st.h_argmax.as_mut_ptr(),
                        st.d_argmax.ptr(),
                        argmax_rows * 4,
                    )?;
                }
            } else if copy_logits_to_host {
                unsafe {
                    self.compute_stream.dtoh_async(
                        st.h_logits.as_mut_ptr(),
                        st.d_logits.ptr(),
                        n_rows * self.cfg.vocab_size * 4,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_solospec_lora_factor(
        &self,
        st: &Qwen35MoeState,
        lora: &SoloSpecLoraFactor,
        src_bf16: CuDevicePtr,
        src_stride: usize,
        dst: CuDevicePtr,
        dst_stride: usize,
        dst_col_off: usize,
        dst_is_bf16: bool,
        row_off: usize,
        row_count: usize,
    ) -> Result<(), Box<dyn Error>> {
        if row_count == 0 {
            return Ok(());
        }
        let d_mid = st
            .d_lora_mid
            .as_ref()
            .ok_or("missing SoloSpec d_lora_mid scratch")?
            .ptr();
        let d_out = st
            .d_lora_out
            .as_ref()
            .ok_or("missing SoloSpec d_lora_out scratch")?
            .ptr();
        let src_ptr = src_bf16 + (row_off * src_stride * 2) as u64;
        self.linear.linear_bf16(
            &self.compute_stream,
            src_ptr,
            src_stride,
            lora.lora_a.ptr(),
            d_mid,
            lora.rank,
            row_count,
            lora.rank,
            lora.in_dim,
            false,
        )?;
        self.linear.linear_bf16(
            &self.compute_stream,
            d_mid,
            lora.rank,
            lora.lora_b_scaled.ptr(),
            d_out,
            lora.out_dim,
            row_count,
            lora.out_dim,
            lora.rank,
            true,
        )?;
        if dst_is_bf16 {
            self.ops.add_strided_bf16_f32(
                &self.compute_stream,
                dst,
                d_out,
                row_count,
                lora.out_dim,
                dst_stride,
                row_off,
                dst_col_off,
            )?;
        } else if dst_col_off == 0 && dst_stride == lora.out_dim {
            self.linear.add_f32_inplace(
                &self.compute_stream,
                dst + (row_off * dst_stride * 4) as u64,
                d_out,
                row_count * lora.out_dim,
            )?;
        } else {
            self.ops.add_strided_f32(
                &self.compute_stream,
                dst,
                d_out,
                row_count,
                lora.out_dim,
                dst_stride,
                row_off,
                dst_col_off,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_solospec_linear_in_loras(
        &self,
        st: &Qwen35MoeState,
        layer_idx: usize,
        qkvz_ptr: CuDevicePtr,
        qkvz_stride: usize,
        ab_ptr: CuDevicePtr,
        c_dim: usize,
        nh_v: usize,
        row_off: usize,
        row_count: usize,
    ) -> Result<(), Box<dyn Error>> {
        let Some(ref ss) = self.solospec else {
            return Ok(());
        };
        let ll = &ss.layers[layer_idx];
        let d = self.cfg.hidden_size;
        if let Some(ref f) = ll.in_proj_qkv {
            self.apply_solospec_lora_factor(
                st, f, st.normed.ptr(), d, qkvz_ptr, qkvz_stride, 0, true, row_off, row_count,
            )?;
        }
        if let Some(ref f) = ll.in_proj_z {
            self.apply_solospec_lora_factor(
                st, f, st.normed.ptr(), d, qkvz_ptr, qkvz_stride, c_dim, true, row_off, row_count,
            )?;
        }
        if let Some(ref f) = ll.in_proj_qkvz {
            self.apply_solospec_lora_factor(
                st, f, st.normed.ptr(), d, qkvz_ptr, qkvz_stride, 0, true, row_off, row_count,
            )?;
        }
        if let Some(ref f) = ll.in_proj_a {
            self.apply_solospec_lora_factor(
                st, f, st.normed.ptr(), d, ab_ptr, 2 * nh_v, 0, false, row_off, row_count,
            )?;
        }
        if let Some(ref f) = ll.in_proj_b {
            self.apply_solospec_lora_factor(
                st, f, st.normed.ptr(), d, ab_ptr, 2 * nh_v, nh_v, false, row_off, row_count,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_solospec_full_qkv_loras(
        &self,
        st: &Qwen35MoeState,
        layer_idx: usize,
        qkv_stride: usize,
        qg_dim: usize,
        kv_dim: usize,
        row_off: usize,
        row_count: usize,
    ) -> Result<(), Box<dyn Error>> {
        let Some(ref ss) = self.solospec else {
            return Ok(());
        };
        let ll = &ss.layers[layer_idx];
        let d = self.cfg.hidden_size;
        if let Some(ref f) = ll.q_proj {
            self.apply_solospec_lora_factor(
                st, f, st.normed.ptr(), d, st.qkv_full_raw.ptr(), qkv_stride, 0, true, row_off, row_count,
            )?;
        }
        if let Some(ref f) = ll.k_proj {
            self.apply_solospec_lora_factor(
                st, f, st.normed.ptr(), d, st.qkv_full_raw.ptr(), qkv_stride, qg_dim, true, row_off, row_count,
            )?;
        }
        if let Some(ref f) = ll.v_proj {
            self.apply_solospec_lora_factor(
                st, f, st.normed.ptr(), d, st.qkv_full_raw.ptr(), qkv_stride, qg_dim + kv_dim, true, row_off, row_count,
            )?;
        }
        Ok(())
    }

    fn apply_solospec_out_lora(
        &self,
        st: &Qwen35MoeState,
        layer_idx: usize,
        row_off: usize,
        row_count: usize,
    ) -> Result<(), Box<dyn Error>> {
        let Some(ref ss) = self.solospec else {
            return Ok(());
        };
        let Some(ref lora) = ss.layers[layer_idx].out_proj else {
            return Ok(());
        };
        let d = self.cfg.hidden_size;
        self.apply_solospec_lora_factor(
            st,
            lora,
            st.attn_out_bf16.ptr(),
            lora.in_dim,
            st.sub_out_f32.ptr(),
            d,
            0,
            false,
            row_off,
            row_count,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_forward_chunk_body(
        &mut self,
        st: &mut Qwen35MoeState,
        m: usize,
        pos0: usize,
        commit_state: bool,
        compute_logits_rows: usize,
        greedy_argmax: bool,
        capture_taps: bool,
        fwd_opts: ForwardOpts,
        ctrl_ptr: CuDevicePtr,
        mrope_ptr: CuDevicePtr,
        solospec_mode: SoloSpecPassMode,
    ) -> Result<(), Box<dyn Error>> {
        let tree_verify = solospec_mode.is_tree_verify();
        let lora_span = solospec_mode.lora_row_span(m);
        let (tree_parents_ptr, tree_depths_ptr, tree_anc_mask_ptr) = if tree_verify {
            let ws = st
                .litetree
                .as_ref()
                .ok_or("missing LiteTreeWorkspace for tree_verify")?;
            (
                ws.d_tree_parents.ptr(),
                ws.d_tree_depths.ptr(),
                ws.d_tree_anc_mask.ptr(),
            )
        } else {
            (0, 0, 0)
        };
        let packed_depths_ptr = if solospec_mode.is_onepass() {
            st.solospec_p3
                .as_ref()
                .ok_or("missing SoloSpecPhase3Scratch for OnePassPacked")?
                .d_packed_depths
                .ptr()
        } else {
            0
        };
        let d = self.cfg.hidden_size;
        let c_dim = self.cfg.linear_qkv_dim();
        let val_dim = self.cfg.linear_val_dim();
        let nh_k = self.cfg.linear_num_key_heads;
        let nh_v = self.cfg.linear_num_value_heads;
        let nh_q = self.cfg.num_attention_heads;
        let nh_kv = self.cfg.num_key_value_heads;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let do_prof = self.prof_enabled && ctrl_ptr == 0 && m <= VERIFY_MAX_ROWS;
        if do_prof {
            self.prof.calls += 1;
            self.prof.total_rows += m;
        }

        // 2. All decoder layers
        for l in 0..self.layers.len() {
            // 2a. Input zero-centered RMSNorm
            self.ops.rmsnorm(
                &self.compute_stream,
                st.x_f32.ptr(),
                self.layers[l].input_layernorm.ptr(),
                st.normed.ptr(),
                m,
                d,
                eps,
                true,
            )?;

            // 2b. Attention / GatedDeltaNet mixer
            let t_attn = if do_prof {
                self.compute_stream.synchronize()?;
                Some(Instant::now())
            } else {
                None
            };
            let is_lin = matches!(&self.layers[l].attn, LayerAttn::Linear(_));
            match &self.layers[l].attn {
                LayerAttn::Linear(la) => {
                    let li = la.lin_idx;
                    let qkvz_stride = c_dim + val_dim;
                    if let SoloSpecPassMode::OnePassPacked {
                        v_rows,
                        tree_verify: op_tree,
                        ..
                    } = solospec_mode
                    {
                        // One-Pass Packed Dual-Lane GDN (`0..v_rows` verify Lane 0 + `v_rows..2*v_rows` draft Lane 1):
                        // Base projections run once across all `2 * v_rows` rows (`pf64` at 64 rows!),
                        // row-selective LoRA applies strictly to `[v_rows + 1 .. 2 * v_rows)`, and
                        // Lane 0 mirrors `verify_*[li]` so `commit_verify`/`commit_verify_tree` stay unchanged.
                        let qkvz_ptr = st.qkvz_raw.ptr();
                        let qkv_conv_ptr = st.qkv_conv.ptr();
                        let ab_ptr = st.ab_f32.ptr();
                        la.in_proj_qkvz.forward(
                            &self.linear, self.dense_ctx(), &self.compute_stream,
                            st.normed.ptr(), d, qkvz_ptr, qkvz_stride, m, false,
                        )?;
                        self.linear.linear_bf16(
                            &self.compute_stream,
                            st.normed.ptr(),
                            d,
                            la.in_proj_ab.ptr(),
                            ab_ptr,
                            2 * nh_v,
                            m,
                            2 * nh_v,
                            d,
                            true,
                        )?;
                        if let Some((roff, rcnt)) = lora_span {
                            self.apply_solospec_linear_in_loras(
                                st, l, qkvz_ptr, qkvz_stride, ab_ptr, c_dim, nh_v, roff, rcnt,
                            )?;
                        }
                        // Populate `verify_qkvz[li]` and `verify_ab[li]` from unmodified Lane 0 rows `0..v_rows`.
                        self.compute_stream.dtod_async(
                            st.verify_qkvz[li].ptr(),
                            qkvz_ptr,
                            v_rows * qkvz_stride * 2,
                        )?;
                        self.compute_stream.dtod_async(
                            st.verify_ab[li].ptr(),
                            ab_ptr,
                            v_rows * 2 * nh_v * 4,
                        )?;
                        let v_a_ptr = st.verify_ab[li].ptr();
                        let v_b_ptr = st.verify_ab[li].at(nh_v * 4);
                        // Lane 0 (Verify `0..v_rows`, read-only from committed `conv_states`/`gdn_states`)
                        if op_tree {
                            self.ops.conv1d_silu_tree(
                                &self.compute_stream,
                                st.verify_qkvz[li].ptr(),
                                la.conv1d_w.ptr(),
                                st.conv_states[li].ptr(),
                                st.verify_qkv_conv[li].ptr(),
                                tree_parents_ptr,
                                v_rows,
                                c_dim,
                                qkvz_stride,
                            )?;
                            self.ops.gdn_verify_wy_tree(
                                &self.compute_stream,
                                st.verify_qkv_conv[li].ptr(),
                                v_a_ptr,
                                v_b_ptr,
                                la.a_log.ptr(),
                                la.dt_bias.ptr(),
                                st.gdn_states[li].ptr(),
                                st.gdn_out_f32.ptr(),
                                tree_parents_ptr,
                                tree_anc_mask_ptr,
                                v_rows,
                                nh_k,
                                nh_v,
                                2 * nh_v,
                            )?;
                        } else {
                            self.ops.conv1d_silu_strided(
                                &self.compute_stream,
                                st.verify_qkvz[li].ptr(),
                                la.conv1d_w.ptr(),
                                st.conv_states[li].ptr(),
                                st.verify_qkv_conv[li].ptr(),
                                v_rows,
                                c_dim,
                                qkvz_stride,
                                false,
                            )?;
                            if v_rows >= 2 && hybridspec_enabled() && hybridspec_wy_enabled() {
                                self.ops.gdn_verify_wy(
                                    &self.compute_stream,
                                    st.verify_qkv_conv[li].ptr(),
                                    v_a_ptr,
                                    v_b_ptr,
                                    la.a_log.ptr(),
                                    la.dt_bias.ptr(),
                                    st.gdn_states[li].ptr(),
                                    0,
                                    st.gdn_out_f32.ptr(),
                                    v_rows,
                                    nh_k,
                                    nh_v,
                                    2 * nh_v,
                                    0,
                                )?;
                            } else {
                                self.ops.gdn_step_strided(
                                    &self.compute_stream,
                                    st.verify_qkv_conv[li].ptr(),
                                    v_a_ptr,
                                    v_b_ptr,
                                    la.a_log.ptr(),
                                    la.dt_bias.ptr(),
                                    st.gdn_states[li].ptr(),
                                    0,
                                    st.gdn_out_f32.ptr(),
                                    v_rows,
                                    nh_k,
                                    nh_v,
                                    2 * nh_v,
                                )?;
                            }
                        }
                        // Lane 1 (Redraft `v_rows..2*v_rows`: `P'` + `D[0..v_rows-1]`, independent causal read-only scan)
                        let d_qkvz = qkvz_ptr + (v_rows * qkvz_stride * 2) as u64;
                        let d_conv = qkv_conv_ptr + (v_rows * c_dim * 2) as u64;
                        let d_a = ab_ptr + (v_rows * 2 * nh_v * 4) as u64;
                        let d_b = d_a + (nh_v * 4) as u64;
                        let d_gdn_out = st.gdn_out_f32.at(v_rows * val_dim * 4);
                        self.ops.conv1d_silu_strided(
                            &self.compute_stream,
                            d_qkvz,
                            la.conv1d_w.ptr(),
                            st.conv_states[li].ptr(),
                            d_conv,
                            v_rows,
                            c_dim,
                            qkvz_stride,
                            false,
                        )?;
                        if v_rows >= 2 && hybridspec_enabled() && hybridspec_wy_enabled() {
                            self.ops.gdn_verify_wy(
                                &self.compute_stream,
                                d_conv,
                                d_a,
                                d_b,
                                la.a_log.ptr(),
                                la.dt_bias.ptr(),
                                st.gdn_states[li].ptr(),
                                0,
                                d_gdn_out,
                                v_rows,
                                nh_k,
                                nh_v,
                                2 * nh_v,
                                0,
                            )?;
                        } else {
                            self.ops.gdn_step_strided(
                                &self.compute_stream,
                                d_conv,
                                d_a,
                                d_b,
                                la.a_log.ptr(),
                                la.dt_bias.ptr(),
                                st.gdn_states[li].ptr(),
                                0,
                                d_gdn_out,
                                v_rows,
                                nh_k,
                                nh_v,
                                2 * nh_v,
                            )?;
                        }
                        self.ops.rmsnorm_gated_strided(
                            &self.compute_stream,
                            st.gdn_out_f32.ptr(),
                            qkvz_ptr + (c_dim * 2) as u64,
                            la.norm_w.ptr(),
                            st.attn_out_bf16.ptr(),
                            m * nh_v,
                            nh_v,
                            qkvz_stride,
                            eps,
                        )?;
                        la.out_proj.forward(
                            &self.linear, self.dense_ctx(), &self.compute_stream,
                            st.attn_out_bf16.ptr(), val_dim, st.sub_out_f32.ptr(), d, m, true,
                        )?;
                        if let Some((roff, rcnt)) = lora_span {
                            self.apply_solospec_out_lora(st, l, roff, rcnt)?;
                        }
                    } else {
                        let is_draft = solospec_mode.is_two_pass_draft();
                        let qkvz_ptr = if commit_state || is_draft {
                            st.qkvz_raw.ptr()
                        } else {
                            st.verify_qkvz[li].ptr()
                        };
                        let qkv_conv_ptr = if commit_state || is_draft {
                            st.qkv_conv.ptr()
                        } else {
                            st.verify_qkv_conv[li].ptr()
                        };
                        let ab_ptr = if commit_state || is_draft {
                            st.ab_f32.ptr()
                        } else {
                            st.verify_ab[li].ptr()
                        };
                        let a_ptr = ab_ptr;
                        let b_ptr = ab_ptr + (nh_v * 4) as u64;

                        la.in_proj_qkvz.forward(
                            &self.linear, self.dense_ctx(), &self.compute_stream, st.normed.ptr(), d, qkvz_ptr, qkvz_stride, m, false,
                        )?;
                        self.linear.linear_bf16(
                            &self.compute_stream,
                            st.normed.ptr(),
                            d,
                            la.in_proj_ab.ptr(),
                            ab_ptr,
                            2 * nh_v,
                            m,
                            2 * nh_v,
                            d,
                            true,
                        )?;
                        if let Some((roff, rcnt)) = lora_span {
                            self.apply_solospec_linear_in_loras(
                                st, l, qkvz_ptr, qkvz_stride, ab_ptr, c_dim, nh_v, roff, rcnt,
                            )?;
                        }
                        if tree_verify {
                            self.ops.conv1d_silu_tree(
                                &self.compute_stream,
                                qkvz_ptr,
                                la.conv1d_w.ptr(),
                                st.conv_states[li].ptr(),
                                qkv_conv_ptr,
                                tree_parents_ptr,
                                m,
                                c_dim,
                                qkvz_stride,
                            )?;
                            self.ops.gdn_verify_wy_tree(
                                &self.compute_stream,
                                qkv_conv_ptr,
                                a_ptr,
                                b_ptr,
                                la.a_log.ptr(),
                                la.dt_bias.ptr(),
                                st.gdn_states[li].ptr(),
                                st.gdn_out_f32.ptr(),
                                tree_parents_ptr,
                                tree_anc_mask_ptr,
                                m,
                                nh_k,
                                nh_v,
                                2 * nh_v,
                            )?;
                        } else {
                            self.ops.conv1d_silu_strided(
                                &self.compute_stream,
                                qkvz_ptr,
                                la.conv1d_w.ptr(),
                                st.conv_states[li].ptr(),
                                qkv_conv_ptr,
                                m,
                                c_dim,
                                qkvz_stride,
                                commit_state,
                            )?;
                            let s_out_ptr = if commit_state { st.gdn_states[li].ptr() } else { 0 };
                            if !commit_state && m >= 2 && hybridspec_enabled() && hybridspec_wy_enabled() {
                                self.ops.gdn_verify_wy(
                                    &self.compute_stream,
                                    qkv_conv_ptr,
                                    a_ptr,
                                    b_ptr,
                                    la.a_log.ptr(),
                                    la.dt_bias.ptr(),
                                    st.gdn_states[li].ptr(),
                                    0,
                                    st.gdn_out_f32.ptr(),
                                    m,
                                    nh_k,
                                    nh_v,
                                    2 * nh_v,
                                    0,
                                )?;
                            } else {
                                self.ops.gdn_step_strided(
                                    &self.compute_stream,
                                    qkv_conv_ptr,
                                    a_ptr,
                                    b_ptr,
                                    la.a_log.ptr(),
                                    la.dt_bias.ptr(),
                                    st.gdn_states[li].ptr(),
                                    s_out_ptr,
                                    st.gdn_out_f32.ptr(),
                                    m,
                                    nh_k,
                                    nh_v,
                                    2 * nh_v,
                                )?;
                            }
                        }
                        self.ops.rmsnorm_gated_strided(
                            &self.compute_stream,
                            st.gdn_out_f32.ptr(),
                            qkvz_ptr + (c_dim * 2) as u64,
                            la.norm_w.ptr(),
                            st.attn_out_bf16.ptr(),
                            m * nh_v,
                            nh_v,
                            qkvz_stride,
                            eps,
                        )?;
                        la.out_proj.forward(
                            &self.linear, self.dense_ctx(), &self.compute_stream, st.attn_out_bf16.ptr(), val_dim, st.sub_out_f32.ptr(), d, m, true,
                        )?;
                        if let Some((roff, rcnt)) = lora_span {
                            self.apply_solospec_out_lora(st, l, roff, rcnt)?;
                        }
                    }
                }
                LayerAttn::Full(fa) => {
                    let fi = fa.full_idx;
                    let qg_dim = nh_q * 512;
                    let kv_dim = nh_kv * 256;
                    let qkv_stride = qg_dim + 2 * kv_dim;
                    fa.qkv_proj.forward(
                        &self.linear, self.dense_ctx(), &self.compute_stream, st.normed.ptr(), d, st.qkv_full_raw.ptr(), qkv_stride, m, false,
                    )?;
                    if let Some((roff, rcnt)) = lora_span {
                        self.apply_solospec_full_qkv_loras(st, l, qkv_stride, qg_dim, kv_dim, roff, rcnt)?;
                    }
                    if let (Some(ark_ops), Some(ap), Some(ark_sc), Some(aw), Some(ark_st)) = (
                        &self.ark_ops,
                        &self.ark_params,
                        &st.ark_scratch,
                        self.ark_weights.get(fi).and_then(Option::as_ref),
                        st.ark_states.get(fi).and_then(Option::as_ref),
                    ) {
                        let q_raw = st.qkv_full_raw.ptr();
                        let k_raw = st.qkv_full_raw.at(qg_dim * 2);
                        let v_raw = st.qkv_full_raw.at((qg_dim + kv_dim) * 2);
                        if m == 1 && commit_state && mrope_ptr == 0 {
                            ark_ops.forward_ark_gdn_decode_d256(
                                &self.linear,
                                &self.compute_stream,
                                ap,
                                aw,
                                ark_st,
                                ark_sc,
                                st.normed.ptr(),
                                q_raw,
                                k_raw,
                                v_raw,
                                qkv_stride,
                                qkv_stride,
                                fa.q_norm_w.ptr(),
                                fa.k_norm_w.ptr(),
                                st.attn_out_bf16.ptr(),
                                pos0,
                                st.rope_delta,
                                ArkGdnForceMode::Learned,
                                self.ark_threshold_scale,
                                ctrl_ptr,
                            )?;
                        } else if !commit_state {
                            let ark_vb = st.ark_verify_bufs[fi]
                                .as_ref()
                                .ok_or("missing Ark-GDN verify buffers for adapted layer")?;
                            ark_ops.forward_ark_gdn_verify_d256(
                                &self.linear,
                                &self.compute_stream,
                                ap,
                                aw,
                                ark_st,
                                ark_sc,
                                ark_vb,
                                st.normed.ptr(),
                                q_raw,
                                k_raw,
                                v_raw,
                                qkv_stride,
                                qkv_stride,
                                fa.q_norm_w.ptr(),
                                fa.k_norm_w.ptr(),
                                st.attn_out_bf16.ptr(),
                                m,
                                pos0,
                                st.rope_delta,
                                ArkGdnForceMode::Learned,
                                self.ark_threshold_scale,
                                ctrl_ptr,
                            )?;
                        } else {
                            ark_ops.forward_ark_gdn_prefill_chunk_d256(
                                &self.linear,
                                &self.compute_stream,
                                ap,
                                aw,
                                ark_st,
                                ark_sc,
                                st.normed.ptr(),
                                q_raw,
                                k_raw,
                                v_raw,
                                qkv_stride,
                                qkv_stride,
                                fa.q_norm_w.ptr(),
                                fa.k_norm_w.ptr(),
                                mrope_ptr,
                                st.attn_out_bf16.ptr(),
                                m,
                                pos0,
                                st.rope_delta,
                                ArkGdnForceMode::Learned,
                                self.ark_threshold_scale,
                            )?;
                        }
                    } else {
                        let (hot_k, hot_v, hot_cap) = {
                            let kv = st.kv_caches[fi]
                                .as_ref()
                                .ok_or("missing KV cache for non-adapted full_attention layer")?;
                            (kv.hot_k_ptr(), kv.hot_v_ptr(), kv.hot_cap)
                        };
                        if mrope_ptr != 0 {
                            self.ops.qkv_prep_mrope_kv_strided(
                                &self.compute_stream,
                                st.qkv_full_raw.ptr(),
                                st.qkv_full_raw.at(qg_dim * 2),
                                st.qkv_full_raw.at((qg_dim + kv_dim) * 2),
                                fa.q_norm_w.ptr(),
                                fa.k_norm_w.ptr(),
                                mrope_ptr,
                                st.q_rot.ptr(),
                                hot_k,
                                hot_v,
                                m,
                                nh_q,
                                nh_kv,
                                self.cfg.rotary_dim,
                                pos0,
                                hot_cap,
                                self.cfg.rope_theta,
                                eps,
                                qkv_stride,
                                qkv_stride,
                                self.cfg.mrope_section[1],
                                self.cfg.mrope_section[2],
                            )?;
                        } else if packed_depths_ptr != 0 || tree_verify {
                            let depths_ptr = if packed_depths_ptr != 0 {
                                packed_depths_ptr
                            } else {
                                tree_depths_ptr
                            };
                            self.ops.qkv_prep_rope_kv_tree(
                                &self.compute_stream,
                                st.qkv_full_raw.ptr(),
                                st.qkv_full_raw.at(qg_dim * 2),
                                st.qkv_full_raw.at((qg_dim + kv_dim) * 2),
                                fa.q_norm_w.ptr(),
                                fa.k_norm_w.ptr(),
                                st.q_rot.ptr(),
                                hot_k,
                                hot_v,
                                m,
                                nh_q,
                                nh_kv,
                                self.cfg.rotary_dim,
                                pos0,
                                hot_cap,
                                self.cfg.rope_theta,
                                eps,
                                qkv_stride,
                                qkv_stride,
                                ctrl_ptr,
                                st.rope_delta,
                                depths_ptr,
                            )?;
                        } else {
                            self.ops.qkv_prep_rope_kv_strided_ctrl_delta(
                                &self.compute_stream,
                                st.qkv_full_raw.ptr(),
                                st.qkv_full_raw.at(qg_dim * 2),
                                st.qkv_full_raw.at((qg_dim + kv_dim) * 2),
                                fa.q_norm_w.ptr(),
                                fa.k_norm_w.ptr(),
                                st.q_rot.ptr(),
                                hot_k,
                                hot_v,
                                m,
                                nh_q,
                                nh_kv,
                                self.cfg.rotary_dim,
                                pos0,
                                hot_cap,
                                self.cfg.rope_theta,
                                eps,
                                qkv_stride,
                                qkv_stride,
                                ctrl_ptr,
                                st.rope_delta,
                            )?;
                        }
                        self.run_full_attn_kv(
                            st,
                            fi,
                            m,
                            pos0,
                            scale,
                            commit_state,
                            false,
                            ctrl_ptr,
                            solospec_mode,
                            tree_anc_mask_ptr,
                        )?;
                    }
                    fa.o_proj.forward(
                        &self.linear, self.dense_ctx(), &self.compute_stream, st.attn_out_bf16.ptr(), nh_q * 256, st.sub_out_f32.ptr(), d, m, true,
                    )?;
                    if let Some((roff, rcnt)) = lora_span {
                        self.apply_solospec_out_lora(st, l, roff, rcnt)?;
                    }
                }
            }

            // 2c. Residual add + Post-attention zero-centered RMSNorm
            if let Some(t) = t_attn {
                self.compute_stream.synchronize()?;
                if is_lin {
                    self.prof.attn_lin_secs += t.elapsed().as_secs_f64();
                } else {
                    self.prof.attn_full_secs += t.elapsed().as_secs_f64();
                }
            }
            self.ops
                .residual_add_f32(&self.compute_stream, st.x_f32.ptr(), st.sub_out_f32.ptr(), m * d)?;
            self.ops.rmsnorm(
                &self.compute_stream,
                st.x_f32.ptr(),
                self.layers[l].post_attention_layernorm.ptr(),
                st.normed.ptr(),
                m,
                d,
                eps,
                true,
            )?;

            // 2d+2e+2f. Dense SwiGLU MLP or Shared + Routed MoE + residual add
            match &self.layers[l].ffn {
                LayerFfn::Dense { .. } => {
                    let t_ffn = if do_prof {
                        self.compute_stream.synchronize()?;
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let inter = self.cfg.intermediate_size;
                    if let LayerFfn::Dense {
                        gate_up_proj,
                        down_proj,
                    } = &self.layers[l].ffn
                    {
                        gate_up_proj.forward(
                            &self.linear,
                            self.dense_ctx(),
                            &self.compute_stream,
                            st.normed.ptr(),
                            d,
                            st.sh_gu.ptr(),
                            2 * inter,
                            m,
                            false,
                        )?;
                        self.linear.swiglu_split_bf16(
                            &self.compute_stream,
                            st.sh_gu.ptr(),
                            st.sh_act.ptr(),
                            m,
                            inter,
                            0.0,
                        )?;
                        down_proj.forward(
                            &self.linear,
                            self.dense_ctx(),
                            &self.compute_stream,
                            st.sh_act.ptr(),
                            inter,
                            st.sub_out_f32.ptr(),
                            d,
                            m,
                            true,
                        )?;
                    }
                    self.ops.residual_add_f32(
                        &self.compute_stream,
                        st.x_f32.ptr(),
                        st.sub_out_f32.ptr(),
                        m * d,
                    )?;
                    if let Some(t) = t_ffn {
                        self.compute_stream.synchronize()?;
                        self.prof.shared_mlp_secs += t.elapsed().as_secs_f64();
                    }
                }
                LayerFfn::Moe { .. } => {
                    self.run_layer_moe_block(st, l, m, fwd_opts, solospec_mode)?;
                    let ms = st.moe.as_ref().expect("MoE state required");
                    self.ops.moe_residual_add(
                        &self.compute_stream,
                        st.x_f32.ptr(),
                        ms.routed_out_f32.ptr(),
                        ms.sh_out_f32.ptr(),
                        ms.sh_gate_logit.ptr(),
                        m,
                        d,
                    )?;
                }
            }

            // 2g. Optional DFlash / DFlash2 target hidden-state tap capture
            if capture_taps {
                if let (Some(dr), Some(taps)) = (&self.drafter, &st.taps_bf16) {
                    if let Some(slot) = dr.cfg.tap_slot(l) {
                        self.ops.copy_tap_f32_to_bf16(
                            &self.compute_stream,
                            st.x_f32.ptr(),
                            taps.ptr(),
                            m,
                            d,
                            dr.cfg.target_layer_ids.len(),
                            slot,
                        )?;
                    }
                }
            }
        }

        // 3. Optional final norm + lm_head
        if compute_logits_rows > 0 {
            let t_hd = if do_prof {
                self.compute_stream.synchronize()?;
                Some(Instant::now())
            } else {
                None
            };
            let (src_x, n_rows) = if compute_logits_rows == 1 {
                (st.x_f32.at((m - 1) * d * 4), 1usize)
            } else {
                (st.x_f32.ptr(), m)
            };
            self.ops.rmsnorm(
                &self.compute_stream,
                src_x,
                self.final_norm.ptr(),
                st.normed.ptr(),
                n_rows,
                d,
                eps,
                true,
            )?;
            self.lm_head.forward(
                &self.linear,
                self.dense_ctx(),
                &self.compute_stream,
                st.normed.ptr(),
                d,
                st.d_logits.ptr(),
                self.cfg.vocab_size,
                n_rows,
                true,
            )?;
            if let Some(ref ss) = self.solospec {
                match solospec_mode {
                    SoloSpecPassMode::TwoPassDraft { .. } => {
                        self.ops.solospec_mask_logit_f32(
                            &self.compute_stream,
                            st.d_logits.ptr(),
                            n_rows,
                            self.cfg.vocab_size,
                            ss.mask_token_id,
                        )?;
                    }
                    SoloSpecPassMode::OnePassPacked { v_rows, .. } => {
                        // Suppress `mask_token_id` ONLY on redraft rows `[v_rows + 1 .. 2 * v_rows)`.
                        // Verifier rows `0..v_rows` remain 100% unmodified.
                        let d_off = v_rows + 1;
                        let d_cnt = n_rows.saturating_sub(d_off);
                        if d_cnt > 0 {
                            self.ops.solospec_mask_logit_f32(
                                &self.compute_stream,
                                st.d_logits.at(d_off * self.cfg.vocab_size * 4),
                                d_cnt,
                                self.cfg.vocab_size,
                                ss.mask_token_id,
                            )?;
                        }
                    }
                    _ => {}
                }
            }
            if greedy_argmax {
                let argmax_rows = match solospec_mode {
                    SoloSpecPassMode::OnePassPacked {
                        v_rows,
                        tree_verify: true,
                        ..
                    } => v_rows,
                    _ => n_rows,
                };
                self.ops.argmax_f32(
                    &self.compute_stream,
                    st.d_logits.ptr(),
                    st.argmax_part_val.ptr(),
                    st.argmax_part_idx.ptr(),
                    st.d_argmax.ptr(),
                    argmax_rows,
                    self.cfg.vocab_size,
                )?;
            }
            if let Some(t) = t_hd {
                self.compute_stream.synchronize()?;
                self.prof.lm_head_secs += t.elapsed().as_secs_f64();
            }
        }

        // 4. Optional Sparse Draft Attention top-K tile selection + tile_max reset (CUDA-Graph-safe!)
        if solospec_mode.record_tile_max() {
            if let Some(ref p3) = st.solospec_p3 {
                if let (Some(tm), Some(sp)) = (&p3.d_tile_max, &p3.d_sparse_tiles) {
                    let tiered_cold = st.first_kv().is_some_and(|kv| kv.cold_len() > 0);
                    let n_valid_tiles = if tiered_cold {
                        st.first_kv().map_or(0, |kv| kv.cold_len()) / SOLOSPEC_SPARSE_TILE_KEYS
                    } else {
                        pos0.saturating_sub(SOLOSPEC_SPARSE_LOCAL_WIN + SOLOSPEC_SPARSE_TILE_KEYS)
                            / SOLOSPEC_SPARSE_TILE_KEYS
                    };
                    self.ops.select_sparse_tiles(
                        &self.compute_stream,
                        tm.ptr(),
                        sp.ptr(),
                        p3.num_full_kv,
                        p3.nh_kv,
                        p3.max_cold_tiles,
                        p3.sparse_k,
                        n_valid_tiles,
                        SOLOSPEC_SPARSE_LOCAL_WIN,
                        ctrl_ptr,
                        tiered_cold,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Layer-by-Layer Macro-Batch Prefill (`N <= st.pf_macro_batch`, e.g. up to 8192 tokens):
    ///
    /// Processes all `N` tokens layer-by-layer so each layer's Tier-2 RAM / Tier-3 NVMe experts
    /// stream across PCIe ONCE per macro-batch instead of once per 256/512-token chunk (5-8x less
    /// PCIe traffic and 16x bigger M=16 Ampere Tensor Core tiles!). 100% lossless bit-equivalent
    /// math to `forward_chunk`, with zero Tier-1 VRAM eviction and optional DFlash tap ingestion.
    #[allow(clippy::too_many_arguments)]
    fn forward_macro_prefill(
        &mut self,
        st: &mut Qwen35MoeState,
        tokens: &[i32],
        pos0: usize,
        compute_last_logits: bool,
        capture_taps: bool,
        vision_spans: &[VisionEmbedSpan<'_>],
        mrope_base_ptr: CuDevicePtr,
    ) -> Result<(), Box<dyn Error>> {
        let n = tokens.len();
        assert!(n > 0 && n <= st.pf_macro_batch && !self.cfg.is_dense);
        let d = self.cfg.hidden_size;
        let e_cnt = self.cfg.num_experts;
        let top_k = self.cfg.num_experts_per_tok;
        let c_dim = self.cfg.linear_qkv_dim();
        let val_dim = self.cfg.linear_val_dim();
        let nh_k = self.cfg.linear_num_key_heads;
        let nh_v = self.cfg.linear_num_value_heads;
        let nh_q = self.cfg.num_attention_heads;
        let nh_kv = self.cfg.num_key_value_heads;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let sub_chunk = st.max_chunk;

        let (pf_x_ptr, pf_normed_ptr, d_mpicks_ptr, d_mwts_ptr) = {
            let ms = st.moe.as_ref().expect("MoE state required for macro prefill");
            (
                ms.pf_x_dev.as_ref().expect("pf_x_dev allocated").ptr(),
                ms.pf_normed_dev.as_ref().expect("pf_normed_dev allocated").ptr(),
                ms.d_macro_picks.as_ref().expect("d_macro_picks allocated").ptr(),
                ms.d_macro_wts.as_ref().expect("d_macro_wts allocated").ptr(),
            )
        };

        // 1. Gather embeddings for all `N` tokens, splice any vision spans -> GPU `pf_x_dev[N, D]` (FP32)
        {
            let mut h_emb = vec![0.0f32; n * d];
            self.embed.gather_f32(tokens, &mut h_emb);
            splice_vision_embeds_f32(&mut h_emb, pos0, n, d, vision_spans)?;
            unsafe {
                self.compute_stream
                    .htod_async(pf_x_ptr, h_emb.as_ptr() as *const u8, n * d * 4)?;
            }
            self.compute_stream.synchronize()?;
        }

        // Optional host tap store for DFlash / DFlash2 (zero extra VRAM!)
        let n_taps = if capture_taps {
            self.drafter
                .as_ref()
                .map(|dr| dr.cfg.target_layer_ids.len())
                .unwrap_or(0)
        } else {
            0
        };
        let mut tap_slots_host: Vec<Vec<u16>> = if n_taps > 0 {
            (0..n_taps).map(|_| vec![0u16; n * d]).collect()
        } else {
            Vec::new()
        };

        // Reusable expert grouping buckets `[E]` across layers (zero HashMap overhead)
        let mut by_exp: Vec<Vec<(i32, f32)>> = (0..e_cnt).map(|_| Vec::new()).collect();
        let mut vram_exps: Vec<(usize, usize, usize)> = Vec::with_capacity(e_cnt); // (local_pe, global_key, vslot)
        let mut ram_exps: Vec<(usize, usize)> = Vec::with_capacity(e_cnt); // (local_pe, global_key)
        let mut disk_exps: Vec<(usize, usize)> = Vec::with_capacity(e_cnt); // (local_pe, global_key)

        let do_prof = self.prof_enabled;
        let mut prof_phase_a_lin = 0.0f64;
        let mut prof_phase_a_full = 0.0f64;
        let mut prof_phase_b_vram = 0.0f64;
        let mut prof_phase_b_ram = 0.0f64;
        let mut prof_taps = 0.0f64;

        if self.is_ark_gdn() && st.ark_pool_safe_steps < n {
            self.ensure_ark_pool_headroom(st, n)?;
        }

        // 2. Layer-by-layer sweep over all `N` tokens
        for l in 0..self.layers.len() {
            let layer_base = l * e_cnt;
            let is_lin = matches!(&self.layers[l].attn, LayerAttn::Linear(_));
            let t_pa = if do_prof { Some(Instant::now()) } else { None };

            // Phase A: Sub-chunked Attention + Shared MLP + Router across all `N` tokens (ZERO CPU-GPU syncs!)
            let mut s = 0usize;
            while s < n {
                let mut m = (n - s).min(sub_chunk);
                if let LayerAttn::Full(fa) = &self.layers[l].attn {
                    if let Some(kv) = st.kv_caches.get(fa.full_idx).and_then(Option::as_ref) {
                        if let Some(ev_pos) = kv.next_eviction_boundary(pos0 + s) {
                            m = m.min(ev_pos - (pos0 + s));
                        }
                    }
                }
                let x_slice = pf_x_ptr + (s * d * 4) as u64;
                let normed_slice = pf_normed_ptr + (s * d * 2) as u64;
                let picks_slice = d_mpicks_ptr + (s * top_k * 4) as u64;
                let wts_slice = d_mwts_ptr + (s * top_k * 4) as u64;

                // 2a. Input zero-centered RMSNorm -> st.normed[m, D]
                self.ops.rmsnorm(
                    &self.compute_stream,
                    x_slice,
                    self.layers[l].input_layernorm.ptr(),
                    st.normed.ptr(),
                    m,
                    d,
                    eps,
                    true,
                )?;

                // 2b. Linear (GatedDeltaNet) or Full (GQA) Attention
                match &self.layers[l].attn {
                    LayerAttn::Linear(la) => {
                        let li = la.lin_idx;
                        let qkvz_stride = c_dim + val_dim;
                        la.in_proj_qkvz.forward(
                            &self.linear, self.dense_ctx(), &self.compute_stream, st.normed.ptr(), d, st.qkvz_raw.ptr(), qkvz_stride, m, false,
                        )?;
                        self.linear.linear_bf16(
                            &self.compute_stream,
                            st.normed.ptr(),
                            d,
                            la.in_proj_ab.ptr(),
                            st.ab_f32.ptr(),
                            2 * nh_v,
                            m,
                            2 * nh_v,
                            d,
                            true,
                        )?;
                        self.ops.conv1d_silu_strided(
                            &self.compute_stream,
                            st.qkvz_raw.ptr(),
                            la.conv1d_w.ptr(),
                            st.conv_states[li].ptr(),
                            st.qkv_conv.ptr(),
                            m,
                            c_dim,
                            qkvz_stride,
                            true,
                        )?;
                        self.ops.gdn_step_strided(
                            &self.compute_stream,
                            st.qkv_conv.ptr(),
                            st.ab_f32.ptr(),
                            st.ab_f32.at(nh_v * 4),
                            la.a_log.ptr(),
                            la.dt_bias.ptr(),
                            st.gdn_states[li].ptr(),
                            st.gdn_states[li].ptr(),
                            st.gdn_out_f32.ptr(),
                            m,
                            nh_k,
                            nh_v,
                            2 * nh_v,
                        )?;
                        self.ops.rmsnorm_gated_strided(
                            &self.compute_stream,
                            st.gdn_out_f32.ptr(),
                            st.qkvz_raw.at(c_dim * 2),
                            la.norm_w.ptr(),
                            st.attn_out_bf16.ptr(),
                            m * nh_v,
                            nh_v,
                            qkvz_stride,
                            eps,
                        )?;
                        la.out_proj.forward(
                            &self.linear, self.dense_ctx(), &self.compute_stream, st.attn_out_bf16.ptr(), val_dim, st.sub_out_f32.ptr(), d, m, true,
                        )?;
                    }
                    LayerAttn::Full(fa) => {
                        let fi = fa.full_idx;
                        let qg_dim = nh_q * 512;
                        let kv_dim = nh_kv * 256;
                        let qkv_stride = qg_dim + 2 * kv_dim;
                        fa.qkv_proj.forward(
                            &self.linear, self.dense_ctx(), &self.compute_stream, st.normed.ptr(), d, st.qkv_full_raw.ptr(), qkv_stride, m, false,
                        )?;
                        if let (Some(ark_ops), Some(ap), Some(ark_sc), Some(aw), Some(ark_st)) = (
                            &self.ark_ops,
                            &self.ark_params,
                            &st.ark_scratch,
                            self.ark_weights.get(fi).and_then(Option::as_ref),
                            st.ark_states.get(fi).and_then(Option::as_ref),
                        ) {
                            let q_raw = st.qkv_full_raw.ptr();
                            let k_raw = st.qkv_full_raw.at(qg_dim * 2);
                            let v_raw = st.qkv_full_raw.at((qg_dim + kv_dim) * 2);
                            let mrope_slice = if mrope_base_ptr != 0 {
                                mrope_base_ptr + (s * 3 * 4) as u64
                            } else {
                                0
                            };
                            ark_ops.forward_ark_gdn_prefill_chunk_d256(
                                &self.linear,
                                &self.compute_stream,
                                ap,
                                aw,
                                ark_st,
                                ark_sc,
                                st.normed.ptr(),
                                q_raw,
                                k_raw,
                                v_raw,
                                qkv_stride,
                                qkv_stride,
                                fa.q_norm_w.ptr(),
                                fa.k_norm_w.ptr(),
                                mrope_slice,
                                st.attn_out_bf16.ptr(),
                                m,
                                pos0 + s,
                                st.rope_delta,
                                ArkGdnForceMode::Learned,
                                self.ark_threshold_scale,
                            )?;
                        } else {
                            let (hot_k, hot_v, hot_cap) = {
                                let kv = st.kv_caches[fi]
                                    .as_ref()
                                    .ok_or("missing KV cache for non-adapted full_attention layer")?;
                                (kv.hot_k_ptr(), kv.hot_v_ptr(), kv.hot_cap)
                            };
                            if mrope_base_ptr != 0 {
                                self.ops.qkv_prep_mrope_kv_strided(
                                    &self.compute_stream,
                                    st.qkv_full_raw.ptr(),
                                    st.qkv_full_raw.at(qg_dim * 2),
                                    st.qkv_full_raw.at((qg_dim + kv_dim) * 2),
                                    fa.q_norm_w.ptr(),
                                    fa.k_norm_w.ptr(),
                                    mrope_base_ptr + (s * 3 * 4) as u64,
                                    st.q_rot.ptr(),
                                    hot_k,
                                    hot_v,
                                    m,
                                    nh_q,
                                    nh_kv,
                                    self.cfg.rotary_dim,
                                    pos0 + s,
                                    hot_cap,
                                    self.cfg.rope_theta,
                                    eps,
                                    qkv_stride,
                                    qkv_stride,
                                    self.cfg.mrope_section[1],
                                    self.cfg.mrope_section[2],
                                )?;
                            } else {
                                self.ops.qkv_prep_rope_kv_strided_ctrl_delta(
                                    &self.compute_stream,
                                    st.qkv_full_raw.ptr(),
                                    st.qkv_full_raw.at(qg_dim * 2),
                                    st.qkv_full_raw.at((qg_dim + kv_dim) * 2),
                                    fa.q_norm_w.ptr(),
                                    fa.k_norm_w.ptr(),
                                    st.q_rot.ptr(),
                                    hot_k,
                                    hot_v,
                                    m,
                                    nh_q,
                                    nh_kv,
                                    self.cfg.rotary_dim,
                                    pos0 + s,
                                    hot_cap,
                                    self.cfg.rope_theta,
                                    eps,
                                    qkv_stride,
                                    qkv_stride,
                                    0,
                                    st.rope_delta,
                                )?;
                            }
                            self.run_full_attn_kv(st, fi, m, pos0 + s, scale, true, true, 0, SoloSpecPassMode::Normal, 0)?;
                        }
                        fa.o_proj.forward(
                            &self.linear, self.dense_ctx(), &self.compute_stream, st.attn_out_bf16.ptr(), nh_q * 256, st.sub_out_f32.ptr(), d, m, true,
                        )?;
                    }
                }

                // 2c. Residual add + Post-attention RMSNorm directly into `pf_normed_dev[s..s+m, D]`
                self.ops
                    .residual_add_f32(&self.compute_stream, x_slice, st.sub_out_f32.ptr(), m * d)?;
                self.ops.rmsnorm(
                    &self.compute_stream,
                    x_slice,
                    self.layers[l].post_attention_layernorm.ptr(),
                    normed_slice,
                    m,
                    d,
                    eps,
                    true,
                )?;

                // 2d. Shared expert MLP + fold `sigmoid(gate) * shared` directly into `pf_x_dev[s..s+m, D]`
                self.run_layer_shared_mlp_ptr(st, l, normed_slice, m, false)?;
                let router_shgate_ptr = match &self.layers[l].ffn {
                    LayerFfn::Moe { router_shgate_w, .. } => router_shgate_w.ptr(),
                    LayerFfn::Dense { .. } => unreachable!("macro prefill called on dense layer"),
                };
                {
                    let ms = st.moe.as_ref().unwrap();
                    self.ops.shared_residual_add(
                        &self.compute_stream,
                        x_slice,
                        ms.sh_out_f32.ptr(),
                        ms.sh_gate_logit.ptr(),
                        m,
                        d,
                    )?;

                    // 2e. Router logits + FP32 Softmax Top-K directly into `d_macro_picks/wts[s..s+m]`
                    self.linear.linear_bf16(
                        &self.compute_stream,
                        normed_slice,
                        d,
                        router_shgate_ptr,
                        ms.router_logits.ptr(),
                        e_cnt,
                        m,
                        e_cnt,
                        d,
                        true,
                    )?;
                    if let Some(ref d_mask) = self.d_live_mask {
                        self.ops.mask_router_logits(
                            &self.compute_stream,
                            ms.router_logits.ptr(),
                            d_mask.at(l * e_cnt),
                            m,
                            e_cnt,
                            e_cnt,
                        )?;
                    }
                    self.ops.softmax_topk_calibrated(
                        &self.compute_stream,
                        ms.router_logits.ptr(),
                        picks_slice,
                        wts_slice,
                        m,
                        e_cnt,
                        top_k,
                        self.moe_norm_k,
                    )?;
                }

                s += m;
            }

            // Copy all `N * top_k` router assignments to pinned host RAM (ONE sync per layer!)
            let p_cnt = n * top_k;
            {
                let ms = st.moe.as_mut().unwrap();
                let h_picks = ms.h_macro_picks.as_mut().expect("h_macro_picks allocated");
                let h_wts = ms.h_macro_wts.as_mut().expect("h_macro_wts allocated");
                unsafe {
                    self.compute_stream
                        .dtoh_async(h_picks.as_mut_ptr(), d_mpicks_ptr, p_cnt * 4)?;
                    self.compute_stream
                        .dtoh_async(h_wts.as_mut_ptr(), d_mwts_ptr, p_cnt * 4)?;
                }
            }
            self.compute_stream.synchronize()?;
            if let Some(t) = t_pa {
                let dt = t.elapsed().as_secs_f64();
                if is_lin {
                    prof_phase_a_lin += dt;
                } else {
                    prof_phase_a_full += dt;
                }
            }

            // Phase B: Expert-Major Flat-Tile Routed MoE across all `N` tokens (accumulates directly into `pf_x_dev`!)
            for v in &mut by_exp {
                v.clear();
            }
            {
                let ms = st.moe.as_mut().unwrap();
                let picks = &ms.h_macro_picks.as_mut().unwrap().as_i32_mut()[..p_cnt];
                let wts = &ms.h_macro_wts.as_mut().unwrap().as_f32_mut()[..p_cnt];
                let keep_zero_w = self.reap_profile.is_some();
                for r in 0..n {
                    for k in 0..top_k {
                        let pe = picks[r * top_k + k];
                        let w = wts[r * top_k + k];
                        if pe >= 0 && (pe as usize) < e_cnt && (w != 0.0 || keep_zero_w) {
                            by_exp[pe as usize].push((r as i32, w));
                        }
                    }
                }
            }

            vram_exps.clear();
            ram_exps.clear();
            disk_exps.clear();
            {
                let mr = self.moe.as_mut().unwrap();
                for pe in 0..e_cnt {
                    let cnt = by_exp[pe].len();
                    if cnt == 0 {
                        continue;
                    }
                    let key = layer_base + pe;
                    if key < mr.pool.zipf_hits.len() {
                        mr.pool.zipf_hits[key] += cnt as u64;
                    }
                    if let Some(vslot) = mr.pool.vram_cache.peek(key) {
                        vram_exps.push((pe, key, vslot));
                    } else if mr.pool.ram_cache.peek(key).is_some() {
                        ram_exps.push((pe, key));
                    } else {
                        disk_exps.push((pe, key));
                    }
                }
            }

            let mut wave_idx = 0usize;

            // Wave 0: All VRAM-resident experts (sub-waved cleanly across `pf_sc.max_pairs`)
            let t_w0 = if do_prof { Some(Instant::now()) } else { None };
            if !vram_exps.is_empty() {
                let vram_view = {
                    let mr = self.moe.as_mut().unwrap();
                    if !self.all_experts_in_vram {
                        let vram_keys: Vec<(usize, usize)> =
                            vram_exps.iter().map(|&(_, key, vslot)| (key, vslot)).collect();
                        mr.pool
                            .pf_sync_vram_scales(&self.compute_stream, &vram_keys, &mut mr.scales)?;
                    }
                    mr.pool.record_pf_vram_hits(vram_exps.len());
                    Self::vram_view_for(mr, &self.cfg)
                };
                let items: Vec<(i32, usize, &[(i32, f32)])> = vram_exps
                    .iter()
                    .map(|&(pe, key, vslot)| (vslot as i32, key, by_exp[pe].as_slice()))
                    .collect();
                let ms = st.moe.as_mut().unwrap();
                self.run_prefill_exps_subwaved(
                    &vram_view,
                    &mut ms.pf_sc,
                    &mut wave_idx,
                    pf_normed_ptr,
                    pf_x_ptr,
                    &items,
                )?;
            }
            if let Some(t) = t_w0 {
                self.compute_stream.synchronize()?;
                prof_phase_b_vram += t.elapsed().as_secs_f64();
            }

            // Waves 1..K: Double-buffered 8-slot `pf_stage` streaming for Tier-2 RAM hits, then Tier-3 NVMe misses
            let t_wr = if do_prof { Some(Instant::now()) } else { None };
            if !ram_exps.is_empty() || !disk_exps.is_empty() {
                let stage_view = {
                    let mr = self.moe.as_mut().unwrap();
                    mr.pool.pf_begin(&self.compute_stream)?;
                    Self::stage_view_for(mr, &self.cfg)
                };
                let mut stage_idx = 0usize;

                // Tier-2 RAM hits (zero NVMe, overlapped copy_stream HtoD + compute_stream Tensor Cores!)
                for chunk in ram_exps.chunks(8) {
                    let buf = stage_idx & 1;
                    let keys: Vec<usize> = chunk.iter().map(|&(_, k)| k).collect();
                    {
                        let mr = self.moe.as_mut().unwrap();
                        mr.pool.pf_stage_htod_wave(
                            &self.compute_stream,
                            buf,
                            &keys,
                            true,
                            &mr.scales,
                        )?;
                    }
                    let slot_base = buf * 8;
                    let items: Vec<(i32, usize, &[(i32, f32)])> = chunk
                        .iter()
                        .enumerate()
                        .map(|(i, &(pe, key))| ((slot_base + i) as i32, key, by_exp[pe].as_slice()))
                        .collect();
                    {
                        let ms = st.moe.as_mut().unwrap();
                        self.run_prefill_exps_subwaved(
                            &stage_view,
                            &mut ms.pf_sc,
                            &mut wave_idx,
                            pf_normed_ptr,
                            pf_x_ptr,
                            &items,
                        )?;
                    }
                    self.moe.as_mut().unwrap().pool.pf_mark_wave_compute_done(&self.compute_stream, buf)?;
                    stage_idx += 1;
                }

                // Tier-3 NVMe misses (sequential file-offset order + double-buffered NVMe read-ahead overlap!)
                if !disk_exps.is_empty() {
                    {
                        let mr = self.moe.as_ref().unwrap();
                        disk_exps.sort_unstable_by_key(|&(_, k)| mr.pool.catalog.entries[k].components[0].offset);
                    }
                    let disk_chunks: Vec<&[(usize, usize)]> = disk_exps.chunks(8).collect();
                    let first_keys: Vec<usize> = disk_chunks[0].iter().map(|&(_, k)| k).collect();
                    self.moe.as_mut().unwrap().pool.pf_submit_nvme_wave(stage_idx & 1, &first_keys)?;
                    for (ci, chunk) in disk_chunks.iter().enumerate() {
                        let buf = stage_idx & 1;
                        let keys: Vec<usize> = chunk.iter().map(|&(_, k)| k).collect();
                        {
                            let mr = self.moe.as_mut().unwrap();
                            mr.pool.pf_reap_nvme_wave()?;
                            mr.pool.pf_stage_htod_wave(
                                &self.compute_stream,
                                buf,
                                &keys,
                                false,
                                &mr.scales,
                            )?;
                            if ci + 1 < disk_chunks.len() {
                                let next_keys: Vec<usize> =
                                    disk_chunks[ci + 1].iter().map(|&(_, k)| k).collect();
                                mr.pool.pf_submit_nvme_wave((stage_idx + 1) & 1, &next_keys)?;
                            }
                        }
                        let slot_base = buf * 8;
                        let items: Vec<(i32, usize, &[(i32, f32)])> = chunk
                            .iter()
                            .enumerate()
                            .map(|(i, &(pe, key))| ((slot_base + i) as i32, key, by_exp[pe].as_slice()))
                            .collect();
                        {
                            let ms = st.moe.as_mut().unwrap();
                            self.run_prefill_exps_subwaved(
                                &stage_view,
                                &mut ms.pf_sc,
                                &mut wave_idx,
                                pf_normed_ptr,
                                pf_x_ptr,
                                &items,
                            )?;
                        }
                        self.moe.as_mut().unwrap().pool.pf_mark_wave_compute_done(&self.compute_stream, buf)?;
                        stage_idx += 1;
                    }
                }
                self.moe.as_mut().unwrap().pool.pf_end()?;
            }
            if let Some(t) = t_wr {
                self.compute_stream.synchronize()?;
                prof_phase_b_ram += t.elapsed().as_secs_f64();
            }

            // Capture DFlash / DFlash2 target hidden-state tap into host RAM (0 extra VRAM!)
            let t_tp = if do_prof { Some(Instant::now()) } else { None };
            if n_taps > 0 {
                if let Some(slot) = self.drafter.as_ref().and_then(|dr| dr.cfg.tap_slot(l)) {
                    self.ops
                        .f32_to_bf16(&self.compute_stream, pf_x_ptr, pf_normed_ptr, n * d)?;
                    unsafe {
                        self.compute_stream.dtoh_async(
                            tap_slots_host[slot].as_mut_ptr() as *mut u8,
                            pf_normed_ptr,
                            n * d * 2,
                        )?;
                    }
                    self.compute_stream.synchronize()?;
                }
            }
            if let Some(t) = t_tp {
                prof_taps += t.elapsed().as_secs_f64();
            }
        }
        if let Some(ref mut profile) = self.reap_profile {
            profile.add_tokens(n as u64);
        }

        // 3. Optional final norm + lm_head on the last token row `n - 1`
        if compute_last_logits {
            self.ops.rmsnorm(
                &self.compute_stream,
                pf_x_ptr + ((n - 1) * d * 4) as u64,
                self.final_norm.ptr(),
                st.normed.ptr(),
                1,
                d,
                eps,
                true,
            )?;
            self.lm_head.forward(
                &self.linear,
                self.dense_ctx(),
                &self.compute_stream,
                st.normed.ptr(),
                d,
                st.d_logits.ptr(),
                self.cfg.vocab_size,
                1,
                true,
            )?;
            unsafe {
                self.compute_stream.dtoh_async(
                    st.h_logits.as_mut_ptr(),
                    st.d_logits.ptr(),
                    self.cfg.vocab_size * 4,
                )?;
            }
        }

        // 4. Ingest captured target taps into DFlash / DFlash2 drafter KV rings in `sub_chunk` slices
        if n_taps > 0 {
            if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                let taps_ptr = taps.ptr();
                let concat_d = n_taps * d;
                let mut interleaved = vec![0u16; sub_chunk * concat_d];
                let mut off = 0usize;
                while off < n {
                    let cur = (n - off).min(sub_chunk);
                    for r in 0..cur {
                        let dst_row = r * concat_d;
                        let src_row = (off + r) * d;
                        for t in 0..n_taps {
                            interleaved[dst_row + t * d..dst_row + (t + 1) * d]
                                .copy_from_slice(&tap_slots_host[t][src_row..src_row + d]);
                        }
                    }
                    unsafe {
                        self.compute_stream.htod_async(
                            taps_ptr,
                            interleaved.as_ptr() as *const u8,
                            cur * concat_d * 2,
                        )?;
                    }
                    dr.ingest_taps(
                        &self.compute_stream,
                        &self.linear,
                        taps_ptr,
                        cur,
                        pos0 + off,
                        self.ark_params.is_none().then_some(&mut st.drafter_ctx_log),
                    )?;
                    self.compute_stream.synchronize()?;
                    off += cur;
                }
            }
        }
        if do_prof {
            eprintln!(
                "[qwen35 macro_prefill prof] n={n} pos0={pos0} | phaseA_lin={:.2}s phaseA_full={:.2}s moe_vram={:.2}s moe_ram_disk={:.2}s taps={:.2}s",
                prof_phase_a_lin, prof_phase_a_full, prof_phase_b_vram, prof_phase_b_ram, prof_taps,
            );
        }

        if self.is_ark_gdn() {
            st.ark_pool_safe_steps = st.ark_pool_safe_steps.saturating_sub(n);
        }

        Ok(())
    }

    /// Commit `accept_len` (`1..=B`) accepted speculative draft tokens into live `conv_state` & `gdn_state` (and Ark-GDN state when active).
    pub fn commit_verify(
        &mut self,
        st: &mut Qwen35MoeState,
        accepted_tokens: &[i32],
    ) -> Result<(), Box<dyn Error>> {
        let accept_len = accepted_tokens.len();
        if accept_len == 0 {
            return Ok(());
        }
        if self.is_ark_gdn() && st.ark_pool_safe_steps < accept_len {
            self.ensure_ark_pool_headroom(st, accept_len.max(64))?;
        }
        let c_dim = self.cfg.linear_qkv_dim();
        let val_dim = self.cfg.linear_val_dim();
        let qkvz_stride = c_dim + val_dim;
        let nh_k = self.cfg.linear_num_key_heads;
        let nh_v = self.cfg.linear_num_value_heads;
        let num_lin = st.conv_states.len();
        let use_hs = hybridspec_enabled() && num_lin > 0;
        let use_wy = use_hs && hybridspec_wy_enabled();
        let gdn_descs_ptr = if use_hs {
            self.ensure_gdn_commit_descs(st)?
        } else {
            0
        };
        if self.graphs_enabled {
            let cctrl = st.h_commit_ctrl.as_i32_mut();
            cctrl[0] = st.pos as i32;
            cctrl[4] = accept_len as i32;
            unsafe {
                self.compute_stream
                    .htod_async(st.d_commit_ctrl.ptr(), st.h_commit_ctrl.as_ptr(), 32)?;
            }
            if st.commit_graph.as_ref().is_none_or(|(hs, wy, _)| *hs != use_hs || *wy != use_wy) {
                let ctrl_ptr = st.d_commit_ctrl.ptr();
                self.compute_stream.begin_capture()?;
                let cap_res: Result<(), Box<dyn Error>> = (|| {
                    if use_hs {
                        self.ops.conv1d_commit_multi(
                            &self.compute_stream,
                            gdn_descs_ptr,
                            num_lin,
                            accept_len,
                            c_dim,
                            qkvz_stride,
                            ctrl_ptr,
                        )?;
                        if use_wy {
                            self.ops.gdn_commit_wy_multi(
                                &self.compute_stream,
                                gdn_descs_ptr,
                                num_lin,
                                accept_len,
                                nh_k,
                                nh_v,
                                2 * nh_v,
                                ctrl_ptr,
                            )?;
                        } else {
                            self.ops.gdn_commit_exact_multi(
                                &self.compute_stream,
                                gdn_descs_ptr,
                                num_lin,
                                accept_len,
                                nh_k,
                                nh_v,
                                2 * nh_v,
                                ctrl_ptr,
                            )?;
                        }
                    }
                    for layer in &self.layers {
                        match &layer.attn {
                            LayerAttn::Linear(la) => {
                                if !use_hs {
                                    let li = la.lin_idx;
                                    self.ops.conv1d_commit_strided_ctrl(
                                        &self.compute_stream,
                                        st.verify_qkvz[li].ptr(),
                                        st.conv_states[li].ptr(),
                                        accept_len,
                                        c_dim,
                                        qkvz_stride,
                                        ctrl_ptr,
                                    )?;
                                    self.ops.gdn_step_strided_ctrl(
                                        &self.compute_stream,
                                        st.verify_qkv_conv[li].ptr(),
                                        st.verify_ab[li].ptr(),
                                        st.verify_ab[li].at(nh_v * 4),
                                        la.a_log.ptr(),
                                        la.dt_bias.ptr(),
                                        st.gdn_states[li].ptr(),
                                        st.gdn_states[li].ptr(),
                                        0,
                                        accept_len,
                                        nh_k,
                                        nh_v,
                                        2 * nh_v,
                                        ctrl_ptr,
                                    )?;
                                }
                            }
                            LayerAttn::Full(fa) => {
                                let fi = fa.full_idx;
                                if let (
                                    Some(ark_ops),
                                    Some(ap),
                                    Some(ark_sc),
                                    Some(aw),
                                    Some(ark_st),
                                    Some(ark_vb),
                                ) = (
                                    &self.ark_ops,
                                    &self.ark_params,
                                    &st.ark_scratch,
                                    self.ark_weights.get(fi).and_then(Option::as_ref),
                                    st.ark_states.get(fi).and_then(Option::as_ref),
                                    st.ark_verify_bufs.get(fi).and_then(Option::as_ref),
                                ) {
                                    ark_ops.commit_ark_gdn_verify_d256(
                                        &self.compute_stream,
                                        ap,
                                        aw,
                                        ark_st,
                                        ark_sc,
                                        ark_vb,
                                        accept_len,
                                        st.pos,
                                        ArkGdnForceMode::Learned,
                                        self.ark_threshold_scale,
                                        ctrl_ptr,
                                    )?;
                                }
                            }
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = cap_res {
                    self.compute_stream.abort_capture();
                    return Err(e);
                }
                st.commit_graph = Some((use_hs, use_wy, self.compute_stream.end_capture_instantiate()?));
            }
            st.commit_graph.as_ref().unwrap().2.launch(&self.compute_stream)?;
        } else {
            if use_hs {
                self.ops.conv1d_commit_multi(
                    &self.compute_stream,
                    gdn_descs_ptr,
                    num_lin,
                    accept_len,
                    c_dim,
                    qkvz_stride,
                    0,
                )?;
                if use_wy {
                    self.ops.gdn_commit_wy_multi(
                        &self.compute_stream,
                        gdn_descs_ptr,
                        num_lin,
                        accept_len,
                        nh_k,
                        nh_v,
                        2 * nh_v,
                        0,
                    )?;
                } else {
                    self.ops.gdn_commit_exact_multi(
                        &self.compute_stream,
                        gdn_descs_ptr,
                        num_lin,
                        accept_len,
                        nh_k,
                        nh_v,
                        2 * nh_v,
                        0,
                    )?;
                }
            }
            for layer in &self.layers {
                match &layer.attn {
                    LayerAttn::Linear(la) => {
                        if !use_hs {
                            let li = la.lin_idx;
                            self.ops.conv1d_commit_strided(
                                &self.compute_stream,
                                st.verify_qkvz[li].ptr(),
                                st.conv_states[li].ptr(),
                                accept_len,
                                c_dim,
                                qkvz_stride,
                            )?;
                            self.ops.gdn_step_strided(
                                &self.compute_stream,
                                st.verify_qkv_conv[li].ptr(),
                                st.verify_ab[li].ptr(),
                                st.verify_ab[li].at(nh_v * 4),
                                la.a_log.ptr(),
                                la.dt_bias.ptr(),
                                st.gdn_states[li].ptr(),
                                st.gdn_states[li].ptr(),
                                0,
                                accept_len,
                                nh_k,
                                nh_v,
                                2 * nh_v,
                            )?;
                        }
                    }
                    LayerAttn::Full(fa) => {
                        let fi = fa.full_idx;
                        if let (
                            Some(ark_ops),
                            Some(ap),
                            Some(ark_sc),
                            Some(aw),
                            Some(ark_st),
                            Some(ark_vb),
                        ) = (
                            &self.ark_ops,
                            &self.ark_params,
                            &st.ark_scratch,
                            self.ark_weights.get(fi).and_then(Option::as_ref),
                            st.ark_states.get(fi).and_then(Option::as_ref),
                            st.ark_verify_bufs.get(fi).and_then(Option::as_ref),
                        ) {
                            ark_ops.commit_ark_gdn_verify_d256(
                                &self.compute_stream,
                                ap,
                                aw,
                                ark_st,
                                ark_sc,
                                ark_vb,
                                accept_len,
                                st.pos,
                                ArkGdnForceMode::Learned,
                                self.ark_threshold_scale,
                                0,
                            )?;
                        }
                    }
                }
            }
        }
        let prev_pos = st.pos;
        st.pos += accept_len;
        if self.is_ark_gdn() {
            st.ark_pool_safe_steps = st.ark_pool_safe_steps.saturating_sub(accept_len);
        }
        for kv in st.kv_caches.iter_mut().flatten() {
            kv.on_kv_written(&self.tkv, &self.compute_stream, prev_pos, accept_len)?;
            kv.maybe_evict(&self.tkv, &self.compute_stream, st.pos)?;
        }
        st.live_tokens.extend_from_slice(accepted_tokens);
        Ok(())
    }

    fn ensure_gdn_commit_descs(
        &self,
        st: &mut Qwen35MoeState,
    ) -> Result<CuDevicePtr, Box<dyn Error>> {
        let num_lin = st.conv_states.len();
        if num_lin == 0 {
            return Ok(0);
        }
        let nh_v = self.cfg.linear_num_value_heads;
        let model_key = self.layers.as_ptr() as usize;
        let needs_init = match &st.d_gdn_commit_descs {
            Some((k, _)) => *k != model_key,
            None => true,
        };
        if needs_init {
            let mut descs = vec![GdnCommitLayerDesc::default(); num_lin];
            for layer in &self.layers {
                if let LayerAttn::Linear(la) = &layer.attn {
                    let li = la.lin_idx;
                    descs[li] = GdnCommitLayerDesc {
                        qkv_raw: st.verify_qkvz[li].ptr(),
                        conv_state: st.conv_states[li].ptr(),
                        qkv_conv: st.verify_qkv_conv[li].ptr(),
                        a_f32: st.verify_ab[li].ptr(),
                        b_f32: st.verify_ab[li].at(nh_v * 4),
                        a_log: la.a_log.ptr(),
                        dt_bias: la.dt_bias.ptr(),
                        s_io: st.gdn_states[li].ptr(),
                    };
                }
            }
            let bytes = descs.len() * std::mem::size_of::<GdnCommitLayerDesc>();
            let d_buf = self.ctx.alloc_device(bytes)?;
            unsafe {
                self.compute_stream
                    .htod_async(d_buf.ptr(), descs.as_ptr() as *const u8, bytes)?;
            }
            self.compute_stream.synchronize()?;
            st.d_gdn_commit_descs = Some((model_key, d_buf));
            st.commit_graph = None;
        }
        Ok(st.d_gdn_commit_descs.as_ref().unwrap().1.ptr())
    }

    /// Compact accepted tree verify rows (`accepted_nodes[0..L] -> 0..L`) in-place across all
    /// linear verify buffers and Full-Attention KV rings, then commit via `commit_verify`.
    fn commit_verify_tree(
        &mut self,
        st: &mut Qwen35MoeState,
        accepted_tokens: &[i32],
        accepted_nodes: &[i32],
    ) -> Result<(), Box<dyn Error>> {
        let accept_len = accepted_tokens.len();
        assert_eq!(accept_len, accepted_nodes.len());
        if accept_len == 0 {
            return Ok(());
        }
        let needs_compact = accept_len > 1
            && accepted_nodes
                .iter()
                .enumerate()
                .any(|(k, &n)| n != k as i32);
        if needs_compact {
            let num_lin = st.conv_states.len();
            let gdn_descs_ptr = self.ensure_gdn_commit_descs(st)?;
            let c_dim = self.cfg.linear_qkv_dim();
            let val_dim = self.cfg.linear_val_dim();
            let qkvz_stride = c_dim + val_dim;
            let nh_v = self.cfg.linear_num_value_heads;
            let nh_kv = self.cfg.num_key_value_heads;
            let hot_cap = st.first_kv().map_or(0, |kv| kv.hot_cap);
            let pos0 = st.pos;
            let (d_acc_ptr, d_k_ptrs, d_v_ptrs, num_full_kv) = {
                let ws = st
                    .litetree
                    .as_ref()
                    .ok_or("missing LiteTreeWorkspace for commit_verify_tree")?;
                (
                    ws.d_accepted_nodes.ptr(),
                    ws.d_full_k_ptrs.ptr(),
                    ws.d_full_v_ptrs.ptr(),
                    ws.num_full_kv,
                )
            };
            unsafe {
                self.compute_stream.htod_async(
                    d_acc_ptr,
                    accepted_nodes.as_ptr() as *const u8,
                    accept_len * 4,
                )?;
            }
            if num_lin > 0 {
                self.ops.gather_tree_verify_multi(
                    &self.compute_stream,
                    gdn_descs_ptr,
                    d_acc_ptr,
                    num_lin,
                    accept_len,
                    qkvz_stride,
                    c_dim,
                    2 * nh_v,
                )?;
            }
            if num_full_kv > 0 {
                self.ops.kv_compact_tree(
                    &self.compute_stream,
                    d_k_ptrs,
                    d_v_ptrs,
                    d_acc_ptr,
                    num_full_kv,
                    accept_len,
                    pos0,
                    hot_cap,
                    nh_kv,
                )?;
            }
        }
        self.commit_verify(st, accepted_tokens)
    }

    /// Prefill `prompt_tokens` leveraging live GPU state, Host-RAM snapshots, and optional NVMe
    /// disk prefix cache, returning `(first_logits, cached_tokens, loaded_from_disk)`.
    pub fn prefill_cached(
        &mut self,
        st: &mut Qwen35MoeState,
        prompt_tokens: &[i32],
        vision_spans: &[VisionEmbedSpan<'_>],
    ) -> Result<(Vec<f32>, usize, bool), Box<dyn Error>> {
        if prompt_tokens.is_empty() {
            return Err("empty prompt_tokens".into());
        }
        if prompt_tokens.len() >= st.max_ctx {
            return Err(format!(
                "prompt length {} >= max_ctx {}",
                prompt_tokens.len(),
                st.max_ctx
            )
            .into());
        }
        validate_vision_spans(prompt_tokens.len(), self.cfg.hidden_size, vision_spans)?;

        // Wrap all post-validation mutations so ANY CUDA error (snapshot restore, drafter ingest,
        // mid-prefill chunk failure, synchronize, or snapshot save) invalidates live state before
        // returning, preventing partially updated GPU KV/GDN/conv state from ever being reused.
        let res = (|| -> Result<(Vec<f32>, usize, bool), Box<dyn Error>> {
            let has_dr = self.drafter.is_some();
            let req_vision_keys: Vec<VisionSpanKey> =
                vision_spans.iter().map(VisionSpanKey::from_span).collect();
            // Compare live GPU state, RAM snapshots, and NVMe disk snapshots (tie preference: Live > RAM > Disk).
            let mut best_cached = 0usize;
            let mut best_snap: Option<usize> = None;
            let mut live_exact = false;

            if self.reap_profile.is_none()
                && st.prefix_cache_slots > 0
                && st.live_is_exact
                && !st.live_tokens.is_empty()
                && st.live_tokens.len() <= prompt_tokens.len()
                && prompt_tokens.starts_with(&st.live_tokens)
                && vision_prefix_keys_compatible(
                    st.live_tokens.len(),
                    &st.live_vision,
                    &req_vision_keys,
                )
            {
                let live_usable = st.live_tokens.len() < prompt_tokens.len()
                    || (st.live_logits.is_some() && st.live_logits_tokens == prompt_tokens);
                if live_usable {
                    best_cached = st.live_tokens.len();
                    live_exact = true;
                }
            }
            if self.reap_profile.is_none() {
                for (idx, snap) in st.snapshots.iter().enumerate() {
                    let n = snap.tokens.len();
                    let usable = n < prompt_tokens.len()
                        || (n == prompt_tokens.len() && snap.last_logits.is_some());
                    if usable
                        && n > best_cached
                        && prompt_tokens.starts_with(&snap.tokens)
                        && vision_prefix_keys_compatible(n, &snap.vision_spans, &req_vision_keys)
                    {
                        best_cached = n;
                        best_snap = Some(idx);
                        live_exact = false;
                    }
                }
            }
            let disk_best = if self.reap_profile.is_none() {
                st.prefix_disk.as_ref().and_then(|d| {
                    d.find_best_keys(
                        prompt_tokens,
                        &req_vision_keys,
                        st.max_ctx.saturating_sub(1),
                        true,
                    )
                })
            } else {
                None
            };
            let disk_len = disk_best.map_or(0, |(_, n)| n);

            let mut restored_logits = None;
            let mut from_disk = false;
            if disk_len > best_cached {
                let (d_idx, _) = disk_best.unwrap();
                let t_disk = Instant::now();
                let load_res = st
                    .prefix_disk
                    .as_mut()
                    .unwrap()
                    .load_stream(d_idx, read_qwen_snapshot_payload);
                match load_res {
                    Ok((meta, body)) => {
                        let snap = PrefixSnapshot {
                            tokens: meta.tokens,
                            vision_spans: meta.vision_spans,
                            rope_delta: body.rope_delta,
                            conv_states: body.conv_states,
                            gdn_states: body.gdn_states,
                            kv_caches: body.kv_caches,
                            drafter_ctx: body.drafter_ctx,
                            drafter_from_pos: body.drafter_from_pos,
                            last_logits: body.last_logits,
                        };
                        if let Err(v_err) = st.validate_snapshot(&self.cfg, has_dr, &snap) {
                            eprintln!(
                                "[prefix-disk] warning: ignoring invalid Qwen snapshot: {v_err}"
                            );
                            if let Some(d) = st.prefix_disk.as_mut() {
                                d.drop_entry(d_idx);
                            }
                        } else if snap.tokens.len() == prompt_tokens.len()
                            && snap.last_logits.is_none()
                        {
                            eprintln!(
                                "[prefix-disk] warning: exact-length Qwen snapshot missing logits on disk; falling back"
                            );
                            if let Some(d) = st.prefix_disk.as_mut() {
                                d.set_entry_has_logits(d_idx, false);
                            }
                        } else {
                            let (rl, dr_ctx, dr_from) = st.restore_snapshot_ref(
                                &self.compute_stream,
                                &self.cfg,
                                has_dr,
                                &snap,
                            )?;
                            restored_logits = rl;
                            if let Some(ref mut dr) = self.drafter {
                                dr.reset(dr_from as i64);
                                if !dr_ctx.is_empty() {
                                    dr.ingest_saved_ctx_host(
                                        &self.compute_stream,
                                        &self.linear,
                                        &dr_ctx,
                                        dr_from,
                                    )?;
                                }
                            }
                            best_cached = snap.tokens.len();
                            from_disk = true;
                            live_exact = false;
                            best_snap = None;
                            eprintln!(
                                "[prefix-disk] hit {}/{} tok ({:.1} ms, {:.1} MiB)",
                                best_cached,
                                prompt_tokens.len(),
                                t_disk.elapsed().as_secs_f64() * 1e3,
                                meta.file_size as f64 / (1024.0 * 1024.0),
                            );
                            st.push_ram_snapshot(snap);
                        }
                    }
                    Err(e) => {
                        eprintln!("[prefix-disk] warning: failed to load Qwen prefix: {e}");
                    }
                }
            }

            if !from_disk {
                if let Some(si) = best_snap {
                    let (rl, dr_ctx, dr_from) =
                        st.restore_snapshot(&self.compute_stream, &self.cfg, has_dr, si)?;
                    restored_logits = rl;
                    if let Some(ref mut dr) = self.drafter {
                        dr.reset(dr_from as i64);
                        if !dr_ctx.is_empty() {
                            dr.ingest_saved_ctx_host(
                                &self.compute_stream,
                                &self.linear,
                                &dr_ctx,
                                dr_from,
                            )?;
                        }
                    }
                } else if !live_exact {
                    st.reset(&self.compute_stream)?;
                    if let Some(ref mut dr) = self.drafter {
                        dr.reset(0);
                    }
                    best_cached = 0;
                }
            }

            if best_cached == prompt_tokens.len() {
                let live_hit = if live_exact
                    && st.live_logits_tokens == prompt_tokens
                    && vision_prefix_keys_compatible(
                        prompt_tokens.len(),
                        &st.live_vision,
                        &req_vision_keys,
                    )
                {
                    st.live_logits.clone()
                } else {
                    None
                };
                if let Some(logits) = restored_logits
                    .or(live_hit)
                    .or_else(|| {
                        st.snapshots
                            .iter()
                            .find(|s| {
                                s.tokens == prompt_tokens
                                    && vision_prefix_keys_compatible(
                                        prompt_tokens.len(),
                                        &s.vision_spans,
                                        &req_vision_keys,
                                    )
                            })
                            .and_then(|s| s.last_logits.clone())
                    })
                {
                    self.compute_stream.synchronize()?;
                    return Ok((logits, best_cached, from_disk));
                }
                st.reset(&self.compute_stream)?;
                if let Some(ref mut dr) = self.drafter {
                    dr.reset(0);
                }
                best_cached = 0;
                from_disk = false;
            }

            // Compute 3D interleaved M-RoPE positions for the full prompt when multimodal spans are present.
            let mrope_all: Option<(Vec<i32>, i32)> = if !vision_spans.is_empty() {
                let merge = match self.vision_spec.as_ref() {
                    Some(VisionSpec::Qwen3Vl(vc)) => vc.spatial_merge_size,
                    _ => 2,
                };
                Some(compute_qwen3_mrope_positions(
                    prompt_tokens.len(),
                    vision_spans,
                    merge,
                ))
            } else {
                None
            };

            // Detect first `<|im_end|>\n` system-prompt boundary inside `prompt_tokens` so we can snapshot it
            // once and reuse it on EVERY future conversation with the same system prompt + tools!
            let mut sys_boundary: Option<usize> = None;
            if best_cached == 0 && !self.is_ark_gdn() {
                if let Some(im_end_idx) = prompt_tokens.iter().position(|&t| t == 248_046) {
                    let end = (im_end_idx + 1).min(prompt_tokens.len());
                    let splits_vision = vision_spans
                        .iter()
                        .any(|sp| sp.token_start < end && end < sp.token_start + sp.token_len);
                    if end >= 32 && end + 8 < prompt_tokens.len() && !splits_vision {
                        sys_boundary = Some(end);
                    }
                }
            }

            // Ephemeral M-RoPE device buffer owned strictly for this multimodal prefill (0 bytes retained idle).
            let d_mrope_buf: Option<DeviceBuf> = if let Some((ref mp, _)) = mrope_all {
                let rem_mp = &mp[best_cached * 3..];
                if !rem_mp.is_empty() {
                    let need = rem_mp.len() * 4;
                    let buf = self.ctx.alloc_device(need.max(4))?;
                    unsafe {
                        self.compute_stream
                            .htod_async(buf.ptr(), rem_mp.as_ptr() as *const u8, need)?;
                    }
                    Some(buf)
                } else {
                    None
                }
            } else {
                None
            };

            let has_dr = self.drafter.is_some();
            let mut off = best_cached;
            let vocab = self.cfg.vocab_size;
            let pf_step = if st.pf_macro_batch > 0 {
                st.pf_macro_batch
            } else {
                st.max_chunk
            };
            let loop_res: Result<(), Box<dyn Error>> = (|| {
                while off < prompt_tokens.len() {
                    let mut end = (off + pf_step).min(prompt_tokens.len());
                    let mut hit_sys_boundary = if let Some(sb) = sys_boundary {
                        if off < sb && end >= sb {
                            end = sb;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    // Clamp after `sys_boundary` shortening so a shortened short chunk (`<= VERIFY_MAX_ROWS`)
                    // never crosses a tiered-KV eviction boundary without running `maybe_evict` first.
                    if st.pf_macro_batch == 0 || end - off <= VERIFY_MAX_ROWS {
                        if let Some(ev_pos) = st
                            .first_kv()
                            .and_then(|kv| kv.next_eviction_boundary(off))
                        {
                            if ev_pos < end {
                                end = ev_pos;
                                hit_sys_boundary = false;
                            }
                        }
                    }
                    let is_last = end == prompt_tokens.len();
                    let chunk_len = end - off;
                    let chunk_mrope_ptr: CuDevicePtr = d_mrope_buf
                        .as_ref()
                        .map_or(0, |b| b.ptr() + ((off - best_cached) * 3 * 4) as u64);
                    if st.pf_macro_batch > 0 && (chunk_len > VERIFY_MAX_ROWS || self.reap_profile.is_some()) {
                        self.forward_macro_prefill(
                            st,
                            &prompt_tokens[off..end],
                            off,
                            is_last,
                            has_dr,
                            vision_spans,
                            chunk_mrope_ptr,
                        )?;
                    } else {
                        self.forward_chunk_mm(
                            st,
                            &prompt_tokens[off..end],
                            off,
                            true,
                            if is_last { 1 } else { 0 },
                            false,
                            has_dr,
                            ForwardOpts::default(),
                            vision_spans,
                            chunk_mrope_ptr,
                        )?;
                        if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                            dr.ingest_taps(
                                &self.compute_stream,
                                &self.linear,
                                taps.ptr(),
                                chunk_len,
                                off,
                                self.ark_params.is_none().then_some(&mut st.drafter_ctx_log),
                            )?;
                        } else if !is_last {
                            // Ensure `st.h_embed` / `st.h_step_ctrl` HtoD completes before next chunk overwrites them.
                            self.compute_stream.synchronize()?;
                        }
                    }
                    st.pos = end;
                    st.live_tokens.extend_from_slice(&prompt_tokens[off..end]);
                    // Record every vision span that has started (with its full length) so even an interrupted
                    // mid-image chunk cannot match a future text-only prefix (reusing precomputed keys!).
                    st.live_vision = req_vision_keys
                        .iter()
                        .copied()
                        .filter(|k| k.token_start < end)
                        .collect();
                    if let Some((ref mp, final_delta)) = mrope_all {
                        if end == prompt_tokens.len() {
                            st.rope_delta = final_delta;
                        } else {
                            let max_p = mp[..end * 3].iter().copied().max().unwrap_or(-1);
                            st.rope_delta = (max_p + 1) - (end as i32);
                        }
                    } else {
                        st.rope_delta = 0;
                    }
                    off = end;

                    if hit_sys_boundary && self.reap_profile.is_none() {
                        self.compute_stream.synchronize()?;
                        if let Some(ref mut dr) = self.drafter {
                            dr.flush_ctx_log(&mut st.drafter_ctx_log);
                        }
                        st.save_snapshot(&self.compute_stream, &self.cfg, None)?;
                        sys_boundary = None;
                    }
                }
                Ok(())
            })();
            if let Err(e) = loop_res {
                let _ = self.compute_stream.synchronize();
                drop(d_mrope_buf);
                return Err(e);
            }
            let sync_res = self.compute_stream.synchronize();
            drop(d_mrope_buf);
            sync_res?;
            let first_logits = st.h_logits.as_f32_mut()[..vocab].to_vec();
            if st.prefix_cache_slots > 0 {
                st.live_logits_tokens = prompt_tokens.to_vec();
                st.live_logits = Some(first_logits.clone());
            } else {
                st.live_logits_tokens.clear();
                st.live_logits = None;
            }
            // Save end-of-prompt snapshot for repeated queries / multi-turn tool continuation
            if self.reap_profile.is_none() && prompt_tokens.len() >= 16 {
                if let Some(ref mut dr) = self.drafter {
                    dr.flush_ctx_log(&mut st.drafter_ctx_log);
                }
                st.save_snapshot(&self.compute_stream, &self.cfg, Some(first_logits.clone()))?;
            }
            Ok((first_logits, best_cached, from_disk))
        })();
        if res.is_err() {
            let _ = self.compute_stream.synchronize();
            st.invalidate_live();
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream(
        &mut self,
        st: &mut Qwen35MoeState,
        prompt_tokens: &[i32],
        vision_spans: &[VisionEmbedSpan<'_>],
        max_tokens: usize,
        max_drafts: usize,
        conf_threshold: f64,
        temperature: f32,
        top_p: f32,
        seed: u64,
        fwd_opts: ForwardOpts,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        if prompt_tokens.is_empty() {
            return Err("empty prompt_tokens".into());
        }
        if prompt_tokens.len() >= st.max_ctx {
            return Err(format!(
                "prompt length {} >= max_ctx {}",
                prompt_tokens.len(),
                st.max_ctx
            )
            .into());
        }
        validate_vision_spans(prompt_tokens.len(), self.cfg.hidden_size, vision_spans)?;
        if max_tokens == 0 && self.reap_profile.is_none() {
            return Ok(GenerateResult {
                generated_tokens: Vec::new(),
                decode_steps: 0,
                finish_reason: "length",
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens: 0,
                prefix_from_disk: false,
                prefill_secs: 0.0,
                decode_secs: 0.0,
                spec_stats: SpecDecodeStats::default(),
            });
        }
        let t_pf = Instant::now();
        let (first_logits, prefix_cached_tokens, prefix_from_disk) =
            self.prefill_cached(st, prompt_tokens, vision_spans)?;
        let prefill_secs = t_pf.elapsed().as_secs_f64();
        if max_tokens == 0 {
            return Ok(GenerateResult {
                generated_tokens: Vec::new(),
                decode_steps: 0,
                finish_reason: "length",
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens,
                prefix_from_disk,
                prefill_secs,
                decode_secs: 0.0,
                spec_stats: SpecDecodeStats::default(),
            });
        }

        let dice_seed = if seed == 0 { 0x9E37_79B9_7F4A_7C15u64 } else { seed };
        let mut rng = dice_seed;
        let dice_cfg = crate::dice::dice_config(dice_seed, temperature, top_p);
        let mut generated = Vec::with_capacity(max_tokens.min(4096));
        let mut finish_reason: &'static str = "length";

        let first_tok = if let Some(dcfg) = dice_cfg {
            dice_sample_host_f32(
                &first_logits,
                self.cfg.vocab_size,
                dcfg.seed,
                prompt_tokens.len() as u64,
                dcfg.temperature,
                dcfg.top_p,
                0.0,
            )
        } else {
            sample_next_token(&first_logits, temperature, top_p, &mut rng)
        };
        if self.cfg.is_stop(first_tok) {
            return Ok(GenerateResult {
                generated_tokens: generated,
                decode_steps: 0,
                finish_reason: "stop",
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens,
                prefix_from_disk,
                prefill_secs,
                decode_secs: 0.0,
                spec_stats: SpecDecodeStats::default(),
            });
        }
        generated.push(first_tok);
        if !on_token(first_tok) {
            return Ok(GenerateResult {
                generated_tokens: generated,
                decode_steps: 0,
                finish_reason: "stop",
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens,
                prefix_from_disk,
                prefill_secs,
                decode_secs: 0.0,
                spec_stats: SpecDecodeStats::default(),
            });
        }

        let t_dec = Instant::now();
        self.prof = Qwen35Prof::default();
        let mut cur_tok = first_tok;
        let vocab = self.cfg.vocab_size;
        let mut spec_stats = SpecDecodeStats::default();
        let mut decode_steps = 0usize;
        let greedy = crate::dice::is_effective_greedy(temperature, top_p);
        let use_dflash =
            self.drafter.is_some() && max_drafts > 0 && (greedy || dice_cfg.is_some());
        let use_solospec =
            !use_dflash && self.solospec.is_some() && max_drafts > 0 && (greedy || dice_cfg.is_some());

        let decode_res: Result<(), Box<dyn Error>> = (|| {
            if use_solospec {
                let (ss_width, mask_id, has_litetree, checkpoint_onepass) = {
                    let ss = self.solospec.as_ref().unwrap();
                    let base_w = solospec_width_override().unwrap_or(ss.width);
                    (
                        base_w
                            .min(max_drafts.saturating_add(1))
                            .min(st.verify_max_rows),
                        ss.mask_token_id,
                        ss.litetree.is_some() && st.litetree.is_some(),
                        ss.checkpoint_onepass,
                    )
                };
                let want_onepass = match solospec_onepass_pref() {
                    SoloSpecOnePassPref::ForceOn => true,
                    SoloSpecOnePassPref::ForceOff => false,
                    SoloSpecOnePassPref::Auto => checkpoint_onepass && self.cfg.is_dense,
                };
                let d = self.cfg.hidden_size;
                let mut carry_ids = vec![mask_id; ss_width * SOLOSPEC_CARRY_TOPK];
                let mut carry_wts = vec![0.0f32; ss_width * SOLOSPEC_CARRY_TOPK];
                for r in 0..ss_width {
                    carry_wts[r * SOLOSPEC_CARRY_TOPK] = 1.0;
                }
                let mut proposal = vec![0i32; ss_width];

                // One-Pass packed rolling state (Tree when `has_litetree && ss_width == 32`, else Chain).
                let use_op_tree = has_litetree && ss_width == LITETREE_BUDGET;
                let mut onepass_primed = false;
                let mut op_tree_tokens = [mask_id; LITETREE_BUDGET];
                let mut op_tree_parents = [-1i32; LITETREE_BUDGET];
                let mut op_tree_depths = [0i32; LITETREE_BUDGET];
                let mut op_tree_anc_mask = [0u32; LITETREE_BUDGET];
                let mut op_tree_valid = 1usize;
                let mut op_chain_tokens = vec![mask_id; ss_width];
                let mut op_chain_valid = 1usize;

                while generated.len() < max_tokens && st.pos + 1 < st.max_ctx {
                    let pos0 = st.pos;
                    let mut max_room = (st.max_ctx - 1 - pos0).min(st.verify_max_rows);
                    if let Some(ev_pos) = st
                        .first_kv()
                        .and_then(|kv| kv.next_eviction_boundary(pos0))
                    {
                        max_room = max_room.min(ev_pos - pos0);
                    }
                    let remain_gen = max_tokens - generated.len();
                    let m = ss_width.min(max_room).min(remain_gen);

                    if m < 2 || remain_gen <= 1 {
                        onepass_primed = false;
                        // Single-token step (final token, max_ctx boundary, or eviction boundary)
                        st.live_logits_tokens.clear();
                        st.live_logits = None;
                        self.forward_chunk(st, &[cur_tok], pos0, true, 1, true, false, fwd_opts)?;
                        decode_steps += 1;
                        if let Some(dcfg) = dice_cfg {
                            self.dice.sample_f32(
                                &self.compute_stream,
                                st.d_logits.ptr(),
                                st.d_argmax.ptr(),
                                0,
                                0,
                                1,
                                vocab,
                                vocab,
                                dcfg.seed,
                                (pos0 + 1) as u64,
                                dcfg.temperature,
                                dcfg.top_p,
                                0.0,
                            )?;
                            unsafe {
                                self.compute_stream.dtoh_async(
                                    st.h_argmax.as_mut_ptr(),
                                    st.d_argmax.ptr(),
                                    4,
                                )?;
                            }
                        }
                        self.compute_stream.synchronize()?;
                        st.pos += 1;
                        st.live_tokens.push(cur_tok);
                        // Reset carry buffer after single-token step so stale predictions never shift in.
                        carry_ids.fill(mask_id);
                        carry_wts.fill(0.0);
                        for r in 0..ss_width {
                            carry_wts[r * SOLOSPEC_CARRY_TOPK] = 1.0;
                        }
                        let next_tok = st.h_argmax.as_i32_mut()[0];
                        if self.cfg.is_stop(next_tok) {
                            if next_tok == 248_046 && st.pos + 1 < st.max_ctx {
                                let p_eos = st.pos;
                                let eos_ok = (|| -> Result<(), Box<dyn Error>> {
                                    self.forward_chunk(
                                        st,
                                        &[next_tok],
                                        p_eos,
                                        true,
                                        0,
                                        false,
                                        false,
                                        fwd_opts,
                                    )?;
                                    self.compute_stream.synchronize()?;
                                    Ok(())
                                })();
                                if eos_ok.is_ok() {
                                    decode_steps += 1;
                                    st.pos += 1;
                                    st.live_tokens.push(next_tok);
                                } else {
                                    let _ = self.compute_stream.synchronize();
                                    st.invalidate_live();
                                }
                            }
                            finish_reason = "stop";
                            break;
                        }
                        generated.push(next_tok);
                        cur_tok = next_tok;
                        if !on_token(next_tok) {
                            finish_reason = "stop";
                            break;
                        }
                        continue;
                    }

                    let cold_len = st.first_kv().map_or(0, |kv| kv.cold_len());
                    let hot_room_ok = st.first_kv().map_or(true, |kv| {
                        pos0.saturating_sub(kv.hot_start()) + 2 * ss_width <= kv.hot_cap
                    });
                    let can_onepass_round = want_onepass
                        && ss_width >= 2
                        && max_room >= ss_width
                        && pos0 + 2 * ss_width <= st.max_ctx
                        && 2 * ss_width <= st.logits_max_rows
                        && 2 * ss_width <= st.scratch_max_rows
                        && hot_room_ok
                        && st.solospec_p3.is_some();

                    if can_onepass_round {
                        let w = ss_width;
                        let m_packed = 2 * w;

                        // Bootstrap once on Round 0 (or after a full-block accept where `live_rows == 0`).
                        // Intentionally uses a single `W`-row draft-only forward rather than upstream's
                        // root-only `2W` packed round (`valid=1`): avoids wasting a 64-row packed pass on
                        // 1 token at the minor tradeoff that those rare transition rounds see Two-Pass
                        // draft attention (output exactness is unaffected).
                        if !onepass_primed {
                            let t_dr = Instant::now();
                            let use_sparse_boot = st
                                .solospec_p3
                                .as_ref()
                                .is_some_and(|p3| p3.can_use_sparse_draft(cold_len, pos0));
                            carry_ids[..SOLOSPEC_CARRY_TOPK].fill(mask_id);
                            carry_ids[0] = cur_tok;
                            carry_wts[..SOLOSPEC_CARRY_TOPK].fill(0.0);
                            carry_wts[0] = 1.0;
                            {
                                let mask_embed = &self.solospec.as_ref().unwrap().mask_embed_f32;
                                let emb_dst = &mut st.h_embed.as_f32_mut()[..w * d];
                                self.embed.gather_weighted_f32(
                                    &carry_ids[..w * SOLOSPEC_CARRY_TOPK],
                                    &carry_wts[..w * SOLOSPEC_CARRY_TOPK],
                                    w,
                                    SOLOSPEC_CARRY_TOPK,
                                    mask_id,
                                    mask_embed,
                                    emb_dst,
                                );
                            }
                            self.forward_chunk_solospec_draft(
                                st,
                                w,
                                pos0,
                                !use_op_tree && dice_cfg.is_none(),
                                use_sparse_boot,
                                fwd_opts,
                            )?;
                            if use_op_tree {
                                let (tt, tp, td, tm, tv) = self.build_solospec_litetree_from_rows(
                                    st,
                                    1,
                                    LITETREE_D,
                                    cur_tok,
                                    true,
                                )?;
                                op_tree_tokens = tt;
                                op_tree_parents = tp;
                                op_tree_depths = td;
                                op_tree_anc_mask = tm;
                                op_tree_valid = tv;
                            } else {
                                if let Some(dcfg) = dice_cfg {
                                    self.dice.sample_f32(
                                        &self.compute_stream,
                                        st.d_logits.at(vocab * 4),
                                        st.d_argmax.at(4),
                                        0,
                                        0,
                                        w - 1,
                                        vocab,
                                        vocab,
                                        dcfg.seed,
                                        (pos0 + 1) as u64,
                                        dcfg.temperature,
                                        dcfg.top_p,
                                        0.0,
                                    )?;
                                    unsafe {
                                        self.compute_stream.dtoh_async(
                                            st.h_argmax.as_mut_ptr().add(4),
                                            st.d_argmax.at(4),
                                            (w - 1) * 4,
                                        )?;
                                    }
                                }
                                self.compute_stream.synchronize()?;
                                op_chain_tokens[0] = cur_tok;
                                op_chain_tokens[1..w]
                                    .copy_from_slice(&st.h_argmax.as_i32_mut()[1..w]);
                                op_chain_valid = w;
                            }
                            // Seed redraft canvas `D[0..w-1]` with top-8 carry from bootstrap draft rows `1..w`.
                            carry_ids.fill(mask_id);
                            carry_wts.fill(0.0);
                            for r in 0..w {
                                carry_wts[r * SOLOSPEC_CARRY_TOPK] = 1.0;
                            }
                            if solospec_carry_enabled() && w > 1 {
                                let d_cids = st.d_carry_ids.as_ref().unwrap().ptr();
                                let d_cwts = st.d_carry_wts.as_ref().unwrap().ptr();
                                let h_cids_ptr = st.h_carry_ids.as_mut().unwrap().as_mut_ptr();
                                let h_cwts_ptr = st.h_carry_wts.as_mut().unwrap().as_mut_ptr();
                                self.ops.solospec_carry_topk8_f32(
                                    &self.compute_stream,
                                    st.d_logits.ptr(),
                                    d_cids,
                                    d_cwts,
                                    w - 1,
                                    1,
                                    vocab,
                                    mask_id,
                                )?;
                                unsafe {
                                    self.compute_stream.dtoh_async(
                                        h_cids_ptr,
                                        d_cids,
                                        (w - 1) * SOLOSPEC_CARRY_TOPK * 4,
                                    )?;
                                    self.compute_stream.dtoh_async(
                                        h_cwts_ptr,
                                        d_cwts,
                                        (w - 1) * SOLOSPEC_CARRY_TOPK * 4,
                                    )?;
                                }
                                self.compute_stream.synchronize()?;
                                let src_ids = &st.h_carry_ids.as_mut().unwrap().as_i32_mut()
                                    [..(w - 1) * SOLOSPEC_CARRY_TOPK];
                                let src_wts = &st.h_carry_wts.as_mut().unwrap().as_f32_mut()
                                    [..(w - 1) * SOLOSPEC_CARRY_TOPK];
                                carry_ids[SOLOSPEC_CARRY_TOPK..w * SOLOSPEC_CARRY_TOPK]
                                    .copy_from_slice(src_ids);
                                carry_wts[SOLOSPEC_CARRY_TOPK..w * SOLOSPEC_CARRY_TOPK]
                                    .copy_from_slice(src_wts);
                            }
                            spec_stats.draft_secs += t_dr.elapsed().as_secs_f64();
                        }

                        // Single Packed Forward Pass (`m_packed = 2 * w`, up to 64 rows):
                        // Rows `0..w`: verify `V` (LoRA OFF, dense attention, tree/chain causal mask)
                        // Row `w`: duplicate `P' = cur_tok` at `pos0` (LoRA OFF, isolated prefix+self mask)
                        // Rows `w+1..2*w`: redraft `D[0..w-1]` (row-selective LoRA ON, attends to prefix + V + D excl. P')
                        let t_ver = Instant::now();
                        let mut packed_depths = [0i32; 64];
                        let mut packed_mask64 = [0u64; 64];
                        let v_mask_bits = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                        let d_mask_bits = ((1u64 << (w - 1)) - 1) << (w + 1);
                        let draft_row_mask = v_mask_bits | d_mask_bits;
                        if use_op_tree {
                            for r in 0..w {
                                packed_depths[r] = op_tree_depths[r];
                                packed_mask64[r] = op_tree_anc_mask[r] as u64;
                            }
                        } else {
                            for r in 0..w {
                                packed_depths[r] = r as i32;
                                packed_mask64[r] = (1u64 << (r + 1)) - 1;
                            }
                        }
                        packed_depths[w] = 0;
                        packed_mask64[w] = 1u64 << w;
                        for j in 0..(w - 1) {
                            packed_depths[w + 1 + j] = (j + 1) as i32;
                            packed_mask64[w + 1 + j] = draft_row_mask;
                        }
                        {
                            let p3 = st.solospec_p3.as_ref().unwrap();
                            unsafe {
                                self.compute_stream.htod_async(
                                    p3.d_packed_depths.ptr(),
                                    packed_depths.as_ptr() as *const u8,
                                    m_packed * 4,
                                )?;
                                self.compute_stream.htod_async(
                                    p3.d_packed_mask64.ptr(),
                                    packed_mask64.as_ptr() as *const u8,
                                    m_packed * 8,
                                )?;
                            }
                        }
                        if use_op_tree {
                            let ws = st.litetree.as_ref().unwrap();
                            unsafe {
                                self.compute_stream.htod_async(
                                    ws.d_tree_parents.ptr(),
                                    op_tree_parents.as_ptr() as *const u8,
                                    LITETREE_BUDGET * 4,
                                )?;
                                self.compute_stream.htod_async(
                                    ws.d_tree_depths.ptr(),
                                    op_tree_depths.as_ptr() as *const u8,
                                    LITETREE_BUDGET * 4,
                                )?;
                                self.compute_stream.htod_async(
                                    ws.d_tree_anc_mask.ptr(),
                                    op_tree_anc_mask.as_ptr() as *const u8,
                                    LITETREE_BUDGET * 4,
                                )?;
                            }
                        }
                        {
                            let mask_embed = &self.solospec.as_ref().unwrap().mask_embed_f32;
                            let emb_dst = &mut st.h_embed.as_f32_mut()[..m_packed * d];
                            let v_slice = if use_op_tree {
                                &op_tree_tokens[..w]
                            } else {
                                &op_chain_tokens[..w]
                            };
                            self.embed.gather_f32(v_slice, &mut emb_dst[..w * d]);
                            // Row `w` (`P'`) duplicates row `0` (`cur_tok`).
                            emb_dst.copy_within(0..d, w * d);
                            self.embed.gather_weighted_f32(
                                &carry_ids[SOLOSPEC_CARRY_TOPK..w * SOLOSPEC_CARRY_TOPK],
                                &carry_wts[SOLOSPEC_CARRY_TOPK..w * SOLOSPEC_CARRY_TOPK],
                                w - 1,
                                SOLOSPEC_CARRY_TOPK,
                                mask_id,
                                mask_embed,
                                &mut emb_dst[(w + 1) * d..m_packed * d],
                            );
                        }

                        let record_tile_max = st
                            .solospec_p3
                            .as_ref()
                            .is_some_and(|p3| p3.can_record_tile_max(cold_len, w, pos0));
                        let use_sparse_draft = st
                            .solospec_p3
                            .as_ref()
                            .is_some_and(|p3| p3.can_use_sparse_draft(cold_len, pos0));
                        self.forward_chunk_solospec_onepass(
                            st,
                            w,
                            pos0,
                            dice_cfg.is_none(),
                            use_op_tree,
                            record_tile_max,
                            use_sparse_draft,
                            fwd_opts,
                        )?;
                        if let Some(dcfg) = dice_cfg {
                            if use_op_tree {
                                let d_depths = st.litetree.as_ref().unwrap().d_tree_depths.ptr();
                                self.dice.sample_f32(
                                    &self.compute_stream,
                                    st.d_logits.ptr(),
                                    st.d_argmax.ptr(),
                                    d_depths,
                                    0,
                                    w,
                                    vocab,
                                    vocab,
                                    dcfg.seed,
                                    (pos0 + 1) as u64,
                                    dcfg.temperature,
                                    dcfg.top_p,
                                    0.0,
                                )?;
                                unsafe {
                                    self.compute_stream.dtoh_async(
                                        st.h_argmax.as_mut_ptr(),
                                        st.d_argmax.ptr(),
                                        w * 4,
                                    )?;
                                }
                            } else {
                                // Shared-seed DICE coupling: verify rows `0..w` use `pos0 + 1 + i`, and
                                // redraft rows `w+1..2*w` (`D[0..w-1]`) also use `pos0 + 1 + j`, so after
                                // committing `commit_len` tokens, `D[commit_len + k]` has the EXACT seed
                                // `(seed, pos_next + 1 + k)` that verifier row `k` uses on the next round!
                                self.dice.sample_f32(
                                    &self.compute_stream,
                                    st.d_logits.ptr(),
                                    st.d_argmax.ptr(),
                                    0,
                                    0,
                                    w,
                                    vocab,
                                    vocab,
                                    dcfg.seed,
                                    (pos0 + 1) as u64,
                                    dcfg.temperature,
                                    dcfg.top_p,
                                    0.0,
                                )?;
                                self.dice.sample_f32(
                                    &self.compute_stream,
                                    st.d_logits.at((w + 1) * vocab * 4),
                                    st.d_argmax.at((w + 1) * 4),
                                    0,
                                    0,
                                    w - 1,
                                    vocab,
                                    vocab,
                                    dcfg.seed,
                                    (pos0 + 1) as u64,
                                    dcfg.temperature,
                                    dcfg.top_p,
                                    0.0,
                                )?;
                                unsafe {
                                    self.compute_stream.dtoh_async(
                                        st.h_argmax.as_mut_ptr(),
                                        st.d_argmax.ptr(),
                                        m_packed * 4,
                                    )?;
                                }
                            }
                        }
                        self.compute_stream.synchronize()?;
                        spec_stats.verify_secs += t_ver.elapsed().as_secs_f64();

                        // Exact Greedy / DICE verification over `V[0..w]`.
                        let argmax_copy: Vec<i32> = if use_op_tree {
                            st.h_argmax.as_i32_mut()[..w].to_vec()
                        } else {
                            st.h_argmax.as_i32_mut()[..m_packed].to_vec()
                        };
                        let mut accepted_nodes: Vec<i32> = Vec::with_capacity(w);
                        let mut accepted_tokens: Vec<i32> = Vec::with_capacity(w);
                        let mut emitted: Vec<i32> = Vec::with_capacity(w);
                        let mut hit_stop_tok: Option<i32> = None;
                        let drafted_this_round: usize;

                        if use_op_tree {
                            drafted_this_round = op_tree_valid.saturating_sub(1);
                            let mut cur_node = 0usize;
                            accepted_nodes.push(0);
                            loop {
                                let t_pred = argmax_copy[cur_node];
                                if self.cfg.is_stop(t_pred) {
                                    hit_stop_tok = Some(t_pred);
                                    break;
                                }
                                emitted.push(t_pred);
                                let mut next_node: Option<usize> = None;
                                for child in (cur_node + 1)..op_tree_valid {
                                    if op_tree_parents[child] == cur_node as i32
                                        && op_tree_tokens[child] == t_pred
                                    {
                                        next_node = Some(child);
                                        break;
                                    }
                                }
                                match next_node {
                                    Some(child) => {
                                        accepted_nodes.push(child as i32);
                                        cur_node = child;
                                    }
                                    None => break,
                                }
                            }
                        } else {
                            drafted_this_round = op_chain_valid.saturating_sub(1);
                            for i in 0..w {
                                let t_i = argmax_copy[i];
                                accepted_nodes.push(i as i32);
                                if self.cfg.is_stop(t_i) {
                                    hit_stop_tok = Some(t_i);
                                    break;
                                }
                                emitted.push(t_i);
                                if i + 1 >= op_chain_valid || t_i != op_chain_tokens[i + 1] {
                                    break;
                                }
                            }
                        }

                        // Stream emitted tokens BEFORE committing so aborts / max_tokens never over-commit.
                        let mut aborted = false;
                        let mut emitted_cnt = 0usize;
                        for &tok in &emitted {
                            if generated.len() >= max_tokens {
                                hit_stop_tok = None;
                                break;
                            }
                            generated.push(tok);
                            cur_tok = tok;
                            emitted_cnt += 1;
                            if !on_token(tok) {
                                finish_reason = "stop";
                                aborted = true;
                                hit_stop_tok = None;
                                break;
                            }
                        }
                        if generated.len() >= max_tokens && !aborted {
                            hit_stop_tok = None;
                        }
                        let commit_len = if aborted || emitted_cnt < emitted.len() {
                            emitted_cnt.max(1)
                        } else {
                            accepted_nodes.len()
                        };
                        if use_op_tree {
                            for &n in &accepted_nodes[..commit_len] {
                                accepted_tokens.push(op_tree_tokens[n as usize]);
                            }
                        } else {
                            accepted_tokens.extend_from_slice(&op_chain_tokens[..commit_len]);
                        }

                        // Prepare NEXT round's proposal (`V_next`) & soft carry (`D_next`) from `D[commit_len..w-1]`.
                        let need_next_round = !aborted
                            && hit_stop_tok.is_none()
                            && generated.len() < max_tokens
                            && pos0 + commit_len + 1 < st.max_ctx;
                        let live_rows = (w - 1).saturating_sub(commit_len);
                        let carry_len = if need_next_round && solospec_carry_enabled() && live_rows > 0 {
                            live_rows
                        } else {
                            0
                        };
                        if carry_len > 0 {
                            let d_cids = st.d_carry_ids.as_ref().unwrap().ptr();
                            let d_cwts = st.d_carry_wts.as_ref().unwrap().ptr();
                            let h_cids_ptr = st.h_carry_ids.as_mut().unwrap().as_mut_ptr();
                            let h_cwts_ptr = st.h_carry_wts.as_mut().unwrap().as_mut_ptr();
                            self.ops.solospec_carry_topk8_f32(
                                &self.compute_stream,
                                st.d_logits.ptr(),
                                d_cids,
                                d_cwts,
                                carry_len,
                                (w + 1) + commit_len,
                                vocab,
                                mask_id,
                            )?;
                            unsafe {
                                self.compute_stream.dtoh_async(
                                    h_cids_ptr,
                                    d_cids,
                                    carry_len * SOLOSPEC_CARRY_TOPK * 4,
                                )?;
                                self.compute_stream.dtoh_async(
                                    h_cwts_ptr,
                                    d_cwts,
                                    carry_len * SOLOSPEC_CARRY_TOPK * 4,
                                )?;
                            }
                        }

                        if need_next_round && live_rows > 0 {
                            if use_op_tree {
                                let t_lt = Instant::now();
                                let (tt, tp, td, tm, tv) = self.build_solospec_litetree_from_rows(
                                    st,
                                    (w + 1) + commit_len,
                                    live_rows,
                                    cur_tok,
                                    true,
                                )?;
                                op_tree_tokens = tt;
                                op_tree_parents = tp;
                                op_tree_depths = td;
                                op_tree_anc_mask = tm;
                                op_tree_valid = tv;
                                spec_stats.draft_secs += t_lt.elapsed().as_secs_f64();
                            } else {
                                op_chain_tokens.fill(mask_id);
                                op_chain_tokens[0] = cur_tok;
                                op_chain_tokens[1..1 + live_rows]
                                    .copy_from_slice(&argmax_copy[(w + 1) + commit_len..m_packed]);
                                op_chain_valid = 1 + live_rows;
                            }
                            onepass_primed = true;
                        } else {
                            onepass_primed = false;
                        }

                        st.live_logits_tokens.clear();
                        st.live_logits = None;
                        let t_com = Instant::now();
                        if use_op_tree {
                            self.commit_verify_tree(
                                st,
                                &accepted_tokens,
                                &accepted_nodes[..commit_len],
                            )?;
                        } else {
                            self.commit_verify(st, &accepted_tokens)?;
                        }
                        self.compute_stream.synchronize()?;
                        spec_stats.commit_secs += t_com.elapsed().as_secs_f64();

                        carry_ids.fill(mask_id);
                        carry_wts.fill(0.0);
                        for r in 0..w {
                            carry_wts[r * SOLOSPEC_CARRY_TOPK] = 1.0;
                        }
                        if carry_len > 0 {
                            let src_ids = &st.h_carry_ids.as_mut().unwrap().as_i32_mut()
                                [..carry_len * SOLOSPEC_CARRY_TOPK];
                            let src_wts = &st.h_carry_wts.as_mut().unwrap().as_f32_mut()
                                [..carry_len * SOLOSPEC_CARRY_TOPK];
                            carry_ids[SOLOSPEC_CARRY_TOPK..(1 + carry_len) * SOLOSPEC_CARRY_TOPK]
                                .copy_from_slice(src_ids);
                            carry_wts[SOLOSPEC_CARRY_TOPK..(1 + carry_len) * SOLOSPEC_CARRY_TOPK]
                                .copy_from_slice(src_wts);
                        }

                        spec_stats.rounds += 1;
                        spec_stats.total_drafted += drafted_this_round;
                        spec_stats.total_accepted += commit_len.saturating_sub(1);
                        decode_steps += commit_len;

                        if aborted {
                            break;
                        }
                        if let Some(eos_tok) = hit_stop_tok {
                            if eos_tok == 248_046 && st.pos + 1 < st.max_ctx {
                                let p_eos = st.pos;
                                let eos_ok = (|| -> Result<(), Box<dyn Error>> {
                                    self.forward_chunk(
                                        st,
                                        &[eos_tok],
                                        p_eos,
                                        true,
                                        0,
                                        false,
                                        false,
                                        fwd_opts,
                                    )?;
                                    self.compute_stream.synchronize()?;
                                    Ok(())
                                })();
                                if eos_ok.is_ok() {
                                    decode_steps += 1;
                                    st.pos += 1;
                                    st.live_tokens.push(eos_tok);
                                } else {
                                    let _ = self.compute_stream.synchronize();
                                    st.invalidate_live();
                                }
                            }
                            finish_reason = "stop";
                            break;
                        }
                        continue;
                    }

                    onepass_primed = false;
                    let use_sparse_draft = st
                        .solospec_p3
                        .as_ref()
                        .is_some_and(|p3| p3.can_use_sparse_draft(cold_len, pos0));
                    let use_litetree_round =
                        has_litetree && ss_width == LITETREE_BUDGET && max_room >= LITETREE_BUDGET;

                    if use_litetree_round {
                        // 1. Pass 1 (SoloSpec Draft + LiteTree scorer): 32-row bidirectional draft
                        //    -> top-20 log-probs + LM-head hidden -> learned LiteTree 32-node tree.
                        let t_dr = Instant::now();
                        carry_ids[..SOLOSPEC_CARRY_TOPK].fill(mask_id);
                        carry_ids[0] = cur_tok;
                        carry_wts[..SOLOSPEC_CARRY_TOPK].fill(0.0);
                        carry_wts[0] = 1.0;
                        {
                            let mask_embed = &self.solospec.as_ref().unwrap().mask_embed_f32;
                            let emb_dst = &mut st.h_embed.as_f32_mut()[..LITETREE_BUDGET * d];
                            self.embed.gather_weighted_f32(
                                &carry_ids[..LITETREE_BUDGET * SOLOSPEC_CARRY_TOPK],
                                &carry_wts[..LITETREE_BUDGET * SOLOSPEC_CARRY_TOPK],
                                LITETREE_BUDGET,
                                SOLOSPEC_CARRY_TOPK,
                                mask_id,
                                mask_embed,
                                emb_dst,
                            );
                        }
                        self.forward_chunk_solospec_draft(
                            st,
                            LITETREE_BUDGET,
                            pos0,
                            false,
                            use_sparse_draft,
                            fwd_opts,
                        )?;
                        let (tree_tokens, tree_parents, tree_depths, tree_anc_mask, _) =
                            self.build_solospec_litetree_from_rows(
                                st,
                                1,
                                LITETREE_D,
                                cur_tok,
                                false,
                            )?;
                        spec_stats.draft_secs += t_dr.elapsed().as_secs_f64();

                        // 2. Pass 2 (Tree Target Verify): unmodified base model over 32-node tree
                        //    with tree Conv1d, WY GDN tree verify, tree-depth RoPE, & ancestor GQA.
                        let t_ver = Instant::now();
                        {
                            let ws = st.litetree.as_ref().unwrap();
                            unsafe {
                                self.compute_stream.htod_async(
                                    ws.d_tree_parents.ptr(),
                                    tree_parents.as_ptr() as *const u8,
                                    LITETREE_BUDGET * 4,
                                )?;
                                self.compute_stream.htod_async(
                                    ws.d_tree_depths.ptr(),
                                    tree_depths.as_ptr() as *const u8,
                                    LITETREE_BUDGET * 4,
                                )?;
                                self.compute_stream.htod_async(
                                    ws.d_tree_anc_mask.ptr(),
                                    tree_anc_mask.as_ptr() as *const u8,
                                    LITETREE_BUDGET * 4,
                                )?;
                            }
                        }
                        let record_tile_max = st
                            .solospec_p3
                            .as_ref()
                            .is_some_and(|p3| p3.can_record_tile_max(cold_len, LITETREE_BUDGET, pos0));
                        self.forward_chunk_solospec_verify(
                            st,
                            &tree_tokens,
                            pos0,
                            dice_cfg.is_none(),
                            true,
                            record_tile_max,
                            fwd_opts,
                        )?;
                        if let Some(dcfg) = dice_cfg {
                            let d_depths = st.litetree.as_ref().unwrap().d_tree_depths.ptr();
                            self.dice.sample_f32(
                                &self.compute_stream,
                                st.d_logits.ptr(),
                                st.d_argmax.ptr(),
                                d_depths,
                                0,
                                LITETREE_BUDGET,
                                vocab,
                                vocab,
                                dcfg.seed,
                                (pos0 + 1) as u64,
                                dcfg.temperature,
                                dcfg.top_p,
                                0.0,
                            )?;
                            unsafe {
                                self.compute_stream.dtoh_async(
                                    st.h_argmax.as_mut_ptr(),
                                    st.d_argmax.ptr(),
                                    LITETREE_BUDGET * 4,
                                )?;
                            }
                        }
                        self.compute_stream.synchronize()?;
                        spec_stats.verify_secs += t_ver.elapsed().as_secs_f64();

                        // 3. Exact greedy / DICE tree walk from root `0`.
                        let preds = &st.h_argmax.as_i32_mut()[..LITETREE_BUDGET];
                        let mut accepted_nodes: Vec<i32> = Vec::with_capacity(LITETREE_BUDGET);
                        let mut emitted: Vec<i32> = Vec::with_capacity(LITETREE_BUDGET);
                        let mut hit_stop_tok: Option<i32> = None;
                        let mut cur_node = 0usize;
                        accepted_nodes.push(0);
                        loop {
                            let t_pred = preds[cur_node];
                            if self.cfg.is_stop(t_pred) {
                                hit_stop_tok = Some(t_pred);
                                break;
                            }
                            emitted.push(t_pred);
                            let mut next_node: Option<usize> = None;
                            for child in (cur_node + 1)..LITETREE_BUDGET {
                                if tree_parents[child] == cur_node as i32
                                    && tree_tokens[child] == t_pred
                                {
                                    next_node = Some(child);
                                    break;
                                }
                            }
                            match next_node {
                                Some(child) => {
                                    accepted_nodes.push(child as i32);
                                    cur_node = child;
                                }
                                None => break,
                            }
                        }

                        // 4. Stream emitted tokens BEFORE committing so aborts / max_tokens never over-commit.
                        let mut aborted = false;
                        let mut emitted_cnt = 0usize;
                        for &tok in &emitted {
                            if generated.len() >= max_tokens {
                                hit_stop_tok = None;
                                break;
                            }
                            generated.push(tok);
                            cur_tok = tok;
                            emitted_cnt += 1;
                            if !on_token(tok) {
                                finish_reason = "stop";
                                aborted = true;
                                hit_stop_tok = None;
                                break;
                            }
                        }
                        if generated.len() >= max_tokens && !aborted {
                            hit_stop_tok = None;
                        }
                        let commit_len = if aborted || emitted_cnt < emitted.len() {
                            emitted_cnt.max(1)
                        } else {
                            accepted_nodes.len()
                        };
                        let mut accepted_tokens = Vec::with_capacity(commit_len);
                        for &n in &accepted_nodes[..commit_len] {
                            accepted_tokens.push(tree_tokens[n as usize]);
                        }

                        // 5. Tree Prediction Carry along primary continuation from `accepted_nodes[commit_len - 1]`.
                        let need_next_round = solospec_carry_enabled()
                            && !aborted
                            && hit_stop_tok.is_none()
                            && generated.len() < max_tokens
                            && pos0 + commit_len + 1 < st.max_ctx;
                        let mut carry_src: Vec<i32> = Vec::with_capacity(ss_width.saturating_sub(1));
                        if need_next_round {
                            let mut cur = accepted_nodes[commit_len - 1];
                            while carry_src.len() + 1 < ss_width {
                                let mut first_child: Option<i32> = None;
                                for node in (cur as usize + 1)..LITETREE_BUDGET {
                                    if tree_parents[node] == cur {
                                        first_child = Some(node as i32);
                                        break;
                                    }
                                }
                                match first_child {
                                    Some(c) => {
                                        carry_src.push(c);
                                        cur = c;
                                    }
                                    None => break,
                                }
                            }
                        }
                        let carry_len = carry_src.len();
                        if carry_len > 0 {
                            let d_csrc = st.litetree.as_ref().unwrap().d_carry_src_rows.ptr();
                            let d_cids = st.d_carry_ids.as_ref().unwrap().ptr();
                            let d_cwts = st.d_carry_wts.as_ref().unwrap().ptr();
                            let h_cids_ptr = st.h_carry_ids.as_mut().unwrap().as_mut_ptr();
                            let h_cwts_ptr = st.h_carry_wts.as_mut().unwrap().as_mut_ptr();
                            unsafe {
                                self.compute_stream.htod_async(
                                    d_csrc,
                                    carry_src.as_ptr() as *const u8,
                                    carry_len * 4,
                                )?;
                            }
                            self.ops.solospec_carry_topk8_indexed_f32(
                                &self.compute_stream,
                                st.d_logits.ptr(),
                                d_cids,
                                d_cwts,
                                carry_len,
                                0,
                                vocab,
                                mask_id,
                                d_csrc,
                            )?;
                            unsafe {
                                self.compute_stream.dtoh_async(
                                    h_cids_ptr,
                                    d_cids,
                                    carry_len * SOLOSPEC_CARRY_TOPK * 4,
                                )?;
                                self.compute_stream.dtoh_async(
                                    h_cwts_ptr,
                                    d_cwts,
                                    carry_len * SOLOSPEC_CARRY_TOPK * 4,
                                )?;
                            }
                        }

                        st.live_logits_tokens.clear();
                        st.live_logits = None;
                        let t_com = Instant::now();
                        self.commit_verify_tree(
                            st,
                            &accepted_tokens,
                            &accepted_nodes[..commit_len],
                        )?;
                        self.compute_stream.synchronize()?;
                        spec_stats.commit_secs += t_com.elapsed().as_secs_f64();

                        carry_ids.fill(mask_id);
                        carry_wts.fill(0.0);
                        for r in 0..ss_width {
                            carry_wts[r * SOLOSPEC_CARRY_TOPK] = 1.0;
                        }
                        if carry_len > 0 {
                            let src_ids = &st.h_carry_ids.as_mut().unwrap().as_i32_mut()
                                [..carry_len * SOLOSPEC_CARRY_TOPK];
                            let src_wts = &st.h_carry_wts.as_mut().unwrap().as_f32_mut()
                                [..carry_len * SOLOSPEC_CARRY_TOPK];
                            carry_ids[SOLOSPEC_CARRY_TOPK..(1 + carry_len) * SOLOSPEC_CARRY_TOPK]
                                .copy_from_slice(src_ids);
                            carry_wts[SOLOSPEC_CARRY_TOPK..(1 + carry_len) * SOLOSPEC_CARRY_TOPK]
                                .copy_from_slice(src_wts);
                        }

                        spec_stats.rounds += 1;
                        spec_stats.total_drafted += LITETREE_BUDGET - 1;
                        spec_stats.total_accepted += commit_len.saturating_sub(1);
                        decode_steps += commit_len;

                        if aborted {
                            break;
                        }
                        if let Some(eos_tok) = hit_stop_tok {
                            if eos_tok == 248_046 && st.pos + 1 < st.max_ctx {
                                let p_eos = st.pos;
                                let eos_ok = (|| -> Result<(), Box<dyn Error>> {
                                    self.forward_chunk(
                                        st,
                                        &[eos_tok],
                                        p_eos,
                                        true,
                                        0,
                                        false,
                                        false,
                                        fwd_opts,
                                    )?;
                                    self.compute_stream.synchronize()?;
                                    Ok(())
                                })();
                                if eos_ok.is_ok() {
                                    decode_steps += 1;
                                    st.pos += 1;
                                    st.live_tokens.push(eos_tok);
                                } else {
                                    let _ = self.compute_stream.synchronize();
                                    st.invalidate_live();
                                }
                            }
                            finish_reason = "stop";
                            break;
                        }
                        continue;
                    }

                    // 1. Pass 1 (SoloSpec Draft): row 0 = pending `cur_tok`, rows 1..m = Top-8 Prediction Carry / mask.
                    //    Bidirectional full-attention + causal read-only GDN + unmerged rank-128 draft LoRA.
                    let t_dr = Instant::now();
                    carry_ids[..SOLOSPEC_CARRY_TOPK].fill(mask_id);
                    carry_ids[0] = cur_tok;
                    carry_wts[..SOLOSPEC_CARRY_TOPK].fill(0.0);
                    carry_wts[0] = 1.0;
                    {
                        let mask_embed = &self.solospec.as_ref().unwrap().mask_embed_f32;
                        let emb_dst = &mut st.h_embed.as_f32_mut()[..m * d];
                        self.embed.gather_weighted_f32(
                            &carry_ids[..m * SOLOSPEC_CARRY_TOPK],
                            &carry_wts[..m * SOLOSPEC_CARRY_TOPK],
                            m,
                            SOLOSPEC_CARRY_TOPK,
                            mask_id,
                            mask_embed,
                            emb_dst,
                        );
                    }
                    self.forward_chunk_solospec_draft(st, m, pos0, dice_cfg.is_none(), use_sparse_draft, fwd_opts)?;
                    if let Some(dcfg) = dice_cfg {
                        // Draft row j (1..m) denoises position `pos0 + j`, matching verifier row `j - 1`!
                        self.dice.sample_f32(
                            &self.compute_stream,
                            st.d_logits.at(vocab * 4),
                            st.d_argmax.at(4),
                            0,
                            0,
                            m - 1,
                            vocab,
                            vocab,
                            dcfg.seed,
                            (pos0 + 1) as u64,
                            dcfg.temperature,
                            dcfg.top_p,
                            0.0,
                        )?;
                        unsafe {
                            self.compute_stream.dtoh_async(
                                st.h_argmax.as_mut_ptr().add(4),
                                st.d_argmax.at(4),
                                (m - 1) * 4,
                            )?;
                        }
                    }
                    self.compute_stream.synchronize()?;
                    spec_stats.draft_secs += t_dr.elapsed().as_secs_f64();

                    let k = m - 1;
                    proposal[0] = cur_tok;
                    proposal[1..m].copy_from_slice(&st.h_argmax.as_i32_mut()[1..m]);

                    // 2. Pass 2 (Target Verify): unmodified base model (LoRA OFF, causal full-attn, read-only GDN).
                    let t_ver = Instant::now();
                    let record_tile_max = st
                        .solospec_p3
                        .as_ref()
                        .is_some_and(|p3| p3.can_record_tile_max(cold_len, m, pos0));
                    self.forward_chunk_solospec_verify(
                        st,
                        &proposal[..m],
                        pos0,
                        dice_cfg.is_none(),
                        false,
                        record_tile_max,
                        fwd_opts,
                    )?;
                    if let Some(dcfg) = dice_cfg {
                        self.dice.sample_f32(
                            &self.compute_stream,
                            st.d_logits.ptr(),
                            st.d_argmax.ptr(),
                            0,
                            0,
                            m,
                            vocab,
                            vocab,
                            dcfg.seed,
                            (pos0 + 1) as u64,
                            dcfg.temperature,
                            dcfg.top_p,
                            0.0,
                        )?;
                        unsafe {
                            self.compute_stream.dtoh_async(
                                st.h_argmax.as_mut_ptr(),
                                st.d_argmax.ptr(),
                                m * 4,
                            )?;
                        }
                    }
                    self.compute_stream.synchronize()?;
                    spec_stats.verify_secs += t_ver.elapsed().as_secs_f64();

                    // 3. Exact greedy / DICE acceptance (verifier row i predicts position `pos0 + i + 1` == `proposal[i + 1]`).
                    let argmax_ids = &st.h_argmax.as_i32_mut()[..m];
                    let mut emitted = Vec::with_capacity(m);
                    let mut accept_len = 0usize;
                    let mut hit_stop_tok: Option<i32> = None;
                    for i in 0..m {
                        let t_i = argmax_ids[i];
                        accept_len = i + 1;
                        if self.cfg.is_stop(t_i) {
                            hit_stop_tok = Some(t_i);
                            break;
                        }
                        emitted.push(t_i);
                        if i >= k || t_i != proposal[i + 1] {
                            break;
                        }
                    }

                    // 4. Stream emitted tokens BEFORE committing so aborts or max_tokens never over-commit.
                    let mut aborted = false;
                    let mut emitted_cnt = 0usize;
                    for &tok in &emitted {
                        if generated.len() >= max_tokens {
                            hit_stop_tok = None;
                            break;
                        }
                        generated.push(tok);
                        cur_tok = tok;
                        emitted_cnt += 1;
                        if !on_token(tok) {
                            finish_reason = "stop";
                            aborted = true;
                            hit_stop_tok = None;
                            break;
                        }
                    }
                    if generated.len() >= max_tokens && !aborted {
                        hit_stop_tok = None;
                    }
                    let commit_len = if aborted || emitted_cnt < emitted.len() {
                        emitted_cnt.max(1)
                    } else {
                        accept_len
                    };

                    // 5. Extract GPU Top-8 Prediction Carry for tail verifier rows `[commit_len .. m - 1)`
                    //    and commit ONLY `[0..commit_len)` into live GDN/conv/KV state in one batch.
                    let need_next_round = solospec_carry_enabled()
                        && !aborted
                        && hit_stop_tok.is_none()
                        && generated.len() < max_tokens
                        && pos0 + commit_len + 1 < st.max_ctx;
                    let carry_len = if need_next_round {
                        m.saturating_sub(commit_len + 1)
                    } else {
                        0
                    };
                    if carry_len > 0 {
                        let d_cids = st.d_carry_ids.as_ref().unwrap().ptr();
                        let d_cwts = st.d_carry_wts.as_ref().unwrap().ptr();
                        let h_cids_ptr = st.h_carry_ids.as_mut().unwrap().as_mut_ptr();
                        let h_cwts_ptr = st.h_carry_wts.as_mut().unwrap().as_mut_ptr();
                        self.ops.solospec_carry_topk8_f32(
                            &self.compute_stream,
                            st.d_logits.ptr(),
                            d_cids,
                            d_cwts,
                            carry_len,
                            commit_len,
                            vocab,
                            mask_id,
                        )?;
                        unsafe {
                            self.compute_stream.dtoh_async(
                                h_cids_ptr,
                                d_cids,
                                carry_len * SOLOSPEC_CARRY_TOPK * 4,
                            )?;
                            self.compute_stream.dtoh_async(
                                h_cwts_ptr,
                                d_cwts,
                                carry_len * SOLOSPEC_CARRY_TOPK * 4,
                            )?;
                        }
                    }

                    st.live_logits_tokens.clear();
                    st.live_logits = None;
                    let t_com = Instant::now();
                    self.commit_verify(st, &proposal[..commit_len])?;
                    self.compute_stream.synchronize()?;
                    spec_stats.commit_secs += t_com.elapsed().as_secs_f64();

                    carry_ids.fill(mask_id);
                    carry_wts.fill(0.0);
                    for r in 0..ss_width {
                        carry_wts[r * SOLOSPEC_CARRY_TOPK] = 1.0;
                    }
                    if carry_len > 0 {
                        let src_ids = &st.h_carry_ids.as_mut().unwrap().as_i32_mut()
                            [..carry_len * SOLOSPEC_CARRY_TOPK];
                        let src_wts = &st.h_carry_wts.as_mut().unwrap().as_f32_mut()
                            [..carry_len * SOLOSPEC_CARRY_TOPK];
                        carry_ids[SOLOSPEC_CARRY_TOPK..(1 + carry_len) * SOLOSPEC_CARRY_TOPK]
                            .copy_from_slice(src_ids);
                        carry_wts[SOLOSPEC_CARRY_TOPK..(1 + carry_len) * SOLOSPEC_CARRY_TOPK]
                            .copy_from_slice(src_wts);
                    }

                    spec_stats.rounds += 1;
                    spec_stats.total_drafted += k;
                    spec_stats.total_accepted += commit_len.saturating_sub(1);
                    decode_steps += commit_len;

                    if aborted {
                        break;
                    }
                    if let Some(eos_tok) = hit_stop_tok {
                        if eos_tok == 248_046 && st.pos + 1 < st.max_ctx {
                            let p_eos = st.pos;
                            let eos_ok = (|| -> Result<(), Box<dyn Error>> {
                                self.forward_chunk(
                                    st,
                                    &[eos_tok],
                                    p_eos,
                                    true,
                                    0,
                                    false,
                                    false,
                                    fwd_opts,
                                )?;
                                self.compute_stream.synchronize()?;
                                Ok(())
                            })();
                            if eos_ok.is_ok() {
                                decode_steps += 1;
                                st.pos += 1;
                                st.live_tokens.push(eos_tok);
                            } else {
                                let _ = self.compute_stream.synchronize();
                                st.invalidate_live();
                            }
                        }
                        finish_reason = "stop";
                        break;
                    }
                }
                self.compute_stream.synchronize()?;
            } else if use_dflash {
                let block_size = self.drafter.as_ref().unwrap().cfg.block_size;
                let mask_id = self.drafter.as_ref().unwrap().cfg.mask_token_id;
                let d = self.cfg.hidden_size;
                let use_hs = hybridspec_enabled();
                let hs_tier = if self.all_experts_in_vram {
                    VerifyCostTier::VramResident
                } else if self.all_experts_in_vram_plus_ram {
                    VerifyCostTier::TieredRam
                } else {
                    VerifyCostTier::TieredStreaming
                };
                let mut hs_ctrl = HybridSpecController::new(max_drafts.saturating_add(1), hs_tier);
                if self.use_ngram_copy {
                    self.ngram_index.clear();
                    self.ngram_index.extend_tokens(&st.live_tokens);
                }

                while generated.len() < max_tokens && st.pos + 1 < st.max_ctx {
                    let pos0 = st.pos;
                    let mut max_room = (st.max_ctx - 1 - pos0).min(VERIFY_MAX_ROWS);
                    if let Some(ev_pos) = st
                        .first_kv()
                        .and_then(|kv| kv.next_eviction_boundary(pos0))
                    {
                        max_room = max_room.min(ev_pos - pos0);
                    }
                    let remain_gen = max_tokens - generated.len();
                    let want_d = max_drafts
                        .min(block_size.saturating_sub(1))
                        .min(max_room.saturating_sub(1))
                        .min(remain_gen.saturating_sub(1));

                    if want_d == 0 {
                        // Single-token step (final token, max_ctx boundary, or eviction boundary)
                        st.live_logits_tokens.clear();
                        st.live_logits = None;
                        self.forward_chunk(st, &[cur_tok], pos0, true, 1, true, true, fwd_opts)?;
                        decode_steps += 1;
                        if let Some(dcfg) = dice_cfg {
                            self.dice.sample_f32(
                                &self.compute_stream,
                                st.d_logits.ptr(),
                                st.d_argmax.ptr(),
                                0,
                                0,
                                1,
                                vocab,
                                vocab,
                                dcfg.seed,
                                (pos0 + 1) as u64,
                                dcfg.temperature,
                                dcfg.top_p,
                                0.0,
                            )?;
                            unsafe {
                                self.compute_stream.dtoh_async(
                                    st.h_argmax.as_mut_ptr(),
                                    st.d_argmax.ptr(),
                                    4,
                                )?;
                            }
                        }
                        if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                            dr.ingest_taps(
                                &self.compute_stream,
                                &self.linear,
                                taps.ptr(),
                                1,
                                pos0,
                                self.ark_params.is_none().then_some(&mut st.drafter_ctx_log),
                            )?;
                        }
                        self.compute_stream.synchronize()?;
                        st.pos += 1;
                        st.live_tokens.push(cur_tok);
                        if self.use_ngram_copy {
                            self.ngram_index.record_accepted(0, false);
                            self.ngram_index.push_token(cur_tok);
                        }
                        let next_tok = st.h_argmax.as_i32_mut()[0];
                        if self.cfg.is_stop(next_tok) {
                            if next_tok == 248_046 && st.pos + 1 < st.max_ctx {
                                let p_eos = st.pos;
                                let eos_ok = (|| -> Result<(), Box<dyn Error>> {
                                    self.forward_chunk(
                                        st,
                                        &[next_tok],
                                        p_eos,
                                        true,
                                        0,
                                        false,
                                        true,
                                        fwd_opts,
                                    )?;
                                    if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                                        dr.ingest_taps(
                                            &self.compute_stream,
                                            &self.linear,
                                            taps.ptr(),
                                            1,
                                            p_eos,
                                            self.ark_params.is_none().then_some(&mut st.drafter_ctx_log),
                                        )?;
                                    }
                                    self.compute_stream.synchronize()?;
                                    Ok(())
                                })();
                                if eos_ok.is_ok() {
                                    decode_steps += 1;
                                    st.pos += 1;
                                    st.live_tokens.push(next_tok);
                                } else {
                                    let _ = self.compute_stream.synchronize();
                                    st.invalidate_live();
                                }
                            }
                            finish_reason = "stop";
                            break;
                        }
                        generated.push(next_tok);
                        cur_tok = next_tok;
                        if !on_token(next_tok) {
                            finish_reason = "stop";
                            break;
                        }
                        continue;
                    }

                    // 1. Propose `k` speculative tokens: try O(1) FlatNgramIndex prompt/history copy first,
                    //    up to 7 tokens (stays in fast m8 swapped-operand graph!), falling back to DFlash on novel spans.
                    let t_round = Instant::now();
                    let t_dr = Instant::now();
                    let copy_d = max_drafts
                        .min(7)
                        .min(max_room.saturating_sub(1))
                        .min(remain_gen.saturating_sub(1));
                    let mut hs_pred_accept: Option<f64> = None;
                    let lookup_hit = if self.use_ngram_copy && dice_cfg.is_none() && copy_d >= 2 {
                        self.ngram_index
                            .propose(cur_tok, copy_d)
                            .filter(|p| p.is_standalone_accepted())
                    } else {
                        None
                    };
                    let (drafts, used_lookup) = if let Some(lp) = lookup_hit {
                        let take = lp.tokens.len().min(copy_d);
                        (lp.tokens[..take].to_vec(), true)
                    } else {
                        let dr = self.drafter.as_mut().unwrap();
                        let embed = &self.embed;
                        let lm_head = &self.lm_head;
                        let lin = &self.linear;
                        // `self.dense_ctx()` would borrow the drafter as well.
                        let cx = DenseCtx {
                            exl3: self.exl3_dense.as_ref().map(|(k, s)| (k, s)),
                            lora_mid: self.lora_mid.as_ref(),
                        };
                        let stream = &self.compute_stream;
                        let eff_conf = if use_hs { 0.0 } else { conf_threshold };
                        let (mut ds, slot_probs) = if let Some(dcfg) = dice_cfg {
                            dr.propose_dice(
                                stream,
                                lin,
                                |toks, mask_ov, dst| embed.gather_bf16(toks, mask_id, mask_ov, dst),
                                |s, hn_ptr, logits_ptr, rows| {
                                    lm_head.forward(lin, cx, s, hn_ptr, d, logits_ptr, vocab, rows, true)
                                },
                                cur_tok,
                                pos0,
                                want_d,
                                eff_conf,
                                dcfg,
                            )?
                        } else {
                            dr.propose_with_probs(
                                stream,
                                lin,
                                |toks, mask_ov, dst| embed.gather_bf16(toks, mask_id, mask_ov, dst),
                                |s, hn_ptr, logits_ptr, rows| {
                                    lm_head.forward(lin, cx, s, hn_ptr, d, logits_ptr, vocab, rows, true)
                                },
                                cur_tok,
                                pos0,
                                want_d,
                                eff_conf,
                            )?
                        };
                        if use_hs && !ds.is_empty() {
                            let cum = HybridSpecController::marginals_to_cumulative(&slot_probs);
                            let chosen_k = hs_ctrl
                                .choose_draft_len_from_cumulative(&cum, 1, ds.len())
                                .max(1)
                                .min(ds.len());
                            ds.truncate(chosen_k);
                            hs_pred_accept =
                                Some(HybridSpecController::expected_accept_raw(&cum, chosen_k));
                        }
                        (ds, false)
                    };
                    spec_stats.draft_secs += t_dr.elapsed().as_secs_f64();
                    let k = drafts.len();
                    let mut verify_toks = Vec::with_capacity(1 + k);
                    verify_toks.push(cur_tok);
                    verify_toks.extend_from_slice(&drafts);
                    let m = verify_toks.len();

                    // 2. Single parallel target verify pass (non-mutating on conv/GDN state!) + capture taps + GPU greedy/DICE pick
                    let graphs_before = st.decode_graphs.len();
                    let t_ver = Instant::now();
                    self.forward_chunk(st, &verify_toks, pos0, false, m, true, true, fwd_opts)?;
                    let captured_graph = st.decode_graphs.len() > graphs_before;
                    if let Some(dcfg) = dice_cfg {
                        self.dice.sample_f32(
                            &self.compute_stream,
                            st.d_logits.ptr(),
                            st.d_argmax.ptr(),
                            0,
                            0,
                            m,
                            vocab,
                            vocab,
                            dcfg.seed,
                            (pos0 + 1) as u64,
                            dcfg.temperature,
                            dcfg.top_p,
                            0.0,
                        )?;
                        unsafe {
                            self.compute_stream.dtoh_async(
                                st.h_argmax.as_mut_ptr(),
                                st.d_argmax.ptr(),
                                m * 4,
                            )?;
                        }
                    }
                    self.compute_stream.synchronize()?;
                    spec_stats.verify_secs += t_ver.elapsed().as_secs_f64();

                    // 3. Exact greedy / DICE verification loop (reads 32-byte GPU pick directly; zero 8 MB logit DtoH!)
                    let argmax_ids = &st.h_argmax.as_i32_mut()[..m];
                    let mut emitted = Vec::with_capacity(m);
                    let mut accept_len = 0usize;
                    let mut hit_stop_tok: Option<i32> = None;
                    for i in 0..m {
                        let t_i = argmax_ids[i];
                        accept_len = i + 1;
                        if self.cfg.is_stop(t_i) {
                            hit_stop_tok = Some(t_i);
                            break;
                        }
                        emitted.push(t_i);
                        if i >= k || t_i != drafts[i] {
                            break;
                        }
                    }

                    // 4. Stream emitted tokens BEFORE committing so callback aborts or max_tokens
                    //    caps never commit un-emitted tokens into GDN/conv/KV state or live_tokens!
                    let mut aborted = false;
                    let mut emitted_cnt = 0usize;
                    for &tok in &emitted {
                        if generated.len() >= max_tokens {
                            hit_stop_tok = None;
                            break;
                        }
                        generated.push(tok);
                        cur_tok = tok;
                        emitted_cnt += 1;
                        if !on_token(tok) {
                            finish_reason = "stop";
                            aborted = true;
                            hit_stop_tok = None;
                            break;
                        }
                    }
                    if generated.len() >= max_tokens && !aborted {
                        hit_stop_tok = None;
                    }
                    let commit_len = if aborted || emitted_cnt < emitted.len() {
                        emitted_cnt.max(1)
                    } else {
                        accept_len
                    };

                    // 5. Commit ONLY consumed prefix `[0..commit_len)` to GDN/conv state + drafter KV rings (ZERO sync!)
                    st.live_logits_tokens.clear();
                    st.live_logits = None;
                    let t_com = Instant::now();
                    self.commit_verify(st, &verify_toks[..commit_len])?;
                    if self.use_ngram_copy {
                        self.ngram_index
                            .record_accepted(commit_len.saturating_sub(1), used_lookup);
                        self.ngram_index.extend_tokens(&verify_toks[..commit_len]);
                    }
                    if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                        dr.ingest_taps_async(
                            &self.compute_stream,
                            &self.linear,
                            taps.ptr(),
                            commit_len,
                            pos0,
                            self.ark_params.is_none().then_some(&mut st.drafter_ctx_log),
                        )?;
                    }
                    spec_stats.commit_secs += t_com.elapsed().as_secs_f64();

                    spec_stats.rounds += 1;
                    spec_stats.total_drafted += k;
                    spec_stats.total_accepted += commit_len.saturating_sub(1);
                    decode_steps += commit_len;
                    if let Some(pred_acc) = hs_pred_accept {
                        if !aborted && hit_stop_tok.is_none() {
                            hs_ctrl.observe_round_ext(
                                m,
                                pred_acc,
                                accept_len.saturating_sub(1),
                                t_round.elapsed().as_secs_f64() * 1000.0,
                                captured_graph,
                            );
                        }
                    }

                    if aborted {
                        break;
                    }
                    if let Some(eos_tok) = hit_stop_tok {
                        if eos_tok == 248_046 && st.pos + 1 < st.max_ctx {
                            let p_eos = st.pos;
                            let eos_ok = (|| -> Result<(), Box<dyn Error>> {
                                self.forward_chunk(
                                    st,
                                    &[eos_tok],
                                    p_eos,
                                    true,
                                    0,
                                    false,
                                    true,
                                    fwd_opts,
                                )?;
                                if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                                    dr.ingest_taps(
                                        &self.compute_stream,
                                        &self.linear,
                                        taps.ptr(),
                                        1,
                                        p_eos,
                                        self.ark_params.is_none().then_some(&mut st.drafter_ctx_log),
                                    )?;
                                }
                                self.compute_stream.synchronize()?;
                                Ok(())
                            })();
                            if eos_ok.is_ok() {
                                decode_steps += 1;
                                st.pos += 1;
                                st.live_tokens.push(eos_tok);
                            } else {
                                let _ = self.compute_stream.synchronize();
                                st.invalidate_live();
                            }
                        }
                        finish_reason = "stop";
                        break;
                    }
                }
                self.compute_stream.synchronize()?;
                if let Some(ref mut dr) = self.drafter {
                    dr.flush_ctx_log(&mut st.drafter_ctx_log);
                }
            } else {
                let has_dr = self.drafter.is_some();
                let greedy = crate::dice::is_effective_greedy(temperature, top_p);
                let gpu_pick = greedy || dice_cfg.is_some();
                while generated.len() < max_tokens && st.pos + 1 < st.max_ctx {
                    let pos0 = st.pos;
                    st.live_logits_tokens.clear();
                    st.live_logits = None;
                    self.forward_chunk(st, &[cur_tok], pos0, true, 1, gpu_pick, has_dr, fwd_opts)?;
                    decode_steps += 1;
                    if let Some(dcfg) = dice_cfg {
                        self.dice.sample_f32(
                            &self.compute_stream,
                            st.d_logits.ptr(),
                            st.d_argmax.ptr(),
                            0,
                            0,
                            1,
                            vocab,
                            vocab,
                            dcfg.seed,
                            (pos0 + 1) as u64,
                            dcfg.temperature,
                            dcfg.top_p,
                            0.0,
                        )?;
                        unsafe {
                            self.compute_stream.dtoh_async(
                                st.h_argmax.as_mut_ptr(),
                                st.d_argmax.ptr(),
                                4,
                            )?;
                        }
                    }
                    if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                        dr.ingest_taps(
                            &self.compute_stream,
                            &self.linear,
                            taps.ptr(),
                            1,
                            pos0,
                            self.ark_params.is_none().then_some(&mut st.drafter_ctx_log),
                        )?;
                    }
                    self.compute_stream.synchronize()?;
                    st.pos += 1;
                    st.live_tokens.push(cur_tok);

                    let next_tok = if gpu_pick {
                        st.h_argmax.as_i32_mut()[0]
                    } else {
                        let logits = &st.h_logits.as_f32_mut()[..vocab];
                        sample_next_token(logits, temperature, top_p, &mut rng)
                    };
                    if self.cfg.is_stop(next_tok) {
                        if next_tok == 248_046 && st.pos + 1 < st.max_ctx {
                            let p_eos = st.pos;
                            let eos_ok = (|| -> Result<(), Box<dyn Error>> {
                                self.forward_chunk(
                                    st,
                                    &[next_tok],
                                    p_eos,
                                    true,
                                    0,
                                    false,
                                    has_dr,
                                    fwd_opts,
                                )?;
                                if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                                    dr.ingest_taps(
                                        &self.compute_stream,
                                        &self.linear,
                                        taps.ptr(),
                                        1,
                                        p_eos,
                                        self.ark_params.is_none().then_some(&mut st.drafter_ctx_log),
                                    )?;
                                }
                                self.compute_stream.synchronize()?;
                                Ok(())
                            })();
                            if eos_ok.is_ok() {
                                decode_steps += 1;
                                st.pos += 1;
                                st.live_tokens.push(next_tok);
                            } else {
                                let _ = self.compute_stream.synchronize();
                                st.invalidate_live();
                            }
                        }
                        finish_reason = "stop";
                        break;
                    }
                    generated.push(next_tok);
                    cur_tok = next_tok;
                    if !on_token(next_tok) {
                        finish_reason = "stop";
                        break;
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = decode_res {
            let _ = self.compute_stream.synchronize();
            st.invalidate_live();
            return Err(e);
        }
        let decode_secs = t_dec.elapsed().as_secs_f64();
        // Flush any remaining async drafter context and save turn-end multi-turn prefix snapshot
        if let Some(ref mut dr) = self.drafter {
            dr.flush_ctx_log(&mut st.drafter_ctx_log);
        }
        if (st.prefix_cache_slots > 0 || st.prefix_disk.is_some())
            && st.live_is_exact
            && st.pos > prompt_tokens.len()
            && st.pos == st.live_tokens.len()
        {
            if let Err(e) = st.save_snapshot(&self.compute_stream, &self.cfg, None) {
                let _ = self.compute_stream.synchronize();
                st.invalidate_live();
                eprintln!("[prefix-cache] warning: failed to save turn-end snapshot: {e}");
            }
        }
        if self.prof_enabled && self.prof.calls > 0 {
            let c = self.prof.calls as f64;
            eprintln!(
                "[qwen35 prof] calls={} avg_rows={:.2} | per-call ms: lin_attn={:.2} full_attn={:.2} shared_mlp={:.2} moe={:.2} lm_head={:.2}",
                self.prof.calls,
                self.prof.total_rows as f64 / c,
                self.prof.attn_lin_secs * 1e3 / c,
                self.prof.attn_full_secs * 1e3 / c,
                self.prof.shared_mlp_secs * 1e3 / c,
                self.prof.moe_secs * 1e3 / c,
                self.prof.lm_head_secs * 1e3 / c,
            );
        }

        Ok(GenerateResult {
            generated_tokens: generated,
            decode_steps,
            finish_reason,
            prompt_tokens: prompt_tokens.len(),
            prefix_cached_tokens,
            prefix_from_disk,
            prefill_secs,
            decode_secs,
            spec_stats,
        })
    }

    fn pool_stats_snapshot(&self) -> PoolStats {
        self.moe
            .as_ref()
            .map_or_else(PoolStats::default, |m| m.pool.stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch_step(
        &mut self,
        st: &mut Qwen35MoeState,
        ws: &mut Qwen35BatchWorkspace,
        tokens: &[i32],
        slot_map: &[i32],
        row_rope_pos: &[i32],
        row_suffix_idx: &[i32],
        row_suffix_len: &[i32],
        prefix_len: usize,
        max_suffix_len: usize,
        compute_logits: bool,
        all_greedy: bool,
        fwd_opts: ForwardOpts,
    ) -> Result<(), Box<dyn Error>> {
        let b = tokens.len();
        assert!(b > 0 && b <= ws.wave_b && b <= VERIFY_MAX_ROWS);
        if max_suffix_len > ws.suffix_cap {
            return Err(format!(
                "batched suffix length {max_suffix_len} exceeds workspace capacity {}",
                ws.suffix_cap
            )
            .into());
        }
        let d = self.cfg.hidden_size;
        let c_dim = self.cfg.linear_qkv_dim();
        let val_dim = self.cfg.linear_val_dim();
        let nh_k = self.cfg.linear_num_key_heads;
        let nh_v = self.cfg.linear_num_value_heads;
        let nh_q = self.cfg.num_attention_heads;
        let nh_kv = self.cfg.num_key_value_heads;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

        // 1. Gather embeddings on host and upload x_f32[b, D] + packed metadata `[slot_map, rope_pos, sidx, slen]`
        {
            let emb_dst = &mut st.h_embed.as_f32_mut()[..b * d];
            self.embed.gather_f32(tokens, emb_dst);
        }
        {
            let meta = ws.h_meta.as_i32_mut();
            let stride = MAX_SHARED_PREFIX_BATCH;
            meta[..b].copy_from_slice(slot_map);
            meta[stride..stride + b].copy_from_slice(row_rope_pos);
            meta[2 * stride..2 * stride + b].copy_from_slice(row_suffix_idx);
            meta[3 * stride..3 * stride + b].copy_from_slice(row_suffix_len);
        }
        unsafe {
            self.compute_stream
                .htod_async(st.x_f32.ptr(), st.h_embed.as_ptr(), b * d * 4)?;
            self.compute_stream.htod_async(
                ws.d_meta.ptr(),
                ws.h_meta.as_ptr(),
                4 * MAX_SHARED_PREFIX_BATCH * 4,
            )?;
        }
        let d_slot_map = ws.d_meta.ptr();
        let d_row_rope_pos = ws.d_meta.at(MAX_SHARED_PREFIX_BATCH * 4);
        let d_row_suffix_idx = ws.d_meta.at(2 * MAX_SHARED_PREFIX_BATCH * 4);
        let d_row_suffix_len = ws.d_meta.at(3 * MAX_SHARED_PREFIX_BATCH * 4);

        // 2. All decoder layers (reusing shared read-only prefix KV + per-branch recurrent/suffix state)
        for l in 0..self.layers.len() {
            self.ops.rmsnorm(
                &self.compute_stream,
                st.x_f32.ptr(),
                self.layers[l].input_layernorm.ptr(),
                st.normed.ptr(),
                b,
                d,
                eps,
                true,
            )?;

            match &self.layers[l].attn {
                LayerAttn::Linear(la) => {
                    let li = la.lin_idx;
                    let qkvz_stride = c_dim + val_dim;
                    la.in_proj_qkvz.forward(
                        &self.linear,
                        self.dense_ctx(),
                        &self.compute_stream,
                        st.normed.ptr(),
                        d,
                        st.qkvz_raw.ptr(),
                        qkvz_stride,
                        b,
                        false,
                    )?;
                    self.linear.linear_bf16(
                        &self.compute_stream,
                        st.normed.ptr(),
                        d,
                        la.in_proj_ab.ptr(),
                        st.ab_f32.ptr(),
                        2 * nh_v,
                        b,
                        2 * nh_v,
                        d,
                        true,
                    )?;
                    self.ops.conv1d_silu_batched(
                        &self.compute_stream,
                        st.qkvz_raw.ptr(),
                        la.conv1d_w.ptr(),
                        ws.conv_states[li].ptr(),
                        st.qkv_conv.ptr(),
                        d_slot_map,
                        b,
                        c_dim,
                        qkvz_stride,
                    )?;
                    self.ops.gdn_step_batched(
                        &self.compute_stream,
                        st.qkv_conv.ptr(),
                        st.ab_f32.ptr(),
                        st.ab_f32.at(nh_v * 4),
                        la.a_log.ptr(),
                        la.dt_bias.ptr(),
                        ws.gdn_states[li].ptr(),
                        st.gdn_out_f32.ptr(),
                        d_slot_map,
                        b,
                        nh_k,
                        nh_v,
                        2 * nh_v,
                    )?;
                    self.ops.rmsnorm_gated_strided(
                        &self.compute_stream,
                        st.gdn_out_f32.ptr(),
                        st.qkvz_raw.at(c_dim * 2),
                        la.norm_w.ptr(),
                        st.attn_out_bf16.ptr(),
                        b * nh_v,
                        nh_v,
                        qkvz_stride,
                        eps,
                    )?;
                    la.out_proj.forward(
                        &self.linear,
                        self.dense_ctx(),
                        &self.compute_stream,
                        st.attn_out_bf16.ptr(),
                        val_dim,
                        st.sub_out_f32.ptr(),
                        d,
                        b,
                        true,
                    )?;
                }
                LayerAttn::Full(fa) => {
                    let fi = fa.full_idx;
                    let qg_dim = nh_q * 512;
                    let kv_dim = nh_kv * 256;
                    let qkv_stride = qg_dim + 2 * kv_dim;
                    fa.qkv_proj.forward(
                        &self.linear,
                        self.dense_ctx(),
                        &self.compute_stream,
                        st.normed.ptr(),
                        d,
                        st.qkv_full_raw.ptr(),
                        qkv_stride,
                        b,
                        false,
                    )?;
                    self.ops.qkv_prep_rope_kv_batched(
                        &self.compute_stream,
                        st.qkv_full_raw.ptr(),
                        st.qkv_full_raw.at(qg_dim * 2),
                        st.qkv_full_raw.at((qg_dim + kv_dim) * 2),
                        fa.q_norm_w.ptr(),
                        fa.k_norm_w.ptr(),
                        st.q_rot.ptr(),
                        ws.suffix_k[fi].ptr(),
                        ws.suffix_v[fi].ptr(),
                        d_slot_map,
                        d_row_rope_pos,
                        d_row_suffix_idx,
                        b,
                        nh_q,
                        nh_kv,
                        self.cfg.rotary_dim,
                        ws.suffix_cap,
                        self.cfg.rope_theta,
                        eps,
                        qkv_stride,
                        qkv_stride,
                    )?;

                    // Shared-prefix attention precision invariant:
                    // `st.kv_caches[fi]` stays read-only at its post-prefill quantization boundary
                    // (WHT-Q4 cold + BF16 sink/hot) while per-branch suffix tokens live in full BF16
                    // inside `ws.suffix_k/v`. We intentionally avoid evicting prefix hot rows mid-batch
                    // so shared prefix state is never mutated or duplicated per branch (yielding equal
                    // or strictly higher BF16 precision than mid-decode WHT-Q4 eviction).
                    let kv = st.kv_caches[fi]
                        .as_ref()
                        .ok_or("shared-prefix batch decode is unsupported when Ark-GDN is active")?;
                    let cold_len = kv.cold_len();
                    let hot_start = kv.hot_start();
                    let hot_len = prefix_len.saturating_sub(hot_start);
                    let max_total = (st.part_slots / b).min(32);
                    let n_suffix_splits = ((max_suffix_len + 127) / 128).clamp(1, 4).min(max_total.saturating_sub(2).max(1));
                    let total_splits = if cold_len > 0 {
                        let n_hot_splits = if hot_len > 0 {
                            ((hot_len + 255) / 256).clamp(1, 8).min(max_total - n_suffix_splits - 1)
                        } else {
                            0
                        };
                        let n_cold_splits = (max_total - n_hot_splits - n_suffix_splits)
                            .min(((cold_len + 255) / 256).max(1))
                            .max(1);
                        let tot = n_cold_splits + n_hot_splits + n_suffix_splits;
                        kv.attend_cold_splitk(
                            &self.tkv,
                            &self.compute_stream,
                            st.q_rot.ptr(),
                            nh_q * 256,
                            st.part_m.ptr(),
                            st.part_l.ptr(),
                            st.part_o.ptr(),
                            b,
                            nh_q,
                            n_cold_splits,
                            tot,
                            scale,
                        )?;
                        if n_hot_splits > 0 {
                            self.ops.gqa_split_part_shared_prefix(
                                &self.compute_stream,
                                st.q_rot.ptr(),
                                kv.hot_k_ptr(),
                                kv.hot_v_ptr(),
                                st.part_m.ptr(),
                                st.part_l.ptr(),
                                st.part_o.ptr(),
                                b,
                                nh_q,
                                nh_kv,
                                n_hot_splits,
                                hot_start,
                                prefix_len,
                                kv.hot_cap,
                                scale,
                                n_cold_splits,
                                tot,
                            )?;
                        }
                        self.ops.gqa_suffix_part_batched(
                            &self.compute_stream,
                            st.q_rot.ptr(),
                            ws.suffix_k[fi].ptr(),
                            ws.suffix_v[fi].ptr(),
                            st.part_m.ptr(),
                            st.part_l.ptr(),
                            st.part_o.ptr(),
                            d_slot_map,
                            d_row_suffix_len,
                            b,
                            nh_q,
                            nh_kv,
                            ws.suffix_cap,
                            n_suffix_splits,
                            scale,
                            n_cold_splits + n_hot_splits,
                            tot,
                        )?;
                        tot
                    } else {
                        let q_groups = (nh_q + 7) / 8;
                        let r_tiles = (b + 3) / 4;
                        let n_hot_splits = if hot_len >= 128 {
                            (82 / (r_tiles * q_groups).max(1))
                                .clamp(1, (max_total - n_suffix_splits).max(1))
                        } else if hot_len > 0 {
                            1
                        } else {
                            0
                        };
                        let tot = n_hot_splits + n_suffix_splits;
                        if n_hot_splits > 0 {
                            self.ops.gqa_split_part_shared_prefix(
                                &self.compute_stream,
                                st.q_rot.ptr(),
                                kv.hot_k_ptr(),
                                kv.hot_v_ptr(),
                                st.part_m.ptr(),
                                st.part_l.ptr(),
                                st.part_o.ptr(),
                                b,
                                nh_q,
                                nh_kv,
                                n_hot_splits,
                                0,
                                prefix_len,
                                kv.hot_cap,
                                scale,
                                0,
                                tot,
                            )?;
                        }
                        self.ops.gqa_suffix_part_batched(
                            &self.compute_stream,
                            st.q_rot.ptr(),
                            ws.suffix_k[fi].ptr(),
                            ws.suffix_v[fi].ptr(),
                            st.part_m.ptr(),
                            st.part_l.ptr(),
                            st.part_o.ptr(),
                            d_slot_map,
                            d_row_suffix_len,
                            b,
                            nh_q,
                            nh_kv,
                            ws.suffix_cap,
                            n_suffix_splits,
                            scale,
                            n_hot_splits,
                            tot,
                        )?;
                        tot
                    };
                    self.ops.gqa_split_reduce_gated_strided(
                        &self.compute_stream,
                        st.part_m.ptr(),
                        st.part_l.ptr(),
                        st.part_o.ptr(),
                        st.qkv_full_raw.ptr(),
                        st.attn_out_bf16.ptr(),
                        b,
                        nh_q,
                        total_splits,
                        qkv_stride,
                    )?;
                    fa.o_proj.forward(
                        &self.linear,
                        self.dense_ctx(),
                        &self.compute_stream,
                        st.attn_out_bf16.ptr(),
                        nh_q * 256,
                        st.sub_out_f32.ptr(),
                        d,
                        b,
                        true,
                    )?;
                }
            }

            // Residual add + post-attention RMSNorm + Dense/MoE FFN
            self.ops
                .residual_add_f32(&self.compute_stream, st.x_f32.ptr(), st.sub_out_f32.ptr(), b * d)?;
            self.ops.rmsnorm(
                &self.compute_stream,
                st.x_f32.ptr(),
                self.layers[l].post_attention_layernorm.ptr(),
                st.normed.ptr(),
                b,
                d,
                eps,
                true,
            )?;
            match &self.layers[l].ffn {
                LayerFfn::Dense {
                    gate_up_proj,
                    down_proj,
                } => {
                    let inter = self.cfg.intermediate_size;
                    gate_up_proj.forward(
                        &self.linear,
                        self.dense_ctx(),
                        &self.compute_stream,
                        st.normed.ptr(),
                        d,
                        st.sh_gu.ptr(),
                        2 * inter,
                        b,
                        false,
                    )?;
                    self.linear.swiglu_split_bf16(
                        &self.compute_stream,
                        st.sh_gu.ptr(),
                        st.sh_act.ptr(),
                        b,
                        inter,
                        0.0,
                    )?;
                    down_proj.forward(
                        &self.linear,
                        self.dense_ctx(),
                        &self.compute_stream,
                        st.sh_act.ptr(),
                        inter,
                        st.sub_out_f32.ptr(),
                        d,
                        b,
                        true,
                    )?;
                    self.ops.residual_add_f32(
                        &self.compute_stream,
                        st.x_f32.ptr(),
                        st.sub_out_f32.ptr(),
                        b * d,
                    )?;
                }
                LayerFfn::Moe { .. } => {
                    self.run_layer_moe_block(st, l, b, fwd_opts, SoloSpecPassMode::Normal)?;
                    let ms = st.moe.as_ref().expect("MoE state required");
                    self.ops.moe_residual_add(
                        &self.compute_stream,
                        st.x_f32.ptr(),
                        ms.routed_out_f32.ptr(),
                        ms.sh_out_f32.ptr(),
                        ms.sh_gate_logit.ptr(),
                        b,
                        d,
                    )?;
                }
            }
        }

        // 3. Final norm + lm_head (skipped on pure prompt-suffix steps)
        if compute_logits {
            let vocab = self.cfg.vocab_size;
            self.ops.rmsnorm(
                &self.compute_stream,
                st.x_f32.ptr(),
                self.final_norm.ptr(),
                st.normed.ptr(),
                b,
                d,
                eps,
                true,
            )?;
            self.lm_head.forward(
                &self.linear,
                self.dense_ctx(),
                &self.compute_stream,
                st.normed.ptr(),
                d,
                st.d_logits.ptr(),
                vocab,
                b,
                true,
            )?;
            if all_greedy {
                self.ops.argmax_f32(
                    &self.compute_stream,
                    st.d_logits.ptr(),
                    st.argmax_part_val.ptr(),
                    st.argmax_part_idx.ptr(),
                    st.d_argmax.ptr(),
                    b,
                    vocab,
                )?;
                unsafe {
                    self.compute_stream
                        .dtoh_async(st.h_argmax.as_mut_ptr(), st.d_argmax.ptr(), b * 4)?;
                }
            } else {
                unsafe {
                    self.compute_stream.dtoh_async(
                        st.h_logits.as_mut_ptr(),
                        st.d_logits.ptr(),
                        b * vocab * 4,
                    )?;
                }
            }
        }
        self.compute_stream.synchronize()?;
        Ok(())
    }

    /// Native lockstep shared-prefix batched decode (`B=2..=8` per wave, 0 MiB retained idle VRAM).
    ///
    /// Prefills `req.shared_prefix_tokens` (+ optional `shared_vision_spans`) ONCE via `prefill_cached`,
    /// forks ephemeral per-branch GDN/Conv1D states and private BF16 suffix KV caches, and leaves
    /// `st` untouched at `pos == shared_prefix_tokens.len()` during native batched waves.
    pub fn generate_batch_shared_prefix(
        &mut self,
        st: &mut Qwen35MoeState,
        req: &SharedPrefixBatchRequest<'_>,
        on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool,
    ) -> Result<SharedPrefixBatchResult, Box<dyn Error>> {
        if req.seqs.is_empty() {
            return Err("empty shared-prefix batch request".into());
        }
        if req.shared_prefix_tokens.is_empty() {
            return Err("empty shared_prefix_tokens".into());
        }
        validate_vision_spans(
            req.shared_prefix_tokens.len(),
            self.cfg.hidden_size,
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
            let pool_start = self.pool_stats_snapshot();
            let res = self.generate_stream(
                st,
                prompt_slice,
                req.shared_vision_spans,
                spec.max_tokens,
                req.max_drafts,
                req.conf_threshold,
                spec.temperature,
                spec.top_p,
                spec.seed,
                req.fwd_opts,
                &mut |tok| {
                    on_event(BatchEvent::Token {
                        seq_idx: 0,
                        token: tok,
                    })
                },
            )?;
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
                pool_stats_start: pool_start,
                pool_stats: self.pool_stats_snapshot(),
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
            if full_len >= st.max_ctx {
                return Err(format!(
                    "batch sequence {i} prompt length {full_len} >= max_ctx {}",
                    st.max_ctx
                )
                .into());
            }
        }
        if req.seqs.iter().all(|s| s.max_tokens == 0) {
            let pool_now = self.pool_stats_snapshot();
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
                    pool_stats_start: pool_now,
                    pool_stats: pool_now,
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

        let c_dim = self.cfg.linear_qkv_dim();
        let nh_v = self.cfg.linear_num_value_heads;
        let nh_kv = self.cfg.num_key_value_heads;
        let n_lin = st.conv_states.len();
        let n_full = st.kv_caches.iter().flatten().count();
        let kv_row_bytes = nh_kv * 256 * 2;
        let fixed_per_slot = n_lin * (3 * c_dim * 2 + nh_v * 128 * 128 * 4);
        let kv_per_slot_tok = n_full * 2 * kv_row_bytes;

        // Bound lockstep wave width by the tiered expert cache capacity so a wave's worst-case
        // union of `wave_b * top_k` distinct experts can never exceed any VRAM/RAM cache partition.
        // A ragged pool holds any one layer whole, so it sets no bound.
        let (vram_hc, ram_hc) = self.moe.as_ref().filter(|mr| !mr.pool.is_ragged()).map_or((None, None), |mr| {
            (
                Some(mr.pool.vram_hot_cold_slots()),
                Some(mr.pool.ram_hot_cold_slots()),
            )
        });
        let max_cache_wave_b = qwen35_cache_wave_cap(
            self.all_experts_in_vram,
            self.cfg.num_experts_per_tok,
            vram_hc,
            ram_hc,
        );

        // Check before running shared prefill whether every branch needing a GPU wave fits in at
        // least a 1-branch ephemeral workspace at its worst-case growth cap (and that expert cache
        // capacity supports multi-branch waves). Checking before prefill avoids both wasted prefill
        // work and self-cached `cached_tokens` inflation on cold prompts.
        let (free_vram_pre, _) = self.ctx.mem_info()?;
        let hard_floor_pre = free_vram_pre.saturating_sub(64 << 20);
        let branch_needs_wave = |spec: &BatchSeqSpec<'_>| -> bool {
            spec.max_tokens > 0
                && !(spec.suffix_tokens.is_empty()
                    && (spec.max_tokens <= 1 || prefix_len + 1 >= st.max_ctx))
        };
        let any_needs_wave = req.seqs.iter().any(branch_needs_wave);
        let single_slot_fits_all = !self.is_ark_gdn()
            && (!any_needs_wave || max_cache_wave_b >= 2)
            && req.seqs.iter().all(|spec| {
                if !branch_needs_wave(spec) {
                    return true;
                }
                let init_gen = usize::from(spec.suffix_tokens.is_empty());
                let need = branch_max_suffix_steps(
                    prefix_len,
                    spec.suffix_tokens.len(),
                    spec.max_tokens,
                    init_gen,
                    st.max_ctx,
                );
                qwen35_wave_peak_vram_bytes(1, need, fixed_per_slot, kv_per_slot_tok)
                    <= hard_floor_pre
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
                let pool_start = self.pool_stats_snapshot();
                let res = match self.generate_stream(
                    st,
                    prompt_slice,
                    req.shared_vision_spans,
                    spec.max_tokens,
                    req.max_drafts,
                    req.conf_threshold,
                    spec.temperature,
                    spec.top_p,
                    spec.seed,
                    req.fwd_opts,
                    &mut |tok| {
                        on_event(BatchEvent::Token {
                            seq_idx: idx,
                            token: tok,
                        })
                    },
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        st.invalidate_live();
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
                    pool_stats_start: pool_start,
                    pool_stats: self.pool_stats_snapshot(),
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

        let prefill_pool_start = self.pool_stats_snapshot();
        let t_pf = Instant::now();
        let (first_logits, prefix_cached_tokens, prefix_from_disk) =
            self.prefill_cached(st, req.shared_prefix_tokens, req.shared_vision_spans)?;
        let prefill_secs = t_pf.elapsed().as_secs_f64();
        let shared_prefill_pool_delta =
            pool_stats_delta(self.pool_stats_snapshot(), prefill_pool_start);
        let mut rope_delta = st.rope_delta;

        struct BranchState<'a> {
            orig_idx: usize,
            spec: BatchSeqSpec<'a>,
            rng: u64,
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
            .map(|(orig_idx, &spec)| {
                let rng = if spec.seed == 0 {
                    0x9E37_79B9_7F4A_7C15u64
                } else {
                    spec.seed
                };
                BranchState {
                    orig_idx,
                    spec,
                    rng,
                    generated: Vec::with_capacity(spec.max_tokens.min(4096)),
                    finish_reason: "length",
                    suffix_consumed: 0,
                    pending_first_tok: None,
                    next_input_tok: 0,
                    pos: prefix_len,
                    suffix_written: 0,
                    executed_steps: 0,
                    done: false,
                }
            })
            .collect();
        let mut finalized: Vec<Option<BatchSeqResult>> = vec![None; req.seqs.len()];

        let finalize_branch = |br: &mut BranchState<'_>,
                               wave_prefill_tokens: usize,
                               wave_prefill_secs: f64,
                               branch_decode_secs: f64,
                               wave_id: usize,
                               pool_stats_start: PoolStats,
                               pool_stats: PoolStats,
                               native_batched: bool,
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
                pool_stats_start,
                pool_stats,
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

        let pre_wave_stats = self.pool_stats_snapshot();
        // Complete zero-wave branches (max_tokens==0, immediate EOS, or max_tokens==1 with empty suffix)
        // right away; defer emitting the first token of multi-token empty-suffix branches until their
        // wave workspace is admitted so a dynamic low-VRAM fallback can run cleanly with zero duplicates.
        for br in &mut branches {
            if br.spec.max_tokens == 0 {
                br.finish_reason = "length";
                finalize_branch(br, 0, 0.0, 0.0, 0, pre_wave_stats, pre_wave_stats, false, &mut finalized, on_event);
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
                        self.cfg.vocab_size,
                        dcfg.seed,
                        req.shared_prefix_tokens.len() as u64,
                        dcfg.temperature,
                        dcfg.top_p,
                        0.0,
                    )
                } else {
                    sample_next_token(
                        &first_logits,
                        br.spec.temperature,
                        br.spec.top_p,
                        &mut br.rng,
                    )
                };
                if self.cfg.is_stop(tok) {
                    br.finish_reason = "stop";
                    finalize_branch(br, 0, 0.0, 0.0, 0, pre_wave_stats, pre_wave_stats, false, &mut finalized, on_event);
                } else if br.spec.max_tokens <= 1 || br.pos + 1 >= st.max_ctx {
                    br.generated.push(tok);
                    let keep = on_event(BatchEvent::Token {
                        seq_idx: br.orig_idx,
                        token: tok,
                    });
                    br.finish_reason = if keep { "length" } else { "stop" };
                    finalize_branch(br, 0, 0.0, 0.0, 0, pre_wave_stats, pre_wave_stats, false, &mut finalized, on_event);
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

        let biased_decode_routing = !self.all_experts_in_vram
            && (req.fwd_opts.residency_bias > 0.0
                || req.fwd_opts.dyn_topk_mass > 0.0
                || req.fwd_opts.nvme_mass > 0.0
                || req.fwd_opts.nvme_prune_prob > 0.0
                || req.fwd_opts.zero_stall_mass > 0.0);

        let mut wave_count = 0usize;
        let mut next_metric_wave_id = 0usize;
        let mut st_at_prefix = true;
        if !pending_indices.is_empty() {
            let mut cursor = 0usize;
            while cursor < pending_indices.len() {
                let rem = &pending_indices[cursor..];
                let (free_vram, _) = self.ctx.mem_info()?;
                let budget = free_vram.saturating_sub(256 << 20);
                let hard_floor = free_vram.saturating_sub(64 << 20);
                let max_ctx = st.max_ctx;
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
                let mut wave_b = rem.len().min(max_cache_wave_b);
                let peak_est = loop {
                    let needed = calc_wave_max(wave_b);
                    let est = qwen35_wave_peak_vram_bytes(
                        wave_b,
                        needed,
                        fixed_per_slot,
                        kv_per_slot_tok,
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
                let pre_restore_stats = self.pool_stats_snapshot();
                let mut wave_restore_tokens = 0usize;
                let mut wave_restore_secs = 0.0f64;
                let alloc_outcome = if wave_b == 1 && peak_est > hard_floor {
                    WaveAllocOutcome::FallbackScalar
                } else {
                    if !st_at_prefix {
                        let t_restore = Instant::now();
                        let _ = self.prefill_cached(
                            st,
                            req.shared_prefix_tokens,
                            req.shared_vision_spans,
                        )?;
                        wave_restore_secs = t_restore.elapsed().as_secs_f64();
                        wave_restore_tokens = prefix_len;
                        rope_delta = st.rope_delta;
                        st_at_prefix = true;
                    }
                    let ctx_ref = &self.ctx;
                    let stream_ref = &self.compute_stream;
                    let st_ref: &Qwen35MoeState = st;
                    alloc_wave_with_oom_backoff(wave_b, |wb| {
                        let full_cap = calc_wave_max(wb).max(1);
                        let res = Qwen35BatchWorkspace::alloc(
                            ctx_ref,
                            stream_ref,
                            st_ref,
                            wb,
                            full_cap,
                            kv_row_bytes,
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
                        wave_count += 1;
                        let res = match self.generate_stream(
                            st,
                            prompt_slice,
                            req.shared_vision_spans,
                            spec.max_tokens,
                            req.max_drafts,
                            req.conf_threshold,
                            spec.temperature,
                            spec.top_p,
                            spec.seed,
                            req.fwd_opts,
                            &mut |tok| {
                                on_event(BatchEvent::Token {
                                    seq_idx: orig_idx,
                                    token: tok,
                                })
                            },
                        ) {
                            Ok(r) => r,
                            Err(e) => {
                                st.invalidate_live();
                                return Err(e);
                            }
                        };
                        st_at_prefix = false;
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
                            pool_stats_start: pre_restore_stats,
                            pool_stats: self.pool_stats_snapshot(),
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
                let post_restore_stats = self.pool_stats_snapshot();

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
                                pre_restore_stats,
                                post_restore_stats,
                                false,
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
                let mut step_rpos = Vec::with_capacity(wave_b);
                let mut step_sidx = Vec::with_capacity(wave_b);
                let mut step_slen = Vec::with_capacity(wave_b);
                let mut needs_logits_mask = Vec::with_capacity(wave_b);
                let mut suffix_sub: Vec<(i32, usize)> = Vec::with_capacity(wave_b);
                let mut decode_sub: Vec<(i32, usize)> = Vec::with_capacity(wave_b);
                let vocab = self.cfg.vocab_size;

                let wave_res: Result<(), Box<dyn Error>> = (|| {
                    while !active.is_empty() {
                        // Use exact routing (`ForwardOpts::default()`) on divergent prompt-suffix
                        // tokens to match scalar prefill, splitting mixed prompt/decode steps only
                        // when biased tiered MoE routing is enabled.
                        suffix_sub.clear();
                        decode_sub.clear();
                        for &item in &active {
                            let br = &branches[item.1];
                            if br.suffix_consumed < br.spec.suffix_tokens.len() {
                                suffix_sub.push(item);
                            } else {
                                decode_sub.push(item);
                            }
                        }
                        let sub_batches: [(&[(i32, usize)], ForwardOpts); 2] =
                            if !suffix_sub.is_empty()
                                && !decode_sub.is_empty()
                                && biased_decode_routing
                            {
                                [
                                    (&suffix_sub[..], ForwardOpts::default()),
                                    (&decode_sub[..], req.fwd_opts),
                                ]
                            } else if !suffix_sub.is_empty() && decode_sub.is_empty() {
                                [(&active[..], ForwardOpts::default()), (&[][..], req.fwd_opts)]
                            } else {
                                [(&active[..], req.fwd_opts), (&[][..], req.fwd_opts)]
                            };

                        let mut next_active = Vec::with_capacity(active.len());
                        for &(sub_rows, step_fwd_opts) in &sub_batches {
                            if sub_rows.is_empty() {
                                continue;
                            }
                            step_toks.clear();
                            step_slots.clear();
                            step_rpos.clear();
                            step_sidx.clear();
                            step_slen.clear();
                            needs_logits_mask.clear();

                            let mut any_needs_logits = false;
                            let mut all_greedy = true;
                            let mut sub_max_next_len = 1usize;
                            for &(slot, bi) in sub_rows {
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
                                let next_len = br.suffix_written + 1;
                                sub_max_next_len = sub_max_next_len.max(next_len);
                                step_toks.push(in_tok);
                                step_slots.push(slot);
                                step_rpos.push((br.pos as i32) + rope_delta);
                                step_sidx.push(br.suffix_written as i32);
                                step_slen.push(next_len as i32);
                                needs_logits_mask.push(needs_l);
                            }

                            self.forward_batch_step(
                                st,
                                &mut ws,
                                &step_toks,
                                &step_slots,
                                &step_rpos,
                                &step_sidx,
                                &step_slen,
                                prefix_len,
                                sub_max_next_len,
                                any_needs_logits,
                                all_greedy,
                                step_fwd_opts,
                            )?;
                            let step_pool_stats = self.pool_stats_snapshot();

                            for (row_i, &(slot, bi)) in sub_rows.iter().enumerate() {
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
                                    st.h_argmax.as_i32_mut()[row_i]
                                } else {
                                    let logits = &st.h_logits.as_f32_mut()
                                        [row_i * vocab..(row_i + 1) * vocab];
                                    sample_next_token(
                                        logits,
                                        br.spec.temperature,
                                        br.spec.top_p,
                                        &mut br.rng,
                                    )
                                };
                                if self.cfg.is_stop(tok) {
                                    br.finish_reason = "stop";
                                    finalize_branch(
                                        br,
                                        wave_restore_tokens,
                                        wave_restore_secs,
                                        t_wave.elapsed().as_secs_f64(),
                                        this_wave_id,
                                        pre_restore_stats,
                                        step_pool_stats,
                                        true,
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
                                            pre_restore_stats,
                                            step_pool_stats,
                                            true,
                                            &mut finalized,
                                            on_event,
                                        );
                                    } else if br.generated.len() >= br.spec.max_tokens
                                        || br.pos + 1 >= st.max_ctx
                                    {
                                        br.finish_reason = "length";
                                        finalize_branch(
                                            br,
                                            wave_restore_tokens,
                                            wave_restore_secs,
                                            t_wave.elapsed().as_secs_f64(),
                                            this_wave_id,
                                            pre_restore_stats,
                                            step_pool_stats,
                                            true,
                                            &mut finalized,
                                            on_event,
                                        );
                                    } else {
                                        br.next_input_tok = tok;
                                        next_active.push((slot, bi));
                                    }
                                }
                            }
                        }
                        active = next_active;
                    }
                    Ok(())
                })();

                // Always drain GPU stream before releasing ephemeral workspace buffers!
                let _ = self.compute_stream.synchronize();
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

fn min_split_cache_partition_cap(hot_slots: usize, cold_slots: usize) -> usize {
    if cold_slots > 0 {
        hot_slots.min(cold_slots)
    } else {
        hot_slots
    }
}

/// Most distinct experts of one layer that both tiers can lease at once. A ragged pool has a partition
/// per width, each with room for all the experts of that width in any layer.
fn small_wave_cap(pool: &TieredExpertPool) -> usize {
    if pool.is_ragged() {
        return pool.catalog.experts_per_layer;
    }
    let ((vh, vc), (rh, rc)) = (pool.vram_hot_cold_slots(), pool.ram_hot_cold_slots());
    min_split_cache_partition_cap(vh, vc).min(min_split_cache_partition_cap(rh, rc))
}

/// Reject a pack whose experts do not fit the config before anything large is allocated.
fn check_expert_widths(pack: &Path, catalog: &PackCatalog, cfg: &Qwen35MoeConfig) -> std::io::Result<()> {
    let inter = cfg.moe_intermediate_size;
    let carved = catalog.exl3_inters(cfg.hidden_size, inter)?.iter().any(|&n| n != 0 && n as usize != inter);
    let masks = Exl3BlockMap::path(pack);
    if carved && masks.exists() {
        // The scales behind such a pack are still full width, and this engine does not mask them.
        return Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            format!("{}: qwen3_5_moe reads carved experts without a block mask only", masks.display()),
        ));
    }
    Ok(())
}

/// `live=3/4, mean_inter=448.0/1024 (56.2% pruned), widths={256:1, 512:1, 1024:1}`. The mean counts a
/// pruned expert (`0`) as empty.
fn describe_expert_widths(widths: &[usize], inter: usize) -> String {
    let mut counts = std::collections::BTreeMap::new();
    widths.iter().filter(|&&w| w > 0).for_each(|&w| *counts.entry(w).or_insert(0usize) += 1);
    let mean = widths.iter().sum::<usize>() as f64 / widths.len() as f64;
    let each: Vec<String> = counts.iter().map(|(width, n)| format!("{width}:{n}")).collect();
    format!(
        "live={}/{}, mean_inter={mean:.1}/{inter} ({:.1}% pruned), widths={{{}}}",
        counts.values().sum::<usize>(),
        widths.len(),
        100.0 * (1.0 - mean / inter as f64),
        each.join(", "),
    )
}

/// Maximum lockstep batch wave width whose worst-case distinct expert union (`wave_b * top_k`)
/// fits inside every active VRAM and RAM expert cache partition.
fn qwen35_cache_wave_cap(
    all_experts_in_vram: bool,
    top_k: usize,
    vram_hot_cold: Option<(usize, usize)>,
    ram_hot_cold: Option<(usize, usize)>,
) -> usize {
    if all_experts_in_vram || top_k == 0 {
        return MAX_SHARED_PREFIX_BATCH;
    }
    let Some((vh, vc)) = vram_hot_cold else {
        return MAX_SHARED_PREFIX_BATCH;
    };
    let mut cap = min_split_cache_partition_cap(vh, vc);
    if let Some((rh, rc)) = ram_hot_cold {
        cap = cap.min(min_split_cache_partition_cap(rh, rc));
    }
    (cap / top_k).clamp(1, MAX_SHARED_PREFIX_BATCH)
}

fn qwen35_wave_peak_vram_bytes(
    wave_b: usize,
    wave_max_needed: usize,
    fixed_per_slot: usize,
    kv_per_slot_tok: usize,
) -> usize {
    let per_slot = fixed_per_slot.saturating_add(wave_max_needed.saturating_mul(kv_per_slot_tok));
    wave_b.saturating_mul(per_slot).saturating_add(16 << 20)
}

/// Ephemeral GPU workspace allocated only for the duration of one shared-prefix batch wave (0 MiB idle).
struct Qwen35BatchWorkspace {
    wave_b: usize,
    suffix_cap: usize,
    conv_states: Vec<DeviceBuf>, // per linear layer: [wave_b, 3, C] BF16
    gdn_states: Vec<DeviceBuf>,  // per linear layer: [wave_b, nh_v, 128, 128] FP32
    suffix_k: Vec<DeviceBuf>,    // per full layer: [wave_b, suffix_cap, nh_kv, 256] BF16
    suffix_v: Vec<DeviceBuf>,    // per full layer: [wave_b, suffix_cap, nh_kv, 256] BF16
    d_meta: DeviceBuf,           // [4, MAX_SHARED_PREFIX_BATCH] i32
    h_meta: PinnedHostBuf,       // [4, MAX_SHARED_PREFIX_BATCH] i32
}

impl Qwen35BatchWorkspace {
    fn alloc(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        st: &Qwen35MoeState,
        wave_b: usize,
        suffix_cap: usize,
        kv_row_bytes: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let mut conv_states = Vec::with_capacity(st.conv_states.len());
        let mut gdn_states = Vec::with_capacity(st.gdn_states.len());
        for (cs, gs) in st.conv_states.iter().zip(st.gdn_states.iter()) {
            let cs_bytes = cs.len();
            let gs_bytes = gs.len();
            let b_cs = ctx.alloc_device(wave_b * cs_bytes)?;
            let b_gs = ctx.alloc_device(wave_b * gs_bytes)?;
            for s in 0..wave_b {
                stream.dtod_async(b_cs.at(s * cs_bytes), cs.ptr(), cs_bytes)?;
                stream.dtod_async(b_gs.at(s * gs_bytes), gs.ptr(), gs_bytes)?;
            }
            conv_states.push(b_cs);
            gdn_states.push(b_gs);
        }
        let n_full = st.kv_caches.iter().flatten().count();
        let mut suffix_k = Vec::with_capacity(n_full);
        let mut suffix_v = Vec::with_capacity(n_full);
        let kv_layer_bytes = wave_b * suffix_cap * kv_row_bytes;
        for _ in 0..n_full {
            suffix_k.push(ctx.alloc_device(kv_layer_bytes.max(4))?);
            suffix_v.push(ctx.alloc_device(kv_layer_bytes.max(4))?);
        }
        let meta_bytes = 4 * MAX_SHARED_PREFIX_BATCH * 4;
        let d_meta = ctx.alloc_device(meta_bytes)?;
        let h_meta = ctx.alloc_pinned(meta_bytes)?;
        stream.synchronize()?;
        Ok(Self {
            wave_b,
            suffix_cap,
            conv_states,
            gdn_states,
            suffix_k,
            suffix_v,
            d_meta,
            h_meta,
        })
    }
}

pub(crate) fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Build the exact truncated `top_p` candidate distribution `(kept_cands, total_mass)` shared by
/// both scalar `sample_next_token` and stochastic speculative rejection sampling.
pub(crate) fn top_p_candidates(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
) -> (Vec<(usize, f32)>, f64) {
    if logits.is_empty() {
        return (Vec::new(), 0.0);
    }
    let inv_t = 1.0f32 / temperature.max(1e-6);
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(256);
    let mut sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let s = (v - max_v) * inv_t;
        if s > -16.0 {
            let p = s.exp();
            cands.push((i, p));
            sum += p as f64;
        }
    }
    if cands.is_empty() || sum <= 0.0 {
        return (Vec::new(), 0.0);
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let cutoff = (top_p.clamp(0.01, 1.0) as f64) * sum;
    let mut kept = 0usize;
    let mut cum = 0.0f64;
    for &(_, p) in &cands {
        cum += p as f64;
        kept += 1;
        if cum >= cutoff {
            break;
        }
    }
    cands.truncate(kept);
    (cands, cum)
}

pub(crate) fn sample_next_token(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> i32 {
    if crate::dice::is_effective_greedy(temperature, top_p) {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as i32;
    }
    sample_top_p(logits, temperature, top_p, rng)
}

pub(crate) fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> i32 {
    let (cands, cum) = top_p_candidates(logits, temperature, top_p);
    if cands.is_empty() || cum <= 0.0 {
        return 0;
    }
    let u = ((xorshift64(rng) >> 11) as f64) / ((1u64 << 53) as f64) * cum;
    let mut acc = 0.0f64;
    for &(idx, p) in &cands {
        acc += p as f64;
        if acc >= u {
            return idx as i32;
        }
    }
    cands[cands.len() - 1].0 as i32
}

/// Unified [`InferenceEngine`] wrapper owning both `Qwen35MoeModel` and `Qwen35MoeState`.
pub struct Qwen35MoeEngine {
    pub model: Qwen35MoeModel,
    pub state: Qwen35MoeState,
}

impl Qwen35MoeEngine {
    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
    ) -> Result<Self, Box<dyn Error>> {
        let (model, state) = Qwen35MoeModel::load(ctx, ckpt_dir, pack_path, opts)?;
        Ok(Self { model, state })
    }
}

impl InferenceEngine for Qwen35MoeEngine {
    fn arch(&self) -> ModelArch {
        self.model.cfg.arch()
    }

    fn chat_template(&self) -> ChatTemplateKind {
        self.model.cfg.arch().default_chat_template()
    }

    fn load_summary(&self) -> &LoadSummary {
        &self.model.load_summary
    }

    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }

    fn has_drafter(&self) -> bool {
        self.model.drafter.is_some() || self.model.solospec.is_some()
    }

    fn vision_spec(&self) -> Option<VisionSpec> {
        self.model.vision_spec.clone()
    }

    fn encode_images(&mut self, images: &[DecodedImage]) -> Result<Vec<EncodedImage>, Box<dyn Error>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let Some(ref spec) = self.model.vision_spec else {
            return Err("this checkpoint does not have vision encoder weights".into());
        };
        encode_images_on_demand(
            spec,
            &self.model.ctx,
            &self.model.compute_stream,
            &self.model.linear,
            Some(&self.model.exl3),
            &self.model.ckpt_dir,
            images,
        )
    }

    fn pool_stats(&self) -> PoolStats {
        self.model
            .moe
            .as_ref()
            .map_or_else(PoolStats::default, |m| m.pool.stats)
    }

    fn expert_hits(&self) -> &[u64] {
        self.model.moe.as_ref().map_or(&[], |m| &m.pool.zipf_hits)
    }

    fn set_reap_calibration(&mut self, enable: bool) -> Result<(), Box<dyn Error>> {
        if self.model.cfg.is_dense {
            return Err("REAP calibration requires an MoE model (this checkpoint is dense)".into());
        }
        let mr = self
            .model
            .moe
            .as_ref()
            .ok_or("MoE pool unavailable for REAP calibration")?;
        if enable {
            if self.state.pf_macro_batch == 0 {
                return Err("REAP calibration on Qwen3.5 MoE requires --prefill-batch > 0".into());
            }
            self.model.reap_profile = Some(
                m3tis_format::reap::ReapProfile::new(
                    mr.pool.catalog.layers,
                    mr.pool.catalog.experts_per_layer,
                )
                .with_top_k(self.model.cfg.num_experts_per_tok),
            );
        } else {
            self.model.reap_profile = None;
        }
        Ok(())
    }

    fn take_reap_profile(&mut self) -> Option<m3tis_format::reap::ReapProfile> {
        self.model.reap_profile.take()
    }

    fn health(&self) -> EngineHealth {
        let ls = &self.model.load_summary;
        let (vram_am_pinned, ram_am_pinned) = self.model.moe.as_ref().map_or((0, 0), |m| {
            (
                m.pool.vram_cache.protected_count(),
                m.pool.ram_cache.protected_count(),
            )
        });
        EngineHealth {
            arch: self.arch().as_str(),
            pure_attention: false,
            drafter: self.model.drafter.is_some() || self.model.solospec.is_some(),
            vision: self.model.vision_spec.is_some(),
            max_ctx: self.state.max_ctx,
            vram_slots: ls.vram_slots,
            ram_slots: ls.ram_slots,
            vram_am_pinned,
            ram_am_pinned,
            address_protected_layers: {
                let g = m3tis_format::moe_guardrail::MoEAddressGuardrail::for_num_layers(
                    self.model.cfg.num_hidden_layers,
                );
                match self.model.moe.as_ref() {
                    Some(m) => g.effective_protected_layers(&m.pool.catalog, 0),
                    None => g.protected_layers().to_vec(),
                }
            },
        }
    }

    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((248_068, 248_069))
    }

    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        self.model.generate_stream(
            &mut self.state,
            req.prompt_tokens,
            req.vision_spans,
            req.max_tokens,
            req.max_drafts,
            req.conf_threshold,
            req.temperature,
            req.top_p,
            req.seed,
            req.fwd_opts,
            on_token,
        )
    }

    fn generate_batch_shared_prefix(
        &mut self,
        req: &SharedPrefixBatchRequest<'_>,
        on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool,
    ) -> Result<SharedPrefixBatchResult, Box<dyn Error>> {
        self.model
            .generate_batch_shared_prefix(&mut self.state, req, on_event)
    }
}

fn splice_vision_embeds_f32(
    dst: &mut [f32],
    pos0: usize,
    m: usize,
    d: usize,
    vision_spans: &[VisionEmbedSpan<'_>],
) -> Result<(), String> {
    let pos1 = pos0
        .checked_add(m)
        .ok_or_else(|| "chunk position range overflow".to_owned())?;
    for (idx, sp) in vision_spans.iter().enumerate() {
        let sp_end = sp
            .token_start
            .checked_add(sp.token_len)
            .ok_or_else(|| format!("vision span {idx} range overflow"))?;
        let s0 = sp.token_start.max(pos0);
        let s1 = sp_end.min(pos1);
        if s0 >= s1 {
            continue;
        }
        for tok_pos in s0..s1 {
            let local_r = tok_pos - pos0;
            let src_r = tok_pos - sp.token_start;
            let src_start = src_r
                .checked_mul(d)
                .ok_or_else(|| format!("vision span {idx} source offset overflow"))?;
            let src_end = src_start
                .checked_add(d)
                .ok_or_else(|| format!("vision span {idx} source end overflow"))?;
            let src_slice = sp
                .embeds_bf16
                .get(src_start..src_end)
                .ok_or_else(|| format!("vision span {idx} embeds_bf16 too short for row {src_r}"))?;
            let dst_slice = dst
                .get_mut(local_r * d..(local_r + 1) * d)
                .ok_or_else(|| format!("vision splice destination row {local_r} out of bounds"))?;
            for (o, &b) in dst_slice.iter_mut().zip(src_slice.iter()) {
                *o = bf16_to_f32(b);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_cache::cpu_mul1::Policy;
    use m3tis_cuda::linear::{LoraDtype, LoraFactors, LoraRows};
    use std::collections::BTreeMap;

    #[test]
    fn qwen35_state_invalidate_live_clears_all_live_metadata() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().expect("create stream");
        let cfg = Qwen35MoeConfig {
            is_dense: true,
            num_hidden_layers: 2,
            hidden_size: 256,
            intermediate_size: 256,
            num_experts: 0,
            k_train: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            shared_expert_intermediate_size: 0,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 256,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            rms_norm_eps: 1e-6,
            vocab_size: 64,
            rope_theta: 10_000_000.0,
            rotary_dim: 64,
            mrope_section: [11, 11, 10],
            layer_types: vec![LayerKind::LinearAttention, LayerKind::FullAttention],
            stop_token_ids: vec![248_044],
            prefix: "model.".to_owned(),
            codebook: Codebook::Mul1,
            config_digest: 0,
        };
        let mut st = Qwen35MoeState::alloc(
            &ctx,
            &stream,
            &cfg,
            32,
            16,
            0,
            0,
            0,
            TieredKvConfig::bf16(),
            2,
            None,
            &[],
            0,
            VERIFY_MAX_ROWS,
            0,
            0,
            false,
            false,
        )
        .expect("alloc tiny state");
        stream.synchronize().expect("sync alloc");

        st.pos = 12;
        st.live_tokens = vec![1, 2, 3, 4];
        st.live_vision = vec![VisionSpanKey {
            token_start: 1,
            token_len: 2,
            content_sha256: [7u8; 32],
        }];
        st.rope_delta = -3;
        st.live_logits_tokens = vec![1, 2, 3, 4];
        st.live_logits = Some(vec![0.5; 64]);
        st.drafter_ctx_log = vec![1u16; 256];
        st.live_is_exact = false;

        // Approximate routing state must never be persisted to snapshots!
        st.pos = 4;
        st.save_snapshot(&stream, &cfg, None).expect("save_snapshot no-op");
        assert!(st.snapshots.is_empty(), "non-exact state must not snapshot");

        st.invalidate_live();

        assert_eq!(st.pos, 0);
        assert!(st.live_tokens.is_empty());
        assert!(st.live_vision.is_empty());
        assert_eq!(st.rope_delta, 0);
        assert!(st.live_logits_tokens.is_empty());
        assert!(st.live_logits.is_none());
        assert!(st.drafter_ctx_log.is_empty());
        assert!(st.live_is_exact);

        // Exact routing opts helper check
        let exact = ForwardOpts::default();
        assert!(exact.is_exact_routing(8));
        assert!(!ForwardOpts { dyn_topk_mass: 0.8, ..exact }.is_exact_routing(8));
        assert!(!ForwardOpts { residency_bias: 0.04, ..exact }.is_exact_routing(8));
        assert!(!ForwardOpts { nvme_strict_k: 4, ..exact }.is_exact_routing(8));
        assert!(ForwardOpts { nvme_strict_k: 8, ..exact }.is_exact_routing(8));
        assert!(!ForwardOpts { nvme_mass: 0.7, ..exact }.is_exact_routing(8));
        assert!(!ForwardOpts { zero_stall_mass: 0.25, ..exact }.is_exact_routing(8));
    }

    #[test]
    fn qwen35_cache_wave_cap_bounds_uniform_and_split_expert_caches() {
        // 16 uniform VRAM slots with top_k=8 -> max 2 branches per wave (2*8 <= 16; 3 branches split 2+1).
        assert_eq!(qwen35_cache_wave_cap(false, 8, Some((16, 0)), Some((64, 0))), 2);
        // Tight RAM partition also bounds wave width.
        assert_eq!(qwen35_cache_wave_cap(false, 8, Some((64, 0)), Some((16, 0))), 2);
        // Mixed-bitwidth split pool bounded by smaller hot/cold partition.
        assert_eq!(qwen35_cache_wave_cap(false, 8, Some((32, 24)), Some((64, 64))), 3);
        assert_eq!(qwen35_cache_wave_cap(false, 8, Some((20, 12)), Some((64, 64))), 1);
        // Resident MoE or dense models use full MAX_SHARED_PREFIX_BATCH.
        assert_eq!(
            qwen35_cache_wave_cap(true, 8, Some((16, 0)), Some((16, 0))),
            MAX_SHARED_PREFIX_BATCH
        );
        assert_eq!(
            qwen35_cache_wave_cap(false, 0, None, None),
            MAX_SHARED_PREFIX_BATCH
        );
    }

    #[test]
    #[ignore]
    fn s2_eviction_boundary_full_logits_parity_gpu() {
        use m3tis_cuda::tiered_kv::ColdKvFormat;

        fn logit_stats(a: &[f32], b: &[f32]) -> (f32, f32, usize, usize, f32) {
            assert_eq!(a.len(), b.len(), "logit length mismatch");
            assert!(!a.is_empty(), "empty logits");
            let mut max_d = 0.0f32;
            let mut sum_sq = 0.0f64;
            let (mut top1_a, mut v1_a) = (0usize, f32::NEG_INFINITY);
            let (mut top1_b, mut v1_b) = (0usize, f32::NEG_INFINITY);
            let mut v2_a = f32::NEG_INFINITY;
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
                if x > v1_a {
                    v2_a = v1_a;
                    v1_a = x;
                    top1_a = i;
                } else if x > v2_a {
                    v2_a = x;
                }
                if y > v1_b {
                    v1_b = y;
                    top1_b = i;
                }
            }
            let rmse = (sum_sq / a.len() as f64).sqrt() as f32;
            assert!(max_d.is_finite() && rmse.is_finite(), "non-finite error metrics");
            (max_d, rmse, top1_a, top1_b, v1_a - v2_a)
        }

        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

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
        let cache_root = CleanupDir(
            PathBuf::from(&home).join(format!(
                ".cache/m3tis/s2_logit_parity_qwen_{}_{}",
                std::process::id(),
                uniq
            )),
        );

        let cases: &[(&str, &str, &str, &str, usize)] = &[
            (
                "Qwen3.8-27B dense + DFlash2",
                "/home/riels/models/Qwen3.8-27B-M3TiS-v2",
                "",
                "/home/riels/models/Qwen3.8-27B-DFlash2",
                0,
            ),
            (
                "Ornith-1.5-35B MoE pf_batch=0 + DFlash",
                "/home/riels/models/Ornith-1.5-35B-A3B-M3TiS-v2",
                "/home/riels/models/Ornith-1.5-35B-A3B-M3TiS-v2/experts.m3tis",
                "/home/riels/models/Ornith-1.5-35B-A3B-DFlash",
                0,
            ),
            (
                "Ornith-1.5-35B MoE pf_batch=2048 + DFlash",
                "/home/riels/models/Ornith-1.5-35B-A3B-M3TiS-v2",
                "/home/riels/models/Ornith-1.5-35B-A3B-M3TiS-v2/experts.m3tis",
                "/home/riels/models/Ornith-1.5-35B-A3B-DFlash",
                2048,
            ),
        ];

        for &(label, ckpt, pack, drafter, _) in cases {
            assert!(
                Path::new(ckpt).is_dir(),
                "missing required GPU parity checkpoint for {label}: {ckpt}"
            );
            assert!(
                Path::new(drafter).is_dir(),
                "missing required GPU parity drafter for {label}: {drafter}"
            );
            if !pack.is_empty() {
                assert!(
                    Path::new(pack).is_file(),
                    "missing required GPU parity pack for {label}: {pack}"
                );
            }
        }

        let ctx = CudaContext::new(0).expect("cuda ctx");
        for (idx, &(label, ckpt, pack, drafter, pf_batch)) in cases.iter().enumerate() {
            let cdir = cache_root.0.join(format!("c{idx}"));
            let _ = std::fs::remove_dir_all(&cdir);
            let opts = LoadOptions {
                ram_gib: 1.0,
                max_ctx: 8192,
                max_chunk_rows: 256,
                prefill_batch: pf_batch,
                tiered_kv: tiered,
                drafter_dir: Some(PathBuf::from(drafter)),
                prefix_cache_slots: 0,
                prefix_cache_dir: Some(cdir.clone()),
                ..Default::default()
            };
            let (mut model, mut st) =
                Qwen35MoeModel::load(&ctx, Path::new(ckpt), Path::new(pack), &opts)
                    .expect("load qwen model");

            // 1. Cold 2241 run A (no disk store yet, disable disk temporarily)
            let saved_disk = st.prefix_disk.take();
            let (cold_a, c0, d0) = model.prefill_cached(&mut st, &toks_2241, &[]).expect("cold A");
            assert_eq!((c0, d0), (0, false));
            // 2. Cold 2241 run B (repeatability baseline)
            let (cold_b, c1, d1) = model.prefill_cached(&mut st, &toks_2241, &[]).expect("cold B");
            assert_eq!((c1, d1), (0, false));
            let (ab_max, ab_rmse, ab_t1, ab_t2, ab_margin) = logit_stats(&cold_a, &cold_b);

            // 3. Seed 2240 onto disk (exact eviction threshold 64 + 2048 + 128 = 2240)
            st.prefix_disk = saved_disk;
            let (_seed_l, cs, ds) = model.prefill_cached(&mut st, &toks_2240, &[]).expect("seed 2240");
            assert_eq!((cs, ds), (0, false));

            // 4. Resumed 2240 + 1 from NVMe disk (reset live state first!)
            st.invalidate_live();
            let (res_l, cr, dr) = model.prefill_cached(&mut st, &toks_2241, &[]).expect("resumed 2240+1");
            assert_eq!((cr, dr), (2240, true));
            let (ar_max, ar_rmse, ar_t1, ar_t2, _) = logit_stats(&cold_a, &res_l);

            println!(
                "[S2 FULL LOGITS] {label}:\n  coldA vs coldB : max_abs={ab_max:.6} rmse={ab_rmse:.6} top1=({ab_t1},{ab_t2}) top1-top2_margin={ab_margin:.6}\n  coldA vs resume: max_abs={ar_max:.6} rmse={ar_rmse:.6} top1=({ar_t1},{ar_t2})"
            );
            let is_dense = model.cfg.is_dense;
            // S18 regression: generate_stream starting at pos=2239 (1 token before eviction boundary 2240)
            // with DFlash active must NOT break after token 2 when want_d==0 clamps to the boundary!
            let toks_2239 = &toks_2240[..2239];
            st.invalidate_live();
            let gen_spec = model
                .generate_stream(
                    &mut st,
                    toks_2239,
                    &[],
                    16,
                    7,
                    0.0,
                    0.0,
                    1.0,
                    42,
                    ForwardOpts::default(),
                    &mut |_| true,
                )
                .expect("generate_stream crossing 2240");
            assert!(
                gen_spec.generated_tokens.len() > 2,
                "{label}: S18 test fixture stopped at <= 2 tokens ({:?}); expected crossing 2240",
                gen_spec.generated_tokens
            );
            if gen_spec.finish_reason == "length" {
                assert_eq!(
                    gen_spec.generated_tokens.len(),
                    16,
                    "{label}: S18 truncated generation at eviction boundary (got {} tokens)",
                    gen_spec.generated_tokens.len()
                );
            }
            if is_dense {
                // On deterministic dense Qwen3.8-27B, crossing 2240 with max_drafts=7 MUST match serial max_drafts=0!
                st.invalidate_live();
                let gen_ser = model
                    .generate_stream(
                        &mut st,
                        toks_2239,
                        &[],
                        16,
                        0,
                        0.0,
                        0.0,
                        1.0,
                        42,
                        ForwardOpts::default(),
                        &mut |_| true,
                    )
                    .expect("dense serial generate_stream crossing 2240");
                assert_eq!(
                    gen_spec.generated_tokens, gen_ser.generated_tokens,
                    "{label}: S18 dense speculative vs serial mismatch across 2240 boundary"
                );
                assert_eq!(gen_spec.finish_reason, gen_ser.finish_reason);
                println!(
                    "[S18 BOUNDARY DECODE] {label}: 2239->2240+ emitted {} tokens (finish={}) BIT-EXACT vs serial!",
                    gen_spec.generated_tokens.len(),
                    gen_spec.finish_reason
                );
            } else {
                println!(
                    "[S18 BOUNDARY DECODE] {label}: 2239->2240+ emitted {} tokens (finish={})",
                    gen_spec.generated_tokens.len(),
                    gen_spec.finish_reason
                );
            }

            drop(st);
            drop(model);
            let _ = std::fs::remove_dir_all(&cdir);
            if is_dense {
                assert!(
                    ar_max <= 1e-4,
                    "{label}: S2 boundary logit max_abs_diff {ar_max} > 1e-4"
                );
            } else {
                // EXL3 MoE flat-tile prefill uses non-deterministic FP32 atomicAdd; resumed diff
                // must stay within the same repeatability envelope as coldA vs coldB.
                let tol = (ab_max * 2.0).max(1e-3);
                assert!(
                    ar_max <= tol,
                    "{label}: S2 boundary logit max_abs_diff {ar_max} > repeatability bound {tol} (coldA vs coldB = {ab_max})"
                );
            }
            assert_eq!(ar_t1, ar_t2, "{label}: top1 mismatch across 2240->2241 boundary");
        }
    }

    #[test]
    fn validate_exl3_dense_headers_rejects_zero_and_unaligned_without_panicking() {
        let mk_st = |tag: &str, k_tiles: usize, n_tiles: usize, pack: usize, tr_len: usize, suh_len: usize, svh_len: usize| {
            let path = std::env::temp_dir().join(format!(
                "m3tis_exl3_hdr_test_{}_{tag}.safetensors",
                std::process::id()
            ));
            let hdr = format!(
                "{{\"w.trellis\":{{\"dtype\":\"U16\",\"shape\":[{k_tiles},{n_tiles},{pack}],\"data_offsets\":[0,{tr_len}]}},\"w.suh\":{{\"dtype\":\"F16\",\"shape\":[{}],\"data_offsets\":[{tr_len},{}]}},\"w.svh\":{{\"dtype\":\"F16\",\"shape\":[{}],\"data_offsets\":[{},{}]}}}}",
                k_tiles * 16,
                tr_len + suh_len,
                n_tiles * 16,
                tr_len + suh_len,
                tr_len + suh_len + svh_len
            );
            let hb = hdr.as_bytes();
            let mut buf = Vec::with_capacity(8 + hb.len() + tr_len + suh_len + svh_len);
            buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            buf.extend_from_slice(hb);
            buf.resize(8 + hb.len() + tr_len + suh_len + svh_len, 0u8);
            std::fs::write(&path, &buf).unwrap();
            let st = SafetensorsIndex::open_file(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            st
        };

        // Valid 128x128 @ 4-bit (k2=8, pack=64)
        let st_ok = mk_st("ok", 8, 8, 64, 8 * 8 * 16 * 8, 128 * 2, 128 * 2);
        let (n, k, k2, cb) = validate_exl3_dense_headers(&st_ok, "w", 128, 128).unwrap();
        assert_eq!((n, k, k2, cb), (128, 128, 8, Codebook::Mcg));

        let half = mk_st("half", 8, 8, 40, 8 * 8 * 16 * 5, 256, 256);
        let (_, _, half_k2, _) = validate_exl3_dense_headers(&half, "w", 128, 128).unwrap();
        assert_eq!(half_k2, 5);

        // Unaligned 144x128 matching expect_n/expect_k must return Err, never panic in expected_trellis_bytes.
        let st_unaligned = mk_st("unaligned", 8, 9, 64, 8 * 9 * 16 * 8, 128 * 2, 144 * 2);
        assert!(validate_exl3_dense_headers(&st_unaligned, "w", 144, 128).is_err());

        // Zero dimension must return Err cleanly.
        let st_zero = mk_st("zero", 0, 8, 64, 0, 0, 128 * 2);
        assert!(validate_exl3_dense_headers(&st_zero, "w", 128, 0).is_err());
    }

    #[test]
    fn embed_table_exl3_trellis_decodes_synthetic_and_matches_35b_reference_when_present() {
        // Synthetic roundtrip: 2 tokens, hidden=256 (1 group), K=6 (wpg=97 i16 words).
        // Zero trellis words with all-+1 signs decode to a finite deterministic vector, and
        // flipping signs negates the corresponding coordinates identically in f32 and bf16.
        let path = std::env::temp_dir().join(format!(
            "m3tis_embed_trellis_test_{}.safetensors",
            std::process::id()
        ));
        let vocab = 2usize;
        let hidden = 256usize;
        let wpg = 97usize;
        let tr_len = vocab * wpg * 2;
        let sg_len = 1 * 256 * 2;
        let hdr = format!(
            "{{\"p.embed_tokens.trellis\":{{\"dtype\":\"I16\",\"shape\":[{vocab},{wpg}],\"data_offsets\":[0,{tr_len}]}},\"p.embed_tokens.signs\":{{\"dtype\":\"F16\",\"shape\":[1,256],\"data_offsets\":[{tr_len},{}]}}}}\n",
            tr_len + sg_len
        );
        let hb = hdr.as_bytes();
        let mut raw = Vec::with_capacity(8 + hb.len() + tr_len + sg_len);
        raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        raw.extend_from_slice(hb);
        // Token 0: scale=1.0 (0x3c00), payload words 1..97 = 0x1234
        // Token 1: scale=0.5 (0x3800), payload words 1..97 = 0x1234 -> exact 0.5x of token 0 (within f16 rounding)
        for tok in 0..vocab {
            let scale_bits: u16 = if tok == 0 { 0x3c00 } else { 0x3800 };
            raw.extend_from_slice(&scale_bits.to_le_bytes());
            for _ in 1..wpg {
                raw.extend_from_slice(&0x1234u16.to_le_bytes());
            }
        }
        // Signs: alternating +1.0 (0x3c00) / -1.0 (0xbc00)
        for j in 0..256 {
            let bits: u16 = if j % 2 == 0 { 0x3c00 } else { 0xbc00 };
            raw.extend_from_slice(&bits.to_le_bytes());
        }
        std::fs::write(&path, &raw).unwrap();
        let st = SafetensorsIndex::open_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let tbl = EmbedTable::load(&st, "p.", vocab, hidden).unwrap();
        let mut f32_out = vec![0.0f32; 2 * hidden];
        let mut bf16_out = vec![0u16; 2 * hidden];
        tbl.gather_f32(&[0, 1], &mut f32_out);
        tbl.gather_bf16(&[0, 1], -1, None, &mut bf16_out);
        let norm0: f32 = f32_out[..hidden].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm0.is_finite() && norm0 > 0.1, "decoded norm0={norm0}");
        for j in 0..hidden {
            let ratio_diff = (f32_out[j] * 0.5 - f32_out[hidden + j]).abs();
            assert!(ratio_diff < 2e-3, "j={j} tok0={} tok1={}", f32_out[j], f32_out[hidden + j]);
            let bf_val = crate::vision::bf16_to_f32(bf16_out[j]);
            assert!((bf_val - f32_out[j]).abs() <= f32_out[j].abs() * 0.01 + 1e-4);
        }

        // If the real Qwen4-35B-A3B checkpoint is present on disk, verify bit-exact parity
        // against ExLlamaV3's `ngram_codec.py` reference values for token 0.
        if let Some(home) = std::env::var_os("HOME") {
            let ckpt = std::path::PathBuf::from(home).join("models/Qwen4-35B-A3B-exl3-3.65bpw");
            if ckpt.join("config.json").exists() {
                let st35 = SafetensorsIndex::open_dir(&ckpt).unwrap();
                let tbl35 = EmbedTable::load(&st35, "model.language_model.", 248_320, 2048).unwrap();
                let mut row = vec![0.0f32; 2048];
                tbl35.gather_f32(&[0], &mut row);
                let expected_first4 = [
                    0.0007457733154296875f32,
                    0.00095367431640625,
                    -0.00399017333984375,
                    0.006229400634765625,
                ];
                assert_eq!(&row[..4], &expected_first4, "token 0 must match ExLlamaV3 bit-for-bit");
                let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                assert!((norm - 0.20239).abs() < 1e-4, "token 0 norm={norm}");
            }
        }
    }

    #[test]
    fn embed_table_exl3_trellis_rejects_mismatched_byte_counts() {
        let vocab = 2usize;
        let hidden = 256usize;
        let wpg = 97usize;
        let tr_len = vocab * wpg * 2;
        let sg_len = 256 * 2;

        for (case, tr_end, sg_start, sg_end) in [
            ("trellis_oversized", tr_len + 16, tr_len + 16, tr_len + 16 + sg_len),
            ("trellis_truncated", tr_len - 4, tr_len - 4, tr_len - 4 + sg_len),
            ("signs_mismatched", tr_len, tr_len, tr_len + sg_len + 8),
        ] {
            let path = std::env::temp_dir().join(format!(
                "m3tis_embed_bad_{case}_{}.safetensors",
                std::process::id()
            ));
            let hdr = format!(
                "{{\"p.embed_tokens.trellis\":{{\"dtype\":\"I16\",\"shape\":[{vocab},{wpg}],\"data_offsets\":[0,{tr_end}]}},\"p.embed_tokens.signs\":{{\"dtype\":\"F16\",\"shape\":[1,256],\"data_offsets\":[{sg_start},{sg_end}]}}}}\n"
            );
            let hb = hdr.as_bytes();
            let mut raw = Vec::with_capacity(8 + hb.len() + sg_end);
            raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            raw.extend_from_slice(hb);
            raw.resize(8 + hb.len() + sg_end, 0u8);
            std::fs::write(&path, &raw).unwrap();
            let st = SafetensorsIndex::open_file(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            let res = EmbedTable::load(&st, "p.", vocab, hidden);
            assert!(res.is_err(), "expected metadata byte-count error for case {case}");
        }
    }

    #[test]
    fn gpu_qwen35_ark_gdn_keep_reader_layers() {
        use m3tis_cuda::tiered_kv::{ColdKvFormat, KvHotDtype};
        use std::io::Write;
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEQ: AtomicUsize = AtomicUsize::new(0);

        struct StBuilder {
            headers: Vec<String>,
            data: Vec<u8>,
            rng: u64,
        }
        impl StBuilder {
            fn next_f32(&mut self, scale: f32, bias: f32) -> f32 {
                self.rng = self
                    .rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((self.rng >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                u * scale + bias
            }
            fn add_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
                let n: usize = shape.iter().product();
                let start = self.data.len();
                for _ in 0..n {
                    let v = f32_to_bf16(self.next_f32(scale, bias));
                    self.data.extend_from_slice(&v.to_le_bytes());
                }
                let end = self.data.len();
                let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
                self.headers.push(format!(
                    "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                    shape_s.join(",")
                ));
            }
            fn add_f32(&mut self, name: String, shape: Vec<usize>, vals: Vec<f32>) {
                let start = self.data.len();
                for v in vals {
                    self.data.extend_from_slice(&v.to_le_bytes());
                }
                let end = self.data.len();
                let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
                self.headers.push(format!(
                    "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                    shape_s.join(",")
                ));
            }
            fn write_to(self, path: &Path) {
                let hdr = format!("{{{}}}", self.headers.join(","));
                let mut f = fs::File::create(path).unwrap();
                f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
                f.write_all(hdr.as_bytes()).unwrap();
                f.write_all(&self.data).unwrap();
            }
        }

        let write_synth_qwen35_ckpt = |dir: &Path| {
            fs::create_dir_all(dir).unwrap();
            // 4-layer dense Qwen3.5 hybrid: [linear, full, linear, full], D=256, I=512, V=64,
            // Hq=2, Hkv=2, D_head=256, rotary_dim=64, linear_kh=2, linear_vh=2, kd=128, vd=128.
            let cfg_json = r#"{
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "vocab_size": 64,
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 2,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {
                        "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.25,
                        "mrope_section": [11, 11, 10]
                    },
                    "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
                    "eos_token_id": 63
                }
            }"#;
            fs::write(dir.join("config.json"), cfg_json).unwrap();

            let mut st = StBuilder {
                headers: Vec::new(),
                data: Vec::new(),
                rng: 0x1234_5678_9abc_def0u64,
            };
            let pfx = "model.";
            let d = 256usize;
            let inter = 512usize;
            let vocab = 64usize;
            let c_dim = 2 * (2 * 128) + (2 * 128); // 768
            let val_dim = 2 * 128; // 256
            st.add_bf16(format!("{pfx}embed_tokens.weight"), vec![vocab, d], 0.15, 0.0);
            for l in 0..4 {
                let lp = format!("{pfx}layers.{l}");
                st.add_bf16(format!("{lp}.input_layernorm.weight"), vec![d], 0.02, 0.0);
                st.add_bf16(format!("{lp}.post_attention_layernorm.weight"), vec![d], 0.02, 0.0);
                if l % 2 == 0 {
                    st.add_bf16(format!("{lp}.linear_attn.in_proj_qkv.weight"), vec![c_dim, d], 0.05, 0.0);
                    st.add_bf16(format!("{lp}.linear_attn.in_proj_z.weight"), vec![val_dim, d], 0.05, 0.0);
                    st.add_bf16(format!("{lp}.linear_attn.in_proj_a.weight"), vec![2, d], 0.05, 0.0);
                    st.add_bf16(format!("{lp}.linear_attn.in_proj_b.weight"), vec![2, d], 0.05, 0.0);
                    st.add_bf16(format!("{lp}.linear_attn.conv1d.weight"), vec![c_dim, 1, 4], 0.05, 0.0);
                    st.add_f32(format!("{lp}.linear_attn.A_log"), vec![2], vec![-1.0, -1.2]);
                    st.add_f32(format!("{lp}.linear_attn.dt_bias"), vec![2], vec![-2.0, -2.0]);
                    st.add_bf16(format!("{lp}.linear_attn.norm.weight"), vec![128], 0.02, 1.0);
                    st.add_bf16(format!("{lp}.linear_attn.out_proj.weight"), vec![d, val_dim], 0.05, 0.0);
                } else {
                    st.add_bf16(format!("{lp}.self_attn.q_proj.weight"), vec![2 * 512, d], 0.05, 0.0);
                    st.add_bf16(format!("{lp}.self_attn.k_proj.weight"), vec![2 * 256, d], 0.05, 0.0);
                    st.add_bf16(format!("{lp}.self_attn.v_proj.weight"), vec![2 * 256, d], 0.05, 0.0);
                    st.add_bf16(format!("{lp}.self_attn.o_proj.weight"), vec![d, 2 * 256], 0.05, 0.0);
                    st.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![256], 0.02, 0.0);
                    st.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![256], 0.02, 0.0);
                }
                st.add_bf16(format!("{lp}.mlp.gate_proj.weight"), vec![inter, d], 0.05, 0.0);
                st.add_bf16(format!("{lp}.mlp.up_proj.weight"), vec![inter, d], 0.05, 0.0);
                st.add_bf16(format!("{lp}.mlp.down_proj.weight"), vec![d, inter], 0.05, 0.0);
            }
            st.add_bf16(format!("{pfx}norm.weight"), vec![d], 0.02, 0.0);
            st.add_bf16("lm_head.weight".to_owned(), vec![vocab, d], 0.08, 0.0);
            st.write_to(&dir.join("model.safetensors"));
        };

        let write_synth_qwen35_adapter = |dir: &Path, keep_reader_layers: &[usize], use_integral: bool| {
            fs::create_dir_all(dir).unwrap();
            let readers_json: String = keep_reader_layers
                .iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let cfg_json = format!(
                r#"{{
                    "adapter_type": "block_exit_ark_gdn",
                    "m3tis_adapter_version": 2,
                    "vocab_size": 64,
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_hidden_layers": 4,
                    "num_heads": 2,
                    "num_kv_heads": 2,
                    "head_dim": 256,
                    "rotary_dim": 64,
                    "qk_norm": true,
                    "attn_output_gate": true,
                    "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
                    "sink_tokens": 4,
                    "local_window": 32,
                    "block_span": 8,
                    "kv_block_size": 16,
                    "router_sem_mode": "zscore",
                    "router_sem_scale": 0.6,
                    "router_hnov_scale": 0.5,
                    "gdn_q_lora_rank": 16,
                    "gdn_k_lora_rank": 16,
                    "gdn_v_lora_rank": 8,
                    "keep_reader_layers": [{readers_json}],
                    "use_integral_state": {use_integral}
                }}"#
            );
            fs::write(dir.join("adapter_config.json"), cfg_json).unwrap();
            let mut st = StBuilder {
                headers: Vec::new(),
                data: Vec::new(),
                rng: 0xfeed_face_cafe_beefu64,
            };
            for l in [1usize, 3usize] {
                if keep_reader_layers.contains(&l) {
                    continue;
                }
                let p = format!("layers.{l}.mixer");
                st.add_bf16(format!("{p}.q_rec_lora_a.weight"), vec![16, 256], 0.05, 0.0);
                st.add_bf16(format!("{p}.q_rec_lora_b.weight"), vec![512, 16], 0.05, 0.0);
                st.add_bf16(format!("{p}.k_rec_lora_a.weight"), vec![16, 256], 0.05, 0.0);
                st.add_bf16(format!("{p}.k_rec_lora_b.weight"), vec![512, 16], 0.05, 0.0);
                st.add_bf16(format!("{p}.v_rec_lora_a.weight"), vec![8, 256], 0.05, 0.0);
                st.add_bf16(format!("{p}.v_rec_lora_b.weight"), vec![512, 8], 0.05, 0.0);
                st.add_bf16(format!("{p}.q_norm_rec.weight"), vec![256], 0.02, 1.0);
                st.add_bf16(format!("{p}.k_norm_rec.weight"), vec![256], 0.02, 1.0);
                st.add_bf16(format!("{p}.a_proj.weight"), vec![2, 256], 0.05, 0.0);
                st.add_f32(format!("{p}.A_log"), vec![2], vec![0.5, 0.5]);
                st.add_f32(format!("{p}.dt_bias"), vec![2], vec![-2.0, -2.0]);
                st.add_bf16(format!("{p}.b_proj.weight"), vec![2, 256], 0.05, 0.0);
                st.add_f32(format!("{p}.b_proj.bias"), vec![2], vec![0.0, 0.0]);
                st.add_f32(format!("{p}.gdn_scale"), vec![1, 2, 1, 256], vec![1.0; 512]);
                st.add_bf16(format!("{p}.router_proj.weight"), vec![2, 256], 0.05, 0.0);
                st.add_f32(format!("{p}.router_proj.bias"), vec![2], vec![0.0, 0.0]);
                st.add_f32(format!("{p}.router_stat_weights"), vec![2, 3], vec![1.0, 0.5, 0.3, 1.0, 0.5, 0.3]);
                st.add_f32(format!("{p}.router_threshold"), vec![2], vec![0.5, 0.5]);
                st.add_bf16(format!("{p}.mass_proj.weight"), vec![2, 256], 0.05, 0.0);
                st.add_f32(format!("{p}.mass_proj.bias"), vec![2], vec![-0.5, -0.5]);
                st.add_f32(format!("{p}.raw_mass_scale"), vec![2], vec![0.54, 0.54]);
                if use_integral {
                    st.add_f32(format!("{p}.integral_lambda_logit"), vec![2], vec![-6.93, -6.93]);
                    st.add_bf16(format!("{p}.integral_gate_proj.weight"), vec![2, 256], 0.01, 0.0);
                    st.add_f32(format!("{p}.integral_gate_proj.bias"), vec![2], vec![-4.0, -4.0]);
                    st.add_f32(format!("{p}.integral_scale"), vec![1, 2, 1, 256], vec![1.0; 512]);
                }
            }
            st.write_to(&dir.join("ark_gdn_adapter.safetensors"));
        };

        let base = std::env::temp_dir().join(format!(
            "m3tis_qwen35_reader_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let ckpt_dir = base.join("ckpt");
        let ad_reader_dir = base.join("ad_reader");
        let ad_all_dir = base.join("ad_all");
        let ad_int_dir = base.join("ad_int");
        let _ = fs::remove_dir_all(&base);
        write_synth_qwen35_ckpt(&ckpt_dir);
        write_synth_qwen35_adapter(&ad_reader_dir, &[3], false);
        write_synth_qwen35_adapter(&ad_all_dir, &[], false);
        write_synth_qwen35_adapter(&ad_int_dir, &[3], true);

        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let mk_opts = |ad: Option<&Path>, tiered: TieredKvConfig| LoadOptions {
            max_ctx: 128,
            max_chunk_rows: 32,
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            tiered_kv: tiered,
            ark_gdn_dir: ad.map(Path::to_path_buf),
            ..Default::default()
        };

        // 1. Integral state adapter rejected cleanly at load time.
        let int_err = match Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &mk_opts(Some(&ad_int_dir), TieredKvConfig::bf16())) {
            Ok(_) => panic!("use_integral_state=true must be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(int_err.contains("use_integral_state"), "{int_err}");

        // 2. Mixed Ark-GDN (layer 1) + kept full-softmax Reader (layer 3) loads with exact per-layer state.
        let (mut m_mix, mut st_mix) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &mk_opts(Some(&ad_reader_dir), TieredKvConfig::bf16()))
                .expect("load mixed Qwen3.5 Ark-GDN + Reader");
        assert!(m_mix.is_ark_gdn());
        assert_eq!(m_mix.ark_keep_reader_layers(), &[3]);
        assert_eq!(m_mix.ark_weights.len(), 2);
        assert!(m_mix.ark_weights[0].is_some() && m_mix.ark_weights[1].is_none());
        assert!(st_mix.ark_states[0].is_some() && st_mix.ark_states[1].is_none());
        assert!(st_mix.kv_caches[0].is_none() && st_mix.kv_caches[1].is_some());
        assert!(st_mix.part_slots > 0, "kept Reader requires allocated split-K scratch");

        // 3. Pre-eviction parity (len 32 <= S+W=36): mixed Ark-GDN+Reader matches unadapted dense baseline.
        let prompt: Vec<i32> = (0..64).map(|i| ((i * 7 + 3) % 62) as i32).collect();
        let (mut m_base, mut st_base) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &mk_opts(None, TieredKvConfig::bf16()))
                .expect("load unadapted Qwen3.5 baseline");
        let (logits_mix_short, _, _) = m_mix.prefill_cached(&mut st_mix, &prompt[..32], &[]).unwrap();
        let (logits_base_short, _, _) = m_base.prefill_cached(&mut st_base, &prompt[..32], &[]).unwrap();
        let short_diff = logits_mix_short
            .iter()
            .zip(logits_base_short.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(short_diff < 0.05, "pre-eviction parity drift: {short_diff}");
        drop(st_base);
        drop(m_base);

        // 4. Post-eviction (len 64 > S+W=36) prefill + CUDA Graph decode vs eager decode parity.
        st_mix.reset(&m_mix.compute_stream).unwrap();
        m_mix.graphs_enabled = true;
        let (pf_logits_g, _, _) = m_mix.prefill_cached(&mut st_mix, &prompt, &[]).unwrap();
        assert!(pf_logits_g.iter().all(|v| v.is_finite()));
        let mut graph_logits = Vec::new();
        let mut tok = pf_logits_g
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        for step in 0..8 {
            let pos = st_mix.pos;
            m_mix.forward_chunk(&mut st_mix, &[tok], pos, true, 1, false, false, ForwardOpts::default()).unwrap();
            m_mix.compute_stream.synchronize().unwrap();
            let row = st_mix.h_logits.as_f32_mut()[..64].to_vec();
            assert!(row.iter().all(|v| v.is_finite()), "non-finite graph logits at step {step}");
            tok = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as i32;
            st_mix.pos += 1;
            st_mix.live_tokens.push(tok);
            graph_logits.push(row);
        }
        assert!(!st_mix.decode_graphs.is_empty(), "expected CUDA graph capture for mixed decode");
        let (means, pool_bytes, gdn_bytes) = m_mix.ark_kv_stats(&st_mix).unwrap().unwrap();
        assert_eq!(means.len(), 1, "ark_kv_stats must report only adapted layers");
        assert!(pool_bytes > 0 && gdn_bytes > 0);

        // Replay exact same sequence eagerly (graphs_enabled = false).
        st_mix.reset(&m_mix.compute_stream).unwrap();
        m_mix.graphs_enabled = false;
        let (pf_logits_e, _, _) = m_mix.prefill_cached(&mut st_mix, &prompt, &[]).unwrap();
        let mut tok_e = pf_logits_e
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        for step in 0..8 {
            let pos = st_mix.pos;
            m_mix.forward_chunk(&mut st_mix, &[tok_e], pos, true, 1, false, false, ForwardOpts::default()).unwrap();
            m_mix.compute_stream.synchronize().unwrap();
            let row = &st_mix.h_logits.as_f32_mut()[..64];
            let diff = row
                .iter()
                .zip(graph_logits[step].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "CUDA graph vs eager mismatch at step {step}: {diff}");
            tok_e = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as i32;
            st_mix.pos += 1;
            st_mix.live_tokens.push(tok_e);
        }

        // Verify all-adapted adapter differs past S+W=36 (proving layer 3 truly uses full-softmax Reader).
        let (mut m_all, mut st_all) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &mk_opts(Some(&ad_all_dir), TieredKvConfig::bf16()))
                .expect("load all-adapted Qwen3.5 Ark-GDN");
        let (pf_logits_all, _, _) = m_all.prefill_cached(&mut st_all, &prompt, &[]).unwrap();
        let reader_vs_all = pf_logits_g
            .iter()
            .zip(pf_logits_all.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(reader_vs_all > 1e-3, "kept Reader layer 3 had no effect vs all-adapted: {reader_vs_all}");
        drop(st_all);
        drop(m_all);

        // 5. Speculative verify + commit_verify (partial & full accept, graphed) parity vs serial decode.
        let suffix: Vec<i32> = (0..10).map(|i| ((i * 11 + 5) % 62) as i32).collect();
        st_mix.reset(&m_mix.compute_stream).unwrap();
        m_mix.graphs_enabled = true;
        let _ = m_mix.prefill_cached(&mut st_mix, &prompt[..48], &[]).unwrap();
        let mut serial_final = vec![0.0f32; 64];
        for &t in &suffix {
            let pos = st_mix.pos;
            m_mix.forward_chunk(&mut st_mix, &[t], pos, true, 1, false, false, ForwardOpts::default()).unwrap();
            m_mix.compute_stream.synchronize().unwrap();
            serial_final.copy_from_slice(&st_mix.h_logits.as_f32_mut()[..64]);
            st_mix.pos += 1;
            st_mix.live_tokens.push(t);
        }
        let (serial_means, _, _) = m_mix.ark_kv_stats(&st_mix).unwrap().unwrap();

        st_mix.reset(&m_mix.compute_stream).unwrap();
        m_mix.graphs_enabled = true;
        let _ = m_mix.prefill_cached(&mut st_mix, &prompt[..48], &[]).unwrap();
        let mut spec_final = vec![0.0f32; 64];
        let mut cursor = 0usize;
        for &(verify_n, accept_n) in &[(6usize, 3usize), (5usize, 5usize), (4usize, 2usize)] {
            let mut draft = Vec::with_capacity(verify_n);
            for j in 0..verify_n {
                if j < accept_n {
                    draft.push(suffix[cursor + j]);
                } else {
                    draft.push(((j * 17 + 1) % 62) as i32);
                }
            }
            let pos = st_mix.pos;
            m_mix.forward_chunk(&mut st_mix, &draft, pos, false, 2, false, false, ForwardOpts::default()).unwrap();
            m_mix.compute_stream.synchronize().unwrap();
            let last_acc_row = &st_mix.h_logits.as_f32_mut()[(accept_n - 1) * 64..accept_n * 64];
            spec_final.copy_from_slice(last_acc_row);
            m_mix.commit_verify(&mut st_mix, &draft[..accept_n]).unwrap();
            cursor += accept_n;
        }
        m_mix.compute_stream.synchronize().unwrap();
        assert_eq!(cursor, suffix.len());
        let (spec_means, _, _) = m_mix.ark_kv_stats(&st_mix).unwrap().unwrap();
        assert_eq!(spec_means, serial_means, "ark_kv_stats mismatch after verify+commit");
        let spec_diff = serial_final
            .iter()
            .zip(spec_final.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Also compare one subsequent serial decode step (`pos = 58`) to prove post-commit
        // recurrent + Ark-GDN + kept-Reader state matches serial state (not just verify row logits).
        let probe_tok = 19i32;
        let p_spec = st_mix.pos;
        m_mix.forward_chunk(&mut st_mix, &[probe_tok], p_spec, true, 1, false, false, ForwardOpts::default()).unwrap();
        m_mix.compute_stream.synchronize().unwrap();
        let spec_next = st_mix.h_logits.as_f32_mut()[..64].to_vec();

        // Repeat serial path + probe_tok (synchronizing each step before reusing `h_step_ctrl`!).
        st_mix.reset(&m_mix.compute_stream).unwrap();
        let _ = m_mix.prefill_cached(&mut st_mix, &prompt[..48], &[]).unwrap();
        for &t in &suffix {
            let pos = st_mix.pos;
            m_mix.forward_chunk(&mut st_mix, &[t], pos, true, 1, false, false, ForwardOpts::default()).unwrap();
            m_mix.compute_stream.synchronize().unwrap();
            st_mix.pos += 1;
            st_mix.live_tokens.push(t);
        }
        let p_ser = st_mix.pos;
        assert_eq!(p_ser, p_spec);
        m_mix.forward_chunk(&mut st_mix, &[probe_tok], p_ser, true, 1, false, false, ForwardOpts::default()).unwrap();
        m_mix.compute_stream.synchronize().unwrap();
        let serial_next = st_mix.h_logits.as_f32_mut()[..64].to_vec();
        let next_diff = serial_next
            .iter()
            .zip(spec_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Also verify unadapted baseline (`m_base2`) has the same BF16 GEMV-vs-GEMM verify envelope.
        let (mut m_base2, mut st_base2) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &mk_opts(None, TieredKvConfig::bf16()))
                .expect("load unadapted baseline for verify reference");
        let _ = m_base2.prefill_cached(&mut st_base2, &prompt[..48], &[]).unwrap();
        for &t in &suffix {
            let pos = st_base2.pos;
            m_base2.forward_chunk(&mut st_base2, &[t], pos, true, 1, false, false, ForwardOpts::default()).unwrap();
            m_base2.compute_stream.synchronize().unwrap();
            st_base2.pos += 1;
            st_base2.live_tokens.push(t);
        }
        let b_pos = st_base2.pos;
        m_base2.forward_chunk(&mut st_base2, &[probe_tok], b_pos, true, 1, false, false, ForwardOpts::default()).unwrap();
        m_base2.compute_stream.synchronize().unwrap();
        let base_ser_next = st_base2.h_logits.as_f32_mut()[..64].to_vec();
        st_base2.reset(&m_base2.compute_stream).unwrap();
        let _ = m_base2.prefill_cached(&mut st_base2, &prompt[..48], &[]).unwrap();
        let mut b_cur = 0usize;
        for &(verify_n, accept_n) in &[(6usize, 3usize), (5usize, 5usize), (4usize, 2usize)] {
            let mut draft = Vec::with_capacity(verify_n);
            for j in 0..verify_n {
                draft.push(if j < accept_n { suffix[b_cur + j] } else { ((j * 17 + 1) % 62) as i32 });
            }
            let pos = st_base2.pos;
            m_base2.forward_chunk(&mut st_base2, &draft, pos, false, 2, false, false, ForwardOpts::default()).unwrap();
            m_base2.compute_stream.synchronize().unwrap();
            m_base2.commit_verify(&mut st_base2, &draft[..accept_n]).unwrap();
            b_cur += accept_n;
        }
        let b_pos2 = st_base2.pos;
        m_base2.forward_chunk(&mut st_base2, &[probe_tok], b_pos2, true, 1, false, false, ForwardOpts::default()).unwrap();
        m_base2.compute_stream.synchronize().unwrap();
        let base_spec_next = st_base2.h_logits.as_f32_mut()[..64].to_vec();
        let base_next_diff = base_ser_next
            .iter()
            .zip(base_spec_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        drop(st_base2);
        drop(m_base2);

        let logit_peak = serial_final.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        println!(
            "[qwen35 reader verify] logit_peak={logit_peak:.4} verify_row_diff={spec_diff:.6} post_commit_next_step_diff={next_diff:.6} unadapted_next_diff={base_next_diff:.6} top1=({},{})",
            argmax(&serial_next),
            argmax(&spec_next),
        );
        assert_eq!(argmax(&serial_final), argmax(&spec_final), "verify row top1 mismatch");
        assert_eq!(argmax(&serial_next), argmax(&spec_next), "post-commit next-step top1 mismatch");
        let tol = (base_next_diff * 2.0).max(5e-3);
        assert!(spec_diff <= tol, "verify+commit vs serial decode drift: {spec_diff} > {tol}");
        assert!(next_diff <= tol, "post-commit next-step drift: {next_diff} > {tol}");
        drop(st_mix);
        drop(m_mix);

        // 6. Tiered KV (WhtQ4) active on kept Reader layer 3 across eviction boundaries (52 and 68).
        let tiered_cfg = TieredKvConfig {
            cold_fmt: ColdKvFormat::WhtQ4,
            n_sink: 4,
            hot_window: 32,
            flush_block: 16,
            hot_dtype: KvHotDtype::Bf16,
        };
        let (mut m_tier, mut st_tier) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &mk_opts(Some(&ad_reader_dir), tiered_cfg))
                .expect("load mixed Qwen3.5 Ark-GDN + tiered-KV Reader");
        assert!(st_tier.first_kv().unwrap().is_tiered());
        assert!(st_tier.cold_init_m.is_some(), "tiered kept Reader requires cold_init scratch");
        let _ = m_tier.prefill_cached(&mut st_tier, &prompt[..50], &[]).unwrap();
        assert_eq!(st_tier.first_kv().unwrap().cold_len(), 0);
        // Decode 6 tokens crossing eviction boundary pos=52 (4 + 32 + 16).
        for step in 0..6 {
            let pos = st_tier.pos;
            m_tier.forward_chunk(&mut st_tier, &[((step * 5 + 1) % 62) as i32], pos, true, 1, false, false, ForwardOpts::default()).unwrap();
            m_tier.compute_stream.synchronize().unwrap();
            assert!(st_tier.h_logits.as_f32_mut()[..64].iter().all(|v| v.is_finite()));
            st_tier.pos += 1;
            st_tier.live_tokens.push(((step * 5 + 1) % 62) as i32);
        }
        assert_eq!(st_tier.first_kv().unwrap().cold_len(), 16, "kept Reader must evict at boundary 52");
        // Verify + commit crossing second eviction boundary pos=68.
        let _ = m_tier.prefill_cached(&mut st_tier, &prompt[..64], &[]).unwrap();
        assert_eq!(st_tier.first_kv().unwrap().cold_len(), 16);
        let vdraft = [1i32, 2, 3, 4];
        let vpos = st_tier.pos;
        m_tier.forward_chunk(&mut st_tier, &vdraft, vpos, false, 2, false, false, ForwardOpts::default()).unwrap();
        m_tier.commit_verify(&mut st_tier, &vdraft).unwrap();
        m_tier.compute_stream.synchronize().unwrap();
        assert_eq!(st_tier.first_kv().unwrap().cold_len(), 32, "commit_verify must evict kept Reader at boundary 68");
        st_tier.reset(&m_tier.compute_stream).unwrap();
        assert_eq!(st_tier.first_kv().unwrap().cold_len(), 0);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn gpu_qwen35_solospec_end_to_end_parity() {
        use m3tis_cuda::tiered_kv::{ColdKvFormat, KvHotDtype};
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);

        struct StBuilder {
            headers: Vec<(String, &'static str, Vec<usize>, usize, usize)>,
            data: Vec<u8>,
            rng: u64,
        }
        impl StBuilder {
            fn next_f32(&mut self) -> f32 {
                self.rng = self
                    .rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((self.rng >> 40) as f32) / ((1u32 << 24) as f32);
                u * 2.0 - 1.0
            }
            fn add_f32(&mut self, name: String, shape: Vec<usize>, vals: Vec<f32>) {
                let start = self.data.len();
                for v in vals {
                    self.data.extend_from_slice(&v.to_le_bytes());
                }
                let end = self.data.len();
                self.headers.push((name, "F32", shape, start, end));
            }
            fn add_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
                let n: usize = shape.iter().product();
                let start = self.data.len();
                for _ in 0..n {
                    let v = self.next_f32() * scale + bias;
                    self.data.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                let end = self.data.len();
                self.headers.push((name, "BF16", shape, start, end));
            }
            fn write_to(&self, path: &Path) {
                let mut hdr = String::from("{");
                for (i, (name, dtype, shape, s, e)) in self.headers.iter().enumerate() {
                    if i > 0 {
                        hdr.push(',');
                    }
                    let sh: String = shape
                        .iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    hdr.push_str(&format!(
                        "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{sh}],\"data_offsets\":[{s},{e}]}}"
                    ));
                }
                hdr.push('}');
                let hbytes = hdr.as_bytes();
                let mut out = Vec::with_capacity(8 + hbytes.len() + self.data.len());
                out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
                out.extend_from_slice(hbytes);
                out.extend_from_slice(&self.data);
                fs::write(path, out).unwrap();
            }
        }

        let base = std::env::temp_dir().join(format!(
            "m3tis_qwen35_solospec_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let ckpt_dir = base.join("ckpt");
        let ss_dir = base.join("solospec");
        let ss_bad_dir = base.join("solospec_bad");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&ckpt_dir).unwrap();
        fs::create_dir_all(&ss_dir).unwrap();
        fs::create_dir_all(&ss_bad_dir).unwrap();

        let cfg_json = r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "rms_norm_eps": 1e-6,
                "vocab_size": 64,
                "rope_parameters": {
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [11, 11, 10]
                },
                "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
                "eos_token_id": 63
            }
        }"#;
        fs::write(ckpt_dir.join("config.json"), cfg_json).unwrap();
        let tok_cfg = r#"{
            "added_tokens_decoder": {
                "62": { "content": "<|fim_pad|>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": false }
            }
        }"#;
        fs::write(ckpt_dir.join("tokenizer_config.json"), tok_cfg).unwrap();

        let mut st = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0x5010_5bec_0001u64,
        };
        let pfx = "model.";
        let d = 256usize;
        let inter = 512usize;
        let vocab = 64usize;
        let c_dim = 768usize;
        let val_dim = 256usize;
        st.add_bf16(format!("{pfx}embed_tokens.weight"), vec![vocab, d], 0.15, 0.0);
        for l in 0..4 {
            let lp = format!("{pfx}layers.{l}");
            st.add_bf16(format!("{lp}.input_layernorm.weight"), vec![d], 0.02, 0.0);
            st.add_bf16(format!("{lp}.post_attention_layernorm.weight"), vec![d], 0.02, 0.0);
            if l % 2 == 0 {
                st.add_bf16(format!("{lp}.linear_attn.in_proj_qkv.weight"), vec![c_dim, d], 0.05, 0.0);
                st.add_bf16(format!("{lp}.linear_attn.in_proj_z.weight"), vec![val_dim, d], 0.05, 0.0);
                st.add_bf16(format!("{lp}.linear_attn.in_proj_a.weight"), vec![2, d], 0.05, 0.0);
                st.add_bf16(format!("{lp}.linear_attn.in_proj_b.weight"), vec![2, d], 0.05, 0.0);
                st.add_bf16(format!("{lp}.linear_attn.conv1d.weight"), vec![c_dim, 1, 4], 0.05, 0.0);
                st.add_f32(format!("{lp}.linear_attn.A_log"), vec![2], vec![-1.0, -1.2]);
                st.add_f32(format!("{lp}.linear_attn.dt_bias"), vec![2], vec![-2.0, -2.0]);
                st.add_bf16(format!("{lp}.linear_attn.norm.weight"), vec![128], 0.02, 1.0);
                st.add_bf16(format!("{lp}.linear_attn.out_proj.weight"), vec![d, val_dim], 0.05, 0.0);
            } else {
                st.add_bf16(format!("{lp}.self_attn.q_proj.weight"), vec![2 * 512, d], 0.05, 0.0);
                st.add_bf16(format!("{lp}.self_attn.k_proj.weight"), vec![2 * 256, d], 0.05, 0.0);
                st.add_bf16(format!("{lp}.self_attn.v_proj.weight"), vec![2 * 256, d], 0.05, 0.0);
                st.add_bf16(format!("{lp}.self_attn.o_proj.weight"), vec![d, 2 * 256], 0.05, 0.0);
                st.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![256], 0.02, 0.0);
                st.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![256], 0.02, 0.0);
            }
            st.add_bf16(format!("{lp}.mlp.gate_proj.weight"), vec![inter, d], 0.05, 0.0);
            st.add_bf16(format!("{lp}.mlp.up_proj.weight"), vec![inter, d], 0.05, 0.0);
            st.add_bf16(format!("{lp}.mlp.down_proj.weight"), vec![d, inter], 0.05, 0.0);
        }
        st.add_bf16(format!("{pfx}norm.weight"), vec![d], 0.02, 0.0);
        st.add_bf16("lm_head.weight".to_owned(), vec![vocab, d], 0.08, 0.0);
        st.write_to(&ckpt_dir.join("model.safetensors"));

        // Write valid rank-12 (non-multiple-of-8 > 8, padded to 16 on load) alpha-24 SoloSpec LoRA
        // targeting out_proj & o_proj.
        let lora_cfg = r#"{
            "peft_type": "LORA",
            "r": 12,
            "lora_alpha": 24,
            "target_modules": ["o_proj", "out_proj"],
            "fan_in_fan_out": false
        }"#;
        fs::write(ss_dir.join("adapter_config.json"), lora_cfg).unwrap();
        let mut lst = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0x104a_beef_1234u64,
        };
        for l in 0..4 {
            let (mod_sub, in_d) = if l % 2 == 0 {
                ("linear_attn.out_proj", val_dim)
            } else {
                ("self_attn.o_proj", 2 * 256)
            };
            let a_vals: Vec<f32> = (0..12 * in_d).map(|_| lst.next_f32() * 0.04).collect();
            let b_vals: Vec<f32> = (0..d * 12).map(|_| lst.next_f32() * 0.04).collect();
            lst.add_f32(
                format!("base_model.model.model.layers.{l}.{mod_sub}.lora_A.weight"),
                vec![12, in_d],
                a_vals,
            );
            lst.add_f32(
                format!("base_model.model.model.layers.{l}.{mod_sub}.lora_B.weight"),
                vec![d, 12],
                b_vals,
            );
        }
        lst.write_to(&ss_dir.join("adapter_model.safetensors"));

        // Ensure i64 mask_token_id overflow (2^32 + 5) does not wrap into a valid i32 id.
        let ss_wrap_dir = base.join("solospec_wrap");
        fs::create_dir_all(&ss_wrap_dir).unwrap();
        fs::write(ss_wrap_dir.join("adapter_config.json"), lora_cfg).unwrap();
        fs::copy(
            ss_dir.join("adapter_model.safetensors"),
            ss_wrap_dir.join("adapter_model.safetensors"),
        )
        .unwrap();
        fs::write(
            ss_wrap_dir.join("solospec_config.json"),
            r#"{"mask_token_id": 4294967301, "width": 32}"#,
        )
        .unwrap();
        let st_idx = m3tis_format::safetensors::SafetensorsIndex::open_dir(&ckpt_dir).unwrap();
        let cfg_cpu = Qwen35MoeConfig::from_checkpoint(&ckpt_dir, &st_idx).unwrap();
        assert!(
            validate_solospec_cpu(&ckpt_dir, &cfg_cpu, &ss_wrap_dir).is_err(),
            "mask_token_id = 2^32 + 5 must be rejected without i64->i32 wrap"
        );

        // Write an invalid SoloSpec LoRA with an unsupported target module (`mlp.gate_proj`) -> must fail fast.
        fs::write(ss_bad_dir.join("adapter_config.json"), lora_cfg).unwrap();
        let mut bad_st = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0xbad0_1234u64,
        };
        bad_st.add_f32(
            "base_model.model.model.layers.1.mlp.gate_proj.lora_A.weight".to_owned(),
            vec![16, d],
            vec![0.01; 16 * d],
        );
        bad_st.add_f32(
            "base_model.model.model.layers.1.mlp.gate_proj.lora_B.weight".to_owned(),
            vec![inter, 16],
            vec![0.01; inter * 16],
        );
        bad_st.write_to(&ss_bad_dir.join("adapter_model.safetensors"));

        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let bad_opts = LoadOptions {
            max_ctx: 128,
            max_chunk_rows: 32,
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            solospec_dir: Some(ss_bad_dir.clone()),
            ..Default::default()
        };
        assert!(
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &bad_opts).is_err(),
            "unsupported SoloSpec target module must fail at load time"
        );

        let tiered_cfg = TieredKvConfig {
            cold_fmt: ColdKvFormat::WhtQ4,
            n_sink: 4,
            hot_window: 32,
            flush_block: 16,
            hot_dtype: KvHotDtype::Bf16,
        };
        let opts = LoadOptions {
            max_ctx: 128,
            max_chunk_rows: 32,
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            tiered_kv: tiered_cfg,
            solospec_dir: Some(ss_dir.clone()),
            ..Default::default()
        };
        let (mut model, mut st) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &opts).expect("load SoloSpec model");
        assert!(model.solospec.is_some());
        assert_eq!(st.verify_max_rows, 32);
        assert_eq!(
            model.solospec.as_ref().unwrap().max_rank,
            16,
            "rank-12 LoRA must be zero-padded to multiple of 8 (16) for aligned uint4 loads"
        );

        // 0. Loading --solospec must not change commit/prefill behavior for 17..=32 row chunks.
        let base_opts = LoadOptions {
            solospec_dir: None,
            ..opts.clone()
        };
        let (mut base_model, mut base_st) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &base_opts).expect("load baseline");
        let pf20: Vec<i32> = (0..20).map(|i| (i * 3 + 1) % (vocab as i32 - 2)).collect();
        let (base_pf, _, _) = base_model
            .prefill_cached(&mut base_st, &pf20, &[])
            .unwrap();
        let (ss_pf, _, _) = model.prefill_cached(&mut st, &pf20, &[]).unwrap();
        assert_eq!(
            base_pf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ss_pf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "20-token prefill logits must be bit-identical with and without --solospec"
        );
        assert!(
            !st.decode_graphs.keys().any(|k| k.commit_state && k.m > VERIFY_MAX_ROWS),
            "SoloSpec must not capture commit graphs for m > VERIFY_MAX_ROWS"
        );
        // Also test a 72-token prompt (crosses eviction at 52 -> chunk 20 with cold_len > 0).
        base_st.reset(&base_model.compute_stream).unwrap();
        st.reset(&model.compute_stream).unwrap();
        let pf72: Vec<i32> = (0..72).map(|i| (i * 5 + 1) % (vocab as i32 - 2)).collect();
        let (base_pf72, _, _) = base_model
            .prefill_cached(&mut base_st, &pf72, &[])
            .unwrap();
        let (ss_pf72, _, _) = model.prefill_cached(&mut st, &pf72, &[]).unwrap();
        assert_eq!(
            base_pf72.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ss_pf72.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "72-token prefill logits (with cold_len > 0 tail chunk of 20) must be bit-identical with and without --solospec"
        );
        assert!(
            !st.decode_graphs.keys().any(|k| k.commit_state && k.m > VERIFY_MAX_ROWS),
            "SoloSpec must not capture commit graphs for m > VERIFY_MAX_ROWS even with cold_len > 0"
        );
        drop((base_model, base_st));
        st.reset(&model.compute_stream).unwrap();

        // Prompt length 2 < n_sink=4 tests tiered KV sink protection + crossing eviction boundary pos=52.
        let prompt = [3i32, 11];
        let max_gen = 60usize;

        // 1. Greedy AR (max_drafts=0) vs Greedy SoloSpec (max_drafts=31, width=32)
        let ar_g = model
            .generate_stream(
                &mut st,
                &prompt,
                &[],
                max_gen,
                0,
                0.0,
                0.0,
                1.0,
                42,
                ForwardOpts::default(),
                &mut |_| true,
            )
            .unwrap();
        let ar_pos = st.pos;
        let ar_live = st.live_tokens.clone();

        st.reset(&model.compute_stream).unwrap();
        let ss_g = model
            .generate_stream(
                &mut st,
                &prompt,
                &[],
                max_gen,
                31,
                0.0,
                0.0,
                1.0,
                42,
                ForwardOpts::default(),
                &mut |_| true,
            )
            .unwrap();
        assert!(ss_g.spec_stats.rounds > 0, "expected SoloSpec rounds");
        assert_eq!(
            ss_g.generated_tokens, ar_g.generated_tokens,
            "SoloSpec greedy tokens must match AR exactly (including across sink & eviction boundaries)"
        );
        assert_eq!(st.pos, ar_pos, "post-generation st.pos must match AR");
        assert_eq!(st.live_tokens, ar_live, "post-generation live_tokens must match AR");
        assert_eq!(
            st.first_kv().unwrap().cold_len(),
            16,
            "SoloSpec generation crossing pos=52 must trigger tiered KV eviction"
        );
        assert!(
            st.decode_graphs.keys().any(|k| k.solospec_mode.is_two_pass_draft()),
            "expected CUDA graph capture for SoloSpec draft pass"
        );

        // 2. DICE stochastic (T=0.8, top_p=0.95, seed=12345): AR vs SoloSpec exact parity
        st.reset(&model.compute_stream).unwrap();
        let ar_d = model
            .generate_stream(
                &mut st,
                &prompt,
                &[],
                32,
                0,
                0.0,
                0.8,
                0.95,
                12345,
                ForwardOpts::default(),
                &mut |_| true,
            )
            .unwrap();
        let ar_d_pos = st.pos;
        let ar_d_live = st.live_tokens.clone();

        st.reset(&model.compute_stream).unwrap();
        let ss_d = model
            .generate_stream(
                &mut st,
                &prompt,
                &[],
                32,
                31,
                0.0,
                0.8,
                0.95,
                12345,
                ForwardOpts::default(),
                &mut |_| true,
            )
            .unwrap();
        assert!(ss_d.spec_stats.rounds > 0);
        assert_eq!(
            ss_d.generated_tokens, ar_d.generated_tokens,
            "SoloSpec DICE stochastic tokens must match AR DICE exactly"
        );
        assert_eq!(st.pos, ar_d_pos);
        assert_eq!(st.live_tokens, ar_d_live);

        // 3. Early callback abort mid-block: must never over-commit live_tokens or st.pos.
        st.reset(&model.compute_stream).unwrap();
        let mut seen = 0usize;
        let ss_abort = model
            .generate_stream(
                &mut st,
                &[5, 7, 9, 13, 17],
                &[],
                40,
                31,
                0.0,
                0.0,
                1.0,
                42,
                ForwardOpts::default(),
                &mut |_| {
                    seen += 1;
                    seen < 7
                },
            )
            .unwrap();
        assert_eq!(ss_abort.generated_tokens.len(), 7);
        assert_eq!(ss_abort.finish_reason, "stop");
        assert_eq!(st.pos, 5 + 6, "abort after 7 emitted tokens must commit exactly 6 input tokens");
        assert_eq!(st.live_tokens.len(), st.pos);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn gpu_qwen35_solospec_litetree_end_to_end_parity() {
        use m3tis_cuda::tiered_kv::{ColdKvFormat, KvHotDtype};

        fn lcg(s: &mut u64) -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((((*s >> 33) as u32) as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        }

        struct StBuilder {
            headers: Vec<(String, String, Vec<usize>, usize, usize)>,
            data: Vec<u8>,
            rng: u64,
        }
        impl StBuilder {
            fn add_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32) {
                let n: usize = shape.iter().product();
                let start = self.data.len();
                self.data.reserve(n * 2);
                for _ in 0..n {
                    let v = lcg(&mut self.rng) * scale;
                    self.data.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                let end = self.data.len();
                self.headers.push((name, "BF16".to_owned(), shape, start, end));
            }
            fn add_f32(&mut self, name: String, shape: Vec<usize>, vals: Vec<f32>) {
                let start = self.data.len();
                self.data.reserve(vals.len() * 4);
                for v in vals {
                    self.data.extend_from_slice(&v.to_le_bytes());
                }
                let end = self.data.len();
                self.headers.push((name, "F32".to_owned(), shape, start, end));
            }
            fn add_f32_rand(&mut self, name: String, shape: Vec<usize>, scale: f32) {
                let n: usize = shape.iter().product();
                let vals: Vec<f32> = (0..n).map(|_| lcg(&mut self.rng) * scale).collect();
                self.add_f32(name, shape, vals);
            }
            fn write_to(&self, path: &Path) {
                let mut hdr = String::from("{");
                for (i, (name, dtype, shape, s, e)) in self.headers.iter().enumerate() {
                    if i > 0 {
                        hdr.push(',');
                    }
                    let sh: Vec<String> = shape.iter().map(|x| x.to_string()).collect();
                    hdr.push_str(&format!(
                        "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{s},{e}]}}",
                        sh.join(",")
                    ));
                }
                hdr.push('}');
                let hbytes = hdr.as_bytes();
                let mut out = Vec::with_capacity(8 + hbytes.len() + self.data.len());
                out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
                out.extend_from_slice(hbytes);
                out.extend_from_slice(&self.data);
                fs::write(path, out).expect("write safetensors");
            }
        }

        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|t| t.as_nanos())
            .unwrap_or(0);
        let base = std::env::temp_dir().join(format!(
            "m3tis_qwen35_solospec_lt_{}_{}",
            std::process::id(),
            uniq
        ));
        let ckpt_dir = base.join("ckpt");
        let ss_dir = base.join("solospec");
        let lt_dir = ss_dir.join("litetree");
        let lt_bad_dir = base.join("solospec_bad_lt");
        fs::create_dir_all(&ckpt_dir).unwrap();
        fs::create_dir_all(&lt_dir).unwrap();
        fs::create_dir_all(lt_bad_dir.join("litetree")).unwrap();

        let d = 256usize;
        let inter = 512usize;
        let vocab = 64usize;
        let mask_id = 62i32;
        let nh_k = 2usize;
        let nh_v = 4usize;
        let kd = 128usize;
        let vd = 128usize;
        let c_dim = 2 * nh_k * kd + nh_v * vd;
        let val_dim = nh_v * vd;
        let nh_q = 4usize;
        let nh_kv = 2usize;
        let hd = 256usize;
        let n_layers = 4usize;

        let cfg_json = format!(
            r#"{{
              "model_type": "qwen3_5",
              "hidden_size": {d},
              "intermediate_size": {inter},
              "vocab_size": {vocab},
              "num_hidden_layers": {n_layers},
              "num_attention_heads": {nh_q},
              "num_key_value_heads": {nh_kv},
              "head_dim": {hd},
              "linear_num_key_heads": {nh_k},
              "linear_num_value_heads": {nh_v},
              "linear_key_head_dim": {kd},
              "linear_value_head_dim": {vd},
              "rms_norm_eps": 1e-6,
              "rope_theta": 10000000.0,
              "partial_rotary_factor": 0.25,
              "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
              "eos_token_id": [63]
            }}"#
        );
        fs::write(ckpt_dir.join("config.json"), cfg_json).unwrap();
        fs::write(
            ckpt_dir.join("tokenizer_config.json"),
            format!(
                r#"{{"added_tokens_decoder": {{"{mask_id}": {{"content": "<|fim_pad|>"}}}}}}"#
            ),
        )
        .unwrap();

        let mut st_b = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0x74ee_2701u64,
        };
        st_b.add_bf16("model.embed_tokens.weight".to_owned(), vec![vocab, d], 0.25);
        st_b.add_bf16("model.norm.weight".to_owned(), vec![d], 0.05);
        st_b.add_bf16("lm_head.weight".to_owned(), vec![vocab, d], 0.25);
        for l in 0..n_layers {
            st_b.add_bf16(format!("model.layers.{l}.input_layernorm.weight"), vec![d], 0.05);
            st_b.add_bf16(format!("model.layers.{l}.post_attention_layernorm.weight"), vec![d], 0.05);
            st_b.add_bf16(format!("model.layers.{l}.mlp.gate_proj.weight"), vec![inter, d], 0.08);
            st_b.add_bf16(format!("model.layers.{l}.mlp.up_proj.weight"), vec![inter, d], 0.08);
            st_b.add_bf16(format!("model.layers.{l}.mlp.down_proj.weight"), vec![d, inter], 0.08);
            if l % 2 == 0 {
                st_b.add_bf16(format!("model.layers.{l}.linear_attn.in_proj_qkv.weight"), vec![c_dim, d], 0.08);
                st_b.add_bf16(format!("model.layers.{l}.linear_attn.in_proj_z.weight"), vec![val_dim, d], 0.08);
                st_b.add_bf16(format!("model.layers.{l}.linear_attn.in_proj_a.weight"), vec![nh_v, d], 0.08);
                st_b.add_bf16(format!("model.layers.{l}.linear_attn.in_proj_b.weight"), vec![nh_v, d], 0.08);
                st_b.add_bf16(format!("model.layers.{l}.linear_attn.conv1d.weight"), vec![c_dim, 1, 4], 0.2);
                st_b.add_f32(format!("model.layers.{l}.linear_attn.A_log"), vec![nh_v], vec![-0.5; nh_v]);
                st_b.add_f32(format!("model.layers.{l}.linear_attn.dt_bias"), vec![nh_v], vec![0.1; nh_v]);
                st_b.add_bf16(format!("model.layers.{l}.linear_attn.norm.weight"), vec![vd], 0.05);
                st_b.add_bf16(format!("model.layers.{l}.linear_attn.out_proj.weight"), vec![d, val_dim], 0.08);
            } else {
                st_b.add_bf16(format!("model.layers.{l}.self_attn.q_proj.weight"), vec![nh_q * 512, d], 0.08);
                st_b.add_bf16(format!("model.layers.{l}.self_attn.k_proj.weight"), vec![nh_kv * hd, d], 0.08);
                st_b.add_bf16(format!("model.layers.{l}.self_attn.v_proj.weight"), vec![nh_kv * hd, d], 0.08);
                st_b.add_bf16(format!("model.layers.{l}.self_attn.q_norm.weight"), vec![hd], 0.05);
                st_b.add_bf16(format!("model.layers.{l}.self_attn.k_norm.weight"), vec![hd], 0.05);
                st_b.add_bf16(format!("model.layers.{l}.self_attn.o_proj.weight"), vec![d, nh_q * hd], 0.08);
            }
        }
        st_b.write_to(&ckpt_dir.join("model.safetensors"));

        let lora_cfg = r#"{"peft_type":"LORA","r":12,"lora_alpha":24,"fan_in_fan_out":false}"#;
        fs::write(ss_dir.join("adapter_config.json"), lora_cfg).unwrap();
        let mut lst = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0x5010_74eeu64,
        };
        for l in 0..n_layers {
            let (mkey, in_d) = if l % 2 == 0 {
                (format!("base_model.model.model.layers.{l}.linear_attn.out_proj"), val_dim)
            } else {
                (format!("base_model.model.model.layers.{l}.self_attn.o_proj"), nh_q * hd)
            };
            lst.add_f32_rand(format!("{mkey}.lora_A.weight"), vec![12, in_d], 0.05);
            lst.add_f32_rand(format!("{mkey}.lora_B.weight"), vec![d, 12], 0.05);
        }
        lst.write_to(&ss_dir.join("adapter_model.safetensors"));

        // Synthetic LiteTree head (`d_embed=d_h=256`, `depth=31, K=20, r=512, hid=512, m_h=32`).
        let lt_cfg = format!(
            r#"{{"d_embed": {d}, "depth": 31, "K": 20, "r": 512, "d_h": {d}, "hid": 512, "m_h": 32}}"#
        );
        fs::write(lt_dir.join("config.json"), &lt_cfg).unwrap();
        let mut hst = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0x117e_74eeu64,
        };
        hst.add_f32_rand("Wh.weight".to_owned(), vec![512, d], 0.06);
        hst.add_f32_rand("Wu.weight".to_owned(), vec![512, d], 0.06);
        hst.add_f32_rand("Wv.weight".to_owned(), vec![512, d], 0.06);
        hst.add_f32_rand("w.weight".to_owned(), vec![1, d], 0.06);
        hst.add_f32_rand("M.weight".to_owned(), vec![512, 512], 0.04);
        hst.add_f32_rand("Wm.weight".to_owned(), vec![32, 512], 0.06);
        hst.add_f32_rand("mlp.0.weight".to_owned(), vec![512, 147], 0.05);
        hst.add_f32_rand("mlp.0.bias".to_owned(), vec![512], 0.05);
        hst.add_f32_rand("mlp.2.weight".to_owned(), vec![22, 512], 0.05);
        hst.add_f32_rand("mlp.2.bias".to_owned(), vec![22], 0.05);
        hst.add_f32_rand("q.weight".to_owned(), vec![1, 42], 0.1);
        hst.add_f32_rand("g".to_owned(), vec![31, 512], 0.2);
        hst.add_f32_rand("gh".to_owned(), vec![31, 512], 0.2);
        hst.add_f32("log_a".to_owned(), vec![31], vec![0.0; 31]);
        hst.add_f32_rand("T".to_owned(), vec![31, 21, 20], 0.3);
        hst.add_f32("eq".to_owned(), vec![31], vec![0.05; 31]);
        hst.add_f32("bn".to_owned(), vec![31], vec![-1.5; 31]);
        hst.write_to(&lt_dir.join("head.safetensors"));

        // Invalid LiteTree config (`d_embed` mismatch) must fail fast on load.
        fs::write(lt_bad_dir.join("adapter_config.json"), lora_cfg).unwrap();
        fs::copy(
            ss_dir.join("adapter_model.safetensors"),
            lt_bad_dir.join("adapter_model.safetensors"),
        )
        .unwrap();
        fs::write(
            lt_bad_dir.join("litetree/config.json"),
            r#"{"d_embed": 5120, "depth": 31, "K": 20, "r": 512, "d_h": 5120, "hid": 512, "m_h": 32}"#,
        )
        .unwrap();
        fs::copy(
            lt_dir.join("head.safetensors"),
            lt_bad_dir.join("litetree/head.safetensors"),
        )
        .unwrap();

        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let tiered_cfg = TieredKvConfig {
            cold_fmt: ColdKvFormat::WhtQ4,
            n_sink: 4,
            hot_window: 32,
            flush_block: 16,
            hot_dtype: KvHotDtype::Bf16,
        };
        let bad_lt_opts = LoadOptions {
            max_ctx: 128,
            max_chunk_rows: 32,
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            solospec_dir: Some(lt_bad_dir.clone()),
            ..Default::default()
        };
        assert!(
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &bad_lt_opts).is_err(),
            "mismatched LiteTree d_embed must fail at load time"
        );

        let opts = LoadOptions {
            max_ctx: 128,
            max_chunk_rows: 32,
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            tiered_kv: tiered_cfg,
            solospec_dir: Some(ss_dir.clone()),
            ..Default::default()
        };
        let (mut model, mut st) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &opts).expect("load LiteTree model");
        assert!(model.solospec.as_ref().unwrap().litetree.is_some());
        assert!(st.litetree.is_some());

        // 1. Greedy AR vs Greedy SoloSpec LiteTree across sink (<4) + tiered KV eviction (pos=52) + multi-turn!
        let prompt = [3i32, 11];
        let max_gen = 60usize;
        let ar_g = model
            .generate_stream(&mut st, &prompt, &[], max_gen, 0, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        let ar_pos = st.pos;
        let ar_live = st.live_tokens.clone();
        // Second turn continuing the exact same state
        let mut turn2_prompt = ar_live.clone();
        turn2_prompt.push(19);
        turn2_prompt.push(23);
        let ar_t2 = model
            .generate_stream(&mut st, &turn2_prompt, &[], 12, 0, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();

        st.reset(&model.compute_stream).unwrap();
        let lt_g = model
            .generate_stream(&mut st, &prompt, &[], max_gen, 31, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert!(lt_g.spec_stats.rounds > 0);
        assert_eq!(lt_g.generated_tokens, ar_g.generated_tokens, "LiteTree greedy tokens must match AR");
        assert_eq!(st.pos, ar_pos);
        assert_eq!(st.live_tokens, ar_live);
        assert_eq!(st.first_kv().unwrap().cold_len(), 16);
        assert!(
            st.decode_graphs.keys().any(|k| k.solospec_mode.is_tree_verify()),
            "expected CUDA graph capture for SoloSpec LiteTree tree_verify pass"
        );
        // Second turn on live LiteTree-committed state must match AR bit-for-bit!
        let lt_t2 = model
            .generate_stream(&mut st, &turn2_prompt, &[], 12, 31, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert_eq!(
            lt_t2.generated_tokens, ar_t2.generated_tokens,
            "second turn reusing LiteTree-committed state must match AR"
        );

        // 2. DICE stochastic (T=0.8, top_p=0.95, seed=12345): AR vs LiteTree exact parity!
        st.reset(&model.compute_stream).unwrap();
        let ar_d = model
            .generate_stream(&mut st, &prompt, &[], 36, 0, 0.0, 0.8, 0.95, 12345, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        let ar_d_pos = st.pos;
        let ar_d_live = st.live_tokens.clone();

        st.reset(&model.compute_stream).unwrap();
        let lt_d = model
            .generate_stream(&mut st, &prompt, &[], 36, 31, 0.0, 0.8, 0.95, 12345, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert!(lt_d.spec_stats.rounds > 0);
        assert_eq!(lt_d.generated_tokens, ar_d.generated_tokens, "LiteTree DICE tokens must match AR");
        assert_eq!(st.pos, ar_d_pos);
        assert_eq!(st.live_tokens, ar_d_live);

        // 3. Mid-block callback abort: must never over-commit!
        st.reset(&model.compute_stream).unwrap();
        let mut seen = 0usize;
        let lt_abort = model
            .generate_stream(
                &mut st,
                &[5, 7, 9, 13, 17],
                &[],
                40,
                31,
                0.0,
                0.0,
                1.0,
                42,
                ForwardOpts::default(),
                &mut |_| {
                    seen += 1;
                    seen < 7
                },
            )
            .unwrap();
        assert_eq!(lt_abort.generated_tokens.len(), 7);
        assert_eq!(lt_abort.finish_reason, "stop");
        assert_eq!(st.pos, 5 + 6);
        assert_eq!(st.live_tokens.len(), st.pos);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn gpu_qwen35_solospec_phase3_onepass_and_sparse_parity() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);

        struct StBuilder {
            headers: Vec<(String, String, Vec<usize>, usize, usize)>,
            data: Vec<u8>,
            rng: u64,
        }
        impl StBuilder {
            fn next_f32(&mut self) -> f32 {
                self.rng = self
                    .rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((self.rng >> 40) as f32) / ((1u32 << 24) as f32);
                u * 2.0 - 1.0
            }
            fn add_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
                let n: usize = shape.iter().product();
                let start = self.data.len();
                for _ in 0..n {
                    let v = bias + self.next_f32() * scale;
                    self.data.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                let end = self.data.len();
                self.headers.push((name, "BF16".to_owned(), shape, start, end));
            }
            fn add_f32(&mut self, name: String, shape: Vec<usize>, vals: Vec<f32>) {
                let n: usize = shape.iter().product();
                assert_eq!(n, vals.len());
                let start = self.data.len();
                for v in vals {
                    self.data.extend_from_slice(&v.to_le_bytes());
                }
                let end = self.data.len();
                self.headers.push((name, "F32".to_owned(), shape, start, end));
            }
            fn add_f32_rand(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
                let n: usize = shape.iter().product();
                let vals: Vec<f32> = (0..n).map(|_| bias + self.next_f32() * scale).collect();
                self.add_f32(name, shape, vals);
            }
            fn write_to(&self, path: &Path) {
                let mut hdr = String::from("{");
                for (i, (name, dtype, shape, s, e)) in self.headers.iter().enumerate() {
                    if i > 0 {
                        hdr.push(',');
                    }
                    let sh: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
                    hdr.push_str(&format!(
                        "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{s},{e}]}}",
                        sh.join(",")
                    ));
                }
                hdr.push('}');
                let hbytes = hdr.as_bytes();
                let mut out = Vec::with_capacity(8 + hbytes.len() + self.data.len());
                out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
                out.extend_from_slice(hbytes);
                out.extend_from_slice(&self.data);
                fs::write(path, out).unwrap();
            }
        }

        let base = std::env::temp_dir().join(format!(
            "m3tis_qwen35_solospec_p3_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let ckpt_dir = base.join("ckpt");
        let ss_op_tree_dir = base.join("solospec_op_tree");
        let ss_op_chain16_dir = base.join("solospec_op_chain16");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&ckpt_dir).unwrap();
        fs::create_dir_all(&ss_op_tree_dir).unwrap();
        fs::create_dir_all(&ss_op_chain16_dir).unwrap();

        let cfg_json = r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "rms_norm_eps": 1e-6,
                "vocab_size": 64,
                "rope_parameters": {
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [11, 11, 10]
                },
                "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
                "eos_token_id": 63
            }
        }"#;
        fs::write(ckpt_dir.join("config.json"), cfg_json).unwrap();
        fs::write(
            ckpt_dir.join("tokenizer_config.json"),
            r#"{"added_tokens_decoder":{"62":{"content":"<|fim_pad|>"}}}"#,
        )
        .unwrap();

        let pfx = "model.";
        let d = 256usize;
        let inter = 512usize;
        let vocab = 64usize;
        let c_dim = 768usize;
        let val_dim = 256usize;
        let mut st_b = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0x5010_5bec_3333u64,
        };
        st_b.add_bf16(format!("{pfx}embed_tokens.weight"), vec![vocab, d], 0.15, 0.0);
        for l in 0..4 {
            let lp = format!("{pfx}layers.{l}");
            st_b.add_bf16(format!("{lp}.input_layernorm.weight"), vec![d], 0.02, 0.0);
            st_b.add_bf16(format!("{lp}.post_attention_layernorm.weight"), vec![d], 0.02, 0.0);
            if l % 2 == 0 {
                st_b.add_bf16(format!("{lp}.linear_attn.in_proj_qkv.weight"), vec![c_dim, d], 0.05, 0.0);
                st_b.add_bf16(format!("{lp}.linear_attn.in_proj_z.weight"), vec![val_dim, d], 0.05, 0.0);
                st_b.add_bf16(format!("{lp}.linear_attn.in_proj_a.weight"), vec![2, d], 0.05, 0.0);
                st_b.add_bf16(format!("{lp}.linear_attn.in_proj_b.weight"), vec![2, d], 0.05, 0.0);
                st_b.add_bf16(format!("{lp}.linear_attn.conv1d.weight"), vec![c_dim, 1, 4], 0.05, 0.0);
                st_b.add_f32(format!("{lp}.linear_attn.A_log"), vec![2], vec![-1.0, -1.2]);
                st_b.add_f32(format!("{lp}.linear_attn.dt_bias"), vec![2], vec![-2.0, -2.0]);
                st_b.add_bf16(format!("{lp}.linear_attn.norm.weight"), vec![128], 0.02, 1.0);
                st_b.add_bf16(format!("{lp}.linear_attn.out_proj.weight"), vec![d, val_dim], 0.05, 0.0);
            } else {
                st_b.add_bf16(format!("{lp}.self_attn.q_proj.weight"), vec![2 * 512, d], 0.05, 0.0);
                st_b.add_bf16(format!("{lp}.self_attn.k_proj.weight"), vec![2 * 256, d], 0.05, 0.0);
                st_b.add_bf16(format!("{lp}.self_attn.v_proj.weight"), vec![2 * 256, d], 0.05, 0.0);
                st_b.add_bf16(format!("{lp}.self_attn.o_proj.weight"), vec![d, 2 * 256], 0.05, 0.0);
                st_b.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![256], 0.02, 0.0);
                st_b.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![256], 0.02, 0.0);
            }
            st_b.add_bf16(format!("{lp}.mlp.gate_proj.weight"), vec![inter, d], 0.05, 0.0);
            st_b.add_bf16(format!("{lp}.mlp.up_proj.weight"), vec![inter, d], 0.05, 0.0);
            st_b.add_bf16(format!("{lp}.mlp.down_proj.weight"), vec![d, inter], 0.05, 0.0);
        }
        st_b.add_bf16(format!("{pfx}norm.weight"), vec![d], 0.02, 0.0);
        st_b.add_bf16("lm_head.weight".to_owned(), vec![vocab, d], 0.08, 0.0);
        st_b.write_to(&ckpt_dir.join("model.safetensors"));

        // Multi-projection LoRA across ALL 9 standard attention + GDN modules (rank=16, alpha=32).
        let lora_cfg = r#"{
            "peft_type": "LORA",
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj","k_proj","v_proj","o_proj","in_proj_qkv","in_proj_z","in_proj_a","in_proj_b","out_proj"],
            "fan_in_fan_out": false
        }"#;
        let mut lst = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0x3333_104a_beefu64,
        };
        for l in 0..4 {
            let specs: Vec<(&str, usize, usize)> = if l % 2 == 0 {
                vec![
                    ("linear_attn.in_proj_qkv", d, c_dim),
                    ("linear_attn.in_proj_z", d, val_dim),
                    ("linear_attn.in_proj_a", d, 2),
                    ("linear_attn.in_proj_b", d, 2),
                    ("linear_attn.out_proj", val_dim, d),
                ]
            } else {
                vec![
                    ("self_attn.q_proj", d, 2 * 512),
                    ("self_attn.k_proj", d, 2 * 256),
                    ("self_attn.v_proj", d, 2 * 256),
                    ("self_attn.o_proj", 2 * 256, d),
                ]
            };
            for (sub, in_d, out_d) in specs {
                lst.add_f32_rand(
                    format!("base_model.model.model.layers.{l}.{sub}.lora_A.weight"),
                    vec![16, in_d],
                    0.03,
                    0.0,
                );
                lst.add_f32_rand(
                    format!("base_model.model.model.layers.{l}.{sub}.lora_B.weight"),
                    vec![out_d, 16],
                    0.03,
                    0.0,
                );
            }
        }
        fs::write(ss_op_tree_dir.join("adapter_config.json"), lora_cfg).unwrap();
        lst.write_to(&ss_op_tree_dir.join("adapter_model.safetensors"));
        fs::write(
            ss_op_tree_dir.join("solospec_config.json"),
            r#"{"mask_token_id": 62, "width": 32, "schedule": "one_pass"}"#,
        )
        .unwrap();

        // Build exact `OnePassScorer` `head.safetensors` (`R=256, hid=256, MH=32`).
        let mut hst = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0x09e9_a551_0001u64,
        };
        hst.add_f32_rand("Wh.weight".to_owned(), vec![256, d], 0.05, 0.0);
        hst.add_f32_rand("Wm.weight".to_owned(), vec![32, d], 0.05, 0.0);
        hst.add_f32_rand("Wu.weight".to_owned(), vec![256, d], 0.05, 0.0);
        hst.add_f32_rand("Wv.weight".to_owned(), vec![256, d], 0.05, 0.0);
        hst.add_f32_rand("w_tok.weight".to_owned(), vec![1, d], 0.05, 0.0);
        hst.add_f32_rand("M".to_owned(), vec![256, 256], 0.04, 0.0);
        hst.add_f32_rand("ln_h.weight".to_owned(), vec![256], 0.05, 1.0);
        hst.add_f32_rand("ln_h.bias".to_owned(), vec![256], 0.05, 0.0);
        hst.add_f32_rand("ln_u.weight".to_owned(), vec![256], 0.05, 1.0);
        hst.add_f32_rand("ln_u.bias".to_owned(), vec![256], 0.05, 0.0);
        hst.add_f32_rand("mlp1.weight".to_owned(), vec![256, LITETREE_IN_DIM], 0.04, 0.0);
        hst.add_f32_rand("mlp1.bias".to_owned(), vec![256], 0.04, 0.0);
        hst.add_f32_rand("mlp2.weight".to_owned(), vec![LITETREE_NO, 256], 0.04, 0.0);
        hst.add_f32_rand("mlp2.bias".to_owned(), vec![LITETREE_NO], 0.04, 0.0);
        hst.add_f32_rand("cross.weight".to_owned(), vec![1, 2 * LITETREE_NS], 0.04, 0.0);
        hst.add_f32_rand("g".to_owned(), vec![LITETREE_D, 256], 0.05, 0.1);
        hst.add_f32_rand("gh".to_owned(), vec![LITETREE_D, 256], 0.05, 0.0);
        hst.add_f32_rand("log_a".to_owned(), vec![LITETREE_D], 0.05, 0.0);
        hst.add_f32_rand("T".to_owned(), vec![LITETREE_D, LITETREE_NS, LITETREE_K], 0.04, 0.0);
        hst.add_f32_rand("eq".to_owned(), vec![LITETREE_D], 0.05, 0.0);
        hst.add_f32_rand("bn".to_owned(), vec![LITETREE_D], 0.05, 0.0);
        hst.write_to(&ss_op_tree_dir.join("head.safetensors"));

        // Second adapter: One-Pass Chain (`width=16`, 32 packed rows, no LiteTree head).
        fs::write(ss_op_chain16_dir.join("adapter_config.json"), lora_cfg).unwrap();
        fs::copy(
            ss_op_tree_dir.join("adapter_model.safetensors"),
            ss_op_chain16_dir.join("adapter_model.safetensors"),
        )
        .unwrap();
        fs::write(
            ss_op_chain16_dir.join("solospec_config.json"),
            r#"{"mask_token_id": 62, "width": 16, "schedule": "one_pass"}"#,
        )
        .unwrap();

        let ctx = CudaContext::new(0).expect("CUDA device 0 required");

        // === (A) Tiered WHT-Q4 KV + One-Pass 64-row Tree + Sparse Cold Draft Attention ===
        let tiered_cfg = TieredKvConfig {
            cold_fmt: m3tis_cuda::tiered_kv::ColdKvFormat::WhtQ4,
            n_sink: 4,
            hot_window: 64,
            flush_block: 64,
            hot_dtype: m3tis_cuda::tiered_kv::KvHotDtype::Bf16,
        };
        let opts_tree = LoadOptions {
            max_ctx: 1024,
            max_chunk_rows: 64,
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            tiered_kv: tiered_cfg,
            solospec_dir: Some(ss_op_tree_dir.clone()),
            ..Default::default()
        };
        let (mut model, mut st) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &opts_tree).unwrap();
        assert_eq!(model.solospec.as_ref().unwrap().applied_modules, 18);
        assert!(model.solospec.as_ref().unwrap().checkpoint_onepass);
        assert!(model.solospec.as_ref().unwrap().litetree.as_ref().unwrap().is_onepass());
        // Lower `sparse_k = 2` (128 cold keys) so a 512-tok prompt (`cold_len = 384 > 128`) triggers sparse cold draft!
        if let Some(ref mut p3) = st.solospec_p3 {
            p3.sparse_k = 2;
            p3.reset_sparse(&model.compute_stream).unwrap();
        }
        model.compute_stream.synchronize().unwrap();

        let prompt512: Vec<i32> = (0..512).map(|i| ((i * 7 + 3) % (vocab - 2)) as i32).collect();
        let ar_g = model
            .generate_stream(&mut st, &prompt512, &[], 40, 0, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        let ar_pos = st.pos;
        let ar_live = st.live_tokens.clone();

        st.reset(&model.compute_stream).unwrap();
        let op_g = model
            .generate_stream(&mut st, &prompt512, &[], 40, 31, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert!(op_g.spec_stats.rounds >= 2, "expected multi-round One-Pass Tree decoding");
        assert_eq!(
            op_g.generated_tokens, ar_g.generated_tokens,
            "One-Pass 64-row Tree + Sparse Cold Draft greedy tokens must match AR bit-for-bit"
        );
        assert_eq!(st.pos, ar_pos);
        assert_eq!(st.live_tokens, ar_live);
        assert!(
            st.decode_graphs.keys().any(|k| matches!(
                k.solospec_mode,
                SoloSpecPassMode::OnePassPacked { v_rows: 32, tree_verify: true, record_tile_max: true, use_sparse_draft: true }
            )),
            "expected CUDA graph capture for One-Pass 64-row Tree with BOTH record_tile_max AND sparse cold draft active"
        );

        // Direct verify-row isolation proof: rows `0..32` of `OnePassPacked (m=64)` (with multi-proj
        // LoRA ON for rows `33..64`, `P'` at row `32`, and sparse cold draft ON for rows `32..64`)
        // must match `TwoPassVerify (m=32)` (LoRA OFF, dense cold verify) to within BF16 GEMM rounding
        // (and 0-ULP on attention!) — proving ZERO leakage from draft LoRA, `P'`, `D`, or sparse tiles!
        st.reset(&model.compute_stream).unwrap();
        let _ = model.prefill_cached(&mut st, &prompt512, &[]).unwrap();
        let test_pos0 = st.pos;
        let test_toks: Vec<i32> = (0..32).map(|i| ((i * 3 + 1) % (vocab - 2)) as i32).collect();
        let mut test_parents = [-1i32; LITETREE_BUDGET];
        let mut test_depths = [0i32; LITETREE_BUDGET];
        let mut test_anc = [0u32; LITETREE_BUDGET];
        for i in 0..32 {
            test_parents[i] = if i == 0 { -1 } else { (i - 1) as i32 };
            test_depths[i] = i as i32;
            test_anc[i] = if i == 31 { u32::MAX } else { (1u32 << (i + 1)) - 1 };
        }
        {
            let ws = st.litetree.as_ref().unwrap();
            unsafe {
                model.compute_stream.htod_async(ws.d_tree_parents.ptr(), test_parents.as_ptr() as *const u8, 32 * 4).unwrap();
                model.compute_stream.htod_async(ws.d_tree_depths.ptr(), test_depths.as_ptr() as *const u8, 32 * 4).unwrap();
                model.compute_stream.htod_async(ws.d_tree_anc_mask.ptr(), test_anc.as_ptr() as *const u8, 32 * 4).unwrap();
            }
        }
        model.forward_chunk_solospec_verify(&mut st, &test_toks, test_pos0, false, true, true, ForwardOpts::default()).unwrap();
        let mut tp_logits = vec![0.0f32; 32 * vocab];
        unsafe {
            model.compute_stream.dtoh_async(tp_logits.as_mut_ptr() as *mut u8, st.d_logits.ptr(), 32 * vocab * 4).unwrap();
        }
        model.compute_stream.synchronize().unwrap();

        let mut p_depths = [0i32; 64];
        let mut p_mask = [0u64; 64];
        let v_bits = (1u64 << 32) - 1;
        let d_bits = ((1u64 << 31) - 1) << 33;
        for i in 0..32 {
            p_depths[i] = test_depths[i];
            p_mask[i] = test_anc[i] as u64;
        }
        p_depths[32] = 0;
        p_mask[32] = 1u64 << 32;
        for j in 0..31 {
            p_depths[33 + j] = (j + 1) as i32;
            p_mask[33 + j] = v_bits | d_bits;
        }
        {
            let p3 = st.solospec_p3.as_ref().unwrap();
            unsafe {
                model.compute_stream.htod_async(p3.d_packed_depths.ptr(), p_depths.as_ptr() as *const u8, 64 * 4).unwrap();
                model.compute_stream.htod_async(p3.d_packed_mask64.ptr(), p_mask.as_ptr() as *const u8, 64 * 8).unwrap();
            }
            let emb_dst = &mut st.h_embed.as_f32_mut()[..64 * d];
            model.embed.gather_f32(&test_toks, &mut emb_dst[..32 * d]);
            emb_dst.copy_within(0..d, 32 * d);
            let dummy_d: Vec<i32> = (0..31).map(|i| ((i * 5 + 9) % (vocab - 2)) as i32).collect();
            model.embed.gather_f32(&dummy_d, &mut emb_dst[33 * d..64 * d]);
        }
        model.forward_chunk_solospec_onepass(&mut st, 32, test_pos0, false, true, true, true, ForwardOpts::default()).unwrap();
        let mut op_logits = vec![0.0f32; 32 * vocab];
        unsafe {
            model.compute_stream.dtoh_async(op_logits.as_mut_ptr() as *mut u8, st.d_logits.ptr(), 32 * vocab * 4).unwrap();
        }
        model.compute_stream.synchronize().unwrap();
        // 1. Strict 0-ULP isolation proof inside OnePassPacked (m=64): changing all 31 draft
        //    tokens (`D1` -> `D2`), toggling sparse cold draft attention ON vs OFF, and toggling
        //    all 18 multi-projection LoRA adapters ON vs OFF must produce EXACT `0.0` diff across
        //    all `32 * vocab` verify-row logits!
        model.forward_chunk_solospec_onepass(&mut st, 32, test_pos0, false, true, true, false, ForwardOpts::default()).unwrap();
        let mut op_nosparse = vec![0.0f32; 32 * vocab];
        unsafe {
            model.compute_stream.dtoh_async(op_nosparse.as_mut_ptr() as *mut u8, st.d_logits.ptr(), 32 * vocab * 4).unwrap();
        }
        model.compute_stream.synchronize().unwrap();
        let diff_sp_vs_ns = op_logits.iter().zip(op_nosparse.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(diff_sp_vs_ns, 0.0, "sparse cold draft leaked into verify rows 0..32: {diff_sp_vs_ns:.3e}");

        let saved_ss = model.solospec.take();
        st.decode_graphs.clear();
        model.forward_chunk_solospec_onepass(&mut st, 32, test_pos0, false, true, true, false, ForwardOpts::default()).unwrap();
        let mut op_nolora = vec![0.0f32; 32 * vocab];
        unsafe {
            model.compute_stream.dtoh_async(op_nolora.as_mut_ptr() as *mut u8, st.d_logits.ptr(), 32 * vocab * 4).unwrap();
        }
        model.compute_stream.synchronize().unwrap();
        model.solospec = saved_ss;
        st.decode_graphs.clear();
        let diff_lora_vs_nl = op_nosparse.iter().zip(op_nolora.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(diff_lora_vs_nl, 0.0, "multi-projection LoRA leaked into verify rows 0..32: {diff_lora_vs_nl:.3e}");

        {
            let emb_dst = &mut st.h_embed.as_f32_mut()[..64 * d];
            model.embed.gather_f32(&test_toks, &mut emb_dst[..32 * d]);
            emb_dst.copy_within(0..d, 32 * d);
            let dummy_d2: Vec<i32> = (0..31).map(|i| ((i * 13 + 29) % (vocab - 2)) as i32).collect();
            model.embed.gather_f32(&dummy_d2, &mut emb_dst[33 * d..64 * d]);
        }
        model.forward_chunk_solospec_onepass(&mut st, 32, test_pos0, false, true, true, true, ForwardOpts::default()).unwrap();
        let mut op_diff_draft = vec![0.0f32; 32 * vocab];
        unsafe {
            model.compute_stream.dtoh_async(op_diff_draft.as_mut_ptr() as *mut u8, st.d_logits.ptr(), 32 * vocab * 4).unwrap();
        }
        model.compute_stream.synchronize().unwrap();
        let diff_draft_toks = op_logits.iter().zip(op_diff_draft.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(diff_draft_toks, 0.0, "draft canvas tokens leaked into verify rows 0..32: {diff_draft_toks:.3e}");

        // 2. Cross-schedule parity (`OnePassPacked m=64` vs `TwoPassVerify m=32`): with consistent
        //    `tc16` dispatch across `m=32` and `m=64`, verify rows `0..32` must match BIT-EXACTLY!
        let max_v_diff = tp_logits
            .iter()
            .zip(op_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_v_diff < 1e-5,
            "OnePassPacked verify rows 0..32 diverged from TwoPassVerify: max_abs_diff={max_v_diff:.3e}"
        );
        for r in 0..32 {
            let tp_arg = tp_logits[r * vocab..(r + 1) * vocab]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let op_arg = op_logits[r * vocab..(r + 1) * vocab]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(op_arg, tp_arg, "verify row {r} argmax mismatch between OnePass and TwoPass");
        }

        // DICE stochastic (`T=0.8, top_p=0.95`): One-Pass 64-row Tree vs Two-Pass 32-row Tree
        // (both use 16-row TC cold attention, whereas `m=1` AR uses FP32 scalar cold attend).
        st.reset(&model.compute_stream).unwrap();
        let tp_d = {
            // Temporarily toggle `checkpoint_onepass` off on the loaded adapter to compare Two-Pass vs One-Pass DICE.
            model.solospec.as_mut().unwrap().checkpoint_onepass = false;
            let r = model
                .generate_stream(&mut st, &prompt512, &[], 32, 31, 0.0, 0.8, 0.95, 7777, ForwardOpts::default(), &mut |_| true)
                .unwrap();
            model.solospec.as_mut().unwrap().checkpoint_onepass = true;
            r
        };
        st.reset(&model.compute_stream).unwrap();
        let op_d = model
            .generate_stream(&mut st, &prompt512, &[], 32, 31, 0.0, 0.8, 0.95, 7777, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert_eq!(
            op_d.generated_tokens, tp_d.generated_tokens,
            "One-Pass 64-row Tree + Sparse Cold Draft DICE tokens must match Two-Pass 32-row Tree bit-for-bit"
        );
        drop((model, st));

        // === (B) Uniform BF16 KV (2304-tok prompt > 64+2048+128) + One-Pass 32-row Chain (`W=16`) ===
        let opts_chain16 = LoadOptions {
            max_ctx: 2600,
            max_chunk_rows: 128,
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            tiered_kv: TieredKvConfig::bf16(),
            solospec_dir: Some(ss_op_chain16_dir.clone()),
            ..Default::default()
        };
        let (mut m16, mut st16) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &opts_chain16).unwrap();
        if let Some(ref mut p3) = st16.solospec_p3 {
            p3.sparse_k = 2;
            p3.reset_sparse(&m16.compute_stream).unwrap();
        }
        m16.compute_stream.synchronize().unwrap();

        let prompt_bf16: Vec<i32> = (0..2304).map(|i| ((i * 11 + 5) % (vocab - 2)) as i32).collect();
        let ar16_g = m16
            .generate_stream(&mut st16, &prompt_bf16, &[], 36, 0, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        st16.reset(&m16.compute_stream).unwrap();
        let op16_g = m16
            .generate_stream(&mut st16, &prompt_bf16, &[], 36, 15, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert!(op16_g.spec_stats.rounds >= 2);
        assert_eq!(
            op16_g.generated_tokens, ar16_g.generated_tokens,
            "One-Pass 32-row Chain (W=16) + Uniform BF16 Sparse Draft greedy must match AR bit-for-bit"
        );
        assert!(
            st16.decode_graphs.keys().any(|k| matches!(
                k.solospec_mode,
                SoloSpecPassMode::OnePassPacked { v_rows: 16, tree_verify: false, record_tile_max: true, use_sparse_draft: true }
            )),
            "expected CUDA graph capture for One-Pass 32-row Chain with Uniform BF16 sparse draft active"
        );

        // Shared-seed DICE stochastic parity in One-Pass 32-row Chain!
        st16.reset(&m16.compute_stream).unwrap();
        let ar16_d = m16
            .generate_stream(&mut st16, &prompt_bf16, &[], 28, 0, 0.0, 0.8, 0.95, 9999, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        st16.reset(&m16.compute_stream).unwrap();
        let op16_d = m16
            .generate_stream(&mut st16, &prompt_bf16, &[], 28, 15, 0.0, 0.8, 0.95, 9999, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert_eq!(
            op16_d.generated_tokens, ar16_d.generated_tokens,
            "One-Pass 32-row Chain DICE shared-seed tokens must match AR bit-for-bit"
        );

        // R1-1 / R2-3 regression check: actually load with `ColdKvFormat::KVarN2Nested`, verify
        // `Qwen35MoeModel::load` derives `allow_sparse_cold == false`, confirm both `can_record_tile_max`
        // and `can_use_sparse_draft` stay `false` even when `sparse_tiles_valid` & `sparse_tiles_was_cold`
        // are forced true, and verify graphed `m = 32` verify does not capture `record_tile_max = true`.
        let kvar_cfg = TieredKvConfig {
            cold_fmt: ColdKvFormat::KVarN2Nested,
            n_sink: 4,
            hot_window: 64,
            flush_block: 64,
            hot_dtype: m3tis_cuda::tiered_kv::KvHotDtype::Bf16,
        };
        let opts_kvar = LoadOptions {
            max_ctx: 1024,
            max_chunk_rows: 64,
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            tiered_kv: kvar_cfg,
            solospec_dir: Some(ss_op_tree_dir.clone()),
            ..Default::default()
        };
        let (mut mk, mut stk) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, Path::new(""), &opts_kvar).unwrap();
        {
            let p3 = stk.solospec_p3.as_mut().unwrap();
            assert!(!p3.allow_sparse_cold, "KVarN2Nested load must derive allow_sparse_cold = false");
            p3.sparse_k = 2;
            p3.sparse_tiles_valid = true;
            p3.sparse_tiles_was_cold = true;
            assert!(!p3.can_record_tile_max(384, 32, 512));
            assert!(!p3.can_use_sparse_draft(384, 512));
            p3.reset_sparse(&mk.compute_stream).unwrap();
        }
        let kvar_ss = mk
            .generate_stream(&mut stk, &prompt512, &[], 12, 31, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert!(kvar_ss.spec_stats.rounds >= 1);
        assert!(
            !stk.decode_graphs.is_empty(),
            "KVarN2Nested SoloSpec test must exercise CUDA graph capture"
        );
        assert!(
            !stk.decode_graphs.keys().any(|k| k.solospec_mode.record_tile_max() || k.solospec_mode.use_sparse_draft()),
            "KVarN2Nested SoloSpec must never capture record_tile_max or use_sparse_draft graphs"
        );
        drop((mk, stk));

        let _ = fs::remove_dir_all(&base);
    }

    struct StBuilder {
        headers: Vec<(String, String, Vec<usize>, usize, usize)>,
        data: Vec<u8>,
        rng: u64,
    }
    impl StBuilder {
        fn next_f32(&mut self) -> f32 {
            self.rng = self
                .rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((self.rng >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        }
        fn add_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
            let n: usize = shape.iter().product();
            let start = self.data.len();
            for _ in 0..n {
                let v = bias + self.next_f32() * scale;
                self.data.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            let end = self.data.len();
            self.headers.push((name, "BF16".to_owned(), shape, start, end));
        }
        fn add_f16_const(&mut self, name: String, shape: Vec<usize>, bits: u16) {
            let n: usize = shape.iter().product();
            let start = self.data.len();
            let b = bits.to_le_bytes();
            for _ in 0..n {
                self.data.extend_from_slice(&b);
            }
            let end = self.data.len();
            self.headers.push((name, "F16".to_owned(), shape, start, end));
        }
        /// `bits` in the first `own` of `len` entries, zeros after them.
        fn add_f16_head(&mut self, name: String, len: usize, own: usize, bits: u16) {
            self.add_f16_const(name, vec![len], bits);
            let zeros = self.data.len() - (len - own) * 2;
            self.data[zeros..].fill(0);
        }
        fn add_f32(&mut self, name: String, shape: Vec<usize>, vals: Vec<f32>) {
            let n: usize = shape.iter().product();
            assert_eq!(n, vals.len());
            let start = self.data.len();
            for v in vals {
                self.data.extend_from_slice(&v.to_le_bytes());
            }
            let end = self.data.len();
            self.headers.push((name, "F32".to_owned(), shape, start, end));
        }
        fn add_f32_rand(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n).map(|_| bias + self.next_f32() * scale).collect();
            self.add_f32(name, shape, vals);
        }
        /// Random native EXL3 tensors of an `[n, k]` projection at `k2` half-bits. Its entries have
        /// a standard deviation near 0.03, like the uniform BF16 weights of [`SynthMoe`].
        fn add_exl3(&mut self, base: &str, n: usize, k: usize, k2: usize, mul1: bool) {
            let mut add = |name: &str, dtype: &str, shape: Vec<usize>, pick: &dyn Fn(u16) -> u16| {
                let start = self.data.len();
                for _ in 0..shape.iter().product::<usize>() {
                    self.next_f32();
                    self.data.extend_from_slice(&pick((self.rng >> 40) as u16).to_le_bytes());
                }
                self.headers.push((format!("{base}.{name}"), dtype.to_owned(), shape, start, self.data.len()));
            };
            add("trellis", "I16", vec![k / 16, n / 16, 8 * k2], &|bits| bits);
            add("suh", "F16", vec![k], &|bits| 0x3800 | (bits & 0x8000)); // 0.5, either sign
            add("svh", "F16", vec![n], &|bits| 0x2c00 | (bits & 0x8000)); // 0.0625
            if mul1 {
                add("mul1", "F16", vec![1], &|_| 0x3c00);
            }
        }
        fn write_to(&self, path: &Path) {
            let mut hdr = String::from("{");
            for (i, (name, dtype, shape, s, e)) in self.headers.iter().enumerate() {
                if i > 0 {
                    hdr.push(',');
                }
                let sh: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
                hdr.push_str(&format!(
                    "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{s},{e}]}}",
                    sh.join(",")
                ));
            }
            hdr.push('}');
            let hbytes = hdr.as_bytes();
            let mut out = Vec::with_capacity(8 + hbytes.len() + self.data.len());
            out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
            out.extend_from_slice(hbytes);
            out.extend_from_slice(&self.data);
            fs::write(path, out).unwrap();
        }
    }

    /// Four random MoE layers with a 256-wide shared expert. Everything but the routed experts is
    /// tiny, so a test can load the model in several memory splits.
    struct SynthMoe {
        d: usize,
        inter: usize,
        experts: usize,
        top_k: usize,
        mul1: bool,
    }

    impl SynthMoe {
        const LAYERS: usize = 4;
        const VOCAB: usize = 64;
        const C_DIM: usize = 768;
        const VAL_DIM: usize = 256;

        fn write_ckpt(&self, dir: &Path) {
            self.write_ckpt_dense(dir, None);
        }

        /// Every projection of the four layers as `(module, n, k)`.
        fn projections(&self) -> Vec<(String, usize, usize)> {
            let (d, sh_inter) = (self.d, 256);
            let mut out = Vec::new();
            for l in 0..Self::LAYERS {
                let attn: &[(&str, usize, usize)] = if l % 2 == 0 {
                    &[
                        ("linear_attn.in_proj_qkv", Self::C_DIM, d),
                        ("linear_attn.in_proj_z", Self::VAL_DIM, d),
                        ("linear_attn.out_proj", d, Self::VAL_DIM),
                    ]
                } else {
                    &[
                        ("self_attn.q_proj", 2 * 512, d),
                        ("self_attn.k_proj", 2 * 256, d),
                        ("self_attn.v_proj", 2 * 256, d),
                        ("self_attn.o_proj", d, 2 * 256),
                    ]
                };
                let shared = [
                    ("mlp.shared_expert.gate_proj", sh_inter, d),
                    ("mlp.shared_expert.up_proj", sh_inter, d),
                    ("mlp.shared_expert.down_proj", d, sh_inter),
                ];
                out.extend(attn.iter().chain(&shared).map(|&(m, n, k)| (format!("model.layers.{l}.{m}"), n, k)));
            }
            out
        }

        /// `exl3_k2` stores the projections as native EXL3 at that many half-bits instead of BF16.
        /// The head and the routers stay BF16.
        fn write_ckpt_dense(&self, dir: &Path, exl3_k2: Option<usize>) {
            self.write_ckpt_carved(dir, exl3_k2, |_| self.inter, false);
        }

        /// Expert `key` keeps `inter_of(key)` columns, with scales just as long and no tensors at all when
        /// that is 0. `padded` stores the same expert at full width, its other columns scaled by zero.
        fn write_ckpt_carved(&self, dir: &Path, exl3_k2: Option<usize>, inter_of: impl Fn(usize) -> usize, padded: bool) {
            let add_proj = |st_b: &mut StBuilder, base: String, n: usize, k: usize| match exl3_k2 {
                Some(k2) => st_b.add_exl3(&base, n, k, k2, self.mul1),
                None => st_b.add_bf16(format!("{base}.weight"), vec![n, k], 0.05, 0.0),
            };
            let (n_layers, vocab, c_dim, val_dim, sh_inter) =
                (Self::LAYERS, Self::VOCAB, Self::C_DIM, Self::VAL_DIM, 256usize);
            let Self { d, inter, experts: num_experts, top_k, .. } = *self;
            let cfg_json = format!(
                r#"{{
                    "model_type": "qwen3_5_moe",
                    "text_config": {{
                        "model_type": "qwen3_5_moe_text",
                        "hidden_size": {d},
                        "moe_intermediate_size": {inter},
                        "shared_expert_intermediate_size": {sh_inter},
                        "num_experts": {num_experts},
                        "num_experts_per_tok": {top_k},
                        "num_hidden_layers": {n_layers},
                        "num_attention_heads": 2,
                        "num_key_value_heads": 2,
                        "head_dim": 256,
                        "linear_num_key_heads": 2,
                        "linear_num_value_heads": 2,
                        "linear_key_head_dim": 128,
                        "linear_value_head_dim": 128,
                        "linear_conv_kernel_dim": 4,
                        "rms_norm_eps": 1e-6,
                        "vocab_size": {vocab},
                        "rope_parameters": {{
                            "rope_theta": 1000000.0,
                            "partial_rotary_factor": 0.25,
                            "mrope_section": [11, 11, 10]
                        }},
                        "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
                        "eos_token_id": 63
                    }}
                }}"#
            );
            fs::write(dir.join("config.json"), cfg_json).unwrap();
            fs::write(
                dir.join("tokenizer_config.json"),
                r#"{"added_tokens_decoder":{"62":{"content":"<|fim_pad|>"}}}"#,
            )
            .unwrap();

            let pfx = "model.";
            let mut st_b = StBuilder {
                headers: Vec::new(),
                data: Vec::new(),
                rng: 0x0e0e_5010_0001u64,
            };
            st_b.add_bf16(format!("{pfx}embed_tokens.weight"), vec![vocab, d], 0.15, 0.0);
            for l in 0..n_layers {
                let lp = format!("{pfx}layers.{l}");
                st_b.add_bf16(format!("{lp}.input_layernorm.weight"), vec![d], 0.02, 0.0);
                st_b.add_bf16(format!("{lp}.post_attention_layernorm.weight"), vec![d], 0.02, 0.0);
                if l % 2 == 0 {
                    add_proj(&mut st_b, format!("{lp}.linear_attn.in_proj_qkv"), c_dim, d);
                    add_proj(&mut st_b, format!("{lp}.linear_attn.in_proj_z"), val_dim, d);
                    st_b.add_bf16(format!("{lp}.linear_attn.in_proj_a.weight"), vec![2, d], 0.05, 0.0);
                    st_b.add_bf16(format!("{lp}.linear_attn.in_proj_b.weight"), vec![2, d], 0.05, 0.0);
                    st_b.add_bf16(format!("{lp}.linear_attn.conv1d.weight"), vec![c_dim, 1, 4], 0.05, 0.0);
                    st_b.add_f32(format!("{lp}.linear_attn.A_log"), vec![2], vec![-1.0, -1.2]);
                    st_b.add_f32(format!("{lp}.linear_attn.dt_bias"), vec![2], vec![-2.0, -2.0]);
                    st_b.add_bf16(format!("{lp}.linear_attn.norm.weight"), vec![128], 0.02, 1.0);
                    add_proj(&mut st_b, format!("{lp}.linear_attn.out_proj"), d, val_dim);
                } else {
                    add_proj(&mut st_b, format!("{lp}.self_attn.q_proj"), 2 * 512, d);
                    add_proj(&mut st_b, format!("{lp}.self_attn.k_proj"), 2 * 256, d);
                    add_proj(&mut st_b, format!("{lp}.self_attn.v_proj"), 2 * 256, d);
                    add_proj(&mut st_b, format!("{lp}.self_attn.o_proj"), d, 2 * 256);
                    st_b.add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![256], 0.02, 0.0);
                    st_b.add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![256], 0.02, 0.0);
                }
                st_b.add_bf16(format!("{lp}.mlp.gate.weight"), vec![num_experts, d], 0.25, 0.0);
                st_b.add_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, d], 0.05, 0.0);
                add_proj(&mut st_b, format!("{lp}.mlp.shared_expert.gate_proj"), sh_inter, d);
                add_proj(&mut st_b, format!("{lp}.mlp.shared_expert.up_proj"), sh_inter, d);
                add_proj(&mut st_b, format!("{lp}.mlp.shared_expert.down_proj"), d, sh_inter);
                for e in 0..num_experts {
                    let ep = format!("{lp}.mlp.experts.{e}");
                    let own = inter_of(l * num_experts + e);
                    if own == 0 && !padded {
                        continue;
                    }
                    if self.mul1 {
                        st_b.add_f16_const(format!("{ep}.gate_proj.mul1"), vec![1], 0x3c00);
                    }
                    let cols = if padded { inter } else { own };
                    st_b.add_f16_const(format!("{ep}.gate_proj.suh"), vec![d], 0x3800); // 0.5
                    st_b.add_f16_const(format!("{ep}.up_proj.suh"), vec![d], 0x3800);
                    st_b.add_f16_head(format!("{ep}.gate_proj.svh"), cols, own, 0x2c00); // 0.0625
                    st_b.add_f16_head(format!("{ep}.up_proj.svh"), cols, own, 0x2c00);
                    st_b.add_f16_head(format!("{ep}.down_proj.suh"), cols, own, 0x3800);
                    st_b.add_f16_const(format!("{ep}.down_proj.svh"), vec![d], 0x2c00);
                }
            }
            st_b.add_bf16(format!("{pfx}norm.weight"), vec![d], 0.02, 0.0);
            st_b.add_bf16("lm_head.weight".to_owned(), vec![vocab, d], 0.08, 0.0);
            st_b.write_to(&dir.join("model.safetensors"));
        }

        /// `width_of(key)` is the bit width of all three matrices of an expert.
        fn write_pack(&self, path: &Path, width_of: impl Fn(usize) -> u8) {
            self.write_pack_carved(path, width_of, |_| self.inter);
        }

        /// `write_pack` with only the tiles of the first `inter_of(key)` columns of each expert, which is
        /// pruned when that is 0.
        fn write_pack_carved(&self, path: &Path, width_of: impl Fn(usize) -> u8, inter_of: impl Fn(usize) -> usize) {
            let mut pseed = 0x55aa_1234_9876_fedcu64;
            let trellises: Vec<[Vec<u8>; 3]> = (0..Self::LAYERS * self.experts)
                .map(|key| {
                    std::array::from_fn(|c| {
                        // A 16x16 tile takes 32 bytes per bit of width.
                        let n_u32 = (self.d / 16) * (self.inter / 16) * (8 * width_of(key) as usize);
                        let mut buf = Vec::with_capacity(n_u32 * 4);
                        for _ in 0..n_u32 {
                            pseed ^= pseed << 13;
                            pseed ^= pseed >> 7;
                            pseed ^= pseed << 17;
                            buf.extend_from_slice(&(pseed as u32).to_le_bytes());
                        }
                        // Pruned experts stay whole until the copy below drops them.
                        let own = match inter_of(key) {
                            0 => self.inter,
                            own => own,
                        };
                        // Gate and up have a row of `inter / 16` tiles per input tile, down a row per inner tile.
                        let row = buf.len() / if c < 2 { self.d / 16 } else { self.inter / 16 };
                        if c < 2 {
                            buf.chunks_exact(row).flat_map(|r| &r[..row / self.inter * own]).copied().collect()
                        } else {
                            buf.truncate(row * (own / 16));
                            buf
                        }
                    })
                })
                .collect();
            let payloads: Vec<_> = trellises
                .iter()
                .enumerate()
                .map(|(k, comps)| (k as u32, comps.each_ref().map(|c| (c.as_slice(), width_of(k)))))
                .collect();
            let live: Vec<bool> = (0..payloads.len()).map(|key| inter_of(key) > 0).collect();
            if live.contains(&false) {
                let whole = path.with_extension("whole");
                PackCatalog::write_v2(&whole, Self::LAYERS, self.experts, &payloads).unwrap();
                PackCatalog::write_pruned_copy(&whole, path, &live, None).unwrap();
                fs::remove_file(whole).unwrap();
            } else {
                PackCatalog::write_v2(path, Self::LAYERS, self.experts, &payloads).unwrap();
            }
        }
    }

    #[test]
    fn gpu_qwen35_solospec_phase3_moe_block_shared_vram_only_parity() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);

        let base = std::env::temp_dir().join(format!(
            "m3tis_qwen35_solospec_moe_p3_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let ckpt_dir = base.join("ckpt");
        let ss_dir = base.join("solospec");
        let pack_path = base.join("experts.m3tis");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&ckpt_dir).unwrap();
        fs::create_dir_all(&ss_dir).unwrap();

        let synth = SynthMoe { d: 256, inter: 256, experts: 48, top_k: 4, mul1: false };
        let (n_layers, d, vocab, c_dim, val_dim) =
            (SynthMoe::LAYERS, synth.d, SynthMoe::VOCAB, SynthMoe::C_DIM, SynthMoe::VAL_DIM);
        synth.write_ckpt(&ckpt_dir);
        // `4 * 48 = 192` experts; 256x256 @ 2b = 16 KiB/proj = 48 KiB/expert = 9.0 MiB total.
        synth.write_pack(&pack_path, |_| 2);

        // Write multi-projection SoloSpec LoRA (`width=16`, two-pass MoE).
        let lora_cfg = r#"{
            "peft_type": "LORA",
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj","o_proj","in_proj_qkv","out_proj"],
            "fan_in_fan_out": false
        }"#;
        fs::write(ss_dir.join("adapter_config.json"), lora_cfg).unwrap();
        fs::write(
            ss_dir.join("solospec_config.json"),
            r#"{"mask_token_id": 62, "width": 16}"#,
        )
        .unwrap();
        let mut lst = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0x0e0e_104a_0002u64,
        };
        for l in 0..n_layers {
            let specs: Vec<(&str, usize, usize)> = if l % 2 == 0 {
                vec![
                    ("linear_attn.in_proj_qkv", d, c_dim),
                    ("linear_attn.out_proj", val_dim, d),
                ]
            } else {
                vec![
                    ("self_attn.q_proj", d, 2 * 512),
                    ("self_attn.o_proj", 2 * 256, d),
                ]
            };
            for (sub, in_d, out_d) in specs {
                lst.add_f32_rand(
                    format!("base_model.model.model.layers.{l}.{sub}.lora_A.weight"),
                    vec![16, in_d],
                    0.03,
                    0.0,
                );
                lst.add_f32_rand(
                    format!("base_model.model.model.layers.{l}.{sub}.lora_B.weight"),
                    vec![out_d, 16],
                    0.03,
                    0.0,
                );
            }
        }
        lst.write_to(&ss_dir.join("adapter_model.safetensors"));

        let ctx = CudaContext::new(0).expect("CUDA device 0 required");

        // === (A) 3-Tier Offloaded MoE (`!all_experts_in_vram`): Zero RAM/NVMe misses during draft! ===
        let opts_tiered = LoadOptions {
            max_ctx: 128,
            max_chunk_rows: 32,
            vram_gib: Some(0.002),
            ram_gib: 0.004,
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            solospec_dir: Some(ss_dir.clone()),
            ..Default::default()
        };
        let (mut model, mut st) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, &pack_path, &opts_tiered).unwrap();
        assert!(
            !model.all_experts_in_vram,
            "test must exercise genuine 3-tier offloaded MoE (!all_experts_in_vram)"
        );

        let prompt = [3i32, 7, 11, 19, 23, 29];
        // Prime VRAM cache via prefill, then directly verify ZERO RAM/NVMe misses & ZERO evictions in draft pass!
        let _ = model.prefill_cached(&mut st, &prompt, &[]).unwrap();
        let stats_before = model.moe.as_ref().unwrap().pool.stats;
        {
            let mask_embed = &model.solospec.as_ref().unwrap().mask_embed_f32;
            let ids = [3i32, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62];
            let emb_dst = &mut st.h_embed.as_f32_mut()[..16 * d];
            for (r, &tok) in ids.iter().enumerate() {
                if tok == 62 {
                    emb_dst[r * d..(r + 1) * d].copy_from_slice(mask_embed);
                } else {
                    model.embed.gather_f32(&[tok], &mut emb_dst[r * d..(r + 1) * d]);
                }
            }
        }
        let cur_pos = st.pos;
        model
            .forward_chunk_solospec_draft(&mut st, 16, cur_pos, true, false, ForwardOpts::default())
            .unwrap();
        model.compute_stream.synchronize().unwrap();
        let stats_after = model.moe.as_ref().unwrap().pool.stats;
        assert_eq!(
            stats_after.vram_misses, stats_before.vram_misses,
            "VRAM-only SoloSpec draft pass must incur 0 VRAM misses / evictions"
        );
        assert_eq!(
            stats_after.ram_hits, stats_before.ram_hits,
            "VRAM-only SoloSpec draft pass must incur 0 Tier-2 RAM fetches"
        );
        assert_eq!(
            stats_after.disk_misses, stats_before.disk_misses,
            "VRAM-only SoloSpec draft pass must incur 0 Tier-3 NVMe misses"
        );
        assert!(st.live_is_exact, "lossy draft pass must keep st.live_is_exact == true");

        // Full end-to-end Greedy + DICE parity vs AR on 3-tier offloaded MoE!
        st.reset(&model.compute_stream).unwrap();
        let ar_g = model
            .generate_stream(&mut st, &prompt, &[], 28, 0, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        let ar_pos = st.pos;
        let ar_live = st.live_tokens.clone();

        st.reset(&model.compute_stream).unwrap();
        let ss_g = model
            .generate_stream(&mut st, &prompt, &[], 28, 15, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert!(ss_g.spec_stats.rounds > 0);
        assert_eq!(
            ss_g.generated_tokens, ar_g.generated_tokens,
            "3-tier offloaded MoE SoloSpec VRAM-only draft greedy tokens must match AR bit-for-bit"
        );
        assert_eq!(st.pos, ar_pos);
        assert_eq!(st.live_tokens, ar_live);
        assert!(st.live_is_exact);

        st.reset(&model.compute_stream).unwrap();
        let ar_d = model
            .generate_stream(&mut st, &prompt, &[], 24, 0, 0.0, 0.8, 0.95, 5555, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        st.reset(&model.compute_stream).unwrap();
        let ss_d = model
            .generate_stream(&mut st, &prompt, &[], 24, 15, 0.0, 0.8, 0.95, 5555, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert_eq!(
            ss_d.generated_tokens, ar_d.generated_tokens,
            "3-tier offloaded MoE SoloSpec VRAM-only draft DICE tokens must match AR bit-for-bit"
        );
        drop((model, st));

        // === (B) 100% VRAM-Resident MoE (`all_experts_in_vram == true`): CUDA-Graphed Block-Shared Draft! ===
        let opts_vram = LoadOptions {
            max_ctx: 128,
            max_chunk_rows: 32,
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            solospec_dir: Some(ss_dir.clone()),
            ..Default::default()
        };
        let (mut mv, mut stv) =
            Qwen35MoeModel::load(&ctx, &ckpt_dir, &pack_path, &opts_vram).unwrap();
        assert!(mv.all_experts_in_vram);

        // Verify zero live-state leakage from CUDA-graphed block-shared draft pass!
        let _ = mv.prefill_cached(&mut stv, &prompt, &[]).unwrap();
        let p_chk = stv.pos;
        mv.forward_chunk(&mut stv, &[prompt[0]], p_chk, false, 1, false, false, ForwardOpts::default()).unwrap();
        let mut before_dr = vec![0.0f32; vocab];
        unsafe {
            mv.compute_stream.dtoh_async(before_dr.as_mut_ptr() as *mut u8, stv.d_logits.ptr(), vocab * 4).unwrap();
        }
        mv.compute_stream.synchronize().unwrap();
        {
            let mask_embed = &mv.solospec.as_ref().unwrap().mask_embed_f32;
            let emb_dst = &mut stv.h_embed.as_f32_mut()[..16 * d];
            mv.embed.gather_f32(&[prompt[0]], &mut emb_dst[..d]);
            for r in 1..16 {
                emb_dst[r * d..(r + 1) * d].copy_from_slice(mask_embed);
            }
        }
        mv.forward_chunk_solospec_draft(&mut stv, 16, p_chk, true, false, ForwardOpts::default()).unwrap();
        mv.forward_chunk(&mut stv, &[prompt[0]], p_chk, false, 1, false, false, ForwardOpts::default()).unwrap();
        let mut after_dr = vec![0.0f32; vocab];
        unsafe {
            mv.compute_stream.dtoh_async(after_dr.as_mut_ptr() as *mut u8, stv.d_logits.ptr(), vocab * 4).unwrap();
        }
        mv.compute_stream.synchronize().unwrap();
        let dr_leak = before_dr.iter().zip(after_dr.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(dr_leak, 0.0, "CUDA-graphed block-shared MoE draft leaked into live verifier state: {dr_leak:.3e}");

        stv.reset(&mv.compute_stream).unwrap();
        let arv_g = mv
            .generate_stream(&mut stv, &prompt, &[], 24, 0, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        stv.reset(&mv.compute_stream).unwrap();
        let ssv_g = mv
            .generate_stream(&mut stv, &prompt, &[], 24, 15, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert_eq!(
            ssv_g.generated_tokens, arv_g.generated_tokens,
            "VRAM-resident MoE CUDA-graphed block-shared SoloSpec greedy must match AR bit-for-bit"
        );
        assert!(
            stv.decode_graphs.keys().any(|k| k.solospec_mode.is_two_pass_draft()),
            "expected CUDA graph capture for VRAM-resident MoE block-shared draft pass"
        );
        stv.reset(&mv.compute_stream).unwrap();
        let arv_d = mv
            .generate_stream(&mut stv, &prompt, &[], 24, 0, 0.0, 0.8, 0.95, 6666, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        stv.reset(&mv.compute_stream).unwrap();
        let ssv_d = mv
            .generate_stream(&mut stv, &prompt, &[], 24, 15, 0.0, 0.8, 0.95, 6666, ForwardOpts::default(), &mut |_| true)
            .unwrap();
        assert_eq!(
            ssv_d.generated_tokens, arv_d.generated_tokens,
            "VRAM-resident MoE CUDA-graphed block-shared SoloSpec DICE must match AR bit-for-bit"
        );

        let _ = fs::remove_dir_all(&base);
    }

    /// Where the experts of one routed layer ran.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Split {
        hits: usize,
        promoted: usize,
        streamed: usize,
        cpu: usize,
    }

    impl Split {
        fn misses(&self) -> usize {
            self.promoted + self.streamed + self.cpu
        }
    }

    /// Run the MoE block of layer `l` on `rows` random rows. Returns the bits of the routed output,
    /// the layer's split, and the seconds until the GPU was done.
    fn moe_layer_run(
        model: &mut Qwen35MoeModel,
        st: &mut Qwen35MoeState,
        l: usize,
        rows: usize,
        seed: u64,
    ) -> Result<(Vec<u32>, Split, f64), Box<dyn Error>> {
        let (d, experts) = (model.cfg.hidden_size, model.cfg.num_experts);
        let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let x: Vec<u16> = (0..rows * d)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                f32_to_bf16(((rng >> 40) as f32) / ((1u32 << 23) as f32) - 1.0)
            })
            .collect();
        unsafe {
            model.compute_stream.htod_async(st.normed.ptr(), x.as_ptr().cast(), x.len() * 2)?;
        }
        model.compute_stream.synchronize()?;
        let resident = |m: &Qwen35MoeModel| -> Vec<bool> {
            let cache = &m.moe.as_ref().unwrap().pool.vram_cache;
            (0..experts).map(|e| cache.peek(l * experts + e).is_some()).collect()
        };
        let (before, stats) = (resident(model), model.moe.as_ref().unwrap().pool.stats);
        let start = Instant::now();
        model.run_layer_moe_block(st, l, rows, ForwardOpts::default(), SoloSpecPassMode::Normal)?;
        model.compute_stream.synchronize()?;
        let secs = start.elapsed().as_secs_f64();
        let mut out = vec![0u32; rows * d];
        let src = st.moe.as_ref().unwrap().routed_out_f32.ptr();
        unsafe { model.compute_stream.dtoh_async(out.as_mut_ptr().cast(), src, out.len() * 4)? };
        model.compute_stream.synchronize()?;
        let now = model.moe.as_ref().unwrap().pool.stats;
        let promoted = resident(model).iter().zip(&before).filter(|(now, was)| **now && !**was).count();
        let split = Split {
            hits: (now.vram_hits - stats.vram_hits) as usize,
            promoted,
            streamed: (now.vram_misses - stats.vram_misses) as usize - promoted,
            cpu: (now.cpu_hits - stats.cpu_hits) as usize,
        };
        Ok((out, split, secs))
    }

    fn moe_layer_bits(
        model: &mut Qwen35MoeModel,
        st: &mut Qwen35MoeState,
        l: usize,
        rows: usize,
        seed: u64,
    ) -> Result<(Vec<u32>, Split), Box<dyn Error>> {
        moe_layer_run(model, st, l, rows, seed).map(|(bits, split, _)| (bits, split))
    }

    /// Whichever experts happen to sit in VRAM, a layer's routed output has the bits it has when all
    /// of them do. Covers the exclusive path (VRAM + RAM hold everything) with
    /// uploads before and after the GPU work, the tiered path (some experts only on disk), one to
    /// sixteen rows, and one and several expert widths.
    /// A `Stacked` weight writes the same bits as its parts one by one, whichever neighbours fuse.
    #[test]
    fn gpu_qwen35_stacked_dense_matches_separate_parts() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).unwrap();
        let kern = Exl3DenseKernels::load(&ctx).unwrap();
        let scratch = Exl3DenseScratch::alloc(&ctx, 16, 3072).unwrap();
        let mut rng = 0x5eed_0a11u32;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng
        };
        let upload = |words: &[u32]| {
            let buf = ctx.alloc_device(words.len() * 4).unwrap();
            unsafe { stream.htod_async(buf.ptr(), words.as_ptr() as *const u8, buf.len()).unwrap() };
            stream.synchronize().unwrap();
            buf
        };
        const K: usize = 3072;
        const ROWS: usize = 2;
        // BF16 pairs of either sign in [0.25, 2).
        let x: Vec<u32> = (0..ROWS * K / 2).map(|_| 0x3e80_3e80 + (next() & 0x817f_817f)).collect();
        let x = upload(&x);

        // (N, twice the bits) per part, and how many of the leading parts one launch takes.
        let cases: [(&[(usize, i32)], usize); 6] = [
            (&[(12_288, 12), (8192, 12)], 2),
            (&[(1024, 14), (1024, 14)], 2),
            (&[(8192, 12), (8192, 12)], 2),
            (&[(12_288, 12), (8192, 14)], 1),
            (&[(8192, 6), (1024, 12), (1024, 12)], 0),
            (&[(1024, 12), (1024, 12), (8192, 14), (8192, 14)], 2),
        ];
        for (shapes, run) in cases {
            let parts: Vec<DenseWeight> = shapes.iter().map(|&(n, k2)| {
                let trellis: Vec<u32> = (0..K / 16 * (n / 16) * 4 * k2 as usize).map(|_| next()).collect();
                // FP16 scales of either sign in [0.125, 0.25).
                let mut scales = |n: usize| -> Vec<u32> { (0..n / 2).map(|_| 0x3000_3000 + (next() & 0x83ff_83ff)).collect() };
                DenseWeight::Exl3(Exl3Weight {
                    trellis: upload(&trellis), suh: upload(&scales(K)), svh: upload(&scales(n)),
                    n, k: K, k2, cb: Codebook::Mul1,
                })
            }).collect();
            if std::env::var("M3TIS_DENSE_FUSED").as_deref() != Ok("0") {
                assert_eq!(DenseWeight::fused_run(&parts, &scratch).len(), run, "{shapes:?}");
            }
            let total: usize = shapes.iter().map(|&(n, _)| n).sum();
            let stacked = DenseWeight::Stacked(parts);
            let DenseWeight::Stacked(parts) = &stacked else { unreachable!() };
            let cx = DenseCtx { exl3: Some((&kern, &scratch)), lora_mid: None };
            for rows in 1..=ROWS {
                for out_f32 in [false, true] {
                    let elem = if out_f32 { 4 } else { 2 };
                    let bits = |run: &dyn Fn(CuDevicePtr)| -> Vec<u32> {
                        let out = ctx.alloc_device(rows * total * elem).unwrap();
                        stream.memset_d32_async(out.ptr(), u32::MAX, out.len() / 4).unwrap();
                        run(out.ptr());
                        let mut host = vec![0u32; out.len() / 4];
                        unsafe { stream.dtoh_async(host.as_mut_ptr() as *mut u8, out.ptr(), out.len()).unwrap() };
                        stream.synchronize().unwrap();
                        host
                    };
                    let want = bits(&|out| {
                        let mut col = 0;
                        for part in parts {
                            part.forward(&lin, cx, &stream, x.ptr(), K,
                                out + (col * elem) as u64, total, rows, out_f32).unwrap();
                            col += part.out_dim();
                        }
                    });
                    let got = bits(&|out| stacked.forward(&lin, cx, &stream, x.ptr(), K,
                        out, total, rows, out_f32).unwrap());
                    let diffs = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                    assert_eq!(diffs, 0, "{shapes:?} rows={rows} f32={out_f32}");
                    assert!(want.iter().filter(|&&w| w == u32::MAX).count() < want.len() / 100, "output not written");
                }
            }
        }
    }

    #[test]
    fn gpu_qwen35_expert_split_keeps_every_bit() {
        let base = std::env::temp_dir().join(format!("m3tis_qwen35_split_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let ckpt = base.join("ckpt");
        fs::create_dir_all(&ckpt).unwrap();
        let synth = SynthMoe { d: 256, inter: 256, experts: 64, top_k: 8, mul1: true };
        synth.write_ckpt(&ckpt);
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let calls: Vec<(usize, usize, u64)> = (0..48)
            .map(|i| (i % SynthMoe::LAYERS, [16, 1, 8, 3, 12, 2, 5, 1, 16, 4, 6][i % 11], 1 + i as u64))
            .collect();

        for widths in [&[3u8][..], &[2, 3, 4]] {
            let pack = base.join(format!("experts{}.m3tis", widths.len()));
            synth.write_pack(&pack, |key| widths[key % widths.len()]);
            let widest = *widths.iter().max().unwrap() as usize;
            let slot_gib = (3 * 256 * 256 * widest / 8) as f64 / (1u64 << 30) as f64;
            let load = |slots: Option<(usize, usize)>| {
                let mut opts = LoadOptions {
                    max_ctx: 128,
                    max_chunk_rows: 32,
                    pack_dense_q4: false,
                    pack_head_q4: false,
                    prefix_cache_slots: 0,
                    ..Default::default()
                };
                if let Some((vram, ram)) = slots {
                    opts.vram_gib = Some(vram as f64 * slot_gib);
                    opts.ram_gib = ram as f64 * slot_gib;
                }
                Qwen35MoeModel::load(&ctx, &ckpt, &pack, &opts).unwrap()
            };
            // Past `cap` distinct experts a layer runs as prefill, which sums in another order.
            let fits = |rows: usize, cap: usize| (rows * synth.top_k).min(synth.experts) <= cap;
            let run = |model: &mut Qwen35MoeModel, st: &mut Qwen35MoeState, cap: usize| -> Vec<(Vec<u32>, Split)> {
                let calls = calls.iter().filter(|c| fits(c.1, cap));
                calls.map(|&(l, rows, seed)| moe_layer_bits(model, st, l, rows, seed).unwrap()).collect()
            };
            let (mut model, mut st) = load(None);
            assert!(model.all_experts_in_vram);
            // The fully resident path routes with a fused kernel whose softmax adds in another
            // order, so its weights can be one ulp off. Take the split path here too: every expert
            // is a hit, and each layer is a single wave.
            (model.all_experts_in_vram, model.all_experts_in_vram_plus_ram) = (false, true);
            let all = run(&mut model, &mut st, synth.experts);
            assert!(all.iter().all(|(_, split)| split.promoted + split.streamed == 0));
            assert!(all.iter().all(|(bits, _)| bits.iter().any(|&b| f32::from_bits(b) != 0.0)));
            assert!(all.iter().all(|(bits, _)| bits.iter().all(|&b| f32::from_bits(b).is_finite())));
            drop((model, st));
            let diffs = |got: &[(Vec<u32>, Split)], want: &[(Vec<u32>, Split)]| -> usize {
                assert_eq!(got.len(), want.len());
                got.iter().zip(want).map(|((a, _), (b, _))| a.iter().zip(b).filter(|(a, b)| a != b).count()).sum()
            };

            // A mixed pack splits its slots into two classes, and a layer must fit either one.
            let vram = 80 * widths.len().min(2);
            for ram in [400, 200, 100] {
                let exclusive = ram > 100;
                let mut summed = Vec::new();
                for copies_first in [true, false] {
                    // Summed wave by wave, the bits follow the split, so both upload orders must
                    // agree with each other but not with the model that never splits.
                    let (mut model, mut st) = load(Some((vram, ram)));
                    assert!(!model.all_experts_in_vram);
                    let pool = &model.moe.as_ref().unwrap().pool;
                    let ((vh, vc), (rh, rc)) = (pool.vram_hot_cold_slots(), pool.ram_hot_cold_slots());
                    println!("{widths:?}: {vh}+{vc} VRAM slots, {rh}+{rc} RAM slots");
                    let cap = min_split_cache_partition_cap(vh, vc).min(min_split_cache_partition_cap(rh, rc));
                    let want: Vec<_> =
                        all.iter().zip(&calls).filter(|(_, c)| fits(c.1, cap)).map(|(w, _)| w.clone()).collect();
                    assert_eq!(model.all_experts_in_vram_plus_ram, exclusive);
                    for (on, var) in [(model.slot_combine, "M3TIS_Q35_SLOT_COMBINE"), (model.copies_first, "M3TIS_Q35_COPIES_FIRST")] {
                        assert_eq!(on, std::env::var(var).as_deref() != Ok("0"), "{var}");
                    }
                    model.cpu_mul1 = None; // It rounds differently.
                    (model.slot_combine, model.copies_first) = (false, copies_first);
                    let sums = run(&mut model, &mut st, cap);
                    assert!(diffs(&sums, &want) > 0, "the wave-by-wave sum should depend on the split");
                    summed.push(sums);
                    model.slot_combine = true;
                    let got = run(&mut model, &mut st, cap);
                    assert_eq!(diffs(&got, &want), 0, "{widths:?} {vram}+{ram} copies_first={copies_first}");
                    let split = |f: fn(&Split) -> bool| got.iter().filter(|(_, s)| f(s)).count();
                    let mixed = split(|s| s.hits > 0 && s.promoted > 0);
                    let long = split(|s| s.streamed > 16);
                    println!("  copies_first={copies_first}: {} layers, {mixed} with hits and promotions, {long} streamed > 16", got.len());
                    assert!(mixed > 0 && (!exclusive || long > 0));
                }
                assert_eq!(diffs(&summed[0], &summed[1]), 0);
            }
        }
        let _ = fs::remove_dir_all(&base);
    }

    /// A streamed expert that cannot be copied fails the layer with uploads and waves in flight, and
    /// in the last mode CPU jobs too. The layers after it must still be exact, or as close as the
    /// CPU's rounding allows.
    #[test]
    fn gpu_qwen35_failed_stream_wave_leaves_later_layers_exact() {
        let base = std::env::temp_dir().join(format!("m3tis_qwen35_split_err_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let (ckpt, pack) = (base.join("ckpt"), base.join("experts.m3tis"));
        fs::create_dir_all(&ckpt).unwrap();
        let synth = SynthMoe { d: 256, inter: 256, experts: 64, top_k: 8, mul1: true };
        synth.write_ckpt(&ckpt);
        synth.write_pack(&pack, |key| 2 + (key % 2) as u8);
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let gib = |slots: usize| (slots * 3 * 256 * 256 * 3 / 8) as f64 / (1u64 << 30) as f64;
        let load = || {
            let opts = LoadOptions {
                max_ctx: 128,
                max_chunk_rows: 32,
                vram_gib: Some(gib(160)),
                ram_gib: gib(200),
                pack_dense_q4: false,
                pack_head_q4: false,
                prefix_cache_slots: 0,
                ..Default::default()
            };
            let (mut model, st) = Qwen35MoeModel::load(&ctx, &ckpt, &pack, &opts).unwrap();
            model.slot_combine = true; // The failures change later splits, so the bits must not depend on them.
            model.cpu_mul1 = None;
            (model, st)
        };
        let (mut model, mut st) = load();
        assert!(model.all_experts_in_vram_plus_ram);
        let calls: Vec<(usize, usize, u64)> = (0..24).map(|i| (i % 3, 1 + i % 8, 100 + i as u64)).collect();
        let want: Vec<_> =
            calls.iter().map(|&(l, rows, seed)| moe_layer_bits(&mut model, &mut st, l, rows, seed).unwrap().0).collect();
        drop((model, st));

        for (copies_first, cpu) in [(true, false), (false, false), (true, true)] {
            let (mut model, mut st) = load();
            model.copies_first = copies_first;
            if cpu {
                model.cpu_mul1 = cpu_route(&model, FIXED);
            }
            let (mut failed, mut close) = (0, Closeness::default());
            for (i, &(l, rows, seed)) in calls.iter().enumerate() {
                if i % 4 == 0 {
                    // Drop one expert of layer 3 that lives only in RAM, then route to it.
                    let pool = &mut model.moe.as_mut().unwrap().pool;
                    pool.ram_cache.release();
                    let key = (3 * synth.experts..4 * synth.experts)
                        .rev()
                        .find(|&k| pool.vram_cache.peek(k).is_none() && pool.ram_cache.peek(k).is_some());
                    let _ = key.map(|k| pool.ram_cache.evict_key(k).expect("evictable"));
                    let res = moe_layer_bits(&mut model, &mut st, 3, 8, seed);
                    failed += usize::from(res.is_err());
                }
                let got = moe_layer_bits(&mut model, &mut st, l, rows, seed).unwrap().0;
                assert!(cpu || got == want[i], "copies_first={copies_first}: layer {l} after {failed} failures");
                close.add_bits(&got, &want[i]);
            }
            let cpu_hits = model.moe.as_ref().unwrap().pool.stats.cpu_hits;
            println!("copies_first={copies_first}: {failed} failed layers, {cpu_hits} experts on the CPU, others {close}");
            assert!(failed >= 3 && (cpu_hits > 0) == cpu && close.rel_rms < 1e-3);
        }
        let _ = fs::remove_dir_all(&base);
    }

    /// The default share, whatever else the machine does.
    const FIXED: &[(&str, &str)] = &[("M3TIS_CPU_MUL1_SHARE", "0.45")];

    /// The CPU route with `set` as its only settings.
    fn cpu_route(model: &Qwen35MoeModel, set: &[(&str, &str)]) -> Option<CpuMul1Route> {
        let setting = |name: &str| set.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string());
        CpuMul1Route::new(&model.ctx, &model.cfg, setting).unwrap()
    }

    /// The largest differences between outputs that should agree but for rounding.
    #[derive(Debug, Clone, Copy)]
    struct Closeness {
        max_abs: f64,
        rel_rms: f64,
        min_cos: f64,
    }

    impl Default for Closeness {
        fn default() -> Self {
            Self { max_abs: 0.0, rel_rms: 0.0, min_cos: 1.0 }
        }
    }

    impl std::fmt::Display for Closeness {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "max_abs {:.2e}, rel_rms {:.2e}, min_cos {:.9}", self.max_abs, self.rel_rms, self.min_cos)
        }
    }

    impl Closeness {
        fn add(&mut self, a: &[f32], b: &[f32]) {
            let (mut aa, mut bb, mut ab, mut dd) = (0f64, 0f64, 0f64, 0f64);
            for (&a, &b) in a.iter().zip(b) {
                let (a, b) = (a as f64, b as f64);
                self.max_abs = self.max_abs.max((a - b).abs());
                (aa, bb, ab, dd) = (aa + a * a, bb + b * b, ab + a * b, dd + (a - b) * (a - b));
            }
            assert!(a.len() == b.len() && aa > 0.0 && bb > 0.0 && dd.is_finite());
            self.rel_rms = self.rel_rms.max((dd / bb).sqrt());
            self.min_cos = self.min_cos.min(ab / (aa * bb).sqrt());
        }

        fn add_bits(&mut self, a: &[u32], b: &[u32]) {
            let floats = |v: &[u32]| -> Vec<f32> { v.iter().map(|&b| f32::from_bits(b)).collect() };
            self.add(&floats(a), &floats(b));
        }
    }

    /// Swapping experts over both PCIe directions at once moves the same bytes as one direction after
    /// the other: every layer keeps the bits it has when all experts are in VRAM, while most layers
    /// evict several. The uploads of mid-sized experts are long enough to still run when the next
    /// layer starts.
    #[test]
    fn gpu_qwen35_duplex_swaps_keep_every_bit() {
        let base = std::env::temp_dir().join(format!("m3tis_qwen35_duplex_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let (ckpt, pack) = (base.join("ckpt"), base.join("experts.m3tis"));
        fs::create_dir_all(&ckpt).unwrap();
        let synth = SynthMoe { d: 1024, inter: 512, experts: 64, top_k: 8, mul1: true };
        synth.write_ckpt(&ckpt);
        synth.write_pack(&pack, |_| 3);
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let gib = |slots: usize| (slots * 3 * 1024 * 512 * 3 / 8) as f64 / (1u64 << 30) as f64;
        let load = |slots: Option<(usize, usize)>| {
            let mut opts = LoadOptions {
                max_ctx: 128,
                max_chunk_rows: 32,
                pack_dense_q4: false,
                pack_head_q4: false,
                prefix_cache_slots: 0,
                ..Default::default()
            };
            if let Some((vram, ram)) = slots {
                (opts.vram_gib, opts.ram_gib) = (Some(gib(vram + 16)), gib(ram));
            }
            let (mut model, st) = Qwen35MoeModel::load(&ctx, &ckpt, &pack, &opts).unwrap();
            (model.cpu_mul1, model.slot_combine) = (None, true);
            (model, st)
        };
        let calls: Vec<(usize, usize, u64)> =
            (0..480).map(|i| (i % SynthMoe::LAYERS, [5, 1, 8, 2, 5, 3, 1][i % 7], 1 + i as u64)).collect();
        let run = |model: &mut Qwen35MoeModel, st: &mut Qwen35MoeState| -> Vec<(Vec<u32>, Split)> {
            calls.iter().map(|&(l, rows, seed)| moe_layer_bits(model, st, l, rows, seed).unwrap()).collect()
        };
        let (mut model, mut st) = load(None);
        // As above: the same kernels as the split path, with every expert a hit.
        (model.all_experts_in_vram, model.all_experts_in_vram_plus_ram) = (false, true);
        let want = run(&mut model, &mut st);
        drop((model, st));
        for (vram, ram) in [(80, 220), (160, 110)] {
            let mut splits = Vec::new();
            for duplex in [true, false] {
                let (mut model, mut st) = load(Some((vram, ram)));
                assert!(model.all_experts_in_vram_plus_ram && !model.all_experts_in_vram);
                let pool = &mut model.moe.as_mut().unwrap().pool;
                let off = |var: &str| std::env::var(var).as_deref() == Ok("0");
                assert_eq!(pool.duplex_swap(), !off("M3TIS_DUPLEX_SWAP") && !off("M3TIS_Q35_DUPLEX_SWAP"));
                pool.set_duplex_swap(duplex).unwrap();
                assert_eq!(pool.duplex_swap(), duplex);
                let got = run(&mut model, &mut st);
                let diffs: usize =
                    got.iter().zip(&want).map(|((a, _), (b, _))| a.iter().zip(b).filter(|(a, b)| a != b).count()).sum();
                let promoted: usize = got.iter().map(|(_, s)| s.promoted).sum();
                let several = got.iter().filter(|(_, s)| s.promoted > 1).count();
                println!("{vram}+{ram} duplex={duplex}: {promoted} swaps, {several} of {} layers with several, {diffs} bit diffs", got.len());
                assert_eq!(diffs, 0);
                assert!(promoted > 400 && several > 100);
                splits.push(got.iter().map(|(_, s)| *s).collect::<Vec<_>>());
            }
            // Spare slots shift evictions by a slot or two, not the hit rate.
            let misses = |s: &[Split]| s.iter().map(Split::misses).sum::<usize>() as f64;
            let ratio = misses(&splits[0]) / misses(&splits[1]);
            println!("  misses with duplex swaps: {:.3}x", ratio);
            assert!((0.95..1.05).contains(&ratio));
        }
        let _ = fs::remove_dir_all(&base);
    }

    /// P-cores run part of a verify layer's misses. Outputs stay within rounding of the GPU's, the
    /// CPU's experts cost no PCIe traffic and count once, and every layer outside the gate keeps its
    /// bits.
    #[test]
    fn gpu_qwen35_cpu_mul1_takes_a_share_of_verify_misses() {
        let base = std::env::temp_dir().join(format!("m3tis_qwen35_hybrid_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let ckpt = base.join("ckpt");
        fs::create_dir_all(&ckpt).unwrap();
        let synth = SynthMoe { d: 1024, inter: 512, experts: 64, top_k: 8, mul1: true };
        synth.write_ckpt(&ckpt);
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let calls: Vec<(usize, usize, u64)> =
            (0..160).map(|i| (i % SynthMoe::LAYERS, [5, 1, 8, 2, 5, 3, 8, 1, 16][i % 9], 1 + i as u64)).collect();
        for widths in [&[3u8][..], &[2, 3, 4]] {
            let pack = base.join(format!("experts{}.m3tis", widths.len()));
            synth.write_pack(&pack, |key| widths[key % widths.len()]);
            let widest = *widths.iter().max().unwrap() as usize;
            let gib = |slots: usize| (slots * 3 * 1024 * 512 * widest / 8) as f64 / (1u64 << 30) as f64;
            let opts = LoadOptions {
                max_ctx: 128,
                max_chunk_rows: 32,
                vram_gib: Some(gib(80 * widths.len().min(2) + 16)),
                ram_gib: gib(400),
                pack_dense_q4: false,
                pack_head_q4: false,
                prefix_cache_slots: 0,
                ..Default::default()
            };
            let run = |setup: &dyn Fn(&mut Qwen35MoeModel)| {
                let (mut model, mut st) = Qwen35MoeModel::load(&ctx, &ckpt, &pack, &opts).unwrap();
                assert!(model.all_experts_in_vram_plus_ram && !model.all_experts_in_vram);
                assert_eq!(model.cpu_mul1.is_some(), std::env::var("M3TIS_CPU_MUL1").as_deref() != Ok("0"));
                (model.slot_combine, model.copies_first) = (true, true);
                setup(&mut model);
                let out: Vec<_> = calls
                    .iter()
                    .map(|&(l, rows, seed)| moe_layer_bits(&mut model, &mut st, l, rows, seed).unwrap())
                    .collect();
                (out, model.moe.as_ref().unwrap().pool.stats)
            };
            let (gpu, gpu_stats) = run(&|m| m.cpu_mul1 = None);
            let (hybrid, stats) = run(&|m| m.cpu_mul1 = cpu_route(m, FIXED));

            let (mut close, mut layers, mut exact) = (Closeness::default(), 0, 0);
            for (i, ((got, s), (want, g))) in hybrid.iter().zip(&gpu).enumerate() {
                let rows = calls[i].1;
                assert_eq!((s.hits, s.promoted, s.misses()), (g.hits, g.promoted, g.misses()), "the CPU changed the caching");
                if s.cpu == 0 {
                    assert!(got == want, "layer {i} did not use the CPU and must be exact");
                    exact += 1;
                } else {
                    assert!(rows > 1 && s.misses() >= Policy::default().min_misses);
                    close.add_bits(got, want);
                    layers += 1;
                }
            }
            let cpu: usize = hybrid.iter().map(|(_, s)| s.cpu).sum();
            println!("{widths:?}: {cpu} experts of {layers} layers on the CPU, {close}; {exact} layers exact without it");
            assert!(layers > 40 && close.rel_rms < 1e-3 && close.min_cos > 0.999_999);
            // Each expert counts once, by where it ran.
            assert_eq!(stats.cpu_hits as usize, cpu);
            assert_eq!(stats.vram_hits, gpu_stats.vram_hits);
            assert_eq!(stats.vram_misses + stats.cpu_hits, gpu_stats.vram_misses);
            assert_eq!(stats.ram_hits + stats.cpu_hits, gpu_stats.ram_hits);
            assert_eq!(gpu_stats.cpu_hits + stats.disk_misses, 0);
            let saved = gpu_stats.ram_to_vram_bytes - stats.ram_to_vram_bytes;
            assert!(saved > 0 && stats.htod_bytes + saved == gpu_stats.htod_bytes);
            if widths.len() == 1 {
                assert_eq!(saved, stats.cpu_hits * (3 * 1024 * 512 * 3 / 8));
            }

            // Whatever closes the gate restores the GPU's bits.
            let same = |name: &str, setup: &dyn Fn(&mut Qwen35MoeModel)| {
                let (out, stats) = run(setup);
                assert_eq!(stats.cpu_hits, 0, "{name}");
                assert!(out == gpu, "{name}");
            };
            same("switched off", &|m| m.cpu_mul1 = cpu_route(m, &[("M3TIS_CPU_MUL1", "0")]));
            same("no share", &|m| m.cpu_mul1 = cpu_route(m, &[("M3TIS_CPU_MUL1_SHARE", "0")]));
            same("too few misses", &|m| m.cpu_mul1 = cpu_route(m, &[("M3TIS_CPU_MUL1_MIN_MISSES", "65")]));
            same("uploads last", &|m| (m.cpu_mul1, m.copies_first) = (cpu_route(m, FIXED), false));
            same("the GPU just waited 20 ms for the CPU", &|m| {
                let mut cpu = cpu_route(m, &[]).unwrap();
                cpu.gpu_idle[0].record(&m.compute_stream).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(20));
                cpu.gpu_idle[1].record(&m.compute_stream).unwrap();
                m.compute_stream.synchronize().unwrap();
                let us = cpu.gpu_idle[0].us_until(&cpu.gpu_idle[1]).unwrap();
                assert!(us > 10e3, "{us} us");
                assert!(cpu.guard.share() > 0.0);
                cpu.timed_bytes = Some(1 << 20);
                m.cpu_mul1 = Some(cpu);
            });
            same("REAP trace", &|m| {
                m.cpu_mul1 = cpu_route(m, FIXED);
                m.reap_profile = Some(m3tis_format::reap::ReapProfile::new(SynthMoe::LAYERS, 64).with_top_k(8));
            });
        }
        let _ = fs::remove_dir_all(&base);
    }

    /// What the CPU's rounding does to the logits of verify chunks through four whole layers, next to
    /// what the order of summing the waves does (`M3TIS_Q35_SLOT_COMBINE=0`). In a few rows
    /// rounding decides between two experts of equal weight at the end of the router's top 8, and
    /// random experts have nothing in common, so those rows move visibly. All others hardly do.
    #[test]
    fn gpu_qwen35_cpu_mul1_keeps_the_logits() {
        let base = std::env::temp_dir().join(format!("m3tis_qwen35_hybrid_fwd_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let (ckpt, pack) = (base.join("ckpt"), base.join("experts.m3tis"));
        fs::create_dir_all(&ckpt).unwrap();
        let synth = SynthMoe { d: 1024, inter: 512, experts: 64, top_k: 8, mul1: true };
        synth.write_ckpt(&ckpt);
        synth.write_pack(&pack, |_| 3);
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let gib = |slots: usize| (slots * 3 * 1024 * 512 * 3 / 8) as f64 / (1u64 << 30) as f64;
        let opts = LoadOptions {
            max_ctx: 512,
            max_chunk_rows: 32,
            vram_gib: Some(gib(96 + 16)),
            ram_gib: gib(200),
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            ..Default::default()
        };
        let vocab = SynthMoe::VOCAB;
        let token = |i: usize| ((i * 29 + i * i * 7 + 3) % 62) as i32;
        // Sixty verify chunks. `fresh`: each after its own prompt, so nothing builds up between them.
        // Otherwise they continue one sequence, and a difference in one lives on in the next. Prompts
        // of up to 16 tokens run like verify chunks; the GPU sums the experts of longer ones in any order.
        let run = |fresh: bool, setup: &dyn Fn(&mut Qwen35MoeModel)| -> (Vec<Vec<f32>>, u64) {
            let (mut model, mut st) = Qwen35MoeModel::load(&ctx, &ckpt, &pack, &opts).unwrap();
            (model.slot_combine, model.copies_first) = (true, true);
            setup(&mut model);
            let mut rows = Vec::new();
            for round in 0..60 {
                if fresh || round == 0 {
                    let prompt: Vec<i32> = (0..12).map(|i| token(50 * round + i)).collect();
                    st.reset(&model.compute_stream).unwrap();
                    model.prefill_cached(&mut st, &prompt, &[]).unwrap();
                }
                let (m, accept) = ([5, 8, 5, 3][round % 4], 1 + round % 5);
                let (pos, draft): (usize, Vec<i32>) = (st.pos, (0..m).map(|r| token(1000 + 10 * round + r)).collect());
                model.forward_chunk(&mut st, &draft, pos, false, m, false, false, ForwardOpts::default()).unwrap();
                model.compute_stream.synchronize().unwrap();
                rows.extend(st.h_logits.as_f32_mut()[..m * vocab].chunks_exact(vocab).map(<[f32]>::to_vec));
                model.commit_verify(&mut st, &draft[..accept.min(m)]).unwrap();
            }
            (rows, model.moe.as_ref().unwrap().pool.stats.cpu_hits)
        };
        let softmax = |z: &[f32]| -> Vec<f64> {
            let top = z.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
            let e: Vec<f64> = z.iter().map(|&v| (v as f64 - top).exp()).collect();
            let sum: f64 = e.iter().sum();
            e.iter().map(|v| v / sum).collect()
        };
        let argmax = |z: &[f32]| z.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        for fresh in [true, false] {
            let (want, none) = run(fresh, &|m| m.cpu_mul1 = None);
            assert_eq!(none, 0);
            let compare = |name: &str, got: &[Vec<f32>]| {
                let mut close = Closeness::default();
                // By how much the reference preferred its own token over the one that won.
                let (mut kl, mut flips) = (Vec::new(), Vec::new());
                for (g, w) in got.iter().zip(&want) {
                    close.add(g, w);
                    let (p, q) = (softmax(w), softmax(g));
                    kl.push(p.iter().zip(&q).map(|(p, q)| p * (p / q).ln()).sum::<f64>());
                    if argmax(g) != argmax(w) {
                        flips.push(w[argmax(w)] - w[argmax(g)]);
                    }
                }
                kl.sort_by(f64::total_cmp);
                let same = kl.len() - flips.len();
                let widest = flips.iter().fold(0f32, |a, &b| a.max(b));
                let mean = kl.iter().sum::<f64>() / kl.len() as f64;
                println!("  {name}: {close}, KL mean {mean:.1e} median {:.1e} p90 {:.1e} max {:.1e}, argmax {same}/{} (flips within {widest:.1e})",
                    kl[kl.len() / 2], kl[kl.len() * 9 / 10], kl[kl.len() - 1], kl.len());
                (mean, kl[kl.len() / 2], kl[kl.len() * 9 / 10], same as f64 / kl.len() as f64, widest)
            };
            let mut lead: Vec<f32> = want
                .iter()
                .map(|w| {
                    let mut w = w.clone();
                    w.sort_by(|a, b| b.total_cmp(a));
                    w[0] - w[1]
                })
                .collect();
            lead.sort_by(f32::total_cmp);
            println!("fresh={fresh}: logits against the GPU's, whose first token leads by {:.1e} in the median", lead[lead.len() / 2]);
            assert!(run(fresh, &|m| m.cpu_mul1 = None).0 == want, "the GPU path must repeat its own bits");
            compare("GPU, summed wave by wave", &run(fresh, &|m| (m.cpu_mul1, m.slot_combine) = (None, false)).0);
            for share in ["0.45", "1"] {
                let on = |m: &mut Qwen35MoeModel| m.cpu_mul1 = cpu_route(m, &[("M3TIS_CPU_MUL1_SHARE", share)]);
                let (got, experts) = run(fresh, &on);
                let (mean, median, p90, same, widest) = compare(&format!("CPU share {share}, {experts} experts"), &got);
                assert!(experts > 200 && mean < 1e-3 && median < 1e-4 && p90 < 1e-3 && same > 0.95, "share {share}");
                assert!(widest <= lead[lead.len() / 2], "a clear winner lost");
                // Nothing may depend on which side is faster.
                assert!(run(fresh, &on).0 == got, "the hybrid must repeat its own bits");
            }
        }
        let _ = fs::remove_dir_all(&base);
    }

    /// Layer time with experts the size of a 35B MoE's (3,072 x 1,024, 3 bpw), part of them in VRAM
    /// and the rest in RAM, for both upload orders and both ways to combine the waves. Every mode
    /// runs the same layers with the same splits, grouped here by how many experts missed VRAM.
    #[test]
    #[ignore = "GPU microbenchmark of the split-wave MoE layer, writes a 0.9 GB pack to the temp dir"]
    fn gpu_qwen35_split_wave_bench() {
        let base = std::env::temp_dir().join(format!("m3tis_qwen35_split_bench_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let (ckpt, pack) = (base.join("ckpt"), base.join("experts.m3tis"));
        fs::create_dir_all(&ckpt).unwrap();
        let synth = SynthMoe { d: 3072, inter: 1024, experts: 64, top_k: 8, mul1: true };
        synth.write_ckpt(&ckpt);
        synth.write_pack(&pack, |_| 3);
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let gib = |slots: usize| (slots * 3 * 3072 * 1024 * 3 / 8) as f64 / (1u64 << 30) as f64;
        let opts = |vram_slots: usize| LoadOptions {
            max_ctx: 128,
            max_chunk_rows: 32,
            vram_gib: Some(gib(vram_slots + 16)),
            ram_gib: gib(258),
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            ..Default::default()
        };
        let calls: Vec<(usize, usize, u64)> =
            (0..400).map(|i| (i % SynthMoe::LAYERS, if i % 3 == 0 { 8 } else { 1 }, 1 + i as u64)).collect();
        // (slot_combine, copies_first); the last is the engine before either switch.
        let modes = [(true, true), (true, false), (false, true), (false, false)];
        println!("VRAM rows misses layers | both on | combine only | uploads first only | neither (median us)");
        for vram in [160, 232] {
            let mut best = [const { Vec::new() }; 4];
            let mut splits = Vec::new();
            for _ in 0..2 {
                for (mode, best) in modes.iter().zip(&mut best) {
                    let (mut model, mut st) = Qwen35MoeModel::load(&ctx, &ckpt, &pack, &opts(vram)).unwrap();
                    assert!(model.all_experts_in_vram_plus_ram);
                    (model.slot_combine, model.copies_first) = *mode;
                    let mut run = Vec::new();
                    for &(l, rows, seed) in &calls {
                        let (_, split, secs) = moe_layer_run(&mut model, &mut st, l, rows, seed).unwrap();
                        run.push((split, secs * 1e6));
                    }
                    if best.is_empty() {
                        *best = run.iter().map(|r| r.1).collect::<Vec<f64>>();
                    } else {
                        best.iter_mut().zip(&run).for_each(|(b, r)| *b = b.min(r.1));
                    }
                    let run: Vec<Split> = run.iter().map(|r| r.0).collect();
                    assert!(splits.is_empty() || splits == run, "modes must see the same splits");
                    splits = run;
                }
            }
            for rows in [1, 8] {
                for (lo, hi) in [(0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 12), (13, 16), (17, 64)] {
                    let picked: Vec<usize> = (80..calls.len())
                        .filter(|&i| calls[i].1 == rows && (lo..=hi).contains(&(splits[i].promoted + splits[i].streamed)))
                        .collect();
                    if picked.len() < 5 {
                        continue;
                    }
                    let median = best.each_ref().map(|t| {
                        let mut t: Vec<f64> = picked.iter().map(|&i| t[i]).collect();
                        t.sort_by(f64::total_cmp);
                        t[t.len() / 2]
                    });
                    println!(
                        "{vram:4} {rows:4} {lo:3}-{hi:<2} {:6} | {:7.1} | {:7.1} | {:7.1} | {:7.1}",
                        picked.len(), median[0], median[1], median[2], median[3]
                    );
                }
            }
        }
        fs::remove_dir_all(&base).unwrap();
    }

    /// Threads that do nothing but keep the performance cores busy, until dropped.
    struct Hogs(Arc<std::sync::atomic::AtomicBool>, Vec<std::thread::JoinHandle<()>>);

    impl Hogs {
        fn start(count: usize) -> Self {
            use std::sync::atomic::{AtomicBool, Ordering};
            unsafe extern "C" {
                fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
            }
            let mut mask = [0u64; 16];
            let cpus = fs::read_to_string("/sys/devices/cpu_core/cpus").unwrap_or("0-1023".to_owned());
            for range in cpus.trim().split(',') {
                let (a, b) = range.split_once('-').unwrap_or((range, range));
                (a.parse().unwrap()..=b.parse::<usize>().unwrap()).for_each(|c| mask[c / 64] |= 1 << (c % 64));
            }
            let stop = Arc::new(AtomicBool::new(false));
            let spin = move |stop: Arc<AtomicBool>| {
                assert_eq!(unsafe { sched_setaffinity(0, size_of_val(&mask), mask.as_ptr()) }, 0);
                while !stop.load(Ordering::Relaxed) {}
            };
            let threads = (0..count).map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || spin(stop))
            });
            Self(stop.clone(), threads.collect())
        }
    }

    impl Drop for Hogs {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
            self.1.drain(..).for_each(|t| t.join().unwrap());
        }
    }

    /// Layer and whole-pass time with Ornith's expert size, by rows and VRAM misses: swaps one way at
    /// a time, over both PCIe directions, and with P-cores taking a share of the misses. First with
    /// hit counts that make every miss worth a VRAM slot, then with those of the random routes, which
    /// after a while swap nothing. The modes take turns every few layers, so that whatever else the
    /// machine does slows all of them alike.
    ///
    /// `M3TIS_BENCH_CPU="share:workers[:max_rows],..."` picks the CPU modes. `auto` is the guarded
    /// default share. `M3TIS_BENCH_HOGS=12` keeps that many threads busy on the P-cores meanwhile.
    #[test]
    #[ignore = "GPU and CPU microbenchmark, writes a 0.9 GB pack to the temp dir"]
    fn gpu_qwen35_duplex_and_cpu_bench() {
        let base = std::env::temp_dir().join(format!("m3tis_qwen35_hybrid_bench_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let (ckpt, pack) = (base.join("ckpt"), base.join("experts.m3tis"));
        fs::create_dir_all(&ckpt).unwrap();
        let synth = SynthMoe { d: 3072, inter: 1024, experts: 64, top_k: 8, mul1: true };
        synth.write_ckpt(&ckpt);
        synth.write_pack(&pack, |_| 3);
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let gib = |slots: usize| (slots * 3 * 3072 * 1024 * 3 / 8) as f64 / (1u64 << 30) as f64;
        let opts = LoadOptions {
            max_ctx: 4096,
            max_chunk_rows: 32,
            vram_gib: Some(gib(200 + 16)),
            ram_gib: gib(258),
            pack_dense_q4: false,
            pack_head_q4: false,
            prefix_cache_slots: 0,
            ..Default::default()
        };
        struct Mode {
            name: String,
            model: Qwen35MoeModel,
            st: Qwen35MoeState,
            rng: u64,
            // Microseconds by (all swap, rows, misses), and the swapped and CPU experts.
            layers: BTreeMap<(bool, usize, usize), (Vec<f64>, usize, usize)>,
            // Microseconds per layer by rows, and the misses.
            passes: BTreeMap<usize, (Vec<f64>, u64)>,
        }
        let mode = |name: String, duplex: bool, cpu: Option<&str>| {
            let (mut model, st) = Qwen35MoeModel::load(&ctx, &ckpt, &pack, &opts).unwrap();
            assert!(model.all_experts_in_vram_plus_ram);
            model.moe.as_mut().unwrap().pool.set_duplex_swap(duplex).unwrap();
            model.cpu_mul1 = cpu.and_then(|cpu| {
                let cpu: Vec<&str> = cpu.split(':').collect();
                let mut set = vec![("M3TIS_CPU_MUL1_SHARE", cpu[0]), ("M3TIS_CPU_MUL1_THREADS", cpu[1])];
                set.retain(|s| s.1 != "auto");
                let mut route = cpu_route(&model, &set)?;
                if let Some(rows) = cpu.get(2) {
                    route.guard = Guard::new(Policy { max_rows: rows.parse().unwrap(), ..route.guard.policy() });
                }
                Some(route)
            });
            Mode { name, model, st, rng: 1, layers: BTreeMap::new(), passes: BTreeMap::new() }
        };
        let mut modes = vec![mode("one way".to_owned(), false, None), mode("duplex".to_owned(), true, None)];
        for cpu in std::env::var("M3TIS_BENCH_CPU").as_deref().unwrap_or("auto:0").split(',') {
            modes.push(mode(format!("cpu {cpu}"), true, Some(cpu)));
        }
        let hogs = std::env::var("M3TIS_BENCH_HOGS").map_or(0, |n| n.parse().unwrap());
        let _hogs = Hogs::start(hogs);

        const ROWS: [usize; 3] = [1, 5, 8];
        let calls: Vec<(usize, usize, u64)> =
            (0..1800).map(|i| (i % SynthMoe::LAYERS, ROWS[i / 4 % 3], 1 + i as u64)).collect();
        let half = calls.len() / 2;
        for block in 0..calls.len() / 60 {
            for m in 0..modes.len() {
                let at = (block + m) % modes.len();
                let Mode { model, st, rng, layers, .. } = &mut modes[at];
                for i in block * 60..(block + 1) * 60 {
                    let (l, rows, seed) = calls[i];
                    let swap = i < half;
                    let pool = &mut model.moe.as_mut().unwrap().pool;
                    for k in 0..pool.expert_hits.len() {
                        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        if swap {
                            let resident = pool.vram_cache.peek(k).is_some();
                            pool.expert_hits[k] = (*rng >> 59) + if resident { 1 } else { 1000 };
                        } else if i == half {
                            pool.expert_hits[k] = 1;
                        }
                    }
                    let (_, split, secs) = moe_layer_run(model, st, l, rows, seed).unwrap();
                    if i % half >= 50 {
                        let cell = layers.entry((swap, rows, split.misses())).or_default();
                        cell.0.push(secs * 1e6);
                        cell.1 += split.promoted;
                        cell.2 += split.cpu;
                    }
                }
            }
        }
        for block in 0..40 {
            for m in 0..modes.len() {
                let at = (block + m) % modes.len();
                let Mode { model, st, passes, .. } = &mut modes[at];
                for round in block * 15..(block + 1) * 15 {
                    let rows = ROWS[round % 3];
                    let tokens: Vec<i32> = (0..rows).map(|r| ((round * 31 + r * 17 + round * round) % 62) as i32).collect();
                    let (pos, before) = (st.pos, model.moe.as_ref().unwrap().pool.stats);
                    let t = Instant::now();
                    model.forward_chunk(st, &tokens, pos, rows == 1, rows, false, false, ForwardOpts::default()).unwrap();
                    model.compute_stream.synchronize().unwrap();
                    let cell = passes.entry(rows).or_default();
                    cell.0.push(t.elapsed().as_secs_f64() * 1e6 / SynthMoe::LAYERS as f64);
                    let now = model.moe.as_ref().unwrap().pool.stats;
                    cell.1 += now.vram_misses - before.vram_misses + now.cpu_hits - before.cpu_hits;
                    if rows == 1 {
                        st.pos += 1;
                        st.live_tokens.push(tokens[0]);
                    } else {
                        model.commit_verify(st, &tokens[..rows / 2]).unwrap();
                    }
                }
            }
        }
        // Stalls show in the mean only.
        let mean_median = |us: &mut Vec<f64>| {
            us.sort_by(f64::total_cmp);
            format!("{:6.0} {:5.0}", us.iter().sum::<f64>() / us.len() as f64, us[us.len() / 2])
        };
        let names: Vec<&str> = modes.iter().map(|m| m.name.as_str()).collect();
        let names = names.join(" | ");
        println!("{hogs} busy threads. MoE layer, mean and median us (swapped, CPU experts per layer): rows misses layers | {names}");
        for swap in [true, false] {
            println!("  {}", if swap { "every miss swaps" } else { "random routes" });
            let cells = modes[0].layers.iter().filter(|(k, v)| k.0 == swap && v.0.len() >= 20);
            for (rows, misses, n) in cells.map(|(k, v)| (k.1, k.2, v.0.len())).collect::<Vec<_>>() {
                let cells: Vec<String> = modes
                    .iter_mut()
                    .filter_map(|m| m.layers.get_mut(&(swap, rows, misses)))
                    .map(|(us, swapped, cpu)| {
                        let per = |n: usize| n as f64 / us.len() as f64;
                        let (swapped, cpu) = (per(*swapped), per(*cpu));
                        format!("{} ({swapped:.1} {cpu:.1})", mean_median(us))
                    })
                    .collect();
                println!("  {rows} {misses:2} {n:4} | {}", cells.join(" | "));
            }
        }
        println!("Whole pass, mean and median us per layer (misses per layer): rows | {names}");
        for rows in ROWS {
            let cells: Vec<String> = modes
                .iter_mut()
                .map(|m| {
                    let (us, misses) = m.passes.get_mut(&rows).unwrap();
                    let per_layer = *misses as f64 / (us.len() * SynthMoe::LAYERS) as f64;
                    format!("{} ({per_layer:.1})", mean_median(us))
                })
                .collect();
            println!("  {rows} | {}", cells.join(" | "));
        }
        let shares: Vec<String> = modes
            .iter()
            .map(|m| m.model.cpu_mul1.as_ref().map_or("-".to_owned(), |cpu| format!("{:.2}", cpu.guard.share())))
            .collect();
        println!("Share at the end | {}", shares.join(" | "));
        drop(modes);
        fs::remove_dir_all(&base).unwrap();
    }

    /// A scratch directory that is removed when the test ends, also when it fails.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("m3tis_qwen35_{tag}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Writes a PEFT adapter with `lora_alpha / r = 2`: LoRA pairs as `(module, n, k, rank)` with
    /// entries up to `scale`, and full weights as `(tensor, shape, values)`.
    fn write_peft(dir: &Path, pairs: &[(String, usize, usize, usize)], scale: f32, full: &[(String, Vec<usize>, Vec<f32>)]) {
        fs::create_dir_all(dir).unwrap();
        let ranks: Vec<String> = pairs.iter().map(|(m, _, _, r)| format!(r#""{m}":{r}"#)).collect();
        let alphas: Vec<String> = pairs.iter().map(|(m, _, _, r)| format!(r#""{m}":{}"#, 2 * r)).collect();
        fs::write(
            dir.join("adapter_config.json"),
            format!(
                r#"{{"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{{{}}},"alpha_pattern":{{{}}}}}"#,
                ranks.join(","),
                alphas.join(",")
            ),
        )
        .unwrap();
        let mut st = StBuilder { headers: Vec::new(), data: Vec::new(), rng: 0x10a4_0001 };
        for (module, n, k, rank) in pairs {
            st.add_f32_rand(format!("base_model.model.{module}.lora_A.weight"), vec![*rank, *k], scale, 0.0);
            st.add_f32_rand(format!("base_model.model.{module}.lora_B.weight"), vec![*n, *rank], scale, 0.0);
        }
        for (name, shape, vals) in full {
            st.add_f32(format!("base_model.model.{name}"), shape.clone(), vals.clone());
        }
        st.write_to(&dir.join("adapter_model.safetensors"));
    }

    /// A mean, because a rounding difference that flips one routing choice dominates the maximum.
    fn rms_diff(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        (a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
    }

    /// LoRA beside single and stacked EXL3 projections: the bases stay native and keep their fused
    /// launch, the output is `W x + B (A x)`, a row's delta has the same bits at any row count, and a
    /// captured graph replays the eager bits.
    #[test]
    fn gpu_qwen35_lora_beside_exl3_matches_fp64() {
        use m3tis_format::exl3_ref::{reference_exl3_matvec_cb, Exl3Codebook};

        const ROWS: usize = 64;
        // Output columns past the weight's, which must keep their bytes.
        const PAD: usize = 40;
        const GUARD: u32 = 0x4242_4242;
        // `(projection, n, LoRA rank or 0)`, stacked, and the shared `(k, twice the bits)`.
        type Stack = (&'static [(&'static str, usize, usize)], usize, usize);
        let stacks: [Stack; 4] = [
            (&[("linear_attn.out_proj", 3072, 32)], 1024, 12),
            (&[("linear_attn.in_proj_qkv", 1024, 16), ("linear_attn.in_proj_z", 512, 8)], 3072, 12),
            (&[("self_attn.q_proj", 1024, 32), ("self_attn.k_proj", 512, 0), ("self_attn.v_proj", 512, 16)], 3072, 14),
            (&[("mlp.shared_expert.gate_proj", 1024, 8), ("mlp.shared_expert.up_proj", 1024, 16)], 3072, 14),
        ];
        let dir = TempDir::new("lora_exl3");
        let (ckpt, peft) = (dir.0.join("ckpt"), dir.0.join("peft"));
        fs::create_dir_all(&ckpt).unwrap();
        let name = |s: usize, module: &str| format!("model.layers.{s}.{module}");
        let mut st_b = StBuilder { headers: Vec::new(), data: Vec::new(), rng: 0x0e13_0001 };
        let mut pairs = Vec::new();
        for (s, &(parts, k, k2)) in stacks.iter().enumerate() {
            for &(module, n, rank) in parts {
                st_b.add_exl3(&name(s, module), n, k, k2, true);
                if rank > 0 {
                    pairs.push((name(s, module), n, k, rank));
                }
            }
        }
        st_b.write_to(&ckpt.join("model.safetensors"));
        write_peft(&peft, &pairs, 0.06, &[]);

        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).unwrap();
        let kern = Exl3DenseKernels::load(&ctx).unwrap();
        let scratch = Exl3DenseScratch::alloc(&ctx, ROWS, 3072).unwrap();
        // Holds 16 rows at rank 32, so larger calls have to split.
        let mid = ctx.alloc_device(16 * 32 * 4).unwrap();
        let cx = DenseCtx { exl3: Some((&kern, &scratch)), lora_mid: Some(&mid) };
        let st = SafetensorsIndex::open_dir(&ckpt).unwrap();
        let adapter = PeftLoraAdapter::open(&peft).unwrap();
        let mut uploader = PinnedUploader::new(&ctx).unwrap();
        let u16s = |tensor: String| -> Vec<u16> {
            st.read_vec(&tensor).unwrap().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
        };
        let bf16 = |v: f32| crate::vision::bf16_to_f32(f32_to_bf16(v)) as f64;

        for (s, &(parts, k, k2)) in stacks.iter().enumerate() {
            let total: usize = parts.iter().map(|p| p.1).sum();
            let stride = total + PAD;
            let children: Vec<DenseWeight> = parts
                .iter()
                .map(|&(module, n, _)| {
                    let base = name(s, module);
                    let w = upload_direct_exl3_weight(&ctx, &stream, &st, &mut uploader, &base, n, k).unwrap();
                    let lora = adapter
                        .find_for_weight(&base)
                        .map(|pair| RtLora::upload(&ctx, &stream, &mut uploader, &adapter, pair, 0).unwrap());
                    DenseWeight::Exl3(w).with_lora(lora.into_iter().collect())
                })
                .collect();
            let weight = DenseWeight::stack_rows(&ctx, &stream, children).unwrap();
            uploader.sync(&stream).unwrap();

            let DenseWeight::Lora { base, parts: lora } = &weight else { panic!("stack {s} lost its LoRA") };
            match &**base {
                DenseWeight::Exl3(_) => assert_eq!(parts.len(), 1),
                DenseWeight::Stacked(bases) => {
                    assert!(bases.iter().all(|b| matches!(b, DenseWeight::Exl3(_))));
                    assert_eq!(DenseWeight::fused_run(bases, &scratch).len(), parts.len(), "stack {s}");
                }
                _ => panic!("stack {s} is no longer EXL3"),
            }
            assert_eq!((weight.out_dim(), weight.exl3_stats()), (total, (parts.len(), k)));

            let mut rng = StBuilder { headers: Vec::new(), data: Vec::new(), rng: 0x0e13_1000 + s as u64 };
            let x_bits: Vec<u16> = (0..ROWS * k).map(|_| f32_to_bf16(rng.next_f32())).collect();
            let x: Vec<f32> = x_bits.iter().map(|&b| crate::vision::bf16_to_f32(b)).collect();
            let d_x = ctx.alloc_device(x_bits.len() * 2).unwrap();
            unsafe { stream.htod_async(d_x.ptr(), x_bits.as_ptr().cast(), d_x.len()).unwrap() };
            stream.synchronize().unwrap();

            // FP64 base and delta of every row. `mass` bounds the rounding of the FP32 sums.
            let (mut want_base, mut want_delta, mut mass) =
                (vec![0.0f64; ROWS * total], vec![0.0f64; ROWS * total], vec![0.0f64; ROWS * total]);
            let mut col_off = 0;
            for &(module, n, rank) in parts {
                let base = name(s, module);
                let trellis = st.read_vec(&format!("{base}.trellis")).unwrap();
                let (suh, svh) = (u16s(format!("{base}.suh")), u16s(format!("{base}.svh")));
                let ab = adapter.find_for_weight(&base).map(|pair| {
                    let (a, b) = adapter.read_ab_f32(pair).unwrap();
                    let a: Vec<f64> = a.into_iter().map(bf16).collect();
                    (a, b.into_iter().map(|v| bf16(v * pair.scale)).collect::<Vec<f64>>())
                });
                assert_eq!(ab.is_some(), rank > 0);
                for row in 0..ROWS {
                    let x = &x[row * k..(row + 1) * k];
                    let y = reference_exl3_matvec_cb(x, &trellis, k2, &suh, &svh, k, n, Exl3Codebook::Mul1);
                    let out = row * total + col_off;
                    for (dst, v) in want_base[out..out + n].iter_mut().zip(y) {
                        *dst = v as f64;
                    }
                    let Some((a, b)) = &ab else { continue };
                    let ax: Vec<(f64, f64)> = a
                        .chunks_exact(k)
                        .map(|a| a.iter().zip(x).fold((0.0, 0.0), |(sum, abs), (a, &x)| {
                            (sum + a * x as f64, abs + (a * x as f64).abs())
                        }))
                        .collect();
                    for (j, b) in b.chunks_exact(rank).enumerate() {
                        for (&(sum, abs), b) in ax.iter().zip(b) {
                            want_delta[out + j] += sum * b;
                            mass[out + j] += abs * b.abs();
                        }
                    }
                }
                col_off += n;
            }

            for out_f32 in [false, true] {
                let elem = if out_f32 { 4 } else { 2 };
                // Every column of `rows` output rows, as raw bits, after `run` on a guarded buffer.
                let bits = |rows: usize, run: &dyn Fn(CuDevicePtr)| -> Vec<u32> {
                    let out = ctx.alloc_device(rows * stride * elem).unwrap();
                    stream.memset_d32_async(out.ptr(), GUARD, out.len() / 4).unwrap();
                    run(out.ptr());
                    let mut host = vec![0u8; out.len()];
                    unsafe { stream.dtoh_async(host.as_mut_ptr(), out.ptr(), out.len()).unwrap() };
                    stream.synchronize().unwrap();
                    let all: Vec<u32> = if out_f32 {
                        host.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
                    } else {
                        host.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect()
                    };
                    let guard = if out_f32 { GUARD } else { GUARD & 0xffff };
                    assert!(all.chunks_exact(stride).all(|r| r[total..].iter().all(|&v| v == guard)), "stack {s}: wrote past the row");
                    all.chunks_exact(stride).flat_map(|r| &r[..total]).copied().collect()
                };
                let value = |b: u32| if out_f32 { f32::from_bits(b) } else { crate::vision::bf16_to_f32(b as u16) } as f64;
                let forward = |w: &DenseWeight, out: CuDevicePtr, rows: usize| {
                    w.forward(&lin, cx, &stream, d_x.ptr(), k, out, stride, rows, out_f32).unwrap();
                };
                for rows in [1usize, 5, 16, ROWS] {
                    let what = format!("stack {s} rows={rows} f32={out_f32}");
                    let got = bits(rows, &|out| forward(&weight, out, rows));
                    let plain = bits(rows, &|out| forward(base, out, rows));
                    // The same base bits, then the delta one row at a time.
                    let row_by_row = bits(rows, &|out| {
                        forward(base, out, rows);
                        for (row, p) in (0..rows).flat_map(|row| lora.iter().map(move |p| (row, p))) {
                            let dtype = if out_f32 { LoraDtype::F32 } else { LoraDtype::Bf16 };
                            lin.lora_add_inplace_ex(
                                &stream,
                                LoraRows { ptr: d_x.at(row * k * 2), stride: k, dtype: LoraDtype::Bf16 },
                                LoraFactors {
                                    a: p.a.ptr(), b_t: p.b_t.ptr(), dtype: LoraDtype::Bf16, rank: p.rank, k: p.k, n: p.n,
                                },
                                mid.ptr(),
                                LoraRows { ptr: out + ((row * stride + p.col_off) * elem) as u64, stride, dtype },
                                1,
                            )
                            .unwrap();
                        }
                    });
                    assert!(got == row_by_row, "{what}: a row's delta depends on the row count");

                    let (mut err2, mut norm2, mut delta2) = (0.0f64, 0.0f64, 0.0f64);
                    for i in 0..rows * total {
                        let (g, p) = (value(got[i]), value(plain[i]));
                        let step = p + want_delta[i];
                        let ulp = if out_f32 { 2.0f64.powi(-24) } else { 2.0f64.powi(-8) };
                        let tol = step.abs() * ulp * 1.001 + (p.abs() + mass[i]) * 8.0 * 2.0f64.powi(-24);
                        assert!((g - step).abs() <= tol, "{what}: element {i} got {g} want {step} tol {tol:.3e}");
                        let want = want_base[i] + want_delta[i];
                        err2 += (g - want).powi(2);
                        norm2 += want * want;
                        delta2 += want_delta[i].powi(2);
                    }
                    let (rel, share) = ((err2 / norm2).sqrt(), (delta2 / norm2).sqrt());
                    println!("{what}: rel_L2={rel:.2e}, LoRA share {share:.2}");
                    assert!(rel < if out_f32 { 1e-3 } else { 3e-3 }, "{what}: rel_L2={rel:.3e}");
                    assert!(share > 0.1, "{what}: the LoRA delta is too small to test");
                    // Projections without LoRA keep the base's bits.
                    let mut col = 0;
                    for &(module, n, rank) in parts {
                        if rank == 0 {
                            let same = (0..rows).all(|r| (col..col + n).all(|c| got[r * total + c] == plain[r * total + c]));
                            assert!(same, "{what}: {module} has no LoRA but changed");
                        }
                        col += n;
                    }

                    if rows <= 5 {
                        let replay = bits(rows, &|out| {
                            stream.begin_capture().unwrap();
                            forward(&weight, out, rows);
                            stream.end_capture_instantiate().unwrap().launch(&stream).unwrap();
                            stream.synchronize().unwrap();
                        });
                        assert!(replay == got, "{what}: graph replay differs from eager");
                    }
                }
            }
        }
    }

    /// Options for a synthetic model without prefix reuse.
    fn synth_opts(dense_exl3: DenseExl3Mode, pack_q4: bool, lora: Option<&Path>) -> LoadOptions {
        LoadOptions {
            max_ctx: 128,
            max_chunk_rows: 32,
            pack_dense_q4: pack_q4,
            pack_head_q4: pack_q4,
            prefix_cache_slots: 0,
            dense_exl3,
            lora_dir: lora.map(Path::to_path_buf),
            ..Default::default()
        }
    }

    /// Logits of a 12-token prefill, six one-token decode steps and one five-row verify pass. Past
    /// 16 rows the routed experts sum with float atomics, whose order changes from run to run.
    fn synth_logits(model: &mut Qwen35MoeModel, st: &mut Qwen35MoeState) -> Vec<f32> {
        synth_logits_with(model, st, |model, st, toks, commit| {
            let rows = if commit { 1 } else { toks.len() };
            model.forward_chunk(st, toks, st.pos, commit, rows, false, false, ForwardOpts::default()).unwrap();
        })
    }

    /// `step(model, state, tokens, commit)` runs one pass after the prefill.
    fn synth_logits_with(
        model: &mut Qwen35MoeModel,
        st: &mut Qwen35MoeState,
        step: impl Fn(&mut Qwen35MoeModel, &mut Qwen35MoeState, &[i32], bool),
    ) -> Vec<f32> {
        let prompt: Vec<i32> = (0..12).map(|i| (i * 7 + 3) % 60).collect();
        st.reset(&model.compute_stream).unwrap();
        let mut out = model.prefill_cached(st, &prompt, &[]).unwrap().0;
        for (toks, commit) in [
            (&[5i32][..], true), (&[41], true), (&[17], true), (&[2], true), (&[33], true), (&[58], true),
            (&[9, 8, 7, 6, 5], false),
        ] {
            step(model, st, toks, commit);
            let mut logits = vec![0.0f32; toks.len() * SynthMoe::VOCAB];
            unsafe {
                model.compute_stream.dtoh_async(logits.as_mut_ptr().cast(), st.d_logits.ptr(), logits.len() * 4).unwrap();
            }
            model.compute_stream.synchronize().unwrap();
            out.extend(logits);
            if commit {
                st.pos += toks.len();
                st.live_tokens.extend_from_slice(toks);
            }
        }
        assert!(out.iter().all(|v| v.is_finite()));
        out
    }

    /// A step for `synth_logits_with`: the launches a graph captures, one by one. With graphs off,
    /// `forward_chunk` splits attention by position instead and rounds differently.
    fn eager_step(model: &mut Qwen35MoeModel, st: &mut Qwen35MoeState, toks: &[i32], commit: bool) {
        let (m, pos, opts) = (toks.len(), st.pos, ForwardOpts::default());
        // Embeds the tokens, fills the control block, and leaves the state alone.
        model.forward_chunk(st, toks, pos, false, m, false, false, opts).unwrap();
        let bytes = m * model.cfg.hidden_size * 4;
        unsafe { model.compute_stream.htod_async(st.x_f32.ptr(), st.h_embed.as_ptr(), bytes).unwrap() };
        model.compute_stream.memset_d32_async(st.d_logits.ptr(), 0, m * SynthMoe::VOCAB).unwrap();
        let ctrl = st.d_step_ctrl.ptr();
        model.launch_forward_chunk_body(st, m, pos, commit, m, false, false, opts, ctrl, 0, SoloSpecPassMode::Normal).unwrap();
    }

    /// Every dense weight of a model.
    fn dense_weights(model: &Qwen35MoeModel) -> Vec<&DenseWeight> {
        let mut out = Vec::new();
        for layer in &model.layers {
            match &layer.attn {
                LayerAttn::Linear(la) => out.extend([&la.in_proj_qkvz, &la.out_proj]),
                LayerAttn::Full(fa) => out.extend([&fa.qkv_proj, &fa.o_proj]),
            }
            match &layer.ffn {
                LayerFfn::Dense { gate_up_proj, down_proj } => out.extend([gate_up_proj, down_proj]),
                LayerFfn::Moe { shared_gu_proj, shared_down_proj, .. } => out.extend([shared_gu_proj, shared_down_proj]),
            }
        }
        out
    }

    /// Whole model with LoRA on every projection: the EXL3 bases stay native, decode graphs replay
    /// the eager bits, and the logits agree with a model that merged the same LoRA into BF16.
    #[test]
    fn gpu_qwen35_exl3_lora_model_matches_merged_bf16() {
        let dir = TempDir::new("lora_model");
        let (ckpt, pack, peft) = (dir.0.join("ckpt"), dir.0.join("experts.m3tis"), dir.0.join("peft"));
        fs::create_dir_all(&ckpt).unwrap();
        // Every expert is always picked, so rounding cannot flip a routing choice.
        let synth = SynthMoe { d: 256, inter: 256, experts: 16, top_k: 16, mul1: true };
        synth.write_ckpt_dense(&ckpt, Some(12));
        synth.write_pack(&pack, |_| 3);
        let mut pairs: Vec<_> =
            synth.projections().into_iter().enumerate().map(|(i, (m, n, k))| (m, n, k, [8, 16, 32][i % 3])).collect();
        let runtime = pairs.len();
        pairs.push(("lm_head".to_owned(), SynthMoe::VOCAB, synth.d, 8));
        write_peft(&peft, &pairs, 0.04, &[]);

        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let load = |mode, lora| Qwen35MoeModel::load(&ctx, &ckpt, &pack, &synth_opts(mode, false, lora)).unwrap();

        let (mut model, mut st) = load(DenseExl3Mode::Force, Some(peft.as_path()));
        assert_eq!(model.lora_applied, pairs.len());
        let mut sides = 0;
        for w in dense_weights(&model) {
            let DenseWeight::Lora { base, parts } = w else { panic!("a projection lost its side-branch") };
            let native = match &**base {
                DenseWeight::Exl3(_) => 1,
                DenseWeight::Stacked(b) => b.iter().filter(|b| matches!(b, DenseWeight::Exl3(_))).count(),
                _ => 0,
            };
            assert_eq!(native, parts.len(), "a projection was repacked");
            sides += parts.len();
        }
        assert_eq!(sides, runtime);
        assert!(matches!(model.lm_head, DenseWeight::Bf16 { .. }), "a BF16 head takes its LoRA merged");

        assert!(model.graphs_enabled);
        let graphed = synth_logits(&mut model, &mut st);
        assert_eq!(st.decode_graphs.len(), 3, "expected prefill, decode and verify graphs");
        let eager = synth_logits_with(&mut model, &mut st, eager_step);
        let diffs = graphed.iter().zip(&eager).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(diffs, 0, "decode graphs differ from eager execution");
        drop((model, st));

        let logits = |mode, lora| {
            let (mut model, mut st) = load(mode, lora);
            synth_logits(&mut model, &mut st)
        };
        let merged = logits(DenseExl3Mode::Off, Some(peft.as_path()));
        let plain = logits(DenseExl3Mode::Force, None);
        let (to_merged, to_plain) = (rms_diff(&graphed, &merged), rms_diff(&graphed, &plain));
        println!("side-branch vs merged {to_merged:.4}, vs no LoRA {to_plain:.4}");
        assert!(to_merged * 10.0 < to_plain, "side-branch {to_merged} from merged, {to_plain} from no LoRA");
    }

    /// Full router and shared-gate overrides on a pruned pack: they land in the right rows, steer
    /// routing on both the split and the fused path, and never bring a pruned expert back.
    #[test]
    fn gpu_qwen35_router_overrides_steer_live_experts_only() {
        let dir = TempDir::new("router_override");
        let (ckpt, all, pack) = (dir.0.join("ckpt"), dir.0.join("all.m3tis"), dir.0.join("pruned.m3tis"));
        fs::create_dir_all(&ckpt).unwrap();
        let synth = SynthMoe { d: 256, inter: 256, experts: 48, top_k: 4, mul1: true };
        let (d, e_cnt) = (synth.d, synth.experts);
        synth.write_ckpt(&ckpt);
        synth.write_pack(&all, |_| 3);
        // A third of the experts is gone, in another place of each layer.
        let live = |l: usize, e: usize| (e + l) % 3 != 0;
        let mask: Vec<bool> = (0..SynthMoe::LAYERS * e_cnt).map(|key| live(key / e_cnt, key % e_cnt)).collect();
        PackCatalog::write_pruned_copy(&all, &pack, &mask, None).unwrap();

        // Every test row has x[0] = 1, so a row `[w, 0, ..]` has logit `w`. Layer 0 ranks the pruned
        // experts first and then four chosen live ones. Layer 2 only gets a new shared gate.
        let chosen = [7usize, 19, 26, 40];
        assert!(chosen.iter().all(|&e| live(0, e)));
        let router: Vec<f32> = (0..e_cnt * d)
            .map(|i| match (i % d, i / d) {
                (0, e) if !live(0, e) => 20.0,
                (0, e) => chosen.iter().position(|&c| c == e).map_or(-1.0, |p| 8.0 + 0.5 * p as f32),
                _ => 0.0,
            })
            .collect();
        let gate = |w: f32| -> Vec<f32> { (0..d).map(|i| if i == 0 { w } else { 0.0 }).collect() };
        let peft = dir.0.join("peft");
        write_peft(&peft, &[], 0.0, &[
            ("model.layers.0.mlp.gate.weight".to_owned(), vec![e_cnt, d], router.clone()),
            ("model.layers.0.mlp.shared_expert_gate.modules_to_save.weight".to_owned(), vec![1, d], gate(-6.0)),
            ("model.layers.2.mlp.shared_expert_gate.modules_to_save.default.weight".to_owned(), vec![1, d], gate(3.0)),
        ]);

        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let load = |lora: Option<&Path>| {
            Qwen35MoeModel::load(&ctx, &ckpt, &pack, &synth_opts(DenseExl3Mode::Auto, false, lora))
        };
        let (mut model, mut st) = load(Some(&peft)).unwrap();
        let (mut plain, mut plain_st) = load(None).unwrap();
        assert_eq!((model.lora_applied, plain.lora_applied), (3, 0));
        assert!(model.all_experts_in_vram && model.d_live_mask.is_some());

        // `[E + 1, d]` router and shared gate of a layer.
        let router_bits = |m: &Qwen35MoeModel, l: usize| -> Vec<u16> {
            let LayerFfn::Moe { router_shgate_w, .. } = &m.layers[l].ffn else { unreachable!() };
            let mut out = vec![0u16; router_shgate_w.len() / 2];
            unsafe { m.compute_stream.dtoh_async(out.as_mut_ptr().cast(), router_shgate_w.ptr(), out.len() * 2).unwrap() };
            m.compute_stream.synchronize().unwrap();
            out
        };
        for l in 0..SynthMoe::LAYERS {
            let mut want = router_bits(&plain, l);
            assert_eq!(want.len(), (e_cnt + 1) * d);
            let bf16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|&v| f32_to_bf16(v)).collect() };
            match l {
                0 => want = bf16(&[router.clone(), gate(-6.0)].concat()),
                2 => want[e_cnt * d..].copy_from_slice(&bf16(&gate(3.0))),
                _ => {}
            }
            assert!(router_bits(&model, l) == want, "layer {l}");
        }

        // The experts each row picked, and its shared-gate logit.
        let route = |m: &mut Qwen35MoeModel, st: &mut Qwen35MoeState, l: usize, rows: usize, fused: bool| {
            (m.all_experts_in_vram, m.all_experts_in_vram_plus_ram) = (fused, true);
            let mut rng = StBuilder { headers: Vec::new(), data: Vec::new(), rng: 77 + (l * 100 + rows) as u64 };
            let x: Vec<u16> =
                (0..rows * d).map(|i| f32_to_bf16(if i % d == 0 { 1.0 } else { rng.next_f32() })).collect();
            unsafe { m.compute_stream.htod_async(st.normed.ptr(), x.as_ptr().cast(), x.len() * 2).unwrap() };
            m.compute_stream.synchronize().unwrap();
            m.run_layer_moe_block(st, l, rows, ForwardOpts::default(), SoloSpecPassMode::Normal).unwrap();
            m.compute_stream.synchronize().unwrap();
            let ms = st.moe.as_mut().unwrap();
            let picks: Vec<usize> = if fused {
                let mut slots = vec![0i32; rows * synth.top_k];
                unsafe { m.compute_stream.dtoh_async(slots.as_mut_ptr().cast(), ms.d_mapped.ptr(), slots.len() * 4).unwrap() };
                m.compute_stream.synchronize().unwrap();
                let cache = &m.moe.as_ref().unwrap().pool.vram_cache;
                let expert = |slot: i32| (0..e_cnt).find(|e| cache.peek(l * e_cnt + e) == Some(slot as usize)).unwrap();
                slots.into_iter().map(expert).collect()
            } else {
                ms.h_picks.as_i32_mut()[..rows * synth.top_k].iter().map(|&e| e as usize).collect()
            };
            let mut gates = vec![0.0f32; rows];
            unsafe { m.compute_stream.dtoh_async(gates.as_mut_ptr().cast(), ms.sh_gate_logit.ptr(), rows * 4).unwrap() };
            m.compute_stream.synchronize().unwrap();
            let picks: Vec<Vec<usize>> = picks
                .chunks_exact(synth.top_k)
                .map(|p| {
                    let mut p = p.to_vec();
                    p.sort_unstable();
                    p
                })
                .collect();
            (picks, gates)
        };
        for (rows, fused) in [(1, true), (5, true), (16, true), (1, false), (5, false), (16, false)] {
            for l in 0..SynthMoe::LAYERS {
                let (picks, gates) = route(&mut model, &mut st, l, rows, fused);
                let (plain_picks, plain_gates) = route(&mut plain, &mut plain_st, l, rows, fused);
                let what = format!("layer {l} rows={rows} fused={fused}");
                assert!(picks.iter().chain(&plain_picks).flatten().all(|&e| live(l, e)), "{what}: picked a pruned expert");
                if l == 0 {
                    assert!(picks.iter().all(|p| p[..] == chosen), "{what}: {picks:?}");
                    assert!(plain_picks.iter().any(|p| p[..] != chosen), "{what}");
                } else {
                    assert_eq!(picks, plain_picks, "{what}");
                }
                match l {
                    0 => assert!(gates.iter().all(|&g| g == -6.0), "{what}: {gates:?}"),
                    2 => assert!(gates.iter().all(|&g| g == 3.0), "{what}: {gates:?}"),
                    _ => assert_eq!(gates, plain_gates, "{what}"),
                }
            }
        }
        for m in [&mut model, &mut plain] {
            (m.all_experts_in_vram, m.all_experts_in_vram_plus_ram) = (true, true);
        }
        let shift = rms_diff(&synth_logits(&mut model, &mut st), &synth_logits(&mut plain, &mut plain_st));
        assert!(shift > 1e-3, "the overrides did not reach the logits: {shift}");
        drop((model, st, plain, plain_st));

        // Adapters that must not load.
        let n_live = (0..e_cnt).filter(|&e| live(0, e)).count();
        let rows = |name: &str, n: usize, k: usize| (name.to_owned(), vec![n, k], vec![0.5f32; n * k]);
        let shape = format!("needs [{e_cnt}, {d}]");
        for (i, (pairs, full, want)) in [
            (vec![], rows("model.layers.0.mlp.gate.weight", n_live, d), shape.as_str()),
            (vec![], rows("model.layers.1.mlp.gate.weight", e_cnt + 1, d), shape.as_str()),
            (vec![], rows("model.layers.1.mlp.shared_expert_gate.weight", 2, d), "needs [1, 256]"),
            (vec![], rows("model.layers.9.mlp.gate.weight", e_cnt, d), "unmatched target module"),
            (vec![], rows("model.layers.1.self_attn.q_norm.weight", 1, d), "unmatched target module"),
            (
                vec![("model.layers.0.mlp.gate".to_owned(), e_cnt, d, 8)],
                rows("model.layers.1.mlp.gate.weight", e_cnt, d),
                "unmatched target module",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let bad = dir.0.join(format!("bad{i}"));
            write_peft(&bad, &pairs, 0.01, &[full]);
            let err = load(Some(&bad)).err().expect("a bad adapter loaded").to_string();
            assert!(err.contains(want), "bad{i}: {err}");
        }
    }

    #[test]
    fn expert_widths_summary_counts_pruned_experts_as_empty() {
        assert_eq!(
            describe_expert_widths(&[256, 0, 512, 1024], 1024),
            "live=3/4, mean_inter=448.0/1024 (56.2% pruned), widths={256:1, 512:1, 1024:1}"
        );
    }

    /// A model of carved experts in `ragged/`, and in `padded/` the same experts at full width with
    /// their extra columns scaled by zero. Each has a `ckpt` directory and an `experts.m3tis`.
    struct Carved {
        dir: TempDir,
        synth: SynthMoe,
    }

    /// Pruned, 1024, 768, 512 and 256 wide in turn, shifted by one in each layer. The first expert of the
    /// first layer is pruned.
    fn carve(experts: usize) -> impl Fn(usize) -> usize + Copy {
        move |key| [0, 1024, 768, 512, 256][(key % experts + key / experts) % 5]
    }

    impl Carved {
        /// 4 bits per weight, except 3 in every seventh expert.
        fn new(tag: &str, synth: SynthMoe, inter_of: impl Fn(usize) -> usize + Copy) -> Self {
            let dir = TempDir::new(tag);
            let bits = |key: usize| if key % 7 == 6 { 3 } else { 4 };
            for padded in [false, true] {
                let (ckpt, pack) = Self::paths(&dir, padded);
                fs::create_dir_all(&ckpt).unwrap();
                synth.write_ckpt_carved(&ckpt, None, inter_of, padded);
                synth.write_pack_carved(&pack, bits, |key| if padded && inter_of(key) > 0 { synth.inter } else { inter_of(key) });
            }
            Self { dir, synth }
        }

        fn paths(dir: &TempDir, padded: bool) -> (PathBuf, PathBuf) {
            let base = dir.0.join(if padded { "padded" } else { "ragged" });
            (base.join("ckpt"), base.join("experts.m3tis"))
        }

        fn load(&self, ctx: &Arc<CudaContext>, padded: bool, opts: &LoadOptions) -> (Qwen35MoeModel, Qwen35MoeState) {
            let (ckpt, pack) = Self::paths(&self.dir, padded);
            let (model, st) = Qwen35MoeModel::load(ctx, &ckpt, &pack, opts).unwrap();
            assert_eq!(model.moe.as_ref().unwrap().pool.is_ragged(), !padded);
            assert_eq!(model.cfg.codebook, if self.synth.mul1 { Codebook::Mul1 } else { Codebook::Mcg });
            assert_eq!(model.cfg.moe_intermediate_size, self.synth.inter);
            (model, st)
        }

        /// VRAM for `share` of the carved experts, RAM for all of them.
        fn tiered(&self, share: f64) -> LoadOptions {
            let bytes = fs::metadata(Self::paths(&self.dir, false).1).unwrap().len() as f64 / (1u64 << 30) as f64;
            let opts = synth_opts(DenseExl3Mode::Auto, false, None);
            LoadOptions { vram_gib: Some(share * bytes), ram_gib: 1.5 * bytes, ..opts }
        }
    }

    /// What loading reads from a carved pack before it needs a GPU.
    #[test]
    fn carved_pack_loads_its_codebook_and_widths() {
        for mul1 in [true, false] {
            let synth = SynthMoe { d: 128, inter: 1024, experts: 10, top_k: 4, mul1 };
            let carved = Carved::new(&format!("carved_cpu_{mul1}"), synth, carve(10));
            for padded in [false, true] {
                let (ckpt, pack) = Carved::paths(&carved.dir, padded);
                let st = SafetensorsIndex::open_dir(&ckpt).unwrap();
                let first = "model.layers.0.mlp.experts.0.gate_proj.suh";
                assert_eq!(st.tensors.contains_key(first), padded, "a pruned expert has no tensors");
                let cfg = Qwen35MoeConfig::from_checkpoint(&ckpt, &st).unwrap();
                assert_eq!(cfg.codebook, if mul1 { Codebook::Mul1 } else { Codebook::Mcg });
                let catalog = PackCatalog::open(&pack).unwrap();
                check_expert_widths(&pack, &catalog, &cfg).unwrap();
                let widths = catalog.exl3_inters(cfg.hidden_size, cfg.moe_intermediate_size).unwrap();
                let want = |key: usize| match carve(10)(key) {
                    own if own > 0 && padded => 1024,
                    own => own,
                };
                assert!(widths.iter().enumerate().all(|(key, &w)| w as usize == want(key)), "{widths:?}");

                // Block masks belong to packs whose experts were all cut the same way.
                let masks = Exl3BlockMap::path(&pack);
                fs::write(&masks, b"").unwrap();
                let checked = check_expert_widths(&pack, &catalog, &cfg).map_err(|e| e.kind());
                assert_eq!(checked, if padded { Ok(()) } else { Err(std::io::ErrorKind::Unsupported) });
                fs::remove_file(masks).unwrap();

                let narrow = Qwen35MoeConfig { moe_intermediate_size: 768, ..cfg };
                let err = check_expert_widths(&pack, &catalog, &narrow).unwrap_err();
                assert_eq!(err.kind(), std::io::ErrorKind::InvalidData, "wider than the config");
            }
        }
    }

    /// Carved experts give each layer the output of their zero-padded twins, up to the order `down` sums
    /// in: with every expert in VRAM (the fused route and the split one), from a pool that swaps, and
    /// through prefill waves (32 rows).
    #[test]
    fn gpu_qwen35_ragged_experts_match_zero_padded_twins() {
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let calls: Vec<(usize, usize, u64)> =
            (0..48).map(|i| (i % SynthMoe::LAYERS, [1, 5, 2, 8, 32, 3, 16, 9, 32][i % 9], 1 + i as u64)).collect();
        let run = |(model, st): &mut (Qwen35MoeModel, Qwen35MoeState)| -> Vec<Vec<u32>> {
            calls.iter().map(|&(l, rows, seed)| moe_layer_bits(model, st, l, rows, seed).unwrap().0).collect()
        };
        for mul1 in [true, false] {
            let synth = SynthMoe { d: 256, inter: 1024, experts: 40, top_k: 8, mul1 };
            let carved = Carved::new(&format!("ragged_twin_{mul1}"), synth, carve(40));
            let resident = synth_opts(DenseExl3Mode::Auto, false, None);
            let all_in_vram = |padded: bool, fused: bool| {
                let mut loaded = carved.load(&ctx, padded, &resident);
                assert!(loaded.0.all_experts_in_vram);
                (loaded.0.all_experts_in_vram, loaded.0.all_experts_in_vram_plus_ram) = (fused, true);
                run(&mut loaded)
            };
            // Golden reference: the zero-padded twin with every expert resident on Fast Path A.
            let want = all_in_vram(true, true);
            for fused in [true, false] {
                let got = all_in_vram(false, fused);
                let compare = |name: &str, got: &[Vec<u32>]| {
                    let mut close = Closeness::default();
                    got.iter().zip(&want).for_each(|(a, b)| close.add_bits(a, b));
                    println!("ragged vs padded, mul1={mul1} fused={fused} {name}: {close}");
                    assert!(close.rel_rms < 1e-5, "mul1={mul1} fused={fused} {name}: {close}");
                };
                compare("resident", &got);
                if fused {
                    continue;
                }
                for slot_combine in [true, false] {
                    let mut loaded = carved.load(&ctx, false, &carved.tiered(0.5));
                    assert!(!loaded.0.all_experts_in_vram && loaded.0.all_experts_in_vram_plus_ram);
                    (loaded.0.cpu_mul1, loaded.0.slot_combine) = (None, slot_combine);
                    let tiered = run(&mut loaded);
                    let stats = loaded.0.moe.as_ref().unwrap().pool.stats;
                    assert!(stats.vram_misses > 200 && stats.ram_to_vram_bytes > 0, "nothing was swapped");
                    compare(&format!("half in VRAM, slot_combine={slot_combine}"), &tiered);
                    // Summed slot by slot, the split between hits and misses leaves no trace.
                    let same = tiered.iter().zip(&got).zip(&calls).filter(|(_, c)| c.1 <= 16).all(|((a, b), _)| a == b);
                    assert!(same || !slot_combine, "a swap changed the bits of a decode or verify layer");
                }
            }
        }
    }

    /// A one-layer DFlash2 drafter with random weights for a model `d` wide.
    fn write_synth_dflash2(dir: &Path, d: usize) {
        const VOCAB: usize = SynthMoe::VOCAB;
        let (ff, rank, q, kv) = (2 * d, 32, 4 * 128, 128);
        fs::create_dir_all(dir).unwrap();
        let config = format!(
            r#"{{"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "hidden_size": {d},
                "intermediate_size": {ff}, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 128,
                "vocab_size": {VOCAB}, "sliding_window": 64, "layer_types": ["sliding_attention"],
                "dflash_config": {{"block_size": 8, "conv_group_size": 16, "mask_token_id": 62,
                    "selector_rank": {rank}, "target_layer_ids": [1, 3]}}}}"#
        );
        fs::write(dir.join("config.json"), config).unwrap();
        let mut st = StBuilder { headers: Vec::new(), data: Vec::new(), rng: 0x2f1a_5b2d };
        for norm in ["hidden_norm", "norm", "layers.0.input_layernorm", "layers.0.post_attention_layernorm"] {
            st.add_bf16(format!("{norm}.weight"), vec![d], 0.05, 1.0);
        }
        for norm in ["q_norm", "k_norm"] {
            st.add_bf16(format!("layers.0.self_attn.{norm}.weight"), vec![128], 0.05, 1.0);
        }
        for conv in ["attention_conv", "mlp_conv"] {
            st.add_bf16(format!("layers.0.{conv}.base_kernel"), vec![2, 2, d], 0.05, 0.5);
        }
        for (name, n, k) in [
            ("fc.weight", d, 2 * d),
            ("layers.0.attention_conv.kernel_projection.weight", 4 * (d / 16), d),
            ("layers.0.mlp_conv.kernel_projection.weight", 4 * (d / 16), d),
            ("layers.0.self_attn.q_proj.weight", q, d),
            ("layers.0.self_attn.k_proj.weight", kv, d),
            ("layers.0.self_attn.v_proj.weight", kv, d),
            ("layers.0.self_attn.o_proj.weight", d, q),
            ("layers.0.mlp.gate_proj.weight", ff, d),
            ("layers.0.mlp.up_proj.weight", ff, d),
            ("layers.0.mlp.down_proj.weight", d, ff),
            ("candidate_selector.hidden_projection.weight", rank, d),
            ("candidate_selector.predecessor_codebook", VOCAB, rank),
            ("candidate_selector.successor_codebook", VOCAB, rank),
        ] {
            st.add_bf16(name.to_owned(), vec![n, k], 0.05, 0.0);
        }
        st.write_to(&dir.join("model.safetensors"));
    }

    /// Greedy tokens of a carved model do not depend on how they are computed: one by one, in verify
    /// chunks, with a DFlash2 drafter, from a pool that swaps, replayed from graphs, or launched one by one.
    #[test]
    fn gpu_qwen35_ragged_greedy_matches_verify_and_graphs() {
        // Sixteen live experts per layer and all of them picked, so rounding cannot flip a routing choice.
        // Two carved width classes give 32 live experts per class across 4 layers (> PoolLayout's 16-slot
        // per-class VRAM floor), so `tiered(0.5)` genuinely puts half of each class in RAM.
        let synth = SynthMoe { d: 256, inter: 1024, experts: 20, top_k: 16, mul1: true };
        let carved = Carved::new("ragged_greedy", synth, |key| [0, 1024, 256, 1024, 256][(key % 20 + key / 20) % 5]);
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let opts = synth_opts(DenseExl3Mode::Auto, false, None);

        let (mut twin, mut twin_st) = carved.load(&ctx, true, &opts);
        let padded = synth_logits(&mut twin, &mut twin_st);
        drop((twin, twin_st));
        let (mut model, mut st) = carved.load(&ctx, false, &opts);
        assert!(model.all_experts_in_vram && model.graphs_enabled);
        let graphed = synth_logits(&mut model, &mut st);
        assert!(!st.decode_graphs.is_empty(), "no graph was captured");
        let eager = synth_logits_with(&mut model, &mut st, eager_step);
        assert!(graphed.iter().zip(&eager).all(|(a, b)| a.to_bits() == b.to_bits()), "graphs differ from eager execution");
        let scale = (padded.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / padded.len() as f64).sqrt();
        let apart = rms_diff(&graphed, &padded) / scale;
        println!("ragged vs padded logits: relative rms {apart:.2e}");
        assert!(apart < 1e-2, "{apart}");

        let argmax = |z: &[f32]| z.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as i32;
        let prompt: Vec<i32> = (0..12).map(|i| (i * 7 + 3) % 60).collect();
        let greedy = |model: &mut Qwen35MoeModel, st: &mut Qwen35MoeState, drafts: usize| {
            st.reset(&model.compute_stream).unwrap();
            let run = model
                .generate_stream(st, &prompt, &[], 48, drafts, 0.0, 0.0, 1.0, 42, ForwardOpts::default(), &mut |_| true)
                .unwrap();
            (run.generated_tokens, run.spec_stats)
        };
        let (tokens, _) = greedy(&mut model, &mut st, 0);
        assert!(tokens.len() > 8, "stopped after {} tokens", tokens.len());
        let drafter = carved.dir.0.join("drafter");
        write_synth_dflash2(&drafter, carved.synth.d);
        for (name, opts) in [("resident", opts), ("half in VRAM", carved.tiered(0.5))] {
            let opts = LoadOptions { drafter_dir: Some(drafter.clone()), ..opts };
            let (mut model, mut st) = carved.load(&ctx, false, &opts);
            assert_eq!(model.all_experts_in_vram, name == "resident");
            (model.cpu_mul1, model.slot_combine) = (None, true);
            assert_eq!(greedy(&mut model, &mut st, 0).0, tokens, "{name}");
            let (drafted, stats) = greedy(&mut model, &mut st, 7);
            println!("{name}: {} of {} drafts accepted in {} rounds", stats.total_accepted, stats.total_drafted, stats.rounds);
            assert!(stats.total_drafted > 0, "{name}: nothing was drafted");
            assert_eq!(drafted, tokens, "{name}: with drafts");
        }

        // The greedy tokens as drafts: every row of a verify chunk must predict the next one.
        for rows in 2..=8usize {
            st.reset(&model.compute_stream).unwrap();
            let first = model.prefill_cached(&mut st, &prompt, &[]).unwrap().0;
            assert_eq!(argmax(&first), tokens[0]);
            for (at, draft) in tokens[..tokens.len() - 1].chunks_exact(rows).enumerate() {
                let pos = st.pos;
                model.forward_chunk(&mut st, draft, pos, false, rows, false, false, ForwardOpts::default()).unwrap();
                model.compute_stream.synchronize().unwrap();
                let next: Vec<i32> =
                    st.h_logits.as_f32_mut()[..rows * SynthMoe::VOCAB].chunks_exact(SynthMoe::VOCAB).map(argmax).collect();
                assert_eq!(next, tokens[at * rows + 1..][..rows], "{rows} rows, chunk {at}");
                model.commit_verify(&mut st, draft).unwrap();
            }
        }
    }

    /// Prefix caches of differently carved packs in one directory: each finds its own prefixes only.
    #[test]
    fn gpu_qwen35_ragged_packs_do_not_share_prefixes() {
        let synth = || SynthMoe { d: 256, inter: 1024, experts: 20, top_k: 8, mul1: true };
        let a = Carved::new("ragged_prefix_a", synth(), carve(20));
        // The same experts are pruned, but two widths trade places.
        let b = Carved::new("ragged_prefix_b", synth(), |key| match carve(20)(key) {
            256 => 768,
            768 => 256,
            own => own,
        });
        let store = TempDir::new("ragged_prefix_store");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&store.0, fs::Permissions::from_mode(0o700)).unwrap();
        }
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let opts = LoadOptions { prefix_cache_dir: Some(store.0.clone()), ..synth_opts(DenseExl3Mode::Auto, false, None) };
        let prompt: Vec<i32> = (0..24).map(|i| (i * 11 + 5) % 60).collect();
        let mut seen: HashMap<(usize, bool), (u64, Vec<f32>)> = HashMap::new();
        for round in 0..2 {
            for (i, carved) in [&a, &b].into_iter().enumerate() {
                for padded in [false, true] {
                    let (mut model, mut st) = carved.load(&ctx, padded, &opts);
                    let print = st.prefix_disk.as_ref().expect("prefix cache").fingerprint();
                    let (logits, cached, from_disk) = model.prefill_cached(&mut st, &prompt, &[]).unwrap();
                    let what = format!("pack {i} padded={padded} round {round}");
                    assert_eq!((cached, from_disk), if round == 0 { (0, false) } else { (prompt.len(), true) }, "{what}");
                    if round == 0 {
                        assert!(seen.values().all(|(other, _)| *other != print), "{what} shares a fingerprint");
                        seen.insert((i, padded), (print, logits));
                    } else {
                        assert!(seen[&(i, padded)] == (print, logits), "{what} restored something else");
                    }
                }
            }
        }

        // Scales of another carving have other lengths, so the wrong checkpoint cannot load.
        let (ckpt, pack) = (Carved::paths(&a.dir, false).0, Carved::paths(&b.dir, false).1);
        let err = Qwen35MoeModel::load(&ctx, &ckpt, &pack, &opts).err().expect("mismatched carvings loaded").to_string();
        println!("mismatched carvings: {err}");
    }

    /// The CPU runs carved 3 and 4 bpw experts of verify layers: outputs within rounding of the GPU's, and
    /// the same bits in every layer it takes no part in.
    #[test]
    fn gpu_qwen35_ragged_cpu_hybrid_matches_gpu() {
        let synth = SynthMoe { d: 1024, inter: 1024, experts: 40, top_k: 8, mul1: true };
        let carved = Carved::new("ragged_hybrid", synth, carve(40));
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let calls: Vec<(usize, usize, u64)> =
            (0..160).map(|i| (i % SynthMoe::LAYERS, [5, 1, 8, 2, 5, 3, 8, 1, 16][i % 9], 1 + i as u64)).collect();
        let run = |share: Option<&str>| {
            let (mut model, mut st) = carved.load(&ctx, false, &carved.tiered(0.4));
            assert!(!model.all_experts_in_vram && model.all_experts_in_vram_plus_ram);
            (model.slot_combine, model.copies_first) = (true, true);
            model.cpu_mul1 = share.and_then(|share| cpu_route(&model, &[("M3TIS_CPU_MUL1_SHARE", share)]));
            assert_eq!(model.cpu_mul1.is_some(), share.is_some());
            let out: Vec<_> =
                calls.iter().map(|&(l, rows, seed)| moe_layer_bits(&mut model, &mut st, l, rows, seed).unwrap()).collect();
            (out, model.moe.as_ref().unwrap().pool.stats)
        };
        let (gpu, _) = run(None);
        for share in ["0.45", "1"] {
            let (hybrid, stats) = run(Some(share));
            let (mut close, mut layers) = (Closeness::default(), 0);
            for (i, ((got, split), (want, _))) in hybrid.iter().zip(&gpu).enumerate() {
                if split.cpu == 0 {
                    assert!(got == want, "layer {i} did not use the CPU and must be exact");
                } else {
                    close.add_bits(got, want);
                    layers += 1;
                }
            }
            println!("share {share}: {} experts of {layers} layers on the CPU, {close}", stats.cpu_hits);
            assert!(layers > 40 && close.rel_rms < 1e-3 && close.min_cos > 0.999_999);
        }
    }

    /// A warm load from the weight cache gives the bits of a cold one for merged LoRA, EXL3
    /// side-branches and full overrides, and no two of these setups share a cache entry.
    #[test]
    fn gpu_qwen35_weight_cache_keeps_lora_setups_apart() {
        use std::os::unix::fs::MetadataExt;

        let dir = TempDir::new("lora_cache");
        let (ckpt, pack) = (dir.0.join("ckpt"), dir.0.join("experts.m3tis"));
        fs::create_dir_all(&ckpt).unwrap();
        let synth = SynthMoe { d: 256, inter: 256, experts: 48, top_k: 4, mul1: true };
        synth.write_ckpt_dense(&ckpt, Some(12));
        synth.write_pack(&pack, |_| 3);
        let mut pairs: Vec<_> = synth.projections().into_iter().map(|(m, n, k)| (m, n, k, 16)).collect();
        pairs.push(("lm_head".to_owned(), SynthMoe::VOCAB, synth.d, 8));
        let full = |seed: u64| -> Vec<(String, Vec<usize>, Vec<f32>)> {
            let mut rng = StBuilder { headers: Vec::new(), data: Vec::new(), rng: seed };
            [("gate", synth.experts), ("shared_expert_gate", 1)]
                .into_iter()
                .map(|(name, n)| {
                    let vals = (0..n * synth.d).map(|_| rng.next_f32() * 0.25).collect();
                    (format!("model.layers.1.mlp.{name}.weight"), vec![n, synth.d], vals)
                })
                .collect()
        };
        let adapter = |name: &str, pairs: &[(String, usize, usize, usize)], full: &[(String, Vec<usize>, Vec<f32>)]| {
            let path = dir.0.join(name);
            write_peft(&path, pairs, 0.04, full);
            path
        };
        let lora = adapter("lora", &pairs, &[]);
        let both = adapter("both", &pairs, &full(1));
        let both2 = adapter("both2", &pairs, &full(2));
        let routers = adapter("routers", &[], &full(1));

        use DenseExl3Mode::{Auto, Force, Off};
        // `(what, dense EXL3 mode, pack Q4, adapter)`. The checkpoint's 6-bit EXL3 is above what
        // `Auto` keeps native, so `Auto` merges into Q4.
        let setups: [(&str, DenseExl3Mode, bool, Option<&Path>); 11] = [
            ("exl3", Force, false, None),
            ("exl3 + lora", Force, false, Some(&lora)),
            ("exl3 + lora + routers", Force, false, Some(&both)),
            ("exl3 + lora + other routers", Force, false, Some(&both2)),
            ("exl3 + routers", Force, false, Some(&routers)),
            ("bf16", Off, false, None),
            ("bf16 + lora", Off, false, Some(&lora)),
            ("bf16 + lora + routers", Off, false, Some(&both)),
            ("q4", Auto, true, None),
            ("q4 + lora", Auto, true, Some(&lora)),
            ("q4 + lora + routers", Auto, true, Some(&both)),
        ];
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let (weights, prefixes) = (dir.0.join("weights"), dir.0.join("prefixes"));
        let entries = || -> BTreeMap<String, u64> {
            let Ok(files) = fs::read_dir(&weights) else { return BTreeMap::new() };
            files
                .map(|f| f.unwrap())
                .filter(|f| f.metadata().unwrap().len() > 0)
                .map(|f| (f.file_name().into_string().unwrap(), f.metadata().unwrap().ino()))
                .collect()
        };
        let run = |i: usize, cached: bool| -> (Vec<f32>, usize, Option<u64>) {
            let (_, mode, q4, lora) = setups[i];
            let mut opts = synth_opts(mode, q4, lora);
            if cached {
                opts.weight_cache_dir = Some(weights.clone());
                opts.prefix_cache_dir = Some(prefixes.clone());
            }
            let (mut model, mut st) = Qwen35MoeModel::load(&ctx, &ckpt, &pack, &opts).unwrap();
            let prefix = st.prefix_disk.take().map(|disk| disk.fingerprint());
            let native = dense_weights(&model).iter().all(|w| w.exl3_stats().0 > 0);
            assert_eq!(native, mode == Force, "{}", setups[i].0);
            (synth_logits(&mut model, &mut st), model.lora_applied, prefix)
        };
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());

        let truth: Vec<_> = (0..setups.len()).map(|i| run(i, false)).collect();
        let mut prefix_fps = HashSet::new();
        for (i, (what, _, _, lora)) in setups.iter().enumerate() {
            let before = entries();
            let (logits, modules, prefix) = run(i, true);
            assert_eq!(entries().len(), before.len() + 1, "{what}: did not get its own cache entry");
            assert!(same(&logits, &truth[i].0), "{what}: cold load differs from a load without a cache");
            assert_eq!((modules, modules > 0), (truth[i].1, lora.is_some()), "{what}");
            assert!(prefix_fps.insert(prefix.expect("prefix cache")), "{what}: shares a prefix fingerprint");
        }
        let saved = entries();
        for (i, (what, ..)) in setups.iter().enumerate() {
            let (logits, modules, prefix) = run(i, true);
            assert!(same(&logits, &truth[i].0), "{what}: warm load differs from the cold one");
            assert_eq!(modules, truth[i].1, "{what}");
            assert!(!prefix_fps.insert(prefix.expect("prefix cache")), "{what}: warm load has a new prefix fingerprint");
        }
        // Rebuilding a rejected entry would have replaced its file.
        assert!(entries() == saved, "a warm load missed the cache");

        for i in 0..setups.len() {
            for j in 0..i {
                assert!(!same(&truth[i].0, &truth[j].0), "{} and {} have the same logits", setups[i].0, setups[j].0);
            }
        }
        // Merged and side-branch LoRA agree, so neither load applied it twice or not at all.
        let dist = |a: usize, b: usize| rms_diff(&truth[a].0, &truth[b].0);
        for (merged, side, plain) in [(6, 1, 0), (7, 2, 0)] {
            let (apart, effect) = (dist(merged, side), dist(side, plain));
            println!("{} vs {}: {apart:.4}, effect {effect:.4}", setups[merged].0, setups[side].0);
            assert!(apart * 10.0 < effect, "{}: {apart} from {}, effect {effect}", setups[merged].0, setups[side].0);
        }
    }
}
