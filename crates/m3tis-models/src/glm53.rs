//! Clean-room GLM-5.3-Flash (320B-A18B EXL3) forward pass for M3TiS.
//!
//! Architecture highlights:
//! - 45 layers (`hidden=4096`, `vocab=154880`, `hc_mult=4`, `sinkhorn=20`, `swiglu_limit=10.0`).
//! - 34 KDA linear-attention layers (`l % 4 != 3`, 64 heads x 128 dim, 4-tap conv1d + delta-rule).
//! - 11 DSA/MLA latent-attention layers (`l % 4 == 3`, 64 heads, `q_lora=1536`, `kv_lora=512`, `qk_nope=256`, `dv=256`).
//! - 3 Dense MLP layers (`0..3`, `inter=12288`) + 42 MoE layers (`3..45`, `288` EXL3 routed experts, `top_k=8`, `shared_inter=2048`).
//!
//! Memory engineering:
//! - `embed_tokens` (`1.18 GiB`) lives in pinned Host RAM (0 VRAM; 8 KiB HtoD per token).
//! - Large dense/attention/shared/`lm_head` matrices pack on-GPU to affine Q4 (`gs=64`) using a single
//!   reusable 136 MiB staging buffer, fitting the entire 320B non-routed backbone in ~5.1 GiB VRAM!
//! - Remaining VRAM is automatically handed to `TieredExpertPool` (~1,000–1,300 VRAM expert slots on RTX 3090),
//!   backed by Scan-Resistant 2Q/LFU Pinned RAM and dual-ring `io_uring` NVMe with Lever 2 speculative prefetch.

use crate::dflash2::{DFlash2Drafter, DraftTree, DF_BLOCK, tap_slot_for_layer};
use crate::weight_patch::{patch_device_bf16, patch_device_f32, patch_q3_weight, patch_q4_weight, read_bf16};
use crate::wsp_probe::{MoeRowProbe, WspProbe};
use crate::prefix_disk::{
    digest_pack_identity, fnv1a_u64, max_bytes_from_gib, read_blob, read_f32_vec, read_i64_le,
    read_u32_le, read_u8, write_blob, write_f32_slice, write_i64_le, write_u32_le, write_u8,
    DiskEngineKind, DiskPrefixMeta, DiskPrefixStore, PayloadReader, MAX_DISK_BLOB_BYTES,
};
use crate::weight_cache::{
    compute_weight_fingerprint, is_cache_data_error, WeightCacheReader, WeightCacheStore,
    WeightCacheWriter,
};
use crate::StagingFence;
use m3tis_cache::cpu_exl3::{CpuExl3Engine, CpuExl3ExpertJob, MAX_CPU_JOB_ROWS};
use m3tis_cache::scales::{Exl3ScaleBank, PF_SCALE_SLOTS};
use m3tis_cache::{EvictionPolicy, PF_WAVE_SLOTS, PoolStats, TieredExpertPool};
use m3tis_cuda::dice::{dice_sample_host_f32, DiceOpsKernels};
use m3tis_cuda::exl3::{Codebook, Exl3ExpertsView, Exl3MoeKernels, Exl3MoeScratch, Exl3PrefillScratch, InputDType};
use m3tis_cuda::glm_ops::GlmOpsKernels;
use m3tis_cuda::linear::{LinearKernels, Q3Weight, Q4Weight};
use m3tis_cuda::{
    CuDevicePtr, CudaContext, CudaGraphExec, DeviceBuf, Event, PinnedHostBuf, RouterRemapKernels,
    Stream,
};
use m3tis_format::safetensors::SafetensorsIndex;
use m3tis_format::weight_patch::{PatchOp, PatchTracker, WeightPatch, sha256_hex};
use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const PREFIX: &str = "model.language_model.";

#[derive(Debug, Clone, Copy)]
pub struct Glm53Config {
    pub num_layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: i32,
    pub rms_eps: f32,
    pub kda_heads: usize,
    pub kda_dim: usize,
    pub kda_lower: f32,
    pub mla_heads: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub dv: usize,
    pub dense_inter: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub routed_scale: f32,
    pub swiglu_limit: f32,
    pub eos_tokens: [i32; 3],
}

impl Default for Glm53Config {
    fn default() -> Self {
        Self {
            num_layers: 45,
            hidden: 4096,
            vocab: 154880,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_sinkhorn_iters: 20,
            rms_eps: 1e-5,
            kda_heads: 64,
            kda_dim: 128,
            kda_lower: -5.0,
            mla_heads: 64,
            q_lora: 1536,
            kv_lora: 512,
            qk_nope: 256,
            dv: 256,
            dense_inter: 12288,
            moe_inter: 2048,
            shared_inter: 2048,
            num_experts: 288,
            top_k: 8,
            routed_scale: 2.5,
            swiglu_limit: 10.0,
            eos_tokens: [154820, 154827, 154829],
        }
    }
}

impl Glm53Config {
    pub(crate) fn block_map(&self, path: &Path, cat: &m3tis_format::PackCatalog)
        -> std::io::Result<Option<m3tis_format::Exl3BlockMap>>
    {
        let map = m3tis_format::Exl3BlockMap::for_pack(path, cat, self.hidden, self.moe_inter)?;
        if map.is_none() && cat.entries.iter().filter(|e| !e.is_pruned()).any(|e| {
            e.components.iter().any(|c| c.len != self.hidden / 16 * self.moe_inter * c.k2 as usize)
        }) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                "GLM-5.3 routed width mismatch, check for a missing .blocks sidecar"));
        }
        Ok(map)
    }

    #[inline]
    pub fn is_mla(&self, layer: usize) -> bool {
        layer % 4 == 3
    }

    #[inline]
    pub fn is_moe(&self, layer: usize) -> bool {
        layer >= 3
    }

    #[inline]
    pub fn kda_layers(&self) -> usize {
        (0..self.num_layers).filter(|&l| !self.is_mla(l)).count()
    }

    #[inline]
    pub fn mla_layers(&self) -> usize {
        (0..self.num_layers).filter(|&l| self.is_mla(l)).count()
    }

    #[inline]
    pub fn moe_layers(&self) -> usize {
        (0..self.num_layers).filter(|&l| self.is_moe(l)).count()
    }

    #[inline]
    pub fn kda_conv_c(&self) -> usize {
        3 * self.kda_heads * self.kda_dim
    }

    #[inline]
    pub fn kda_p_stride(&self) -> usize {
        self.kda_conv_c() + 2 * self.kda_dim + self.kda_heads
    }

    #[inline]
    pub fn kda_b_off(&self) -> usize {
        self.kda_conv_c() + 2 * self.kda_dim
    }
}

/// Control how native EXL3 dense linear tensors (`.trellis` + `.suh` + `.svh`) are executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseExl3Mode {
    /// Execute native EXL3 directly on GPU when `bits <= 4` and no LoRA modifies the tensor
    /// (smaller than 4.5 bpw Q4, zero cold repack, full trellis fidelity).
    Auto,
    /// Execute native EXL3 directly on GPU for all bitwidths `1..=8` when no LoRA modifies the tensor.
    Force,
    /// Always dequantize EXL3 dense tensors and repack to Q4/Q3/BF16.
    Off,
}

impl DenseExl3Mode {
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Force => 1,
            Self::Off => 2,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Force => "force",
            Self::Off => "off",
        }
    }
}

/// Test-time MoE Top-K norm calibration ("Watch Your Norms", arXiv:2612.13386 Eq. 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeTopkNormCalibration {
    /// Standard post-selection renormalization (`sum(topk_weights) == 1`).
    #[default]
    None,
    /// Per-token probability mass calibration: multiplies renormalized top-`r` weights by
    /// `mass_r / mass_{k_train}`, equivalently normalizing selected probabilities by the
    /// original top-`k_train` softmax mass (`p_i / sum_{j in top-k_train} p_j`).
    TokenAlpha,
}

impl MoeTopkNormCalibration {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "token_alpha" | "token-alpha" => Ok(Self::TokenAlpha),
            other => Err(format!(
                "invalid --moe-topk-norm-calibration '{other}' (expected none|token_alpha)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::TokenAlpha => "token_alpha",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Glm53LoadOptions {
    pub dsa_selector: crate::engine::DsaSelectorMode,
    /// Zero chooses 24,576 visible token keys or 49,152 pooled keys.
    pub dsa_min_keys: usize,
    /// Optional M3TISPAT-v1 edits applied after loading or caching clean weights.
    pub weight_patch_path: Option<PathBuf>,
    /// Pack large dense/attention/shared linears to on-GPU affine Q4 (`gs=64`).
    pub pack_dense_q4: bool,
    /// Pack large dense/attention/shared linears to on-GPU affine Q3 (`gs=64`, 3.50 bpw -> frees ~940 MiB VRAM & -22% dense HBM!).
    pub pack_dense_q3: bool,
    /// Selective Q3: keep sensitive Dense Layers 0..2 + MLA q_a/kv_a + lm_head in Q4, pack MoE-layer KDA/MLA/shared in Q3 (~810 MiB VRAM freed, 0 syntax loss!).
    pub pack_dense_q3_moe: bool,
    /// Pack `lm_head` to on-GPU affine Q4 (`gs=64`) (saves 912 MiB VRAM).
    pub pack_head_q4: bool,
    /// Direct `cp.async` EXL3 dense execution mode (`Auto` = `bits <= 4` without LoRA, `Force` = all bitwidths, `Off` = repack).
    pub dense_exl3: DenseExl3Mode,
    /// Optional persistent NVMe directory for pre-packed `M3TISWGT` v1 dense weight caches (`None` = disabled).
    pub weight_cache_dir: Option<PathBuf>,
    /// Maximum disk quota (GiB) for `weight_cache_dir` before LRU eviction (default `32.0` GiB).
    pub weight_cache_max_gib: f64,
    /// Explicit Tier-1 VRAM budget for expert slabs (GiB); `None` auto-sizes leaving `vram_headroom_gib`.
    pub vram_gib: Option<f64>,
    /// VRAM headroom (GiB) kept free when auto-sizing expert VRAM slots.
    pub vram_headroom_gib: f64,
    /// Tier-2 Pinned Host RAM budget for expert slabs (GiB). Keep <= 20 GiB on 64 GiB hosts!
    pub ram_gib: f64,
    /// Eviction policy for Tier-2 RAM cache (`TwoQLfu` recommended).
    pub ram_policy: EvictionPolicy,
    /// Enable `io_uring` `SQPOLL` kernel polling if available.
    pub sqpoll: bool,
    /// Default EXL3 half-bit width (`6` = 3.0bpw).
    pub exl3_k2: i32,
    /// Max context window for MLA latent KV ring buffer.
    pub max_ctx: usize,
    /// Symmetric per-token INT8 latent KV cache (`516 B/tok` vs `1024 B/tok` -> 2x smaller KV VRAM & HBM BW!).
    pub kv_int8: bool,
    /// Shared Tiered KV Cache config (BF16 sinks + compressed cold archive + BF16 hot sliding window)
    /// for global-attention layers across Inkling-2-Mini, Qwen3.5-MoE, Qwen3.8, and LFM2.5.
    pub tiered_kv: m3tis_cuda::tiered_kv::TieredKvConfig,
    /// Qwen4 shared VRAM budget for NVMe-backed FP16 KV (MiB). Zero disables paging.
    pub kv_offload_mib: usize,
    /// Owner-only backing directory for paged KV.
    pub kv_offload_dir: Option<PathBuf>,
    /// Max rows per forward chunk (prefill chunks automatically split to this size).
    pub max_chunk_rows: usize,
    /// Milestone 5B Expert-Major Streaming Prefill super-batch size (`0` = legacy chunk-16 prefill;
    /// default `1024` streams each layer's cold experts ONCE in sequential NVMe offset order with zero cache eviction!).
    pub prefill_batch: usize,
    /// Optional DFlash2 speculative drafter directory (`GLM-5.3-Flash-DFlash2`).
    pub drafter_dir: Option<PathBuf>,
    /// Disable built-in/in-checkpoint drafter allocation (e.g. Flash-Next MTP) before model load.
    pub disable_drafter: bool,
    /// Optional PEFT LoRA adapter directory (`adapter_config.json` + `adapter_model.safetensors`)
    /// fused directly into BF16 dense weights on GPU at load time (zero runtime overhead).
    pub lora_dir: Option<PathBuf>,
    /// Optional SoloSpec self-speculative draft-only LoRA adapter directory (`adapter_config.json`
    /// + `adapter_model.safetensors`, applied unmerged during bidirectional draft passes only).
    pub solospec_dir: Option<PathBuf>,
    /// Optional Block-Exit Ark-GDN side-adapter directory (`adapter_config.json` + `ark_gdn_adapter.safetensors`).
    pub ark_gdn_dir: Option<PathBuf>,
    /// Runtime multiplier applied to learned Block-Exit Ark-GDN router thresholds (`1.0` = default trained budget;
    /// meaningful for positive learned thresholds).
    pub ark_gdn_threshold_scale: f32,
    /// Minimum sequence position before Block-Exit Ark-GDN may evict tokens from global KV to GDN state.
    /// Any exiting block with `j_evict < ark_gdn_min_evict_pos` stays verbatim in global KV while still
    /// updating causal router statistics (`0` = disabled / pure learned routing).
    pub ark_gdn_min_evict_pos: usize,
    /// Optional test-time MoE active expert count override (`1..=16`; `None` = checkpoint `num_experts_per_tok`).
    pub moe_top_k: Option<usize>,
    /// Test-time MoE Top-K norm calibration mode (`None` = standard renormalization; `TokenAlpha` = Eq. 4 mass ratio).
    pub moe_topk_norm_calibration: MoeTopkNormCalibration,
    /// Pack DFlash2 drafter linears to Q4 (`gs=64`, ~650 MiB VRAM vs ~2.2 GiB BF16).
    pub pack_drafter_q4: bool,
    /// Pack DFlash2 drafter linears to Q3 (`gs=64`, ~505 MiB VRAM -> +20 VRAM experts & -22% draft HBM, 100% lossless!).
    pub pack_drafter_q3: bool,
    /// Number of host-RAM multi-turn prefix KV/KDA snapshots to retain (`0` disables prefix caching).
    pub prefix_cache_slots: usize,
    /// Optional persistent NVMe directory for cross-restart `M3TISPFX1` prefix snapshots (`None` = RAM-only).
    pub prefix_cache_dir: Option<PathBuf>,
    /// External DeepSeek-V4.1 Engram table shards.
    pub engram_dir: Option<PathBuf>,
    /// Maximum disk quota (GiB) for `prefix_cache_dir` before LRU eviction (default `8.0` GiB).
    pub prefix_cache_max_gib: f64,
    /// Boot-time VRAM Pre-Warming: stream top Zipf experts from `.m3tis` into VRAM at load (~2s) to eliminate cold start.
    pub prewarm_vram: bool,
    /// When `prewarm_vram` is true, also prefill the compact cold 2b VRAM slab (fills 100% of VRAM slots).
    pub prewarm_cold: bool,
    /// When `prewarm_vram` is true, also stream the next exclusive Zipf tier into Tier-2 Pinned RAM (0 duplication!).
    pub prewarm_ram: bool,
}

impl Default for Glm53LoadOptions {
    fn default() -> Self {
        Self {
            dsa_selector: Default::default(),
            dsa_min_keys: 0,
            weight_patch_path: None,
            pack_dense_q4: true,
            pack_dense_q3: false,
            pack_dense_q3_moe: false,
            pack_head_q4: true,
            dense_exl3: DenseExl3Mode::Auto,
            weight_cache_dir: None,
            weight_cache_max_gib: 32.0,
            vram_gib: None,
            vram_headroom_gib: 0.50,
            ram_gib: 18.0,
            ram_policy: EvictionPolicy::TwoQLfu,
            sqpoll: false,
            exl3_k2: 6,
            max_ctx: 2048,
            kv_int8: false,
            tiered_kv: m3tis_cuda::tiered_kv::TieredKvConfig::default(),
            kv_offload_mib: 0,
            kv_offload_dir: None,
            max_chunk_rows: 64,
            prefill_batch: 2048,
            drafter_dir: None,
            disable_drafter: false,
            lora_dir: None,
            solospec_dir: None,
            ark_gdn_dir: None,
            ark_gdn_threshold_scale: 1.0,
            ark_gdn_min_evict_pos: 0,
            moe_top_k: None,
            moe_topk_norm_calibration: MoeTopkNormCalibration::None,
            pack_drafter_q4: true,
            pack_drafter_q3: false,
            prefix_cache_slots: 4,
            prefix_cache_dir: None,
            engram_dir: None,
            prefix_cache_max_gib: 8.0,
            prewarm_vram: false,
            prewarm_cold: true,
            prewarm_ram: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ForwardOpts {
    /// Lever 2 speculative next-layer prefetch count (`0` = off, `1..8` experts).
    pub spec_prefetch_p: usize,
    /// Lever 2 lookahead depth (`1` = layer L+1 only, `2` = layers L+1 and L+2).
    pub lookahead_depth: usize,
    /// Lever 4 DynTopK cumulative probability mass (`0.0` = exact top-8, `0.80` = ~5.6 avg experts).
    pub dyn_topk_mass: f32,
    /// Lever 4 DynTopK minimum kept experts (`4` recommended when `dyn_topk_mass > 0`).
    pub dyn_topk_min_k: usize,
    /// Residency-aware router tail tiebreak bonus for VRAM-resident experts (`0.0` = off; e.g. `0.03..0.06`).
    pub residency_bias: f32,
    /// Primary ranks `0..residency_strict_k` never apply `residency_bias`.
    pub residency_strict_k: usize,
    /// Never-Stall tail cap (`0` = fetch all `top_k`; `1..top_k` = only stall NVMe for ranks `< nvme_strict_k`,
    /// while using all VRAM/RAM hits for tail ranks and renormalizing skipped cold tail misses on GPU!).
    pub nvme_strict_k: usize,
    /// Entropy-adaptive Residency-Covered NVMe Mass Gate (`0.0` = disabled; e.g. `0.65..0.75` = only fetch
    /// cold experts from NVMe when VRAM+RAM residents cover `< nvme_mass` of this token's routed weight!).
    pub nvme_mass: f32,
    /// Speculative-Row NVMe Gating (`0` = strict `nvme_strict_k` on all verify rows; `1` = strict Rank-0 on
    /// committed Row 0 while speculative draft rows `r >= 1` always use VRAM+RAM Rank-0 and only stall NVMe
    /// if VRAM+RAM cover `< nvme_mass`!; `2` = strict on Rows 0..1, gated on `r >= 2`).
    pub nvme_tail_row: usize,
    /// 100% Lossless Mid-Forward Speculative Prefix Pruning (`0` = off; `R >= 1` = if any draft row `r >= R`
    /// would stall on a cold NVMe read at any layer, immediately truncate the verify batch to `rows = r`
    /// for the rest of the forward pass -> 0 cold-tail NVMe stalls, 0 wasted compute, 100% exact committed tokens!).
    pub nvme_prune_row: usize,
    /// Confidence-Gated 100% Lossless Mid-Forward NVMe Prefix Pruning (`0.0` = off; e.g. `0.35..0.55` = if any
    /// speculative tail row `r >= 2` with cumulative DFlash2 probability `< nvme_prune_prob` would stall on a
    /// cold NVMe read at any layer, immediately truncate `rows` to `r` -> keeps full 5-7 tok/rd on confident
    /// code while slashing wasted NVMe reads on uncertain speculative tails with ZERO quality loss!).
    pub nvme_prune_prob: f32,
    /// Self-Healing Zero-Sync Warp Streaming floor (`0.0` = off; e.g. `0.25` = run all 45 layers with 0 CPU-GPU
    /// syncs and 0 I/O stalls while asynchronously warming RAM->VRAM + NVMe->RAM in the background; if >= 6 layers
    /// drop below `zero_stall_mass` VRAM coverage, automatically triggers 1 sync heal step).
    pub zero_stall_mass: f32,
    /// Zero-NVMe Resident-Only Self-Speculation draft length (`0` = off, `1..=7` = 100% lossless exact self-spec!).
    pub self_spec_k: usize,
    /// Confidence gate for lossless self-speculation (`0.0` = always draft full `self_spec_k`; e.g. `0.70` stops
    /// drafting early when `DraftResident` top-1 softmax probability drops below threshold).
    pub self_spec_conf: f32,
    /// Hybrid CPU-GPU Tier-2 RAM Expert Offload cap (`0` = pure GPU, `1..=8` = execute up to N RAM-hit experts
    /// asynchronously on host AVX2+FMA+F16C threads concurrently with NVMe + RTX 3090, 0 PCIe / 0 VRAM eviction!).
    pub cpu_hybrid_max: usize,
    /// When true, offload RAM-hit experts to CPU even on 0-NVMe/1-RAM-hit layers; when false (default), uses
    /// cost-aware overlap (offloads when layer has >=1 cold NVMe miss OR >=2 RAM hits).
    pub cpu_hybrid_always: bool,
    /// Online Auto-Adaptive DFlash2 Controller: dynamically throttles drafts on low-acceptance creative prose
    /// (falling back to 35 tok/s serial while keeping DFlash2 KV synced!) and ramps back to full drafts on code/JSON.
    pub adaptive_draft: bool,
    /// Milestone 8: Zero-extra-GPU-pass 2-Branch DFlash2 Speculative Tree Verification (100% lossless greedy parity!).
    pub tree_verify: bool,
    /// Cumulative MTP `p_max` early-stop threshold (`0.0` = disabled; overridable via `M3TIS_MTP_TAU`).
    pub mtp_tau: f32,
}

impl ForwardOpts {
    /// Returns `true` when MoE routing uses exact top-k experts with zero approximation
    /// (no DynTopK pruning, no residency bias, no NVMe mass/tail skipping, and no zero-stall warp mode).
    #[inline]
    pub fn is_exact_routing(&self, top_k: usize) -> bool {
        !(self.dyn_topk_mass > 0.0
            || self.residency_bias > 0.0
            || (self.nvme_strict_k > 0 && self.nvme_strict_k < top_k)
            || self.nvme_mass > 0.0
            || self.zero_stall_mass > 0.0)
    }
}

impl Default for ForwardOpts {
    fn default() -> Self {
        Self {
            spec_prefetch_p: 4,
            lookahead_depth: 1,
            dyn_topk_mass: 0.0,
            dyn_topk_min_k: 4,
            residency_bias: 0.0,
            residency_strict_k: 3,
            nvme_strict_k: 0,
            nvme_mass: 0.0,
            nvme_tail_row: 0,
            nvme_prune_row: 0,
            nvme_prune_prob: 0.0,
            zero_stall_mass: 0.0,
            self_spec_k: 0,
            self_spec_conf: 0.70,
            cpu_hybrid_max: 0,
            cpu_hybrid_always: false,
            adaptive_draft: false,
            tree_verify: true,
            mtp_tau: 0.0,
        }
    }
}

enum LinearWeight {
    Q4(Q4Weight),
    Q3(Q3Weight),
    Bf16 { buf: DeviceBuf, n: usize, k: usize },
}

impl LinearWeight {
    fn vram_bytes(&self) -> usize {
        match self {
            LinearWeight::Q4(q) => q.vram_bytes(),
            LinearWeight::Q3(q) => q.vram_bytes(),
            LinearWeight::Bf16 { buf, .. } => buf.len(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply(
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
            LinearWeight::Q4(q) => {
                lin.linear_q4(stream, x_ptr, x_stride, q, out_ptr, out_stride, rows, out_f32)
            }
            LinearWeight::Q3(q) => {
                lin.linear_q3(stream, x_ptr, x_stride, q, out_ptr, out_stride, rows, out_f32)
            }
            LinearWeight::Bf16 { buf, n, k } => lin.linear_bf16(
                stream,
                x_ptr,
                x_stride,
                buf.ptr(),
                out_ptr,
                out_stride,
                rows,
                *n,
                *k,
                out_f32,
            ),
        }
    }
}

struct HcWeights {
    fn_w: DeviceBuf,  // [24, 16384] bf16
    base: DeviceBuf,  // [24] f32
    scale: DeviceBuf, // [3] f32
}

impl HcWeights {
    fn vram_bytes(&self) -> usize {
        self.fn_w.len() + self.base.len() + self.scale.len()
    }
}

struct KdaWeights {
    qkv_proj: LinearWeight, // fused [q; k; v] = [24576, 4096] (1 launch instead of 3!)
    fgb_proj: DeviceBuf,    // fused [f_a (128); g_a (128); b (64)] = [320, 4096] bf16
    f_b_proj: DeviceBuf,    // [8192, 128] bf16
    g_b_proj: DeviceBuf,    // [8192, 128] bf16
    o_proj: LinearWeight,   // [4096, 8192]
    conv_w: DeviceBuf,      // [24576, 4] f32
    a_log: DeviceBuf,       // [64] f32
    dt_bias: DeviceBuf,     // [8192] f32
    o_norm: DeviceBuf,      // [128] bf16
}

impl KdaWeights {
    fn vram_bytes(&self) -> usize {
        self.qkv_proj.vram_bytes()
            + self.fgb_proj.len()
            + self.f_b_proj.len()
            + self.g_b_proj.len()
            + self.o_proj.vram_bytes()
            + self.conv_w.len()
            + self.a_log.len()
            + self.dt_bias.len()
            + self.o_norm.len()
    }
}

pub const DSA_HEADS: usize = 32;
pub const DSA_DIM: usize = 128;
pub const DSA_KPOOL: usize = 4;
pub const DSA_TOPK_POOLS: usize = 512;
pub const DSA_WIDTH: usize = DSA_TOPK_POOLS * DSA_KPOOL + (DSA_KPOOL - 1); // 2051
pub const DSA_TOKEN_STRIDE: usize = DSA_TOPK_POOLS * DSA_KPOOL + 16; // 2064 (room for 3 trunk tail + Branch B tokens)

struct DsaIndexerWeights {
    wk: DeviceBuf,       // [128, 4096] bf16
    w_proj: DeviceBuf,   // [32, 4096] bf16
    gate: DeviceBuf,     // [128, 4096] bf16
    k_norm_w: DeviceBuf, // [128] bf16
    k_norm_b: DeviceBuf, // [128] bf16
    ape: DeviceBuf,      // [4, 128] bf16
    wq_b: LinearWeight,  // [4096, 1536] Q4 or bf16
}

impl DsaIndexerWeights {
    fn vram_bytes(&self) -> usize {
        self.wk.len()
            + self.w_proj.len()
            + self.gate.len()
            + self.k_norm_w.len()
            + self.k_norm_b.len()
            + self.ape.len()
            + self.wq_b.vram_bytes()
    }
}

struct MlaWeights {
    q_a_proj: LinearWeight,  // [1536, 4096] Q4 or bf16
    q_a_norm: DeviceBuf,     // [1536] bf16
    q_b_proj: LinearWeight,  // [16384, 1536]
    kv_a_proj: LinearWeight, // [512, 4096] Q4 or bf16
    kv_a_norm: DeviceBuf,    // [512] bf16
    wk: DeviceBuf,           // [64, 512, 256] bf16
    wv: DeviceBuf,           // [64, 256, 512] bf16
    o_proj: LinearWeight,    // [4096, 16384]
    indexer: Option<DsaIndexerWeights>,
}

impl MlaWeights {
    fn vram_bytes(&self) -> usize {
        self.q_a_proj.vram_bytes()
            + self.q_a_norm.len()
            + self.q_b_proj.vram_bytes()
            + self.kv_a_proj.vram_bytes()
            + self.kv_a_norm.len()
            + self.wk.len()
            + self.wv.len()
            + self.o_proj.vram_bytes()
            + self.indexer.as_ref().map_or(0, |ix| ix.vram_bytes())
    }
}

enum MixerWeights {
    Kda { idx: usize, w: KdaWeights },
    Mla { idx: usize, w: MlaWeights },
}

struct DenseMlpWeights {
    gate: LinearWeight, // [12288, 4096]
    up: LinearWeight,   // [12288, 4096]
    down: LinearWeight, // [4096, 12288]
}

struct MoeLayerWeights {
    moe_idx: usize,           // 0..42
    router: DeviceBuf,        // [288, 4096] bf16 (exact!)
    bias: DeviceBuf,          // [288] f32
    shared_gu: LinearWeight,   // fused [shared_gate; shared_up] = [4096, 4096] (1 launch instead of 2!)
    shared_down: LinearWeight, // [4096, 2048]
}

enum FfnWeights {
    Dense(DenseMlpWeights),
    Moe(MoeLayerWeights),
}

struct LayerWeights {
    attn_hc: HcWeights,
    ffn_hc: HcWeights,
    in_norm: DeviceBuf,   // [4096] bf16
    post_norm: DeviceBuf, // [4096] bf16
    mixer: MixerWeights,
    ffn: FfnWeights,
}

impl LayerWeights {
    fn vram_bytes(&self) -> usize {
        let m = match &self.mixer {
            MixerWeights::Kda { w, .. } => w.vram_bytes(),
            MixerWeights::Mla { w, .. } => w.vram_bytes(),
        };
        let f = match &self.ffn {
            FfnWeights::Dense(d) => d.gate.vram_bytes() + d.up.vram_bytes() + d.down.vram_bytes(),
            FfnWeights::Moe(e) => {
                e.router.len()
                    + e.bias.len()
                    + e.shared_gu.vram_bytes()
                    + e.shared_down.vram_bytes()
            }
        };
        self.attn_hc.vram_bytes() + self.ffn_hc.vram_bytes() + self.in_norm.len() + self.post_norm.len() + m + f
    }
}

#[derive(Debug, Clone, Default)]
pub struct LoadSummary {
    pub load_secs: f64,
    pub dense_vram_mib: f64,
    pub drafter_vram_mib: f64,
    pub state_vram_mib: f64,
    pub expert_vram_mib: f64,
    pub vram_slots: usize,
    pub vram_hot_slots: usize,
    pub vram_cold_slots: usize,
    pub ram_slots: usize,
    pub ram_hot_slots: usize,
    pub ram_cold_slots: usize,
    pub direct_io: bool,
    pub fixed_io: bool,
    pub prewarm_loaded: usize,
    pub prewarm_ram_loaded: usize,
    pub prewarm_secs: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SpecDecodeStats {
    pub rounds: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub tree_b_wins: usize,
    pub tree_b_accepted: usize,
    pub draft_secs: f64,
    pub verify_secs: f64,
    pub commit_secs: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ChunkMode {
    Prefill,
    DecodeSerial,
    DecodeSerialGreedy,
    Verify,
    DraftResident,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingVerify {
    tokens: Vec<i32>,
    orig_rows: usize,
    tree: Option<(usize, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GlmModelGraphSig {
    final_norm_ptr: u64,
    first_moe_layer: usize,
    num_layers: usize,
    hidden: usize,
    vocab: usize,
    hc_mult: usize,
    hc_eps_bits: u32,
    hc_sinkhorn_iters: i32,
    rms_eps_bits: u32,
    kda_heads: usize,
    kda_dim: usize,
    kda_lower_bits: u32,
    mla_heads: usize,
    q_lora: usize,
    kv_lora: usize,
    qk_nope: usize,
    dv: usize,
    dense_inter: usize,
    moe_inter: usize,
    shared_inter: usize,
    num_experts: usize,
    top_k: usize,
    routed_scale_bits: u32,
    swiglu_limit_bits: u32,
    vram_slots: usize,
    dev_map_ptr: u64,
    k2_ptrs: [u64; 3],
    scale_ptrs: [u64; 6],
    exl3_tbl_ptrs: [u64; 3],
    max_ctx: usize,
    max_verify: usize,
    max_rows: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GlmDensePrefixKey {
    rows: usize,
    kda_cur: usize,
    is_verify: bool,
    capture_taps: bool,
    has_prefix_mla: bool,
    kv_int8: bool,
    has_dsa: bool,
    use_sparse: bool,
    np_stride: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GlmWarpMoeKey {
    rows: usize,
    kda_cur: usize,
    mode: ChunkMode,
    capture_taps: bool,
    compute_logits: bool,
    kv_int8: bool,
    has_dsa: bool,
    use_sparse: bool,
    np_stride: usize,
    dyn_topk_mass_bits: u32,
    dyn_topk_min_k: usize,
    residency_bias_bits: u32,
    residency_strict_k: usize,
}

/// Sparse top-2048 DSA indexer KV caches & scratch (allocated automatically when `max_ctx > 2051`).
/// Milestone 8: `ik` and `ig` use a tiny ring (`ik_cap = (max_rows + 8).next_multiple_of(4)`) since
/// tokens are never read again once their 4-token pool `pk` completes -> 704 MiB -> 1.4 MiB at 128K!
struct DsaState {
    ik_cap: usize,         // (max_rows + 8).next_multiple_of(4)
    pk_cap: usize,         // max_ctx / 4
    ik: DeviceBuf,         // [11, ik_cap, 128] bf16
    ig: DeviceBuf,         // [11, ik_cap, 128] bf16
    pk: DeviceBuf,         // [11, pk_cap, 128] bf16
    k_raw: DeviceBuf,      // [max_rows, 128] bf16
    w_raw: DeviceBuf,      // [max_rows, 32] bf16
    g_raw: DeviceBuf,      // [max_rows, 128] f32
    qi: DeviceBuf,         // [max_rows, 32 * 128] bf16
    scores: DeviceBuf,     // [max_rows, pk_cap] f32
    tokens: DeviceBuf,     // [max_rows, DSA_TOKEN_STRIDE] i32
    counts: DeviceBuf,     // [max_rows] i32
    vram_bytes: usize,
}

impl DsaState {
    fn alloc(ctx: &Arc<CudaContext>, mla_n: usize, max_ctx: usize, max_rows: usize) -> m3tis_cuda::Result<Self> {
        let ik_cap = (max_rows.max(16) + 8).next_multiple_of(DSA_KPOOL);
        let pk_cap = (max_ctx / DSA_KPOOL).max(DSA_TOPK_POOLS + 1);
        let ik = ctx.alloc_device(mla_n * ik_cap * DSA_DIM * 2)?;
        let ig = ctx.alloc_device(mla_n * ik_cap * DSA_DIM * 2)?;
        let pk = ctx.alloc_device(mla_n * pk_cap * DSA_DIM * 2)?;
        let k_raw = ctx.alloc_device(max_rows * DSA_DIM * 2)?;
        let w_raw = ctx.alloc_device(max_rows * DSA_HEADS * 2)?;
        let g_raw = ctx.alloc_device(max_rows * DSA_DIM * 4)?;
        let qi = ctx.alloc_device(max_rows * DSA_HEADS * DSA_DIM * 2)?;
        let scores = ctx.alloc_device(max_rows * pk_cap * 4)?;
        let tokens = ctx.alloc_device(max_rows * DSA_TOKEN_STRIDE * 4)?;
        let counts = ctx.alloc_device(max_rows * 4)?;
        let vram_bytes = ik.len()
            + ig.len()
            + pk.len()
            + k_raw.len()
            + w_raw.len()
            + g_raw.len()
            + qi.len()
            + scores.len()
            + tokens.len()
            + counts.len();
        Ok(Self {
            ik_cap,
            pk_cap,
            ik,
            ig,
            pk,
            k_raw,
            w_raw,
            g_raw,
            qi,
            scores,
            tokens,
            counts,
            vram_bytes,
        })
    }

    fn reset(&self, stream: &Stream) -> m3tis_cuda::Result<()> {
        stream.memset_d32_async(self.ik.ptr(), 0, self.ik.len() / 4)?;
        stream.memset_d32_async(self.ig.ptr(), 0, self.ig.len() / 4)?;
        stream.memset_d32_async(self.pk.ptr(), 0, self.pk.len() / 4)?;
        Ok(())
    }
}

/// Host-RAM snapshot of a committed prefix's exact KDA/MLA/DSA/DFlash2 state (~155 MiB RAM, 0 VRAM).
struct PrefixSnapshot {
    tokens: Vec<i32>,
    pos: usize,
    kda_rec: Vec<u8>,
    kda_conv: Vec<u8>,
    mla_kv_layers: Vec<Vec<u8>>,
    dsa_ik_layers: Vec<Vec<u8>>,
    dsa_ig_layers: Vec<Vec<u8>>,
    dsa_pk_layers: Vec<Vec<u8>>,
    drafter_rings: Option<(Vec<u8>, Vec<u8>, i64)>,
    last_logits: Option<Vec<f32>>,
    last_used: u64,
}

fn write_glm_snapshot_payload(w: &mut dyn std::io::Write, snap: &PrefixSnapshot) -> std::io::Result<()> {
    let has_dsa = !snap.dsa_pk_layers.is_empty() || !snap.dsa_ik_layers.is_empty();
    let has_drafter = snap.drafter_rings.is_some();
    let has_logits = snap.last_logits.is_some();
    let mut flags = 0u8;
    if has_dsa {
        flags |= 1 << 0;
    }
    if has_drafter {
        flags |= 1 << 1;
    }
    if has_logits {
        flags |= 1 << 2;
    }
    write_u8(w, flags)?;
    write_u32_le(w, snap.mla_kv_layers.len() as u32)?;
    write_blob(w, &snap.kda_rec)?;
    write_blob(w, &snap.kda_conv)?;
    for buf in &snap.mla_kv_layers {
        write_blob(w, buf)?;
    }
    if has_dsa {
        for idx in 0..snap.mla_kv_layers.len() {
            write_blob(w, &snap.dsa_ik_layers[idx])?;
            write_blob(w, &snap.dsa_ig_layers[idx])?;
            write_blob(w, &snap.dsa_pk_layers[idx])?;
        }
    }
    if let Some((rk, rv, from_pos)) = &snap.drafter_rings {
        write_i64_le(w, *from_pos)?;
        write_blob(w, rk)?;
        write_blob(w, rv)?;
    }
    if let Some(logits) = &snap.last_logits {
        write_f32_slice(w, logits)?;
    }
    Ok(())
}

struct GlmDiskBody {
    kda_rec: Vec<u8>,
    kda_conv: Vec<u8>,
    mla_kv_layers: Vec<Vec<u8>>,
    dsa_ik_layers: Vec<Vec<u8>>,
    dsa_ig_layers: Vec<Vec<u8>>,
    dsa_pk_layers: Vec<Vec<u8>>,
    drafter_rings: Option<(Vec<u8>, Vec<u8>, i64)>,
    last_logits: Option<Vec<f32>>,
}

fn read_glm_snapshot_payload(r: &mut PayloadReader<'_>) -> std::io::Result<GlmDiskBody> {
    let flags = read_u8(r)?;
    let has_dsa = (flags & (1 << 0)) != 0;
    let has_drafter = (flags & (1 << 1)) != 0;
    let has_logits = (flags & (1 << 2)) != 0;
    let mla_layers = read_u32_le(r)? as usize;
    if mla_layers > 256 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid GLM mla_layers={mla_layers}"),
        ));
    }
    let kda_rec = read_blob(r, MAX_DISK_BLOB_BYTES)?;
    let kda_conv = read_blob(r, MAX_DISK_BLOB_BYTES)?;
    let mut mla_kv_layers = Vec::with_capacity(mla_layers);
    for _ in 0..mla_layers {
        mla_kv_layers.push(read_blob(r, MAX_DISK_BLOB_BYTES)?);
    }
    let mut dsa_ik_layers = Vec::new();
    let mut dsa_ig_layers = Vec::new();
    let mut dsa_pk_layers = Vec::new();
    if has_dsa {
        dsa_ik_layers.reserve(mla_layers);
        dsa_ig_layers.reserve(mla_layers);
        dsa_pk_layers.reserve(mla_layers);
        for _ in 0..mla_layers {
            dsa_ik_layers.push(read_blob(r, MAX_DISK_BLOB_BYTES)?);
            dsa_ig_layers.push(read_blob(r, MAX_DISK_BLOB_BYTES)?);
            dsa_pk_layers.push(read_blob(r, MAX_DISK_BLOB_BYTES)?);
        }
    }
    let drafter_rings = if has_drafter {
        let from_pos = read_i64_le(r)?;
        let rk = read_blob(r, MAX_DISK_BLOB_BYTES)?;
        let rv = read_blob(r, MAX_DISK_BLOB_BYTES)?;
        Some((rk, rv, from_pos))
    } else {
        None
    };
    let last_logits = if has_logits {
        Some(read_f32_vec(r, 1_048_576)?)
    } else {
        None
    };
    Ok(GlmDiskBody {
        kda_rec,
        kda_conv,
        mla_kv_layers,
        dsa_ik_layers,
        dsa_ig_layers,
        dsa_pk_layers,
        drafter_rings,
        last_logits,
    })
}

/// Bounded LRU multi-turn Prefix KV/KDA Cache stored in Host RAM + optional persistent NVMe disk store.
pub struct PrefixCache {
    max_entries: usize,
    entries: Vec<PrefixSnapshot>,
    disk: Option<DiskPrefixStore>,
    clock: u64,
    pub hits: u64,
    pub disk_hits: u64,
    pub tokens_reused: u64,
}

impl PrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self::with_disk(max_entries, None)
    }

    pub fn with_disk(max_entries: usize, disk: Option<DiskPrefixStore>) -> Self {
        Self {
            max_entries,
            entries: Vec::new(),
            disk,
            clock: 0,
            hits: 0,
            disk_hits: 0,
            tokens_reused: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn disk_len(&self) -> usize {
        self.disk.as_ref().map_or(0, DiskPrefixStore::len)
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.disk_len() == 0
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    fn find_best_idx(&self, prompt: &[i32], max_ctx: usize) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None; // (entry_idx, matched_len)
        for (i, snap) in self.entries.iter().enumerate() {
            let n = snap.tokens.len();
            if n == 0 || n > prompt.len() || snap.pos > max_ctx {
                continue;
            }
            if n == prompt.len() && snap.last_logits.is_none() {
                continue;
            }
            if prompt[..n] == snap.tokens[..] {
                if best.map_or(true, |(_, bl)| n > bl) {
                    best = Some((i, n));
                }
            }
        }
        best.map(|(i, _)| i)
    }

    fn insert(&mut self, mut snap: PrefixSnapshot) {
        if self.max_entries == 0 && self.disk.is_none() {
            return;
        }
        if snap.tokens.is_empty() {
            return;
        }
        if let Some(ref mut disk) = self.disk {
            if snap.tokens.len() >= 16 {
                let meta = DiskPrefixMeta {
                    tokens: &snap.tokens,
                    vision_spans: &[],
                    pos: snap.pos,
                    has_logits: snap.last_logits.is_some(),
                    has_drafter: snap.drafter_rings.is_some(),
                    has_tiered_kv: false,
                };
                if let Err(e) = disk.save_stream(&meta, |w| write_glm_snapshot_payload(w, &snap)) {
                    eprintln!("[prefix-disk] warning: failed to persist snapshot: {e}");
                }
            }
        }
        if self.max_entries == 0 {
            return;
        }
        self.clock += 1;
        snap.last_used = self.clock;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.tokens == snap.tokens) {
            if snap.last_logits.is_none() && existing.last_logits.is_some() {
                snap.last_logits = existing.last_logits.take();
            }
            *existing = snap;
            return;
        }
        if self.entries.len() >= self.max_entries {
            if let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                self.entries.swap_remove(evict_idx);
            }
        }
        self.entries.push(snap);
    }

    fn insert_ram_only(&mut self, mut snap: PrefixSnapshot) -> usize {
        self.clock += 1;
        snap.last_used = self.clock;
        if let Some(idx) = self.entries.iter().position(|e| e.tokens == snap.tokens) {
            self.entries[idx] = snap;
            return idx;
        }
        let cap = self.max_entries.max(1);
        if self.entries.len() >= cap {
            if let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                self.entries.swap_remove(evict_idx);
            }
        }
        self.entries.push(snap);
        self.entries.len() - 1
    }
}

/// Reusable sequence state + GPU/Pinned scratch buffers for GLM-5.3-Flash.
pub struct Glm53State {
    pub pos: usize,
    pub max_ctx: usize,
    pub max_rows: usize,
    pub max_verify: usize,
    pub kv_int8: bool,
    // Double-buffered KDA recurrent state for lossless speculative verify rollback/replay
    kda_rec: [DeviceBuf; 2], // 2 x [34, 64, 128, 128] f32
    kda_cur: usize,
    kda_conv: DeviceBuf,          // [34, 3, 24576] bf16
    kda_conv_bak: DeviceBuf,      // [34, 3, 24576] bf16 (4.8 MiB scratch backup for zero-NVMe self-speculation!)
    mla_kv: DeviceBuf,            // [11, max_ctx, 512] bf16 OR int8 when `kv_int8`
    mla_kv_sc: Option<DeviceBuf>, // [11, max_ctx] f32 per-token scales when `kv_int8`
    dsa: Option<DsaState>,        // Sparse top-2048 DSA indexer caches when max_ctx > 2051
    // Speculative verify KDA per-row saves + DFlash2 target taps
    kda_k_save: DeviceBuf,   // [34, max_verify, 64, 128] f32
    kda_v_save: DeviceBuf,   // [34, max_verify, 64, 128] bf16
    kda_g_save: DeviceBuf,   // [34, max_verify, 64, 128] f32
    kda_b_save: DeviceBuf,   // [34, max_verify, 64] f32
    kda_p_save: DeviceBuf,   // [34, max_verify, 24576] bf16
    taps_buf: DeviceBuf,     // [max_rows, 5, 4096] bf16
    // Stream & mHC scratch
    h_embed_rows: PinnedHostBuf, // [max_rows, 4096] bf16
    d_embed_rows: DeviceBuf,     // [max_rows, 4096] bf16
    x: DeviceBuf,                // [max_rows, 4, 4096] bf16
    normed: DeviceBuf,           // [max_rows, 4096] bf16
    branch: DeviceBuf,           // [max_rows, 4096] f32
    hc_part: DeviceBuf,          // [max_rows, 16, 32] f32
    post: DeviceBuf,             // [max_rows, 4] f32
    comb: DeviceBuf,             // [max_rows, 16] f32
    // KDA scratch
    kda_p: DeviceBuf,   // [max_rows, 24896] bf16
    kda_ka: DeviceBuf,  // [max_rows, 8192] bf16
    kda_kg: DeviceBuf,  // [max_rows, 8192] bf16
    kda_out: DeviceBuf, // [max_rows, 8192] bf16
    // MLA scratch
    mla_qa_raw: DeviceBuf,  // [max_rows, 1536] bf16
    mla_qr: DeviceBuf,      // [max_rows, 1536] bf16
    mla_kva_raw: DeviceBuf, // [max_rows, 512] bf16
    mla_lat: DeviceBuf,     // [max_rows, 512] bf16
    mla_q: DeviceBuf,       // [max_rows, 16384] bf16
    mla_qa: DeviceBuf,      // [max_rows, 64, 512] bf16
    mla_ol: DeviceBuf,      // [max_rows, 64, 512] bf16
    mla_vn: DeviceBuf,      // [max_rows, 16384] bf16
    // Dense MLP / Shared Expert scratch
    mlp_g: DeviceBuf,   // [max_rows, 12288] bf16 (also reused for shared 2048!)
    mlp_u: DeviceBuf,   // [max_rows, 12288] bf16
    mlp_act: DeviceBuf, // [max_rows, 12288] bf16
    sh_out: DeviceBuf,  // [max_rows, 4096] f32
    // MoE router + EXL3 scratch
    router_logits: DeviceBuf, // [max_rows, 288] f32
    spec_logits: DeviceBuf,   // [max_rows, 288] f32
    d_picks: DeviceBuf,       // [max_rows, 9] i32
    d_mapped: DeviceBuf,      // [max_rows, 9] i32
    d_wts: DeviceBuf,         // [max_rows, 9] f32
    d_wts_renorm: DeviceBuf,  // [max_rows, 9] f32
    d_spec_picks: DeviceBuf,  // [max_rows, 9] i32
    d_spec_wts: DeviceBuf,    // [max_rows, 9] f32
    d_spec2_picks: DeviceBuf, // [max_rows, 9] i32
    h_picks: PinnedHostBuf,       // [max_rows, 9] i32
    h_wts: PinnedHostBuf,         // [max_rows, 9] f32
    h_spec_picks: PinnedHostBuf,  // [max_rows, 9] i32
    h_spec2_picks: PinnedHostBuf, // [max_rows, 9] i32
    // Batched all-42-layer zero-sync router pick/weight buffers (12 KiB!) for WarpZeroSync & Oracle Self-Spec!
    d_all_picks: DeviceBuf,       // [42 * max_verify * 9] i32
    d_all_wts: DeviceBuf,         // [42 * max_verify * 9] f32
    h_all_picks: PinnedHostBuf,   // [42 * max_verify * 9] i32
    h_all_wts: PinnedHostBuf,     // [42 * max_verify * 9] f32
    exl3_sc: Exl3MoeScratch,
    // Final head + multi-row verify argmax scratch
    final_hidden: DeviceBuf,       // [max_verify, 4096] bf16
    final_normed: DeviceBuf,       // [max_verify, 4096] bf16
    d_logits: DeviceBuf,           // [max_verify, vocab] f32
    h_logits: PinnedHostBuf,       // [vocab] f32 (for single-row logit export)
    d_argmax_ids: DeviceBuf,       // [max_verify] i32
    d_argmax_vals: DeviceBuf,      // [max_verify] f32 (also receives softmax top-1 prob in DraftResident)
    h_argmax_ids: PinnedHostBuf,   // [max_verify] i32
    h_argmax_probs: PinnedHostBuf, // [max_verify] f32
    d_dice_offs: DeviceBuf,        // [max_verify] i32 (DICE tree branch draw_pos offsets)
    h_dice_offs: PinnedHostBuf,    // [max_verify] i32
    // Self-healing WarpZeroSync heal counter (>0 triggers brief sync demand on cold domain shift)
    warp_heal_steps: usize,
    // Hybrid CPU-GPU Tier-2 RAM EXL3 execution & Split-Wave Async MoE scratch (tiny: ~642 KiB total!)
    h_normed: PinnedHostBuf,    // [max_verify, 4096] bf16
    h_cpu_out: PinnedHostBuf,   // [max_verify, 4096] f32
    d_cpu_out: DeviceBuf,       // [max_verify, 4096] f32
    h_wts_gpu: PinnedHostBuf,   // [max_verify, 9] f32
    h_w1_mapped: PinnedHostBuf, // [max_verify, 9] i32
    h_w2_mapped: PinnedHostBuf, // [max_verify, 9] i32
    d_w2_mapped: DeviceBuf,     // [max_verify, 9] i32
    h_w2_wts: PinnedHostBuf,    // [max_verify, 9] f32
    d_w2_wts: DeviceBuf,        // [max_verify, 9] f32
    h_st_mapped: [PinnedHostBuf; 2], // [max_verify, 9] i32 (exclusive RAM stage-stream double buffer)
    h_st_wts: [PinnedHostBuf; 2],    // [max_verify, 9] f32
    stage_buf: usize,
    // Scratch Vecs on CPU (zero alloc in hot loop)
    active_keys: Vec<usize>,
    strict_keys: Vec<usize>,
    gpu_keys: Vec<usize>,
    cpu_keys: Vec<usize>,
    cpu_jobs: Vec<CpuExl3ExpertJob>,
    skipped_cold: Vec<usize>,
    spec_keys: Vec<usize>,
    spec_ram_keys: Vec<usize>,
    warp_missing: Vec<(usize, f32)>,
    // Exact committed token history (`len == pos`) for prefix caching & n-gram index seeding
    live_tokens: Vec<i32>,
    ngram_index: crate::ngram_index::FlatNgramIndex,
    /// True only while every committed step since reset/restore ran exact top-k routing.
    pub live_is_exact: bool,
    pending_verify: Option<PendingVerify>,
    ngram_copy_enabled: bool,
    // CUDA Driver Graph replay (Graph A: Dense Layers 0..3; Graph B: WarpZeroSync/DraftResident Layers 3..45 + head)
    graphs_enabled: bool,
    graph_model_sig: Option<GlmModelGraphSig>,
    h_step_ctrl: PinnedHostBuf, // [4] i32: [pos, tree_trunk_len, tree_b_start, 0]
    d_step_ctrl: DeviceBuf,     // [4] i32
    step_ctrl_ev: Event,
    step_ctrl_fence: StagingFence,
    dense_prefix_graphs: HashMap<GlmDensePrefixKey, CudaGraphExec>,
    warp_moe_graphs: HashMap<GlmWarpMoeKey, CudaGraphExec>,
    // Milestone 5B: Expert-Major Streaming Prefill workspace (allocated once when prefill_batch > 0)
    pf: Option<PfState>,
    vram_bytes: usize,
}

struct PfState {
    max_rows: usize,
    h_embed: PinnedHostBuf, // [max_rows, 4096] bf16
    x: DeviceBuf,           // [max_rows, 4, 4096] bf16
    normed: DeviceBuf,      // [max_rows, 4096] bf16
    branch: DeviceBuf,      // [max_rows, 4096] f32
    post: DeviceBuf,        // [max_rows, 4] f32
    comb: DeviceBuf,        // [max_rows, 16] f32
    d_picks: DeviceBuf,     // [max_rows, 9] i32
    d_wts: DeviceBuf,       // [max_rows, 9] f32
    h_picks: PinnedHostBuf, // [max_rows, 9] i32
    h_wts: PinnedHostBuf,   // [max_rows, 9] f32
    exl3_sc: Exl3PrefillScratch,
    h_taps_layers: Option<[PinnedHostBuf; 5]>, // 5 * [max_rows, 4096] bf16 in pinned RAM (0 VRAM!)
    h_taps_micro: Option<PinnedHostBuf>,       // [micro, 5, 4096] bf16
    exp_tokens: Vec<Vec<(i32, f32)>>,
    vram_list: Vec<(usize, usize)>,       // (local_e, vram_slot)
    vram_scale_pairs: Vec<(usize, usize)>,// (gkey, vram_slot)
    ram_list: Vec<(usize, usize)>,        // (local_e, gkey)
    nvme_list: Vec<(u64, usize, usize)>,  // (pack_offset, local_e, gkey)
    pair_row: Vec<i32>,
    pair_slot: Vec<i32>,
    pair_wt: Vec<f32>,
    pair_key: Vec<usize>,
    tile_slot: Vec<i32>,
    tile_off: Vec<i32>,
    tile_cnt: Vec<i32>,
    reap_l2: Vec<f32>,
    reap_max: Vec<f32>,
    ahead_plan: Vec<usize>,
    ahead_layer_end: Vec<usize>,
    ahead_key_to_pidx: Vec<i32>,
    wave_seq: usize,
    vram_bytes: usize,
}

impl PfState {
    fn alloc(
        ctx: &Arc<CudaContext>,
        cfg: &Glm53Config,
        max_rows: usize,
        micro_rows: usize,
        has_drafter: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let d = cfg.hidden;
        let slots = cfg.top_k + 1;
        let h_embed = ctx.alloc_pinned(max_rows * d * 2)?;
        let x = ctx.alloc_device(max_rows * cfg.hc_mult * d * 2)?;
        let normed = ctx.alloc_device(max_rows * d * 2)?;
        let branch = ctx.alloc_device(max_rows * d * 4)?;
        let post = ctx.alloc_device(max_rows * cfg.hc_mult * 4)?;
        let comb = ctx.alloc_device(max_rows * cfg.hc_mult * cfg.hc_mult * 4)?;
        let d_picks = ctx.alloc_device(max_rows * slots * 4)?;
        let d_wts = ctx.alloc_device(max_rows * slots * 4)?;
        let h_picks = ctx.alloc_pinned(max_rows * slots * 4)?;
        let h_wts = ctx.alloc_pinned(max_rows * slots * 4)?;
        let exl3_sc = Exl3PrefillScratch::alloc(ctx, 1024, 256, d, cfg.moe_inter)?;
        let (h_taps_layers, h_taps_micro) = if has_drafter {
            let layers = [
                ctx.alloc_pinned(max_rows * d * 2)?,
                ctx.alloc_pinned(max_rows * d * 2)?,
                ctx.alloc_pinned(max_rows * d * 2)?,
                ctx.alloc_pinned(max_rows * d * 2)?,
                ctx.alloc_pinned(max_rows * d * 2)?,
            ];
            let micro = ctx.alloc_pinned(micro_rows * 5 * d * 2)?;
            (Some(layers), Some(micro))
        } else {
            (None, None)
        };
        let vram_bytes = x.len()
            + normed.len()
            + branch.len()
            + post.len()
            + comb.len()
            + d_picks.len()
            + d_wts.len()
            + exl3_sc.vram_bytes;
        let mut exp_tokens = Vec::with_capacity(cfg.num_experts);
        for _ in 0..cfg.num_experts {
            exp_tokens.push(Vec::with_capacity(32));
        }
        Ok(Self {
            max_rows,
            h_embed,
            x,
            normed,
            branch,
            post,
            comb,
            d_picks,
            d_wts,
            h_picks,
            h_wts,
            exl3_sc,
            h_taps_layers,
            h_taps_micro,
            exp_tokens,
            vram_list: Vec::with_capacity(cfg.num_experts),
            vram_scale_pairs: Vec::with_capacity(cfg.num_experts),
            ram_list: Vec::with_capacity(cfg.num_experts),
            nvme_list: Vec::with_capacity(cfg.num_experts),
            pair_row: Vec::with_capacity(1024),
            pair_slot: Vec::with_capacity(1024),
            pair_wt: Vec::with_capacity(1024),
            pair_key: Vec::with_capacity(1024),
            tile_slot: Vec::with_capacity(256),
            tile_off: Vec::with_capacity(256),
            tile_cnt: Vec::with_capacity(256),
            reap_l2: Vec::new(),
            reap_max: Vec::new(),
            ahead_plan: Vec::with_capacity(cfg.moe_layers() * cfg.num_experts),
            ahead_layer_end: vec![0; cfg.moe_layers()],
            ahead_key_to_pidx: vec![-1; cfg.moe_layers() * cfg.num_experts],
            wave_seq: 0,
            vram_bytes,
        })
    }
}

impl Glm53State {
    pub(crate) fn has_prefill_state(&self) -> bool {
        self.pf.is_some()
    }
    pub fn alloc(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        cfg: &Glm53Config,
        max_ctx: usize,
        max_rows: usize,
        pf_max_rows: usize,
        has_drafter: bool,
        kv_int8: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let kda_n = cfg.kda_layers();
        let mla_n = cfg.mla_layers();
        let slots = cfg.top_k + 1;
        // Milestone 8: Expand `max_verify` from 8 -> 16 so 2-branch DFlash2 trees (<= 15 rows) fit in 1 TC tile!
        let max_verify = (2 * DF_BLOCK).min(max_rows);

        let rec_bytes = kda_n * cfg.kda_heads * cfg.kda_dim * cfg.kda_dim * 4;
        let kda_rec = [ctx.alloc_device(rec_bytes)?, ctx.alloc_device(rec_bytes)?];
        let kda_conv = ctx.alloc_device(kda_n * 3 * cfg.kda_conv_c() * 2)?;
        let kda_conv_bak = ctx.alloc_device(kda_n * 3 * cfg.kda_conv_c() * 2)?;
        let mla_kv = if kv_int8 {
            ctx.alloc_device(mla_n * max_ctx * cfg.kv_lora)?
        } else {
            ctx.alloc_device(mla_n * max_ctx * cfg.kv_lora * 2)?
        };
        let mla_kv_sc = if kv_int8 {
            Some(ctx.alloc_device(mla_n * max_ctx * 4)?)
        } else {
            None
        };
        let dsa = if max_ctx > DSA_WIDTH {
            Some(DsaState::alloc(ctx, mla_n, max_ctx, max_rows)?)
        } else {
            None
        };

        let kv_save_elems = kda_n * max_verify * cfg.kda_heads * cfg.kda_dim;
        let kda_k_save = ctx.alloc_device(kv_save_elems * 4)?;
        let kda_v_save = ctx.alloc_device(kv_save_elems * 2)?;
        let kda_g_save = ctx.alloc_device(kv_save_elems * 4)?;
        let kda_b_save = ctx.alloc_device(kda_n * max_verify * cfg.kda_heads * 4)?;
        let kda_p_save = ctx.alloc_device(kda_n * max_verify * cfg.kda_conv_c() * 2)?;
        let taps_buf = ctx.alloc_device(max_rows * 5 * cfg.hidden * 2)?;

        let h_embed_rows = ctx.alloc_pinned(max_rows * cfg.hidden * 2)?;
        let d_embed_rows = ctx.alloc_device(max_rows * cfg.hidden * 2)?;
        let x = ctx.alloc_device(max_rows * cfg.hc_mult * cfg.hidden * 2)?;
        let normed = ctx.alloc_device(max_rows * cfg.hidden * 2)?;
        let branch = ctx.alloc_device(max_rows * cfg.hidden * 4)?;
        let hc_part = ctx.alloc_device(max_rows * 16 * 32 * 4)?;
        let post = ctx.alloc_device(max_rows * cfg.hc_mult * 4)?;
        let comb = ctx.alloc_device(max_rows * cfg.hc_mult * cfg.hc_mult * 4)?;

        let kda_p = ctx.alloc_device(max_rows * cfg.kda_p_stride() * 2)?;
        let kda_ka = ctx.alloc_device(max_rows * cfg.kda_heads * cfg.kda_dim * 2)?;
        let kda_kg = ctx.alloc_device(max_rows * cfg.kda_heads * cfg.kda_dim * 2)?;
        let kda_out = ctx.alloc_device(max_rows * cfg.kda_heads * cfg.kda_dim * 2)?;

        let mla_qa_raw = ctx.alloc_device(max_rows * cfg.q_lora * 2)?;
        let mla_qr = ctx.alloc_device(max_rows * cfg.q_lora * 2)?;
        let mla_kva_raw = ctx.alloc_device(max_rows * cfg.kv_lora * 2)?;
        let mla_lat = ctx.alloc_device(max_rows * cfg.kv_lora * 2)?;
        let mla_q = ctx.alloc_device(max_rows * cfg.mla_heads * cfg.qk_nope * 2)?;
        let mla_qa = ctx.alloc_device(max_rows * cfg.mla_heads * cfg.kv_lora * 2)?;
        let mla_ol = ctx.alloc_device(max_rows * cfg.mla_heads * cfg.kv_lora * 2)?;
        let mla_vn = ctx.alloc_device(max_rows * cfg.mla_heads * cfg.dv * 2)?;

        let mlp_g = ctx.alloc_device(max_rows * cfg.dense_inter * 2)?;
        let mlp_u = ctx.alloc_device(max_rows * cfg.dense_inter * 2)?;
        let mlp_act = ctx.alloc_device(max_rows * cfg.dense_inter * 2)?;
        let sh_out = ctx.alloc_device(max_rows * cfg.hidden * 4)?;

        let router_logits = ctx.alloc_device(max_rows * cfg.num_experts * 4)?;
        let spec_logits = ctx.alloc_device(max_rows * cfg.num_experts * 4)?;
        let d_picks = ctx.alloc_device(max_rows * slots * 4)?;
        let d_mapped = ctx.alloc_device(max_rows * slots * 4)?;
        let d_wts = ctx.alloc_device(max_rows * slots * 4)?;
        let d_wts_renorm = ctx.alloc_device(max_rows * slots * 4)?;
        let d_spec_picks = ctx.alloc_device(max_rows * slots * 4)?;
        let d_spec_wts = ctx.alloc_device(max_rows * slots * 4)?;
        let d_spec2_picks = ctx.alloc_device(max_rows * slots * 4)?;
        let h_picks = ctx.alloc_pinned(max_rows * slots * 4)?;
        let h_wts = ctx.alloc_pinned(max_rows * slots * 4)?;
        let h_spec_picks = ctx.alloc_pinned(max_rows * slots * 4)?;
        let h_spec2_picks = ctx.alloc_pinned(max_rows * slots * 4)?;
        let all_moe_bytes = cfg.moe_layers() * max_verify * slots * 4;
        let d_all_picks = ctx.alloc_device(all_moe_bytes)?;
        let d_all_wts = ctx.alloc_device(all_moe_bytes)?;
        let h_all_picks = ctx.alloc_pinned(all_moe_bytes)?;
        let h_all_wts = ctx.alloc_pinned(all_moe_bytes)?;
        let exl3_rows = if pf_max_rows > 0 { max_verify } else { max_rows };
        let exl3_sc = Exl3MoeScratch::alloc(ctx, exl3_rows, slots, cfg.hidden, cfg.moe_inter, 4)?;

        let final_hidden = ctx.alloc_device(max_verify * cfg.hidden * 2)?;
        let final_normed = ctx.alloc_device(max_verify * cfg.hidden * 2)?;
        let d_logits = ctx.alloc_device(max_verify * cfg.vocab * 4)?;
        let h_logits = ctx.alloc_pinned(cfg.vocab * 4)?;
        let d_argmax_ids = ctx.alloc_device(max_verify * 4)?;
        let d_argmax_vals = ctx.alloc_device(max_verify * 4)?;
        let h_argmax_ids = ctx.alloc_pinned(max_verify * 4)?;
        let h_argmax_probs = ctx.alloc_pinned(max_verify * 4)?;
        let d_dice_offs = ctx.alloc_device(max_verify * 4)?;
        let h_dice_offs = ctx.alloc_pinned(max_verify * 4)?;
        let h_normed = ctx.alloc_pinned(max_verify * cfg.hidden * 2)?;
        let h_cpu_out = ctx.alloc_pinned(max_verify * cfg.hidden * 4)?;
        let d_cpu_out = ctx.alloc_device(max_verify * cfg.hidden * 4)?;
        let h_wts_gpu = ctx.alloc_pinned(max_verify * slots * 4)?;
        let h_w1_mapped = ctx.alloc_pinned(max_verify * slots * 4)?;
        let h_w2_mapped = ctx.alloc_pinned(max_verify * slots * 4)?;
        let d_w2_mapped = ctx.alloc_device(max_verify * slots * 4)?;
        let h_w2_wts = ctx.alloc_pinned(max_verify * slots * 4)?;
        let d_w2_wts = ctx.alloc_device(max_verify * slots * 4)?;
        let h_st_mapped = [
            ctx.alloc_pinned(max_verify * slots * 4)?,
            ctx.alloc_pinned(max_verify * slots * 4)?,
        ];
        let h_st_wts = [
            ctx.alloc_pinned(max_verify * slots * 4)?,
            ctx.alloc_pinned(max_verify * slots * 4)?,
        ];
        let pf = if pf_max_rows > 0 {
            Some(PfState::alloc(ctx, cfg, pf_max_rows.min(max_ctx), max_rows, has_drafter)?)
        } else {
            None
        };
        let h_step_ctrl = ctx.alloc_pinned(16)?;
        let d_step_ctrl = ctx.alloc_device(16)?;
        let step_ctrl_ev = ctx.event()?;
        let graphs_enabled = std::env::var_os("M3TIS_NO_GRAPH").is_none();
        let ngram_copy_enabled = !crate::ngram_index::ngram_disabled_from_env()
            && std::env::var_os("M3TIS_NO_NGRAM_COPY").is_none();

        let vram_bytes = kda_rec[0].len()
            + kda_rec[1].len()
            + kda_conv.len()
            + kda_conv_bak.len()
            + mla_kv.len()
            + mla_kv_sc.as_ref().map_or(0, |s| s.len())
            + dsa.as_ref().map_or(0, |d| d.vram_bytes)
            + kda_k_save.len()
            + kda_v_save.len()
            + kda_g_save.len()
            + kda_b_save.len()
            + kda_p_save.len()
            + taps_buf.len()
            + d_embed_rows.len()
            + x.len()
            + normed.len()
            + branch.len()
            + hc_part.len()
            + post.len()
            + comb.len()
            + kda_p.len()
            + kda_ka.len()
            + kda_kg.len()
            + kda_out.len()
            + mla_qa_raw.len()
            + mla_qr.len()
            + mla_kva_raw.len()
            + mla_lat.len()
            + mla_q.len()
            + mla_qa.len()
            + mla_ol.len()
            + mla_vn.len()
            + mlp_g.len()
            + mlp_u.len()
            + mlp_act.len()
            + sh_out.len()
            + router_logits.len()
            + spec_logits.len()
            + d_picks.len()
            + d_mapped.len()
            + d_wts.len()
            + d_wts_renorm.len()
            + d_spec_picks.len()
            + d_spec_wts.len()
            + d_spec2_picks.len()
            + exl3_sc.uids.len()
            + exl3_sc.ucount.len()
            + exl3_sc.members.len()
            + exl3_sc.xg.len()
            + exl3_sc.xu.len()
            + exl3_sc.xd.len()
            + exl3_sc.z.len()
            + exl3_sc.slot_y.len()
            + final_hidden.len()
            + final_normed.len()
            + d_logits.len()
            + d_argmax_ids.len()
            + d_argmax_vals.len()
            + d_cpu_out.len()
            + d_step_ctrl.len()
            + pf.as_ref().map_or(0, |p| p.vram_bytes);

        let mut st = Self {
            pos: 0,
            max_ctx,
            max_rows,
            max_verify,
            kv_int8,
            kda_rec,
            kda_cur: 0,
            kda_conv,
            kda_conv_bak,
            mla_kv,
            mla_kv_sc,
            dsa,
            kda_k_save,
            kda_v_save,
            kda_g_save,
            kda_b_save,
            kda_p_save,
            taps_buf,
            h_embed_rows,
            d_embed_rows,
            x,
            normed,
            branch,
            hc_part,
            post,
            comb,
            kda_p,
            kda_ka,
            kda_kg,
            kda_out,
            mla_qa_raw,
            mla_qr,
            mla_kva_raw,
            mla_lat,
            mla_q,
            mla_qa,
            mla_ol,
            mla_vn,
            mlp_g,
            mlp_u,
            mlp_act,
            sh_out,
            router_logits,
            spec_logits,
            d_picks,
            d_mapped,
            d_wts,
            d_wts_renorm,
            d_spec_picks,
            d_spec_wts,
            d_spec2_picks,
            h_picks,
            h_wts,
            h_spec_picks,
            h_spec2_picks,
            d_all_picks,
            d_all_wts,
            h_all_picks,
            h_all_wts,
            exl3_sc,
            final_hidden,
            final_normed,
            d_logits,
            h_logits,
            d_argmax_ids,
            d_argmax_vals,
            h_argmax_ids,
            h_argmax_probs,
            d_dice_offs,
            h_dice_offs,
            warp_heal_steps: 0,
            h_normed,
            h_cpu_out,
            d_cpu_out,
            h_wts_gpu,
            h_w1_mapped,
            h_w2_mapped,
            d_w2_mapped,
            h_w2_wts,
            d_w2_wts,
            h_st_mapped,
            h_st_wts,
            stage_buf: 0,
            active_keys: Vec::with_capacity(288),
            strict_keys: Vec::with_capacity(64),
            gpu_keys: Vec::with_capacity(288),
            cpu_keys: Vec::with_capacity(32),
            cpu_jobs: Vec::with_capacity(32),
            skipped_cold: Vec::with_capacity(64),
            spec_keys: Vec::with_capacity(64),
            spec_ram_keys: Vec::with_capacity(64),
            warp_missing: Vec::with_capacity(512),
            live_tokens: Vec::with_capacity(max_ctx.min(8192)),
            ngram_index: crate::ngram_index::FlatNgramIndex::new(),
            live_is_exact: true,
            pending_verify: None,
            ngram_copy_enabled,
            graphs_enabled,
            graph_model_sig: None,
            h_step_ctrl,
            d_step_ctrl,
            step_ctrl_ev,
            step_ctrl_fence: StagingFence::Idle,
            dense_prefix_graphs: HashMap::new(),
            warp_moe_graphs: HashMap::new(),
            pf,
            vram_bytes,
        };
        st.reset(stream)?;
        Ok(st)
    }

    pub fn reset(&mut self, stream: &Stream) -> m3tis_cuda::Result<()> {
        self.pos = 0;
        self.kda_cur = 0;
        self.warp_heal_steps = 0;
        self.live_tokens.clear();
        self.ngram_index.clear();
        self.live_is_exact = true;
        self.pending_verify = None;
        stream.memset_d32_async(self.kda_rec[0].ptr(), 0, self.kda_rec[0].len() / 4)?;
        stream.memset_d32_async(self.kda_rec[1].ptr(), 0, self.kda_rec[1].len() / 4)?;
        stream.memset_d32_async(self.kda_conv.ptr(), 0, self.kda_conv.len() / 4)?;
        stream.memset_d32_async(self.mla_kv.ptr(), 0, self.mla_kv.len() / 4)?;
        if let Some(sc) = self.mla_kv_sc.as_ref() {
            stream.memset_d32_async(sc.ptr(), 0, sc.len() / 4)?;
        }
        if let Some(dsa) = self.dsa.as_ref() {
            dsa.reset(stream)?;
        }
        stream.memset_d32_async(self.exl3_sc.slot_y.ptr(), 0, self.exl3_sc.slot_y.len() / 4)?;
        stream.synchronize()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct DecodeProf {
    pub calls: u64,
    pub total_rows: u64,
    pub attn_secs: f64,
    pub dense_ffn_secs: f64,
    pub picks_sync_secs: f64,
    pub demand_secs: f64,
    pub exl3_secs: f64,
    pub spec_secs: f64,
    pub head_secs: f64,
    pub row0_cold_rank0: u64,
    pub tail_cold_rank0: u64,
    pub tail_cold_skipped: u64,
}

pub struct Glm53Model {
    pub patch_sha256: Option<[u8; 32]>,
    wsp_probe_dir: Option<PathBuf>,
    wsp_probe_moe_rows: usize,
    pub cfg: Glm53Config,
    pub ctx: Arc<CudaContext>,
    pub compute_stream: Stream,
    picks_ready: Event,
    lin: LinearKernels,
    glm: GlmOpsKernels,
    dosa: Option<m3tis_cuda::dosa_plus::DosaPlusOps>,
    dice: DiceOpsKernels,
    router_remap: RouterRemapKernels,
    exl3: Exl3MoeKernels,
    embed_host: PinnedHostBuf, // [vocab, 4096] bf16 in pinned Host RAM (0 VRAM!)
    final_norm: DeviceBuf,     // [4096] bf16
    lm_head: LinearWeight,     // [vocab, 4096] Q4 or BF16
    layers: Vec<LayerWeights>,
    pub drafter: Option<DFlash2Drafter>,
    pub prefix_cache: PrefixCache,
    pub pool: TieredExpertPool,
    pub scales: Exl3ScaleBank,
    pub cpu_exl3: CpuExl3Engine,
    exl3_ptr_tables: [DeviceBuf; 3],
    pub load_summary: LoadSummary,
    pub decode_prof: DecodeProf,
    pub(crate) reap_trace_dir: Option<std::path::PathBuf>,
    pub(crate) reap_profile: Option<m3tis_format::reap::ReapProfile>,
    pub all_experts_in_vram_plus_ram: bool,
}

/// Milestone 7 Self-Calibrating Wall-Clock `tok/s` Adaptive DFlash2 Controller:
/// Measures live wall-clock throughput (`ewma_verify_tps` vs `ewma_serial_tps`) instead of a hardcoded
/// accept-rate cutoff — stays in fast DFlash2 whenever drafting beats serial `tok/s` (even at 2.2-2.8 tok/rd!),
/// switches to serial decode on genuinely un-draftable creative prose, and probes every 24 tokens!
struct AdaptiveDraftCtrl {
    enabled: bool,
    max_drafts: usize,
    rounds_seen: usize,
    ewma_tprd: f64,
    ewma_verify_tps: f64,
    ewma_serial_tps: Option<f64>,
    calibrate_serial_next: bool,
    serial_left: usize,
    probe_next: bool,
}

impl AdaptiveDraftCtrl {
    fn new(enabled: bool, max_drafts: usize) -> Self {
        Self {
            enabled,
            max_drafts,
            rounds_seen: 0,
            ewma_tprd: 3.2,
            ewma_verify_tps: 0.0,
            ewma_serial_tps: None,
            calibrate_serial_next: false,
            serial_left: 0,
            probe_next: false,
        }
    }

    /// Returns `(draft_k, is_probe)` where `draft_k == 0` selects ultra-fast 1-token serial decode.
    fn next_step(&mut self) -> (usize, bool) {
        if !self.enabled {
            return (self.max_drafts, false);
        }
        if self.calibrate_serial_next {
            self.calibrate_serial_next = false;
            return (0, true);
        }
        if self.serial_left > 0 {
            self.serial_left -= 1;
            if self.serial_left == 0 {
                self.probe_next = true;
            }
            return (0, false);
        }
        if self.probe_next {
            self.probe_next = false;
            return (self.max_drafts.min(4), true);
        }
        if self.rounds_seen < 3 {
            return (self.max_drafts, false);
        }
        if self.ewma_tprd >= 3.0 {
            (self.max_drafts, false)
        } else if self.ewma_tprd >= 2.2 {
            (self.max_drafts.min(5), false)
        } else {
            (self.max_drafts.min(3), false)
        }
    }

    fn record_serial(&mut self, elapsed_secs: f64, was_calibration: bool) {
        if !self.enabled {
            return;
        }
        let s_tps = 1.0 / elapsed_secs.max(1e-4);
        self.ewma_serial_tps = Some(match self.ewma_serial_tps {
            Some(prev) => 0.70 * prev + 0.30 * s_tps,
            None => s_tps,
        });
        if was_calibration {
            if let Some(cur_s) = self.ewma_serial_tps {
                if self.ewma_verify_tps > 0.0 && self.ewma_verify_tps < 0.88 * cur_s {
                    self.serial_left = 12;
                }
            }
        }
    }

    fn record_round(&mut self, keep: usize, elapsed_secs: f64, was_probe: bool) {
        if !self.enabled {
            return;
        }
        self.rounds_seen += 1;
        let k = keep as f64;
        let round_tps = k / elapsed_secs.max(1e-4);
        if self.ewma_verify_tps <= 0.0 {
            self.ewma_verify_tps = round_tps;
        } else {
            self.ewma_verify_tps = 0.65 * self.ewma_verify_tps + 0.35 * round_tps;
        }
        if was_probe {
            let beat_serial = match self.ewma_serial_tps {
                Some(s) => round_tps >= 0.92 * s || keep >= 3,
                None => keep >= 3,
            };
            if beat_serial {
                self.ewma_tprd = k.max(3.0);
                self.ewma_verify_tps = round_tps;
                self.serial_left = 0;
            } else {
                self.ewma_tprd = 0.5 * self.ewma_tprd + 0.5 * k;
                self.serial_left = 12;
            }
            return;
        }
        self.ewma_tprd = 0.65 * self.ewma_tprd + 0.35 * k;
        if self.rounds_seen >= 6 && self.ewma_tprd < 2.2 {
            match self.ewma_serial_tps {
                None => {
                    // Take 1 single serial measurement to calibrate true local serial tok/s!
                    self.calibrate_serial_next = true;
                }
                Some(s_tps) => {
                    if self.ewma_verify_tps < 0.88 * s_tps {
                        self.serial_left = 12;
                    }
                }
            }
        }
    }
}

/// Apply HybridSpec Dinkelbach width & Branch-B tree admission to a proposed `DraftTree`.
/// Returns uncalibrated expected accepted draft count for the retained tree.
fn trim_draft_tree_hybridspec(
    tree: &mut DraftTree,
    hs: &crate::hybridspec::HybridSpecController,
) -> f64 {
    if tree.primary.is_empty() {
        tree.branch_b.clear();
        tree.fork_pos = 0;
        tree.branch_b_ev_gain = 0.0;
        return 0.0;
    }
    let cum: Vec<f64> = tree
        .row_cum_probs
        .iter()
        .skip(1)
        .take(tree.primary.len())
        .map(|&p| p as f64)
        .collect();
    let chosen_k = hs
        .choose_draft_len_from_cumulative(&cum, 1, tree.primary.len())
        .max(1)
        .min(tree.primary.len());
    tree.primary.truncate(chosen_k);
    tree.row_cum_probs.truncate(1 + chosen_k);
    if !tree.branch_b.is_empty() {
        let keep_b = tree.fork_pos < chosen_k
            && hs.should_include_branch_b(1 + chosen_k, tree.branch_b.len(), tree.branch_b_ev_gain);
        if !keep_b {
            tree.branch_b.clear();
            tree.fork_pos = chosen_k;
            tree.branch_b_ev_gain = 0.0;
        }
    } else {
        tree.fork_pos = chosen_k;
        tree.branch_b_ev_gain = 0.0;
    }
    let mut pred = crate::hybridspec::HybridSpecController::expected_accept_raw(&cum, chosen_k);
    if !tree.branch_b.is_empty() {
        pred += tree.branch_b_ev_gain;
    }
    pred
}

#[derive(Debug, Clone, Default)]
pub struct GenerateResult {
    pub prompt_tokens: usize,
    pub prefix_cached_tokens: usize,
    pub prefix_from_disk: bool,
    pub generated_tokens: Vec<i32>,
    pub decode_steps: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub spec_stats: SpecDecodeStats,
    pub finish_reason: &'static str,
}

fn sample_logits(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> i32 {
    if crate::dice::is_effective_greedy(temperature, top_p) {
        let (best_id, _) = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
        return best_id as i32;
    }
    let inv_t = 1.0f32 / temperature;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // Keep top-256 candidates by scaled logit before nucleus top_p (fast O(V) single pass!)
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(256);
    let mut sum_exp = 0.0f64;
    let thresh = max_l - 20.0 * temperature; // exp(-20) < 2e-9
    for (i, &v) in logits.iter().enumerate() {
        if v >= thresh {
            let p = ((v - max_l) * inv_t).exp();
            sum_exp += p as f64;
            top.push((i, p));
        }
    }
    if top.is_empty() || sum_exp <= 0.0 {
        return 0;
    }
    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let cutoff = (top_p.clamp(0.01, 1.0) as f64) * sum_exp;
    let mut cum = 0.0f64;
    let mut keep = 0usize;
    for &(_, p) in &top {
        cum += p as f64;
        keep += 1;
        if cum >= cutoff {
            break;
        }
    }
    top.truncate(keep.max(1));
    // xorshift64*
    let mut x = if *rng_state == 0 { 0x9e37_79b9_7f4a_7c15 } else { *rng_state };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = ((x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let target = u * cum;
    let mut acc = 0.0f64;
    for &(id, p) in &top {
        acc += p as f64;
        if acc >= target {
            return id as i32;
        }
    }
    top[0].0 as i32
}

pub(crate) fn read_mem_available_gib() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb as f64 / (1024.0 * 1024.0));
        }
    }
    None
}

impl Glm53Model {
    #[allow(clippy::too_many_arguments)]
    fn select_dsa(
        &self, dsa: &DsaState, keys: u64, pos: usize, width: usize, rows: usize,
        trunk: usize, branch: usize, ctrl: u64,
    ) -> m3tis_cuda::Result<()> {
        let s = &self.compute_stream;
        let (q, w, scores) = (dsa.qi.ptr(), dsa.w_raw.ptr(), dsa.scores.ptr());
        let (tokens, counts) = (dsa.tokens.ptr(), dsa.counts.ptr());
        let qscale = (DSA_DIM as f32).powf(-0.5);
        let wscale = (DSA_HEADS as f32).powf(-0.5);
        if let Some(op) = self.dosa.as_ref().filter(|op| {
            op.eligible(width as u32, DSA_KPOOL as u32, DSA_TOPK_POOLS as u32)
        }) {
            // Same DsaState allocations as the native pair below. The compute
            // stream also orders all accesses to the per-model workspace.
            return unsafe {
                op.glm(s, q, w, keys, scores, tokens, counts, pos, width, dsa.pk_cap,
                       DSA_TOKEN_STRIDE, rows, trunk, branch, ctrl, qscale, wscale)
            };
        }
        self.glm.dsa_score_pools_ctrl(
            s, q, w, keys, scores, pos, width, dsa.pk_cap, DSA_HEADS, qscale, wscale, rows, ctrl,
        )?;
        self.glm.dsa_select_tokens_ctrl(
            s, scores, tokens, counts, pos, width, DSA_TOPK_POOLS, DSA_TOKEN_STRIDE,
            rows, trunk, branch, ctrl,
        )
    }

    fn capture_prefix_snapshot(
        &self,
        st: &Glm53State,
        tokens: Vec<i32>,
        last_logits: Option<Vec<f32>>,
    ) -> m3tis_cuda::Result<PrefixSnapshot> {
        let pos = st.pos;
        let mla_n = self.cfg.mla_layers();
        let used_toks = pos.min(st.max_ctx);

        let cur_rec = &st.kda_rec[st.kda_cur];
        let mut kda_rec = vec![0u8; cur_rec.len()];
        let mut kda_conv = vec![0u8; st.kda_conv.len()];
        let mut mla_kv_layers = Vec::with_capacity(mla_n);
        let mut dsa_ik_layers = Vec::new();
        let mut dsa_ig_layers = Vec::new();
        let mut dsa_pk_layers = Vec::new();

        let copy_res: m3tis_cuda::Result<()> = (|| {
            unsafe {
                self.compute_stream
                    .dtoh_async(kda_rec.as_mut_ptr(), cur_rec.ptr(), kda_rec.len())?;
                self.compute_stream
                    .dtoh_async(kda_conv.as_mut_ptr(), st.kda_conv.ptr(), kda_conv.len())?;
            }

            if st.kv_int8 {
                let q8_stride = st.max_ctx * self.cfg.kv_lora;
                let sc_stride = st.max_ctx * 4;
                let q8_bytes = used_toks * self.cfg.kv_lora;
                let sc_bytes = used_toks * 4;
                let kv_sc = st.mla_kv_sc.as_ref().expect("kv_int8 requires mla_kv_sc");
                for idx in 0..mla_n {
                    mla_kv_layers.push(vec![0u8; q8_bytes + sc_bytes]);
                    if used_toks > 0 {
                        let buf = mla_kv_layers.last_mut().unwrap();
                        unsafe {
                            self.compute_stream.dtoh_async(
                                buf.as_mut_ptr(),
                                st.mla_kv.at(idx * q8_stride),
                                q8_bytes,
                            )?;
                            self.compute_stream.dtoh_async(
                                buf.as_mut_ptr().add(q8_bytes),
                                kv_sc.at(idx * sc_stride),
                                sc_bytes,
                            )?;
                        }
                    }
                }
            } else {
                let mla_kv_stride = st.max_ctx * self.cfg.kv_lora * 2;
                let used_kv_bytes = used_toks * self.cfg.kv_lora * 2;
                for idx in 0..mla_n {
                    mla_kv_layers.push(vec![0u8; used_kv_bytes]);
                    if used_kv_bytes > 0 {
                        let buf = mla_kv_layers.last_mut().unwrap();
                        unsafe {
                            self.compute_stream.dtoh_async(
                                buf.as_mut_ptr(),
                                st.mla_kv.at(idx * mla_kv_stride),
                                used_kv_bytes,
                            )?;
                        }
                    }
                }
            }

            if let Some(dsa) = st.dsa.as_ref() {
                // Milestone 8: Save ONLY the `pos % 4` (`0..=3`) incomplete tail tokens of `ik`/`ig`
                // (<= 8.4 KiB total vs 704 MiB at 128K!) — completed 4-token pools live in `pk`!
                let row_bytes = DSA_DIM * 2;
                let ik_stride = dsa.ik_cap * row_bytes;
                let pk_stride = dsa.pk_cap * row_bytes;
                let tail = pos % DSA_KPOOL;
                let tail_start = pos - tail;
                let used_ik_bytes = tail * row_bytes;
                let used_pk_bytes = (pos / DSA_KPOOL).min(dsa.pk_cap) * row_bytes;
                dsa_ik_layers.reserve(mla_n);
                dsa_ig_layers.reserve(mla_n);
                dsa_pk_layers.reserve(mla_n);
                for idx in 0..mla_n {
                    dsa_ik_layers.push(vec![0u8; used_ik_bytes]);
                    dsa_ig_layers.push(vec![0u8; used_ik_bytes]);
                    dsa_pk_layers.push(vec![0u8; used_pk_bytes]);
                    let bik = dsa_ik_layers.last_mut().unwrap();
                    let big = dsa_ig_layers.last_mut().unwrap();
                    let bpk = dsa_pk_layers.last_mut().unwrap();
                    unsafe {
                        for q in 0..tail {
                            let slot = (tail_start + q) % dsa.ik_cap;
                            self.compute_stream.dtoh_async(
                                bik.as_mut_ptr().add(q * row_bytes),
                                dsa.ik.at(idx * ik_stride + slot * row_bytes),
                                row_bytes,
                            )?;
                            self.compute_stream.dtoh_async(
                                big.as_mut_ptr().add(q * row_bytes),
                                dsa.ig.at(idx * ik_stride + slot * row_bytes),
                                row_bytes,
                            )?;
                        }
                        if used_pk_bytes > 0 {
                            self.compute_stream.dtoh_async(
                                bpk.as_mut_ptr(),
                                dsa.pk.at(idx * pk_stride),
                                used_pk_bytes,
                            )?;
                        }
                    }
                }
            }
            Ok(())
        })();
        let sync_res = self.compute_stream.synchronize();
        copy_res?;
        sync_res?;

        let drafter_rings = match self.drafter.as_ref() {
            Some(dr) => Some(dr.snapshot_rings(&self.compute_stream)?),
            None => None,
        };

        Ok(PrefixSnapshot {
            tokens,
            pos,
            kda_rec,
            kda_conv,
            mla_kv_layers,
            dsa_ik_layers,
            dsa_ig_layers,
            dsa_pk_layers,
            drafter_rings,
            last_logits,
            last_used: 0,
        })
    }

    fn validate_prefix_snapshot(&self, st: &Glm53State, snap: &PrefixSnapshot) -> Result<(), String> {
        let mla_n = self.cfg.mla_layers();
        if snap.tokens.is_empty() || snap.pos != snap.tokens.len() || snap.pos > st.max_ctx {
            return Err(format!(
                "invalid snapshot pos={} tokens={} max_ctx={}",
                snap.pos,
                snap.tokens.len(),
                st.max_ctx
            ));
        }
        if snap.kda_rec.len() != st.kda_rec[0].len() || snap.kda_conv.len() != st.kda_conv.len() {
            return Err("snapshot KDA buffer length mismatch".to_owned());
        }
        if snap.mla_kv_layers.len() != mla_n {
            return Err(format!(
                "snapshot mla_kv_layers {} != expected {mla_n}",
                snap.mla_kv_layers.len()
            ));
        }
        let expected_kv_bytes = if st.kv_int8 {
            snap.pos * (self.cfg.kv_lora + 4)
        } else {
            snap.pos * self.cfg.kv_lora * 2
        };
        for (idx, buf) in snap.mla_kv_layers.iter().enumerate() {
            if buf.len() != expected_kv_bytes {
                return Err(format!(
                    "snapshot mla_kv_layers[{idx}] bytes {} != expected {expected_kv_bytes}",
                    buf.len()
                ));
            }
        }
        if let Some(dsa) = st.dsa.as_ref() {
            let tail = snap.pos % DSA_KPOOL;
            let exp_tail = tail * DSA_DIM * 2;
            let exp_pk = (snap.pos / DSA_KPOOL).min(dsa.pk_cap) * DSA_DIM * 2;
            if snap.dsa_ik_layers.len() != mla_n
                || snap.dsa_ig_layers.len() != mla_n
                || snap.dsa_pk_layers.len() != mla_n
            {
                return Err("snapshot missing DSA layers for active DSA state".to_owned());
            }
            for idx in 0..mla_n {
                if snap.dsa_ik_layers[idx].len() != exp_tail
                    || snap.dsa_ig_layers[idx].len() != exp_tail
                    || snap.dsa_pk_layers[idx].len() != exp_pk
                {
                    return Err(format!("snapshot DSA layer {idx} byte length mismatch"));
                }
            }
        } else if !snap.dsa_ik_layers.is_empty()
            || !snap.dsa_ig_layers.is_empty()
            || !snap.dsa_pk_layers.is_empty()
        {
            return Err("snapshot contains DSA layers for non-DSA state".to_owned());
        }
        match (self.drafter.as_ref(), snap.drafter_rings.as_ref()) {
            (None, None) => {}
            (Some(dr), Some((rk, rv, from_pos))) => {
                dr.validate_rings(rk, rv, *from_pos, snap.pos)?;
            }
            _ => return Err("snapshot drafter presence mismatch".to_owned()),
        }
        if let Some(ref logits) = snap.last_logits {
            if logits.len() != self.cfg.vocab {
                return Err(format!(
                    "snapshot logits len {} != vocab {}",
                    logits.len(),
                    self.cfg.vocab
                ));
            }
        }
        Ok(())
    }

    fn restore_prefix_snapshot_ref(
        &mut self,
        st: &mut Glm53State,
        snap: &PrefixSnapshot,
    ) -> m3tis_cuda::Result<(usize, Option<Vec<f32>>)> {
        if let Err(msg) = self.validate_prefix_snapshot(st, snap) {
            return Err(m3tis_cuda::CudaError {
                op: "Glm53Model::restore_prefix_snapshot_ref",
                code: 1,
                msg,
            });
        }
        st.pos = 0;
        st.kda_cur = 0;
        st.live_tokens.clear();
        st.ngram_index.clear();
        st.live_is_exact = false;
        st.pending_verify = None;
        let mla_n = self.cfg.mla_layers();
        let used_toks = snap.pos.min(st.max_ctx);
        let copy_res = (|| -> m3tis_cuda::Result<()> {
            unsafe {
                self.compute_stream.htod_async(
                    st.kda_rec[0].ptr(),
                    snap.kda_rec.as_ptr(),
                    snap.kda_rec.len(),
                )?;
                self.compute_stream.htod_async(
                    st.kda_conv.ptr(),
                    snap.kda_conv.as_ptr(),
                    snap.kda_conv.len(),
                )?;
                if st.kv_int8 {
                    let q8_stride = st.max_ctx * self.cfg.kv_lora;
                    let sc_stride = st.max_ctx * 4;
                    let q8_bytes = used_toks * self.cfg.kv_lora;
                    let sc_bytes = used_toks * 4;
                    let kv_sc = st.mla_kv_sc.as_ref().expect("kv_int8 requires mla_kv_sc");
                    for idx in 0..mla_n {
                        let buf = &snap.mla_kv_layers[idx];
                        if buf.len() == q8_bytes + sc_bytes && used_toks > 0 {
                            self.compute_stream.htod_async(
                                st.mla_kv.at(idx * q8_stride),
                                buf.as_ptr(),
                                q8_bytes,
                            )?;
                            self.compute_stream.htod_async(
                                kv_sc.at(idx * sc_stride),
                                buf.as_ptr().add(q8_bytes),
                                sc_bytes,
                            )?;
                        }
                    }
                } else {
                    let mla_kv_stride = st.max_ctx * self.cfg.kv_lora * 2;
                    for idx in 0..mla_n {
                        let buf = &snap.mla_kv_layers[idx];
                        if !buf.is_empty() {
                            self.compute_stream.htod_async(
                                st.mla_kv.at(idx * mla_kv_stride),
                                buf.as_ptr(),
                                buf.len(),
                            )?;
                        }
                    }
                }
                if let Some(dsa) = st.dsa.as_ref() {
                    if snap.dsa_pk_layers.len() == mla_n {
                        let row_bytes = DSA_DIM * 2;
                        let ik_stride = dsa.ik_cap * row_bytes;
                        let pk_stride = dsa.pk_cap * row_bytes;
                        let tail = snap.pos % DSA_KPOOL;
                        let tail_start = snap.pos - tail;
                        for idx in 0..mla_n {
                            if snap.dsa_ik_layers.len() == mla_n
                                && snap.dsa_ik_layers[idx].len() == tail * row_bytes
                            {
                                for q in 0..tail {
                                    let slot = (tail_start + q) % dsa.ik_cap;
                                    self.compute_stream.htod_async(
                                        dsa.ik.at(idx * ik_stride + slot * row_bytes),
                                        snap.dsa_ik_layers[idx].as_ptr().add(q * row_bytes),
                                        row_bytes,
                                    )?;
                                    self.compute_stream.htod_async(
                                        dsa.ig.at(idx * ik_stride + slot * row_bytes),
                                        snap.dsa_ig_layers[idx].as_ptr().add(q * row_bytes),
                                        row_bytes,
                                    )?;
                                }
                            }
                            if !snap.dsa_pk_layers[idx].is_empty() {
                                self.compute_stream.htod_async(
                                    dsa.pk.at(idx * pk_stride),
                                    snap.dsa_pk_layers[idx].as_ptr(),
                                    snap.dsa_pk_layers[idx].len(),
                                )?;
                            }
                        }
                    }
                }
            }
            if let (Some(dr), Some((rk, rv, from_pos))) =
                (self.drafter.as_mut(), snap.drafter_rings.as_ref())
            {
                dr.restore_rings(&self.compute_stream, rk, rv, *from_pos, snap.pos)?;
            }
            Ok(())
        })();
        let sync_res = self.compute_stream.synchronize();
        copy_res?;
        sync_res?;

        st.pos = snap.pos;
        st.live_tokens.extend_from_slice(&snap.tokens);
        st.live_is_exact = true;
        let matched = snap.tokens.len();
        let logits = snap.last_logits.clone();
        self.prefix_cache.hits += 1;
        self.prefix_cache.tokens_reused += matched as u64;
        Ok((matched, logits))
    }

    fn restore_prefix_snapshot(
        &mut self,
        st: &mut Glm53State,
        snap_idx: usize,
    ) -> m3tis_cuda::Result<(usize, Option<Vec<f32>>)> {
        self.prefix_cache.clock += 1;
        let clock = self.prefix_cache.clock;
        self.prefix_cache.entries[snap_idx].last_used = clock;
        // Swap out briefly to satisfy borrow checker without cloning the 155 MiB snapshot
        let mut tmp = PrefixSnapshot {
            tokens: Vec::new(),
            pos: 0,
            kda_rec: Vec::new(),
            kda_conv: Vec::new(),
            mla_kv_layers: Vec::new(),
            dsa_ik_layers: Vec::new(),
            dsa_ig_layers: Vec::new(),
            dsa_pk_layers: Vec::new(),
            drafter_rings: None,
            last_logits: None,
            last_used: 0,
        };
        std::mem::swap(&mut self.prefix_cache.entries[snap_idx], &mut tmp);
        let res = self.restore_prefix_snapshot_ref(st, &tmp);
        std::mem::swap(&mut self.prefix_cache.entries[snap_idx], &mut tmp);
        res
    }

    /// Prefill `prompt_tokens` while checking BOTH Host-RAM LRU and Persistent NVMe Disk prefix caches!
    /// Returns `(first_logits, cached_tokens, loaded_from_disk)` and persists newly computed prefixes.
    pub fn prefill_with_prefix_cache(
        &mut self,
        st: &mut Glm53State,
        prompt_tokens: &[i32],
        _opts: ForwardOpts,
    ) -> Result<(Vec<f32>, usize, bool), Box<dyn Error>> {
        let bypass_cache = self.reap_profile.is_some() || self.reap_trace_dir.is_some() || self.wsp_probe_dir.is_some();
        let ram_best = if bypass_cache {
            None
        } else {
            self.prefix_cache.find_best_idx(prompt_tokens, st.max_ctx)
        };
        let ram_len = ram_best.map_or(0, |i| self.prefix_cache.entries[i].tokens.len());
        let disk_best = if bypass_cache {
            None
        } else {
            self.prefix_cache
                .disk
                .as_ref()
                .and_then(|d| d.find_best(prompt_tokens, &[], st.max_ctx, true))
        };
        let disk_len = disk_best.map_or(0, |(_, n)| n);

        let mut loaded_from_disk = false;
        let mut disk_direct_snap: Option<PrefixSnapshot> = None;
        let chosen_idx = if disk_len > ram_len {
            let (d_idx, _) = disk_best.unwrap();
            let t_disk = Instant::now();
            let loaded = self
                .prefix_cache
                .disk
                .as_mut()
                .unwrap()
                .load_stream(d_idx, read_glm_snapshot_payload);
            match loaded {
                Ok((meta, body)) => {
                    let snap = PrefixSnapshot {
                        tokens: meta.tokens,
                        pos: meta.pos,
                        kda_rec: body.kda_rec,
                        kda_conv: body.kda_conv,
                        mla_kv_layers: body.mla_kv_layers,
                        dsa_ik_layers: body.dsa_ik_layers,
                        dsa_ig_layers: body.dsa_ig_layers,
                        dsa_pk_layers: body.dsa_pk_layers,
                        drafter_rings: body.drafter_rings,
                        last_logits: body.last_logits,
                        last_used: 0,
                    };
                    if let Err(v_err) = self.validate_prefix_snapshot(st, &snap) {
                        eprintln!("[prefix-disk] warning: ignoring invalid GLM snapshot: {v_err}");
                        if let Some(d) = self.prefix_cache.disk.as_mut() {
                            d.drop_entry(d_idx);
                        }
                        ram_best
                    } else if snap.tokens.len() == prompt_tokens.len() && snap.last_logits.is_none() {
                        eprintln!(
                            "[prefix-disk] warning: exact-length GLM snapshot missing logits on disk; falling back"
                        );
                        if let Some(d) = self.prefix_cache.disk.as_mut() {
                            d.set_entry_has_logits(d_idx, false);
                        }
                        ram_best
                    } else {
                        eprintln!(
                            "[prefix-disk] hit {}/{} tok ({:.1} ms, {:.1} MiB)",
                            snap.tokens.len(),
                            prompt_tokens.len(),
                            t_disk.elapsed().as_secs_f64() * 1e3,
                            meta.file_size as f64 / (1024.0 * 1024.0),
                        );
                        loaded_from_disk = true;
                        self.prefix_cache.disk_hits += 1;
                        if self.prefix_cache.max_entries > 0 {
                            Some(self.prefix_cache.insert_ram_only(snap))
                        } else {
                            disk_direct_snap = Some(snap);
                            None
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[prefix-disk] warning: failed to load cached prefix: {e}");
                    ram_best
                }
            }
        } else {
            ram_best
        };

        let mut prefix_cached_tokens = 0usize;
        let first_logits = if let Some(ref snap) = disk_direct_snap {
            let (matched, maybe_logits) = self.restore_prefix_snapshot_ref(st, snap)?;
            prefix_cached_tokens = matched;
            if matched == prompt_tokens.len() {
                if let Some(lg) = maybe_logits {
                    lg
                } else {
                    self.reset_sequence(st)?;
                    prefix_cached_tokens = 0;
                    loaded_from_disk = false;
                    self.forward_prefill(st, prompt_tokens)?
                }
            } else {
                self.forward_prefill(st, &prompt_tokens[matched..])?
            }
        } else if let Some(snap_idx) = chosen_idx {
            let (matched, maybe_logits) = self.restore_prefix_snapshot(st, snap_idx)?;
            prefix_cached_tokens = matched;
            if matched == prompt_tokens.len() {
                if let Some(lg) = maybe_logits {
                    lg
                } else {
                    self.reset_sequence(st)?;
                    prefix_cached_tokens = 0;
                    loaded_from_disk = false;
                    self.forward_prefill(st, prompt_tokens)?
                }
            } else {
                self.forward_prefill(st, &prompt_tokens[matched..])?
            }
        } else {
            self.reset_sequence(st)?;
            self.forward_prefill(st, prompt_tokens)?
        };

        if !bypass_cache
            && (self.prefix_cache.max_entries > 0 || self.prefix_cache.disk.is_some())
            && st.live_is_exact
            && prompt_tokens.len() >= 8
            && prefix_cached_tokens < prompt_tokens.len()
        {
            let snap = self.capture_prefix_snapshot(
                st,
                prompt_tokens.to_vec(),
                Some(first_logits.clone()),
            )?;
            self.prefix_cache.insert(snap);
        }

        Ok((first_logits, prefix_cached_tokens, loaded_from_disk))
    }

    /// End-to-end streaming generation (prefill + DFlash2 greedy OR serial temperature/top-p sampling).
    /// Automatically reuses matching Host-RAM Prefix KV/KDA snapshots to skip redundant prompt prefill
    /// across multi-turn chats while keeping Tier-1 VRAM & Tier-2 Pinned RAM expert caches warm!
    /// `on_token(id)` is invoked immediately for each emitted token; return `false` to stop early.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream<F>(
        &mut self,
        st: &mut Glm53State,
        prompt_tokens: &[i32],
        max_tokens: usize,
        max_drafts: usize,
        conf_threshold: f64,
        temperature: f32,
        top_p: f32,
        mut seed: u64,
        opts: ForwardOpts,
        mut on_token: F,
    ) -> Result<GenerateResult, Box<dyn Error>>
    where
        F: FnMut(i32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err("empty prompt tokens".into());
        }
        if prompt_tokens.len() > st.max_ctx {
            return Err(format!(
                "prompt length {} > max_ctx {}",
                prompt_tokens.len(),
                st.max_ctx
            )
            .into());
        }
        if max_tokens == 0 && self.reap_profile.is_none() && self.reap_trace_dir.is_none() && self.wsp_probe_dir.is_none() {
            return Ok(GenerateResult {
                prompt_tokens: prompt_tokens.len(),
                finish_reason: "length",
                ..GenerateResult::default()
            });
        }
        let t_pf = Instant::now();
        let (first_logits, prefix_cached_tokens, prefix_from_disk) =
            self.prefill_with_prefix_cache(st, prompt_tokens, opts)?;
        let prefill_secs = t_pf.elapsed().as_secs_f64();
        if max_tokens == 0 {
            return Ok(GenerateResult {
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens,
                prefix_from_disk,
                prefill_secs,
                finish_reason: "length",
                ..GenerateResult::default()
            });
        }

        let dice_seed = if seed == 0 { 0x9E37_79B9_7F4A_7C15u64 } else { seed };
        let dice_cfg = crate::dice::dice_config(dice_seed, temperature, top_p);
        let first_tok = if let Some(dcfg) = dice_cfg {
            dice_sample_host_f32(
                &first_logits,
                self.cfg.vocab,
                dcfg.seed,
                prompt_tokens.len() as u64,
                dcfg.temperature,
                dcfg.top_p,
                0.0,
            )
        } else {
            sample_logits(&first_logits, temperature, top_p, &mut seed)
        };
        let mut generated = Vec::with_capacity(max_tokens.min(4096));
        let mut committed_tokens = prompt_tokens.to_vec();
        let mut spec_stats = SpecDecodeStats::default();
        let mut finish_reason = "length";

        let t_dec = Instant::now();
        if self.cfg.eos_tokens.contains(&first_tok) {
            return Ok(GenerateResult {
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens,
                prefix_from_disk,
                generated_tokens: generated,
                decode_steps: 0,
                prefill_secs,
                decode_secs: t_dec.elapsed().as_secs_f64(),
                spec_stats,
                finish_reason: "stop",
            });
        }
        generated.push(first_tok);
        if !on_token(first_tok) {
            return Ok(GenerateResult {
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens,
                prefix_from_disk,
                generated_tokens: generated,
                decode_steps: 0,
                prefill_secs,
                decode_secs: t_dec.elapsed().as_secs_f64(),
                spec_stats,
                finish_reason: "stop",
            });
        }

        let is_greedy = crate::dice::is_effective_greedy(temperature, top_p);
        let use_dflash = self.drafter.is_some() && (is_greedy || dice_cfg.is_some());
        let use_self_spec = !use_dflash && opts.self_spec_k > 0 && is_greedy;
        let d = self.cfg.hidden;
        let vocab = self.cfg.vocab;
        let mut anchor = first_tok;
        let mut decode_steps = 0usize;

        if use_dflash {
            let mut ctrl = AdaptiveDraftCtrl::new(opts.adaptive_draft, max_drafts);
            let use_hs = crate::hybridspec::hybridspec_enabled();
            let mut hs_ctrl = crate::hybridspec::HybridSpecController::new(
                st.max_verify,
                crate::hybridspec::VerifyCostTier::TieredStreaming,
            );
            while generated.len() < max_tokens && st.pos + 1 < st.max_ctx {
                let remain_gen = max_tokens.saturating_sub(generated.len());
                let (raw_k, is_probe) = Self::dflash_next_k(st, opts, &mut ctrl);
                let cur_k = raw_k.min(remain_gen.saturating_sub(1));
                if cur_k == 0 {
                    // Ultra-fast serial step (keeps DFlash2 target KV rings 100% synchronized!)
                    let ts0 = Instant::now();
                    let next_tok = if let Some(dcfg) = dice_cfg {
                        self.forward_dice_id(st, anchor, opts, dcfg)?
                    } else {
                        self.forward_greedy_id(st, anchor, opts)?
                    };
                    decode_steps += 1;
                    ctrl.record_serial(ts0.elapsed().as_secs_f64(), is_probe);
                    committed_tokens.push(anchor);
                    if self.cfg.eos_tokens.contains(&next_tok) {
                        finish_reason = "stop";
                        break;
                    }
                    generated.push(next_tok);
                    if !on_token(next_tok) {
                        finish_reason = "stop";
                        break;
                    }
                    anchor = next_tok;
                    continue;
                }
                let tr_start = Instant::now();
                let td0 = Instant::now();
                // Always draft with DFlash2 when loaded: on 320B 3-tier streaming, DFlash2 (~2.8 ms/rd)
                // outperforms blind 6-gram prompt copy (98.9% vs 86% edit accept -> avoids ~96 ms wasted verify rounds).
                let eff_conf = if use_hs { 0.0 } else { conf_threshold };
                let mut tree: DraftTree = {
                    let dr = self.drafter.as_mut().unwrap();
                    let lin = &self.lin;
                    let glm = &self.glm;
                    let lm_head = &self.lm_head;
                    let embed_slice = self.embed_host.as_slice();
                    if opts.tree_verify && st.max_verify > DF_BLOCK {
                        if let Some(dcfg) = dice_cfg {
                            dr.propose_tree_dice(
                                &self.compute_stream,
                                lin,
                                glm,
                                embed_slice,
                                |stream, x_ptr, out_ptr, r| {
                                    lm_head.apply(lin, stream, x_ptr, d, out_ptr, vocab, r, true)
                                },
                                anchor,
                                st.pos,
                                cur_k,
                                eff_conf,
                                st.max_verify,
                                dcfg,
                            )?
                        } else {
                            dr.propose_tree(
                                &self.compute_stream,
                                lin,
                                glm,
                                embed_slice,
                                |stream, x_ptr, out_ptr, r| {
                                    lm_head.apply(lin, stream, x_ptr, d, out_ptr, vocab, r, true)
                                },
                                anchor,
                                st.pos,
                                cur_k,
                                eff_conf,
                                st.max_verify,
                            )?
                        }
                    } else {
                        let (primary, row_cum_probs) = if let Some(dcfg) = dice_cfg {
                            dr.propose_dice(
                                &self.compute_stream,
                                lin,
                                glm,
                                embed_slice,
                                |stream, x_ptr, out_ptr, r| {
                                    lm_head.apply(lin, stream, x_ptr, d, out_ptr, vocab, r, true)
                                },
                                anchor,
                                st.pos,
                                cur_k,
                                eff_conf,
                                dcfg,
                            )?
                        } else {
                            dr.propose(
                                &self.compute_stream,
                                lin,
                                glm,
                                embed_slice,
                                |stream, x_ptr, out_ptr, r| {
                                    lm_head.apply(lin, stream, x_ptr, d, out_ptr, vocab, r, true)
                                },
                                anchor,
                                st.pos,
                                cur_k,
                                eff_conf,
                            )?
                        };
                        let fpos = primary.len();
                        DraftTree {
                            primary,
                            row_cum_probs,
                            fork_pos: fpos,
                            branch_b: Vec::new(),
                            branch_b_ev_gain: 0.0,
                        }
                    }
                };
                let hs_pred_acc = if use_hs {
                    Some(trim_draft_tree_hybridspec(&mut tree, &hs_ctrl))
                } else {
                    None
                };
                spec_stats.draft_secs += td0.elapsed().as_secs_f64();

                let has_b = !tree.branch_b.is_empty();
                let trunk_len = 1 + tree.fork_pos;
                let branch_b_start = if has_b { 1 + tree.primary.len() } else { 0 };
                let mut verify_toks = Vec::with_capacity(1 + tree.primary.len() + tree.branch_b.len());
                verify_toks.push(anchor);
                verify_toks.extend_from_slice(&tree.primary);
                verify_toks.extend_from_slice(&tree.branch_b);
                let rows = verify_toks.len();

                let tv0 = Instant::now();
                let pred_ids = if has_b {
                    if let Some(dcfg) = dice_cfg {
                        self.verify_tree_dice(st, &verify_toks, trunk_len, branch_b_start, opts, dcfg)?
                    } else {
                        self.verify_tree(st, &verify_toks, trunk_len, branch_b_start, opts)?
                    }
                } else if let Some(dcfg) = dice_cfg {
                    self.verify_block_dice(st, &verify_toks, Some(&tree.row_cum_probs), opts, dcfg)?
                } else {
                    self.verify_block_probs(st, &verify_toks, Some(&tree.row_cum_probs), opts)?
                };
                spec_stats.verify_secs += tv0.elapsed().as_secs_f64();

                let (accepted_toks, next_anchor, branch_b_won) =
                    self.eval_tree_acceptance(&tree, &pred_ids, branch_b_start);
                let accepted = accepted_toks.len();

                let mut stop_now = false;
                let mut commit_acc = accepted;
                for (i, &dtok) in accepted_toks.iter().enumerate() {
                    if generated.len() >= max_tokens {
                        stop_now = true;
                        commit_acc = i;
                        break;
                    }
                    if self.cfg.eos_tokens.contains(&dtok) {
                        finish_reason = "stop";
                        stop_now = true;
                        commit_acc = i;
                        break;
                    }
                    generated.push(dtok);
                    if !on_token(dtok) {
                        finish_reason = "stop";
                        stop_now = true;
                        commit_acc = i;
                        break;
                    }
                    if generated.len() >= max_tokens {
                        stop_now = true;
                        commit_acc = i;
                        break;
                    }
                }
                if !stop_now {
                    if generated.len() >= max_tokens {
                        stop_now = true;
                    } else if self.cfg.eos_tokens.contains(&next_anchor) {
                        finish_reason = "stop";
                        stop_now = true;
                    } else {
                        generated.push(next_anchor);
                        if !on_token(next_anchor) {
                            finish_reason = "stop";
                            stop_now = true;
                        }
                    }
                }

                let keep = commit_acc + 1;
                let b_won_commit = branch_b_won && keep > trunk_len;
                spec_stats.rounds += 1;
                spec_stats.total_drafted += tree.primary.len() + tree.branch_b.len();
                spec_stats.total_accepted += commit_acc;
                if b_won_commit {
                    spec_stats.tree_b_wins += 1;
                    spec_stats.tree_b_accepted += commit_acc.saturating_sub(tree.fork_pos);
                }

                let tc0 = Instant::now();
                if has_b {
                    self.commit_verify_tree(st, rows, trunk_len, branch_b_start, keep, b_won_commit)?;
                } else {
                    self.commit_verify(st, rows, keep)?;
                }
                committed_tokens.push(anchor);
                committed_tokens.extend_from_slice(&accepted_toks[..commit_acc]);
                decode_steps += keep;
                spec_stats.commit_secs += tc0.elapsed().as_secs_f64();
                let round_secs = tr_start.elapsed().as_secs_f64();
                ctrl.record_round(keep, round_secs, is_probe);
                if let Some(pred_acc) = hs_pred_acc {
                    if !stop_now {
                        hs_ctrl.observe_round(rows, pred_acc, accepted, round_secs * 1000.0);
                    }
                }

                if stop_now || generated.len() >= max_tokens {
                    break;
                }
                anchor = next_anchor;
            }
            self.compute_stream.synchronize()?;
        } else if use_self_spec {
            let k_max = opts.self_spec_k.clamp(1, st.max_verify.saturating_sub(1));
            let rec_bytes = st.kda_rec[0].len();
            let conv_bytes = st.kda_conv.len();
            if st.ngram_copy_enabled {
                st.ngram_index.clear();
                st.ngram_index.extend_tokens(&st.live_tokens);
            }
            while generated.len() < max_tokens && st.pos + 1 < st.max_ctx {
                let max_room = (st.max_ctx - 1 - st.pos).min(k_max);
                let remain_gen = max_tokens.saturating_sub(generated.len());
                let copy_d = max_room.min(DF_BLOCK - 1).min(remain_gen.saturating_sub(1));
                let td0 = Instant::now();
                let (copied, used_lookup) = if st.ngram_copy_enabled && copy_d >= 2 {
                    match st
                        .ngram_index
                        .propose(anchor, copy_d)
                        .filter(|p| p.is_standalone_accepted())
                    {
                        Some(lp) => {
                            let take = lp.tokens.len().min(copy_d);
                            (Some(lp.tokens[..take].to_vec()), true)
                        }
                        None => (None, false),
                    }
                } else {
                    (None, false)
                };
                let drafts = if let Some(c) = copied {
                    c
                } else {
                    let saved_pos = st.pos;
                    let saved_cur = st.kda_cur;
                    let scratch_cur = 1 - saved_cur;
                    self.compute_stream.dtod_async(
                        st.kda_rec[scratch_cur].ptr(),
                        st.kda_rec[saved_cur].ptr(),
                        rec_bytes,
                    )?;
                    self.compute_stream.dtod_async(
                        st.kda_conv_bak.ptr(),
                        st.kda_conv.ptr(),
                        conv_bytes,
                    )?;
                    st.kda_cur = scratch_cur;

                    let mut drafts = Vec::with_capacity(max_room);
                    let mut oracle_keys: Vec<usize> = Vec::new();
                    let mut oracle_cursor = 0usize;
                    let mut cur_tok = anchor;
                    let e_cnt = self.cfg.num_experts;
                    let moe_n = self.cfg.moe_layers();
                    let slots = self.cfg.top_k + 1;
                    for step_i in 0..max_room {
                        self.forward_chunk(st, &[cur_tok], opts, ChunkMode::DraftResident, false, true)?;
                        let pred = st.h_argmax_ids.as_i32_mut()[0];
                        let prob = st.h_argmax_probs.as_f32_mut()[0];
                        drafts.push(pred);
                        // Oracle NVMe Prefetch: draft step 0 ran on `anchor` (row 0 of verify_block!), so its
                        // 42-layer router picks predict the exact cold experts needed ~45 ms later!
                        if step_i == 0 {
                            let hp = &st.h_all_picks.as_i32_mut()[..moe_n * slots];
                            for ml in 0..moe_n {
                                let base_key = ml * e_cnt;
                                for k_rank in 0..self.cfg.top_k {
                                    let p = hp[ml * slots + k_rank];
                                    if p >= 0 && (p as usize) < e_cnt {
                                        let gk = base_key + (p as usize);
                                        if self.pool.vram_cache.peek(gk).is_none()
                                            && self.pool.ram_cache.peek(gk).is_none()
                                            && self.pool.ram_cache.pending(gk).is_none()
                                            && !oracle_keys.contains(&gk)
                                        {
                                            oracle_keys.push(gk);
                                        }
                                    }
                                }
                            }
                        }
                        if oracle_cursor < oracle_keys.len() {
                            let _ = self.pool.poll_spec_only();
                            if self.pool.spec_inflight_count() == 0 {
                                let submitted = self
                                    .pool
                                    .start_spec_prefetch(&oracle_keys[oracle_cursor..], 8)
                                    .unwrap_or(0);
                                oracle_cursor += submitted.max(1);
                            }
                        }
                        if self.cfg.eos_tokens.contains(&pred) {
                            break;
                        }
                        if opts.self_spec_conf > 0.0 && prob < opts.self_spec_conf {
                            break;
                        }
                        cur_tok = pred;
                    }
                    st.pos = saved_pos;
                    st.live_tokens.truncate(saved_pos);
                    st.pending_verify = None;
                    st.kda_cur = saved_cur;
                    self.compute_stream.dtod_async(
                        st.kda_conv.ptr(),
                        st.kda_conv_bak.ptr(),
                        conv_bytes,
                    )?;
                    drafts
                };
                spec_stats.draft_secs += td0.elapsed().as_secs_f64();

                let mut verify_toks = Vec::with_capacity(1 + drafts.len());
                verify_toks.push(anchor);
                verify_toks.extend_from_slice(&drafts);
                let rows = verify_toks.len();

                let tv0 = Instant::now();
                let pred_ids = self.verify_block(st, &verify_toks, opts)?;
                spec_stats.verify_secs += tv0.elapsed().as_secs_f64();

                let max_acc = drafts.len().min(pred_ids.len().saturating_sub(1));
                let mut accepted = 0usize;
                for i in 0..max_acc {
                    if pred_ids[i] == drafts[i] {
                        accepted += 1;
                        if self.cfg.eos_tokens.contains(&drafts[i]) {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                let keep = accepted + 1;
                spec_stats.rounds += 1;
                spec_stats.total_drafted += drafts.len();
                spec_stats.total_accepted += accepted;

                let mut stop_now = false;
                for &dtok in &drafts[..accepted] {
                    if self.cfg.eos_tokens.contains(&dtok) {
                        finish_reason = "stop";
                        stop_now = true;
                        break;
                    }
                    if generated.len() >= max_tokens {
                        stop_now = true;
                        break;
                    }
                    generated.push(dtok);
                    if !on_token(dtok) {
                        finish_reason = "stop";
                        stop_now = true;
                        break;
                    }
                }
                let next_anchor = pred_ids[accepted];
                if !stop_now {
                    if self.cfg.eos_tokens.contains(&next_anchor) {
                        finish_reason = "stop";
                        stop_now = true;
                    } else if generated.len() < max_tokens {
                        generated.push(next_anchor);
                        if !on_token(next_anchor) {
                            finish_reason = "stop";
                            stop_now = true;
                        }
                    } else {
                        stop_now = true;
                    }
                }

                let tc0 = Instant::now();
                self.commit_verify(st, rows, keep)?;
                if st.ngram_copy_enabled {
                    st.ngram_index.record_accepted(accepted, used_lookup);
                    st.ngram_index.extend_tokens(&verify_toks[..keep]);
                }
                committed_tokens.extend_from_slice(&verify_toks[..keep]);
                decode_steps += keep;
                spec_stats.commit_secs += tc0.elapsed().as_secs_f64();

                if stop_now || generated.len() >= max_tokens {
                    break;
                }
                anchor = next_anchor;
            }
            self.compute_stream.synchronize()?;
        } else {
            let is_greedy = crate::dice::is_effective_greedy(temperature, top_p);
            while generated.len() < max_tokens && st.pos + 1 < st.max_ctx {
                let next_tok = if is_greedy {
                    self.forward_greedy_id(st, anchor, opts)?
                } else if let Some(dcfg) = dice_cfg {
                    self.forward_dice_id(st, anchor, opts, dcfg)?
                } else {
                    let logits = self.forward(st, &[anchor], opts)?;
                    sample_logits(&logits, temperature, top_p, &mut seed)
                };
                decode_steps += 1;
                committed_tokens.push(anchor);
                if self.cfg.eos_tokens.contains(&next_tok) {
                    finish_reason = "stop";
                    break;
                }
                generated.push(next_tok);
                if !on_token(next_tok) {
                    finish_reason = "stop";
                    break;
                }
                anchor = next_tok;
            }
        }

        let decode_secs = t_dec.elapsed().as_secs_f64();

        // Save turn-end prefix snapshot so multi-turn follow-ups skip the entire prior conversation
        // (only when every committed decode step used exact top-k routing!).
        if self.wsp_probe_dir.is_none()
            && (self.prefix_cache.max_entries > 0 || self.prefix_cache.disk.is_some())
            && st.live_is_exact
            && committed_tokens.len() > prompt_tokens.len()
            && st.pos == committed_tokens.len()
        {
            let snap = self.capture_prefix_snapshot(st, committed_tokens, None)?;
            self.prefix_cache.insert(snap);
        }

        Ok(GenerateResult {
            prompt_tokens: prompt_tokens.len(),
            prefix_cached_tokens,
            prefix_from_disk,
            generated_tokens: generated,
            decode_steps,
            prefill_secs,
            decode_secs,
            spec_stats,
            finish_reason,
        })
    }
}

#[derive(Clone, Copy)]
enum GlmDenseMode {
    Bf16,
    Q4,
    Q3,
}

impl GlmDenseMode {
    fn as_u8(self) -> u8 {
        match self {
            Self::Bf16 => 0,
            Self::Q4 => 1,
            Self::Q3 => 2,
        }
    }
}

fn write_glm_linear(
    w: &mut WeightCacheWriter<'_>,
    stream: &Stream,
    key: &str,
    lin: &LinearWeight,
) -> Result<(), Box<dyn Error>> {
    match lin {
        LinearWeight::Q4(q) => w.write_q4(stream, key, q),
        LinearWeight::Q3(q) => w.write_q3(stream, key, q),
        LinearWeight::Bf16 { buf, .. } => w.write_raw_buf(stream, key, buf),
    }
}

#[allow(clippy::too_many_arguments)]
fn read_glm_linear(
    r: &mut WeightCacheReader,
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    key: &str,
    n: usize,
    k: usize,
    mode: GlmDenseMode,
) -> Result<LinearWeight, Box<dyn Error>> {
    match mode {
        GlmDenseMode::Q4 => Ok(LinearWeight::Q4(r.read_q4(ctx, stream, key, n, k)?)),
        GlmDenseMode::Q3 => Ok(LinearWeight::Q3(r.read_q3(ctx, stream, key, n, k)?)),
        GlmDenseMode::Bf16 => {
            let buf = r.read_raw_buf(ctx, stream, key, Some(n * k * 2))?;
            Ok(LinearWeight::Bf16 { buf, n, k })
        }
    }
}

fn save_glm_dense_to_cache(
    w: &mut WeightCacheWriter<'_>,
    stream: &Stream,
    final_norm: &DeviceBuf,
    lm_head: &LinearWeight,
    layers: &[LayerWeights],
) -> Result<(), Box<dyn Error>> {
    w.write_raw_buf(stream, "final_norm", final_norm)?;
    write_glm_linear(w, stream, "lm_head", lm_head)?;
    for (l, lw) in layers.iter().enumerate() {
        let lp = format!("l{l}");
        w.write_raw_buf(stream, &format!("{lp}.hc_a.fn"), &lw.attn_hc.fn_w)?;
        w.write_raw_buf(stream, &format!("{lp}.hc_a.base"), &lw.attn_hc.base)?;
        w.write_raw_buf(stream, &format!("{lp}.hc_a.scale"), &lw.attn_hc.scale)?;
        w.write_raw_buf(stream, &format!("{lp}.hc_f.fn"), &lw.ffn_hc.fn_w)?;
        w.write_raw_buf(stream, &format!("{lp}.hc_f.base"), &lw.ffn_hc.base)?;
        w.write_raw_buf(stream, &format!("{lp}.hc_f.scale"), &lw.ffn_hc.scale)?;
        w.write_raw_buf(stream, &format!("{lp}.in_norm"), &lw.in_norm)?;
        w.write_raw_buf(stream, &format!("{lp}.post_norm"), &lw.post_norm)?;
        match &lw.mixer {
            MixerWeights::Kda { w: kw, .. } => {
                write_glm_linear(w, stream, &format!("{lp}.kda.qkv"), &kw.qkv_proj)?;
                w.write_raw_buf(stream, &format!("{lp}.kda.fgb"), &kw.fgb_proj)?;
                w.write_raw_buf(stream, &format!("{lp}.kda.fb"), &kw.f_b_proj)?;
                w.write_raw_buf(stream, &format!("{lp}.kda.gb"), &kw.g_b_proj)?;
                write_glm_linear(w, stream, &format!("{lp}.kda.o"), &kw.o_proj)?;
                w.write_raw_buf(stream, &format!("{lp}.kda.conv"), &kw.conv_w)?;
                w.write_raw_buf(stream, &format!("{lp}.kda.alog"), &kw.a_log)?;
                w.write_raw_buf(stream, &format!("{lp}.kda.dt"), &kw.dt_bias)?;
                w.write_raw_buf(stream, &format!("{lp}.kda.onorm"), &kw.o_norm)?;
            }
            MixerWeights::Mla { w: mw, .. } => {
                write_glm_linear(w, stream, &format!("{lp}.mla.qa"), &mw.q_a_proj)?;
                w.write_raw_buf(stream, &format!("{lp}.mla.qan"), &mw.q_a_norm)?;
                write_glm_linear(w, stream, &format!("{lp}.mla.qb"), &mw.q_b_proj)?;
                write_glm_linear(w, stream, &format!("{lp}.mla.kva"), &mw.kv_a_proj)?;
                w.write_raw_buf(stream, &format!("{lp}.mla.kvan"), &mw.kv_a_norm)?;
                w.write_raw_buf(stream, &format!("{lp}.mla.wk"), &mw.wk)?;
                w.write_raw_buf(stream, &format!("{lp}.mla.wv"), &mw.wv)?;
                write_glm_linear(w, stream, &format!("{lp}.mla.o"), &mw.o_proj)?;
                if let Some(ref ix) = mw.indexer {
                    w.write_raw_buf(stream, &format!("{lp}.dsa.wk"), &ix.wk)?;
                    w.write_raw_buf(stream, &format!("{lp}.dsa.wp"), &ix.w_proj)?;
                    w.write_raw_buf(stream, &format!("{lp}.dsa.gate"), &ix.gate)?;
                    w.write_raw_buf(stream, &format!("{lp}.dsa.knw"), &ix.k_norm_w)?;
                    w.write_raw_buf(stream, &format!("{lp}.dsa.knb"), &ix.k_norm_b)?;
                    w.write_raw_buf(stream, &format!("{lp}.dsa.ape"), &ix.ape)?;
                    write_glm_linear(w, stream, &format!("{lp}.dsa.wqb"), &ix.wq_b)?;
                }
            }
        }
        match &lw.ffn {
            FfnWeights::Dense(dm) => {
                write_glm_linear(w, stream, &format!("{lp}.mlp.gate"), &dm.gate)?;
                write_glm_linear(w, stream, &format!("{lp}.mlp.up"), &dm.up)?;
                write_glm_linear(w, stream, &format!("{lp}.mlp.down"), &dm.down)?;
            }
            FfnWeights::Moe(em) => {
                w.write_raw_buf(stream, &format!("{lp}.moe.router"), &em.router)?;
                w.write_raw_buf(stream, &format!("{lp}.moe.bias"), &em.bias)?;
                write_glm_linear(w, stream, &format!("{lp}.moe.sgu"), &em.shared_gu)?;
                write_glm_linear(w, stream, &format!("{lp}.moe.sdown"), &em.shared_down)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn try_load_glm_dense_from_cache(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    cfg: &Glm53Config,
    dense_mode: GlmDenseMode,
    moe_dense_mode: GlmDenseMode,
    head_mode: GlmDenseMode,
    has_dsa: bool,
    r: &mut WeightCacheReader,
) -> Result<(DeviceBuf, LinearWeight, Vec<LayerWeights>, usize), Box<dyn Error>> {
    let final_norm = r.read_raw_buf(ctx, stream, "final_norm", Some(cfg.hidden * 2))?;
    let lm_head = read_glm_linear(r, ctx, stream, "lm_head", cfg.vocab, cfg.hidden, head_mode)?;
    let mut dense_vram_bytes = final_norm.len() + lm_head.vram_bytes();
    let mut layers = Vec::with_capacity(cfg.num_layers);
    let mut kda_idx = 0usize;
    let mut mla_idx = 0usize;
    let mut moe_idx = 0usize;
    let n_kda = cfg.kda_heads * cfg.kda_dim;

    for l in 0..cfg.num_layers {
        let lp = format!("l{l}");
        let hc_fn_b = st.get(&format!("{PREFIX}layers.{l}.hc_attn_fn"))?.nbytes;
        let hc_base_b = st.get(&format!("{PREFIX}layers.{l}.hc_attn_base"))?.nbytes;
        let hc_scale_b = st.get(&format!("{PREFIX}layers.{l}.hc_attn_scale"))?.nbytes;
        let attn_hc = HcWeights {
            fn_w: r.read_raw_buf(ctx, stream, &format!("{lp}.hc_a.fn"), Some(hc_fn_b))?,
            base: r.read_raw_buf(ctx, stream, &format!("{lp}.hc_a.base"), Some(hc_base_b))?,
            scale: r.read_raw_buf(ctx, stream, &format!("{lp}.hc_a.scale"), Some(hc_scale_b))?,
        };
        let ffn_hc = HcWeights {
            fn_w: r.read_raw_buf(ctx, stream, &format!("{lp}.hc_f.fn"), Some(hc_fn_b))?,
            base: r.read_raw_buf(ctx, stream, &format!("{lp}.hc_f.base"), Some(hc_base_b))?,
            scale: r.read_raw_buf(ctx, stream, &format!("{lp}.hc_f.scale"), Some(hc_scale_b))?,
        };
        let in_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.in_norm"), Some(cfg.hidden * 2))?;
        let post_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.post_norm"), Some(cfg.hidden * 2))?;

        let layer_lin_mode = if cfg.is_moe(l) { moe_dense_mode } else { dense_mode };
        let mixer = if !cfg.is_mla(l) {
            let qkv_proj = read_glm_linear(r, ctx, stream, &format!("{lp}.kda.qkv"), 3 * n_kda, cfg.hidden, layer_lin_mode)?;
            let fgb_proj = r.read_raw_buf(
                ctx,
                stream,
                &format!("{lp}.kda.fgb"),
                Some((2 * cfg.kda_dim + cfg.kda_heads) * cfg.hidden * 2),
            )?;
            let f_b_proj = r.read_raw_buf(ctx, stream, &format!("{lp}.kda.fb"), Some(n_kda * cfg.kda_dim * 2))?;
            let g_b_proj = r.read_raw_buf(ctx, stream, &format!("{lp}.kda.gb"), Some(n_kda * cfg.kda_dim * 2))?;
            let o_proj = read_glm_linear(r, ctx, stream, &format!("{lp}.kda.o"), cfg.hidden, n_kda, layer_lin_mode)?;
            let conv_w = r.read_raw_buf(ctx, stream, &format!("{lp}.kda.conv"), Some(cfg.kda_conv_c() * 4 * 4))?;
            let a_log = r.read_raw_buf(ctx, stream, &format!("{lp}.kda.alog"), Some(cfg.kda_heads * 4))?;
            let dt_bias = r.read_raw_buf(ctx, stream, &format!("{lp}.kda.dt"), Some(n_kda * 4))?;
            let o_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.kda.onorm"), Some(cfg.kda_dim * 2))?;
            let idx = kda_idx;
            kda_idx += 1;
            MixerWeights::Kda {
                idx,
                w: KdaWeights {
                    qkv_proj,
                    fgb_proj,
                    f_b_proj,
                    g_b_proj,
                    o_proj,
                    conv_w,
                    a_log,
                    dt_bias,
                    o_norm,
                },
            }
        } else {
            let q_a_proj = read_glm_linear(r, ctx, stream, &format!("{lp}.mla.qa"), cfg.q_lora, cfg.hidden, dense_mode)?;
            let q_a_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.mla.qan"), Some(cfg.q_lora * 2))?;
            let q_b_proj = read_glm_linear(
                r, ctx, stream, &format!("{lp}.mla.qb"), cfg.mla_heads * cfg.qk_nope, cfg.q_lora, layer_lin_mode,
            )?;
            let kv_a_proj = read_glm_linear(r, ctx, stream, &format!("{lp}.mla.kva"), cfg.kv_lora, cfg.hidden, dense_mode)?;
            let kv_a_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.mla.kvan"), Some(cfg.kv_lora * 2))?;
            let wk = r.read_raw_buf(
                ctx, stream, &format!("{lp}.mla.wk"), Some(cfg.mla_heads * cfg.kv_lora * cfg.qk_nope * 2),
            )?;
            let wv = r.read_raw_buf(
                ctx, stream, &format!("{lp}.mla.wv"), Some(cfg.mla_heads * cfg.dv * cfg.kv_lora * 2),
            )?;
            let o_proj = read_glm_linear(
                r, ctx, stream, &format!("{lp}.mla.o"), cfg.hidden, cfg.mla_heads * cfg.dv, layer_lin_mode,
            )?;
            let indexer = if has_dsa {
                Some(DsaIndexerWeights {
                    wk: r.read_raw_buf(ctx, stream, &format!("{lp}.dsa.wk"), Some(DSA_DIM * cfg.hidden * 2))?,
                    w_proj: r.read_raw_buf(ctx, stream, &format!("{lp}.dsa.wp"), Some(DSA_HEADS * cfg.hidden * 2))?,
                    gate: r.read_raw_buf(ctx, stream, &format!("{lp}.dsa.gate"), Some(DSA_DIM * cfg.hidden * 2))?,
                    k_norm_w: r.read_raw_buf(ctx, stream, &format!("{lp}.dsa.knw"), Some(DSA_DIM * 2))?,
                    k_norm_b: r.read_raw_buf(ctx, stream, &format!("{lp}.dsa.knb"), Some(DSA_DIM * 2))?,
                    ape: r.read_raw_buf(ctx, stream, &format!("{lp}.dsa.ape"), Some(DSA_KPOOL * DSA_DIM * 2))?,
                    wq_b: read_glm_linear(
                        r, ctx, stream, &format!("{lp}.dsa.wqb"), DSA_HEADS * DSA_DIM, cfg.q_lora, dense_mode,
                    )?,
                })
            } else {
                None
            };
            let idx = mla_idx;
            mla_idx += 1;
            MixerWeights::Mla {
                idx,
                w: MlaWeights {
                    q_a_proj,
                    q_a_norm,
                    q_b_proj,
                    kv_a_proj,
                    kv_a_norm,
                    wk,
                    wv,
                    o_proj,
                    indexer,
                },
            }
        };

        let ffn = if !cfg.is_moe(l) {
            FfnWeights::Dense(DenseMlpWeights {
                gate: read_glm_linear(r, ctx, stream, &format!("{lp}.mlp.gate"), cfg.dense_inter, cfg.hidden, dense_mode)?,
                up: read_glm_linear(r, ctx, stream, &format!("{lp}.mlp.up"), cfg.dense_inter, cfg.hidden, dense_mode)?,
                down: read_glm_linear(r, ctx, stream, &format!("{lp}.mlp.down"), cfg.hidden, cfg.dense_inter, dense_mode)?,
            })
        } else {
            let router = r.read_raw_buf(ctx, stream, &format!("{lp}.moe.router"), Some(cfg.num_experts * cfg.hidden * 2))?;
            let bias = r.read_raw_buf(ctx, stream, &format!("{lp}.moe.bias"), Some(cfg.num_experts * 4))?;
            let shared_gu = read_glm_linear(
                r, ctx, stream, &format!("{lp}.moe.sgu"), 2 * cfg.shared_inter, cfg.hidden, layer_lin_mode,
            )?;
            let shared_down = read_glm_linear(
                r, ctx, stream, &format!("{lp}.moe.sdown"), cfg.hidden, cfg.shared_inter, layer_lin_mode,
            )?;
            let idx = moe_idx;
            moe_idx += 1;
            FfnWeights::Moe(MoeLayerWeights {
                moe_idx: idx,
                router,
                bias,
                shared_gu,
                shared_down,
            })
        };

        let lw = LayerWeights {
            attn_hc,
            ffn_hc,
            in_norm,
            post_norm,
            mixer,
            ffn,
        };
        dense_vram_bytes += lw.vram_bytes();
        layers.push(lw);
    }

    Ok((final_norm, lm_head, layers, dense_vram_bytes))
}

fn glm_prefix_fingerprint(mut base: String, patch: Option<[u8; 32]>) -> u64 {
    if let Some(hash) = patch {
        base.push_str(":wpat=");
        base.push_str(&sha256_hex(&hash));
    }
    fnv1a_u64(base.as_bytes())
}

#[allow(clippy::too_many_arguments)]
fn apply_glm_patch(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    lin: &LinearKernels,
    cfg: &Glm53Config,
    patch: &WeightPatch,
    final_norm: &mut DeviceBuf,
    lm_head: &mut LinearWeight,
    layers: &mut [LayerWeights],
) -> Result<usize, Box<dyn Error>> {
    let linear = |weight: &mut LinearWeight, ops: Vec<&PatchOp>| -> Result<(), Box<dyn Error>> {
        let (promoted, n, k) = match weight {
            LinearWeight::Bf16 { buf, n, k } => return patch_device_bf16(stream, buf, &[*n, *k], &ops),
            LinearWeight::Q4(w) => (patch_q4_weight(ctx, stream, lin, w, &ops)?, w.n, w.k),
            LinearWeight::Q3(w) => (patch_q3_weight(ctx, stream, lin, w, &ops)?, w.n, w.k),
        };
        if let Some(buf) = promoted {
            *weight = LinearWeight::Bf16 { buf, n, k };
        }
        Ok(())
    };
    let bf16 = |buf: &mut DeviceBuf, shape: &[usize], ops: Vec<&PatchOp>| {
        patch_device_bf16(stream, buf, shape, &ops)
    };
    let fp32 = |buf: &mut DeviceBuf, shape: &[usize], ops: Vec<&PatchOp>| {
        patch_device_f32(stream, buf, shape, &ops)
    };
    let mut tracker = PatchTracker::new(patch);
    let d = cfg.hidden;
    bf16(final_norm, &[d], tracker.take("final_norm"))?;
    linear(lm_head, tracker.take("lm_head"))?;
    for (l, layer) in layers.iter_mut().enumerate() {
        let mut take = |key: &str| tracker.take(&format!("layers.{l}.{key}"));
        bf16(&mut layer.in_norm, &[d], take("in_norm"))?;
        bf16(&mut layer.post_norm, &[d], take("post_norm"))?;
        for (key, hc) in [("attn_hc", &mut layer.attn_hc), ("ffn_hc", &mut layer.ffn_hc)] {
            bf16(&mut hc.fn_w, &[24, cfg.hc_mult * d], take(&format!("{key}.fn_w")))?;
            fp32(&mut hc.base, &[24], take(&format!("{key}.base")))?;
            fp32(&mut hc.scale, &[3], take(&format!("{key}.scale")))?;
        }
        match &mut layer.mixer {
            MixerWeights::Kda { w, .. } => {
                let n = cfg.kda_heads * cfg.kda_dim;
                linear(&mut w.qkv_proj, take("kda.qkv_proj"))?;
                bf16(&mut w.fgb_proj, &[2 * cfg.kda_dim + cfg.kda_heads, d], take("kda.fgb_proj"))?;
                bf16(&mut w.f_b_proj, &[n, cfg.kda_dim], take("kda.f_b_proj"))?;
                bf16(&mut w.g_b_proj, &[n, cfg.kda_dim], take("kda.g_b_proj"))?;
                linear(&mut w.o_proj, take("kda.o_proj"))?;
                fp32(&mut w.conv_w, &[cfg.kda_conv_c(), 4], take("kda.conv_w"))?;
                fp32(&mut w.a_log, &[cfg.kda_heads], take("kda.a_log"))?;
                fp32(&mut w.dt_bias, &[n], take("kda.dt_bias"))?;
                bf16(&mut w.o_norm, &[cfg.kda_dim], take("kda.o_norm"))?;
            }
            MixerWeights::Mla { w, .. } => {
                linear(&mut w.q_a_proj, take("mla.q_a_proj"))?;
                bf16(&mut w.q_a_norm, &[cfg.q_lora], take("mla.q_a_norm"))?;
                linear(&mut w.q_b_proj, take("mla.q_b_proj"))?;
                linear(&mut w.kv_a_proj, take("mla.kv_a_proj"))?;
                bf16(&mut w.kv_a_norm, &[cfg.kv_lora], take("mla.kv_a_norm"))?;
                bf16(&mut w.wk, &[cfg.mla_heads, cfg.kv_lora, cfg.qk_nope], take("mla.wk"))?;
                bf16(&mut w.wv, &[cfg.mla_heads, cfg.dv, cfg.kv_lora], take("mla.wv"))?;
                linear(&mut w.o_proj, take("mla.o_proj"))?;
            }
        }
        match &mut layer.ffn {
            FfnWeights::Dense(w) => {
                linear(&mut w.gate, take("mlp.gate"))?;
                linear(&mut w.up, take("mlp.up"))?;
                linear(&mut w.down, take("mlp.down"))?;
            }
            FfnWeights::Moe(w) => {
                bf16(&mut w.router, &[cfg.num_experts, d], take("moe.router"))?;
                fp32(&mut w.bias, &[cfg.num_experts], take("moe.bias"))?;
                linear(&mut w.shared_gu, take("moe.shared_gu"))?;
                linear(&mut w.shared_down, take("moe.shared_down"))?;
            }
        }
    }
    tracker.finish()?;
    Ok(final_norm.len() + lm_head.vram_bytes() + layers.iter().map(LayerWeights::vram_bytes).sum::<usize>())
}

impl Glm53Model {
    pub fn set_wsp_probe(&mut self, dir: Option<PathBuf>) -> Result<(), Box<dyn Error>> {
        self.wsp_probe_dir = dir;
        Ok(())
    }

    pub fn set_wsp_probe_moe_rows(&mut self, rows: usize) -> Result<(), Box<dyn Error>> {
        if rows > 0 && self.wsp_probe_dir.is_none() {
            return Err("--wsp-probe-moe-rows requires --wsp-probe".into());
        }
        self.wsp_probe_moe_rows = rows;
        Ok(())
    }

    fn start_probe(&self, last_prefill: bool) -> Option<WspProbe> {
        let dir = self.wsp_probe_dir.as_ref().filter(|_| last_prefill)?;
        Some(WspProbe::new(dir, "glm5_next", self.patch_sha256,
            self.cfg.num_layers, self.cfg.hidden, self.cfg.num_experts))
    }

    fn probe_hidden(&self, st: &Glm53State, x: CuDevicePtr) -> Result<Vec<f32>, Box<dyn Error>> {
        self.glm.stream_mean_bf16(&self.compute_stream, x, st.final_hidden.ptr(), 1,
            self.cfg.hidden, self.cfg.hc_mult)?;
        read_bf16(&self.compute_stream, st.final_hidden.ptr(), self.cfg.hidden)
    }

    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &Glm53LoadOptions,
    ) -> Result<(Self, Glm53State), Box<dyn Error>> {
        crate::engine::validate_moe_routing_arch(crate::engine::ModelArch::Glm5Next, opts)?;
        let weight_patch = crate::weight_patch::load(opts.weight_patch_path.as_deref(), "glm5_next")?;
        let t0 = Instant::now();
        let catalog = m3tis_format::PackCatalog::open_exl3(pack_path)?;
        let mut cfg = Glm53Config::default();
        let block_map = cfg.block_map(pack_path, &catalog)?;
        if let Some(map) = &block_map {
            cfg.moe_inter = map.kept_inter;
        }
        let compute_stream = ctx.stream()?;
        let picks_ready = ctx.event()?;
        let lin = LinearKernels::load(ctx)?;
        let glm = GlmOpsKernels::load(ctx)?;
        let dosa = opts.load_dosa(ctx)?;
        let dice = DiceOpsKernels::load(ctx)?;
        let router_remap = RouterRemapKernels::load(ctx)?;
        let exl3 = Exl3MoeKernels::load(ctx)?;

        let mut st = SafetensorsIndex::open_dir(ckpt_dir)?;
        if opts.prefix_cache_dir.is_some() || opts.weight_cache_dir.is_some() {
            st.enable_content_digest();
        }

        let dense_mode = if opts.pack_dense_q3 {
            GlmDenseMode::Q3
        } else if opts.pack_dense_q4 {
            GlmDenseMode::Q4
        } else {
            GlmDenseMode::Bf16
        };
        let moe_dense_mode = if opts.pack_dense_q3 || opts.pack_dense_q3_moe {
            GlmDenseMode::Q3
        } else {
            dense_mode
        };
        let head_mode = if opts.pack_head_q4 {
            GlmDenseMode::Q4
        } else {
            GlmDenseMode::Bf16
        };
        let has_dsa = opts.max_ctx > DSA_WIDTH;

        // 1. Load embed_tokens into Pinned Host RAM (0 MiB VRAM!)
        let st_meta_pre_embed = if opts.weight_cache_dir.is_some() {
            st.shards_meta_digest().ok()
        } else {
            None
        };
        let emb_name = format!("{PREFIX}embed_tokens.weight");
        let emb_bytes = cfg.vocab * cfg.hidden * 2;
        let mut embed_host = ctx.alloc_pinned(emb_bytes)?;
        st.read_into(&emb_name, embed_host.as_mut_slice())?;
        let raw_digest_after_embed = st.raw_read_digest();

        // Optional persistent M3TISWGT v1 pre-packed NVMe dense weight cache (~4.8 GiB Q4 vs 17.03 GiB BF16!)
        let mut wgt_st_meta: Option<u64> = None;
        let wgt_store: Option<WeightCacheStore> = if let Some(ref wdir) = opts.weight_cache_dir {
            match st.shards_meta_digest() {
                Ok(st_meta) if st_meta_pre_embed == Some(st_meta) => {
                    wgt_st_meta = Some(st_meta);
                    let fp = compute_weight_fingerprint(&[
                        b"glm53",
                        &st_meta.to_le_bytes(),
                        &raw_digest_after_embed.to_le_bytes(),
                        &[
                            dense_mode.as_u8(),
                            moe_dense_mode.as_u8(),
                            head_mode.as_u8(),
                            u8::from(has_dsa),
                        ],
                    ]);
                    match WeightCacheStore::open(wdir, "glm53", fp, opts.weight_cache_max_gib) {
                        Ok(store) => store,
                        Err(e) => {
                            eprintln!("[weight-cache] warning: could not open {}: {e}", wdir.display());
                            None
                        }
                    }
                }
                Ok(_) => {
                    eprintln!("[weight-cache] warning: glm53 shards changed during embedding load; disabling weight cache");
                    None
                }
                Err(e) => {
                    eprintln!("[weight-cache] warning: glm53 fingerprint failed ({e}); disabling weight cache");
                    None
                }
            }
        } else {
            None
        };

        let cached_dense = if let Some(ref store) = wgt_store {
            let t_wc = Instant::now();
            match store.open_reader(ctx) {
                Ok(Some(mut reader)) => {
                    let hdr = reader.header();
                    let flen = reader.file_len();
                    let (rdev, rino) = reader.file_identity();
                    let load_res = try_load_glm_dense_from_cache(
                        ctx, &compute_stream, &st, &cfg, dense_mode, moe_dense_mode, head_mode, has_dsa, &mut reader,
                    )
                    .and_then(|res| {
                        reader.finish_verify(&compute_stream)?;
                        Ok(res)
                    });
                    match load_res {
                        Ok((final_norm, lm_head, layers, dense_vram_bytes)) => {
                            eprintln!(
                                "[weight-cache] HIT {} ({:.1} MiB in {:.2}s)",
                                store.filename(),
                                flen as f64 / (1024.0 * 1024.0),
                                t_wc.elapsed().as_secs_f64(),
                            );
                            st.set_raw_read_digest(hdr.source_content_digest);
                            Some((final_norm, lm_head, layers, dense_vram_bytes))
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

        // 2 & 3. Load final norm, lm_head, and all 45 layers (from M3TISWGT cache or cold BF16->Q4/Q3 pack)
        let (mut final_norm, mut lm_head, mut layers, mut dense_vram_bytes) = if let Some(hit) = cached_dense {
            hit
        } else {
            // Single reusable 128 MiB staging buffer (host + device) for packing Q4 linears with ZERO VRAM spikes!
            let max_stage_bytes = 16384 * cfg.hidden * 2;
            let mut h_stage = vec![0u8; max_stage_bytes];
            let d_stage = ctx.alloc_device(max_stage_bytes)?;

            let load_raw_dev = |name: &str, h_buf: &mut Vec<u8>| -> Result<DeviceBuf, Box<dyn Error>> {
                let loc = st.get(name)?;
                if h_buf.len() < loc.nbytes {
                    h_buf.resize(loc.nbytes, 0);
                }
                st.read_into(name, &mut h_buf[..loc.nbytes])?;
                let d = ctx.alloc_device(loc.nbytes)?;
                unsafe {
                    compute_stream.htod_async(d.ptr(), h_buf.as_ptr(), loc.nbytes)?;
                }
                compute_stream.synchronize()?;
                Ok(d)
            };

            let load_linear = |name: &str,
                               n: usize,
                               k: usize,
                               mode: GlmDenseMode,
                               h_buf: &mut Vec<u8>|
             -> Result<LinearWeight, Box<dyn Error>> {
                let loc = st.get(name)?;
                let expected = n * k * 2;
                if loc.nbytes != expected {
                    return Err(format!("{name}: expected {expected} bytes, got {}", loc.nbytes).into());
                }
                if matches!(mode, GlmDenseMode::Bf16) {
                    if h_buf.len() < expected {
                        h_buf.resize(expected, 0);
                    }
                    st.read_into(name, &mut h_buf[..expected])?;
                    let d = ctx.alloc_device(expected)?;
                    unsafe {
                        compute_stream.htod_async(d.ptr(), h_buf.as_ptr(), expected)?;
                    }
                    compute_stream.synchronize()?;
                    return Ok(LinearWeight::Bf16 { buf: d, n, k });
                }
                if expected <= d_stage.len() {
                    st.read_into(name, &mut h_buf[..expected])?;
                    unsafe {
                        compute_stream.htod_async(d_stage.ptr(), h_buf.as_ptr(), expected)?;
                    }
                    let out = match mode {
                        GlmDenseMode::Q3 => LinearWeight::Q3(lin.pack_bf16_to_q3(ctx, &compute_stream, d_stage.ptr(), n, k)?),
                        _ => LinearWeight::Q4(lin.pack_bf16_to_q4(ctx, &compute_stream, d_stage.ptr(), n, k)?),
                    };
                    compute_stream.synchronize()?;
                    return Ok(out);
                }
                let chunk_rows = (d_stage.len() / (k * 2)).max(1).min(n);
                let q_row_bytes = match mode {
                    GlmDenseMode::Q3 => (k / 64) * 6 * 4,
                    _ => (k / 8) * 4,
                };
                let s_row_bytes = (k / 64) * 4;
                let qdata = ctx.alloc_device(n * q_row_bytes)?;
                let scales = ctx.alloc_device(n * s_row_bytes)?;
                let mut r0 = 0usize;
                while r0 < n {
                    let nr = chunk_rows.min(n - r0);
                    let byte_off = r0 * k * 2;
                    let byte_len = nr * k * 2;
                    st.read_range(name, byte_off, &mut h_buf[..byte_len])?;
                    unsafe {
                        compute_stream.htod_async(d_stage.ptr(), h_buf.as_ptr(), byte_len)?;
                    }
                    match mode {
                        GlmDenseMode::Q3 => {
                            let cq = lin.pack_bf16_to_q3(ctx, &compute_stream, d_stage.ptr(), nr, k)?;
                            compute_stream.dtod_async(qdata.at(r0 * q_row_bytes), cq.qdata.ptr(), nr * q_row_bytes)?;
                            compute_stream.dtod_async(scales.at(r0 * s_row_bytes), cq.scales.ptr(), nr * s_row_bytes)?;
                            compute_stream.synchronize()?;
                        }
                        _ => {
                            let cq = lin.pack_bf16_to_q4(ctx, &compute_stream, d_stage.ptr(), nr, k)?;
                            compute_stream.dtod_async(qdata.at(r0 * q_row_bytes), cq.qdata.ptr(), nr * q_row_bytes)?;
                            compute_stream.dtod_async(scales.at(r0 * s_row_bytes), cq.scales.ptr(), nr * s_row_bytes)?;
                            compute_stream.synchronize()?;
                        }
                    }
                    r0 += nr;
                }
                Ok(match mode {
                    GlmDenseMode::Q3 => LinearWeight::Q3(Q3Weight { qdata, scales, n, k }),
                    _ => LinearWeight::Q4(Q4Weight { qdata, scales, n, k }),
                })
            };

            let load_linear_concat = |names: &[String],
                                      per_n: usize,
                                      k: usize,
                                      mode: GlmDenseMode,
                                      h_buf: &mut Vec<u8>|
             -> Result<LinearWeight, Box<dyn Error>> {
                let total_n = per_n * names.len();
                let part_bytes = per_n * k * 2;
                for nm in names {
                    let loc = st.get(nm)?;
                    if loc.nbytes != part_bytes {
                        return Err(format!("{nm}: expected {part_bytes} bytes, got {}", loc.nbytes).into());
                    }
                }
                if matches!(mode, GlmDenseMode::Bf16) {
                    let d = ctx.alloc_device(total_n * k * 2)?;
                    for (i, nm) in names.iter().enumerate() {
                        if h_buf.len() < part_bytes {
                            h_buf.resize(part_bytes, 0);
                        }
                        st.read_into(nm, &mut h_buf[..part_bytes])?;
                        unsafe {
                            compute_stream.htod_async(d.at(i * part_bytes), h_buf.as_ptr(), part_bytes)?;
                        }
                        compute_stream.synchronize()?;
                    }
                    return Ok(LinearWeight::Bf16 { buf: d, n: total_n, k });
                }
                let q_row_bytes = match mode {
                    GlmDenseMode::Q3 => (k / 64) * 6 * 4,
                    _ => (k / 8) * 4,
                };
                let s_row_bytes = (k / 64) * 4;
                let qdata = ctx.alloc_device(total_n * q_row_bytes)?;
                let scales = ctx.alloc_device(total_n * s_row_bytes)?;
                for (i, nm) in names.iter().enumerate() {
                    st.read_into(nm, &mut h_buf[..part_bytes])?;
                    unsafe {
                        compute_stream.htod_async(d_stage.ptr(), h_buf.as_ptr(), part_bytes)?;
                    }
                    let r0 = i * per_n;
                    match mode {
                        GlmDenseMode::Q3 => {
                            let cq = lin.pack_bf16_to_q3(ctx, &compute_stream, d_stage.ptr(), per_n, k)?;
                            compute_stream.dtod_async(qdata.at(r0 * q_row_bytes), cq.qdata.ptr(), per_n * q_row_bytes)?;
                            compute_stream.dtod_async(scales.at(r0 * s_row_bytes), cq.scales.ptr(), per_n * s_row_bytes)?;
                            compute_stream.synchronize()?;
                        }
                        _ => {
                            let cq = lin.pack_bf16_to_q4(ctx, &compute_stream, d_stage.ptr(), per_n, k)?;
                            compute_stream.dtod_async(qdata.at(r0 * q_row_bytes), cq.qdata.ptr(), per_n * q_row_bytes)?;
                            compute_stream.dtod_async(scales.at(r0 * s_row_bytes), cq.scales.ptr(), per_n * s_row_bytes)?;
                            compute_stream.synchronize()?;
                        }
                    }
                }
                Ok(match mode {
                    GlmDenseMode::Q3 => LinearWeight::Q3(Q3Weight { qdata, scales, n: total_n, k }),
                    _ => LinearWeight::Q4(Q4Weight { qdata, scales, n: total_n, k }),
                })
            };

            let final_norm = load_raw_dev(&format!("{PREFIX}norm.weight"), &mut h_stage)?;
            let lm_head = load_linear("lm_head.weight", cfg.vocab, cfg.hidden, head_mode, &mut h_stage)?;

            let mut layers = Vec::with_capacity(cfg.num_layers);
            let mut kda_idx = 0usize;
            let mut mla_idx = 0usize;
            let mut moe_idx = 0usize;
            let mut dense_vram_bytes = final_norm.len() + lm_head.vram_bytes();

            for l in 0..cfg.num_layers {
                let load_hc = |site: &str, hb: &mut Vec<u8>| -> Result<HcWeights, Box<dyn Error>> {
                    Ok(HcWeights {
                        fn_w: load_raw_dev(&format!("{PREFIX}layers.{l}.hc_{site}_fn"), hb)?,
                        base: load_raw_dev(&format!("{PREFIX}layers.{l}.hc_{site}_base"), hb)?,
                        scale: load_raw_dev(&format!("{PREFIX}layers.{l}.hc_{site}_scale"), hb)?,
                    })
                };
                let attn_hc = load_hc("attn", &mut h_stage)?;
                let ffn_hc = load_hc("ffn", &mut h_stage)?;
                let in_norm = load_raw_dev(&format!("{PREFIX}layers.{l}.input_layernorm.weight"), &mut h_stage)?;
                let post_norm =
                    load_raw_dev(&format!("{PREFIX}layers.{l}.post_attention_layernorm.weight"), &mut h_stage)?;

                let layer_lin_mode = if cfg.is_moe(l) { moe_dense_mode } else { dense_mode };
                let mixer = if !cfg.is_mla(l) {
                    let n_kda = cfg.kda_heads * cfg.kda_dim;
                    let qkv_proj = load_linear_concat(
                        &[
                            format!("{PREFIX}layers.{l}.self_attn.q_proj.weight"),
                            format!("{PREFIX}layers.{l}.self_attn.k_proj.weight"),
                            format!("{PREFIX}layers.{l}.self_attn.v_proj.weight"),
                        ],
                        n_kda,
                        cfg.hidden,
                        layer_lin_mode,
                        &mut h_stage,
                    )?;
                    let mut fgb_h = Vec::with_capacity((2 * cfg.kda_dim + cfg.kda_heads) * cfg.hidden * 2);
                    fgb_h.extend_from_slice(&st.read_vec(&format!("{PREFIX}layers.{l}.self_attn.f_a_proj.weight"))?);
                    fgb_h.extend_from_slice(&st.read_vec(&format!("{PREFIX}layers.{l}.self_attn.g_a_proj.weight"))?);
                    fgb_h.extend_from_slice(&st.read_vec(&format!("{PREFIX}layers.{l}.self_attn.b_proj.weight"))?);
                    let fgb_proj = ctx.alloc_device(fgb_h.len())?;
                    unsafe {
                        compute_stream.htod_async(fgb_proj.ptr(), fgb_h.as_ptr(), fgb_h.len())?;
                    }
                    compute_stream.synchronize()?;
                    let f_b_proj =
                        load_raw_dev(&format!("{PREFIX}layers.{l}.self_attn.f_b_proj.weight"), &mut h_stage)?;
                    let g_b_proj =
                        load_raw_dev(&format!("{PREFIX}layers.{l}.self_attn.g_b_proj.weight"), &mut h_stage)?;
                    let o_proj = load_linear(
                        &format!("{PREFIX}layers.{l}.self_attn.o_proj.weight"),
                        cfg.hidden,
                        n_kda,
                        layer_lin_mode,
                        &mut h_stage,
                    )?;

                    let conv_c = cfg.kda_conv_c();
                    let mut conv_f32 = Vec::with_capacity(conv_c * 4);
                    for tag in ["q", "k", "v"] {
                        let cname = format!("{PREFIX}layers.{l}.self_attn.{tag}_conv1d.weight");
                        let raw = st.read_vec(&cname)?;
                        for ch in raw.chunks_exact(2) {
                            let b16 = u16::from_le_bytes([ch[0], ch[1]]);
                            conv_f32.push(f32::from_bits((b16 as u32) << 16));
                        }
                    }
                    let conv_w = ctx.alloc_device(conv_f32.len() * 4)?;
                    unsafe {
                        compute_stream.htod_async(
                            conv_w.ptr(),
                            conv_f32.as_ptr() as *const u8,
                            conv_f32.len() * 4,
                        )?;
                    }
                    compute_stream.synchronize()?;

                    let a_log = load_raw_dev(&format!("{PREFIX}layers.{l}.self_attn.A_log"), &mut h_stage)?;
                    let dt_bias = load_raw_dev(&format!("{PREFIX}layers.{l}.self_attn.dt_bias"), &mut h_stage)?;
                    let o_norm =
                        load_raw_dev(&format!("{PREFIX}layers.{l}.self_attn.o_norm.weight"), &mut h_stage)?;

                    let idx = kda_idx;
                    kda_idx += 1;
                    MixerWeights::Kda {
                        idx,
                        w: KdaWeights {
                            qkv_proj,
                            fgb_proj,
                            f_b_proj,
                            g_b_proj,
                            o_proj,
                            conv_w,
                            a_log,
                            dt_bias,
                            o_norm,
                        },
                    }
                } else {
                    let q_a_proj = load_linear(
                        &format!("{PREFIX}layers.{l}.self_attn.q_a_proj.weight"),
                        cfg.q_lora,
                        cfg.hidden,
                        dense_mode,
                        &mut h_stage,
                    )?;
                    let q_a_norm = load_raw_dev(
                        &format!("{PREFIX}layers.{l}.self_attn.q_a_layernorm.weight"),
                        &mut h_stage,
                    )?;
                    let q_b_proj = load_linear(
                        &format!("{PREFIX}layers.{l}.self_attn.q_b_proj.weight"),
                        cfg.mla_heads * cfg.qk_nope,
                        cfg.q_lora,
                        layer_lin_mode,
                        &mut h_stage,
                    )?;
                    let kv_a_proj = load_linear(
                        &format!("{PREFIX}layers.{l}.self_attn.kv_a_proj_with_mqa.weight"),
                        cfg.kv_lora,
                        cfg.hidden,
                        dense_mode,
                        &mut h_stage,
                    )?;
                    let kv_a_norm = load_raw_dev(
                        &format!("{PREFIX}layers.{l}.self_attn.kv_a_layernorm.weight"),
                        &mut h_stage,
                    )?;

                    let kv_b_raw = st.read_vec(&format!("{PREFIX}layers.{l}.self_attn.kv_b_proj.weight"))?;
                    let row_bytes = cfg.kv_lora * 2;
                    let k_head_bytes = cfg.qk_nope * row_bytes;
                    let v_head_bytes = cfg.dv * row_bytes;
                    let per_head_bytes = k_head_bytes + v_head_bytes;
                    let mut wk_t_h = vec![0u8; cfg.mla_heads * k_head_bytes];
                    let mut wv_h = Vec::with_capacity(cfg.mla_heads * v_head_bytes);
                    for h in 0..cfg.mla_heads {
                        let base = h * per_head_bytes;
                        let k_src = &kv_b_raw[base..base + k_head_bytes];
                        let k_dst_base = h * k_head_bytes;
                        for k in 0..cfg.qk_nope {
                            for lw in 0..cfg.kv_lora {
                                let s_off = (k * cfg.kv_lora + lw) * 2;
                                let d_off = k_dst_base + (lw * cfg.qk_nope + k) * 2;
                                wk_t_h[d_off] = k_src[s_off];
                                wk_t_h[d_off + 1] = k_src[s_off + 1];
                            }
                        }
                        wv_h.extend_from_slice(&kv_b_raw[base + k_head_bytes..base + per_head_bytes]);
                    }
                    let wk = ctx.alloc_device(wk_t_h.len())?;
                    let wv = ctx.alloc_device(wv_h.len())?;
                    unsafe {
                        compute_stream.htod_async(wk.ptr(), wk_t_h.as_ptr(), wk_t_h.len())?;
                        compute_stream.htod_async(wv.ptr(), wv_h.as_ptr(), wv_h.len())?;
                    }
                    compute_stream.synchronize()?;

                    let o_proj = load_linear(
                        &format!("{PREFIX}layers.{l}.self_attn.o_proj.weight"),
                        cfg.hidden,
                        cfg.mla_heads * cfg.dv,
                        layer_lin_mode,
                        &mut h_stage,
                    )?;

                    let indexer = if has_dsa {
                        let pfx = format!("{PREFIX}layers.{l}.self_attn.indexer.");
                        let ix_wk = load_raw_dev(&format!("{pfx}wk.weight"), &mut h_stage)?;
                        let ix_w_proj = load_raw_dev(&format!("{pfx}weights_proj.weight"), &mut h_stage)?;
                        let ix_gate = load_raw_dev(&format!("{pfx}index_kpool_compress_gate"), &mut h_stage)?;
                        let ix_knw = load_raw_dev(&format!("{pfx}k_norm.weight"), &mut h_stage)?;
                        let ix_knb = load_raw_dev(&format!("{pfx}k_norm.bias"), &mut h_stage)?;
                        let ix_ape = load_raw_dev(&format!("{pfx}index_kpool_compress_ape"), &mut h_stage)?;
                        let ix_wqb = load_linear(
                            &format!("{pfx}wq_b.weight"),
                            DSA_HEADS * DSA_DIM,
                            cfg.q_lora,
                            dense_mode,
                            &mut h_stage,
                        )?;
                        Some(DsaIndexerWeights {
                            wk: ix_wk,
                            w_proj: ix_w_proj,
                            gate: ix_gate,
                            k_norm_w: ix_knw,
                            k_norm_b: ix_knb,
                            ape: ix_ape,
                            wq_b: ix_wqb,
                        })
                    } else {
                        None
                    };

                    let idx = mla_idx;
                    mla_idx += 1;
                    MixerWeights::Mla {
                        idx,
                        w: MlaWeights {
                            q_a_proj,
                            q_a_norm,
                            q_b_proj,
                            kv_a_proj,
                            kv_a_norm,
                            wk,
                            wv,
                            o_proj,
                            indexer,
                        },
                    }
                };

                let ffn = if !cfg.is_moe(l) {
                    let gate = load_linear(
                        &format!("{PREFIX}layers.{l}.mlp.gate_proj.weight"),
                        cfg.dense_inter,
                        cfg.hidden,
                        dense_mode,
                        &mut h_stage,
                    )?;
                    let up = load_linear(
                        &format!("{PREFIX}layers.{l}.mlp.up_proj.weight"),
                        cfg.dense_inter,
                        cfg.hidden,
                        dense_mode,
                        &mut h_stage,
                    )?;
                    let down = load_linear(
                        &format!("{PREFIX}layers.{l}.mlp.down_proj.weight"),
                        cfg.hidden,
                        cfg.dense_inter,
                        dense_mode,
                        &mut h_stage,
                    )?;
                    FfnWeights::Dense(DenseMlpWeights { gate, up, down })
                } else {
                    let router = load_raw_dev(&format!("{PREFIX}layers.{l}.mlp.gate.weight"), &mut h_stage)?;
                    let bias = load_raw_dev(
                        &format!("{PREFIX}layers.{l}.mlp.gate.e_score_correction_bias"),
                        &mut h_stage,
                    )?;
                    let shared_gu = load_linear_concat(
                        &[
                            format!("{PREFIX}layers.{l}.mlp.shared_experts.gate_proj.weight"),
                            format!("{PREFIX}layers.{l}.mlp.shared_experts.up_proj.weight"),
                        ],
                        cfg.shared_inter,
                        cfg.hidden,
                        layer_lin_mode,
                        &mut h_stage,
                    )?;
                    let shared_down = load_linear(
                        &format!("{PREFIX}layers.{l}.mlp.shared_experts.down_proj.weight"),
                        cfg.hidden,
                        cfg.shared_inter,
                        layer_lin_mode,
                        &mut h_stage,
                    )?;
                    let idx = moe_idx;
                    moe_idx += 1;
                    FfnWeights::Moe(MoeLayerWeights {
                        moe_idx: idx,
                        router,
                        bias,
                        shared_gu,
                        shared_down,
                    })
                };

                let lw = LayerWeights {
                    attn_hc,
                    ffn_hc,
                    in_norm,
                    post_norm,
                    mixer,
                    ffn,
                };
                dense_vram_bytes += lw.vram_bytes();
                layers.push(lw);
            }

            // Release staging buffers BEFORE saving cache, loading drafter, & sizing Tier-1 VRAM expert pool!
            drop(d_stage);
            drop(h_stage);
            let raw_after_layers = st.raw_read_digest();

            if let Some(ref store) = wgt_store {
                if wgt_st_meta.is_none() || st.shards_meta_digest().ok() != wgt_st_meta {
                    eprintln!(
                        "[weight-cache] warning: checkpoint shards changed during cold load; skipping save of {}",
                        store.filename()
                    );
                } else {
                    let t_save = Instant::now();
                    match store.begin_writer(ctx).and_then(|mut w| {
                        save_glm_dense_to_cache(&mut w, &compute_stream, &final_norm, &lm_head, &layers)
                            .and_then(|()| w.finish(raw_after_layers, 0, 0))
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
            (final_norm, lm_head, layers, dense_vram_bytes)
        };

        // Both paths now own clean weights and the cold path has finished writing M3TISWGT.
        let patch_sha256 = if let Some(patch) = weight_patch {
            dense_vram_bytes = apply_glm_patch(ctx, &compute_stream, &lin, &cfg, &patch,
                &mut final_norm, &mut lm_head, &mut layers)?;
            Some(patch.sha256)
        } else {
            None
        };

        // 4. Optional DFlash2 speculative drafter (~650 MiB VRAM in Q4, ~505 MiB in Q3!)
        let drafter = match &opts.drafter_dir {
            Some(dir) => Some(DFlash2Drafter::load(
                ctx,
                &compute_stream,
                &lin,
                dir,
                opts.pack_drafter_q4,
                opts.pack_drafter_q3,
                opts.max_chunk_rows,
                opts.weight_cache_dir.as_deref(),
                opts.weight_cache_max_gib,
            )?),
            None => None,
        };
        let drafter_vram_mib = drafter
            .as_ref()
            .map(|dr| dr.vram_bytes as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);

        // 5. Allocate reusable sequence state + KV/KDA caches + GPU scratch (+ Milestone 5B Prefill Workspace)
        let state = Glm53State::alloc(
            ctx,
            &compute_stream,
            &cfg,
            opts.max_ctx,
            opts.max_chunk_rows,
            opts.prefill_batch,
            drafter.is_some(),
            opts.kv_int8,
        )?;

        // 6. Auto-size remaining VRAM for Tier-1 expert slabs & guard host RAM headroom against OOM!
        let (free_vram, _total_vram) = ctx.mem_info()?;
        let free_gib = (free_vram as f64) / ((1u64 << 30) as f64);
        let vram_gib = opts
            .vram_gib
            .unwrap_or_else(|| (free_gib - opts.vram_headroom_gib).max(0.5));
        let eff_ram_gib = if let Some(avail_gib) = read_mem_available_gib() {
            // Keep >= 12 GiB unpinned host headroom (after ~2 GiB embed+scales + ~2.1 GiB LayerAheadStreamer ring)
            let reserve = if opts.ram_gib >= 4.0 { 16.2 } else { 14.0 };
            let safe_cap = (avail_gib - reserve).max(3.0);
            if opts.ram_gib > safe_cap {
                eprintln!(
                    "[load] clamping Tier-2 pinned RAM from {:.1} GiB -> {:.1} GiB (host MemAvailable={:.1} GiB)",
                    opts.ram_gib, safe_cap, avail_gib
                );
                safe_cap
            } else {
                opts.ram_gib
            }
        } else {
            opts.ram_gib
        };

        let mut pool = TieredExpertPool::open(
            ctx,
            pack_path,
            vram_gib,
            eff_ram_gib,
            opts.ram_policy,
            opts.sqpoll,
        )?;
        pool.catalog.require_exl3()?;
        if pool.catalog.layers != cfg.moe_layers() || pool.catalog.experts_per_layer != cfg.num_experts {
            return Err(format!(
                "GLM-5.3 pack catalog mismatch: pack={}x{} vs config={}x{}",
                pool.catalog.layers, pool.catalog.experts_per_layer, cfg.moe_layers(), cfg.num_experts
            )
            .into());
        }
        crate::engine::validate_pack_live_experts(&pool.catalog, cfg.top_k, "GLM-5.3")?;
        if let Some(map) = &block_map {
            map.validate_pack(&pool.catalog, cfg.hidden, map.orig_inter)?;
        }
        // Mask pruned experts in router bias AFTER M3TISWGT load/save so disk weight caches stay unmutated.
        if pool.catalog.has_pruned() {
            let mut host_bias = vec![0.0f32; cfg.num_experts];
            for layer in &layers {
                if let FfnWeights::Moe(ref m_moe) = layer.ffn {
                    unsafe {
                        compute_stream.dtoh_async(
                            host_bias.as_mut_ptr() as *mut u8,
                            m_moe.bias.ptr(),
                            cfg.num_experts * 4,
                        )?;
                    }
                    compute_stream.synchronize()?;
                    let base = m_moe.moe_idx * cfg.num_experts;
                    for e in 0..cfg.num_experts {
                        if pool.catalog.entries[base + e].is_pruned() {
                            host_bias[e] = f32::NEG_INFINITY;
                        }
                    }
                    unsafe {
                        compute_stream.htod_async(
                            m_moe.bias.ptr(),
                            host_bias.as_ptr() as *const u8,
                            cfg.num_experts * 4,
                        )?;
                    }
                    compute_stream.synchronize()?;
                }
            }
        }
        let initial_pack_meta = std::fs::metadata(format!("/proc/self/fd/{}", pool.pack_fd()));
        let (exl3_ptr_tables, _unused_k2) =
            pool.build_exl3_slot_tables(ctx, &compute_stream, opts.exl3_k2)?;
        compute_stream.synchronize()?;

        // 7. Load all 12,096 expert EXL3 Hadamard scales (suh/svh) into resident pinned-RAM ScaleBank (~425 MiB)
        let total_routed = cfg.moe_layers() * cfg.num_experts;
        let mut scales = Exl3ScaleBank::alloc(
            ctx,
            total_routed,
            pool.vram_slots(),
            cfg.hidden,
            cfg.moe_inter,
        )?;
        let mut scratch = vec![0; block_map.as_ref().map_or(0, |m| m.orig_inter * 2)];
        for ml in 0..cfg.moe_layers() {
            let model_layer = ml + 3;
            for e in 0..cfg.num_experts {
                let gkey = ml * cfg.num_experts + e;
                scales.load_expert_masked(&st, PREFIX, model_layer, e, gkey, block_map.as_ref(), &mut scratch)?;
            }
        }

        // 8. Boot Exclusive Tier-1 VRAM + Tier-2 RAM Pre-Warming (auto-enabled when 100% of live
        //    hot & cold experts fit exclusively in VRAM ∪ RAM, unlocking 0-disk-miss exclusive decode!).
        let (vram_hot_slots, vram_cold_slots) = pool.vram_hot_cold_slots();
        let (ram_hot_slots, ram_cold_slots) = pool.ram_hot_cold_slots();
        let (live_hot, live_cold) = pool.live_hot_cold_counts();
        let live_experts = live_hot + live_cold;
        let fits_all_vram = vram_hot_slots >= live_hot && vram_cold_slots >= live_cold;
        let fits_vram_plus_ram = !fits_all_vram
            && vram_hot_slots + ram_hot_slots >= live_hot
            && vram_cold_slots + ram_cold_slots >= live_cold;
        let do_prewarm_vram = opts.prewarm_vram || fits_all_vram || fits_vram_plus_ram;
        let do_prewarm_cold = opts.prewarm_cold || fits_all_vram || fits_vram_plus_ram;
        let do_prewarm_ram = (opts.prewarm_ram || fits_vram_plus_ram) && !fits_all_vram;
        let (prewarm_loaded, prewarm_ram_loaded, prewarm_secs) = if do_prewarm_vram {
            pool.prewarm_vram(&compute_stream, &mut scales, do_prewarm_cold, do_prewarm_ram)?
        } else {
            (0, 0, 0.0)
        };
        let all_experts_in_vram_plus_ram = fits_vram_plus_ram
            && do_prewarm_cold
            && do_prewarm_ram
            && (prewarm_loaded + prewarm_ram_loaded == live_experts);

        let expert_vram_mib = pool.expert_vram_bytes() as f64 / (1024.0 * 1024.0);
        let load_summary = LoadSummary {
            load_secs: t0.elapsed().as_secs_f64(),
            dense_vram_mib: dense_vram_bytes as f64 / (1024.0 * 1024.0),
            drafter_vram_mib,
            state_vram_mib: state.vram_bytes as f64 / (1024.0 * 1024.0),
            expert_vram_mib,
            vram_slots: pool.vram_slots(),
            vram_hot_slots,
            vram_cold_slots,
            ram_slots: pool.ram_cache.capacity(),
            ram_hot_slots,
            ram_cold_slots,
            direct_io: pool.is_direct(),
            fixed_io: pool.is_registered_bufs(),
            prewarm_loaded,
            prewarm_ram_loaded,
            prewarm_secs,
        };

        let disk_store = if let (Some(pdir), Some(max_bytes)) = (
            opts.prefix_cache_dir.as_ref(),
            max_bytes_from_gib(opts.prefix_cache_max_gib),
        ) {
            let fp_res: std::io::Result<u64> = (|| {
                let init_meta = initial_pack_meta.as_ref().map_err(|e| {
                    std::io::Error::new(e.kind(), format!("failed to stat opened pack fd: {e}"))
                })?;
                let pack_cid =
                    digest_pack_identity(pack_path, pool.pack_fd(), init_meta, &pool.catalog)?;
                let dense_cid = st.content_digest();
                let smeta_cid = st.shards_meta_digest()?;
                let (dr_mode, dr_cid) = if let Some(dr) = drafter.as_ref() {
                    (dr.pack_mode, dr.content_digest)
                } else {
                    (0u8, 0u64)
                };
                let pruned_hash = pool.catalog.pruned_mask_hash();
                let mut fp_str = format!(
                    "glm53v5:l={}:d={}:v={}:e={}:pack={}:{}:{:016x}:dense={:016x}:sm={:016x}:drm={}:dr={:016x}:dsa={}:dm={}{}{}{}:kvq8={}:dring=1",
                    cfg.num_layers,
                    cfg.hidden,
                    cfg.vocab,
                    cfg.num_experts,
                    pool.catalog.file_bytes,
                    pool.catalog.total_experts(),
                    pack_cid,
                    dense_cid,
                    smeta_cid,
                    dr_mode,
                    dr_cid,
                    (opts.max_ctx > DSA_WIDTH) as u8,
                    opts.pack_dense_q4 as u8,
                    opts.pack_dense_q3 as u8,
                    opts.pack_dense_q3_moe as u8,
                    opts.pack_head_q4 as u8,
                    opts.kv_int8 as u8,
                );
                if pruned_hash != 0 {
                    fp_str.push_str(&format!(":reap={pruned_hash:016x}"));
                }
                if let Some(map) = &block_map {
                    let bytes: Vec<_> = map.masks.iter().flat_map(|m| m.to_le_bytes()).collect();
                    fp_str.push_str(&format!(":blocks={:016x}", fnv1a_u64(&bytes)));
                }
                fp_str.push_str(&opts.dsa_cache_tag());
                Ok(glm_prefix_fingerprint(fp_str, patch_sha256))
            })();
            match fp_res {
                Ok(fp) => {
                    match DiskPrefixStore::open(pdir.clone(), DiskEngineKind::Glm53, fp, max_bytes) {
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
                        "[prefix-disk] warning: could not fingerprint loaded checkpoint/pack ({e}); disabling disk prefix cache"
                    );
                    None
                }
            }
        } else {
            None
        };

        let model = Self {
            dosa,
            patch_sha256,
            wsp_probe_dir: None,
            wsp_probe_moe_rows: 0,
            cfg,
            ctx: Arc::clone(ctx),
            compute_stream,
            picks_ready,
            lin,
            glm,
            dice,
            router_remap,
            exl3,
            embed_host,
            final_norm,
            lm_head,
            layers,
            drafter,
            prefix_cache: PrefixCache::with_disk(opts.prefix_cache_slots, disk_store),
            pool,
            scales,
            cpu_exl3: CpuExl3Engine::new(0),
            exl3_ptr_tables,
            load_summary,
            decode_prof: DecodeProf::default(),
            reap_trace_dir: None,
            reap_profile: None,
            all_experts_in_vram_plus_ram,
        };
        Ok((model, state))
    }

    pub fn reset_decode_prof(&mut self) {
        self.decode_prof = DecodeProf::default();
    }

    pub fn pool_stats(&self) -> PoolStats {
        self.pool.stats
    }

    pub fn reset_sequence(&mut self, state: &mut Glm53State) -> m3tis_cuda::Result<()> {
        state.reset(&self.compute_stream)?;
        if let Some(dr) = self.drafter.as_mut() {
            dr.reset(&self.compute_stream)?;
        }
        self.compute_stream.synchronize()
    }

    /// Run a complete GLM-5.3-Flash forward pass over `tokens` (chunked to `state.max_rows`),
    /// advancing `state.pos`, optionally ingesting DFlash2 target taps, and returning the last token's FP32 logits.
    pub fn forward(
        &mut self,
        state: &mut Glm53State,
        tokens: &[i32],
        opts: ForwardOpts,
    ) -> Result<Vec<f32>, Box<dyn Error>> {
        let probe_prompt = self.wsp_probe_dir.is_some() && state.pos == 0;
        self.forward_inner(state, tokens, opts, probe_prompt)
    }

    /// Run exact prefill routing over prompt tokens or a prompt suffix (including 1-token suffixes!),
    /// always using `ChunkMode::Prefill` + exact `ForwardOpts::default()` so resumed suffixes match
    /// cold prompt prefill routing identically.
    fn forward_prefill(
        &mut self,
        state: &mut Glm53State,
        tokens: &[i32],
    ) -> Result<Vec<f32>, Box<dyn Error>> {
        self.forward_inner(state, tokens, ForwardOpts::default(), true)
    }

    fn forward_inner(
        &mut self,
        state: &mut Glm53State,
        tokens: &[i32],
        opts: ForwardOpts,
        force_prefill: bool,
    ) -> Result<Vec<f32>, Box<dyn Error>> {
        if tokens.is_empty() {
            return Err("empty token slice".into());
        }
        if state.pos + tokens.len() > state.max_ctx {
            return Err(format!(
                "sequence length {} (pos {} + {} tokens) exceeds --max-ctx {}",
                state.pos + tokens.len(),
                state.pos,
                tokens.len(),
                state.max_ctx
            )
            .into());
        }
        let take = self.wsp_probe_moe_rows.min(tokens.len());
        let mut moe = (take > 0 && self.wsp_probe_dir.is_some() && (force_prefill || tokens.len() > 1))
            .then(|| Box::new(MoeRowProbe::new(self.cfg.moe_layers(), take, self.cfg.shared_inter, self.cfg.hidden)));
        let has_dr = self.drafter.is_some();
        if (tokens.len() > 1
            || self.reap_profile.is_some() || self.reap_trace_dir.is_some()
            || (force_prefill && self.all_experts_in_vram_plus_ram))
            && state.pf.is_some()
        {
            let pf_max = state.pf.as_ref().unwrap().max_rows;
            let total_chunks = (tokens.len() + pf_max - 1) / pf_max;
            let t_all = Instant::now();
            let mut chunk_idx = 0usize;
            let mut at = 0usize;
            while at < tokens.len() {
                let end = (at + pf_max).min(tokens.len());
                let is_last = end == tokens.len();
                self.forward_prefill_streaming(state, &tokens[at..end], has_dr, is_last, &mut moe)?;
                chunk_idx += 1;
                if total_chunks >= 2 {
                    eprintln!(
                        "  [prefill-stream] batch {chunk_idx}/{total_chunks} ({end}/{} tokens, {:.2}s elapsed)",
                        tokens.len(),
                        t_all.elapsed().as_secs_f64()
                    );
                }
                at = end;
            }
            return Ok(state.h_logits.as_f32_mut()[..self.cfg.vocab].to_vec());
        }
        let max_r = state.max_rows;
        let multi_chunk = tokens.len() > max_r;
        let total_chunks = (tokens.len() + max_r - 1) / max_r;
        let t_all = Instant::now();
        let mut chunk_idx = 0usize;
        let mut at = 0usize;
        while at < tokens.len() {
            let end = (at + max_r).min(tokens.len());
            let is_last = end == tokens.len();
            let pos0 = state.pos;
            let mode = if !force_prefill && tokens.len() == 1 {
                ChunkMode::DecodeSerial
            } else {
                ChunkMode::Prefill
            };
            let eff_opts = if force_prefill {
                ForwardOpts::default()
            } else {
                opts
            };
            self.forward_chunk_inner(state, &tokens[at..end], eff_opts, mode, has_dr, is_last, None, None, &mut moe)?;
            if let Some(dr) = self.drafter.as_mut() {
                dr.ingest(
                    &self.compute_stream,
                    &self.lin,
                    &self.glm,
                    state.taps_buf.ptr(),
                    pos0,
                    end - at,
                )?;
            }
            chunk_idx += 1;
            if multi_chunk && total_chunks >= 4 {
                eprintln!(
                    "  [prefill] chunk {chunk_idx}/{total_chunks} ({end}/{} tokens, {:.1}s elapsed)",
                    tokens.len(),
                    t_all.elapsed().as_secs_f64()
                );
            }
            at = end;
        }
        if has_dr {
            self.compute_stream.synchronize()?;
        }
        Ok(state.h_logits.as_f32_mut()[..self.cfg.vocab].to_vec())
    }

    #[inline]
    fn dflash_next_k(st: &Glm53State, opts: ForwardOpts, ctrl: &mut AdaptiveDraftCtrl) -> (usize, bool) {
        let min_room = if opts.tree_verify && st.max_verify > DF_BLOCK {
            st.max_verify
        } else {
            DF_BLOCK
        };
        if st.pos + min_room >= st.max_ctx {
            (0, false)
        } else {
            ctrl.next_step()
        }
    }

    /// Run a single-token serial decode step and return only the GPU-computed greedy argmax token ID (4-byte D2H).
    pub fn forward_greedy_id(
        &mut self,
        state: &mut Glm53State,
        token: i32,
        opts: ForwardOpts,
    ) -> Result<i32, Box<dyn Error>> {
        if state.pos + 1 > state.max_ctx {
            return Err(format!(
                "sequence length {} exceeds --max-ctx {}",
                state.pos + 1,
                state.max_ctx
            )
            .into());
        }
        let pos0 = state.pos;
        let has_dr = self.drafter.is_some();
        self.forward_chunk(state, &[token], opts, ChunkMode::DecodeSerialGreedy, has_dr, true)?;
        if let Some(dr) = self.drafter.as_mut() {
            dr.ingest(
                &self.compute_stream,
                &self.lin,
                &self.glm,
                state.taps_buf.ptr(),
                pos0,
                1,
            )?;
        }
        Ok(state.h_argmax_ids.as_i32_mut()[0])
    }

    pub fn verify_block(
        &mut self,
        state: &mut Glm53State,
        tokens: &[i32],
        opts: ForwardOpts,
    ) -> Result<Vec<i32>, Box<dyn Error>> {
        self.verify_block_probs(state, tokens, None, opts)
    }

    pub fn verify_block_probs(
        &mut self,
        state: &mut Glm53State,
        tokens: &[i32],
        row_cum_probs: Option<&[f32]>,
        opts: ForwardOpts,
    ) -> Result<Vec<i32>, Box<dyn Error>> {
        let rows = tokens.len();
        if rows == 0 || rows > state.max_verify {
            return Err(format!("verify_block rows={rows} out of 1..={}", state.max_verify).into());
        }
        let has_dr = self.drafter.is_some();
        let eff_rows = self.forward_chunk_tree(
            state,
            tokens,
            opts,
            ChunkMode::Verify,
            has_dr,
            true,
            None,
            row_cum_probs,
        )?;
        Ok(state.h_argmax_ids.as_i32_mut()[..eff_rows].to_vec())
    }

    /// Milestone 8: Run ONE batched 2-branch speculative tree verify pass over
    /// `[trunk (len = trunk_len) | Branch A | Branch B (starting at branch_b_start)]` (`rows <= max_verify`)!
    /// All dense weights & MoE expert loads are 100% shared; KDA & MLA mask Branch B cleanly from Branch A.
    pub fn verify_tree(
        &mut self,
        state: &mut Glm53State,
        tokens: &[i32],
        trunk_len: usize,
        branch_b_start: usize,
        opts: ForwardOpts,
    ) -> Result<Vec<i32>, Box<dyn Error>> {
        let rows = tokens.len();
        if rows == 0 || rows > state.max_verify {
            return Err(format!("verify_tree rows={rows} out of 1..={}", state.max_verify).into());
        }
        let has_dr = self.drafter.is_some();
        let eff_rows = self.forward_chunk_tree(
            state,
            tokens,
            opts,
            ChunkMode::Verify,
            has_dr,
            true,
            Some((trunk_len, branch_b_start)),
            None,
        )?;
        Ok(state.h_argmax_ids.as_i32_mut()[..eff_rows].to_vec())
    }

    /// Run a single-token serial decode step and sample on GPU via DICE Gumbel-Max (`4-byte D2H`).
    pub fn forward_dice_id(
        &mut self,
        state: &mut Glm53State,
        token: i32,
        opts: ForwardOpts,
        dcfg: crate::dice::DiceConfig,
    ) -> Result<i32, Box<dyn Error>> {
        if state.pos + 1 > state.max_ctx {
            return Err(format!(
                "sequence length {} exceeds --max-ctx {}",
                state.pos + 1,
                state.max_ctx
            )
            .into());
        }
        let pos0 = state.pos;
        let has_dr = self.drafter.is_some();
        self.forward_chunk(state, &[token], opts, ChunkMode::DecodeSerialGreedy, has_dr, true)?;
        self.dice.sample_f32(
            &self.compute_stream,
            state.d_logits.ptr(),
            state.d_argmax_ids.ptr(),
            0,
            0,
            1,
            self.cfg.vocab,
            self.cfg.vocab,
            dcfg.seed,
            (pos0 + 1) as u64,
            dcfg.temperature,
            dcfg.top_p,
            0.0,
        )?;
        unsafe {
            self.compute_stream
                .dtoh_async(state.h_argmax_ids.as_mut_ptr(), state.d_argmax_ids.ptr(), 4)?;
        }
        if let Some(dr) = self.drafter.as_mut() {
            dr.ingest(
                &self.compute_stream,
                &self.lin,
                &self.glm,
                state.taps_buf.ptr(),
                pos0,
                1,
            )?;
        }
        self.compute_stream.synchronize()?;
        Ok(state.h_argmax_ids.as_i32_mut()[0])
    }

    /// Batched linear verify using DICE synchronized Gumbel-Max on GPU (`temp > 0`).
    pub fn verify_block_dice(
        &mut self,
        state: &mut Glm53State,
        tokens: &[i32],
        row_cum_probs: Option<&[f32]>,
        opts: ForwardOpts,
        dcfg: crate::dice::DiceConfig,
    ) -> Result<Vec<i32>, Box<dyn Error>> {
        let rows = tokens.len();
        if rows == 0 || rows > state.max_verify {
            return Err(format!("verify_block_dice rows={rows} out of 1..={}", state.max_verify).into());
        }
        let pos0 = state.pos;
        let has_dr = self.drafter.is_some();
        let eff_rows = self.forward_chunk_tree(
            state,
            tokens,
            opts,
            ChunkMode::Verify,
            has_dr,
            true,
            None,
            row_cum_probs,
        )?;
        let res = (|| -> Result<Vec<i32>, Box<dyn Error>> {
            self.dice.sample_f32(
                &self.compute_stream,
                state.d_logits.ptr(),
                state.d_argmax_ids.ptr(),
                0,
                0,
                eff_rows,
                self.cfg.vocab,
                self.cfg.vocab,
                dcfg.seed,
                (pos0 + 1) as u64,
                dcfg.temperature,
                dcfg.top_p,
                0.0,
            )?;
            unsafe {
                self.compute_stream.dtoh_async(
                    state.h_argmax_ids.as_mut_ptr(),
                    state.d_argmax_ids.ptr(),
                    eff_rows * 4,
                )?;
            }
            self.compute_stream.synchronize()?;
            Ok(state.h_argmax_ids.as_i32_mut()[..eff_rows].to_vec())
        })();
        if res.is_err() {
            state.pending_verify = None;
        }
        res
    }

    /// Batched 2-branch speculative tree verify using DICE synchronized Gumbel-Max on GPU (`temp > 0`).
    /// Branch B rows `branch_b_start + j` receive exact draw_pos offset `trunk_len + j`.
    pub fn verify_tree_dice(
        &mut self,
        state: &mut Glm53State,
        tokens: &[i32],
        trunk_len: usize,
        branch_b_start: usize,
        opts: ForwardOpts,
        dcfg: crate::dice::DiceConfig,
    ) -> Result<Vec<i32>, Box<dyn Error>> {
        let rows = tokens.len();
        if rows == 0 || rows > state.max_verify {
            return Err(format!("verify_tree_dice rows={rows} out of 1..={}", state.max_verify).into());
        }
        let pos0 = state.pos;
        let has_dr = self.drafter.is_some();
        let eff_rows = self.forward_chunk_tree(
            state,
            tokens,
            opts,
            ChunkMode::Verify,
            has_dr,
            true,
            Some((trunk_len, branch_b_start)),
            None,
        )?;
        let res = (|| -> Result<Vec<i32>, Box<dyn Error>> {
            {
                let h_offs = &mut state.h_dice_offs.as_i32_mut()[..eff_rows];
                for r in 0..eff_rows {
                    h_offs[r] = if branch_b_start > 0 && r >= branch_b_start {
                        (trunk_len + (r - branch_b_start)) as i32
                    } else {
                        r as i32
                    };
                }
            }
            unsafe {
                self.compute_stream.htod_async(
                    state.d_dice_offs.ptr(),
                    state.h_dice_offs.as_ptr(),
                    eff_rows * 4,
                )?;
            }
            self.dice.sample_f32(
                &self.compute_stream,
                state.d_logits.ptr(),
                state.d_argmax_ids.ptr(),
                state.d_dice_offs.ptr(),
                0,
                eff_rows,
                self.cfg.vocab,
                self.cfg.vocab,
                dcfg.seed,
                (pos0 + 1) as u64,
                dcfg.temperature,
                dcfg.top_p,
                0.0,
            )?;
            unsafe {
                self.compute_stream.dtoh_async(
                    state.h_argmax_ids.as_mut_ptr(),
                    state.d_argmax_ids.ptr(),
                    eff_rows * 4,
                )?;
            }
            self.compute_stream.synchronize()?;
            Ok(state.h_argmax_ids.as_i32_mut()[..eff_rows].to_vec())
        })();
        if res.is_err() {
            state.pending_verify = None;
        }
        res
    }

    /// Exact lossless greedy acceptance evaluator for 1- or 2-branch DFlash2 draft trees.
    /// Supports lossless mid-forward speculative prefix pruning (`pred_ids.len() < 1 + tree.primary.len()`).
    /// Returns `(accepted_draft_tokens, next_anchor_token, branch_b_won)`.
    fn eval_tree_acceptance(
        &self,
        tree: &DraftTree,
        pred_ids: &[i32],
        branch_b_start: usize,
    ) -> (Vec<i32>, i32, bool) {
        let max_p = tree.primary.len().min(pred_ids.len().saturating_sub(1));
        let eff_fork = tree.fork_pos.min(max_p);
        let mut accepted = Vec::with_capacity(max_p);
        // 1. Match shared trunk `primary[0..eff_fork]`
        for i in 0..eff_fork {
            if pred_ids[i] == tree.primary[i] {
                accepted.push(tree.primary[i]);
                if self.cfg.eos_tokens.contains(&tree.primary[i]) {
                    return (accepted, pred_ids[i + 1], false);
                }
            } else {
                return (accepted, pred_ids[i], false);
            }
        }
        // 2. Check fork decision at `pred_ids[eff_fork]`
        if eff_fork < max_p && pred_ids[eff_fork] == tree.primary[eff_fork] {
            // Branch A won!
            for i in eff_fork..max_p {
                if pred_ids[i] == tree.primary[i] {
                    accepted.push(tree.primary[i]);
                    if self.cfg.eos_tokens.contains(&tree.primary[i]) {
                        return (accepted, pred_ids[i + 1], false);
                    }
                } else {
                    return (accepted, pred_ids[i], false);
                }
            }
            return (accepted, pred_ids[max_p], false);
        }
        if !tree.branch_b.is_empty()
            && branch_b_start > 0
            && branch_b_start + tree.branch_b.len() <= pred_ids.len()
            && pred_ids[eff_fork] == tree.branch_b[0]
        {
            // Branch B won!!
            accepted.push(tree.branch_b[0]);
            if self.cfg.eos_tokens.contains(&tree.branch_b[0]) {
                return (accepted, pred_ids[branch_b_start], true);
            }
            for j in 1..tree.branch_b.len() {
                if pred_ids[branch_b_start + j - 1] == tree.branch_b[j] {
                    accepted.push(tree.branch_b[j]);
                    if self.cfg.eos_tokens.contains(&tree.branch_b[j]) {
                        return (accepted, pred_ids[branch_b_start + j], true);
                    }
                } else {
                    return (accepted, pred_ids[branch_b_start + j - 1], true);
                }
            }
            let last_b = branch_b_start + tree.branch_b.len() - 1;
            return (accepted, pred_ids[last_b], true);
        }
        // Neither branch matched at eff_fork (or batch was pruned at eff_fork) -> emit trunk + target's true token!
        (accepted, pred_ids[eff_fork], false)
    }

    /// Commit `keep` (`1..=rows`) accepted rows from the preceding `verify_block`:
    /// swaps/replays KDA recurrent state across all 34 KDA layers, shifts all 34 KDA conv windows,
    /// ingests the `keep` accepted target taps into DFlash2's KV rings, and advances `state.pos += keep`.
    pub fn commit_verify(
        &mut self,
        st: &mut Glm53State,
        rows: usize,
        keep: usize,
    ) -> Result<(), Box<dyn Error>> {
        let pv = st
            .pending_verify
            .as_ref()
            .ok_or("commit_verify called with no pending verify")?;
        if pv.tree.is_some() {
            return Err("commit_verify called for a tree verify; use commit_verify_tree".into());
        }
        if rows != pv.orig_rows {
            return Err(format!(
                "commit_verify rows={rows} does not match pending verify orig_rows={}",
                pv.orig_rows
            )
            .into());
        }
        if !(keep >= 1 && keep <= pv.tokens.len() && pv.orig_rows <= st.max_verify) {
            return Err(format!(
                "commit_verify out-of-range: keep={keep}, orig_rows={}, effective={}, max_verify={}",
                pv.orig_rows,
                pv.tokens.len(),
                st.max_verify
            )
            .into());
        }
        // Consume the pending record before mutating GPU/host state so a mid-commit error cannot be replayed twice.
        let pv = st.pending_verify.take().unwrap();
        let orig_rows = pv.orig_rows;
        let kda_n = self.cfg.kda_layers();
        let cur = st.kda_cur;
        let alt = 1 - cur;
        if keep < orig_rows {
            let state_stride = (self.cfg.kda_heads * self.cfg.kda_dim * self.cfg.kda_dim) as i64;
            let kv_stride = (st.max_verify * self.cfg.kda_heads * self.cfg.kda_dim) as i64;
            let b_stride = (st.max_verify * self.cfg.kda_heads) as i64;
            self.glm.kda_replay_layers(
                &self.compute_stream,
                kda_n,
                self.cfg.kda_heads,
                st.kda_rec[cur].ptr(),
                state_stride,
                st.kda_k_save.ptr(),
                st.kda_v_save.ptr(),
                st.kda_g_save.ptr(),
                st.kda_b_save.ptr(),
                kv_stride,
                b_stride,
                keep,
                st.kda_rec[alt].ptr(),
                0,
                0,
            )?;
        }
        st.kda_cur = alt;
        self.glm.kda_conv_shift_all(
            &self.compute_stream,
            kda_n,
            st.kda_conv.ptr(),
            st.kda_p_save.ptr(),
            keep,
            st.max_verify,
            self.cfg.kda_conv_c(),
            0,
            0,
        )?;
        let pos0 = st.pos;
        if let Some(dr) = self.drafter.as_mut() {
            dr.ingest(
                &self.compute_stream,
                &self.lin,
                &self.glm,
                st.taps_buf.ptr(),
                pos0,
                keep,
            )?;
        }
        st.pos += keep;
        st.live_tokens.extend_from_slice(&pv.tokens[..keep]);
        Ok(())
    }

    /// Milestone 8: Commit `keep` accepted rows from a 2-branch `verify_tree` pass!
    /// When `branch_b_won == true`, remaps KDA replay + conv shift, compacts `mla_kv` + `dsa.ik`/`ig`
    /// + refreshes `dsa.pk`, and ingests `[trunk, Branch B]` taps into DFlash2 with 0 host copies!
    pub fn commit_verify_tree(
        &mut self,
        st: &mut Glm53State,
        rows: usize,
        trunk_len: usize,
        branch_b_start: usize,
        keep: usize,
        branch_b_won: bool,
    ) -> Result<(), Box<dyn Error>> {
        let pv = st
            .pending_verify
            .as_ref()
            .ok_or("commit_verify_tree called with no pending verify")?;
        if pv.tree != Some((trunk_len, branch_b_start)) {
            return Err(format!(
                "commit_verify_tree geometry ({trunk_len}, {branch_b_start}) does not match pending verify {:?}",
                pv.tree
            )
            .into());
        }
        if rows != pv.orig_rows || pv.orig_rows > st.max_verify {
            return Err(format!(
                "commit_verify_tree rows={rows} does not match pending verify orig_rows={} (max_verify={})",
                pv.orig_rows, st.max_verify
            )
            .into());
        }
        if !(trunk_len >= 1 && trunk_len <= branch_b_start && branch_b_start <= pv.orig_rows) {
            return Err(format!(
                "commit_verify_tree invalid tree bounds: trunk_len={trunk_len}, branch_b_start={branch_b_start}, rows={rows}"
            )
            .into());
        }
        if branch_b_won {
            if keep <= trunk_len || keep > rows {
                return Err(format!(
                    "commit_verify_tree branch_b_won requires trunk_len ({trunk_len}) < keep ({keep}) <= rows ({rows})"
                )
                .into());
            }
            let acc_b = keep - trunk_len;
            let needed = branch_b_start
                .checked_add(acc_b)
                .ok_or("commit_verify_tree branch_b index overflow")?;
            if trunk_len > pv.tokens.len() || needed > pv.tokens.len() {
                return Err(format!(
                    "commit_verify_tree out-of-range: trunk_len={trunk_len}, branch_b_start={branch_b_start}, acc_b={acc_b}, effective={}",
                    pv.tokens.len()
                )
                .into());
            }
        } else if !(keep >= 1 && keep <= branch_b_start && keep <= pv.tokens.len()) {
            return Err(format!(
                "commit_verify_tree Branch A out-of-range: keep={keep}, branch_b_start={branch_b_start}, effective={}",
                pv.tokens.len()
            )
            .into());
        }
        // Consume the pending record before mutating GPU/host state so a mid-commit error cannot be replayed twice.
        let pv = st.pending_verify.take().unwrap();
        let kda_n = self.cfg.kda_layers();
        let cur = st.kda_cur;
        let alt = 1 - cur;
        let (tt, tb) = if branch_b_won {
            (trunk_len, branch_b_start)
        } else {
            (0, 0)
        };
        // Note: in tree mode, `state_out` held the fork checkpoint, so always replay exact `keep` steps!
        let state_stride = (self.cfg.kda_heads * self.cfg.kda_dim * self.cfg.kda_dim) as i64;
        let kv_stride = (st.max_verify * self.cfg.kda_heads * self.cfg.kda_dim) as i64;
        let b_stride = (st.max_verify * self.cfg.kda_heads) as i64;
        self.glm.kda_replay_layers(
            &self.compute_stream,
            kda_n,
            self.cfg.kda_heads,
            st.kda_rec[cur].ptr(),
            state_stride,
            st.kda_k_save.ptr(),
            st.kda_v_save.ptr(),
            st.kda_g_save.ptr(),
            st.kda_b_save.ptr(),
            kv_stride,
            b_stride,
            keep,
            st.kda_rec[alt].ptr(),
            tt,
            tb,
        )?;
        st.kda_cur = alt;
        self.glm.kda_conv_shift_all(
            &self.compute_stream,
            kda_n,
            st.kda_conv.ptr(),
            st.kda_p_save.ptr(),
            keep,
            st.max_verify,
            self.cfg.kda_conv_c(),
            tt,
            tb,
        )?;
        let pos0 = st.pos;
        if branch_b_won {
            let acc_b = keep - trunk_len;
            let mla_n = self.cfg.mla_layers();
            if st.kv_int8 {
                let kv_sc = st.mla_kv_sc.as_ref().expect("kv_int8 requires mla_kv_sc");
                self.glm.mla_compact_kv_q8(
                    &self.compute_stream,
                    mla_n,
                    st.mla_kv.ptr(),
                    kv_sc.ptr(),
                    pos0 + trunk_len,
                    pos0 + branch_b_start,
                    st.max_ctx,
                    acc_b,
                    self.cfg.kv_lora,
                )?;
            } else {
                self.glm.mla_compact_kv_bf16(
                    &self.compute_stream,
                    mla_n,
                    st.mla_kv.ptr(),
                    pos0 + trunk_len,
                    pos0 + branch_b_start,
                    st.max_ctx,
                    acc_b,
                    self.cfg.kv_lora,
                )?;
            }
            if let Some(dsa) = st.dsa.as_ref() {
                self.glm.dsa_compact_ik_ig(
                    &self.compute_stream,
                    mla_n,
                    dsa.ik.ptr(),
                    dsa.ig.ptr(),
                    pos0 + trunk_len,
                    pos0 + branch_b_start,
                    dsa.ik_cap,
                    acc_b,
                )?;
                let ik_stride = dsa.ik_cap * DSA_DIM * 2;
                let pk_stride = dsa.pk_cap * DSA_DIM * 2;
                for layer in &self.layers {
                    if let MixerWeights::Mla { idx, w } = &layer.mixer {
                        if let Some(ix) = w.indexer.as_ref() {
                            self.glm.dsa_pool_keys(
                                &self.compute_stream,
                                dsa.ik.at(idx * ik_stride),
                                dsa.ig.at(idx * ik_stride),
                                ix.ape.ptr(),
                                dsa.pk.at(idx * pk_stride),
                                pos0 + trunk_len,
                                acc_b,
                                dsa.ik_cap,
                                dsa.pk_cap,
                            )?;
                        }
                    }
                }
            }
            if let Some(dr) = self.drafter.as_mut() {
                let tap_row_bytes = 5 * self.cfg.hidden * 2;
                dr.ingest(
                    &self.compute_stream,
                    &self.lin,
                    &self.glm,
                    st.taps_buf.ptr(),
                    pos0,
                    trunk_len,
                )?;
                dr.ingest(
                    &self.compute_stream,
                    &self.lin,
                    &self.glm,
                    st.taps_buf.at(branch_b_start * tap_row_bytes),
                    pos0 + trunk_len,
                    acc_b,
                )?;
            }
        } else if let Some(dr) = self.drafter.as_mut() {
            dr.ingest(
                &self.compute_stream,
                &self.lin,
                &self.glm,
                st.taps_buf.ptr(),
                pos0,
                keep,
            )?;
        }
        st.pos += keep;
        if branch_b_won {
            let acc_b = keep - trunk_len;
            st.live_tokens.extend_from_slice(&pv.tokens[..trunk_len]);
            st.live_tokens
                .extend_from_slice(&pv.tokens[branch_b_start..branch_b_start + acc_b]);
        } else {
            st.live_tokens.extend_from_slice(&pv.tokens[..keep]);
        }
        Ok(())
    }

    /// Generate up to `max_tokens` greedily starting from `first_token` (after prefill),
    /// using DFlash2 speculative decoding (`block_size = 8`, 2-Branch Speculative Tree when enabled!) when loaded.
    pub fn generate_greedy_dflash2(
        &mut self,
        st: &mut Glm53State,
        first_token: i32,
        max_tokens: usize,
        max_drafts: usize,
        conf_threshold: f64,
        opts: ForwardOpts,
    ) -> Result<(Vec<i32>, SpecDecodeStats), Box<dyn Error>> {
        let mut generated = Vec::with_capacity(max_tokens);
        generated.push(first_token);
        let mut stats = SpecDecodeStats::default();
        let mut anchor = first_token;
        let d = self.cfg.hidden;
        let vocab = self.cfg.vocab;
        let mut ctrl = AdaptiveDraftCtrl::new(opts.adaptive_draft, max_drafts);
        let use_hs = crate::hybridspec::hybridspec_enabled();
        let mut hs_ctrl = crate::hybridspec::HybridSpecController::new(
            st.max_verify,
            crate::hybridspec::VerifyCostTier::TieredStreaming,
        );

        while generated.len() < max_tokens && st.pos + 1 < st.max_ctx && !self.cfg.eos_tokens.contains(&anchor) {
            let (cur_k, is_probe) = Self::dflash_next_k(st, opts, &mut ctrl);
            if cur_k == 0 {
                let tv0 = Instant::now();
                let next_tok = self.forward_greedy_id(st, anchor, opts)?;
                let dt_s = tv0.elapsed().as_secs_f64();
                stats.verify_secs += dt_s;
                ctrl.record_serial(dt_s, is_probe);
                generated.push(next_tok);
                anchor = next_tok;
                continue;
            }
            // 1. Propose 1- or 2-branch speculative tree in ONE DFlash2 GPU pass (~2.8 ms/rd).
            //    (6-gram prompt copy stays enabled for resident self-speculation without DFlash2.)
            let tr_start = Instant::now();
            let td0 = Instant::now();
            let eff_conf = if use_hs { 0.0 } else { conf_threshold };
            let mut tree: DraftTree = {
                let dr = self.drafter.as_mut().ok_or("DFlash2 drafter not loaded")?;
                let lin = &self.lin;
                let glm = &self.glm;
                let lm_head = &self.lm_head;
                let embed_slice = self.embed_host.as_slice();
                if opts.tree_verify && st.max_verify > DF_BLOCK {
                    dr.propose_tree(
                        &self.compute_stream,
                        lin,
                        glm,
                        embed_slice,
                        |stream, x_ptr, out_ptr, r| {
                            lm_head.apply(lin, stream, x_ptr, d, out_ptr, vocab, r, true)
                        },
                        anchor,
                        st.pos,
                        cur_k,
                        eff_conf,
                        st.max_verify,
                    )?
                } else {
                    let (primary, row_cum_probs) = dr.propose(
                        &self.compute_stream,
                        lin,
                        glm,
                        embed_slice,
                        |stream, x_ptr, out_ptr, r| {
                            lm_head.apply(lin, stream, x_ptr, d, out_ptr, vocab, r, true)
                        },
                        anchor,
                        st.pos,
                        cur_k,
                        eff_conf,
                    )?;
                    let fpos = primary.len();
                    DraftTree {
                        primary,
                        row_cum_probs,
                        fork_pos: fpos,
                        branch_b: Vec::new(),
                        branch_b_ev_gain: 0.0,
                    }
                }
            };
            let hs_pred_acc = if use_hs {
                Some(trim_draft_tree_hybridspec(&mut tree, &hs_ctrl))
            } else {
                None
            };
            stats.draft_secs += td0.elapsed().as_secs_f64();

            // 2. Verify full 1- or 2-branch tree in ONE batched target pass!
            let has_b = !tree.branch_b.is_empty();
            let trunk_len = 1 + tree.fork_pos;
            let branch_b_start = if has_b { 1 + tree.primary.len() } else { 0 };
            let mut verify_toks = Vec::with_capacity(1 + tree.primary.len() + tree.branch_b.len());
            verify_toks.push(anchor);
            verify_toks.extend_from_slice(&tree.primary);
            verify_toks.extend_from_slice(&tree.branch_b);
            let rows = verify_toks.len();

            let tv0 = Instant::now();
            let pred_ids = if has_b {
                self.verify_tree(st, &verify_toks, trunk_len, branch_b_start, opts)?
            } else {
                self.verify_block_probs(st, &verify_toks, Some(&tree.row_cum_probs), opts)?
            };
            stats.verify_secs += tv0.elapsed().as_secs_f64();

            // 3. Exact lossless greedy acceptance (Trunk -> Branch A or Branch B!)
            let (accepted_toks, next_anchor, branch_b_won) =
                self.eval_tree_acceptance(&tree, &pred_ids, branch_b_start);
            let accepted = accepted_toks.len();
            let keep = accepted + 1;
            stats.rounds += 1;
            stats.total_drafted += tree.primary.len() + tree.branch_b.len();
            stats.total_accepted += accepted;
            if branch_b_won {
                stats.tree_b_wins += 1;
                stats.tree_b_accepted += accepted - tree.fork_pos;
            }

            let mut hit_eos = false;
            for &dtok in &accepted_toks {
                if generated.len() < max_tokens {
                    generated.push(dtok);
                    if self.cfg.eos_tokens.contains(&dtok) {
                        hit_eos = true;
                        break;
                    }
                }
            }
            if !hit_eos && generated.len() < max_tokens {
                generated.push(next_anchor);
                if self.cfg.eos_tokens.contains(&next_anchor) {
                    hit_eos = true;
                }
            }

            // 4. Commit accepted path (KDA replay + conv shift + Branch B KV/DSA compact + DFlash2 ingest)
            let tc0 = Instant::now();
            if has_b {
                self.commit_verify_tree(st, rows, trunk_len, branch_b_start, keep, branch_b_won)?;
            } else {
                self.commit_verify(st, rows, keep)?;
            }
            stats.commit_secs += tc0.elapsed().as_secs_f64();
            let round_secs = tr_start.elapsed().as_secs_f64();
            ctrl.record_round(keep, round_secs, is_probe);
            if let Some(pred_acc) = hs_pred_acc {
                if !hit_eos {
                    hs_ctrl.observe_round(rows, pred_acc, accepted, round_secs * 1000.0);
                }
            }

            if hit_eos {
                break;
            }
            anchor = next_anchor;
        }
        self.compute_stream.synchronize()?;
        Ok((generated, stats))
    }

    /// 100% LOSSLESS Zero-NVMe Resident-Only Self-Speculation (`--self-spec K`):
    /// Drafts up to `K` (`1..=7`) tokens using ONLY already-VRAM-resident experts (`0` NVMe reads,
    /// `0` PCIe HtoD, `0` CPU-GPU syncs across all 45 layers, `0 MiB` extra drafter VRAM, works at ANY `max_ctx`!),
    /// then verifies `[anchor, d_0, ..., d_{k-1}]` in ONE batched exact target pass via `verify_block` + `commit_verify`.
    /// Output is 100% bit-exact to serial decode!
    pub fn generate_greedy_self_spec(
        &mut self,
        st: &mut Glm53State,
        first_token: i32,
        max_tokens: usize,
        draft_k: usize,
        opts: ForwardOpts,
    ) -> Result<(Vec<i32>, SpecDecodeStats), Box<dyn Error>> {
        let k_max = draft_k.clamp(1, st.max_verify.saturating_sub(1));
        let mut generated = Vec::with_capacity(max_tokens);
        generated.push(first_token);
        let mut stats = SpecDecodeStats::default();
        let mut anchor = first_token;
        let rec_bytes = st.kda_rec[0].len();
        let conv_bytes = st.kda_conv.len();
        if st.ngram_copy_enabled {
            st.ngram_index.clear();
            st.ngram_index.extend_tokens(&st.live_tokens);
        }

        while generated.len() < max_tokens && !self.cfg.eos_tokens.contains(&anchor) {
            if st.pos + 1 >= st.max_ctx {
                break;
            }
            let max_room = (st.max_ctx - 1 - st.pos).min(k_max);
            let remain_gen = max_tokens.saturating_sub(generated.len());
            let copy_d = max_room.min(DF_BLOCK - 1).min(remain_gen.saturating_sub(1));

            // 1. Try O(1) FlatNgramIndex prompt/history copy first; otherwise draft up to `max_room` tokens
            //    on GPU using ONLY VRAM-resident experts (ZERO NVMe!)
            let td0 = Instant::now();
            let (copied, used_lookup) = if st.ngram_copy_enabled && copy_d >= 2 {
                match st
                    .ngram_index
                    .propose(anchor, copy_d)
                    .filter(|p| p.is_standalone_accepted())
                {
                    Some(lp) => {
                        let take = lp.tokens.len().min(copy_d);
                        (Some(lp.tokens[..take].to_vec()), true)
                    }
                    None => (None, false),
                }
            } else {
                (None, false)
            };
            let drafts = if let Some(c) = copied {
                c
            } else {
                let saved_pos = st.pos;
                let saved_cur = st.kda_cur;
                let scratch_cur = 1 - saved_cur;
                self.compute_stream
                    .dtod_async(st.kda_rec[scratch_cur].ptr(), st.kda_rec[saved_cur].ptr(), rec_bytes)?;
                self.compute_stream
                    .dtod_async(st.kda_conv_bak.ptr(), st.kda_conv.ptr(), conv_bytes)?;
                st.kda_cur = scratch_cur;

                let mut drafts = Vec::with_capacity(max_room);
                let mut oracle_keys: Vec<usize> = Vec::new();
                let mut oracle_cursor = 0usize;
                let mut cur_tok = anchor;
                let e_cnt = self.cfg.num_experts;
                let moe_n = self.cfg.moe_layers();
                let slots = self.cfg.top_k + 1;
                for step_i in 0..max_room {
                    self.forward_chunk(st, &[cur_tok], opts, ChunkMode::DraftResident, false, true)?;
                    let pred = st.h_argmax_ids.as_i32_mut()[0];
                    let prob = st.h_argmax_probs.as_f32_mut()[0];
                    drafts.push(pred);
                    if step_i == 0 {
                        let hp = &st.h_all_picks.as_i32_mut()[..moe_n * slots];
                        for ml in 0..moe_n {
                            let base_key = ml * e_cnt;
                            for k_rank in 0..self.cfg.top_k {
                                let p = hp[ml * slots + k_rank];
                                if p >= 0 && (p as usize) < e_cnt {
                                    let gk = base_key + (p as usize);
                                    if self.pool.vram_cache.peek(gk).is_none()
                                        && self.pool.ram_cache.peek(gk).is_none()
                                        && self.pool.ram_cache.pending(gk).is_none()
                                        && !oracle_keys.contains(&gk)
                                    {
                                        oracle_keys.push(gk);
                                    }
                                }
                            }
                        }
                    }
                    if oracle_cursor < oracle_keys.len() {
                        let _ = self.pool.poll_spec_only();
                        if self.pool.spec_inflight_count() == 0 {
                            let submitted = self
                                .pool
                                .start_spec_prefetch(&oracle_keys[oracle_cursor..], 8)
                                .unwrap_or(0);
                            oracle_cursor += submitted.max(1);
                        }
                    }
                    if self.cfg.eos_tokens.contains(&pred) {
                        break;
                    }
                    if opts.self_spec_conf > 0.0 && prob < opts.self_spec_conf {
                        break;
                    }
                    cur_tok = pred;
                }

                // Restore exact pre-draft KDA/conv/pos state (verify_block overwrites mla_kv/dsa slots in place!)
                st.pos = saved_pos;
                st.live_tokens.truncate(saved_pos);
                st.pending_verify = None;
                st.kda_cur = saved_cur;
                self.compute_stream
                    .dtod_async(st.kda_conv.ptr(), st.kda_conv_bak.ptr(), conv_bytes)?;
                drafts
            };
            stats.draft_secs += td0.elapsed().as_secs_f64();

            // 2. Verify [anchor, d_0, ..., d_{m-1}] in ONE batched exact target pass!
            let mut verify_toks = Vec::with_capacity(1 + drafts.len());
            verify_toks.push(anchor);
            verify_toks.extend_from_slice(&drafts);
            let rows = verify_toks.len();

            let tv0 = Instant::now();
            let pred_ids = self.verify_block(st, &verify_toks, opts)?;
            stats.verify_secs += tv0.elapsed().as_secs_f64();

            // 3. Exact lossless greedy acceptance
            let mut accepted = 0usize;
            for i in 0..drafts.len().min(pred_ids.len().saturating_sub(1)) {
                if pred_ids[i] == drafts[i] {
                    accepted += 1;
                    if self.cfg.eos_tokens.contains(&drafts[i]) {
                        break;
                    }
                } else {
                    break;
                }
            }
            let keep = accepted + 1;
            stats.rounds += 1;
            stats.total_drafted += drafts.len();
            stats.total_accepted += accepted;

            let mut hit_eos = false;
            for &dtok in &drafts[..accepted] {
                if generated.len() < max_tokens {
                    generated.push(dtok);
                    if self.cfg.eos_tokens.contains(&dtok) {
                        hit_eos = true;
                        break;
                    }
                }
            }
            let next_anchor = pred_ids[accepted];
            if !hit_eos && generated.len() < max_tokens {
                generated.push(next_anchor);
                if self.cfg.eos_tokens.contains(&next_anchor) {
                    hit_eos = true;
                }
            }

            // 4. Commit exact accepted prefix
            let tc0 = Instant::now();
            self.commit_verify(st, rows, keep)?;
            if st.ngram_copy_enabled {
                st.ngram_index.record_accepted(accepted, used_lookup);
                st.ngram_index.extend_tokens(&verify_toks[..keep]);
            }
            stats.commit_secs += tc0.elapsed().as_secs_f64();

            if hit_eos {
                break;
            }
            anchor = next_anchor;
        }
        self.compute_stream.synchronize()?;
        Ok((generated, stats))
    }

    fn forward_chunk(
        &mut self,
        st: &mut Glm53State,
        tokens: &[i32],
        opts: ForwardOpts,
        mode: ChunkMode,
        capture_taps: bool,
        compute_logits: bool,
    ) -> Result<(), Box<dyn Error>> {
        let _ = self.forward_chunk_tree(st, tokens, opts, mode, capture_taps, compute_logits, None, None)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_layer_attn(
        &self,
        st: &Glm53State,
        l: usize,
        rows: usize,
        is_verify: bool,
        tree_trunk_len: usize,
        tree_b_start: usize,
        use_sparse_mode: bool,
        np_stride: usize,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden;
        let kda_rec_stride = self.cfg.kda_heads * self.cfg.kda_dim * self.cfg.kda_dim * 4;
        let kda_conv_stride = 3 * self.cfg.kda_conv_c() * 2;
        let mla_kv_stride = if st.kv_int8 {
            st.max_ctx * self.cfg.kv_lora
        } else {
            st.max_ctx * self.cfg.kv_lora * 2
        };
        let mla_kv_sc_stride = st.max_ctx * 4;
        let p_stride = self.cfg.kda_p_stride();
        let b_off = self.cfg.kda_b_off();
        let n_kda = self.cfg.kda_heads * self.cfg.kda_dim;

        let layer = &self.layers[l];
        self.glm.hc_pre(
            &self.compute_stream,
            st.x.ptr(),
            layer.attn_hc.fn_w.ptr(),
            st.hc_part.ptr(),
            layer.attn_hc.base.ptr(),
            layer.attn_hc.scale.ptr(),
            layer.in_norm.ptr(),
            st.normed.ptr(),
            st.post.ptr(),
            st.comb.ptr(),
            rows,
            d,
            self.cfg.rms_eps,
            self.cfg.hc_eps,
            self.cfg.hc_sinkhorn_iters,
        )?;

        match &layer.mixer {
            MixerWeights::Kda { idx, w } => {
                w.qkv_proj.apply(
                    &self.lin,
                    &self.compute_stream,
                    st.normed.ptr(),
                    d,
                    st.kda_p.ptr(),
                    p_stride,
                    rows,
                    false,
                )?;
                let fa_off = 3 * n_kda;
                self.lin.linear_bf16(
                    &self.compute_stream,
                    st.normed.ptr(),
                    d,
                    w.fgb_proj.ptr(),
                    st.kda_p.at(fa_off * 2),
                    p_stride,
                    rows,
                    2 * self.cfg.kda_dim + self.cfg.kda_heads,
                    d,
                    false,
                )?;
                self.lin.linear_bf16(
                    &self.compute_stream,
                    st.kda_p.at(fa_off * 2),
                    p_stride,
                    w.f_b_proj.ptr(),
                    st.kda_ka.ptr(),
                    n_kda,
                    rows,
                    n_kda,
                    self.cfg.kda_dim,
                    false,
                )?;
                self.lin.linear_bf16(
                    &self.compute_stream,
                    st.kda_p.at((fa_off + self.cfg.kda_dim) * 2),
                    p_stride,
                    w.g_b_proj.ptr(),
                    st.kda_kg.ptr(),
                    n_kda,
                    rows,
                    n_kda,
                    self.cfg.kda_dim,
                    false,
                )?;

                let cur = st.kda_cur;
                let rec_in = st.kda_rec[cur].at(idx * kda_rec_stride);
                let conv_ptr = st.kda_conv.at(idx * kda_conv_stride);
                if is_verify {
                    let alt = 1 - cur;
                    let rec_out = st.kda_rec[alt].at(idx * kda_rec_stride);
                    let kv_layer_elems = st.max_verify * n_kda;
                    let b_layer_elems = st.max_verify * self.cfg.kda_heads;
                    let p_layer_elems = st.max_verify * self.cfg.kda_conv_c();
                    self.glm.kda_chain_save_ctrl(
                        &self.compute_stream,
                        self.cfg.kda_heads,
                        st.kda_p.ptr(),
                        p_stride,
                        b_off,
                        st.kda_ka.ptr(),
                        st.kda_kg.ptr(),
                        conv_ptr,
                        w.conv_w.ptr(),
                        rec_in,
                        w.a_log.ptr(),
                        w.dt_bias.ptr(),
                        w.o_norm.ptr(),
                        self.cfg.rms_eps,
                        self.cfg.kda_lower,
                        rows,
                        st.kda_out.ptr(),
                        rec_out,
                        st.kda_k_save.at(idx * kv_layer_elems * 4),
                        st.kda_v_save.at(idx * kv_layer_elems * 2),
                        st.kda_g_save.at(idx * kv_layer_elems * 4),
                        st.kda_b_save.at(idx * b_layer_elems * 4),
                        st.kda_p_save.at(idx * p_layer_elems * 2),
                        tree_trunk_len,
                        tree_b_start,
                        ctrl_ptr,
                    )?;
                } else {
                    self.glm.kda_chain(
                        &self.compute_stream,
                        self.cfg.kda_heads,
                        st.kda_p.ptr(),
                        p_stride,
                        b_off,
                        st.kda_ka.ptr(),
                        st.kda_kg.ptr(),
                        conv_ptr,
                        w.conv_w.ptr(),
                        rec_in,
                        w.a_log.ptr(),
                        w.dt_bias.ptr(),
                        w.o_norm.ptr(),
                        self.cfg.rms_eps,
                        self.cfg.kda_lower,
                        rows,
                        st.kda_out.ptr(),
                        rec_in,
                    )?;
                    self.glm.kda_conv_shift(
                        &self.compute_stream,
                        conv_ptr,
                        st.kda_p.ptr(),
                        rows,
                        p_stride,
                        self.cfg.kda_conv_c(),
                    )?;
                }
                w.o_proj.apply(
                    &self.lin,
                    &self.compute_stream,
                    st.kda_out.ptr(),
                    n_kda,
                    st.branch.ptr(),
                    d,
                    rows,
                    true,
                )?;
            }
            MixerWeights::Mla { idx, w } => {
                w.q_a_proj.apply(
                    &self.lin,
                    &self.compute_stream,
                    st.normed.ptr(),
                    d,
                    st.mla_qa_raw.ptr(),
                    self.cfg.q_lora,
                    rows,
                    false,
                )?;
                w.kv_a_proj.apply(
                    &self.lin,
                    &self.compute_stream,
                    st.normed.ptr(),
                    d,
                    st.mla_kva_raw.ptr(),
                    self.cfg.kv_lora,
                    rows,
                    false,
                )?;
                self.glm.rmsnorm_bf16(
                    &self.compute_stream,
                    st.mla_qa_raw.ptr(),
                    self.cfg.q_lora,
                    w.q_a_norm.ptr(),
                    st.mla_qr.ptr(),
                    self.cfg.q_lora,
                    rows,
                    self.cfg.q_lora,
                    self.cfg.rms_eps,
                )?;
                self.glm.rmsnorm_bf16(
                    &self.compute_stream,
                    st.mla_kva_raw.ptr(),
                    self.cfg.kv_lora,
                    w.kv_a_norm.ptr(),
                    st.mla_lat.ptr(),
                    self.cfg.kv_lora,
                    rows,
                    self.cfg.kv_lora,
                    self.cfg.rms_eps,
                )?;
                w.q_b_proj.apply(
                    &self.lin,
                    &self.compute_stream,
                    st.mla_qr.ptr(),
                    self.cfg.q_lora,
                    st.mla_q.ptr(),
                    self.cfg.mla_heads * self.cfg.qk_nope,
                    rows,
                    false,
                )?;
                self.glm.mla_absorb_q(
                    &self.compute_stream,
                    st.mla_q.ptr(),
                    w.wk.ptr(),
                    st.mla_qa.ptr(),
                    rows,
                    self.cfg.mla_heads,
                    self.cfg.qk_nope,
                    self.cfg.kv_lora,
                )?;
                let kv_ptr = st.mla_kv.at(idx * mla_kv_stride);
                let kv_sc_ptr = st.mla_kv_sc.as_ref().map(|s| s.at(idx * mla_kv_sc_stride));
                if let Some(sc_ptr) = kv_sc_ptr {
                    self.glm.mla_write_kv_q8_ctrl(
                        &self.compute_stream,
                        st.mla_lat.ptr(),
                        kv_ptr,
                        sc_ptr,
                        st.pos,
                        st.max_ctx,
                        rows,
                        self.cfg.kv_lora,
                        ctrl_ptr,
                    )?;
                } else {
                    self.glm.mla_write_kv_ctrl(
                        &self.compute_stream,
                        st.mla_lat.ptr(),
                        kv_ptr,
                        st.pos,
                        st.max_ctx,
                        rows,
                        self.cfg.kv_lora,
                        ctrl_ptr,
                    )?;
                }
                let scale = 1.0f32 / (self.cfg.qk_nope as f32).sqrt();
                let use_sparse = if let (Some(ix), Some(dsa)) = (w.indexer.as_ref(), st.dsa.as_ref()) {
                    self.lin.linear_bf16(
                        &self.compute_stream,
                        st.normed.ptr(),
                        d,
                        ix.wk.ptr(),
                        dsa.k_raw.ptr(),
                        DSA_DIM,
                        rows,
                        DSA_DIM,
                        d,
                        false,
                    )?;
                    self.lin.linear_bf16(
                        &self.compute_stream,
                        st.normed.ptr(),
                        d,
                        ix.w_proj.ptr(),
                        dsa.w_raw.ptr(),
                        DSA_HEADS,
                        rows,
                        DSA_HEADS,
                        d,
                        false,
                    )?;
                    self.lin.linear_bf16(
                        &self.compute_stream,
                        st.normed.ptr(),
                        d,
                        ix.gate.ptr(),
                        dsa.g_raw.ptr(),
                        DSA_DIM,
                        rows,
                        DSA_DIM,
                        d,
                        true,
                    )?;
                    let ik_stride = dsa.ik_cap * DSA_DIM * 2;
                    let pk_stride = dsa.pk_cap * DSA_DIM * 2;
                    let ik_ptr = dsa.ik.at(idx * ik_stride);
                    let ig_ptr = dsa.ig.at(idx * ik_stride);
                    let pk_ptr = dsa.pk.at(idx * pk_stride);
                    self.glm.dsa_index_write_ctrl(
                        &self.compute_stream,
                        dsa.k_raw.ptr(),
                        dsa.g_raw.ptr(),
                        ix.k_norm_w.ptr(),
                        ix.k_norm_b.ptr(),
                        ik_ptr,
                        ig_ptr,
                        st.pos,
                        dsa.ik_cap,
                        1e-6,
                        rows,
                        ctrl_ptr,
                    )?;
                    self.glm.dsa_pool_keys_ctrl(
                        &self.compute_stream,
                        ik_ptr,
                        ig_ptr,
                        ix.ape.ptr(),
                        pk_ptr,
                        st.pos,
                        rows,
                        dsa.ik_cap,
                        dsa.pk_cap,
                        ctrl_ptr,
                    )?;
                    if use_sparse_mode {
                        ix.wq_b.apply(
                            &self.lin,
                            &self.compute_stream,
                            st.mla_qr.ptr(),
                            self.cfg.q_lora,
                            dsa.qi.ptr(),
                            DSA_HEADS * DSA_DIM,
                            rows,
                            false,
                        )?;
                        let eff_np = if np_stride > 0 {
                            np_stride
                        } else {
                            ((st.pos + rows) / DSA_KPOOL).min(dsa.pk_cap).max(DSA_TOPK_POOLS + 1)
                        };
                        self.select_dsa(dsa, pk_ptr, st.pos, eff_np, rows,
                                        tree_trunk_len, tree_b_start, ctrl_ptr)?;
                        if let Some(sc_ptr) = kv_sc_ptr {
                            self.glm.mla_attend_sparse_q8_ctrl(
                                &self.compute_stream,
                                st.mla_qa.ptr(),
                                kv_ptr,
                                sc_ptr,
                                dsa.tokens.ptr(),
                                dsa.counts.ptr(),
                                st.mla_ol.ptr(),
                                st.pos,
                                st.max_ctx,
                                DSA_TOKEN_STRIDE,
                                rows,
                                self.cfg.mla_heads,
                                self.cfg.kv_lora,
                                scale,
                                tree_trunk_len,
                                tree_b_start,
                                ctrl_ptr,
                            )?;
                        } else {
                            self.glm.mla_attend_sparse_ctrl(
                                &self.compute_stream,
                                st.mla_qa.ptr(),
                                kv_ptr,
                                dsa.tokens.ptr(),
                                dsa.counts.ptr(),
                                st.mla_ol.ptr(),
                                st.pos,
                                st.max_ctx,
                                DSA_TOKEN_STRIDE,
                                rows,
                                self.cfg.mla_heads,
                                self.cfg.kv_lora,
                                scale,
                                tree_trunk_len,
                                tree_b_start,
                                ctrl_ptr,
                            )?;
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !use_sparse {
                    if let Some(sc_ptr) = kv_sc_ptr {
                        self.glm.mla_attend_dense_q8_ctrl(
                            &self.compute_stream,
                            st.mla_qa.ptr(),
                            kv_ptr,
                            sc_ptr,
                            st.mla_ol.ptr(),
                            st.pos,
                            st.max_ctx,
                            st.max_ctx,
                            rows,
                            self.cfg.mla_heads,
                            self.cfg.kv_lora,
                            scale,
                            tree_trunk_len,
                            tree_b_start,
                            ctrl_ptr,
                        )?;
                    } else {
                        self.glm.mla_attend_dense_ctrl(
                            &self.compute_stream,
                            st.mla_qa.ptr(),
                            kv_ptr,
                            st.mla_ol.ptr(),
                            st.pos,
                            st.max_ctx,
                            st.max_ctx,
                            rows,
                            self.cfg.mla_heads,
                            self.cfg.kv_lora,
                            scale,
                            tree_trunk_len,
                            tree_b_start,
                            ctrl_ptr,
                        )?;
                    }
                }
                self.glm.mla_expand_v(
                    &self.compute_stream,
                    st.mla_ol.ptr(),
                    w.wv.ptr(),
                    st.mla_vn.ptr(),
                    rows,
                    self.cfg.mla_heads,
                    self.cfg.dv,
                    self.cfg.kv_lora,
                )?;
                w.o_proj.apply(
                    &self.lin,
                    &self.compute_stream,
                    st.mla_vn.ptr(),
                    self.cfg.mla_heads * self.cfg.dv,
                    st.branch.ptr(),
                    d,
                    rows,
                    true,
                )?;
            }
        }

        self.glm.hc_post(
            &self.compute_stream,
            st.x.ptr(),
            st.branch.ptr(),
            st.post.ptr(),
            st.comb.ptr(),
            rows,
            d,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dense_ffn_sublayer(
        &self,
        st: &Glm53State,
        l: usize,
        m: &DenseMlpWeights,
        rows: usize,
        capture_taps: bool,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden;
        let layer = &self.layers[l];
        self.glm.hc_pre(
            &self.compute_stream,
            st.x.ptr(),
            layer.ffn_hc.fn_w.ptr(),
            st.hc_part.ptr(),
            layer.ffn_hc.base.ptr(),
            layer.ffn_hc.scale.ptr(),
            layer.post_norm.ptr(),
            st.normed.ptr(),
            st.post.ptr(),
            st.comb.ptr(),
            rows,
            d,
            self.cfg.rms_eps,
            self.cfg.hc_eps,
            self.cfg.hc_sinkhorn_iters,
        )?;
        m.gate.apply(
            &self.lin,
            &self.compute_stream,
            st.normed.ptr(),
            d,
            st.mlp_g.ptr(),
            self.cfg.dense_inter,
            rows,
            false,
        )?;
        m.up.apply(
            &self.lin,
            &self.compute_stream,
            st.normed.ptr(),
            d,
            st.mlp_u.ptr(),
            self.cfg.dense_inter,
            rows,
            false,
        )?;
        self.lin.swiglu_bf16(
            &self.compute_stream,
            st.mlp_g.ptr(),
            st.mlp_u.ptr(),
            st.mlp_act.ptr(),
            rows,
            self.cfg.dense_inter,
            self.cfg.swiglu_limit,
        )?;
        m.down.apply(
            &self.lin,
            &self.compute_stream,
            st.mlp_act.ptr(),
            self.cfg.dense_inter,
            st.branch.ptr(),
            d,
            rows,
            true,
        )?;
        self.glm.hc_post(
            &self.compute_stream,
            st.x.ptr(),
            st.branch.ptr(),
            st.post.ptr(),
            st.comb.ptr(),
            rows,
            d,
        )?;
        if capture_taps {
            if let Some(slot) = tap_slot_for_layer(l) {
                self.glm.tap_stream_mean(
                    &self.compute_stream,
                    st.x.ptr(),
                    st.taps_buf.ptr(),
                    rows,
                    d,
                    slot,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_zero_sync_moe_sublayer(
        &self,
        st: &Glm53State,
        l: usize,
        m: &MoeLayerWeights,
        rows: usize,
        opts: ForwardOpts,
        is_decode_step: bool,
        is_draft_resident: bool,
        capture_taps: bool,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden;
        let slots = self.cfg.top_k + 1;
        let vram_slots = self.pool.vram_slots();
        let layer = &self.layers[l];
        self.glm.hc_pre(
            &self.compute_stream,
            st.x.ptr(),
            layer.ffn_hc.fn_w.ptr(),
            st.hc_part.ptr(),
            layer.ffn_hc.base.ptr(),
            layer.ffn_hc.scale.ptr(),
            layer.post_norm.ptr(),
            st.normed.ptr(),
            st.post.ptr(),
            st.comb.ptr(),
            rows,
            d,
            self.cfg.rms_eps,
            self.cfg.hc_eps,
            self.cfg.hc_sinkhorn_iters,
        )?;

        let moe_idx = m.moe_idx;
        let e_cnt = self.cfg.num_experts;
        let base_key = moe_idx * e_cnt;
        let layer_map_ptr = self.pool.dev_map_ptr() + (base_key * 4) as u64;
        let off = moe_idx * rows * slots * 4;
        let picks_out_ptr = st.d_all_picks.at(off);
        let wts_out_ptr = st.d_all_wts.at(off);

        self.lin.linear_bf16(
            &self.compute_stream,
            st.normed.ptr(),
            d,
            m.router.ptr(),
            st.router_logits.ptr(),
            e_cnt,
            rows,
            e_cnt,
            d,
            true,
        )?;
        let dyn_mass = if is_decode_step { opts.dyn_topk_mass } else { 0.0 };
        let (rbias, rstrict) = if is_decode_step && !is_draft_resident && opts.residency_bias > 0.0 {
            (opts.residency_bias, opts.residency_strict_k as i32)
        } else {
            (0.0, self.cfg.top_k as i32)
        };
        self.router_remap.sigmoid_topk_residency(
            &self.compute_stream,
            st.router_logits.ptr(),
            m.bias.ptr(),
            picks_out_ptr,
            wts_out_ptr,
            rows as i32,
            e_cnt as i32,
            self.cfg.top_k as i32,
            self.cfg.routed_scale,
            dyn_mass,
            opts.dyn_topk_min_k as i32,
            e_cnt as i32,
            if rbias > 0.0 { layer_map_ptr } else { 0 },
            rbias,
            rstrict,
        )?;
        m.shared_gu.apply(
            &self.lin,
            &self.compute_stream,
            st.normed.ptr(),
            d,
            st.mlp_g.ptr(),
            2 * self.cfg.shared_inter,
            rows,
            false,
        )?;
        self.lin.swiglu_split_bf16(
            &self.compute_stream,
            st.mlp_g.ptr(),
            st.mlp_act.ptr(),
            rows,
            self.cfg.shared_inter,
            self.cfg.swiglu_limit,
        )?;
        m.shared_down.apply(
            &self.lin,
            &self.compute_stream,
            st.mlp_act.ptr(),
            self.cfg.shared_inter,
            st.sh_out.ptr(),
            d,
            rows,
            true,
        )?;
        self.lin.put_shared_slot_f32(
            &self.compute_stream,
            st.sh_out.ptr(),
            st.exl3_sc.slot_y.ptr(),
            rows,
            d,
            slots,
        )?;
        self.router_remap.remap_resident_renorm(
            &self.compute_stream,
            picks_out_ptr,
            wts_out_ptr,
            st.d_mapped.ptr(),
            st.d_wts_renorm.ptr(),
            layer_map_ptr,
            rows as i32,
            self.cfg.top_k as i32,
            e_cnt as i32,
            e_cnt as i32,
            vram_slots as i32,
            self.cfg.routed_scale,
        )?;
        let view = Exl3ExpertsView {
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
            experts: vram_slots,
            dims: d,
            inter: self.cfg.moe_inter,
            swiglu_limit: self.cfg.swiglu_limit,
            up_limit: 0.0,
            act_mode: 0,
            codebook: Codebook::Mcg,
        };
        self.exl3.run_moe(
            &self.compute_stream,
            &view,
            &st.exl3_sc,
            st.normed.ptr(),
            d,
            InputDType::Bf16,
            st.d_mapped.ptr(),
            st.d_wts_renorm.ptr(),
            st.branch.ptr(),
            rows,
            slots,
            true,
        )?;
        self.glm.hc_post(
            &self.compute_stream,
            st.x.ptr(),
            st.branch.ptr(),
            st.post.ptr(),
            st.comb.ptr(),
            rows,
            d,
        )?;
        if capture_taps {
            if let Some(slot) = tap_slot_for_layer(l) {
                self.glm.tap_stream_mean(
                    &self.compute_stream,
                    st.x.ptr(),
                    st.taps_buf.ptr(),
                    rows,
                    d,
                    slot,
                )?;
            }
        }
        Ok(())
    }

    fn launch_final_head_gpu(
        &self,
        st: &Glm53State,
        rows: usize,
        mode: ChunkMode,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden;
        let s = self.cfg.hc_mult;
        let is_verify = mode == ChunkMode::Verify;
        let is_draft_resident = mode == ChunkMode::DraftResident;
        if is_verify || is_draft_resident {
            self.glm.stream_mean_bf16(
                &self.compute_stream,
                st.x.ptr(),
                st.final_hidden.ptr(),
                rows,
                d,
                s,
            )?;
            self.glm.rmsnorm_bf16(
                &self.compute_stream,
                st.final_hidden.ptr(),
                d,
                self.final_norm.ptr(),
                st.final_normed.ptr(),
                d,
                rows,
                d,
                self.cfg.rms_eps,
            )?;
            self.lm_head.apply(
                &self.lin,
                &self.compute_stream,
                st.final_normed.ptr(),
                d,
                st.d_logits.ptr(),
                self.cfg.vocab,
                rows,
                true,
            )?;
            if is_draft_resident {
                self.glm.argmax_prob_f32(
                    &self.compute_stream,
                    st.d_logits.ptr(),
                    st.d_argmax_ids.ptr(),
                    st.d_argmax_vals.ptr(),
                    rows,
                    self.cfg.vocab,
                )?;
            } else {
                self.glm.argmax_f32(
                    &self.compute_stream,
                    st.d_logits.ptr(),
                    st.d_argmax_ids.ptr(),
                    st.d_argmax_vals.ptr(),
                    rows,
                    self.cfg.vocab,
                )?;
            }
        } else {
            let last_x = st.x.at((rows - 1) * s * d * 2);
            self.glm.stream_mean_bf16(
                &self.compute_stream,
                last_x,
                st.final_hidden.ptr(),
                1,
                d,
                s,
            )?;
            self.glm.rmsnorm_bf16(
                &self.compute_stream,
                st.final_hidden.ptr(),
                d,
                self.final_norm.ptr(),
                st.final_normed.ptr(),
                d,
                1,
                d,
                self.cfg.rms_eps,
            )?;
            self.lm_head.apply(
                &self.lin,
                &self.compute_stream,
                st.final_normed.ptr(),
                d,
                st.d_logits.ptr(),
                self.cfg.vocab,
                1,
                true,
            )?;
            if mode == ChunkMode::DecodeSerialGreedy {
                self.glm.argmax_f32(
                    &self.compute_stream,
                    st.d_logits.ptr(),
                    st.d_argmax_ids.ptr(),
                    st.d_argmax_vals.ptr(),
                    1,
                    self.cfg.vocab,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_tree(
        &mut self,
        st: &mut Glm53State,
        tokens: &[i32],
        opts: ForwardOpts,
        mode: ChunkMode,
        capture_taps: bool,
        compute_logits: bool,
        tree: Option<(usize, usize)>,
        row_cum_probs: Option<&[f32]>,
    ) -> Result<usize, Box<dyn Error>> {
        self.forward_chunk_inner(st, tokens, opts, mode, capture_taps, compute_logits, tree, row_cum_probs, &mut None)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_inner(
        &mut self,
        st: &mut Glm53State,
        tokens: &[i32],
        opts: ForwardOpts,
        mode: ChunkMode,
        capture_taps: bool,
        compute_logits: bool,
        tree: Option<(usize, usize)>,
        row_cum_probs: Option<&[f32]>,
        moe: &mut Option<Box<MoeRowProbe>>,
    ) -> Result<usize, Box<dyn Error>> {
        // Any new forward pass supersedes an uncommitted prior verify record.
        st.pending_verify = None;
        let (tree_trunk_len, tree_b_start) = tree.unwrap_or((0, 0));
        let orig_rows = tokens.len();
        let mut rows = orig_rows;
        let d = self.cfg.hidden;
        let s = self.cfg.hc_mult;
        let row_bytes = d * 2;
        let is_decode_step = mode != ChunkMode::Prefill;
        let is_verify = mode == ChunkMode::Verify;
        let is_draft_resident = mode == ChunkMode::DraftResident;
        if is_decode_step && !is_draft_resident && !opts.is_exact_routing(self.cfg.top_k) {
            st.live_is_exact = false;
        }
        let is_warp_zero_sync = is_decode_step
            && !is_draft_resident
            && opts.zero_stall_mass > 0.0
            && st.warp_heal_steps == 0
            && rows <= st.max_verify;
        let use_zero_sync_moe = is_draft_resident || is_warp_zero_sync;
        if use_zero_sync_moe {
            self.pool.flush_dev_map_if_dirty(&self.compute_stream)?;
        }
        let do_prof = is_decode_step && std::env::var_os("M3TIS_DECODE_PROFILE").is_some();
        if do_prof {
            self.decode_prof.calls += 1;
            self.decode_prof.total_rows += rows as u64;
        }

        let first_moe_layer = self
            .layers
            .iter()
            .position(|l| matches!(l.ffn, FfnWeights::Moe(_)))
            .unwrap_or(self.layers.len());
        let has_prefix_mla = self.layers[..first_moe_layer]
            .iter()
            .any(|l| matches!(l.mixer, MixerWeights::Mla { .. }));
        let can_graph_prefix = st.graphs_enabled
            && is_decode_step
            && !do_prof
            && rows <= st.max_verify
            && first_moe_layer > 0;
        let can_graph_warp_tail = st.graphs_enabled
            && use_zero_sync_moe
            && !do_prof
            && rows <= st.max_verify;
        let use_sparse_mode = st.dsa.is_some() && st.pos + rows > DSA_WIDTH;
        let graph_np_stride = if use_sparse_mode {
            let pk_cap = st.dsa.as_ref().unwrap().pk_cap;
            let np_vis = ((st.pos + rows) / DSA_KPOOL)
                .min(pk_cap)
                .max(DSA_TOPK_POOLS + 1);
            np_vis.next_multiple_of(256).min(pk_cap)
        } else {
            0
        };

        // 1. Copy token embeddings from Pinned Host RAM -> GPU (8 KiB/token!) + device step-control buffer
        st.step_ctrl_fence.wait_idle(&st.step_ctrl_ev)?;
        {
            let emb_src = self.embed_host.as_slice();
            let emb_dst = st.h_embed_rows.as_mut_slice();
            for (r, &tok) in tokens.iter().enumerate() {
                if tok < 0 || (tok as usize) >= self.cfg.vocab {
                    return Err(format!("token id {tok} out of range 0..{}", self.cfg.vocab).into());
                }
                let src_off = (tok as usize) * row_bytes;
                let dst_off = r * row_bytes;
                emb_dst[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&emb_src[src_off..src_off + row_bytes]);
            }
            unsafe {
                self.compute_stream.htod_async(
                    st.d_embed_rows.ptr(),
                    st.h_embed_rows.as_ptr(),
                    rows * row_bytes,
                )?;
            }
            let ctrl_res = if can_graph_prefix || can_graph_warp_tail {
                let ctrl_h = st.h_step_ctrl.as_i32_mut();
                ctrl_h[0] = st.pos as i32;
                ctrl_h[1] = tree_trunk_len as i32;
                ctrl_h[2] = tree_b_start as i32;
                ctrl_h[3] = 0;
                unsafe {
                    self.compute_stream.htod_async(
                        st.d_step_ctrl.ptr(),
                        st.h_step_ctrl.as_ptr(),
                        16,
                    )
                }
            } else {
                Ok(())
            };
            st.step_ctrl_fence.record_after_enqueue(
                &self.compute_stream,
                &st.step_ctrl_ev,
                ctrl_res,
            )?;
        }

        let slots = self.cfg.top_k + 1;
        let vram_slots = self.pool.vram_slots();
        if can_graph_prefix || can_graph_warp_tail {
            let cur_sig = GlmModelGraphSig {
                final_norm_ptr: self.final_norm.ptr(),
                first_moe_layer,
                num_layers: self.cfg.num_layers,
                hidden: self.cfg.hidden,
                vocab: self.cfg.vocab,
                hc_mult: self.cfg.hc_mult,
                hc_eps_bits: self.cfg.hc_eps.to_bits(),
                hc_sinkhorn_iters: self.cfg.hc_sinkhorn_iters,
                rms_eps_bits: self.cfg.rms_eps.to_bits(),
                kda_heads: self.cfg.kda_heads,
                kda_dim: self.cfg.kda_dim,
                kda_lower_bits: self.cfg.kda_lower.to_bits(),
                mla_heads: self.cfg.mla_heads,
                q_lora: self.cfg.q_lora,
                kv_lora: self.cfg.kv_lora,
                qk_nope: self.cfg.qk_nope,
                dv: self.cfg.dv,
                dense_inter: self.cfg.dense_inter,
                moe_inter: self.cfg.moe_inter,
                shared_inter: self.cfg.shared_inter,
                num_experts: self.cfg.num_experts,
                top_k: self.cfg.top_k,
                routed_scale_bits: self.cfg.routed_scale.to_bits(),
                swiglu_limit_bits: self.cfg.swiglu_limit.to_bits(),
                vram_slots,
                dev_map_ptr: self.pool.dev_map_ptr(),
                k2_ptrs: [
                    self.pool.vram_k2_ptr(0),
                    self.pool.vram_k2_ptr(1),
                    self.pool.vram_k2_ptr(2),
                ],
                scale_ptrs: [
                    self.scales.vram_ptr(0),
                    self.scales.vram_ptr(1),
                    self.scales.vram_ptr(2),
                    self.scales.vram_ptr(3),
                    self.scales.vram_ptr(4),
                    self.scales.vram_ptr(5),
                ],
                exl3_tbl_ptrs: [
                    self.exl3_ptr_tables[0].ptr(),
                    self.exl3_ptr_tables[1].ptr(),
                    self.exl3_ptr_tables[2].ptr(),
                ],
                max_ctx: st.max_ctx,
                max_verify: st.max_verify,
                max_rows: st.max_rows,
            };
            if st.graph_model_sig != Some(cur_sig) {
                if !st.dense_prefix_graphs.is_empty() || !st.warp_moe_graphs.is_empty() {
                    self.compute_stream.synchronize()?;
                    st.step_ctrl_fence = StagingFence::Idle;
                    st.dense_prefix_graphs.clear();
                    st.warp_moe_graphs.clear();
                }
                st.graph_model_sig = Some(cur_sig);
            }
        }

        // 2a. Graph A: Embed broadcast + Dense prefix layers (0..first_moe_layer)
        let start_layer = if can_graph_prefix {
            let pkey = GlmDensePrefixKey {
                rows,
                kda_cur: st.kda_cur,
                is_verify,
                capture_taps,
                has_prefix_mla,
                kv_int8: st.kv_int8,
                has_dsa: st.dsa.is_some(),
                use_sparse: has_prefix_mla && use_sparse_mode,
                np_stride: if has_prefix_mla { graph_np_stride } else { 0 },
            };
            if !st.dense_prefix_graphs.contains_key(&pkey) {
                if st.dense_prefix_graphs.len() >= 64 {
                    self.compute_stream.synchronize()?;
                    st.step_ctrl_fence = StagingFence::Idle;
                    st.dense_prefix_graphs.clear();
                }
                let ctrl_ptr = st.d_step_ctrl.ptr();
                self.compute_stream.begin_capture()?;
                let cap_res: Result<(), Box<dyn Error>> = (|| {
                    self.glm.embed_broadcast_bf16(
                        &self.compute_stream,
                        st.d_embed_rows.ptr(),
                        st.x.ptr(),
                        rows,
                        d,
                        s,
                    )?;
                    for l in 0..first_moe_layer {
                        self.launch_layer_attn(
                            st,
                            l,
                            rows,
                            is_verify,
                            tree_trunk_len,
                            tree_b_start,
                            use_sparse_mode,
                            graph_np_stride,
                            ctrl_ptr,
                        )?;
                        if let FfnWeights::Dense(m) = &self.layers[l].ffn {
                            self.launch_dense_ffn_sublayer(st, l, m, rows, capture_taps)?;
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = cap_res {
                    self.compute_stream.abort_capture();
                    return Err(e);
                }
                let exec = self.compute_stream.end_capture_instantiate()?;
                st.dense_prefix_graphs.insert(pkey, exec);
            }
            st.dense_prefix_graphs[&pkey].launch(&self.compute_stream)?;
            first_moe_layer
        } else {
            self.glm.embed_broadcast_bf16(
                &self.compute_stream,
                st.d_embed_rows.ptr(),
                st.x.ptr(),
                rows,
                d,
                s,
            )?;
            0
        };

        let mut probe = self.start_probe(compute_logits && mode == ChunkMode::Prefill);
        let last_x = st.x.at((rows - 1) * s * d * 2);
        if let Some(p) = &mut probe {
            p.state(self.probe_hidden(st, last_x)?);
        }

        // 2b. Graph B (WarpZeroSync / DraftResident) OR eager loop for remaining layers
        let mut head_launched = false;
        if can_graph_warp_tail && start_layer == first_moe_layer {
            if is_warp_zero_sync && first_moe_layer < self.layers.len() {
                // Fence any background RAM->VRAM promotion right before Layer 3 (hidden by DFlash2 + Dense Layers 0..2!)
                self.pool.wait_bg_promote(&self.compute_stream)?;
            }
            let (rb_bits, rstrict) = if !is_draft_resident && opts.residency_bias > 0.0 {
                (opts.residency_bias.to_bits(), opts.residency_strict_k)
            } else {
                (0u32, self.cfg.top_k)
            };
            let wkey = GlmWarpMoeKey {
                rows,
                kda_cur: st.kda_cur,
                mode,
                capture_taps,
                compute_logits,
                kv_int8: st.kv_int8,
                has_dsa: st.dsa.is_some(),
                use_sparse: use_sparse_mode,
                np_stride: graph_np_stride,
                dyn_topk_mass_bits: opts.dyn_topk_mass.to_bits(),
                dyn_topk_min_k: opts.dyn_topk_min_k,
                residency_bias_bits: rb_bits,
                residency_strict_k: rstrict,
            };
            if !st.warp_moe_graphs.contains_key(&wkey) {
                if st.warp_moe_graphs.len() >= 32 {
                    self.compute_stream.synchronize()?;
                    st.step_ctrl_fence = StagingFence::Idle;
                    st.warp_moe_graphs.clear();
                }
                let ctrl_ptr = st.d_step_ctrl.ptr();
                self.compute_stream.begin_capture()?;
                let cap_res: Result<(), Box<dyn Error>> = (|| {
                    for l in first_moe_layer..self.layers.len() {
                        self.launch_layer_attn(
                            st,
                            l,
                            rows,
                            is_verify,
                            tree_trunk_len,
                            tree_b_start,
                            use_sparse_mode,
                            graph_np_stride,
                            ctrl_ptr,
                        )?;
                        match &self.layers[l].ffn {
                            FfnWeights::Dense(m) => {
                                self.launch_dense_ffn_sublayer(st, l, m, rows, capture_taps)?;
                            }
                            FfnWeights::Moe(m) => {
                                self.launch_zero_sync_moe_sublayer(
                                    st,
                                    l,
                                    m,
                                    rows,
                                    opts,
                                    is_decode_step,
                                    is_draft_resident,
                                    capture_taps,
                                )?;
                            }
                        }
                    }
                    if compute_logits {
                        self.launch_final_head_gpu(st, rows, mode)?;
                    }
                    Ok(())
                })();
                if let Err(e) = cap_res {
                    self.compute_stream.abort_capture();
                    return Err(e);
                }
                let exec = self.compute_stream.end_capture_instantiate()?;
                st.warp_moe_graphs.insert(wkey, exec);
            }
            st.warp_moe_graphs[&wkey].launch(&self.compute_stream)?;
            head_launched = compute_logits;
        } else {
            // Eager path (Prefill, Split-Wave / exact demand, M3TIS_DECODE_PROFILE, or M3TIS_NO_GRAPH)
            for l in start_layer..self.layers.len() {
                // --- A. Attention / Mixer Sublayer ---
                let tp_attn = if do_prof { self.compute_stream.synchronize()?; Some(Instant::now()) } else { None };
                let eager_sparse = st.dsa.is_some() && st.pos + rows > DSA_WIDTH;
                self.launch_layer_attn(
                    st,
                    l,
                    rows,
                    is_verify,
                    tree_trunk_len,
                    tree_b_start,
                    eager_sparse,
                    0,
                    0,
                )?;
                if let Some(t) = tp_attn {
                    self.compute_stream.synchronize()?;
                    self.decode_prof.attn_secs += t.elapsed().as_secs_f64();
                }

                if let Some(p) = &mut probe {
                    p.mixer(self.probe_hidden(st, last_x)?);
                }
                // --- B. FFN / MoE Sublayer ---
                let tp_ffn = if do_prof { Some(Instant::now()) } else { None };
                {
                    let layer = &self.layers[l];
                    self.glm.hc_pre(
                        &self.compute_stream,
                        st.x.ptr(),
                        layer.ffn_hc.fn_w.ptr(),
                        st.hc_part.ptr(),
                        layer.ffn_hc.base.ptr(),
                        layer.ffn_hc.scale.ptr(),
                        layer.post_norm.ptr(),
                        st.normed.ptr(),
                        st.post.ptr(),
                        st.comb.ptr(),
                        rows,
                        d,
                        self.cfg.rms_eps,
                        self.cfg.hc_eps,
                        self.cfg.hc_sinkhorn_iters,
                    )?;

                    match &layer.ffn {
                        FfnWeights::Dense(m) => {
                            m.gate.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.normed.ptr(),
                                d,
                                st.mlp_g.ptr(),
                                self.cfg.dense_inter,
                                rows,
                                false,
                            )?;
                            m.up.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.normed.ptr(),
                                d,
                                st.mlp_u.ptr(),
                                self.cfg.dense_inter,
                                rows,
                                false,
                            )?;
                            self.lin.swiglu_bf16(
                                &self.compute_stream,
                                st.mlp_g.ptr(),
                                st.mlp_u.ptr(),
                                st.mlp_act.ptr(),
                                rows,
                                self.cfg.dense_inter,
                                self.cfg.swiglu_limit,
                            )?;
                            m.down.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.mlp_act.ptr(),
                                self.cfg.dense_inter,
                                st.branch.ptr(),
                                d,
                                rows,
                                true,
                            )?;
                            if let Some(t) = tp_ffn {
                                self.compute_stream.synchronize()?;
                                self.decode_prof.dense_ffn_secs += t.elapsed().as_secs_f64();
                            }
                        }
                        FfnWeights::Moe(m) => {
                        let moe_idx = m.moe_idx;
                        if is_warp_zero_sync && moe_idx == 0 {
                            // Fence any background RAM->VRAM promotion right before Layer 3 (already hidden by DFlash2 + Dense Layers 0..2!)
                            self.pool.wait_bg_promote(&self.compute_stream)?;
                        }
                        let e_cnt = self.cfg.num_experts;
                        let base_key = moe_idx * e_cnt;
                        let layer_map_ptr = self.pool.dev_map_ptr() + (base_key * 4) as u64;
                        let (picks_out_ptr, wts_out_ptr) = if use_zero_sync_moe {
                            let off = moe_idx * rows * slots * 4;
                            (st.d_all_picks.at(off), st.d_all_wts.at(off))
                        } else {
                            (st.d_picks.ptr(), st.d_wts.ptr())
                        };
                        // 1. Current layer router + fused GPU sigmoid/topK/DynTopK (+ optional residency tiebreak!)
                        self.lin.linear_bf16(
                            &self.compute_stream,
                            st.normed.ptr(),
                            d,
                            m.router.ptr(),
                            st.router_logits.ptr(),
                            e_cnt,
                            rows,
                            e_cnt,
                            d,
                            true,
                        )?;
                        if let Some(p) = &mut probe {
                            p.router(&self.compute_stream, st.router_logits.at((rows - 1) * e_cnt * 4))?;
                        }
                        let dyn_mass = if is_decode_step { opts.dyn_topk_mass } else { 0.0 };
                        let (rbias, rstrict) = if is_decode_step && !is_draft_resident && opts.residency_bias > 0.0 {
                            (opts.residency_bias, opts.residency_strict_k as i32)
                        } else {
                            (0.0, self.cfg.top_k as i32)
                        };
                        self.router_remap.sigmoid_topk_residency(
                            &self.compute_stream,
                            st.router_logits.ptr(),
                            m.bias.ptr(),
                            picks_out_ptr,
                            wts_out_ptr,
                            rows as i32,
                            e_cnt as i32,
                            self.cfg.top_k as i32,
                            self.cfg.routed_scale,
                            dyn_mass,
                            opts.dyn_topk_min_k as i32,
                            e_cnt as i32,
                            if rbias > 0.0 { layer_map_ptr } else { 0 },
                            rbias,
                            rstrict,
                        )?;

                        if use_zero_sync_moe {
                            // ZERO-SYNC, ZERO-STALL GPU-ONLY PATH (DraftResident OR Self-Healing WarpZeroSync)!
                            m.shared_gu.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.normed.ptr(),
                                d,
                                st.mlp_g.ptr(),
                                2 * self.cfg.shared_inter,
                                rows,
                                false,
                            )?;
                            self.lin.swiglu_split_bf16(
                                &self.compute_stream,
                                st.mlp_g.ptr(),
                                st.mlp_act.ptr(),
                                rows,
                                self.cfg.shared_inter,
                                self.cfg.swiglu_limit,
                            )?;
                            m.shared_down.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.mlp_act.ptr(),
                                self.cfg.shared_inter,
                                st.sh_out.ptr(),
                                d,
                                rows,
                                true,
                            )?;
                            self.lin.put_shared_slot_f32(
                                &self.compute_stream,
                                st.sh_out.ptr(),
                                st.exl3_sc.slot_y.ptr(),
                                rows,
                                d,
                                slots,
                            )?;
                            self.router_remap.remap_resident_renorm(
                                &self.compute_stream,
                                picks_out_ptr,
                                wts_out_ptr,
                                st.d_mapped.ptr(),
                                st.d_wts_renorm.ptr(),
                                layer_map_ptr,
                                rows as i32,
                                self.cfg.top_k as i32,
                                e_cnt as i32,
                                e_cnt as i32,
                                vram_slots as i32,
                                self.cfg.routed_scale,
                            )?;
                            let view = Exl3ExpertsView {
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
                                experts: vram_slots,
                                dims: d,
                                inter: self.cfg.moe_inter,
                                swiglu_limit: self.cfg.swiglu_limit,
                                up_limit: 0.0,
                                act_mode: 0,
                                codebook: Codebook::Mcg,
                            };
                            self.exl3.run_moe(
                                &self.compute_stream,
                                &view,
                                &st.exl3_sc,
                                st.normed.ptr(),
                                d,
                                InputDType::Bf16,
                                st.d_mapped.ptr(),
                                st.d_wts_renorm.ptr(),
                                st.branch.ptr(),
                                rows,
                                slots,
                                true,
                            )?;
                        } else {
                            let use_cpu_hybrid = is_decode_step
                                && opts.cpu_hybrid_max > 0
                                && rows <= st.max_verify
                                && rows <= MAX_CPU_JOB_ROWS;
                            let use_split_wave = is_decode_step
                                && !use_cpu_hybrid
                                && rows <= st.max_verify;
                            let need_wts_host =
                                (is_decode_step && opts.nvme_mass > 0.0) || use_cpu_hybrid || use_split_wave;
                            unsafe {
                                self.compute_stream.dtoh_async(
                                    st.h_picks.as_mut_ptr(),
                                    st.d_picks.ptr(),
                                    rows * slots * 4,
                                )?;
                                if need_wts_host {
                                    self.compute_stream.dtoh_async(
                                        st.h_wts.as_mut_ptr(),
                                        st.d_wts.ptr(),
                                        rows * slots * 4,
                                    )?;
                                }
                                if use_cpu_hybrid {
                                    self.compute_stream.dtoh_async(
                                        st.h_normed.as_mut_ptr(),
                                        st.normed.ptr(),
                                        rows * d * 2,
                                    )?;
                                }
                            }

                            // 2. Milestone 7 Lever 2 speculative lookahead router (L+1 and optional L+2 on the SAME event sync!):
                            //    Enabled for BOTH `spec_prefetch_p > 0` (exact) AND mandatory Rank-0 lookahead on `warp` (`nvme_strict_k > 0`)!
                            let do_spec = !self.all_experts_in_vram_plus_ram
                                && is_decode_step
                                && opts.lookahead_depth > 0
                                && (opts.spec_prefetch_p > 0 || opts.nvme_strict_k > 0)
                                && l + 1 < self.layers.len()
                                && matches!(self.layers[l + 1].ffn, FfnWeights::Moe(_));
                            let mut do_spec2 = false;
                            if do_spec {
                                if let FfnWeights::Moe(nm) = &self.layers[l + 1].ffn {
                                    let next_map_ptr = self.pool.dev_map_ptr() + (((moe_idx + 1) * e_cnt) * 4) as u64;
                                    self.lin.linear_bf16(
                                        &self.compute_stream,
                                        st.normed.ptr(),
                                        d,
                                        nm.router.ptr(),
                                        st.spec_logits.ptr(),
                                        e_cnt,
                                        rows,
                                        e_cnt,
                                        d,
                                        true,
                                    )?;
                                    self.router_remap.sigmoid_topk_residency(
                                        &self.compute_stream,
                                        st.spec_logits.ptr(),
                                        nm.bias.ptr(),
                                        st.d_spec_picks.ptr(),
                                        st.d_spec_wts.ptr(),
                                        rows as i32,
                                        e_cnt as i32,
                                        self.cfg.top_k as i32,
                                        self.cfg.routed_scale,
                                        dyn_mass,
                                        opts.dyn_topk_min_k as i32,
                                        e_cnt as i32,
                                        if rbias > 0.0 { next_map_ptr } else { 0 },
                                        rbias,
                                        rstrict,
                                    )?;
                                    unsafe {
                                        self.compute_stream.dtoh_async(
                                            st.h_spec_picks.as_mut_ptr(),
                                            st.d_spec_picks.ptr(),
                                            rows * slots * 4,
                                        )?;
                                    }
                                }
                                if opts.lookahead_depth >= 2
                                    && l + 2 < self.layers.len()
                                    && matches!(self.layers[l + 2].ffn, FfnWeights::Moe(_))
                                {
                                    if let FfnWeights::Moe(nm2) = &self.layers[l + 2].ffn {
                                        let next2_map_ptr =
                                            self.pool.dev_map_ptr() + (((moe_idx + 2) * e_cnt) * 4) as u64;
                                        self.lin.linear_bf16(
                                            &self.compute_stream,
                                            st.normed.ptr(),
                                            d,
                                            nm2.router.ptr(),
                                            st.spec_logits.ptr(),
                                            e_cnt,
                                            rows,
                                            e_cnt,
                                            d,
                                            true,
                                        )?;
                                        self.router_remap.sigmoid_topk_residency(
                                            &self.compute_stream,
                                            st.spec_logits.ptr(),
                                            nm2.bias.ptr(),
                                            st.d_spec2_picks.ptr(),
                                            st.d_spec_wts.ptr(),
                                            rows as i32,
                                            e_cnt as i32,
                                            self.cfg.top_k as i32,
                                            self.cfg.routed_scale,
                                            dyn_mass,
                                            opts.dyn_topk_min_k as i32,
                                            e_cnt as i32,
                                            if rbias > 0.0 { next2_map_ptr } else { 0 },
                                            rbias,
                                            rstrict,
                                        )?;
                                        unsafe {
                                            self.compute_stream.dtoh_async(
                                                st.h_spec2_picks.as_mut_ptr(),
                                                st.d_spec2_picks.ptr(),
                                                rows * slots * 4,
                                            )?;
                                        }
                                        do_spec2 = true;
                                    }
                                }
                            }

                            // Record event right after router DtoH, BEFORE shared expert!
                            self.picks_ready.record(&self.compute_stream)?;

                            // 3. OVERLAP fused shared expert on GPU while CPU + NVMe service `demand_with_scales`!
                            m.shared_gu.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.normed.ptr(),
                                d,
                                st.mlp_g.ptr(),
                                2 * self.cfg.shared_inter,
                                rows,
                                false,
                            )?;
                            self.lin.swiglu_split_bf16(
                                &self.compute_stream,
                                st.mlp_g.ptr(),
                                st.mlp_act.ptr(),
                                rows,
                                self.cfg.shared_inter,
                                self.cfg.swiglu_limit,
                            )?;
                            if let Some(p) = moe {
                                p.shared(&self.compute_stream, st.mlp_act.ptr(), moe_idx, 0, rows)?;
                            }
                            m.shared_down.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.mlp_act.ptr(),
                                self.cfg.shared_inter,
                                st.sh_out.ptr(),
                                d,
                                rows,
                                true,
                            )?;
                            self.lin.put_shared_slot_f32(
                                &self.compute_stream,
                                st.sh_out.ptr(),
                                st.exl3_sc.slot_y.ptr(),
                                rows,
                                d,
                                slots,
                            )?;

                            // 4. Wait ONLY for router picks event (GPU keeps executing shared expert!), then demand experts!
                            let tp_sync = if do_prof { Some(Instant::now()) } else { None };
                            self.picks_ready.synchronize()?;
                            if let Some(t) = tp_sync {
                                self.decode_prof.picks_sync_secs += t.elapsed().as_secs_f64();
                            }
                            let tp_dem = if do_prof { Some(Instant::now()) } else { None };
                            st.active_keys.clear();
                            st.strict_keys.clear();
                            let use_nvme_mass = is_decode_step && opts.nvme_mass > 0.0;
                            let use_nvme_budget = use_nvme_mass
                                || (is_decode_step
                                    && opts.nvme_strict_k > 0
                                    && opts.nvme_strict_k < self.cfg.top_k);
                            let hp = &st.h_picks.as_i32_mut()[..rows * slots];
                            let hw = &st.h_wts.as_f32_mut()[..rows * slots];
                            let strict_row_lim = if is_verify && use_nvme_mass && opts.nvme_tail_row > 0 {
                                opts.nvme_tail_row.min(rows)
                            } else {
                                rows
                            };
                            let can_prune = is_verify
                                && tree_b_start == 0
                                && opts.nvme_prune_row > 0
                                && rows > opts.nvme_prune_row;
                            let can_prune_prob = is_verify
                                && tree_b_start == 0
                                && opts.nvme_prune_prob > 0.0
                                && rows > 1
                                && row_cum_probs.is_some();
                            let mut pruned_to = rows;
                            for r in 0..rows {
                                let is_branch_b_row = tree_b_start > 0 && r >= tree_b_start;
                                let row_is_strict = r < strict_row_lim && !is_branch_b_row;
                                let mut row_total_w = 0.0f32;
                                let mut row_covered_w = 0.0f32;
                                let mut row_keys = [0usize; 16];
                                let mut row_keys_n = 0usize;
                                let mut row_strict = [0usize; 16];
                                let mut row_strict_n = 0usize;
                                let mut row_ram: [(usize, f32); 16] = [(0, 0.0); 16];
                                let mut row_ram_n = 0usize;
                                let mut row_cold: [(usize, f32); 16] = [(0, 0.0); 16];
                                let mut row_cold_n = 0usize;
                                let mut row_needs_nvme = false;

                                for k_rank in 0..self.cfg.top_k {
                                    let p = hp[r * slots + k_rank];
                                    if p >= 0 && (p as usize) < e_cnt {
                                        let k = base_key + (p as usize);
                                        if row_keys_n < 16 {
                                            row_keys[row_keys_n] = k;
                                            row_keys_n += 1;
                                        }
                                        let in_vram = self.pool.vram_cache.peek(k).is_some();
                                        let in_ram = !in_vram
                                            && (self.pool.ram_cache.peek(k).is_some()
                                                || self.pool.ram_cache.pending(k).is_some());
                                        if use_nvme_mass {
                                            let w = hw[r * slots + k_rank].max(0.0);
                                            row_total_w += w;
                                            if k_rank < opts.nvme_strict_k {
                                                if do_prof && !in_vram && !in_ram {
                                                    if r == 0 {
                                                        self.decode_prof.row0_cold_rank0 += 1;
                                                    } else {
                                                        self.decode_prof.tail_cold_rank0 += 1;
                                                    }
                                                }
                                                if row_is_strict {
                                                    row_covered_w += w;
                                                    if !in_vram && !in_ram {
                                                        row_needs_nvme = true;
                                                    }
                                                    if row_strict_n < 16 {
                                                        row_strict[row_strict_n] = k;
                                                        row_strict_n += 1;
                                                    }
                                                } else if in_vram {
                                                    row_covered_w += w;
                                                } else if in_ram {
                                                    row_covered_w += w;
                                                    if row_strict_n < 16 {
                                                        row_strict[row_strict_n] = k;
                                                        row_strict_n += 1;
                                                    }
                                                } else if row_cold_n < 16 {
                                                    row_cold[row_cold_n] = (k, w);
                                                    row_cold_n += 1;
                                                    if do_prof {
                                                        self.decode_prof.tail_cold_skipped += 1;
                                                    }
                                                }
                                            } else if in_vram {
                                                row_covered_w += w;
                                            } else if in_ram {
                                                if row_ram_n < 16 {
                                                    row_ram[row_ram_n] = (k, w);
                                                    row_ram_n += 1;
                                                }
                                            } else if row_cold_n < 16 {
                                                row_cold[row_cold_n] = (k, w);
                                                row_cold_n += 1;
                                            }
                                        } else if use_nvme_budget {
                                            if k_rank < opts.nvme_strict_k {
                                                if !in_vram && !in_ram {
                                                    row_needs_nvme = true;
                                                }
                                                if row_strict_n < 16 {
                                                    row_strict[row_strict_n] = k;
                                                    row_strict_n += 1;
                                                }
                                            }
                                        } else if !in_vram && !in_ram {
                                            row_needs_nvme = true;
                                        }
                                    }
                                }
                                if use_nvme_mass && row_total_w > 0.0 {
                                    let target_w = opts.nvme_mass * row_total_w;
                                    if row_covered_w < target_w && row_ram_n > 0 {
                                        let sl = &mut row_ram[..row_ram_n];
                                        sl.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                                        for &(rk, rw) in sl.iter() {
                                            if row_covered_w >= target_w {
                                                break;
                                            }
                                            row_covered_w += rw;
                                            if row_strict_n < 16 {
                                                row_strict[row_strict_n] = rk;
                                                row_strict_n += 1;
                                            }
                                        }
                                    }
                                    if row_covered_w < target_w && row_cold_n > 0 {
                                        let sl = &mut row_cold[..row_cold_n];
                                        sl.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                                        for &(ck, cw) in sl.iter() {
                                            if row_covered_w >= target_w {
                                                break;
                                            }
                                            row_covered_w += cw;
                                            row_needs_nvme = true;
                                            if row_strict_n < 16 {
                                                row_strict[row_strict_n] = ck;
                                                row_strict_n += 1;
                                            }
                                        }
                                    }
                                }
                                // 100% Lossless Mid-Forward Speculative Prefix Pruning (row-cap OR confidence-gated!):
                                // If speculative row `r` would stall NVMe and has low cumulative probability (or >= nvme_prune_row),
                                // truncate the batch to `0..r` right here -> 0 SSD stall, 0 wasted compute in layers l..44, 100% bit-exact!
                                let prob_prune = can_prune_prob
                                    && r >= 1
                                    && row_needs_nvme
                                    && row_cum_probs.map_or(false, |ps| r < ps.len() && ps[r] < opts.nvme_prune_prob);
                                if (can_prune && r >= opts.nvme_prune_row && row_needs_nvme) || prob_prune {
                                    pruned_to = r;
                                    if do_prof {
                                        self.decode_prof.tail_cold_skipped += 1;
                                    }
                                    break;
                                }
                                for &k in &row_keys[..row_keys_n] {
                                    self.pool.expert_hits[k] += 1;
                                    if !st.active_keys.contains(&k) {
                                        st.active_keys.push(k);
                                    }
                                }
                                for &k in &row_strict[..row_strict_n] {
                                    if !st.strict_keys.contains(&k) {
                                        st.strict_keys.push(k);
                                    }
                                }
                            }
                            if pruned_to < rows {
                                rows = pruned_to;
                            }
                            st.gpu_keys.clear();
                            st.cpu_keys.clear();
                            st.cpu_jobs.clear();
                            if use_cpu_hybrid {
                                // Reap any completed speculative prefetches before classifying RAM hits!
                                let _ = self.pool.poll_spec_only();
                                st.skipped_cold.clear();
                                let mut ram_cands: [(usize, u8, u16); 64] = [(0, 0, 0); 64];
                                let mut ram_cands_n = 0usize;
                                let mut n_cold_nvme = 0usize;
                                for &k in &st.active_keys {
                                    let in_vram = self.pool.vram_cache.peek(k).is_some();
                                    let in_ram_ready = !in_vram && self.pool.ram_cache.peek(k).is_some();
                                    let in_ram_pend = !in_vram && !in_ram_ready && self.pool.ram_cache.pending(k).is_some();
                                    let keep = if use_nvme_budget {
                                        st.strict_keys.contains(&k)
                                            || in_vram
                                            || (!use_nvme_mass && (in_ram_ready || in_ram_pend))
                                    } else {
                                        true
                                    };
                                    if !keep {
                                        self.pool.stats.nvme_tail_skipped += 1;
                                        st.skipped_cold.push(k);
                                    } else if in_vram {
                                        st.gpu_keys.push(k);
                                    } else if in_ram_ready {
                                        if ram_cands_n < ram_cands.len() {
                                            let is_3b = (self.pool.catalog.entries[k].components[0].k2 >= 6) as u8;
                                            let hf = self.pool.ram_cache.hist_freq(k);
                                            ram_cands[ram_cands_n] = (k, is_3b, hf);
                                            ram_cands_n += 1;
                                        } else {
                                            st.gpu_keys.push(k);
                                        }
                                    } else {
                                        if !in_ram_pend {
                                            n_cold_nvme += 1;
                                        }
                                        st.gpu_keys.push(k);
                                    }
                                }
                                // Strict-overlap cost-aware hybrid split for PCIe Gen4 (23.5 GB/s) + 6-P-core CPU (~850 us/2b expert):
                                // Only count truly cold (non-pending) NVMe misses, trigger at >=2 cold misses for both decode & verify,
                                // and restrict auto-offload to 2.0bpw experts unless `--cpu-hybrid-always` is set.
                                let need_cold = 2usize;
                                let eligible_n = if opts.cpu_hybrid_always {
                                    ram_cands_n
                                } else {
                                    ram_cands[..ram_cands_n].iter().filter(|&&(_, is_3b, _)| is_3b == 0).count()
                                };
                                let cpu_cap = if eligible_n == 0 {
                                    0
                                } else if opts.cpu_hybrid_always {
                                    opts.cpu_hybrid_max.min(eligible_n)
                                } else if n_cold_nvme >= need_cold {
                                    (n_cold_nvme / need_cold).min(opts.cpu_hybrid_max).min(eligible_n)
                                } else {
                                    0
                                };
                                if cpu_cap > 0 {
                                    // Prefer 2.0bpw (6 MiB) and lowest hist_freq (prevents polluting Tier-1 VRAM!)
                                    ram_cands[..ram_cands_n].sort_unstable_by_key(|&(_, is_3b, hf)| (is_3b, hf));
                                    for i in 0..ram_cands_n {
                                        let k = ram_cands[i].0;
                                        if i < cpu_cap {
                                            st.cpu_keys.push(k);
                                        } else {
                                            st.gpu_keys.push(k);
                                        }
                                    }
                                } else {
                                    for i in 0..ram_cands_n {
                                        st.gpu_keys.push(ram_cands[i].0);
                                    }
                                }

                                if !st.cpu_keys.is_empty() {
                                    // Joint GPU+CPU exact weight renormalization (zero mismatch vs pure GPU!)
                                    let mut row_scale = [1.0f32; MAX_CPU_JOB_ROWS];
                                    let hwg = &mut st.h_wts_gpu.as_f32_mut()[..rows * slots];
                                    for r in 0..rows {
                                        let mut tot_w = 0.0f32;
                                        let mut kept_w = 0.0f32;
                                        for k_rank in 0..self.cfg.top_k {
                                            let p = hp[r * slots + k_rank];
                                            if p >= 0 && (p as usize) < e_cnt {
                                                let k = base_key + (p as usize);
                                                let w = hw[r * slots + k_rank].max(0.0);
                                                tot_w += w;
                                                if st.gpu_keys.contains(&k) || st.cpu_keys.contains(&k) {
                                                    kept_w += w;
                                                }
                                            }
                                        }
                                        let sc = if use_nvme_budget && kept_w > 1e-8 {
                                            tot_w / kept_w
                                        } else {
                                            1.0
                                        };
                                        row_scale[r] = sc;
                                        for k_rank in 0..self.cfg.top_k {
                                            let p = hp[r * slots + k_rank];
                                            let w = if p >= 0 && (p as usize) < e_cnt {
                                                let k = base_key + (p as usize);
                                                if st.gpu_keys.contains(&k) {
                                                    hw[r * slots + k_rank] * sc
                                                } else {
                                                    0.0
                                                }
                                            } else {
                                                0.0
                                            };
                                            hwg[r * slots + k_rank] = w;
                                        }
                                        hwg[r * slots + self.cfg.top_k] = hw[r * slots + self.cfg.top_k];
                                    }

                                    // Build grouped CpuExl3ExpertJob entries and launch ASYNC immediately (<3 us!)
                                    for &ck in &st.cpu_keys {
                                        if let Some((ptrs, k2s)) = self.pool.ram_expert_ptrs(ck) {
                                            let mut job = CpuExl3ExpertJob {
                                                gate_t: ptrs[0],
                                                up_t: ptrs[1],
                                                down_t: ptrs[2],
                                                suh_g: self.scales.ram_scale_ptr(0, ck),
                                                suh_u: self.scales.ram_scale_ptr(1, ck),
                                                svh_g: self.scales.ram_scale_ptr(2, ck),
                                                svh_u: self.scales.ram_scale_ptr(3, ck),
                                                suh_d: self.scales.ram_scale_ptr(4, ck),
                                                svh_d: self.scales.ram_scale_ptr(5, ck),
                                                k2_g: k2s[0],
                                                k2_u: k2s[1],
                                                k2_d: k2s[2],
                                                num_rows: 0,
                                                row_idx: [0; MAX_CPU_JOB_ROWS],
                                                row_wt: [0.0; MAX_CPU_JOB_ROWS],
                                            };
                                            for r in 0..rows {
                                                let mut w_sum = 0.0f32;
                                                for k_rank in 0..self.cfg.top_k {
                                                    let p = hp[r * slots + k_rank];
                                                    if p >= 0 && (p as usize) < e_cnt && base_key + (p as usize) == ck {
                                                        w_sum += hw[r * slots + k_rank] * row_scale[r];
                                                    }
                                                }
                                                if w_sum != 0.0 {
                                                    let idx = job.num_rows as usize;
                                                    job.row_idx[idx] = r as i32;
                                                    job.row_wt[idx] = w_sum;
                                                    job.num_rows += 1;
                                                }
                                            }
                                            if job.num_rows > 0 {
                                                st.cpu_jobs.push(job);
                                            }
                                        }
                                    }
                                    if !st.cpu_jobs.is_empty() {
                                        let x_u16 = unsafe {
                                            std::slice::from_raw_parts(st.h_normed.as_ptr() as *const u16, rows * d)
                                        };
                                        let out_f32 = &mut st.h_cpu_out.as_f32_mut()[..rows * d];
                                        unsafe {
                                            self.cpu_exl3.submit_async(
                                                x_u16,
                                                rows,
                                                d,
                                                self.cfg.moe_inter,
                                                self.cfg.swiglu_limit,
                                                &st.cpu_jobs,
                                                out_f32,
                                            );
                                        }
                                    }
                                }
                            }
                            let view = Exl3ExpertsView {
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
                                experts: vram_slots,
                                dims: d,
                                inter: self.cfg.moe_inter,
                                swiglu_limit: self.cfg.swiglu_limit,
                                up_limit: 0.0,
                                act_mode: 0,
                                codebook: Codebook::Mcg,
                            };

                            let use_exclusive_zero_nvme = self.all_experts_in_vram_plus_ram
                                && use_split_wave
                                && self.reap_profile.is_none()
                                && self.pool.can_demand(&st.active_keys);

                            if use_exclusive_zero_nvme {
                                // Fast Path B: Exclusive Zero-NVMe Split-Wave + Zero-Eviction Stage-Stream!
                                // 100% of live hot & cold experts reside exclusively in `VRAM ∪ RAM` (`NVMe = 0` forever!).
                                // - Wave 1 computes VRAM-resident hits + shared expert immediately.
                                // - Wave 2 promotes genuinely hotter RAM misses via exclusive `DtoH(victim) + HtoD(key)` swap.
                                // - Wave 3 streams remaining RAM misses straight through double-buffered `pf_stage_vram`
                                //   with zero VRAM eviction and zero disk I/O.
                                let (vram_hits, ram_misses) = self.pool.prepare_exclusive_demand_counted(
                                    &self.compute_stream,
                                    &st.active_keys,
                                    &mut self.scales,
                                    false,
                                )?;
                                let mut has_accum = false;
                                let skip_v = vram_slots as i32;
                                if !vram_hits.is_empty() {
                                    {
                                        let w1_p = &mut st.h_w1_mapped.as_i32_mut()[..rows * slots];
                                        let w1_w = &mut st.h_wts_gpu.as_f32_mut()[..rows * slots];
                                        for r in 0..rows {
                                            for k_rank in 0..self.cfg.top_k {
                                                let idx_s = r * slots + k_rank;
                                                let p = hp[idx_s];
                                                let w = hw[idx_s];
                                                if p >= 0 && (p as usize) < e_cnt && w != 0.0 {
                                                    let k = base_key + (p as usize);
                                                    if let Some(vslot) = self.pool.vram_cache.peek(k) {
                                                        w1_p[idx_s] = vslot as i32;
                                                        w1_w[idx_s] = w;
                                                        continue;
                                                    }
                                                }
                                                w1_p[idx_s] = skip_v;
                                                w1_w[idx_s] = 0.0;
                                            }
                                            let sh_idx = r * slots + self.cfg.top_k;
                                            w1_p[sh_idx] = skip_v;
                                            w1_w[sh_idx] = hw[sh_idx];
                                        }
                                    }
                                    unsafe {
                                        self.compute_stream.htod_async(
                                            st.d_mapped.ptr(),
                                            st.h_w1_mapped.as_ptr(),
                                            rows * slots * 4,
                                        )?;
                                        self.compute_stream.htod_async(
                                            st.d_wts_renorm.ptr(),
                                            st.h_wts_gpu.as_ptr(),
                                            rows * slots * 4,
                                        )?;
                                    }
                                    self.exl3.run_moe_ext(
                                        &self.compute_stream,
                                        &view,
                                        &st.exl3_sc,
                                        st.normed.ptr(),
                                        d,
                                        InputDType::Bf16,
                                        st.d_mapped.ptr(),
                                        st.d_wts_renorm.ptr(),
                                        st.branch.ptr(),
                                        rows,
                                        slots,
                                        true,
                                        vram_hits.len(),
                                        false,
                                    )?;
                                    has_accum = true;
                                }

                                let (promoted, stream_keys) = match self.pool.finish_exclusive_promote(
                                    &self.compute_stream,
                                    &ram_misses,
                                    12,
                                    1,
                                    &mut self.scales,
                                ) {
                                    Ok(res) => res,
                                    Err(e) => {
                                        self.all_experts_in_vram_plus_ram = false;
                                        return Err(e);
                                    }
                                };
                                if let Some(t) = tp_dem {
                                    self.decode_prof.demand_secs += t.elapsed().as_secs_f64();
                                }
                                let tp_exl3 = if do_prof { Some(Instant::now()) } else { None };
                                if !promoted.is_empty() {
                                    let include_shared = !has_accum;
                                    {
                                        let w2_p = &mut st.h_w2_mapped.as_i32_mut()[..rows * slots];
                                        let w2_w = &mut st.h_w2_wts.as_f32_mut()[..rows * slots];
                                        for r in 0..rows {
                                            for k_rank in 0..self.cfg.top_k {
                                                let idx_s = r * slots + k_rank;
                                                let p = hp[idx_s];
                                                let w = hw[idx_s];
                                                if p >= 0 && (p as usize) < e_cnt && w != 0.0 {
                                                    let k = base_key + (p as usize);
                                                    if promoted.contains(&k) {
                                                        w2_p[idx_s] = self
                                                            .pool
                                                            .vram_cache
                                                            .peek(k)
                                                            .map_or(skip_v, |s| s as i32);
                                                        w2_w[idx_s] = w;
                                                        continue;
                                                    }
                                                }
                                                w2_p[idx_s] = skip_v;
                                                w2_w[idx_s] = 0.0;
                                            }
                                            let sh_idx = r * slots + self.cfg.top_k;
                                            w2_p[sh_idx] = skip_v;
                                            w2_w[sh_idx] = if include_shared { hw[sh_idx] } else { 0.0 };
                                        }
                                    }
                                    unsafe {
                                        self.compute_stream.htod_async(
                                            st.d_w2_mapped.ptr(),
                                            st.h_w2_mapped.as_ptr(),
                                            rows * slots * 4,
                                        )?;
                                        self.compute_stream.htod_async(
                                            st.d_w2_wts.ptr(),
                                            st.h_w2_wts.as_ptr(),
                                            rows * slots * 4,
                                        )?;
                                    }
                                    self.exl3.run_moe_ext(
                                        &self.compute_stream,
                                        &view,
                                        &st.exl3_sc,
                                        st.normed.ptr(),
                                        d,
                                        InputDType::Bf16,
                                        st.d_w2_mapped.ptr(),
                                        st.d_w2_wts.ptr(),
                                        st.branch.ptr(),
                                        rows,
                                        slots,
                                        true,
                                        promoted.len(),
                                        has_accum,
                                    )?;
                                    has_accum = true;
                                }
                                // Fence all `vram_slabs` reads (Wave 1 + Wave 2) before Layer L+1 promotions.
                                self.pool.mark_compute_done(&self.compute_stream)?;

                                if !stream_keys.is_empty() {
                                    let stage_view = Exl3ExpertsView {
                                        gt_ptrs: self.pool.pf_stage_ptr_table(0),
                                        ut_ptrs: self.pool.pf_stage_ptr_table(1),
                                        dt_ptrs: self.pool.pf_stage_ptr_table(2),
                                        k2_g: self.pool.pf_stage_k2_ptr(0),
                                        k2_u: self.pool.pf_stage_k2_ptr(1),
                                        k2_d: self.pool.pf_stage_k2_ptr(2),
                                        suh_g: self.scales.pf_vram_ptr(0),
                                        suh_u: self.scales.pf_vram_ptr(1),
                                        svh_g: self.scales.pf_vram_ptr(2),
                                        svh_u: self.scales.pf_vram_ptr(3),
                                        suh_d: self.scales.pf_vram_ptr(4),
                                        svh_d: self.scales.pf_vram_ptr(5),
                                        experts: PF_SCALE_SLOTS,
                                        dims: d,
                                        inter: self.cfg.moe_inter,
                                        swiglu_limit: self.cfg.swiglu_limit,
                                        up_limit: 0.0,
                                        act_mode: 0,
                                        codebook: Codebook::Mcg,
                                    };
                                    let skip_s = PF_SCALE_SLOTS as i32;
                                    for (chunk_idx, chunk) in stream_keys.chunks(8).enumerate() {
                                        if chunk_idx >= 2 {
                                            self.compute_stream.synchronize()?;
                                        }
                                        let buf = st.stage_buf & 1;
                                        st.stage_buf ^= 1;
                                        self.pool.pf_stage_htod_wave(
                                            &self.compute_stream,
                                            buf,
                                            chunk,
                                            true,
                                            &self.scales,
                                        )?;
                                        let slot_base = buf * 8;
                                        let include_shared = !has_accum;
                                        {
                                            let sp = &mut st.h_st_mapped[buf].as_i32_mut()[..rows * slots];
                                            let sw = &mut st.h_st_wts[buf].as_f32_mut()[..rows * slots];
                                            for r in 0..rows {
                                                for k_rank in 0..self.cfg.top_k {
                                                    let idx_s = r * slots + k_rank;
                                                    let p = hp[idx_s];
                                                    let w = hw[idx_s];
                                                    if p >= 0 && (p as usize) < e_cnt && w != 0.0 {
                                                        let k = base_key + (p as usize);
                                                        if let Some(pos) = chunk.iter().position(|&ck| ck == k) {
                                                            sp[idx_s] = (slot_base + pos) as i32;
                                                            sw[idx_s] = w;
                                                            continue;
                                                        }
                                                    }
                                                    sp[idx_s] = skip_s;
                                                    sw[idx_s] = 0.0;
                                                }
                                                let sh_idx = r * slots + self.cfg.top_k;
                                                sp[sh_idx] = skip_s;
                                                sw[sh_idx] = if include_shared { hw[sh_idx] } else { 0.0 };
                                            }
                                        }
                                        unsafe {
                                            self.compute_stream.htod_async(
                                                st.d_mapped.ptr(),
                                                st.h_st_mapped[buf].as_ptr(),
                                                rows * slots * 4,
                                            )?;
                                            self.compute_stream.htod_async(
                                                st.d_wts_renorm.ptr(),
                                                st.h_st_wts[buf].as_ptr(),
                                                rows * slots * 4,
                                            )?;
                                        }
                                        self.exl3.run_moe_ext(
                                            &self.compute_stream,
                                            &stage_view,
                                            &st.exl3_sc,
                                            st.normed.ptr(),
                                            d,
                                            InputDType::Bf16,
                                            st.d_mapped.ptr(),
                                            st.d_wts_renorm.ptr(),
                                            st.branch.ptr(),
                                            rows,
                                            slots,
                                            true,
                                            chunk.len(),
                                            has_accum,
                                        )?;
                                        self.pool.pf_mark_wave_compute_done(&self.compute_stream, buf)?;
                                        has_accum = true;
                                    }
                                }
                                if !has_accum {
                                    self.compute_stream.dtod_async(
                                        st.branch.ptr(),
                                        st.sh_out.ptr(),
                                        rows * d * 4,
                                    )?;
                                }
                                if let Some(t) = tp_exl3 {
                                    self.compute_stream.synchronize()?;
                                    self.decode_prof.exl3_secs += t.elapsed().as_secs_f64();
                                }
                            } else if use_split_wave {
                                // Fail closed: destructive VRAM eviction invalidates exclusive VRAM ∪ RAM residency.
                                self.all_experts_in_vram_plus_ram = false;
                                // Milestone 8 Split-Wave Resident-First Async EXL3 MoE:
                                // Wave 1 computes shared_expert + ALL already-VRAM-resident experts IMMEDIATELY
                                // while copy_stream (23.5 GB/s PCIe) + io_uring (6.75 GB/s NVMe) stream missing
                                // experts into disjoint unleased VRAM slots concurrently! 100% bit-exact!
                                let (hit_len, miss_len) = self.pool.prepare_split_demand(
                                    &self.compute_stream,
                                    &st.active_keys,
                                    &st.strict_keys,
                                    use_nvme_budget,
                                    !use_nvme_mass,
                                    &mut self.scales,
                                    &mut st.skipped_cold,
                                )?;
                                if miss_len > 0 && hit_len > 0 {
                                    let skip_v = vram_slots as i32;
                                    {
                                        let kept = self.pool.split_kept_keys();
                                        let w1_p = &mut st.h_w1_mapped.as_i32_mut()[..rows * slots];
                                        let w1_w = &mut st.h_wts_gpu.as_f32_mut()[..rows * slots];
                                        let w2_w = &mut st.h_w2_wts.as_f32_mut()[..rows * slots];
                                        for r in 0..rows {
                                            let mut kept_w = 0.0f32;
                                            for k_rank in 0..self.cfg.top_k {
                                                let p = hp[r * slots + k_rank];
                                                if p >= 0 && (p as usize) < e_cnt {
                                                    let k = base_key + (p as usize);
                                                    let w = hw[r * slots + k_rank].max(0.0);
                                                    if w > 0.0 && kept.contains(&k) {
                                                        kept_w += w;
                                                    }
                                                }
                                            }
                                            let sc = if use_nvme_budget && kept_w > 1e-7 && self.cfg.routed_scale > 0.0 {
                                                self.cfg.routed_scale / kept_w
                                            } else {
                                                1.0
                                            };
                                            for k_rank in 0..self.cfg.top_k {
                                                let idx_s = r * slots + k_rank;
                                                let p = hp[idx_s];
                                                let w = hw[idx_s];
                                                if p >= 0 && (p as usize) < e_cnt && w > 0.0 {
                                                    let k = base_key + (p as usize);
                                                    if !kept.contains(&k) {
                                                        w1_p[idx_s] = skip_v;
                                                        w1_w[idx_s] = 0.0;
                                                        w2_w[idx_s] = 0.0;
                                                    } else if let Some(vslot) = self.pool.vram_cache.peek(k) {
                                                        w1_p[idx_s] = vslot as i32;
                                                        w1_w[idx_s] = w * sc;
                                                        w2_w[idx_s] = 0.0;
                                                    } else {
                                                        w1_p[idx_s] = skip_v;
                                                        w1_w[idx_s] = 0.0;
                                                        w2_w[idx_s] = w * sc;
                                                    }
                                                } else {
                                                    w1_p[idx_s] = skip_v;
                                                    w1_w[idx_s] = 0.0;
                                                    w2_w[idx_s] = 0.0;
                                                }
                                            }
                                            let sh_idx = r * slots + self.cfg.top_k;
                                            w1_p[sh_idx] = skip_v;
                                            w1_w[sh_idx] = hw[sh_idx];
                                            w2_w[sh_idx] = 0.0;
                                        }
                                    }
                                    // Launch Wave 1 (VRAM-resident + shared expert) on compute_stream IMMEDIATELY!
                                    unsafe {
                                        self.compute_stream.htod_async(
                                            st.d_mapped.ptr(),
                                            st.h_w1_mapped.as_ptr(),
                                            rows * slots * 4,
                                        )?;
                                        self.compute_stream.htod_async(
                                            st.d_wts_renorm.ptr(),
                                            st.h_wts_gpu.as_ptr(),
                                            rows * slots * 4,
                                        )?;
                                    }
                                    self.exl3.run_moe_ext(
                                        &self.compute_stream,
                                        &view,
                                        &st.exl3_sc,
                                        st.normed.ptr(),
                                        d,
                                        InputDType::Bf16,
                                        st.d_mapped.ptr(),
                                        st.d_wts_renorm.ptr(),
                                        st.branch.ptr(),
                                        rows,
                                        slots,
                                        true,
                                        hit_len,
                                        false,
                                    )?;
                                    // Stream missing Tier-2 RAM PCIe HtoD + cold NVMe concurrently with Wave 1!
                                    self.pool.finish_split_demand(&self.compute_stream, &mut self.scales)?;
                                    if let Some(t) = tp_dem {
                                        self.decode_prof.demand_secs += t.elapsed().as_secs_f64();
                                    }
                                    let tp_exl3 = if do_prof { Some(Instant::now()) } else { None };
                                    // Launch Wave 2 (ONLY the 1-2 newly arrived experts!) & accumulate directly into st.branch!
                                    {
                                        let w2_p = &mut st.h_w2_mapped.as_i32_mut()[..rows * slots];
                                        let w2_w = &st.h_w2_wts.as_f32_mut()[..rows * slots];
                                        for r in 0..rows {
                                            for k_rank in 0..self.cfg.top_k {
                                                let idx_s = r * slots + k_rank;
                                                if w2_w[idx_s] > 0.0 {
                                                    let k = base_key + (hp[idx_s] as usize);
                                                    w2_p[idx_s] = self
                                                        .pool
                                                        .vram_cache
                                                        .peek(k)
                                                        .map_or(skip_v, |s| s as i32);
                                                } else {
                                                    w2_p[idx_s] = skip_v;
                                                }
                                            }
                                            w2_p[r * slots + self.cfg.top_k] = skip_v;
                                        }
                                    }
                                    unsafe {
                                        self.compute_stream.htod_async(
                                            st.d_w2_mapped.ptr(),
                                            st.h_w2_mapped.as_ptr(),
                                            rows * slots * 4,
                                        )?;
                                        self.compute_stream.htod_async(
                                            st.d_w2_wts.ptr(),
                                            st.h_w2_wts.as_ptr(),
                                            rows * slots * 4,
                                        )?;
                                    }
                                    self.exl3.run_moe_ext(
                                        &self.compute_stream,
                                        &view,
                                        &st.exl3_sc,
                                        st.normed.ptr(),
                                        d,
                                        InputDType::Bf16,
                                        st.d_w2_mapped.ptr(),
                                        st.d_w2_wts.ptr(),
                                        st.branch.ptr(),
                                        rows,
                                        slots,
                                        true,
                                        miss_len,
                                        true,
                                    )?;
                                    if let Some(t) = tp_exl3 {
                                        self.compute_stream.synchronize()?;
                                        self.decode_prof.exl3_secs += t.elapsed().as_secs_f64();
                                    }
                                } else {
                                    // 100% VRAM hit (miss_len == 0) OR 100% miss (hit_len == 0): single-wave fast path!
                                    if miss_len > 0 {
                                        self.pool.finish_split_demand(&self.compute_stream, &mut self.scales)?;
                                    }
                                    if let Some(t) = tp_dem {
                                        self.decode_prof.demand_secs += t.elapsed().as_secs_f64();
                                    }
                                    let tp_exl3 = if do_prof { Some(Instant::now()) } else { None };
                                    let wts_ptr = if use_nvme_budget {
                                        self.router_remap.remap_resident_renorm(
                                            &self.compute_stream,
                                            st.d_picks.ptr(),
                                            st.d_wts.ptr(),
                                            st.d_mapped.ptr(),
                                            st.d_wts_renorm.ptr(),
                                            layer_map_ptr,
                                            rows as i32,
                                            self.cfg.top_k as i32,
                                            e_cnt as i32,
                                            e_cnt as i32,
                                            vram_slots as i32,
                                            self.cfg.routed_scale,
                                        )?;
                                        st.d_wts_renorm.ptr()
                                    } else {
                                        self.router_remap.remap_i32(
                                            &self.compute_stream,
                                            st.d_picks.ptr(),
                                            st.d_mapped.ptr(),
                                            layer_map_ptr,
                                            (rows * slots) as i32,
                                            e_cnt as i32,
                                            e_cnt as i32,
                                            vram_slots as i32,
                                        )?;
                                        st.d_wts.ptr()
                                    };
                                    self.exl3.run_moe(
                                        &self.compute_stream,
                                        &view,
                                        &st.exl3_sc,
                                        st.normed.ptr(),
                                        d,
                                        InputDType::Bf16,
                                        st.d_mapped.ptr(),
                                        wts_ptr,
                                        st.branch.ptr(),
                                        rows,
                                        slots,
                                        true,
                                    )?;
                                    if let Some(t) = tp_exl3 {
                                        self.compute_stream.synchronize()?;
                                        self.decode_prof.exl3_secs += t.elapsed().as_secs_f64();
                                    }
                                }
                            } else {
                                // Fail closed: destructive VRAM eviction invalidates exclusive VRAM ∪ RAM residency.
                                self.all_experts_in_vram_plus_ram = false;
                                if use_cpu_hybrid {
                                    // Execute NVMe + PCIe HtoD for GPU keys while leasing CPU keys in Tier-2 RAM!
                                    self.pool.demand_with_scales_hybrid(
                                        &self.compute_stream,
                                        base_key,
                                        e_cnt,
                                        &st.gpu_keys,
                                        &st.cpu_keys,
                                        &mut self.scales,
                                    )?;
                                } else if use_nvme_budget {
                                    self.pool.demand_with_scales_budget(
                                        &self.compute_stream,
                                        base_key,
                                        e_cnt,
                                        &st.active_keys,
                                        &st.strict_keys,
                                        !use_nvme_mass,
                                        &mut self.scales,
                                        &mut st.skipped_cold,
                                    )?;
                                } else {
                                    self.pool.demand_with_scales(
                                        &self.compute_stream,
                                        base_key,
                                        e_cnt,
                                        &st.active_keys,
                                        &mut self.scales,
                                    )?;
                                }
                                if let Some(t) = tp_dem {
                                    self.decode_prof.demand_secs += t.elapsed().as_secs_f64();
                                }
                                let tp_exl3 = if do_prof { Some(Instant::now()) } else { None };

                                // 5. Remap logical picks -> Tier-1 VRAM slots & launch grouped sm_86 EXL3 MoE immediately!
                                let has_cpu_jobs = !st.cpu_jobs.is_empty();
                                let wts_ptr = if has_cpu_jobs {
                                    unsafe {
                                        self.compute_stream.htod_async(
                                            st.d_wts_renorm.ptr(),
                                            st.h_wts_gpu.as_ptr(),
                                            rows * slots * 4,
                                        )?;
                                    }
                                    self.router_remap.remap_i32(
                                        &self.compute_stream,
                                        st.d_picks.ptr(),
                                        st.d_mapped.ptr(),
                                        layer_map_ptr,
                                        (rows * slots) as i32,
                                        e_cnt as i32,
                                        e_cnt as i32,
                                        vram_slots as i32,
                                    )?;
                                    st.d_wts_renorm.ptr()
                                } else if use_nvme_budget {
                                    self.router_remap.remap_resident_renorm(
                                        &self.compute_stream,
                                        st.d_picks.ptr(),
                                        st.d_wts.ptr(),
                                        st.d_mapped.ptr(),
                                        st.d_wts_renorm.ptr(),
                                        layer_map_ptr,
                                        rows as i32,
                                        self.cfg.top_k as i32,
                                        e_cnt as i32,
                                        e_cnt as i32,
                                        vram_slots as i32,
                                        self.cfg.routed_scale,
                                    )?;
                                    st.d_wts_renorm.ptr()
                                } else {
                                    self.router_remap.remap_i32(
                                        &self.compute_stream,
                                        st.d_picks.ptr(),
                                        st.d_mapped.ptr(),
                                        layer_map_ptr,
                                        (rows * slots) as i32,
                                        e_cnt as i32,
                                        e_cnt as i32,
                                        vram_slots as i32,
                                    )?;
                                    st.d_wts.ptr()
                                };
                                self.exl3.run_moe(
                                    &self.compute_stream,
                                    &view,
                                    &st.exl3_sc,
                                    st.normed.ptr(),
                                    d,
                                    InputDType::Bf16,
                                    st.d_mapped.ptr(),
                                    wts_ptr,
                                    st.branch.ptr(),
                                    rows,
                                    slots,
                                    true,
                                )?;
                                if has_cpu_jobs {
                                    self.cpu_exl3.wait_async();
                                    unsafe {
                                        self.compute_stream.htod_async(
                                            st.d_cpu_out.ptr(),
                                            st.h_cpu_out.as_ptr(),
                                            rows * d * 4,
                                        )?;
                                    }
                                    self.glm.add_f32_inplace(
                                        &self.compute_stream,
                                        st.branch.ptr(),
                                        st.d_cpu_out.ptr(),
                                        rows * d,
                                    )?;
                                }
                                if let Some(t) = tp_exl3 {
                                    self.compute_stream.synchronize()?;
                                    self.decode_prof.exl3_secs += t.elapsed().as_secs_f64();
                                }
                            }

                            // 6. Focused Async L+1 Rank-0 RAM->VRAM Pre-Promotion + Low-Noise NVMe Lookahead!
                            //    Runs AFTER launching Layer L GPU MoE and BEFORE `mark_compute_done()` so
                            //    copy_stream & prefetch_ring overlap 100% with Layer L MoE + Layer L+1 Attention!
                            //    (Exclusive Zero-NVMe path already fenced `mark_compute_done` above and has no NVMe.)
                            if !use_exclusive_zero_nvme {
                            let tp_spec = if do_prof { Some(Instant::now()) } else { None };
                            if do_spec {
                                st.spec_keys.clear();
                                st.spec_ram_keys.clear();
                                let next_base = (moe_idx + 1) * e_cnt;
                                let sp = &st.h_spec_picks.as_i32_mut()[..rows * slots];
                                // Pre-promote strictly 1 L+1 Rank-0 RAM expert (~0.25 ms PCIe, hidden in L Wave 2 + L+1 Attn!):
                                // Proven +5.4% Tier-1 VRAM hit rate and -4 ms/rd vs 0, without the eviction thrash of >=2!
                                let bg_max: usize = std::env::var("M3TIS_BG_PROMOTE")
                                    .ok()
                                    .and_then(|v| v.parse().ok())
                                    .unwrap_or(1);
                                if bg_max > 0 {
                                    let ram_rows = rows.min(4);
                                    for r in 0..ram_rows {
                                        let p = sp[r * slots];
                                        if p >= 0 && (p as usize) < e_cnt {
                                            let gk = next_base + (p as usize);
                                            if !st.spec_ram_keys.contains(&gk) {
                                                st.spec_ram_keys.push(gk);
                                            }
                                        }
                                    }
                                    let _ = self.pool.promote_next_layer_ram_async(
                                        &st.spec_ram_keys,
                                        bg_max,
                                        &mut self.scales,
                                    )?;
                                }

                                // Separate NVMe prefetch list: strictly L+1 Rank-0 across active verify rows
                                let spec_k_lim = if use_nvme_budget {
                                    opts.nvme_strict_k.min(self.cfg.top_k)
                                } else {
                                    self.cfg.top_k
                                };
                                let spec_row_lim = if use_nvme_budget {
                                    if is_verify && opts.nvme_tail_row > 0 {
                                        opts.nvme_tail_row.min(rows)
                                    } else {
                                        rows.min(2)
                                    }
                                } else {
                                    rows
                                };
                                for k_rank in 0..spec_k_lim {
                                    for r in 0..spec_row_lim {
                                        let p = sp[r * slots + k_rank];
                                        if p >= 0 && (p as usize) < e_cnt {
                                            let gk = next_base + (p as usize);
                                            if !st.spec_keys.contains(&gk) {
                                                st.spec_keys.push(gk);
                                            }
                                        }
                                    }
                                }
                                if do_spec2 {
                                    let next2_base = (moe_idx + 2) * e_cnt;
                                    let sp2 = &st.h_spec2_picks.as_i32_mut()[..rows * slots];
                                    for k_rank in 0..spec_k_lim.min(2) {
                                        for r in 0..spec_row_lim {
                                            let p = sp2[r * slots + k_rank];
                                            if p >= 0 && (p as usize) < e_cnt {
                                                let gk = next2_base + (p as usize);
                                                if !st.spec_keys.contains(&gk) {
                                                    st.spec_keys.push(gk);
                                                }
                                            }
                                        }
                                    }
                                }
                                // Only warm recurring skipped cold experts when explicit `--spec > 0` is requested!
                                if use_nvme_budget && opts.spec_prefetch_p > 0 && !st.skipped_cold.is_empty() {
                                    for &k in &st.skipped_cold {
                                        if self.pool.ram_cache.hist_freq(k) >= 1 && !st.spec_keys.contains(&k) {
                                            st.spec_keys.push(k);
                                        }
                                    }
                                }
                                let nvme_p = if opts.spec_prefetch_p > 0 {
                                    opts.spec_prefetch_p
                                } else {
                                    1
                                };
                                let _ = self.pool.start_spec_prefetch(&st.spec_keys, nvme_p);
                            }
                            if let Some(t) = tp_spec {
                                self.decode_prof.spec_secs += t.elapsed().as_secs_f64();
                            }
                            self.pool.mark_compute_done(&self.compute_stream)?;
                            }
                            if let Some(p) = moe {
                                p.branch(&self.compute_stream, st.branch.ptr(), moe_idx, rows)?;
                            }
                        }
                    }
                }

                self.glm.hc_post(
                    &self.compute_stream,
                    st.x.ptr(),
                    st.branch.ptr(),
                    st.post.ptr(),
                    st.comb.ptr(),
                    rows,
                    d,
                )?;
                if let Some(p) = &mut probe {
                    p.state(self.probe_hidden(st, last_x)?);
                }
                if capture_taps {
                    if let Some(slot) = tap_slot_for_layer(l) {
                        self.glm.tap_stream_mean(
                            &self.compute_stream,
                            st.x.ptr(),
                            st.taps_buf.ptr(),
                            rows,
                            d,
                            slot,
                        )?;
                    }
                }
            }
        }
        }

        if is_warp_zero_sync {
            self.pool.mark_compute_done(&self.compute_stream)?;
        } else if is_decode_step && !is_draft_resident && st.warp_heal_steps > 0 {
            st.warp_heal_steps -= 1;
        }

        if let Some(p) = moe {
            p.end_chunk(&self.glm, &self.compute_stream, st.x.ptr(), st.normed.ptr(), rows, s)?;
        }
        if !is_verify {
            st.pos += rows;
            st.live_tokens.extend_from_slice(&tokens[..rows]);
        }

        // 3. Final stream mean -> RMSNorm -> lm_head (+ batched 42-layer zero-sync pick/wt DtoH!)
        let tp_head = if do_prof { self.compute_stream.synchronize()?; Some(Instant::now()) } else { None };
        let all_moe_bytes = self.cfg.moe_layers() * rows * slots * 4;
        if compute_logits {
            if !head_launched {
                self.launch_final_head_gpu(st, rows, mode)?;
            }
            if is_verify || is_draft_resident {
                if is_draft_resident {
                    unsafe {
                        self.compute_stream.dtoh_async(
                            st.h_argmax_ids.as_mut_ptr(),
                            st.d_argmax_ids.ptr(),
                            rows * 4,
                        )?;
                        self.compute_stream.dtoh_async(
                            st.h_argmax_probs.as_mut_ptr(),
                            st.d_argmax_vals.ptr(),
                            rows * 4,
                        )?;
                        self.compute_stream.dtoh_async(
                            st.h_all_picks.as_mut_ptr(),
                            st.d_all_picks.ptr(),
                            all_moe_bytes,
                        )?;
                    }
                } else {
                    unsafe {
                        self.compute_stream.dtoh_async(
                            st.h_argmax_ids.as_mut_ptr(),
                            st.d_argmax_ids.ptr(),
                            rows * 4,
                        )?;
                        if is_warp_zero_sync {
                            self.compute_stream.dtoh_async(
                                st.h_all_picks.as_mut_ptr(),
                                st.d_all_picks.ptr(),
                                all_moe_bytes,
                            )?;
                            self.compute_stream.dtoh_async(
                                st.h_all_wts.as_mut_ptr(),
                                st.d_all_wts.ptr(),
                                all_moe_bytes,
                            )?;
                        }
                    }
                }
                self.compute_stream.synchronize()?;
                st.step_ctrl_fence = StagingFence::Idle;
            } else {
                if mode == ChunkMode::DecodeSerialGreedy {
                    unsafe {
                        self.compute_stream.dtoh_async(
                            st.h_argmax_ids.as_mut_ptr(),
                            st.d_argmax_ids.ptr(),
                            4,
                        )?;
                    }
                } else {
                    unsafe {
                        self.compute_stream.dtoh_async(
                            st.h_logits.as_mut_ptr(),
                            st.d_logits.ptr(),
                            self.cfg.vocab * 4,
                        )?;
                    }
                }
                unsafe {
                    if is_warp_zero_sync {
                        self.compute_stream.dtoh_async(
                            st.h_all_picks.as_mut_ptr(),
                            st.d_all_picks.ptr(),
                            all_moe_bytes,
                        )?;
                        self.compute_stream.dtoh_async(
                            st.h_all_wts.as_mut_ptr(),
                            st.d_all_wts.ptr(),
                            all_moe_bytes,
                        )?;
                    }
                }
                self.compute_stream.synchronize()?;
                st.step_ctrl_fence = StagingFence::Idle;
            }
            if is_warp_zero_sync {
                self.post_warp_zero_sync(st, rows, is_verify, opts)?;
            }
        }
        if let Some(mut p) = probe {
            p.moe = moe.take();
            p.finish(&self.compute_stream, st.final_normed.ptr(),
                &st.h_logits.as_f32_mut()[..self.cfg.vocab], st.pos)?;
        }
        if let Some(t) = tp_head {
            self.decode_prof.head_secs += t.elapsed().as_secs_f64();
        }
        // Publish pending verify only after all fallible GPU syncs and background promotions succeed (S12).
        if is_verify {
            st.pending_verify = Some(PendingVerify {
                tokens: tokens[..rows].to_vec(),
                orig_rows,
                tree,
            });
        }

        Ok(rows)
    }

    /// Milestone 5B: Expert-Major Double-Buffered Streaming Prefill (`B <= pf.max_rows`, default 1024).
    /// Streams each active expert ONCE per layer (Tier-1 VRAM -> Tier-2 RAM -> NVMe sorted by pack offset)
    /// through a dedicated double-buffered 16-slot ring, NEVER evicting warm Tier-1/Tier-2 decode caches!
    fn forward_prefill_streaming(
        &mut self,
        st: &mut Glm53State,
        tokens: &[i32],
        capture_taps: bool,
        compute_logits: bool,
        moe: &mut Option<Box<MoeRowProbe>>,
    ) -> Result<(), Box<dyn Error>> {
        st.pending_verify = None;
        let mut pf = st.pf.take().ok_or("PfState not allocated")?;
        let res = self.forward_prefill_streaming_inner(st, &mut pf, tokens, capture_taps, compute_logits, moe);
        self.pool.pf_finish_ahead();
        st.pf = Some(pf);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_prefill_waves(
        ctx: &Arc<CudaContext>,
        exl3: &Exl3MoeKernels,
        stream: &Stream,
        view: &Exl3ExpertsView,
        pf: &mut PfState,
        normed_ptr: u64,
        branch_ptr: u64,
        dims: usize,
        base_key: usize,
        experts_with_slot: &[(usize, usize)],
        mut reap_profile: Option<&mut m3tis_format::reap::ReapProfile>,
    ) -> Result<(), Box<dyn Error>> {
        let max_pairs = pf.exl3_sc.max_pairs;
        let max_tiles = pf.exl3_sc.max_tiles;
        pf.pair_row.clear();
        pf.pair_slot.clear();
        pf.pair_wt.clear();
        pf.pair_key.clear();
        pf.tile_slot.clear();
        pf.tile_off.clear();
        pf.tile_cnt.clear();

        let flush_wave = |pf: &mut PfState,
                          reap_profile: &mut Option<&mut m3tis_format::reap::ReapProfile>|
         -> Result<(), Box<dyn Error>> {
            if pf.pair_row.is_empty() {
                return Ok(());
            }
            if let Some(ref mut profile) = *reap_profile {
                exl3.run_prefill_wave_reap(
                    ctx,
                    stream,
                    view,
                    &mut pf.exl3_sc,
                    pf.wave_seq,
                    normed_ptr,
                    dims,
                    branch_ptr,
                    &pf.pair_row,
                    &pf.pair_slot,
                    &pf.pair_wt,
                    &pf.tile_slot,
                    &pf.tile_off,
                    &pf.tile_cnt,
                    &mut pf.reap_l2,
                    &mut pf.reap_max,
                )?;
                for p in 0..pf.pair_row.len() {
                    profile.observe(
                        pf.pair_key[p],
                        pf.pair_wt[p],
                        pf.reap_l2[p],
                        pf.reap_max[p],
                    );
                }
            } else {
                exl3.run_prefill_wave(
                    stream,
                    view,
                    &mut pf.exl3_sc,
                    pf.wave_seq,
                    normed_ptr,
                    dims,
                    branch_ptr,
                    &pf.pair_row,
                    &pf.pair_slot,
                    &pf.pair_wt,
                    &pf.tile_slot,
                    &pf.tile_off,
                    &pf.tile_cnt,
                )?;
            }
            pf.wave_seq += 1;
            pf.pair_row.clear();
            pf.pair_slot.clear();
            pf.pair_wt.clear();
            pf.pair_key.clear();
            pf.tile_slot.clear();
            pf.tile_off.clear();
            pf.tile_cnt.clear();
            Ok(())
        };

        for &(local_e, slot) in experts_with_slot {
            let n_toks = pf.exp_tokens[local_e].len();
            let mut idx = 0usize;
            while idx < n_toks {
                let c = (n_toks - idx).min(16);
                if pf.pair_row.len() + c > max_pairs || pf.tile_slot.len() + 1 > max_tiles {
                    flush_wave(pf, &mut reap_profile)?;
                }
                let off = pf.pair_row.len() as i32;
                for i in idx..idx + c {
                    let (r, w) = pf.exp_tokens[local_e][i];
                    pf.pair_row.push(r);
                    pf.pair_slot.push(slot as i32);
                    pf.pair_wt.push(w);
                    pf.pair_key.push(base_key + local_e);
                }
                pf.tile_slot.push(slot as i32);
                pf.tile_off.push(off);
                pf.tile_cnt.push(c as i32);
                idx += c;
            }
        }
        flush_wave(pf, &mut reap_profile)
    }

    fn forward_prefill_streaming_inner(
        &mut self,
        st: &mut Glm53State,
        pf: &mut PfState,
        tokens: &[i32],
        capture_taps: bool,
        compute_logits: bool,
        moe: &mut Option<Box<MoeRowProbe>>,
    ) -> Result<(), Box<dyn Error>> {
        let rows = tokens.len();
        assert!(rows > 0 && rows <= pf.max_rows);
        let d = self.cfg.hidden;
        let s = self.cfg.hc_mult;
        let row_bytes = d * 2;
        let micro = st.max_rows;
        let pos0 = st.pos;

        self.pool.pf_begin(&self.compute_stream)?;
        let do_prof = std::env::var_os("M3TIS_PF_PROFILE").is_some();
        let do_detail = std::env::var_os("M3TIS_PF_DETAIL").is_some();
        let (mut t_attn, mut t_b1, mut t_vram, mut t_ram, mut t_nvme_io, mut t_nvme_gpu, mut t_post) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut td_hc, mut td_kda_q4, mut td_kda_bf16, mut td_kda_chain) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut td_mla_q4, mut td_mla_absexp, mut td_mla_dsa, mut td_mla_att) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut n_vram_tot, mut n_ram_tot, mut n_nvme_tot) = (0usize, 0usize, 0usize);

        // Milestone 6: For medium/long prefill super-batches (`rows >= 384`, where 93-99.9% of all experts
        // activate), kick off our dedicated Layer-Ahead NVMe streamer thread at t = 0 BEFORE embedding and
        // Dense Layers 0..2 — overlapping 100% of sequential 6.8 GB/s NVMe streaming with GPU Attention & MoE!
        let use_layer_ahead = rows >= 384 && self.pool.ahead.is_some();
        if use_layer_ahead {
            pf.ahead_plan.clear();
            pf.ahead_key_to_pidx.fill(-1);
            let moe_n = self.cfg.moe_layers();
            let e_per = self.cfg.num_experts;
            let mut layer_tmp: Vec<(u64, usize)> = Vec::with_capacity(e_per);
            for ml in 0..moe_n {
                layer_tmp.clear();
                let base_k = ml * e_per;
                for le in 0..e_per {
                    let gkey = base_k + le;
                    if !self.pool.catalog.entries[gkey].is_pruned()
                        && self.pool.vram_cache.peek(gkey).is_none()
                        && self.pool.ram_cache.peek(gkey).is_none()
                    {
                        let off = self.pool.catalog.entries[gkey].components[0].offset;
                        layer_tmp.push((off, gkey));
                    }
                }
                layer_tmp.sort_unstable_by_key(|&(off, _)| off);
                for &(_, gkey) in &layer_tmp {
                    let pidx = pf.ahead_plan.len();
                    pf.ahead_key_to_pidx[gkey] = pidx as i32;
                    pf.ahead_plan.push(gkey);
                }
                pf.ahead_layer_end[ml] = pf.ahead_plan.len();
            }
            if let Some(ref mut ah) = self.pool.ahead {
                ah.start_plan(&self.pool.catalog, &pf.ahead_plan);
            }
        }

        // 1. Copy all B token embeddings once -> pf.normed -> broadcast to pf.x[B, 4, D]
        {
            let emb_src = self.embed_host.as_slice();
            let emb_dst = pf.h_embed.as_mut_slice();
            for (r, &tok) in tokens.iter().enumerate() {
                if tok < 0 || (tok as usize) >= self.cfg.vocab {
                    return Err(format!("token id {tok} out of range 0..{}", self.cfg.vocab).into());
                }
                let src_off = (tok as usize) * row_bytes;
                let dst_off = r * row_bytes;
                emb_dst[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&emb_src[src_off..src_off + row_bytes]);
            }
            unsafe {
                self.compute_stream.htod_async(
                    pf.normed.ptr(),
                    pf.h_embed.as_ptr(),
                    rows * row_bytes,
                )?;
            }
            self.glm.embed_broadcast_bf16(
                &self.compute_stream,
                pf.normed.ptr(),
                pf.x.ptr(),
                rows,
                d,
                s,
            )?;
        }

        let kda_rec_stride = self.cfg.kda_heads * self.cfg.kda_dim * self.cfg.kda_dim * 4;
        let kda_conv_stride = 3 * self.cfg.kda_conv_c() * 2;
        let mla_kv_stride = if st.kv_int8 {
            st.max_ctx * self.cfg.kv_lora
        } else {
            st.max_ctx * self.cfg.kv_lora * 2
        };
        let mla_kv_sc_stride = st.max_ctx * 4;
        let p_stride = self.cfg.kda_p_stride();
        let b_off = self.cfg.kda_b_off();
        let n_kda = self.cfg.kda_heads * self.cfg.kda_dim;
        let slots = self.cfg.top_k + 1;
        let vram_slots = self.pool.vram_slots();
        let e_cnt = self.cfg.num_experts;

        let vram_view = Exl3ExpertsView {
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
            experts: vram_slots,
            dims: d,
            inter: self.cfg.moe_inter,
            swiglu_limit: self.cfg.swiglu_limit,
            up_limit: 0.0,
            act_mode: 0,
            codebook: Codebook::Mcg,
        };
        let stage_view = Exl3ExpertsView {
            gt_ptrs: self.pool.pf_stage_ptr_table(0),
            ut_ptrs: self.pool.pf_stage_ptr_table(1),
            dt_ptrs: self.pool.pf_stage_ptr_table(2),
            k2_g: self.pool.pf_stage_k2_ptr(0),
            k2_u: self.pool.pf_stage_k2_ptr(1),
            k2_d: self.pool.pf_stage_k2_ptr(2),
            suh_g: self.scales.pf_vram_ptr(0),
            suh_u: self.scales.pf_vram_ptr(1),
            svh_g: self.scales.pf_vram_ptr(2),
            svh_u: self.scales.pf_vram_ptr(3),
            suh_d: self.scales.pf_vram_ptr(4),
            svh_d: self.scales.pf_vram_ptr(5),
            experts: PF_SCALE_SLOTS,
            dims: d,
            inter: self.cfg.moe_inter,
            swiglu_limit: self.cfg.swiglu_limit,
            up_limit: 0.0,
            act_mode: 0,
            codebook: Codebook::Mcg,
        };

        let mut probe = self.start_probe(compute_logits);
        let last_x = pf.x.at((rows - 1) * s * d * 2);
        if let Some(p) = &mut probe {
            p.state(self.probe_hidden(st, last_x)?);
        }
        // 2. Run all 45 layers
        for l in 0..self.layers.len() {
            // --- A. Attention / Mixer Sublayer (micro-batched to `micro` rows -> 0 extra activation VRAM!) ---
            let tp0 = if do_prof { Some(Instant::now()) } else { None };
            {
                let layer = &self.layers[l];
                let mut r0 = 0usize;
                while r0 < rows {
                    let m = (rows - r0).min(micro);
                    let x_ptr = pf.x.at(r0 * s * d * 2);
                    let cur_pos = pos0 + r0;
                    let dt0 = if do_detail { self.compute_stream.synchronize()?; Some(Instant::now()) } else { None };
                    self.glm.hc_pre(
                        &self.compute_stream,
                        x_ptr,
                        layer.attn_hc.fn_w.ptr(),
                        st.hc_part.ptr(),
                        layer.attn_hc.base.ptr(),
                        layer.attn_hc.scale.ptr(),
                        layer.in_norm.ptr(),
                        st.normed.ptr(),
                        st.post.ptr(),
                        st.comb.ptr(),
                        m,
                        d,
                        self.cfg.rms_eps,
                        self.cfg.hc_eps,
                        self.cfg.hc_sinkhorn_iters,
                    )?;
                    if let Some(t) = dt0 { self.compute_stream.synchronize()?; td_hc += t.elapsed().as_secs_f64(); }
                    match &layer.mixer {
                        MixerWeights::Kda { idx, w } => {
                            let dt1 = if do_detail { Some(Instant::now()) } else { None };
                            w.qkv_proj.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.normed.ptr(),
                                d,
                                st.kda_p.ptr(),
                                p_stride,
                                m,
                                false,
                            )?;
                            if let Some(t) = dt1 { self.compute_stream.synchronize()?; td_kda_q4 += t.elapsed().as_secs_f64(); }
                            let dt2 = if do_detail { Some(Instant::now()) } else { None };
                            let fa_off = 3 * n_kda;
                            self.lin.linear_bf16(
                                &self.compute_stream,
                                st.normed.ptr(),
                                d,
                                w.fgb_proj.ptr(),
                                st.kda_p.at(fa_off * 2),
                                p_stride,
                                m,
                                2 * self.cfg.kda_dim + self.cfg.kda_heads,
                                d,
                                false,
                            )?;
                            self.lin.linear_bf16(
                                &self.compute_stream,
                                st.kda_p.at(fa_off * 2),
                                p_stride,
                                w.f_b_proj.ptr(),
                                st.kda_ka.ptr(),
                                n_kda,
                                m,
                                n_kda,
                                self.cfg.kda_dim,
                                false,
                            )?;
                            self.lin.linear_bf16(
                                &self.compute_stream,
                                st.kda_p.at((fa_off + self.cfg.kda_dim) * 2),
                                p_stride,
                                w.g_b_proj.ptr(),
                                st.kda_kg.ptr(),
                                n_kda,
                                m,
                                n_kda,
                                self.cfg.kda_dim,
                                false,
                            )?;
                            if let Some(t) = dt2 { self.compute_stream.synchronize()?; td_kda_bf16 += t.elapsed().as_secs_f64(); }
                            let dt3 = if do_detail { Some(Instant::now()) } else { None };
                            let cur = st.kda_cur;
                            let rec_in = st.kda_rec[cur].at(idx * kda_rec_stride);
                            let conv_ptr = st.kda_conv.at(idx * kda_conv_stride);
                            self.glm.kda_chain(
                                &self.compute_stream,
                                self.cfg.kda_heads,
                                st.kda_p.ptr(),
                                p_stride,
                                b_off,
                                st.kda_ka.ptr(),
                                st.kda_kg.ptr(),
                                conv_ptr,
                                w.conv_w.ptr(),
                                rec_in,
                                w.a_log.ptr(),
                                w.dt_bias.ptr(),
                                w.o_norm.ptr(),
                                self.cfg.rms_eps,
                                self.cfg.kda_lower,
                                m,
                                st.kda_out.ptr(),
                                rec_in,
                            )?;
                            self.glm.kda_conv_shift(
                                &self.compute_stream,
                                conv_ptr,
                                st.kda_p.ptr(),
                                m,
                                p_stride,
                                self.cfg.kda_conv_c(),
                            )?;
                            if let Some(t) = dt3 { self.compute_stream.synchronize()?; td_kda_chain += t.elapsed().as_secs_f64(); }
                            let dt4 = if do_detail { Some(Instant::now()) } else { None };
                            w.o_proj.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.kda_out.ptr(),
                                n_kda,
                                st.branch.ptr(),
                                d,
                                m,
                                true,
                            )?;
                            if let Some(t) = dt4 { self.compute_stream.synchronize()?; td_kda_q4 += t.elapsed().as_secs_f64(); }
                        }
                        MixerWeights::Mla { idx, w } => {
                            let dt1 = if do_detail { Some(Instant::now()) } else { None };
                            w.q_a_proj.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.normed.ptr(),
                                d,
                                st.mla_qa_raw.ptr(),
                                self.cfg.q_lora,
                                m,
                                false,
                            )?;
                            w.kv_a_proj.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.normed.ptr(),
                                d,
                                st.mla_kva_raw.ptr(),
                                self.cfg.kv_lora,
                                m,
                                false,
                            )?;
                            self.glm.rmsnorm_bf16(
                                &self.compute_stream,
                                st.mla_qa_raw.ptr(),
                                self.cfg.q_lora,
                                w.q_a_norm.ptr(),
                                st.mla_qr.ptr(),
                                self.cfg.q_lora,
                                m,
                                self.cfg.q_lora,
                                self.cfg.rms_eps,
                            )?;
                            self.glm.rmsnorm_bf16(
                                &self.compute_stream,
                                st.mla_kva_raw.ptr(),
                                self.cfg.kv_lora,
                                w.kv_a_norm.ptr(),
                                st.mla_lat.ptr(),
                                self.cfg.kv_lora,
                                m,
                                self.cfg.kv_lora,
                                self.cfg.rms_eps,
                            )?;
                            w.q_b_proj.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.mla_qr.ptr(),
                                self.cfg.q_lora,
                                st.mla_q.ptr(),
                                self.cfg.mla_heads * self.cfg.qk_nope,
                                m,
                                false,
                            )?;
                            if let Some(t) = dt1 { self.compute_stream.synchronize()?; td_mla_q4 += t.elapsed().as_secs_f64(); }
                            let dt2 = if do_detail { Some(Instant::now()) } else { None };
                            self.glm.mla_absorb_q(
                                &self.compute_stream,
                                st.mla_q.ptr(),
                                w.wk.ptr(),
                                st.mla_qa.ptr(),
                                m,
                                self.cfg.mla_heads,
                                self.cfg.qk_nope,
                                self.cfg.kv_lora,
                            )?;
                            let kv_ptr = st.mla_kv.at(idx * mla_kv_stride);
                            let kv_sc_ptr = st.mla_kv_sc.as_ref().map(|s| s.at(idx * mla_kv_sc_stride));
                            if let Some(sc_ptr) = kv_sc_ptr {
                                self.glm.mla_write_kv_q8(
                                    &self.compute_stream,
                                    st.mla_lat.ptr(),
                                    kv_ptr,
                                    sc_ptr,
                                    cur_pos,
                                    st.max_ctx,
                                    m,
                                    self.cfg.kv_lora,
                                )?;
                            } else {
                                self.glm.mla_write_kv(
                                    &self.compute_stream,
                                    st.mla_lat.ptr(),
                                    kv_ptr,
                                    cur_pos,
                                    st.max_ctx,
                                    m,
                                    self.cfg.kv_lora,
                                )?;
                            }
                            if let Some(t) = dt2 { self.compute_stream.synchronize()?; td_mla_absexp += t.elapsed().as_secs_f64(); }
                            let scale = 1.0f32 / (self.cfg.qk_nope as f32).sqrt();
                            let dt3 = if do_detail { Some(Instant::now()) } else { None };
                            let use_sparse = if let (Some(ix), Some(dsa)) = (w.indexer.as_ref(), st.dsa.as_ref()) {
                                self.lin.linear_bf16(
                                    &self.compute_stream,
                                    st.normed.ptr(),
                                    d,
                                    ix.wk.ptr(),
                                    dsa.k_raw.ptr(),
                                    DSA_DIM,
                                    m,
                                    DSA_DIM,
                                    d,
                                    false,
                                )?;
                                self.lin.linear_bf16(
                                    &self.compute_stream,
                                    st.normed.ptr(),
                                    d,
                                    ix.w_proj.ptr(),
                                    dsa.w_raw.ptr(),
                                    DSA_HEADS,
                                    m,
                                    DSA_HEADS,
                                    d,
                                    false,
                                )?;
                                self.lin.linear_bf16(
                                    &self.compute_stream,
                                    st.normed.ptr(),
                                    d,
                                    ix.gate.ptr(),
                                    dsa.g_raw.ptr(),
                                    DSA_DIM,
                                    m,
                                    DSA_DIM,
                                    d,
                                    true,
                                )?;
                                let ik_stride = dsa.ik_cap * DSA_DIM * 2;
                                let pk_stride = dsa.pk_cap * DSA_DIM * 2;
                                let ik_ptr = dsa.ik.at(idx * ik_stride);
                                let ig_ptr = dsa.ig.at(idx * ik_stride);
                                let pk_ptr = dsa.pk.at(idx * pk_stride);
                                self.glm.dsa_index_write(
                                    &self.compute_stream,
                                    dsa.k_raw.ptr(),
                                    dsa.g_raw.ptr(),
                                    ix.k_norm_w.ptr(),
                                    ix.k_norm_b.ptr(),
                                    ik_ptr,
                                    ig_ptr,
                                    cur_pos,
                                    dsa.ik_cap,
                                    1e-6,
                                    m,
                                )?;
                                self.glm.dsa_pool_keys(
                                    &self.compute_stream,
                                    ik_ptr,
                                    ig_ptr,
                                    ix.ape.ptr(),
                                    pk_ptr,
                                    cur_pos,
                                    m,
                                    dsa.ik_cap,
                                    dsa.pk_cap,
                                )?;
                                if cur_pos + m > DSA_WIDTH {
                                    ix.wq_b.apply(
                                        &self.lin,
                                        &self.compute_stream,
                                        st.mla_qr.ptr(),
                                        self.cfg.q_lora,
                                        dsa.qi.ptr(),
                                        DSA_HEADS * DSA_DIM,
                                        m,
                                        false,
                                    )?;
                                    let np_vis =
                                        ((cur_pos + m) / DSA_KPOOL).min(dsa.pk_cap).max(DSA_TOPK_POOLS + 1);
                                    self.select_dsa(dsa, pk_ptr, cur_pos, np_vis, m,
                                                    0, 0, 0)?;
                                    if let Some(t) = dt3 { self.compute_stream.synchronize()?; td_mla_dsa += t.elapsed().as_secs_f64(); }
                                    let dt4 = if do_detail { Some(Instant::now()) } else { None };
                                    if let Some(sc_ptr) = kv_sc_ptr {
                                        self.glm.mla_attend_sparse_q8(
                                            &self.compute_stream,
                                            st.mla_qa.ptr(),
                                            kv_ptr,
                                            sc_ptr,
                                            dsa.tokens.ptr(),
                                            dsa.counts.ptr(),
                                            st.mla_ol.ptr(),
                                            cur_pos,
                                            st.max_ctx,
                                            DSA_TOKEN_STRIDE,
                                            m,
                                            self.cfg.mla_heads,
                                            self.cfg.kv_lora,
                                            scale,
                                            0,
                                            0,
                                        )?;
                                    } else {
                                        self.glm.mla_attend_sparse(
                                            &self.compute_stream,
                                            st.mla_qa.ptr(),
                                            kv_ptr,
                                            dsa.tokens.ptr(),
                                            dsa.counts.ptr(),
                                            st.mla_ol.ptr(),
                                            cur_pos,
                                            st.max_ctx,
                                            DSA_TOKEN_STRIDE,
                                            m,
                                            self.cfg.mla_heads,
                                            self.cfg.kv_lora,
                                            scale,
                                            0,
                                            0,
                                        )?;
                                    }
                                    if let Some(t) = dt4 { self.compute_stream.synchronize()?; td_mla_att += t.elapsed().as_secs_f64(); }
                                    true
                                } else {
                                    if let Some(t) = dt3 { self.compute_stream.synchronize()?; td_mla_dsa += t.elapsed().as_secs_f64(); }
                                    false
                                }
                            } else {
                                false
                            };
                            if !use_sparse {
                                let dt4 = if do_detail { Some(Instant::now()) } else { None };
                                if let Some(sc_ptr) = kv_sc_ptr {
                                    self.glm.mla_attend_dense_q8(
                                        &self.compute_stream,
                                        st.mla_qa.ptr(),
                                        kv_ptr,
                                        sc_ptr,
                                        st.mla_ol.ptr(),
                                        cur_pos,
                                        st.max_ctx,
                                        st.max_ctx,
                                        m,
                                        self.cfg.mla_heads,
                                        self.cfg.kv_lora,
                                        scale,
                                        0,
                                        0,
                                    )?;
                                } else {
                                    self.glm.mla_attend_dense(
                                        &self.compute_stream,
                                        st.mla_qa.ptr(),
                                        kv_ptr,
                                        st.mla_ol.ptr(),
                                        cur_pos,
                                        st.max_ctx,
                                        st.max_ctx,
                                        m,
                                        self.cfg.mla_heads,
                                        self.cfg.kv_lora,
                                        scale,
                                        0,
                                        0,
                                    )?;
                                }
                                if let Some(t) = dt4 { self.compute_stream.synchronize()?; td_mla_att += t.elapsed().as_secs_f64(); }
                            }
                            let dt5 = if do_detail { Some(Instant::now()) } else { None };
                            self.glm.mla_expand_v(
                                &self.compute_stream,
                                st.mla_ol.ptr(),
                                w.wv.ptr(),
                                st.mla_vn.ptr(),
                                m,
                                self.cfg.mla_heads,
                                self.cfg.dv,
                                self.cfg.kv_lora,
                            )?;
                            if let Some(t) = dt5 { self.compute_stream.synchronize()?; td_mla_absexp += t.elapsed().as_secs_f64(); }
                            let dt6 = if do_detail { Some(Instant::now()) } else { None };
                            w.o_proj.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.mla_vn.ptr(),
                                self.cfg.mla_heads * self.cfg.dv,
                                st.branch.ptr(),
                                d,
                                m,
                                true,
                            )?;
                            if let Some(t) = dt6 { self.compute_stream.synchronize()?; td_mla_q4 += t.elapsed().as_secs_f64(); }
                        }
                    }
                    let dt7 = if do_detail { Some(Instant::now()) } else { None };
                    self.glm.hc_post(
                        &self.compute_stream,
                        x_ptr,
                        st.branch.ptr(),
                        st.post.ptr(),
                        st.comb.ptr(),
                        m,
                        d,
                    )?;
                    if let Some(t) = dt7 { self.compute_stream.synchronize()?; td_hc += t.elapsed().as_secs_f64(); }
                    r0 += m;
                }
            }
            if let Some(t0) = tp0 {
                self.compute_stream.synchronize()?;
                t_attn += t0.elapsed().as_secs_f64();
            }

            if let Some(p) = &mut probe {
                p.mixer(self.probe_hidden(st, last_x)?);
            }
            // --- B. FFN / Expert-Major Streaming MoE Sublayer ---
            {
                let layer = &self.layers[l];
                match &layer.ffn {
                    FfnWeights::Dense(m_ffn) => {
                        let mut r0 = 0usize;
                        while r0 < rows {
                            let m = (rows - r0).min(micro);
                            let x_ptr = pf.x.at(r0 * s * d * 2);
                            self.glm.hc_pre(
                                &self.compute_stream,
                                x_ptr,
                                layer.ffn_hc.fn_w.ptr(),
                                st.hc_part.ptr(),
                                layer.ffn_hc.base.ptr(),
                                layer.ffn_hc.scale.ptr(),
                                layer.post_norm.ptr(),
                                st.normed.ptr(),
                                st.post.ptr(),
                                st.comb.ptr(),
                                m,
                                d,
                                self.cfg.rms_eps,
                                self.cfg.hc_eps,
                                self.cfg.hc_sinkhorn_iters,
                            )?;
                            m_ffn.gate.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.normed.ptr(),
                                d,
                                st.mlp_g.ptr(),
                                self.cfg.dense_inter,
                                m,
                                false,
                            )?;
                            m_ffn.up.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.normed.ptr(),
                                d,
                                st.mlp_u.ptr(),
                                self.cfg.dense_inter,
                                m,
                                false,
                            )?;
                            self.lin.swiglu_bf16(
                                &self.compute_stream,
                                st.mlp_g.ptr(),
                                st.mlp_u.ptr(),
                                st.mlp_act.ptr(),
                                m,
                                self.cfg.dense_inter,
                                self.cfg.swiglu_limit,
                            )?;
                            m_ffn.down.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.mlp_act.ptr(),
                                self.cfg.dense_inter,
                                st.branch.ptr(),
                                d,
                                m,
                                true,
                            )?;
                            self.glm.hc_post(
                                &self.compute_stream,
                                x_ptr,
                                st.branch.ptr(),
                                st.post.ptr(),
                                st.comb.ptr(),
                                m,
                                d,
                            )?;
                            r0 += m;
                        }
                    }
                    FfnWeights::Moe(m_moe) => {
                        let moe_idx = m_moe.moe_idx;
                        let base_key = moe_idx * e_cnt;
                        let tb1 = if do_prof { Some(Instant::now()) } else { None };

                        // B1. Micro-batched hc_pre -> pf.normed/post/comb + exact router -> pf.d_picks/d_wts
                        //     + shared expert directly initializing pf.branch[0..rows, D]!
                        let mut r0 = 0usize;
                        while r0 < rows {
                            let m = (rows - r0).min(micro);
                            let x_ptr = pf.x.at(r0 * s * d * 2);
                            let norm_ptr = pf.normed.at(r0 * d * 2);
                            let post_ptr = pf.post.at(r0 * s * 4);
                            let comb_ptr = pf.comb.at(r0 * s * s * 4);
                            let branch_ptr = pf.branch.at(r0 * d * 4);
                            self.glm.hc_pre(
                                &self.compute_stream,
                                x_ptr,
                                layer.ffn_hc.fn_w.ptr(),
                                st.hc_part.ptr(),
                                layer.ffn_hc.base.ptr(),
                                layer.ffn_hc.scale.ptr(),
                                layer.post_norm.ptr(),
                                norm_ptr,
                                post_ptr,
                                comb_ptr,
                                m,
                                d,
                                self.cfg.rms_eps,
                                self.cfg.hc_eps,
                                self.cfg.hc_sinkhorn_iters,
                            )?;
                            self.lin.linear_bf16(
                                &self.compute_stream,
                                norm_ptr,
                                d,
                                m_moe.router.ptr(),
                                st.router_logits.ptr(),
                                e_cnt,
                                m,
                                e_cnt,
                                d,
                                true,
                            )?;
                            if r0 + m == rows && let Some(p) = &mut probe {
                                p.router(&self.compute_stream, st.router_logits.at((m - 1) * e_cnt * 4))?;
                            }
                            self.router_remap.sigmoid_topk_residency(
                                &self.compute_stream,
                                st.router_logits.ptr(),
                                m_moe.bias.ptr(),
                                pf.d_picks.at(r0 * slots * 4),
                                pf.d_wts.at(r0 * slots * 4),
                                m as i32,
                                e_cnt as i32,
                                self.cfg.top_k as i32,
                                self.cfg.routed_scale,
                                0.0,
                                self.cfg.top_k as i32,
                                e_cnt as i32,
                                0,
                                0.0,
                                self.cfg.top_k as i32,
                            )?;
                            // Shared expert writes directly into pf.branch (slot weight == 1.0!)
                            m_moe.shared_gu.apply(
                                &self.lin,
                                &self.compute_stream,
                                norm_ptr,
                                d,
                                st.mlp_g.ptr(),
                                2 * self.cfg.shared_inter,
                                m,
                                false,
                            )?;
                            self.lin.swiglu_split_bf16(
                                &self.compute_stream,
                                st.mlp_g.ptr(),
                                st.mlp_act.ptr(),
                                m,
                                self.cfg.shared_inter,
                                self.cfg.swiglu_limit,
                            )?;
                            if let Some(p) = moe {
                                p.shared(&self.compute_stream, st.mlp_act.ptr(), moe_idx, r0, m)?;
                            }
                            m_moe.shared_down.apply(
                                &self.lin,
                                &self.compute_stream,
                                st.mlp_act.ptr(),
                                self.cfg.shared_inter,
                                branch_ptr,
                                d,
                                m,
                                true,
                            )?;
                            r0 += m;
                        }

                        // B2. Copy tiny [rows, 9] picks & weights to pinned host RAM and wait ONLY for them
                        unsafe {
                            self.compute_stream.dtoh_async(
                                pf.h_picks.as_mut_ptr(),
                                pf.d_picks.ptr(),
                                rows * slots * 4,
                            )?;
                            self.compute_stream.dtoh_async(
                                pf.h_wts.as_mut_ptr(),
                                pf.d_wts.ptr(),
                                rows * slots * 4,
                            )?;
                        }
                        self.picks_ready.record(&self.compute_stream)?;
                        self.picks_ready.synchronize()?;
                        if let Some(t0) = tb1 {
                            t_b1 += t0.elapsed().as_secs_f64();
                        }

                        // B3. Group all (rows * top_k) token assignments by local expert ID (0..288)
                        for v in &mut pf.exp_tokens {
                            v.clear();
                        }
                        {
                            let hp = &pf.h_picks.as_i32_mut()[..rows * slots];
                            let hw = &pf.h_wts.as_f32_mut()[..rows * slots];
                            if let Some(dir) = &self.reap_trace_dir {
                                let mut hidden = vec![0u16; rows * d];
                                unsafe {
                                    self.compute_stream.dtoh_async(hidden.as_mut_ptr().cast(), pf.normed.ptr(), rows * d * 2)?;
                                }
                                self.compute_stream.synchronize()?;
                                // The last slot per row is the shared expert.
                                let k = self.cfg.top_k;
                                let ids: Vec<_> = hp.chunks_exact(slots).flat_map(|r| &r[..k]).copied().collect();
                                let weights: Vec<_> = hw.chunks_exact(slots).flat_map(|r| &r[..k]).copied().collect();
                                let mut file = std::fs::OpenOptions::new().create(true).append(true)
                                    .open(dir.join(format!("layer_{moe_idx:02}.bin")))?;
                                m3tis_format::reap::write_trace_frame(&mut file, moe_idx, d, k, &hidden, &ids, &weights)?;
                            }
                            let keep_zero_w = self.reap_profile.is_some();
                            for r in 0..rows {
                                for k_rank in 0..self.cfg.top_k {
                                    let p = hp[r * slots + k_rank];
                                    if p >= 0 && (p as usize) < e_cnt {
                                        let w = hw[r * slots + k_rank];
                                        if w != 0.0 || keep_zero_w {
                                            let le = p as usize;
                                            pf.exp_tokens[le].push((r as i32, w));
                                            self.pool.expert_hits[base_key + le] += 1;
                                        }
                                    }
                                }
                            }
                        }

                        pf.vram_list.clear();
                        pf.vram_scale_pairs.clear();
                        pf.ram_list.clear();
                        pf.nvme_list.clear();
                        for le in 0..e_cnt {
                            if pf.exp_tokens[le].is_empty() {
                                continue;
                            }
                            let gkey = base_key + le;
                            if let Some(vslot) = self.pool.vram_cache.peek(gkey) {
                                pf.vram_list.push((le, vslot));
                                pf.vram_scale_pairs.push((gkey, vslot));
                            } else if self.pool.ram_cache.peek(gkey).is_some() {
                                pf.ram_list.push((le, gkey));
                            } else {
                                let pack_off = self.pool.catalog.entries[gkey].components[0].offset;
                                pf.nvme_list.push((pack_off, le, gkey));
                            }
                        }
                        // Sort cold NVMe experts in STRICT ASCENDING PACK-FILE OFFSET ORDER (~6.8 GB/s sequential!)
                        pf.nvme_list.sort_unstable_by_key(|&(off, _, _)| off);

                        // B4. CONCURRENT 3-TIER DOUBLE-BUFFERED WAVE PIPELINE (ZERO CACHE EVICTION!)
                        let n_nvme = pf.nvme_list.len();
                        let n_nvme_waves = (n_nvme + PF_WAVE_SLOTS - 1) / PF_WAVE_SLOTS;
                        let mut wave_gkeys = [0usize; PF_WAVE_SLOTS];
                        let mut wave_pairs = [(0usize, 0usize); PF_WAVE_SLOTS];

                        // When NOT using Layer-Ahead (short prompts < 384 rows), kick off NVMe Wave 0 immediately!
                        if !use_layer_ahead && n_nvme_waves > 0 {
                            let w0_end = PF_WAVE_SLOTS.min(n_nvme);
                            for i in 0..w0_end {
                                wave_gkeys[i] = pf.nvme_list[i].2;
                            }
                            self.pool.pf_submit_nvme_wave(0, &wave_gkeys[..w0_end])?;
                        }

                        // Tier-1 VRAM hits: ZERO I/O, ZERO PCIe, execute directly from vram_slabs!
                        let tv0 = if do_prof { Some(Instant::now()) } else { None };
                        n_vram_tot += pf.vram_list.len();
                        n_ram_tot += pf.ram_list.len();
                        n_nvme_tot += n_nvme;
                        if !pf.vram_list.is_empty() {
                            self.pool.record_pf_vram_hits(pf.vram_list.len());
                            self.pool.pf_sync_vram_scales(
                                &self.compute_stream,
                                &pf.vram_scale_pairs,
                                &mut self.scales,
                            )?;
                            let vram_items = std::mem::take(&mut pf.vram_list);
                            let res = Self::emit_prefill_waves(
                                &self.ctx,
                                &self.exl3,
                                &self.compute_stream,
                                &vram_view,
                                pf,
                                pf.normed.ptr(),
                                pf.branch.ptr(),
                                d,
                                base_key,
                                &vram_items,
                                self.reap_profile.as_mut(),
                            );
                            pf.vram_list = vram_items;
                            res?;
                        }
                        if let Some(t0) = tv0 {
                            self.compute_stream.synchronize()?;
                            t_vram += t0.elapsed().as_secs_f64();
                        }

                        if use_layer_ahead {
                            // Milestone 6 Layer-Ahead Path:
                            // Background `m3tis-nvme-ahead` thread is ALREADY streaming Layers 3..44 at 6.8 GB/s!
                            // 1. Stream all Tier-2 RAM hits via double-buffered 23.5 GB/s PCIe HtoD
                            let n_ram = pf.ram_list.len();
                            let mut r_idx = 0usize;
                            let mut r_wave = 0usize;
                            let tr0 = if do_prof { Some(Instant::now()) } else { None };
                            while r_idx < n_ram {
                                let r_end = (r_idx + PF_WAVE_SLOTS).min(n_ram);
                                let cnt = r_end - r_idx;
                                let buf = r_wave & 1;
                                let slot_base = buf * PF_WAVE_SLOTS;
                                for i in 0..cnt {
                                    let (le, gkey) = pf.ram_list[r_idx + i];
                                    wave_gkeys[i] = gkey;
                                    wave_pairs[i] = (le, slot_base + i);
                                }
                                self.pool.pf_stage_htod_wave(
                                    &self.compute_stream,
                                    buf,
                                    &wave_gkeys[..cnt],
                                    true,
                                    &self.scales,
                                )?;
                                Self::emit_prefill_waves(
                                    &self.ctx,
                                    &self.exl3,
                                    &self.compute_stream,
                                    &stage_view,
                                    pf,
                                    pf.normed.ptr(),
                                    pf.branch.ptr(),
                                    d,
                                    base_key,
                                    &wave_pairs[..cnt],
                                    self.reap_profile.as_mut(),
                                )?;
                                self.pool.pf_mark_wave_compute_done(&self.compute_stream, buf)?;
                                r_idx = r_end;
                                r_wave += 1;
                            }
                            if let Some(t0) = tr0 {
                                t_ram += t0.elapsed().as_secs_f64();
                            }

                            // 2. Stream Tier-3 cold experts straight from LayerAheadStreamer pinned RAM ring (0 NVMe wait when ahead!)
                            let mut wave_ahead = [(0usize, 0usize); PF_WAVE_SLOTS];
                            let mut buf_release = [0usize; 2];
                            for w in 0..n_nvme_waves {
                                let cur_buf = w & 1;
                                let w_start = w * PF_WAVE_SLOTS;
                                let w_end = (w_start + PF_WAVE_SLOTS).min(n_nvme);
                                let cnt = w_end - w_start;
                                let slot_base = cur_buf * PF_WAVE_SLOTS;
                                let mut max_pidx = 0usize;
                                for i in 0..cnt {
                                    let (_, le, gkey) = pf.nvme_list[w_start + i];
                                    let pidx = pf.ahead_key_to_pidx[gkey];
                                    debug_assert!(pidx >= 0, "cold expert missing from layer-ahead plan");
                                    let pu = pidx as usize;
                                    if pu > max_pidx {
                                        max_pidx = pu;
                                    }
                                    wave_ahead[i] = (gkey, pu);
                                    wave_pairs[i] = (le, slot_base + i);
                                }
                                let tio0 = if do_prof { Some(Instant::now()) } else { None };
                                self.pool.ahead.as_ref().unwrap().wait_ready(max_pidx)?;
                                if let Some(t0) = tio0 {
                                    t_nvme_io += t0.elapsed().as_secs_f64();
                                }

                                let tg0 = if do_prof { Some(Instant::now()) } else { None };
                                let rel = if buf_release[cur_buf] > 0 {
                                    Some(buf_release[cur_buf])
                                } else {
                                    None
                                };
                                self.pool.pf_stage_htod_from_ahead(
                                    &self.compute_stream,
                                    cur_buf,
                                    &wave_ahead[..cnt],
                                    &self.scales,
                                    rel,
                                )?;
                                buf_release[cur_buf] = max_pidx + 1;
                                Self::emit_prefill_waves(
                                    &self.ctx,
                                    &self.exl3,
                                    &self.compute_stream,
                                    &stage_view,
                                    pf,
                                    pf.normed.ptr(),
                                    pf.branch.ptr(),
                                    d,
                                    base_key,
                                    &wave_pairs[..cnt],
                                    self.reap_profile.as_mut(),
                                )?;
                                self.pool.pf_mark_wave_compute_done(&self.compute_stream, cur_buf)?;
                                if let Some(t0) = tg0 {
                                    t_nvme_gpu += t0.elapsed().as_secs_f64();
                                }
                            }
                            // Release any remaining ring slots of this layer immediately for Layer l+2!
                            self.pool.pf_sync_copies_and_release_ahead(pf.ahead_layer_end[moe_idx])?;
                        } else {
                            // On-demand path (short prompts < 384 rows): interleave Tier-2 RAM behind NVMe waves!
                            let n_ram = pf.ram_list.len();
                            let mut r_idx = 0usize;
                            let mut r_wave = 0usize;
                            let mut run_ram_waves = |pool: &mut TieredExpertPool,
                                                     scales: &Exl3ScaleBank,
                                                     pf_ref: &mut PfState,
                                                     reap_prof: &mut Option<m3tis_format::reap::ReapProfile>,
                                                     max_waves: usize,
                                                     t_ram_acc: &mut f64|
                             -> Result<(), Box<dyn Error>> {
                                let mut rg = [0usize; PF_WAVE_SLOTS];
                                let mut rp = [(0usize, 0usize); PF_WAVE_SLOTS];
                                let mut done = 0usize;
                                while r_idx < n_ram && done < max_waves {
                                    let trw = if do_prof { Some(Instant::now()) } else { None };
                                    let r_end = (r_idx + PF_WAVE_SLOTS).min(n_ram);
                                    let cnt = r_end - r_idx;
                                    let buf = r_wave & 1;
                                    let slot_base = buf * PF_WAVE_SLOTS;
                                    for i in 0..cnt {
                                        let (le, gkey) = pf_ref.ram_list[r_idx + i];
                                        rg[i] = gkey;
                                        rp[i] = (le, slot_base + i);
                                    }
                                    pool.pf_stage_htod_wave(
                                        &self.compute_stream,
                                        buf,
                                        &rg[..cnt],
                                        true,
                                        scales,
                                    )?;
                                    Self::emit_prefill_waves(
                                        &self.ctx,
                                        &self.exl3,
                                        &self.compute_stream,
                                        &stage_view,
                                        pf_ref,
                                        pf_ref.normed.ptr(),
                                        pf_ref.branch.ptr(),
                                        d,
                                        base_key,
                                        &rp[..cnt],
                                        reap_prof.as_mut(),
                                    )?;
                                    pool.pf_mark_wave_compute_done(&self.compute_stream, buf)?;
                                    if let Some(t0) = trw {
                                        *t_ram_acc += t0.elapsed().as_secs_f64();
                                    }
                                    r_idx = r_end;
                                    r_wave += 1;
                                    done += 1;
                                }
                                Ok(())
                            };

                            if n_nvme_waves > 0 {
                                run_ram_waves(&mut self.pool, &self.scales, pf, &mut self.reap_profile, 2, &mut t_ram)?;
                            }

                            for w in 0..n_nvme_waves {
                                let cur_buf = w & 1;
                                let next_buf = 1 - cur_buf;
                                let w_start = w * PF_WAVE_SLOTS;
                                let w_end = (w_start + PF_WAVE_SLOTS).min(n_nvme);
                                let cnt = w_end - w_start;

                                let tio0 = if do_prof { Some(Instant::now()) } else { None };
                                self.pool.pf_reap_nvme_wave()?;

                                if w + 1 < n_nvme_waves {
                                    let nw_start = (w + 1) * PF_WAVE_SLOTS;
                                    let nw_end = (nw_start + PF_WAVE_SLOTS).min(n_nvme);
                                    let ncnt = nw_end - nw_start;
                                    for i in 0..ncnt {
                                        wave_gkeys[i] = pf.nvme_list[nw_start + i].2;
                                    }
                                    self.pool.pf_submit_nvme_wave(next_buf, &wave_gkeys[..ncnt])?;
                                }
                                if let Some(t0) = tio0 {
                                    t_nvme_io += t0.elapsed().as_secs_f64();
                                }

                                let tg0 = if do_prof { Some(Instant::now()) } else { None };
                                let slot_base = cur_buf * PF_WAVE_SLOTS;
                                for i in 0..cnt {
                                    let (_, le, gkey) = pf.nvme_list[w_start + i];
                                    wave_gkeys[i] = gkey;
                                    wave_pairs[i] = (le, slot_base + i);
                                }
                                self.pool.pf_stage_htod_wave(
                                    &self.compute_stream,
                                    cur_buf,
                                    &wave_gkeys[..cnt],
                                    false,
                                    &self.scales,
                                )?;
                                Self::emit_prefill_waves(
                                    &self.ctx,
                                    &self.exl3,
                                    &self.compute_stream,
                                    &stage_view,
                                    pf,
                                    pf.normed.ptr(),
                                    pf.branch.ptr(),
                                    d,
                                    base_key,
                                    &wave_pairs[..cnt],
                                    self.reap_profile.as_mut(),
                                )?;
                                self.pool.pf_mark_wave_compute_done(&self.compute_stream, cur_buf)?;
                                if let Some(t0) = tg0 {
                                    t_nvme_gpu += t0.elapsed().as_secs_f64();
                                }

                                if w + 1 < n_nvme_waves {
                                    run_ram_waves(&mut self.pool, &self.scales, pf, &mut self.reap_profile, 2, &mut t_ram)?;
                                }
                            }

                            run_ram_waves(&mut self.pool, &self.scales, pf, &mut self.reap_profile, usize::MAX, &mut t_ram)?;
                        }

                        // B5. Apply mHC post update over pf.x + accumulated pf.branch
                        if let Some(p) = moe {
                            p.branch(&self.compute_stream, pf.branch.ptr(), moe_idx, rows)?;
                        }
                        let tp5 = if do_prof { Some(Instant::now()) } else { None };
                        self.glm.hc_post(
                            &self.compute_stream,
                            pf.x.ptr(),
                            pf.branch.ptr(),
                            pf.post.ptr(),
                            pf.comb.ptr(),
                            rows,
                            d,
                        )?;
                        if let Some(t0) = tp5 {
                            self.compute_stream.synchronize()?;
                            t_post += t0.elapsed().as_secs_f64();
                        }
                    }
                }
            }

            if let Some(p) = &mut probe {
                p.state(self.probe_hidden(st, last_x)?);
            }
            // Capture DFlash2 target taps (mean of 4 streams -> pinned host RAM, 0 extra GPU VRAM!)
            if capture_taps {
                if let Some(slot) = tap_slot_for_layer(l) {
                    if let Some(ref mut tap_layers) = pf.h_taps_layers {
                        self.glm.stream_mean_bf16(
                            &self.compute_stream,
                            pf.x.ptr(),
                            pf.normed.ptr(),
                            rows,
                            d,
                            s,
                        )?;
                        unsafe {
                            self.compute_stream.dtoh_async(
                                tap_layers[slot as usize].as_mut_ptr(),
                                pf.normed.ptr(),
                                rows * row_bytes,
                            )?;
                        }
                    }
                }
            }
        }

        if let Some(p) = moe {
            p.end_chunk(&self.glm, &self.compute_stream, pf.x.ptr(), pf.normed.ptr(), rows, s)?;
        }
        st.pos += rows;
        st.live_tokens.extend_from_slice(tokens);
        self.pool.pf_end()?;
        if let Some(ref mut prof) = self.reap_profile {
            prof.add_tokens(rows as u64);
        }

        // 3. Ingest DFlash2 target taps in micro-batches (100% bit-exact KV rings!)
        if capture_taps {
            self.compute_stream.synchronize()?;
            if let (Some(dr), Some(ref tap_layers), Some(ref mut tap_micro)) = (
                self.drafter.as_mut(),
                pf.h_taps_layers.as_ref(),
                pf.h_taps_micro.as_mut(),
            ) {
                let mut r0 = 0usize;
                while r0 < rows {
                    let m = (rows - r0).min(micro);
                    let dst = tap_micro.as_mut_slice();
                    for r in 0..m {
                        for sl in 0..5 {
                            let src = &tap_layers[sl].as_slice()[(r0 + r) * row_bytes..(r0 + r + 1) * row_bytes];
                            let d_off = (r * 5 + sl) * row_bytes;
                            dst[d_off..d_off + row_bytes].copy_from_slice(src);
                        }
                    }
                    unsafe {
                        self.compute_stream.htod_async(
                            st.taps_buf.ptr(),
                            tap_micro.as_ptr(),
                            m * 5 * row_bytes,
                        )?;
                    }
                    dr.ingest(
                        &self.compute_stream,
                        &self.lin,
                        &self.glm,
                        st.taps_buf.ptr(),
                        pos0 + r0,
                        m,
                    )?;
                    self.compute_stream.synchronize()?;
                    r0 += m;
                }
            }
        }

        // 4. Final logits on the LAST token row (if last super-batch)
        if compute_logits {
            self.glm.stream_mean_bf16(
                &self.compute_stream,
                last_x,
                st.final_hidden.ptr(),
                1,
                d,
                s,
            )?;
            self.glm.rmsnorm_bf16(
                &self.compute_stream,
                st.final_hidden.ptr(),
                d,
                self.final_norm.ptr(),
                st.final_normed.ptr(),
                d,
                1,
                d,
                self.cfg.rms_eps,
            )?;
            self.lm_head.apply(
                &self.lin,
                &self.compute_stream,
                st.final_normed.ptr(),
                d,
                st.d_logits.ptr(),
                self.cfg.vocab,
                1,
                true,
            )?;
            unsafe {
                self.compute_stream.dtoh_async(
                    st.h_logits.as_mut_ptr(),
                    st.d_logits.ptr(),
                    self.cfg.vocab * 4,
                )?;
            }
        }
        self.compute_stream.synchronize()?;
        if let Some(mut p) = probe {
            p.moe = moe.take();
            p.finish(&self.compute_stream, st.final_normed.ptr(),
                &st.h_logits.as_f32_mut()[..self.cfg.vocab], st.pos)?;
        }
        if do_prof {
            eprintln!(
                "  [pf-profile rows={rows}] attn={t_attn:.2}s b1={t_b1:.2}s vram={t_vram:.2}s({n_vram_tot}) ram={t_ram:.2}s({n_ram_tot}) nvme_io={t_nvme_io:.2}s nvme_gpu={t_nvme_gpu:.2}s({n_nvme_tot}) post={t_post:.2}s"
            );
        }
        if do_detail {
            eprintln!(
                "  [pf-detail rows={rows}] hc={td_hc:.2}s kda_q4={td_kda_q4:.2}s kda_bf16={td_kda_bf16:.2}s kda_chain={td_kda_chain:.2}s mla_q4={td_mla_q4:.2}s mla_absexp={td_mla_absexp:.2}s mla_dsa={td_mla_dsa:.2}s mla_att={td_mla_att:.2}s"
            );
        }
        Ok(())
    }
    /// Tallies 42-layer hit stats, fires non-blocking background RAM->VRAM & NVMe->RAM warming
    /// (hidden behind DFlash2 + Dense Layers 0..2), and triggers 1 sync heal step if cold domain
    /// coverage drops below `opts.zero_stall_mass` on >= 6 layers.
    fn post_warp_zero_sync(
        &mut self,
        st: &mut Glm53State,
        rows: usize,
        is_verify: bool,
        opts: ForwardOpts,
    ) -> Result<(), Box<dyn Error>> {
        let moe_n = self.cfg.moe_layers();
        let e_cnt = self.cfg.num_experts;
        let slots = self.cfg.top_k + 1;
        let hp = &st.h_all_picks.as_i32_mut()[..moe_n * rows * slots];
        let hw = &st.h_all_wts.as_f32_mut()[..moe_n * rows * slots];

        st.warp_missing.clear();
        let mut low_cov_layers = 0usize;
        for ml in 0..moe_n {
            let base_key = ml * e_cnt;
            let l_off = ml * rows * slots;
            let mut layer_low = false;
            st.active_keys.clear();
            for r in 0..rows {
                let mut total_w = 0.0f32;
                let mut cov_w = 0.0f32;
                for k_rank in 0..self.cfg.top_k {
                    let p = hp[l_off + r * slots + k_rank];
                    if p >= 0 && (p as usize) < e_cnt {
                        let gk = base_key + (p as usize);
                        let w = hw[l_off + r * slots + k_rank].max(0.0);
                        self.pool.expert_hits[gk] += 1;
                        total_w += w;
                        let in_vram = self.pool.vram_cache.peek(gk).is_some();
                        if in_vram {
                            cov_w += w;
                        } else {
                            if let Some(entry) = st.warp_missing.iter_mut().find(|x| x.0 == gk) {
                                entry.1 += w;
                            } else {
                                st.warp_missing.push((gk, w));
                            }
                        }
                        if !st.active_keys.contains(&gk) {
                            st.active_keys.push(gk);
                            if in_vram {
                                self.pool.vram_cache.touch_hit(gk);
                                self.pool.stats.vram_hits += 1;
                            } else {
                                self.pool.stats.vram_misses += 1;
                                self.pool.stats.nvme_tail_skipped += 1;
                            }
                        }
                    }
                }
                if total_w > 0.0 && cov_w < opts.zero_stall_mass * total_w {
                    layer_low = true;
                }
            }
            if layer_low {
                low_cov_layers += 1;
            }
        }

        if low_cov_layers >= 6 && !st.warp_missing.is_empty() {
            st.warp_heal_steps = 1;
        }
        if !st.warp_missing.is_empty() {
            // Opt-in `--zero-stall` background VRAM promotion evicts without DtoH writeback,
            // so disarm exclusive VRAM ∪ RAM mode cleanly before promoting.
            self.all_experts_in_vram_plus_ram = false;
            st.warp_missing.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            st.spec_keys.clear();
            for &(gk, _) in st.warp_missing.iter().take(48) {
                st.spec_keys.push(gk);
            }
            let max_ram_prom = if is_verify { 14 } else { 6 };
            let _ = self
                .pool
                .promote_async_background(&st.spec_keys, max_ram_prom, 8, &mut self.scales)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn f32_to_bf16(x: f32) -> u16 {
        let bits = x.to_bits();
        let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        (round >> 16) as u16
    }

    fn next_rand(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as i32) as f32 / (i32::MAX as f32)
    }

    fn mk_bf16(len: usize, seed: &mut u64, scale: f32, bias: f32) -> Vec<u16> {
        (0..len)
            .map(|_| f32_to_bf16(next_rand(seed) * scale + bias))
            .collect()
    }

    fn mk_f32(len: usize, seed: &mut u64, scale: f32, bias: f32) -> Vec<f32> {
        (0..len).map(|_| next_rand(seed) * scale + bias).collect()
    }

    fn upload_u16(ctx: &Arc<CudaContext>, stream: &Stream, data: &[u16]) -> DeviceBuf {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
        let buf = ctx.alloc_device(bytes.len()).unwrap();
        unsafe { stream.htod_async(buf.ptr(), bytes.as_ptr(), bytes.len()).unwrap() };
        stream.synchronize().unwrap();
        buf
    }

    fn upload_f32(ctx: &Arc<CudaContext>, stream: &Stream, data: &[f32]) -> DeviceBuf {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        let buf = ctx.alloc_device(bytes.len()).unwrap();
        unsafe { stream.htod_async(buf.ptr(), bytes.as_ptr(), bytes.len()).unwrap() };
        stream.synchronize().unwrap();
        buf
    }

    fn mk_q4(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        lin: &LinearKernels,
        n: usize,
        k: usize,
        seed: &mut u64,
        scale: f32,
    ) -> LinearWeight {
        let w = mk_bf16(n * k, seed, scale, 0.0);
        let d_raw = upload_u16(ctx, stream, &w);
        let q4 = lin.pack_bf16_to_q4(ctx, stream, d_raw.ptr(), n, k).unwrap();
        stream.synchronize().unwrap();
        LinearWeight::Q4(q4)
    }

    fn download_bytes(stream: &Stream, buf: &DeviceBuf) -> Vec<u8> {
        let mut out = vec![0u8; buf.len()];
        unsafe {
            stream.dtoh_async(out.as_mut_ptr(), buf.ptr(), out.len()).unwrap();
        }
        stream.synchronize().unwrap();
        out
    }

    fn write_synthetic_pack(
        path: &Path,
        moe_layers: usize,
        num_experts: usize,
        dims: usize,
        inter: usize,
        seed: &mut u64,
    ) {
        let comp_bytes = (dims * inter * 3) / 8; // 3-bit EXL3 (k2=6) trellis
        assert_eq!(comp_bytes % m3tis_format::SECTOR_BYTES, 0);
        let mut f = std::fs::File::create(path).unwrap();
        let mut hdr = vec![0u8; m3tis_format::SECTOR_BYTES];
        hdr[0..8].copy_from_slice(m3tis_format::MAGIC_V1);
        hdr[8..12].copy_from_slice(&(moe_layers as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(num_experts as u32).to_le_bytes());
        for i in 0..3 {
            let off = 16 + i * 8;
            hdr[off..off + 8].copy_from_slice(&(comp_bytes as u64).to_le_bytes());
            let loff = 40 + i * 8;
            hdr[loff..loff + 8].copy_from_slice(&(comp_bytes as u64).to_le_bytes());
        }
        f.write_all(&hdr).unwrap();

        let total_experts = moe_layers * num_experts;
        let mut buf = vec![0u8; comp_bytes];
        for _ in 0..total_experts * 3 {
            for chunk in buf.chunks_exact_mut(8) {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                chunk.copy_from_slice(&seed.to_le_bytes());
            }
            f.write_all(&buf).unwrap();
        }
        f.flush().unwrap();
    }

    fn build_synthetic_model(ctx: &Arc<CudaContext>) -> (Glm53Model, TempFileGuard) {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let uid = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pack_path = std::env::temp_dir().join(format!(
            "m3tis_glm53_graph_test_{}_{}.m3tis",
            std::process::id(),
            uid
        ));
        let guard = TempFileGuard(pack_path.clone());

        let cfg = Glm53Config {
            num_layers: 6, // 0,1,2: Dense+KDA (Graph A); 3: MoE+MLA+DSA, 4: MoE+KDA, 5: MoE+KDA+tap0 (Graph B)
            hidden: 256,
            vocab: 256,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_sinkhorn_iters: 20,
            rms_eps: 1e-5,
            kda_heads: 4,
            kda_dim: 128,
            kda_lower: -5.0,
            mla_heads: 8,
            q_lora: 128,
            kv_lora: 512,
            qk_nope: 64,
            dv: 64,
            dense_inter: 256,
            moe_inter: 256,
            shared_inter: 128, // The packed gate/up pair shares the dense_inter-wide scratch.
            num_experts: 16,
            top_k: 4,
            routed_scale: 2.5,
            swiglu_limit: 10.0,
            eos_tokens: [253, 254, 255],
        };

        let mut seed = 0x51a7_9135_cafe_u64;
        write_synthetic_pack(
            &pack_path,
            cfg.moe_layers(),
            cfg.num_experts,
            cfg.hidden,
            cfg.moe_inter,
            &mut seed,
        );

        let compute_stream = ctx.stream().unwrap();
        let picks_ready = ctx.event().unwrap();
        let lin = LinearKernels::load(ctx).unwrap();
        let glm = GlmOpsKernels::load(ctx).unwrap();
        let dice = DiceOpsKernels::load(ctx).unwrap();
        let router_remap = RouterRemapKernels::load(ctx).unwrap();
        let exl3 = Exl3MoeKernels::load(ctx).unwrap();

        let mut embed_host = ctx.alloc_pinned(cfg.vocab * cfg.hidden * 2).unwrap();
        let emb_u16 = mk_bf16(cfg.vocab * cfg.hidden, &mut seed, 0.25, 0.0);
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_u16.as_ptr() as *const u8, emb_u16.len() * 2)
        };
        embed_host.as_mut_slice().copy_from_slice(emb_bytes);

        let final_norm = upload_u16(ctx, &compute_stream, &mk_bf16(cfg.hidden, &mut seed, 0.05, 1.0));
        let lm_head = mk_q4(ctx, &compute_stream, &lin, cfg.vocab, cfg.hidden, &mut seed, 0.06);

        let mk_hc = |seed: &mut u64| -> HcWeights {
            let mut base = vec![0.0f32; 24];
            for i in 0..4 {
                base[8 + i * 4 + i] = 1.0;
            }
            HcWeights {
                fn_w: upload_u16(ctx, &compute_stream, &mk_bf16(24 * cfg.hc_mult * cfg.hidden, seed, 0.02, 0.0)),
                base: upload_f32(ctx, &compute_stream, &base),
                scale: upload_f32(ctx, &compute_stream, &[0.1, 0.1, 0.1]),
            }
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut kda_idx = 0usize;
        let mut mla_idx = 0usize;
        let mut moe_idx = 0usize;
        let n_kda = cfg.kda_heads * cfg.kda_dim;

        for l in 0..cfg.num_layers {
            let attn_hc = mk_hc(&mut seed);
            let ffn_hc = mk_hc(&mut seed);
            let in_norm = upload_u16(ctx, &compute_stream, &mk_bf16(cfg.hidden, &mut seed, 0.05, 1.0));
            let post_norm = upload_u16(ctx, &compute_stream, &mk_bf16(cfg.hidden, &mut seed, 0.05, 1.0));
            let mixer = if cfg.is_mla(l) {
                let idx = mla_idx;
                mla_idx += 1;
                let indexer = DsaIndexerWeights {
                    wk: upload_u16(ctx, &compute_stream, &mk_bf16(DSA_DIM * cfg.hidden, &mut seed, 0.04, 0.0)),
                    w_proj: upload_u16(ctx, &compute_stream, &mk_bf16(DSA_HEADS * cfg.hidden, &mut seed, 0.04, 0.0)),
                    gate: upload_u16(ctx, &compute_stream, &mk_bf16(DSA_DIM * cfg.hidden, &mut seed, 0.04, 0.0)),
                    k_norm_w: upload_u16(ctx, &compute_stream, &mk_bf16(DSA_DIM, &mut seed, 0.05, 1.0)),
                    k_norm_b: upload_u16(ctx, &compute_stream, &mk_bf16(DSA_DIM, &mut seed, 0.02, 0.0)),
                    ape: upload_u16(ctx, &compute_stream, &mk_bf16(DSA_KPOOL * DSA_DIM, &mut seed, 0.05, 0.0)),
                    wq_b: mk_q4(ctx, &compute_stream, &lin, DSA_HEADS * DSA_DIM, cfg.q_lora, &mut seed, 0.04),
                };
                MixerWeights::Mla {
                    idx,
                    w: MlaWeights {
                        q_a_proj: mk_q4(ctx, &compute_stream, &lin, cfg.q_lora, cfg.hidden, &mut seed, 0.04),
                        q_a_norm: upload_u16(ctx, &compute_stream, &mk_bf16(cfg.q_lora, &mut seed, 0.05, 1.0)),
                        q_b_proj: mk_q4(ctx, &compute_stream, &lin, cfg.mla_heads * cfg.qk_nope, cfg.q_lora, &mut seed, 0.04),
                        kv_a_proj: mk_q4(ctx, &compute_stream, &lin, cfg.kv_lora, cfg.hidden, &mut seed, 0.04),
                        kv_a_norm: upload_u16(ctx, &compute_stream, &mk_bf16(cfg.kv_lora, &mut seed, 0.05, 1.0)),
                        wk: upload_u16(ctx, &compute_stream, &mk_bf16(cfg.mla_heads * cfg.kv_lora * cfg.qk_nope, &mut seed, 0.03, 0.0)),
                        wv: upload_u16(ctx, &compute_stream, &mk_bf16(cfg.mla_heads * cfg.dv * cfg.kv_lora, &mut seed, 0.03, 0.0)),
                        o_proj: mk_q4(ctx, &compute_stream, &lin, cfg.hidden, cfg.mla_heads * cfg.dv, &mut seed, 0.04),
                        indexer: Some(indexer),
                    },
                }
            } else {
                let idx = kda_idx;
                kda_idx += 1;
                MixerWeights::Kda {
                    idx,
                    w: KdaWeights {
                        qkv_proj: mk_q4(ctx, &compute_stream, &lin, 3 * n_kda, cfg.hidden, &mut seed, 0.04),
                        fgb_proj: upload_u16(ctx, &compute_stream, &mk_bf16((2 * cfg.kda_dim + cfg.kda_heads) * cfg.hidden, &mut seed, 0.04, 0.0)),
                        f_b_proj: upload_u16(ctx, &compute_stream, &mk_bf16(n_kda * cfg.kda_dim, &mut seed, 0.04, 0.0)),
                        g_b_proj: upload_u16(ctx, &compute_stream, &mk_bf16(n_kda * cfg.kda_dim, &mut seed, 0.04, 0.0)),
                        o_proj: mk_q4(ctx, &compute_stream, &lin, cfg.hidden, n_kda, &mut seed, 0.04),
                        conv_w: upload_f32(ctx, &compute_stream, &mk_f32(cfg.kda_conv_c() * 4, &mut seed, 0.15, 0.0)),
                        a_log: upload_f32(ctx, &compute_stream, &mk_f32(cfg.kda_heads, &mut seed, 0.2, -1.2)),
                        dt_bias: upload_f32(ctx, &compute_stream, &mk_f32(n_kda, &mut seed, 0.1, 0.0)),
                        o_norm: upload_u16(ctx, &compute_stream, &mk_bf16(cfg.kda_dim, &mut seed, 0.05, 1.0)),
                    },
                }
            };

            let ffn = if cfg.is_moe(l) {
                let idx = moe_idx;
                moe_idx += 1;
                FfnWeights::Moe(MoeLayerWeights {
                    moe_idx: idx,
                    router: upload_u16(ctx, &compute_stream, &mk_bf16(cfg.num_experts * cfg.hidden, &mut seed, 0.08, 0.0)),
                    bias: upload_f32(ctx, &compute_stream, &mk_f32(cfg.num_experts, &mut seed, 0.05, 0.0)),
                    shared_gu: mk_q4(ctx, &compute_stream, &lin, 2 * cfg.shared_inter, cfg.hidden, &mut seed, 0.04),
                    shared_down: mk_q4(ctx, &compute_stream, &lin, cfg.hidden, cfg.shared_inter, &mut seed, 0.04),
                })
            } else {
                FfnWeights::Dense(DenseMlpWeights {
                    gate: mk_q4(ctx, &compute_stream, &lin, cfg.dense_inter, cfg.hidden, &mut seed, 0.04),
                    up: mk_q4(ctx, &compute_stream, &lin, cfg.dense_inter, cfg.hidden, &mut seed, 0.04),
                    down: mk_q4(ctx, &compute_stream, &lin, cfg.hidden, cfg.dense_inter, &mut seed, 0.04),
                })
            };

            layers.push(LayerWeights {
                attn_hc,
                ffn_hc,
                in_norm,
                post_norm,
                mixer,
                ffn,
            });
        }

        let mut pool = TieredExpertPool::open(
            ctx,
            &pack_path,
            0.05,
            0.05,
            EvictionPolicy::TwoQLfu,
            false,
        )
        .unwrap();
        let (exl3_ptr_tables, _) = pool.build_exl3_slot_tables(ctx, &compute_stream, 6).unwrap();

        let total_routed = cfg.moe_layers() * cfg.num_experts;
        let mut scales =
            Exl3ScaleBank::alloc(ctx, total_routed, pool.vram_slots(), cfg.hidden, cfg.moe_inter).unwrap();
        // Deterministic finite fp16 scale patterns (0.125, -0.125, 0.15625, -0.15625)
        let f16_pat: [u16; 4] = [0x3000, 0xb000, 0x3100, 0xb100];
        for gk in 0..total_routed {
            for s in 0..m3tis_cache::scales::NUM_SCALES {
                // SAFETY: ScaleBank was just allocated and no GPU upload or CPU reader has started yet.
                let dst = unsafe { scales.ram_scale_mut(s, gk) };
                for (j, chunk) in dst.chunks_exact_mut(2).enumerate() {
                    let bits = f16_pat[(gk + s + j) & 3];
                    chunk.copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
        let (prewarmed, _, _) = pool
            .prewarm_vram(&compute_stream, &mut scales, true, false)
            .unwrap();
        assert_eq!(prewarmed, total_routed, "all synthetic experts must fit in VRAM");
        compute_stream.synchronize().unwrap();

        let load_summary = LoadSummary {
            load_secs: 0.0,
            dense_vram_mib: 0.0,
            drafter_vram_mib: 0.0,
            state_vram_mib: 0.0,
            expert_vram_mib: 0.0,
            vram_slots: pool.vram_slots(),
            vram_hot_slots: pool.vram_slots(),
            vram_cold_slots: 0,
            ram_slots: pool.ram_cache.capacity(),
            ram_hot_slots: pool.ram_cache.capacity(),
            ram_cold_slots: 0,
            direct_io: pool.is_direct(),
            fixed_io: pool.is_registered_bufs(),
            prewarm_loaded: prewarmed,
            prewarm_ram_loaded: 0,
            prewarm_secs: 0.0,
        };

        let model = Glm53Model {
            dosa: None,
            patch_sha256: None,
            wsp_probe_dir: None,
            wsp_probe_moe_rows: 0,
            cfg,
            ctx: Arc::clone(ctx),
            compute_stream,
            picks_ready,
            lin,
            glm,
            dice,
            router_remap,
            exl3,
            embed_host,
            final_norm,
            lm_head,
            layers,
            drafter: None,
            prefix_cache: PrefixCache::with_disk(0, None),
            pool,
            scales,
            cpu_exl3: CpuExl3Engine::new(1),
            exl3_ptr_tables,
            load_summary,
            decode_prof: DecodeProf::default(),
            reap_trace_dir: None,
            reap_profile: None,
            all_experts_in_vram_plus_ram: false,
        };
        (model, guard)
    }

    fn assert_states_bit_exact(stream: &Stream, st_e: &Glm53State, st_g: &Glm53State, tag: &str) {
        assert_eq!(st_e.pos, st_g.pos, "{tag}: pos mismatch");
        assert_eq!(st_e.kda_cur, st_g.kda_cur, "{tag}: kda_cur mismatch");
        assert_eq!(st_e.live_tokens, st_g.live_tokens, "{tag}: live_tokens mismatch");
        assert_eq!(st_e.pending_verify, st_g.pending_verify, "{tag}: pending_verify mismatch");
        assert_eq!(
            download_bytes(stream, &st_e.kda_rec[0]),
            download_bytes(stream, &st_g.kda_rec[0]),
            "{tag}: kda_rec[0] mismatch"
        );
        assert_eq!(
            download_bytes(stream, &st_e.kda_rec[1]),
            download_bytes(stream, &st_g.kda_rec[1]),
            "{tag}: kda_rec[1] mismatch"
        );
        assert_eq!(
            download_bytes(stream, &st_e.kda_conv),
            download_bytes(stream, &st_g.kda_conv),
            "{tag}: kda_conv mismatch"
        );
        assert_eq!(
            download_bytes(stream, &st_e.mla_kv),
            download_bytes(stream, &st_g.mla_kv),
            "{tag}: mla_kv mismatch"
        );
        if let (Some(se), Some(sg)) = (&st_e.mla_kv_sc, &st_g.mla_kv_sc) {
            assert_eq!(download_bytes(stream, se), download_bytes(stream, sg), "{tag}: mla_kv_sc mismatch");
        }
        if let (Some(de), Some(dg)) = (&st_e.dsa, &st_g.dsa) {
            assert_eq!(download_bytes(stream, &de.pk), download_bytes(stream, &dg.pk), "{tag}: dsa.pk mismatch");
        }
    }

    fn assert_taps_slot0_and_sentinel(
        stream: &Stream,
        taps_e: &DeviceBuf,
        taps_g: &DeviceBuf,
        rows: usize,
        hidden: usize,
        sentinel_byte: u8,
        tag: &str,
    ) {
        let be = download_bytes(stream, taps_e);
        let bg = download_bytes(stream, taps_g);
        let slot_bytes = hidden * 2;
        let row_bytes = 5 * slot_bytes;
        for r in 0..rows {
            let base = r * row_bytes;
            let s0_e = &be[base..base + slot_bytes];
            let s0_g = &bg[base..base + slot_bytes];
            assert_eq!(s0_e, s0_g, "{tag}: row {r} tap slot 0 mismatch");
            assert!(
                s0_g.iter().any(|&b| b != sentinel_byte),
                "{tag}: row {r} tap slot 0 was not written"
            );
            let unused_e = &be[base + slot_bytes..base + row_bytes];
            let unused_g = &bg[base + slot_bytes..base + row_bytes];
            assert!(
                unused_e.iter().all(|&b| b == sentinel_byte),
                "{tag}: row {r} eager unused tap slots modified"
            );
            assert!(
                unused_g.iter().all(|&b| b == sentinel_byte),
                "{tag}: row {r} graph unused tap slots modified"
            );
        }
    }

    #[test]
    fn wsp_glm_prefix_v2_keeps_unpatched_fingerprint() {
        let base = "glm53:v2:base:reap=01";
        assert_eq!(glm_prefix_fingerprint(base.into(), None), fnv1a_u64(base.as_bytes()));
        let expected = format!("{base}:wpat={}", "ab".repeat(32));
        assert_eq!(glm_prefix_fingerprint(base.into(), Some([0xab; 32])), fnv1a_u64(expected.as_bytes()));
        assert_ne!(glm_prefix_fingerprint(base.into(), Some([0; 32])), fnv1a_u64(base.as_bytes()));
    }

    #[test]
    fn exl3_blocks_glm53_geometry() -> Result<(), Box<dyn Error>> {
        let dir = crate::wsp_probe::tests::TempDir::new("glm-blocks");
        let path = dir.0.join("experts.m3tis");
        let mut cfg = Glm53Config::default();
        cfg.hidden = 128;
        let cat = m3tis_format::PackCatalog::write_v2(&path, 1, 1, &[(0, [(&[0; 4096], 2); 3])])?;
        assert!(cfg.block_map(&path, &cat).is_err());
        let map = m3tis_format::Exl3BlockMap { layers: 1, experts_per_layer: 1,
            orig_inter: cfg.moe_inter, kept_inter: 128, masks: vec![1 << 15] };
        map.write(&m3tis_format::Exl3BlockMap::path(&path))?;
        cfg.moe_inter = cfg.block_map(&path, &cat)?.unwrap().kept_inter;
        assert_eq!((cfg.moe_inter, cfg.shared_inter), (128, 2048));
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn gpu_glm53_reap_block_trace() -> Result<(), Box<dyn Error>> {
        let ctx = CudaContext::new(0)?;
        let (mut model, _pack) = build_synthetic_model(&ctx);
        let cfg = model.cfg;
        let dir = crate::wsp_probe::tests::TempDir::new("glm-trace");
        model.reap_trace_dir = Some(dir.0.clone());
        let tokens: Vec<_> = (1..52).collect();
        let mut state = Glm53State::alloc(&ctx, &model.compute_stream, &cfg, 128, 16, 32, false, false)?;
        model.forward_prefill(&mut state, &tokens)?;
        for l in 0..cfg.moe_layers() {
            let raw = std::fs::read(dir.0.join(format!("layer_{l:02}.bin")))?;
            let t = m3tis_format::reap::ReapTrace::read(&raw, l)?;
            assert_eq!((t.lat, t.topk), (cfg.hidden, cfg.top_k));
            assert_eq!(t.latent_in.len(), tokens.len() * cfg.hidden);
            assert!(t.latent_in.iter().any(|&x| x != 0));
            assert!(t.tags.iter().all(|&e| (e as usize) < cfg.num_experts));
            assert!(t.weights.iter().all(|w| w.is_finite()));
        }
        Ok(())
    }

    #[test]
    fn gpu_wsp_glm53_moe_rows_eager_and_streaming() {
        use crate::wsp_probe::tests::TempDir;
        let ctx = CudaContext::new(0).unwrap();
        let (mut model, _pack) = build_synthetic_model(&ctx);
        let cfg = model.cfg;
        let dir = TempDir::new("glm-moe");
        let file = dir.0.join("probe_moe.safetensors");
        let tokens: Vec<_> = (1..52).collect();
        model.set_wsp_probe(Some(dir.0.clone())).unwrap();
        let mut reference = Vec::new();
        for (batch, limit) in [(0, 0), (0, usize::MAX), (32, 51), (64, 51), (0, 37), (32, 37)] {
            model.set_wsp_probe_moe_rows(limit).unwrap();
            let mut st = Glm53State::alloc(&ctx, &model.compute_stream, &cfg, 128, 16, batch, false, false).unwrap();
            model.forward_prefill(&mut st, &tokens).unwrap();
            if limit == 0 {
                assert!(!file.exists());
                continue;
            }
            let idx = SafetensorsIndex::open_file(&file).unwrap();
            assert_eq!(SafetensorsIndex::open_dir(&dir.0).err().unwrap().kind(), std::io::ErrorKind::NotFound);
            let take = limit.min(tokens.len());
            for (i, (name, shape)) in [
                ("shared_act", vec![cfg.moe_layers(), take, cfg.shared_inter]),
                ("moe_branch", vec![cfg.moe_layers(), take, cfg.hidden]),
                ("final_hidden", vec![take, cfg.hidden]),
            ].into_iter().enumerate() {
                let loc = idx.get(name).unwrap();
                assert_eq!(loc.dtype, "BF16");
                assert_eq!(loc.shape, shape);
                let data = idx.read_vec(name).unwrap();
                let width = shape.last().unwrap() * 2;
                assert!(data.chunks_exact(2).all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 != 0x7f80));
                assert!(data.chunks_exact(width).all(|row| row.iter().any(|&x| x != 0)));
                if batch == 0 && take == tokens.len() {
                    reference.push(data);
                    continue;
                }
                for (layer, rows) in data.chunks_exact(take * width).enumerate() {
                    let start = layer * tokens.len() * width;
                    assert!(rows == &reference[i][start..][..rows.len()], "{name} layer {layer}, batch {batch}, take {take}");
                }
            }
            if take == tokens.len() {
                let stream = &model.compute_stream;
                let (buf, rows) = st.pf.as_ref().map_or((&st.branch, st.max_rows), |pf| (&pf.branch, pf.max_rows));
                let tail = (take - 1) % rows + 1;
                let values = crate::weight_patch::read_f32(stream, buf.ptr(), tail * cfg.hidden).unwrap();
                let bits: Vec<_> = values.into_iter().flat_map(|x| f32_to_bf16(x).to_le_bytes()).collect();
                assert!(reference[1].ends_with(&bits));
                let tile = (tail - 1) % st.max_rows + 1;
                assert!(reference[0].ends_with(&download_bytes(stream, &st.mlp_act)[..tile * cfg.shared_inter * 2]));
                assert!(reference[2].ends_with(&download_bytes(stream, &st.final_hidden)[..cfg.hidden * 2]));
            }
            std::fs::remove_file(&file).unwrap();
        }
    }

    #[test]
    fn gpu_wsp_glm53_patch_and_probe_eager_and_streaming() {
        use crate::weight_patch::read_f32;
        use crate::wsp_probe::tests::{TempDir, check, read};

        let ctx = CudaContext::new(0).unwrap();
        let (mut model, _pack) = build_synthetic_model(&ctx);
        let cfg = model.cfg;
        let dir = TempDir::new("glm");
        let path = dir.0.join("patch.safetensors");
        let out = dir.0.join("probe");
        let apply = |model: &mut Glm53Model, ops: &str| -> Result<usize, Box<dyn Error>> {
            WeightPatch::write_safetensors(&path, ops, Some("glm5_next"), None, &[])?;
            let patch = WeightPatch::load(&path)?;
            let bytes = apply_glm_patch(&ctx, &model.compute_stream, &model.lin, &cfg, &patch,
                &mut model.final_norm, &mut model.lm_head, &mut model.layers)?;
            model.patch_sha256 = Some(patch.sha256);
            Ok(bytes)
        };
        let mut st = Glm53State::alloc(&ctx, &model.compute_stream, &cfg, 128, 16, 0, false, false).unwrap();
        let tokens: Vec<_> = (1..52).collect();
        let clean = model.forward_prefill(&mut st, &tokens).unwrap();
        let store = WeightCacheStore::open(&dir.0.join("weights"), "glm53", 1, 1.).unwrap().unwrap();
        let mut writer = store.begin_writer(&ctx).unwrap();
        save_glm_dense_to_cache(&mut writer, &model.compute_stream, &model.final_norm,
            &model.lm_head, &model.layers).unwrap();
        assert!(writer.finish(1, 0, 0).unwrap().0);
        let bytes = apply(&mut model, "[]").unwrap();
        model.reset_sequence(&mut st).unwrap();
        assert_eq!(model.forward_prefill(&mut st, &tokens).unwrap(), clean);
        assert!(apply(&mut model, r#"[{"tensor":"layers.0.mla.wk","op":"scale"}]"#)
            .unwrap_err().to_string().contains("layers.0.mla.wk"));

        let edits = r#"[
            {"tensor":"lm_head","op":"scale","factor":-1,"keep_bf16":true},
            {"tensor":"layers.3.moe.router","op":"scale","factor":0},
            {"tensor":"layers.0.kda.conv_w","op":"scale","factor":0.5},
            {"tensor":"layers.0.mlp.gate","op":"scale","factor":0.5},
            {"tensor":"layers.3.mla.wk","op":"scale","factor":0.75},
            {"tensor":"layers.3.attn_hc.base","op":"scale","factor":0.75}
        ]"#;
        let edited_bytes = apply(&mut model, edits).unwrap();
        assert!(edited_bytes > bytes);
        assert!(matches!(model.lm_head, LinearWeight::Bf16 { .. }));
        let emb_offset = *tokens.last().unwrap() as usize * cfg.hidden * 2;
        let embedding: Vec<_> = model.embed_host.as_slice()[emb_offset..][..cfg.hidden*2].chunks_exact(2)
            .map(|b| f32::from_bits((u16::from_le_bytes([b[0],b[1]]) as u32) << 16)).collect();
        let opts = ForwardOpts::default();
        for pf_rows in [0, 32] {
            model.prefix_cache = PrefixCache::new(2);
            model.set_wsp_probe(None).unwrap();
            let mut state = Glm53State::alloc(&ctx, &model.compute_stream, &cfg, 128, 16, pf_rows, false, false).unwrap();
            let (expected, _, _) = model.prefill_with_prefix_cache(&mut state, &tokens, opts).unwrap();
            assert_ne!(expected, clean);
            assert_eq!(model.prefix_cache.entries.len(), 1);
            model.set_wsp_probe(Some(out.clone())).unwrap();
            let result = model.generate_stream(&mut state, &tokens, 0, 0, 0., 0., 1., 42, opts,
                |_| panic!("unexpected decode")).unwrap();
            assert_eq!(result.prefix_cached_tokens, 0);
            assert_eq!(result.decode_steps, 0);
            assert_eq!(model.prefix_cache.hits, 0);
            let norm = read_bf16(&model.compute_stream, state.final_normed.ptr(), cfg.hidden).unwrap();
            let index = check(&out, "glm5_next", model.patch_sha256, tokens.len(), cfg.num_layers, &embedding, &norm, &expected);
            let states = read(&index, "hidden_states", &[cfg.num_layers+1,cfg.hidden]);
            let final_hidden = read_bf16(&model.compute_stream, state.final_hidden.ptr(), cfg.hidden).unwrap();
            assert_eq!(&states[cfg.num_layers * cfg.hidden..], final_hidden);
            let router = read(&index, "router_logits", &[cfg.moe_layers(), cfg.num_experts]);
            assert!(router[..cfg.num_experts].iter().all(|&x| x == 0.));
            let row = (tokens.len()-1) % 16;
            let last = read_f32(&model.compute_stream, state.router_logits.at(row * cfg.num_experts * 4), cfg.num_experts).unwrap();
            assert!(last.iter().any(|&v| v != 0.));
            assert_eq!(&router[router.len()-cfg.num_experts..], last);
        }

        // A cache hit must restore clean logits, then accept the same post-load edits exactly once.
        model.set_wsp_probe(None).unwrap();
        model.reset_sequence(&mut st).unwrap();
        let edited = model.forward_prefill(&mut st, &tokens).unwrap();
        let mut hc = Vec::new();
        for (l,layer) in model.layers.iter().enumerate() {
            let a = &layer.attn_hc;
            for (key,buf,dtype,size) in [("fn",&a.fn_w,"BF16",2), ("base",&a.base,"F32",4), ("scale",&a.scale,"F32",4)] {
                hc.push((format!("{PREFIX}layers.{l}.hc_attn_{key}"), dtype, [buf.len()/size], download_bytes(&model.compute_stream, buf)));
            }
        }
        let raw: Vec<_> = hc.iter().map(|(key,dtype,shape,data)| (key.as_str(),*dtype,shape.as_slice(),data.as_slice())).collect();
        let header = dir.0.join("hc.safetensors");
        m3tis_format::weight_patch::write_safetensors(&header, &[], &raw).unwrap();
        let index = SafetensorsIndex::open_file(&header).unwrap();
        let mut reader = store.open_reader(&ctx).unwrap().unwrap();
        let q = GlmDenseMode::Q4;
        let (norm, head, layers, restored) = try_load_glm_dense_from_cache(&ctx, &model.compute_stream,
            &index, &cfg, q, q, q, true, &mut reader).unwrap();
        reader.finish_verify(&model.compute_stream).unwrap();
        assert_eq!(restored, bytes);
        model.final_norm = norm;
        model.lm_head = head;
        model.layers = layers;
        model.reset_sequence(&mut st).unwrap();
        assert_eq!(model.forward_prefill(&mut st, &tokens).unwrap(), clean);
        assert_eq!(apply(&mut model, edits).unwrap(), edited_bytes);
        model.reset_sequence(&mut st).unwrap();
        assert_eq!(model.forward_prefill(&mut st, &tokens).unwrap(), edited);
    }

    #[test]
    fn gpu_glm53_production_graphs_match_eager_across_modes_and_cache_hits() {
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let (mut model, _pack_guard) = build_synthetic_model(&ctx);
        let cfg = model.cfg;

        let mut st_e = Glm53State::alloc(&ctx, &model.compute_stream, &cfg, 2560, 16, 0, true, true).unwrap();
        let mut st_g = Glm53State::alloc(&ctx, &model.compute_stream, &cfg, 2560, 16, 0, true, true).unwrap();
        st_e.graphs_enabled = false;
        st_g.graphs_enabled = true;
        // Initialize taps_buf to a known sentinel so unused slots 1..5 are verified untouched (S9)
        const TAP_SENTINEL_U32: u32 = 0x5a5a_5a5a;
        const TAP_SENTINEL_BYTE: u8 = 0x5a;
        model
            .compute_stream
            .memset_d32_async(st_e.taps_buf.ptr(), TAP_SENTINEL_U32, st_e.taps_buf.len() / 4)
            .unwrap();
        model
            .compute_stream
            .memset_d32_async(st_g.taps_buf.ptr(), TAP_SENTINEL_U32, st_g.taps_buf.len() / 4)
            .unwrap();
        model.compute_stream.synchronize().unwrap();

        let opts_warp = ForwardOpts {
            zero_stall_mass: 0.25,
            ..Default::default()
        };
        let opts_exact = ForwardOpts {
            zero_stall_mass: 0.0,
            ..Default::default()
        };

        // 1. DecodeSerial (WarpZeroSync): Graph A (3 Dense KDA layers) + Graph B (MoE MLA/KDA + Final Head)
        model
            .forward_chunk_tree(&mut st_e, &[17], opts_warp, ChunkMode::DecodeSerial, false, true, None, None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_g, &[17], opts_warp, ChunkMode::DecodeSerial, false, true, None, None)
            .unwrap();
        assert_eq!(st_g.dense_prefix_graphs.len(), 1);
        assert_eq!(st_g.warp_moe_graphs.len(), 1);
        let logits_step1: Vec<u32> = st_g.h_logits.as_f32_mut()[..cfg.vocab]
            .iter()
            .map(|x| {
                assert!(x.is_finite(), "non-finite logit in DecodeSerial step 1");
                x.to_bits()
            })
            .collect();
        let logits_step1_e: Vec<u32> = st_e.h_logits.as_f32_mut()[..cfg.vocab]
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(logits_step1_e, logits_step1, "DecodeSerial capture logits mismatch");
        assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "DecodeSerial step 1");

        // Cache hit on BOTH Graph A and Graph B with new token & advancing pos!
        model
            .forward_chunk_tree(&mut st_e, &[42], opts_warp, ChunkMode::DecodeSerial, false, true, None, None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_g, &[42], opts_warp, ChunkMode::DecodeSerial, false, true, None, None)
            .unwrap();
        assert_eq!(st_g.dense_prefix_graphs.len(), 1, "Graph A should hit cache");
        assert_eq!(st_g.warp_moe_graphs.len(), 1, "Graph B should hit cache");
        let logits_step2: Vec<u32> = st_g.h_logits.as_f32_mut()[..cfg.vocab]
            .iter()
            .map(|x| x.to_bits())
            .collect();
        let logits_step2_e: Vec<u32> = st_e.h_logits.as_f32_mut()[..cfg.vocab]
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(logits_step2_e, logits_step2, "DecodeSerial cache-hit logits mismatch");
        assert_ne!(logits_step1, logits_step2, "cache hit returned stale step-1 logits");
        assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "DecodeSerial step 2 cache hit");

        // 2. DecodeSerialGreedy (GPU argmax_f32 inside Graph B): capture + cache hit
        for &tok in &[91i32, 5i32] {
            model
                .forward_chunk_tree(&mut st_e, &[tok], opts_warp, ChunkMode::DecodeSerialGreedy, false, true, None, None)
                .unwrap();
            model
                .forward_chunk_tree(&mut st_g, &[tok], opts_warp, ChunkMode::DecodeSerialGreedy, false, true, None, None)
                .unwrap();
            assert_eq!(
                st_e.h_argmax_ids.as_i32_mut()[0],
                st_g.h_argmax_ids.as_i32_mut()[0],
                "DecodeSerialGreedy argmax mismatch for tok={tok}"
            );
            assert_eq!(
                download_bytes(&model.compute_stream, &st_e.d_logits)[..cfg.vocab * 4],
                download_bytes(&model.compute_stream, &st_g.d_logits)[..cfg.vocab * 4],
                "DecodeSerialGreedy d_logits mismatch for tok={tok}"
            );
            assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "DecodeSerialGreedy");
        }

        // S7: Mutating a captured scalar (`model.cfg.rms_eps`) invalidates cached graphs on same-shape replay!
        assert_eq!(st_g.warp_moe_graphs.len(), 2, "expected DecodeSerial + DecodeSerialGreedy graphs before invalidation");
        let old_eps = model.cfg.rms_eps;
        model.cfg.rms_eps = 5e-2;
        model
            .forward_chunk_tree(&mut st_e, &[63], opts_warp, ChunkMode::DecodeSerial, false, true, None, None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_g, &[63], opts_warp, ChunkMode::DecodeSerial, false, true, None, None)
            .unwrap();
        assert_eq!(st_g.dense_prefix_graphs.len(), 1, "stale Graph A should be cleared and recaptured");
        assert_eq!(st_g.warp_moe_graphs.len(), 1, "stale Graph B cache (2 entries) should be cleared and recaptured");
        let logits_eps_e: Vec<u32> = st_e.h_logits.as_f32_mut()[..cfg.vocab].iter().map(|x| x.to_bits()).collect();
        let logits_eps_g: Vec<u32> = st_g.h_logits.as_f32_mut()[..cfg.vocab].iter().map(|x| x.to_bits()).collect();
        assert_eq!(logits_eps_e, logits_eps_g, "S7: post-rms_eps-change replay diverged from eager");
        assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "S7 post-rms_eps change");
        model.cfg.rms_eps = old_eps;

        // 3. Verify linear + commit_verify (kda_cur flips 0 -> 1 -> 0 + capture_taps = true + S5 validation)
        model
            .forward_chunk_tree(&mut st_e, &[10, 20, 30, 40], opts_warp, ChunkMode::Verify, true, true, None, None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_g, &[10, 20, 30, 40], opts_warp, ChunkMode::Verify, true, true, None, None)
            .unwrap();
        assert_eq!(
            &st_e.h_argmax_ids.as_i32_mut()[..4],
            &st_g.h_argmax_ids.as_i32_mut()[..4],
            "Verify step 1 argmax mismatch"
        );
        assert_eq!(
            download_bytes(&model.compute_stream, &st_e.d_logits)[..4 * cfg.vocab * 4],
            download_bytes(&model.compute_stream, &st_g.d_logits)[..4 * cfg.vocab * 4],
            "Verify step 1 d_logits mismatch"
        );
        assert_taps_slot0_and_sentinel(
            &model.compute_stream,
            &st_e.taps_buf,
            &st_g.taps_buf,
            4,
            cfg.hidden,
            TAP_SENTINEL_BYTE,
            "Verify step 1",
        );
        assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "Verify step 1");

        // S5: Invalid commits (keep > rows, understated rows=2 that would skip KDA replay, wrong tree commit)
        // must fail BEFORE mutating GPU state, pos, kda_cur, or live_tokens!
        let saved_pos = st_g.pos;
        let saved_kda_cur = st_g.kda_cur;
        let saved_live = st_g.live_tokens.clone();
        assert!(model.commit_verify(&mut st_g, 4, 5).is_err());
        assert!(model.commit_verify(&mut st_g, 2, 2).is_err());
        assert!(model.commit_verify_tree(&mut st_g, 4, 1, 2, 2, false).is_err());
        assert_eq!(st_g.pos, saved_pos);
        assert_eq!(st_g.kda_cur, saved_kda_cur);
        assert_eq!(st_g.live_tokens, saved_live);

        model.commit_verify(&mut st_e, 4, 2).unwrap();
        model.commit_verify(&mut st_g, 4, 2).unwrap();
        // S5: Double-commit after pending_verify cleared must fail cleanly without mutating state
        let saved_pos2 = st_g.pos;
        let saved_kda_cur2 = st_g.kda_cur;
        assert!(model.commit_verify(&mut st_g, 4, 1).is_err());
        assert_eq!(st_g.pos, saved_pos2);
        assert_eq!(st_g.kda_cur, saved_kda_cur2);
        assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "after commit_verify 1");

        // kda_cur = 1 verify + commit -> flips back to kda_cur = 0
        model
            .forward_chunk_tree(&mut st_e, &[21, 31, 41, 51], opts_warp, ChunkMode::Verify, true, true, None, None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_g, &[21, 31, 41, 51], opts_warp, ChunkMode::Verify, true, true, None, None)
            .unwrap();
        model.commit_verify(&mut st_e, 4, 3).unwrap();
        model.commit_verify(&mut st_g, 4, 3).unwrap();
        assert_eq!(st_g.kda_cur, 0);

        // Cache hit on Verify (rows=4, kda_cur=0, capture_taps=true)!
        let dp_before = st_g.dense_prefix_graphs.len();
        let wm_before = st_g.warp_moe_graphs.len();
        model
            .forward_chunk_tree(&mut st_e, &[12, 22, 32, 42], opts_warp, ChunkMode::Verify, true, true, None, None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_g, &[12, 22, 32, 42], opts_warp, ChunkMode::Verify, true, true, None, None)
            .unwrap();
        assert_eq!(st_g.dense_prefix_graphs.len(), dp_before, "Verify Graph A should hit cache");
        assert_eq!(st_g.warp_moe_graphs.len(), wm_before, "Verify Graph B should hit cache");
        assert_eq!(
            download_bytes(&model.compute_stream, &st_e.d_logits)[..4 * cfg.vocab * 4],
            download_bytes(&model.compute_stream, &st_g.d_logits)[..4 * cfg.vocab * 4],
            "Verify cache-hit d_logits mismatch"
        );
        assert_taps_slot0_and_sentinel(
            &model.compute_stream,
            &st_e.taps_buf,
            &st_g.taps_buf,
            4,
            cfg.hidden,
            TAP_SENTINEL_BYTE,
            "Verify cache hit",
        );
        assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "Verify cache hit");
        model.commit_verify(&mut st_e, 4, 2).unwrap();
        model.commit_verify(&mut st_g, 4, 2).unwrap();

        // 4. Verify 2-branch tree: capture with (2, 4), then cache-hit replay with DIFFERENT tree (3, 5) via ctrl!
        model
            .forward_chunk_tree(&mut st_e, &[7, 8, 9, 10, 11, 12], opts_warp, ChunkMode::Verify, true, true, Some((2, 4)), None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_g, &[7, 8, 9, 10, 11, 12], opts_warp, ChunkMode::Verify, true, true, Some((2, 4)), None)
            .unwrap();
        // S5: Branch A commit must not cross into Branch B rows (keep=5 > branch_b_start=4)!
        assert!(model.commit_verify_tree(&mut st_g, 6, 2, 4, 5, false).is_err());

        let dp_tree = st_g.dense_prefix_graphs.len();
        let wm_tree = st_g.warp_moe_graphs.len();
        model
            .forward_chunk_tree(&mut st_e, &[13, 14, 15, 16, 17, 18], opts_warp, ChunkMode::Verify, true, true, Some((3, 5)), None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_g, &[13, 14, 15, 16, 17, 18], opts_warp, ChunkMode::Verify, true, true, Some((3, 5)), None)
            .unwrap();
        assert_eq!(st_g.dense_prefix_graphs.len(), dp_tree, "Tree Verify Graph A should hit cache");
        assert_eq!(st_g.warp_moe_graphs.len(), wm_tree, "Tree Verify Graph B should hit cache");
        assert_eq!(
            download_bytes(&model.compute_stream, &st_e.d_logits)[..6 * cfg.vocab * 4],
            download_bytes(&model.compute_stream, &st_g.d_logits)[..6 * cfg.vocab * 4],
            "Tree Verify cache-hit d_logits mismatch"
        );
        assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "Tree Verify cache hit");

        // S5: Invalid tree commits (branch B past end, Branch A past branch_b_start, mismatched geometry, linear commit)
        let saved_tree_pos = st_g.pos;
        let saved_tree_live = st_g.live_tokens.clone();
        assert!(model.commit_verify_tree(&mut st_g, 6, 3, 5, 5, true).is_err());
        assert!(model.commit_verify_tree(&mut st_g, 6, 3, 5, 6, false).is_err());
        assert!(model.commit_verify_tree(&mut st_g, 6, 2, 4, 3, false).is_err());
        assert!(model.commit_verify(&mut st_g, 6, 2).is_err());
        assert_eq!(st_g.pos, saved_tree_pos);
        assert_eq!(st_g.live_tokens, saved_tree_live);

        model.commit_verify_tree(&mut st_e, 6, 3, 5, 4, true).unwrap();
        model.commit_verify_tree(&mut st_g, 6, 3, 5, 4, true).unwrap();
        assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "after commit_verify_tree branch B");

        // S5: Uncommitted verify is invalidated as soon as another forward runs!
        model
            .forward_chunk_tree(&mut st_e, &[1, 2, 3, 4], opts_warp, ChunkMode::Verify, false, true, None, None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_g, &[1, 2, 3, 4], opts_warp, ChunkMode::Verify, false, true, None, None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_e, &[55], opts_warp, ChunkMode::DecodeSerial, false, true, None, None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_g, &[55], opts_warp, ChunkMode::DecodeSerial, false, true, None, None)
            .unwrap();
        assert!(model.commit_verify(&mut st_g, 4, 2).is_err());

        // 5. DraftResident (argmax_prob_f32 inside Graph B) at SPARSE DSA pos > 2051 (capture + cache hit)
        let mut s_seed = 0xfeed_face_1234_u64;
        let init_kv: Vec<u8> = (0..st_e.mla_kv.len()).map(|i| (((i * 29) & 0x7f) as i8 - 64) as u8).collect();
        let init_sc: Vec<f32> = (0..st_e.mla_kv_sc.as_ref().unwrap().len() / 4)
            .map(|i| 0.01 + (i % 11) as f32 * 0.002)
            .collect();
        let init_pk = mk_bf16(st_e.dsa.as_ref().unwrap().pk.len() / 2, &mut s_seed, 0.2, 0.0);
        for st in [&mut st_e, &mut st_g] {
            unsafe {
                model.compute_stream.htod_async(st.mla_kv.ptr(), init_kv.as_ptr(), init_kv.len()).unwrap();
                model.compute_stream
                    .htod_async(
                        st.mla_kv_sc.as_ref().unwrap().ptr(),
                        init_sc.as_ptr() as *const u8,
                        init_sc.len() * 4,
                    )
                    .unwrap();
                model.compute_stream
                    .htod_async(
                        st.dsa.as_ref().unwrap().pk.ptr(),
                        init_pk.as_ptr() as *const u8,
                        init_pk.len() * 2,
                    )
                    .unwrap();
            }
            st.pos = 2100;
        }
        model.compute_stream.synchronize().unwrap();

        let mut wm_sparse_after_first = 0usize;
        for (step, &tok) in [61i32, 73i32].iter().enumerate() {
            model
                .forward_chunk_tree(&mut st_e, &[tok], opts_exact, ChunkMode::DraftResident, false, true, None, None)
                .unwrap();
            model
                .forward_chunk_tree(&mut st_g, &[tok], opts_exact, ChunkMode::DraftResident, false, true, None, None)
                .unwrap();
            if step == 0 {
                wm_sparse_after_first = st_g.warp_moe_graphs.len();
            } else {
                assert_eq!(st_g.warp_moe_graphs.len(), wm_sparse_after_first, "Sparse DraftResident Graph B should hit cache");
            }
            assert_eq!(
                st_e.h_argmax_ids.as_i32_mut()[0],
                st_g.h_argmax_ids.as_i32_mut()[0],
                "Sparse DraftResident argmax mismatch step={step}"
            );
            assert_eq!(
                st_e.h_argmax_probs.as_f32_mut()[0].to_bits(),
                st_g.h_argmax_probs.as_f32_mut()[0].to_bits(),
                "Sparse DraftResident argmax_prob mismatch step={step}"
            );
            assert_eq!(
                download_bytes(&model.compute_stream, &st_e.d_logits)[..cfg.vocab * 4],
                download_bytes(&model.compute_stream, &st_g.d_logits)[..cfg.vocab * 4],
                "Sparse DraftResident d_logits mismatch step={step}"
            );
            assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "Sparse DraftResident");
        }

        // 6. Exact mode (zero_stall_mass = 0.0 -> Graph A dense prefix + eager MoE tail)
        for &tok in &[84i32, 95i32] {
            model
                .forward_chunk_tree(&mut st_e, &[tok], opts_exact, ChunkMode::DecodeSerial, false, true, None, None)
                .unwrap();
            model
                .forward_chunk_tree(&mut st_g, &[tok], opts_exact, ChunkMode::DecodeSerial, false, true, None, None)
                .unwrap();
            let le: Vec<u32> = st_e.h_logits.as_f32_mut()[..cfg.vocab].iter().map(|x| x.to_bits()).collect();
            let lg: Vec<u32> = st_g.h_logits.as_f32_mut()[..cfg.vocab].iter().map(|x| x.to_bits()).collect();
            assert_eq!(le, lg, "Exact-mode DecodeSerial logits mismatch for tok={tok}");
            assert_states_bit_exact(&model.compute_stream, &st_e, &st_g, "Exact-mode DecodeSerial");
        }

        // 7. S10: Default BF16 KV (`kv_int8 = false`) dense & sparse cache hits with advancing pos & changing tree geometry
        let mut st_bf_e = Glm53State::alloc(&ctx, &model.compute_stream, &cfg, 2560, 16, 0, true, false).unwrap();
        let mut st_bf_g = Glm53State::alloc(&ctx, &model.compute_stream, &cfg, 2560, 16, 0, true, false).unwrap();
        st_bf_e.graphs_enabled = false;
        st_bf_g.graphs_enabled = true;

        // 7a. Dense BF16 KV: Verify tree (2, 4) capture -> commit -> Verify tree (3, 5) capture -> commit -> (2, 5) cache hit!
        let dense_expected_graphs = [1usize, 2, 2];
        for &(step_idx, toks, tree, keep, b_won) in &[
            (0usize, [3i32, 6, 9, 12, 15, 18], (2usize, 4usize), 3usize, true),
            (1, [4, 8, 12, 16, 20, 24], (3, 5), 4, true),
            (2, [5, 10, 15, 20, 25, 30], (2, 5), 3, false),
        ] {
            model
                .forward_chunk_tree(&mut st_bf_e, &toks, opts_warp, ChunkMode::Verify, false, true, Some(tree), None)
                .unwrap();
            model
                .forward_chunk_tree(&mut st_bf_g, &toks, opts_warp, ChunkMode::Verify, false, true, Some(tree), None)
                .unwrap();
            assert_eq!(
                st_bf_g.dense_prefix_graphs.len(),
                dense_expected_graphs[step_idx],
                "BF16 dense Verify Graph A cache count mismatch step={step_idx}"
            );
            assert_eq!(
                st_bf_g.warp_moe_graphs.len(),
                dense_expected_graphs[step_idx],
                "BF16 dense Verify Graph B cache count mismatch step={step_idx}"
            );
            assert_eq!(
                download_bytes(&model.compute_stream, &st_bf_e.d_logits)[..6 * cfg.vocab * 4],
                download_bytes(&model.compute_stream, &st_bf_g.d_logits)[..6 * cfg.vocab * 4],
                "BF16 dense Verify d_logits mismatch step={step_idx}"
            );
            assert_states_bit_exact(&model.compute_stream, &st_bf_e, &st_bf_g, "BF16 dense Verify");
            model
                .commit_verify_tree(&mut st_bf_e, 6, tree.0, tree.1, keep, b_won)
                .unwrap();
            model
                .commit_verify_tree(&mut st_bf_g, 6, tree.0, tree.1, keep, b_won)
                .unwrap();
            assert_states_bit_exact(&model.compute_stream, &st_bf_e, &st_bf_g, "BF16 dense commit_verify_tree");
        }

        // 7b. Sparse DSA BF16 KV (`pos > 2051`): advancing pos & changing tree geometry on cache hit!
        let init_bf_kv = mk_bf16(st_bf_e.mla_kv.len() / 2, &mut s_seed, 0.2, 0.0);
        for st in [&mut st_bf_e, &mut st_bf_g] {
            unsafe {
                model.compute_stream
                    .htod_async(
                        st.mla_kv.ptr(),
                        init_bf_kv.as_ptr() as *const u8,
                        init_bf_kv.len() * 2,
                    )
                    .unwrap();
                model.compute_stream
                    .htod_async(
                        st.dsa.as_ref().unwrap().pk.ptr(),
                        init_pk.as_ptr() as *const u8,
                        init_pk.len() * 2,
                    )
                    .unwrap();
            }
            st.pos = 2100;
        }
        model.compute_stream.synchronize().unwrap();

        let sparse_expected_warp = [3usize, 4, 4];
        for &(step_idx, toks, tree, keep, b_won) in &[
            (0usize, [31i32, 32, 33, 34, 35, 36], (2usize, 4usize), 3usize, true),
            (1, [41, 42, 43, 44, 45, 46], (3, 5), 4, true),
            (2, [51, 52, 53, 54, 55, 56], (2, 5), 4, false),
        ] {
            model
                .forward_chunk_tree(&mut st_bf_e, &toks, opts_warp, ChunkMode::Verify, false, true, Some(tree), None)
                .unwrap();
            model
                .forward_chunk_tree(&mut st_bf_g, &toks, opts_warp, ChunkMode::Verify, false, true, Some(tree), None)
                .unwrap();
            assert_eq!(
                st_bf_g.dense_prefix_graphs.len(),
                2,
                "BF16 sparse Verify Graph A should reuse the 2 KDA prefix graphs step={step_idx}"
            );
            assert_eq!(
                st_bf_g.warp_moe_graphs.len(),
                sparse_expected_warp[step_idx],
                "BF16 sparse Verify Graph B cache count mismatch step={step_idx}"
            );
            assert_eq!(
                download_bytes(&model.compute_stream, &st_bf_e.d_logits)[..6 * cfg.vocab * 4],
                download_bytes(&model.compute_stream, &st_bf_g.d_logits)[..6 * cfg.vocab * 4],
                "BF16 sparse Verify d_logits mismatch step={step_idx}"
            );
            assert_states_bit_exact(&model.compute_stream, &st_bf_e, &st_bf_g, "BF16 sparse Verify");
            model
                .commit_verify_tree(&mut st_bf_e, 6, tree.0, tree.1, keep, b_won)
                .unwrap();
            model
                .commit_verify_tree(&mut st_bf_g, 6, tree.0, tree.1, keep, b_won)
                .unwrap();
            assert_states_bit_exact(&model.compute_stream, &st_bf_e, &st_bf_g, "BF16 sparse commit_verify_tree");
        }

        // 8. S14: Lowering publicly mutable `st.max_verify` invalidates cached verify graphs so KDA save strides stay aligned!
        st_bf_e.reset(&model.compute_stream).unwrap();
        st_bf_g.reset(&model.compute_stream).unwrap();
        st_bf_e.max_verify = 8;
        st_bf_g.max_verify = 8;
        assert_eq!(st_bf_g.warp_moe_graphs.len(), 4);
        model
            .forward_chunk_tree(&mut st_bf_e, &[11, 22, 33, 44], opts_warp, ChunkMode::Verify, false, true, None, None)
            .unwrap();
        model
            .forward_chunk_tree(&mut st_bf_g, &[11, 22, 33, 44], opts_warp, ChunkMode::Verify, false, true, None, None)
            .unwrap();
        assert_eq!(st_bf_g.dense_prefix_graphs.len(), 1, "max_verify change must clear Graph A cache");
        assert_eq!(st_bf_g.warp_moe_graphs.len(), 1, "max_verify change must clear Graph B cache");
        model.commit_verify(&mut st_bf_e, 4, 2).unwrap();
        model.commit_verify(&mut st_bf_g, 4, 2).unwrap();
        assert_states_bit_exact(&model.compute_stream, &st_bf_e, &st_bf_g, "S14 post-max_verify change partial commit");
    }

    #[test]
    fn gpu_glm53_dice_linear_and_tree_match_serial_bit_exact() {
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let (mut model, _pack_guard) = build_synthetic_model(&ctx);
        let cfg = model.cfg;
        let opts = ForwardOpts::default();
        let dcfg = crate::dice::DiceConfig {
            seed: 0x1234_5678_9abc_def1,
            temperature: 0.85,
            top_p: 0.90,
            alpha: 1.0,
            sigma: 1.0,
        };
        let prompt = [3i32, 7, 11, 19];

        // 1. Ground-truth serial DICE decode (first token + 6 serial decode steps)
        let mut st_ser = Glm53State::alloc(&ctx, &model.compute_stream, &cfg, 128, 16, 0, false, false).unwrap();
        let first_logits = model.forward(&mut st_ser, &prompt, opts).unwrap();
        let first_tok = dice_sample_host_f32(
            &first_logits,
            cfg.vocab,
            dcfg.seed,
            prompt.len() as u64,
            dcfg.temperature,
            dcfg.top_p,
            0.0,
        );
        let mut serial = Vec::new();
        let mut cur = first_tok;
        for _ in 0..6 {
            let nxt = model.forward_dice_id(&mut st_ser, cur, opts, dcfg).unwrap();
            serial.push(nxt);
            cur = nxt;
        }

        // 2. 2-branch speculative tree DICE verify where Branch B wins at fork_pos=1!
        let mut st_spec = Glm53State::alloc(&ctx, &model.compute_stream, &cfg, 128, 16, 0, false, false).unwrap();
        let _ = model.forward(&mut st_spec, &prompt, opts).unwrap();
        let wrong0 = (serial[1] + 1) % (cfg.vocab as i32);
        let wrong1 = (serial[2] + 2) % (cfg.vocab as i32);
        let wrong_b = (serial[3] + 3) % (cfg.vocab as i32);
        let tree = DraftTree {
            primary: vec![serial[0], wrong0, wrong1],
            row_cum_probs: vec![1.0, 0.9, 0.5, 0.3],
            fork_pos: 1,
            branch_b: vec![serial[1], serial[2], wrong_b],
            branch_b_ev_gain: 0.4,
        };
        let trunk_len = 1 + tree.fork_pos; // 2
        let branch_b_start = 1 + tree.primary.len(); // 4
        let mut verify_toks = vec![first_tok];
        verify_toks.extend_from_slice(&tree.primary);
        verify_toks.extend_from_slice(&tree.branch_b);
        let pred_ids = model
            .verify_tree_dice(&mut st_spec, &verify_toks, trunk_len, branch_b_start, opts, dcfg)
            .unwrap();
        let (acc_toks, next_anchor, branch_b_won) =
            model.eval_tree_acceptance(&tree, &pred_ids, branch_b_start);
        assert!(branch_b_won, "Branch B should have won at fork_pos=1");
        assert_eq!(acc_toks, vec![serial[0], serial[1], serial[2]]);
        assert_eq!(next_anchor, serial[3]);
        model
            .commit_verify_tree(&mut st_spec, verify_toks.len(), trunk_len, branch_b_start, acc_toks.len() + 1, true)
            .unwrap();

        // 3. Follow with linear DICE verify for serial[4], serial[5]
        let lin_toks = vec![next_anchor, serial[4], (serial[5] + 1) % (cfg.vocab as i32)];
        let lin_preds = model
            .verify_block_dice(&mut st_spec, &lin_toks, None, opts, dcfg)
            .unwrap();
        assert_eq!(lin_preds[0], serial[4]);
        assert_eq!(lin_preds[1], serial[5]);
        model.commit_verify(&mut st_spec, lin_toks.len(), 2).unwrap();
    }

    #[test]
    fn gpu_glm53_exclusive_vram_plus_ram_zero_disk_and_exact_parity() {
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let (mut ref_model, _ref_guard) = build_synthetic_model(&ctx);
        let (mut excl_model, excl_guard) = build_synthetic_model(&ctx);
        let cfg = ref_model.cfg;
        let total_routed = cfg.moe_layers() * cfg.num_experts; // 48

        // Re-open `excl_model.pool` with strictly 16 VRAM slots (< 48 live) + 32 RAM slots (0 swap
        // slack), forcing Wave-3 `pf_stage_htod_wave` decode staging on serial decode and verify!
        let per_exp = excl_model.pool.catalog.entries[0].total_disk_bytes();
        let vram_gib = (16 * per_exp) as f64 / ((1u64 << 30) as f64);
        let ram_gib = (32 * per_exp) as f64 / ((1u64 << 30) as f64);
        let mut pool = TieredExpertPool::open(
            &ctx,
            &excl_guard.0,
            vram_gib,
            ram_gib,
            EvictionPolicy::TwoQLfu,
            false,
        )
        .unwrap();
        assert_eq!(pool.vram_slots(), 16);
        let (vh, vc) = pool.vram_hot_cold_slots();
        let (rh, rc) = pool.ram_hot_cold_slots();
        let (lh, lc) = pool.live_hot_cold_counts();
        assert_eq!((lh, lc), (total_routed, 0));
        assert_eq!((vh, rh), (16, 32));
        assert!(vh + rh >= lh && vc + rc >= lc);
        let (exl3_ptr_tables, _) = pool
            .build_exl3_slot_tables(&ctx, &excl_model.compute_stream, 6)
            .unwrap();
        let mut scales = Exl3ScaleBank::alloc(
            &ctx,
            total_routed,
            pool.vram_slots(),
            cfg.hidden,
            cfg.moe_inter,
        )
        .unwrap();
        let f16_pat: [u16; 4] = [0x3000, 0xb000, 0x3100, 0xb100];
        for gk in 0..total_routed {
            for s in 0..m3tis_cache::scales::NUM_SCALES {
                let dst = unsafe { scales.ram_scale_mut(s, gk) };
                for (j, chunk) in dst.chunks_exact_mut(2).enumerate() {
                    chunk.copy_from_slice(&f16_pat[(gk + s + j) & 3].to_le_bytes());
                }
            }
        }
        let (v_loaded, r_loaded, _) = pool
            .prewarm_vram(&excl_model.compute_stream, &mut scales, true, true)
            .unwrap();
        assert_eq!(v_loaded, 16);
        assert_eq!(r_loaded, 32);
        assert_eq!(v_loaded + r_loaded, total_routed);
        excl_model.compute_stream.synchronize().unwrap();
        excl_model.pool = pool;
        excl_model.scales = scales;
        excl_model.exl3_ptr_tables = exl3_ptr_tables;
        excl_model.all_experts_in_vram_plus_ram = true;

        let disk_before = excl_model.pool.stats.disk_misses;
        let bytes_before = excl_model.pool.stats.disk_bytes;

        let opts = ForwardOpts::default();
        let mut st_ref = Glm53State::alloc(&ctx, &ref_model.compute_stream, &cfg, 128, 16, 32, false, false).unwrap();
        let mut st_exc = Glm53State::alloc(&ctx, &excl_model.compute_stream, &cfg, 128, 16, 32, false, false).unwrap();

        let assert_logits_close = |a: &[f32], b: &[f32], label: &str| {
            assert_eq!(a.len(), b.len());
            let mut max_diff = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                assert!(x.is_finite() && y.is_finite(), "{label}: non-finite logit");
                max_diff = max_diff.max((x - y).abs());
            }
            assert!(max_diff < 1e-3, "{label}: max logit diff {max_diff} >= 1e-3");
            let arg_a = a.iter().enumerate().max_by(|u, v| u.1.total_cmp(v.1)).unwrap().0;
            let arg_b = b.iter().enumerate().max_by(|u, v| u.1.total_cmp(v.1)).unwrap().0;
            assert_eq!(arg_a, arg_b, "{label}: greedy argmax mismatch ({arg_a} vs {arg_b})");
        };

        // 1. Streaming prefill + 1-token `force_prefill` prefix-cache suffix (S1 regression)
        let prompt = [3i32, 7, 11, 19, 23, 29];
        let l_ref = ref_model.forward(&mut st_ref, &prompt, opts).unwrap();
        let l_exc = excl_model.forward(&mut st_exc, &prompt, opts).unwrap();
        assert_logits_close(&l_ref, &l_exc, "prefill #1");

        let l_ref_suf = ref_model.forward_inner(&mut st_ref, &[31], opts, true).unwrap();
        let l_exc_suf = excl_model.forward_inner(&mut st_exc, &[31], opts, true).unwrap();
        assert_logits_close(&l_ref_suf, &l_exc_suf, "1-token force_prefill suffix");
        assert!(
            excl_model.all_experts_in_vram_plus_ram,
            "1-token force_prefill suffix must stay on streaming prefill and keep exclusive mode armed"
        );

        // 2. Serial decode steps: verify exact single hit-counting (S2) and real decode RAM staging (S6)
        let ram_hits_after_pf = excl_model.pool.stats.ram_hits;
        let mut tok = l_ref_suf.iter().enumerate().max_by(|u, v| u.1.total_cmp(v.1)).unwrap().0 as i32;
        for step in 0..6 {
            let hits_before: u64 = excl_model.pool.expert_hits.iter().sum();
            let lr = ref_model.forward(&mut st_ref, &[tok], opts).unwrap();
            let le = excl_model.forward(&mut st_exc, &[tok], opts).unwrap();
            let hits_delta = excl_model.pool.expert_hits.iter().sum::<u64>() - hits_before;
            assert_eq!(
                hits_delta,
                (cfg.moe_layers() * cfg.top_k) as u64,
                "serial decode step {step} must count each routed expert once (no double counting)"
            );
            assert_logits_close(&lr, &le, &format!("decode step {step}"));
            tok = lr.iter().enumerate().max_by(|u, v| u.1.total_cmp(v.1)).unwrap().0 as i32;
        }
        assert!(
            excl_model.pool.stats.ram_hits > ram_hits_after_pf,
            "zero-slack 16+32 pool must exercise Wave-3 decode RAM staging"
        );

        // 3. Multi-row verify steps (4 rows => up to 16 active slots <= 16 VRAM slots, exercising Wave-3 verify staging)
        let ram_hits_before_verify = excl_model.pool.stats.ram_hits;
        for vstep in 0..3 {
            let vtoks = [
                (tok + vstep) % (cfg.vocab as i32),
                (tok + vstep + 1) % (cfg.vocab as i32),
                (tok + vstep + 2) % (cfg.vocab as i32),
                (tok + vstep + 3) % (cfg.vocab as i32),
            ];
            ref_model
                .forward_chunk_tree(&mut st_ref, &vtoks, opts, ChunkMode::Verify, false, true, None, None)
                .unwrap();
            excl_model
                .forward_chunk_tree(&mut st_exc, &vtoks, opts, ChunkMode::Verify, false, true, None, None)
                .unwrap();
            let mut ref_bytes = vec![0u8; vtoks.len() * cfg.vocab * 4];
            let mut exc_bytes = vec![0u8; vtoks.len() * cfg.vocab * 4];
            unsafe {
                ref_model.compute_stream.dtoh_async(ref_bytes.as_mut_ptr(), st_ref.d_logits.ptr(), ref_bytes.len()).unwrap();
                excl_model.compute_stream.dtoh_async(exc_bytes.as_mut_ptr(), st_exc.d_logits.ptr(), exc_bytes.len()).unwrap();
            }
            ref_model.compute_stream.synchronize().unwrap();
            excl_model.compute_stream.synchronize().unwrap();
            let rf: Vec<f32> = ref_bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let ef: Vec<f32> = exc_bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            for r in 0..vtoks.len() {
                assert_logits_close(
                    &rf[r * cfg.vocab..(r + 1) * cfg.vocab],
                    &ef[r * cfg.vocab..(r + 1) * cfg.vocab],
                    &format!("verify step {vstep} row {r}"),
                );
            }
            ref_model.commit_verify(&mut st_ref, vtoks.len(), 2).unwrap();
            excl_model.commit_verify(&mut st_exc, vtoks.len(), 2).unwrap();
        }
        assert!(
            excl_model.pool.stats.ram_hits > ram_hits_before_verify,
            "verify steps must exercise Wave-3 RAM staging"
        );

        // 4. Default `warp` preset options (`nvme_strict_k=1, nvme_mass=0.45, nvme_prune_prob=0.65`)
        //    must stay on Fast Path B (exact top-k, 0 disk misses) while exclusive mode is armed (S8).
        let opts_warp_budget = ForwardOpts {
            nvme_strict_k: 1,
            nvme_mass: 0.45,
            nvme_prune_prob: 0.65,
            ..ForwardOpts::default()
        };
        let ram_hits_before_warp = excl_model.pool.stats.ram_hits;
        for wstep in 0..3 {
            let lr = ref_model.forward(&mut st_ref, &[tok], opts).unwrap();
            let le = excl_model.forward(&mut st_exc, &[tok], opts_warp_budget).unwrap();
            assert_logits_close(&lr, &le, &format!("warp-budget decode step {wstep}"));
            assert!(
                excl_model.all_experts_in_vram_plus_ram,
                "default warp budget flags must not disarm exclusive decode"
            );
            tok = lr.iter().enumerate().max_by(|u, v| u.1.total_cmp(v.1)).unwrap().0 as i32;
        }
        assert!(
            excl_model.pool.stats.ram_hits > ram_hits_before_warp,
            "warp-budget exclusive decode must still serve Tier-2 RAM hits"
        );

        // 5. Reset -> second streaming prefill -> decode (verifies decode->pf_begin->decode stage-ring safety!)
        st_ref.reset(&ref_model.compute_stream).unwrap();
        st_exc.reset(&excl_model.compute_stream).unwrap();
        let prompt2 = [41i32, 43, 47, 53, 59, 61, 67, 71];
        let l_ref2 = ref_model.forward(&mut st_ref, &prompt2, opts).unwrap();
        let l_exc2 = excl_model.forward(&mut st_exc, &prompt2, opts).unwrap();
        assert_logits_close(&l_ref2, &l_exc2, "prefill #2");
        let tok2 = l_ref2.iter().enumerate().max_by(|u, v| u.1.total_cmp(v.1)).unwrap().0 as i32;
        let l_ref3 = ref_model.forward(&mut st_ref, &[tok2], opts).unwrap();
        let l_exc3 = excl_model.forward(&mut st_exc, &[tok2], opts).unwrap();
        assert_logits_close(&l_ref3, &l_exc3, "post-prefill #2 decode");

        // Verify exclusive invariant held with ZERO disk misses!
        assert!(excl_model.all_experts_in_vram_plus_ram, "exclusive mode must stay armed");
        assert_eq!(excl_model.pool.stats.disk_misses, disk_before, "zero disk misses allowed");
        assert_eq!(excl_model.pool.stats.disk_bytes, bytes_before, "zero disk bytes allowed");
    }
}
