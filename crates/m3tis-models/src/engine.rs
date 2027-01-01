//! Model-agnostic inference engine boundary for M3TiS.
//!
//! Each supported model family implements [`InferenceEngine`], encapsulating its own concrete
//! GPU forward pass, KV/recurrent state, and speculative drafter while exposing one uniform
//! interface to the OpenAI/SSE HTTP server and CLI.

use crate::akv::AkvCacheOps;
use crate::glm53::{
    ForwardOpts, GenerateResult, Glm53LoadOptions, Glm53Model, Glm53State, LoadSummary,
    SpecDecodeStats,
};
pub use crate::glm53::MoeTopkNormCalibration;
use crate::inkling2::Inkling2LoopEngine;
use crate::qwen35_moe::Qwen35MoeEngine;
use crate::vision::{EncodedImage, VisionEmbedSpan, VisionSpec};
use m3tis_cache::PoolStats;
use m3tis_cuda::CudaContext;
use m3tis_format::image::DecodedImage;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Native preserves full scoring. Both opt-in modes respect the minimum
/// history and recover exact scoring per group on device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DsaSelectorMode {
    #[default]
    Native,
    DosaPlus,
    Auto,
}

/// Unified load options shared across model architectures.
pub type LoadOptions = Glm53LoadOptions;

impl LoadOptions {
    // A cached prefix includes the effects of earlier attention selections.
    // Preserve existing native cache identities.
    pub(crate) fn dsa_cache_tag(&self) -> String {
        match self.dsa_selector {
            DsaSelectorMode::Native => String::new(),
            DsaSelectorMode::DosaPlus | DsaSelectorMode::Auto => {
                format!(":dosa-plus-v1={}", self.dsa_min_keys)
            }
        }
    }

    pub(crate) fn load_dosa(
        &self, ctx: &Arc<CudaContext>,
    ) -> m3tis_cuda::Result<Option<m3tis_cuda::dosa_plus::DosaPlusOps>> {
        use m3tis_cuda::dosa_plus::{DosaConfig, DosaPlusOps};
        if self.dsa_selector == DsaSelectorMode::Native {
            return Ok(None);
        }
        DosaPlusOps::load(ctx, DosaConfig {
            min_keys: self.dsa_min_keys,
            ..Default::default()
        }).map(Some)
    }

    pub(crate) fn reject_weight_patch(&self) -> Result<(), Box<dyn Error>> {
        if self.weight_patch_path.is_some() {
            return Err("--weight-patch is supported only for qwen3 and glm5_next".into());
        }
        Ok(())
    }
}

/// Supported (and planned) model architecture families detected from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Glm5Next,
    Qwen3,
    Qwen35Dense,
    Qwen35Moe,
    Qwen4Exp,
    Qwen4Moe,
    MiMoV2,
    Inkling2Loop,
    Inkling2,
    Ernie55,
    Mistral5,
    MuseGlimmer,
    NemotronH,
    DeepseekV4,
}

impl ModelArch {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelArch::Glm5Next => "glm5_next",
            ModelArch::Qwen3 => "qwen3",
            ModelArch::Qwen35Dense => "qwen3_5",
            ModelArch::Qwen35Moe => "qwen3_5_moe",
            ModelArch::Qwen4Exp => "qwen4_exp",
            ModelArch::Qwen4Moe => "qwen4_moe",
            ModelArch::MiMoV2 => "mimo_v2",
            ModelArch::Inkling2Loop => "inkling2_loop",
            ModelArch::Inkling2 => "inkling2",
            ModelArch::Ernie55 => "ernie5_5_moe",
            ModelArch::Mistral5 => "mistral5",
            ModelArch::MuseGlimmer => "muse_glimmer",
            ModelArch::NemotronH => "nemotron_h",
            ModelArch::DeepseekV4 => "deepseek_v4",
        }
    }

    pub fn is_inkling2(self) -> bool {
        matches!(self, Self::Inkling2Loop | Self::Inkling2)
    }

    pub fn is_qwen4(self) -> bool {
        matches!(self, ModelArch::Qwen4Exp | ModelArch::Qwen4Moe)
    }

    pub fn default_chat_template(self) -> ChatTemplateKind {
        match self {
            ModelArch::Glm5Next => ChatTemplateKind::Glm5,
            ModelArch::Qwen35Dense | ModelArch::Qwen4Exp => ChatTemplateKind::ChatMlQwen38,
            ModelArch::Qwen4Moe => ChatTemplateKind::ChatMlQwen4,
            ModelArch::Qwen3
            | ModelArch::Qwen35Moe
            | ModelArch::MiMoV2 => ChatTemplateKind::ChatMl,
            ModelArch::Inkling2Loop | ModelArch::Inkling2 => ChatTemplateKind::Inkling2,
            ModelArch::Ernie55 => ChatTemplateKind::Ernie55,
            ModelArch::Mistral5 => ChatTemplateKind::Mistral5,
            ModelArch::MuseGlimmer => ChatTemplateKind::MuseGlimmer,
            ModelArch::NemotronH => ChatTemplateKind::NemotronH,
            ModelArch::DeepseekV4 => ChatTemplateKind::DeepseekV41,
        }
    }
}

/// Chat prompt & tool-call serialization dialect for a model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateKind {
    /// GLM-5.3 `[gMASK]<sop><|system|>/<|user|>/<|assistant|>/<|observation|>` with `<tool_call>` XML.
    Glm5,
    /// Qwen / ChatML `<|im_start|>/<|im_end|>`.
    ChatMl,
    /// Qwen3.8 dense ChatML `<|im_start|>/<|im_end|>` with `reasoning_effort` system instructions (`xhigh` / `medium` / `low`).
    ChatMlQwen38,
    /// Qwen4 MoE ChatML `<|im_start|>/<|im_end|>` (`Reasoning effort is set to ...`, `<|im_start|>tool`, `<think>` without trailing newline).
    ChatMlQwen4,
    /// Inkling-2 `<|message_system|>/<|message_user|>/<|message_model|>/<|content_thinking|>/<|content_invoke_tool_json|>`.
    Inkling2,
    /// ERNIE-5.5 `<|ERNIE_MASK|><|ernie:im_start|>/<|ernie:im_end|>` with `<ernie:think>` and `<ernie:tool_call>`.
    Ernie55,
    /// Mistral 5 (`NemoChonk`) Tekken v15 `[MODEL_SETTINGS]` / `[INST]` / `[THINK]` / `[TOOL_CALLS]`.
    Mistral5,
    /// Meta Muse-Glimmer-1.5 `<|begin_of_text|><|start|>role<|message|>...<|eot|>/<|eom|>` with `<atem:function_calls>`.
    MuseGlimmer,
    /// NVIDIA Nemotron-H / Cascade 3 ChatML `<|im_start|>/<|im_end|>` with XML `<tools>`/`<tool_call>` and `<think>`.
    NemotronH,
    /// DeepSeek-V4.1 (`<｜System｜>/<｜User｜>/<｜Assistant｜>`, DSML v4.1 calls, numeric effort).
    DeepseekV41,
    /// PrimeIntellect INTELLECT-4 (`<｜environment｜>/<｜system｜>/<｜user｜>/<｜tool｜>/<｜arg｜>/<｜return｜>`).
    Intellect4,
    /// Plain DeepSeek-V4 checkpoint without INTELLECT-4 tags; chat formatting unsupported (use `--tokens`).
    DeepseekV4Unsupported,
}

/// Live server health snapshot returned by `GET /health`.
#[derive(Debug, Clone)]
pub struct EngineHealth {
    pub arch: &'static str,
    pub pure_attention: bool,
    pub drafter: bool,
    pub vision: bool,
    pub max_ctx: usize,
    pub vram_slots: usize,
    pub ram_slots: usize,
    pub vram_am_pinned: usize,
    pub ram_am_pinned: usize,
    /// Encode + mid-late Address layer indices (`arXiv:2611.01909`) protected at full precision.
    pub address_protected_layers: Vec<usize>,
}

/// Maximum concurrent sequences per native GPU shared-prefix batch wave.
pub const MAX_SHARED_PREFIX_BATCH: usize = 8;

/// Model-agnostic streaming generation request.
#[derive(Debug, Clone, Copy)]
pub struct GenerateRequest<'a> {
    pub prompt_tokens: &'a [i32],
    pub vision_spans: &'a [VisionEmbedSpan<'a>],
    pub max_tokens: usize,
    pub max_drafts: usize,
    pub conf_threshold: f64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub fwd_opts: ForwardOpts,
}

/// Per-branch specification inside a [`SharedPrefixBatchRequest`].
#[derive(Debug, Clone, Copy)]
pub struct BatchSeqSpec<'a> {
    /// Optional divergent prompt suffix appended after `shared_prefix_tokens`.
    pub suffix_tokens: &'a [i32],
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

/// Model-agnostic shared-prefix batched decode request (`1..=MAX_SHARED_PREFIX_BATCH` branches).
#[derive(Debug, Clone, Copy)]
pub struct SharedPrefixBatchRequest<'a> {
    pub shared_prefix_tokens: &'a [i32],
    pub shared_vision_spans: &'a [VisionEmbedSpan<'a>],
    pub seqs: &'a [BatchSeqSpec<'a>],
    pub max_drafts: usize,
    pub conf_threshold: f64,
    pub fwd_opts: ForwardOpts,
}

/// Per-branch completion result inside [`SharedPrefixBatchResult`].
#[derive(Debug, Clone)]
pub struct BatchSeqResult {
    pub generated_tokens: Vec<i32>,
    pub finish_reason: &'static str,
    pub prompt_tokens: usize,
    pub prefix_cached_tokens: usize,
    pub prefix_from_disk: bool,
    pub executed_steps: usize,
    /// Prompt tokens processed by the batch-wide shared prefill (`0` when no shared prefill ran).
    pub shared_prefill_tokens: usize,
    /// Duration of the batch-wide shared prefill (`0.0` when no shared prefill ran).
    pub shared_prefill_secs: f64,
    /// Original shared-prefill cache hit count (`Some(...)` when shared prefill ran, `None` otherwise).
    pub shared_prefill_cached_tokens: Option<usize>,
    /// Expert-pool counter delta attributable to the batch-wide shared prefill.
    pub shared_prefill_pool_delta: PoolStats,
    /// Prompt tokens processed by a per-wave prefix restoration before this wave (`0` if none ran).
    pub wave_prefill_tokens: usize,
    /// Duration of any per-wave prefix restoration run before this wave (`0.0` if live state was
    /// already at the shared prefix). Deduplicated via `max` within `wave_id`, summed across waves.
    pub wave_prefill_secs: f64,
    /// Prompt tokens processed by this branch's own scalar prefill (`0` for native branches or `max_tokens == 0`).
    pub scalar_prefill_tokens: usize,
    /// Duration of this branch's own scalar prefill (`0.0` for native batched branches).
    pub scalar_prefill_secs: f64,
    /// Duration of this branch's decode phase only (excludes any scalar prefill).
    pub decode_secs: f64,
    /// Speculative decoding counters for scalar/fallback branches (`Default` for native batched).
    pub spec_stats: SpecDecodeStats,
    pub wave_id: usize,
    pub pool_stats_start: PoolStats,
    pub pool_stats: PoolStats,
    pub native_batched: bool,
}

/// Order-independent aggregate timing, cache, and expert-pool metrics derived from a slice of
/// [`BatchSeqResult`]s (shared by both engine batch summaries and single/coalesced HTTP responses).
#[derive(Debug, Clone, Copy, Default)]
pub struct AggregatedBatchMetrics {
    pub prefill_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub prefix_cached_tokens: usize,
    pub prefix_from_disk: bool,
    pub native_batched: bool,
    pub pool_delta: PoolStats,
    pub spec_stats: SpecDecodeStats,
}

/// Saturating field-wise counter difference `end - start` for [`PoolStats`].
pub fn pool_stats_delta(end: PoolStats, start: PoolStats) -> PoolStats {
    PoolStats {
        vram_hits: end.vram_hits.saturating_sub(start.vram_hits),
        vram_misses: end.vram_misses.saturating_sub(start.vram_misses),
        ram_hits: end.ram_hits.saturating_sub(start.ram_hits),
        cpu_hits: end.cpu_hits.saturating_sub(start.cpu_hits),
        disk_misses: end.disk_misses.saturating_sub(start.disk_misses),
        nvme_tail_skipped: end.nvme_tail_skipped.saturating_sub(start.nvme_tail_skipped),
        spec_submitted: end.spec_submitted.saturating_sub(start.spec_submitted),
        spec_hits: end.spec_hits.saturating_sub(start.spec_hits),
        spec_ready_early: end.spec_ready_early.saturating_sub(start.spec_ready_early),
        htod_bytes: end.htod_bytes.saturating_sub(start.htod_bytes),
        ram_to_vram_bytes: end.ram_to_vram_bytes.saturating_sub(start.ram_to_vram_bytes),
        disk_bytes: end.disk_bytes.saturating_sub(start.disk_bytes),
    }
}

fn pool_stats_max(a: PoolStats, b: PoolStats) -> PoolStats {
    PoolStats {
        vram_hits: a.vram_hits.max(b.vram_hits),
        vram_misses: a.vram_misses.max(b.vram_misses),
        ram_hits: a.ram_hits.max(b.ram_hits),
        cpu_hits: a.cpu_hits.max(b.cpu_hits),
        disk_misses: a.disk_misses.max(b.disk_misses),
        nvme_tail_skipped: a.nvme_tail_skipped.max(b.nvme_tail_skipped),
        spec_submitted: a.spec_submitted.max(b.spec_submitted),
        spec_hits: a.spec_hits.max(b.spec_hits),
        spec_ready_early: a.spec_ready_early.max(b.spec_ready_early),
        htod_bytes: a.htod_bytes.max(b.htod_bytes),
        ram_to_vram_bytes: a.ram_to_vram_bytes.max(b.ram_to_vram_bytes),
        disk_bytes: a.disk_bytes.max(b.disk_bytes),
    }
}

fn pool_stats_add(a: PoolStats, b: PoolStats) -> PoolStats {
    PoolStats {
        vram_hits: a.vram_hits.saturating_add(b.vram_hits),
        vram_misses: a.vram_misses.saturating_add(b.vram_misses),
        ram_hits: a.ram_hits.saturating_add(b.ram_hits),
        cpu_hits: a.cpu_hits.saturating_add(b.cpu_hits),
        disk_misses: a.disk_misses.saturating_add(b.disk_misses),
        nvme_tail_skipped: a.nvme_tail_skipped.saturating_add(b.nvme_tail_skipped),
        spec_submitted: a.spec_submitted.saturating_add(b.spec_submitted),
        spec_hits: a.spec_hits.saturating_add(b.spec_hits),
        spec_ready_early: a.spec_ready_early.saturating_add(b.spec_ready_early),
        htod_bytes: a.htod_bytes.saturating_add(b.htod_bytes),
        ram_to_vram_bytes: a.ram_to_vram_bytes.saturating_add(b.ram_to_vram_bytes),
        disk_bytes: a.disk_bytes.saturating_add(b.disk_bytes),
    }
}

/// Compute order-independent batch metrics for a set of branch results.
///
/// - Shared prefill time and shared prefill pool delta are counted at most once.
/// - Distinct scalar prefill durations are summed across scalar branches.
/// - Decode time and decode pool deltas are aggregated once per distinct `wave_id` (concurrent
///   branches in the same wave take `max`; sequential waves sum).
/// - `prefix_cached_tokens` uses the original shared-prefill cached count whenever a shared
///   prefill ran (so cold requests never report an internal post-prefill self-cache hit), and
///   otherwise uses the first branch's own scalar `prefix_cached_tokens`.
pub fn aggregate_batch_metrics(choices: &[BatchSeqResult]) -> AggregatedBatchMetrics {
    let mut seen_waves: Vec<usize> = Vec::with_capacity(choices.len());
    let mut shared_pf_tokens = 0usize;
    let mut shared_pf_secs = 0.0f64;
    let mut scalar_pf_tokens = 0usize;
    let mut scalar_pf_sum = 0.0f64;
    let mut shared_pf_delta = PoolStats::default();
    let mut shared_pf_cached: Option<usize> = None;
    let mut shared_pf_from_disk = false;
    let mut any_native = false;
    let mut spec_stats = SpecDecodeStats::default();

    for c in choices {
        if !seen_waves.contains(&c.wave_id) {
            seen_waves.push(c.wave_id);
        }
        shared_pf_tokens = shared_pf_tokens.max(c.shared_prefill_tokens);
        shared_pf_secs = shared_pf_secs.max(c.shared_prefill_secs);
        scalar_pf_tokens = scalar_pf_tokens.saturating_add(c.scalar_prefill_tokens);
        scalar_pf_sum += c.scalar_prefill_secs;
        shared_pf_delta = pool_stats_max(shared_pf_delta, c.shared_prefill_pool_delta);
        if shared_pf_cached.is_none() && c.shared_prefill_cached_tokens.is_some() {
            shared_pf_cached = c.shared_prefill_cached_tokens;
            shared_pf_from_disk = c.prefix_from_disk;
        } else if c.shared_prefill_cached_tokens.is_some() && c.prefix_from_disk {
            shared_pf_from_disk = true;
        }
        if c.native_batched {
            any_native = true;
        }
        spec_stats.rounds = spec_stats.rounds.saturating_add(c.spec_stats.rounds);
        spec_stats.total_drafted = spec_stats
            .total_drafted
            .saturating_add(c.spec_stats.total_drafted);
        spec_stats.total_accepted = spec_stats
            .total_accepted
            .saturating_add(c.spec_stats.total_accepted);
        spec_stats.tree_b_wins = spec_stats
            .tree_b_wins
            .saturating_add(c.spec_stats.tree_b_wins);
        spec_stats.tree_b_accepted = spec_stats
            .tree_b_accepted
            .saturating_add(c.spec_stats.tree_b_accepted);
        spec_stats.draft_secs += c.spec_stats.draft_secs;
        spec_stats.verify_secs += c.spec_stats.verify_secs;
        spec_stats.commit_secs += c.spec_stats.commit_secs;
    }

    let mut total_wave_pf_tokens = 0usize;
    let mut total_wave_pf_secs = 0.0f64;
    let mut total_decode_secs = 0.0f64;
    let mut total_delta = shared_pf_delta;
    for wid in seen_waves {
        let mut wave_pf_toks = 0usize;
        let mut wave_pf = 0.0f64;
        let mut wave_secs = 0.0f64;
        let mut start = PoolStats::default();
        let mut end = PoolStats::default();
        let mut first = true;
        for c in choices.iter().filter(|c| c.wave_id == wid) {
            wave_pf_toks = wave_pf_toks.max(c.wave_prefill_tokens);
            wave_pf = wave_pf.max(c.wave_prefill_secs);
            wave_secs = wave_secs.max(c.decode_secs);
            if first {
                start = c.pool_stats_start;
                end = c.pool_stats;
                first = false;
            } else {
                end = pool_stats_max(end, c.pool_stats);
            }
        }
        total_wave_pf_tokens = total_wave_pf_tokens.saturating_add(wave_pf_toks);
        total_wave_pf_secs += wave_pf;
        total_decode_secs += wave_secs;
        total_delta = pool_stats_add(total_delta, pool_stats_delta(end, start));
    }

    let (prefix_cached_tokens, prefix_from_disk) = match shared_pf_cached {
        Some(n) => (n, shared_pf_from_disk),
        None => choices
            .iter()
            .filter(|c| c.scalar_prefill_tokens > 0)
            .min_by_key(|c| c.wave_id)
            .or_else(|| choices.iter().min_by_key(|c| c.wave_id))
            .map_or((0, false), |c| (c.prefix_cached_tokens, c.prefix_from_disk)),
    };
    AggregatedBatchMetrics {
        prefill_tokens: shared_pf_tokens
            .saturating_add(total_wave_pf_tokens)
            .saturating_add(scalar_pf_tokens),
        prefill_secs: shared_pf_secs + total_wave_pf_secs + scalar_pf_sum,
        decode_secs: total_decode_secs,
        prefix_cached_tokens,
        prefix_from_disk,
        native_batched: any_native,
        pool_delta: total_delta,
        spec_stats,
    }
}

/// Outcome of attempting to allocate a batched wave workspace with OOM backoff.
#[derive(Debug, PartialEq, Eq)]
pub enum WaveAllocOutcome<W> {
    Allocated { ws: W, wave_b: usize },
    FallbackScalar,
}

/// Returns true when `err` represents a CUDA device out-of-memory error (`CUDA_ERROR_OUT_OF_MEMORY == 2`).
pub fn is_cuda_oom_error(err: &(dyn Error + 'static)) -> bool {
    if let Some(ce) = err.downcast_ref::<m3tis_cuda::CudaError>() {
        return ce.code == 2;
    }
    let msg = err.to_string();
    msg.contains("CUDA_ERROR_OUT_OF_MEMORY") || msg.contains("out of memory")
}

/// Attempt to allocate a wave workspace starting at `initial_wave_b`, halving the wave size on
/// CUDA OOM and returning [`WaveAllocOutcome::FallbackScalar`] if even `wave_b == 1` OOMs.
/// Non-OOM errors propagate immediately.
pub fn alloc_wave_with_oom_backoff<W, F>(
    initial_wave_b: usize,
    mut try_alloc: F,
) -> Result<WaveAllocOutcome<W>, Box<dyn Error>>
where
    F: FnMut(usize) -> Result<W, Box<dyn Error>>,
{
    let mut wb = initial_wave_b.max(1);
    loop {
        match try_alloc(wb) {
            Ok(ws) => return Ok(WaveAllocOutcome::Allocated { ws, wave_b: wb }),
            Err(e) => {
                if !is_cuda_oom_error(&*e) {
                    return Err(e);
                }
                if wb > 1 {
                    wb = (wb / 2).max(1);
                } else {
                    return Ok(WaveAllocOutcome::FallbackScalar);
                }
            }
        }
    }
}

/// Per-branch lifecycle events emitted during [`InferenceEngine::generate_batch_shared_prefix`].
pub enum BatchEvent<'a> {
    /// One generated token for branch `seq_idx`. Return `false` to cancel this branch immediately.
    Token { seq_idx: usize, token: i32 },
    /// Branch `seq_idx` finished (stop token, max_tokens, context limit, or cancellation).
    /// Emitted once per branch immediately upon completion so callers can finish short requests
    /// without waiting for longer coalesced requests.
    BranchDone {
        seq_idx: usize,
        result: &'a BatchSeqResult,
    },
}

/// Compute the worst-case number of per-branch suffix KV rows a branch can write, using saturating
/// arithmetic so extreme `max_tokens` (including `usize::MAX`) can never wrap.
pub fn branch_max_suffix_steps(
    prefix_len: usize,
    suffix_len: usize,
    max_tokens: usize,
    generated_len: usize,
    max_ctx: usize,
) -> usize {
    let rem_decode = if suffix_len == 0 {
        max_tokens.saturating_sub(generated_len)
    } else {
        max_tokens.saturating_sub(generated_len).saturating_sub(1)
    };
    suffix_len
        .saturating_add(rem_decode)
        .min(max_ctx.saturating_sub(prefix_len))
        .max(1)
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Derive a deterministic per-branch RNG seed that never aliases across choices (`0..MAX_SHARED_PREFIX_BATCH`)
/// on Qwen (`seed==0 -> GOLDEN`), GLM (`seed==0 -> GOLDEN`), or Inkling (`seed^GOLDEN==0 -> GOLDEN`).
pub fn derive_branch_seed(base_seed: u64, branch_idx: usize) -> u64 {
    if branch_idx == 0 {
        return base_seed;
    }
    const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
    let salt = (branch_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    let mut s = splitmix64(base_seed ^ salt);
    while s == 0 || s == GOLDEN || s == base_seed {
        s = splitmix64(s ^ salt);
    }
    s
}

/// Aggregate result from [`InferenceEngine::generate_batch_shared_prefix`].
#[derive(Debug, Clone)]
pub struct SharedPrefixBatchResult {
    pub seqs: Vec<BatchSeqResult>,
    pub shared_prefix_tokens: usize,
    pub prefill_tokens: usize,
    pub prefix_cached_tokens: usize,
    pub prefix_from_disk: bool,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub native_batched: bool,
    pub wave_count: usize,
}

pub(crate) fn calibrate_reap_serial(
    engine: &mut (impl InferenceEngine + ?Sized),
    episodes: &[&[i32]],
    on_batch: &mut dyn FnMut(usize, usize, f64),
) -> Result<(), Box<dyn Error>> {
    for &prompt_tokens in episodes {
        let req = GenerateRequest {
            prompt_tokens,
            max_tokens: 0,
            max_drafts: 0,
            conf_threshold: 0.0,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 1,
            fwd_opts: ForwardOpts::default(),
            vision_spans: &[],
        };
        let res = engine.generate_stream(&req, &mut |_| false)?;
        on_batch(1, prompt_tokens.len(), res.prefill_secs);
    }
    Ok(())
}

/// Common runtime boundary implemented by every M3TiS model backend.
///
/// Each implementation owns both its model weights and its mutable sequence/KV state so
/// callers (`m3tis serve`, CLI commands) never pass paired `(model, state)` handles around.
pub trait InferenceEngine {
    fn set_wsp_probe_moe_rows(&mut self, rows: usize) -> Result<(), Box<dyn Error>> {
        if rows > 0 {
            return Err(format!("--wsp-probe-moe-rows is unsupported for {}", self.arch().as_str()).into());
        }
        Ok(())
    }

    fn set_wsp_probe(&mut self, out_dir: Option<PathBuf>) -> Result<(), Box<dyn Error>> {
        if out_dir.is_some() {
            return Err(format!("--wsp-probe is unsupported for {}", self.arch().as_str()).into());
        }
        Ok(())
    }

    fn arch(&self) -> ModelArch;
    fn chat_template(&self) -> ChatTemplateKind;
    fn load_summary(&self) -> &LoadSummary;
    /// The decode settings this load runs, for the serve startup log, where a backend has them.
    fn decode_settings(&self) -> Option<String> {
        None
    }
    fn max_ctx(&self) -> usize;
    fn has_drafter(&self) -> bool;
    fn vision_spec(&self) -> Option<VisionSpec> {
        None
    }
    fn encode_images(&mut self, images: &[DecodedImage]) -> Result<Vec<EncodedImage>, Box<dyn Error>> {
        if images.is_empty() {
            Ok(Vec::new())
        } else {
            Err("this model does not have a vision encoder".into())
        }
    }
    fn pool_stats(&self) -> PoolStats;
    fn kv_pool_stats(&self) -> Option<m3tis_cache::kv_pool::SparseKvPoolStats> {
        None
    }
    fn reset_pool_stats(&mut self) {}
    fn apply_forward_options(&mut self, _opts: ForwardOpts) {}
    fn expert_hits(&self) -> &[u64];
    fn health(&self) -> EngineHealth;
    /// Enable or disable calibration-based REAP saliency collection during prefill.
    fn set_reap_calibration(&mut self, _enable: bool) -> Result<(), Box<dyn Error>> {
        Err(format!(
            "REAP calibration is not supported on '{}'",
            self.arch().as_str()
        )
        .into())
    }
    /// Prefill independent episodes in order after enabling REAP. None selects automatic
    /// batching, zero forces serial prefill. Report (episodes, tokens, seconds) per batch.
    fn calibrate_reap_episodes(
        &mut self,
        episodes: &[&[i32]],
        _macro_batch_tokens: Option<usize>,
        on_batch: &mut dyn FnMut(usize, usize, f64),
    ) -> Result<(), Box<dyn Error>> {
        calibrate_reap_serial(self, episodes, on_batch)
    }
    /// Capture per-layer latent inputs and routing decisions during prefill.
    fn set_reap_trace_dir(&mut self, dir: Option<&Path>) -> Result<(), Box<dyn Error>> {
        if dir.is_some() {
            return Err(format!("REAP traces are unsupported on '{}'", self.arch().as_str()).into());
        }
        Ok(())
    }
    /// Take the accumulated REAP calibration profile if calibration was enabled.
    fn take_reap_profile(&mut self) -> Option<m3tis_format::reap::ReapProfile> {
        None
    }
    /// Optional `(open_think_id, close_think_id)` special token IDs if `<think>`/`</think>` are single tokens.
    fn think_token_ids(&self) -> Option<(i32, i32)>;
    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>>;

    /// Streaming generation with optional AKV stateless cache operations (`drop` + RoPE `repos`).
    ///
    /// Enforces the pure-attention guardrail by default: engines with recurrent/compressed state
    /// (`!self.health().pure_attention`) reject non-empty `cache_ops` unless the caller explicitly
    /// sets `allow_hybrid_approx: true`. Pure-attention engines (`DenseRopeEngine` in Dense KV mode)
    /// override this to perform zero-recompute in-place GPU KV compaction and RoPE repositioning.
    fn generate_stream_with_cache_ops(
        &mut self,
        req: &GenerateRequest<'_>,
        cache_ops: Option<&AkvCacheOps>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        let Some(ops) = cache_ops.filter(|o| !o.is_empty()) else {
            return self.generate_stream(req, on_token);
        };
        if !req.vision_spans.is_empty() {
            return Err("cache_ops is not supported on requests containing vision spans".into());
        }
        let eff_len = ops
            .validate_for_prompt(req.prompt_tokens.len())
            .map_err(Box::<dyn Error>::from)?;
        let h = self.health();
        if !h.pure_attention && !ops.allow_hybrid_approx {
            return Err(format!(
                "cache_ops is disabled by default on hybrid/compressed-state engine '{}' \
                 (pure_attention=false); set cache_ops.allow_hybrid_approx=true to opt into \
                 approximate token excision",
                h.arch
            )
            .into());
        }
        if eff_len > self.max_ctx() {
            return Err(format!(
                "effective prompt length {eff_len} after cache_ops exceeds max_ctx {}",
                self.max_ctx()
            )
            .into());
        }
        let effective_tokens = ops.apply_to_tokens(req.prompt_tokens);
        let adj = GenerateRequest {
            prompt_tokens: &effective_tokens,
            ..*req
        };
        self.generate_stream(&adj, on_token)
    }

    /// Generate multiple sequences sharing `req.shared_prefix_tokens` (+ optional `shared_vision_spans`).
    ///
    /// Engines supporting native lockstep GPU batching (`Qwen35MoeEngine`, `Inkling2LoopEngine`)
    /// override this to prefill the shared prefix once and decode all active branches in parallel
    /// without mutating the live prefix state. Other engines fall back cleanly to prefix-cached
    /// sequential generation.
    fn generate_batch_shared_prefix(
        &mut self,
        req: &SharedPrefixBatchRequest<'_>,
        on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool,
    ) -> Result<SharedPrefixBatchResult, Box<dyn Error>> {
        if req.seqs.is_empty() {
            return Err("empty shared-prefix batch request".into());
        }
        if req.shared_prefix_tokens.is_empty() {
            return Err("empty shared_prefix_tokens".into());
        }
        for (i, sp) in req.shared_vision_spans.iter().enumerate() {
            let end = sp
                .token_start
                .checked_add(sp.token_len)
                .ok_or_else(|| format!("shared vision span {i} range overflow"))?;
            if sp.token_len == 0 || end > req.shared_prefix_tokens.len() {
                return Err(format!(
                    "shared vision span {i} ({}..{}) exceeds shared prefix length {}",
                    sp.token_start,
                    end,
                    req.shared_prefix_tokens.len()
                )
                .into());
            }
        }
        let max_ctx = self.max_ctx();
        for (idx, spec) in req.seqs.iter().enumerate() {
            let full_len = req
                .shared_prefix_tokens
                .len()
                .checked_add(spec.suffix_tokens.len())
                .ok_or_else(|| format!("branch {idx} prompt length overflow"))?;
            if full_len > max_ctx {
                return Err(format!(
                    "branch {idx} prompt length {full_len} > max_ctx {max_ctx}"
                )
                .into());
            }
        }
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
            let pool_start = self.pool_stats();
            let res = self.generate_stream(&gen_req, &mut |tok| {
                on_event(BatchEvent::Token {
                    seq_idx: idx,
                    token: tok,
                })
            })?;
            if spec.max_tokens > 0 {
                executed_waves += 1;
            }
            let seq_res = BatchSeqResult {
                generated_tokens: res.generated_tokens,
                finish_reason: res.finish_reason,
                prompt_tokens: res.prompt_tokens,
                prefix_cached_tokens: res.prefix_cached_tokens,
                prefix_from_disk: res.prefix_from_disk,
                executed_steps: res.decode_steps,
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
        Ok(SharedPrefixBatchResult {
            seqs: results,
            shared_prefix_tokens: req.shared_prefix_tokens.len(),
            prefill_tokens: agg.prefill_tokens,
            prefix_cached_tokens: agg
                .prefix_cached_tokens
                .min(req.shared_prefix_tokens.len()),
            prefix_from_disk: agg.prefix_from_disk,
            prefill_secs: agg.prefill_secs,
            decode_secs: agg.decode_secs,
            native_batched: agg.native_batched,
            wave_count: executed_waves,
        })
    }
}

/// GLM-5.3-Flash engine owning both `Glm53Model` weights/caches and `Glm53State` KV/KDA/DSA state.
pub struct Glm53Engine {
    pub model: Glm53Model,
    pub state: Glm53State,
}

impl Glm53Engine {
    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
    ) -> Result<Self, Box<dyn Error>> {
        let (model, state) = Glm53Model::load(ctx, ckpt_dir, pack_path, opts)?;
        Ok(Self { model, state })
    }
}

impl InferenceEngine for Glm53Engine {
    fn set_wsp_probe_moe_rows(&mut self, rows: usize) -> Result<(), Box<dyn Error>> {
        self.model.set_wsp_probe_moe_rows(rows)
    }

    fn set_wsp_probe(&mut self, out_dir: Option<PathBuf>) -> Result<(), Box<dyn Error>> {
        self.model.set_wsp_probe(out_dir)
    }

    fn arch(&self) -> ModelArch {
        ModelArch::Glm5Next
    }

    fn chat_template(&self) -> ChatTemplateKind {
        ChatTemplateKind::Glm5
    }

    fn load_summary(&self) -> &LoadSummary {
        &self.model.load_summary
    }

    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }

    fn has_drafter(&self) -> bool {
        self.model.drafter.is_some()
    }

    fn pool_stats(&self) -> PoolStats {
        self.model.pool_stats()
    }

    fn expert_hits(&self) -> &[u64] {
        &self.model.pool.expert_hits
    }

    fn set_reap_trace_dir(&mut self, dir: Option<&Path>) -> Result<(), Box<dyn Error>> {
        if let Some(dir) = dir {
            if !self.state.has_prefill_state() {
                return Err("GLM-5.3 REAP traces require streaming prefill (--prefill-batch > 0)".into());
            }
            std::fs::create_dir_all(dir)?;
        }
        self.model.reap_trace_dir = dir.map(Path::to_owned);
        Ok(())
    }

    fn set_reap_calibration(&mut self, enable: bool) -> Result<(), Box<dyn Error>> {
        if enable {
            if !self.state.has_prefill_state() {
                return Err("REAP calibration on GLM-5.3 requires streaming prefill (--prefill-batch > 0)".into());
            }
            self.model.reap_profile = Some(
                m3tis_format::reap::ReapProfile::new(
                    self.model.pool.catalog.layers,
                    self.model.pool.catalog.experts_per_layer,
                )
                .with_top_k(self.model.cfg.top_k),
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
        EngineHealth {
            arch: self.arch().as_str(),
            pure_attention: false,
            drafter: self.model.drafter.is_some(),
            vision: false,
            max_ctx: self.state.max_ctx,
            vram_slots: ls.vram_slots,
            ram_slots: ls.ram_slots,
            vram_am_pinned: self.model.pool.vram_cache.protected_count(),
            ram_am_pinned: self.model.pool.ram_cache.protected_count(),
            address_protected_layers: m3tis_format::moe_guardrail::MoEAddressGuardrail::for_num_layers(
                self.model.cfg.num_layers,
            )
            .effective_protected_layers(
                &self.model.pool.catalog,
                self.model
                    .cfg
                    .num_layers
                    .saturating_sub(self.model.cfg.moe_layers()),
            ),
        }
    }

    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((154841, 154842))
    }

    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        if !req.vision_spans.is_empty() {
            return Err("this model does not have a vision encoder".into());
        }
        self.model.generate_stream(
            &mut self.state,
            req.prompt_tokens,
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
}

/// Detect the model architecture from `<ckpt_dir>/config.json` (or `params.json` for Mistral 5)
/// with zero external crates.
pub fn detect_model_arch(ckpt_dir: &Path) -> Result<ModelArch, Box<dyn Error>> {
    let params_path = ckpt_dir.join("params.json");
    if params_path.exists() {
        let text = fs::read_to_string(&params_path)?;
        if text.contains("\"hybrid_layer_pattern\"")
            && text.contains("\"gdp\"")
            && text.contains("\"wide_residual\"")
        {
            return Ok(ModelArch::Mistral5);
        }
    }
    let cfg_path = ckpt_dir.join("config.json");
    if !cfg_path.exists() {
        return Ok(ModelArch::Glm5Next);
    }
    let text = fs::read_to_string(&cfg_path)?;
    detect_model_arch_from_json(&text)
}

pub fn detect_model_arch_from_json(json_text: &str) -> Result<ModelArch, Box<dyn Error>> {
    // Check `model_type` values anywhere in config.json (preferring text_config if both appear).
    let mut found_types: Vec<String> = Vec::new();
    let needle = "\"model_type\"";
    let mut rest = json_text;
    while let Some(idx) = rest.find(needle) {
        let after = &rest[idx + needle.len()..];
        if let Some(colon) = after.find(':') {
            let vpart = after[colon + 1..].trim_start();
            if let Some(stripped) = vpart.strip_prefix('"') {
                if let Some(endq) = stripped.find('"') {
                    found_types.push(stripped[..endq].to_string());
                }
            }
        }
        rest = &rest[idx + needle.len()..];
    }

    for mt in &found_types {
        match mt.as_str() {
            "glm5_next" | "glm5_next_text" | "glm4_moe" => return Ok(ModelArch::Glm5Next),
            "qwen3" => return Ok(ModelArch::Qwen3),
            "qwen3_5_moe" | "qwen3_5_moe_text" => return Ok(ModelArch::Qwen35Moe),
            "qwen3_5" | "qwen3_5_text" => return Ok(ModelArch::Qwen35Dense),
            "qwen4_exp" | "qwen4_exp_text" => return Ok(ModelArch::Qwen4Exp),
            "qwen4_moe" | "qwen4_moe_text" => return Ok(ModelArch::Qwen4Moe),
            "mimo_v2" => return Ok(ModelArch::MiMoV2),
            "inkling2" | "inkling2_text" => return Ok(ModelArch::Inkling2),
            "inkling2_loop" | "inkling2_loop_text" => return Ok(ModelArch::Inkling2Loop),
            "ernie5_5_moe" => return Ok(ModelArch::Ernie55),
            "muse_glimmer" | "muse_glimmer_text" => return Ok(ModelArch::MuseGlimmer),
            "deepseek_v4" | "deepseek_v41" | "deepseek_v41_text" => {
                return Ok(ModelArch::DeepseekV4);
            }
            "nemotron_h" => return Ok(ModelArch::NemotronH),
            _ => {}
        }
    }

    if json_text.contains("\"DeepseekV4ForCausalLM\"")
        || json_text.contains("\"DeepseekV41ForCausalLM\"")
    {
        return Ok(ModelArch::DeepseekV4);
    }
    if json_text.contains("\"NemotronHForCausalLM\"") {
        return Ok(ModelArch::NemotronH);
    }

    Err(format!(
        "unsupported or unrecognized model_type in config.json (found: {:?})",
        found_types
    )
    .into())
}

/// Shared Ark-GDN kernel shared-memory and window/rank bounds validated by both CPU preflight
/// and the Qwen3, Qwen3.5, and Qwen4 loaders (S7).
pub(crate) fn validate_ark_gdn_kernel_limits(
    cfg: &m3tis_format::ark_gdn::ArkGdnAdapterConfig,
) -> Result<(), Box<dyn Error>> {
    if cfg.sink_tokens + cfg.local_window > 256 {
        return Err(format!(
            "ark_gdn sink_tokens ({}) + local_window ({}) exceeds kernel shared-memory limit of 256",
            cfg.sink_tokens, cfg.local_window
        )
        .into());
    }
    if cfg.local_window <= cfg.block_span {
        return Err(format!(
            "ark_gdn local_window ({}) must be > block_span ({})",
            cfg.local_window, cfg.block_span
        )
        .into());
    }
    if cfg.gdn_q_lora_rank > 256 || cfg.gdn_k_lora_rank > 256 || cfg.gdn_v_lora_rank > 256 {
        return Err(format!(
            "ark_gdn LoRA ranks ({}/{}/{}) exceed kernel shared-memory limit of 256",
            cfg.gdn_q_lora_rank, cfg.gdn_k_lora_rank, cfg.gdn_v_lora_rank
        )
        .into());
    }
    if cfg.use_integral_state {
        return Err(
            "ark_gdn use_integral_state=true (Integral DeltaNet slow EMA state) is not yet supported by the M3TiS CUDA runtime kernels; export without integral state or run in Python ark-gdn"
                .into(),
        );
    }
    if cfg.adapted_layer_count() == 0 {
        return Err(
            "ark_gdn adapter has zero adapted full_attention layers after excluding keep_reader_layers"
                .into(),
        );
    }
    Ok(())
}

/// Maximum supported active MoE experts per token across M3TiS fused/graph routers.
pub const MAX_MOE_TOP_K: usize = 16;

/// Validate whether `--moe-top-k` / `--moe-topk-norm-calibration` are supported for `arch`.
pub fn validate_moe_routing_arch(
    arch: ModelArch,
    opts: &LoadOptions,
) -> Result<(), Box<dyn Error>> {
    if opts.moe_top_k.is_some()
        || opts.moe_topk_norm_calibration != MoeTopkNormCalibration::None
    {
        if !matches!(
            arch,
            ModelArch::Qwen35Moe | ModelArch::Qwen4Exp | ModelArch::Qwen4Moe
        ) {
            return Err(format!(
                "--moe-top-k / --moe-topk-norm-calibration are currently only supported for 'qwen3_5_moe', 'qwen4_exp', and 'qwen4_moe' checkpoints (detected '{}')",
                arch.as_str()
            )
            .into());
        }
        if let Some(k) = opts.moe_top_k
            && (k == 0 || k > MAX_MOE_TOP_K)
        {
            return Err(format!(
                "invalid --moe-top-k {k}: expected 1..={MAX_MOE_TOP_K}"
            )
            .into());
        }
    }
    Ok(())
}

/// Reject `--lora` for architectures whose engine never reads the adapter.
pub fn validate_lora_arch(arch: ModelArch, opts: &LoadOptions) -> Result<(), Box<dyn Error>> {
    let supported = matches!(
        arch,
        ModelArch::Qwen35Dense
            | ModelArch::Qwen35Moe
            | ModelArch::Qwen4Exp
            | ModelArch::Qwen4Moe
            | ModelArch::Inkling2Loop
            | ModelArch::Inkling2
            | ModelArch::Mistral5
    );
    if opts.lora_dir.is_some() && !supported {
        return Err(format!("the '{}' engine does not yet support --lora", arch.as_str()).into());
    }
    Ok(())
}

/// Resolve `(active_top_k, exact_norm_k)` for a softmax-routed MoE checkpoint with trained
/// expert count `k_train` and `num_experts` routed experts.
///
/// `exact_norm_k` is `0` when standard renormalization applies (including when `TokenAlpha` is
/// requested with `active_top_k == k_train`, where `mass_r / mass_{k_train} == 1`), and `k_train`
/// when `TokenAlpha` is active with `active_top_k != k_train`.
pub(crate) fn resolve_moe_routing(
    k_train: usize,
    num_experts: usize,
    opts: &LoadOptions,
) -> Result<(usize, usize), Box<dyn Error>> {
    if num_experts == 0 || k_train == 0 || k_train > num_experts {
        return Err(format!(
            "invalid checkpoint MoE routing config: num_experts_per_tok={k_train}, num_experts={num_experts}"
        )
        .into());
    }
    let max_k = MAX_MOE_TOP_K.min(num_experts);
    let active_top_k = opts.moe_top_k.unwrap_or(k_train);
    if active_top_k == 0 || active_top_k > max_k {
        return Err(format!(
            "invalid --moe-top-k {active_top_k}: expected 1..={max_k} (num_experts={num_experts})"
        )
        .into());
    }
    let norm_k = match opts.moe_topk_norm_calibration {
        MoeTopkNormCalibration::None => 0,
        MoeTopkNormCalibration::TokenAlpha => {
            if k_train > 32 {
                return Err(format!(
                    "token_alpha norm calibration requires checkpoint num_experts_per_tok <= 32 (got {k_train})"
                )
                .into());
            }
            if active_top_k != k_train {
                k_train
            } else {
                0
            }
        }
    };
    Ok((active_top_k, norm_k))
}

/// CPU-only prerequisite check mirroring [`open_engine`]'s architecture dispatch, config parsing,
/// pack validation, and Ark-GDN adapter compatibility rules without touching CUDA.
/// Validate that every MoE layer in `catalog` retains at least `top_k` live experts.
pub(crate) fn validate_pack_live_experts(
    catalog: &m3tis_format::PackCatalog,
    top_k: usize,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    for l in 0..catalog.layers {
        let live_l = catalog.layer_live_count(l);
        if live_l < top_k {
            return Err(format!(
                "{label} pruned pack layer {l} has {live_l} live experts, fewer than top_k={top_k}"
            )
            .into());
        }
    }
    Ok(())
}

pub fn preflight_engine_cpu(
    ckpt_dir: &Path,
    pack_path: &Path,
    opts: &LoadOptions,
) -> Result<ModelArch, Box<dyn Error>> {
    let arch = detect_model_arch(ckpt_dir)?;
    validate_moe_routing_arch(arch, opts)?;
    validate_lora_arch(arch, opts)?;
    if !matches!(arch, ModelArch::Glm5Next | ModelArch::Qwen3) {
        opts.reject_weight_patch()?;
    }
    crate::weight_patch::load(opts.weight_patch_path.as_deref(), arch.as_str())?;
    if opts.ark_gdn_dir.is_some()
        && !matches!(
            arch,
            ModelArch::Qwen3
                | ModelArch::Qwen35Moe
                | ModelArch::Qwen35Dense
                | ModelArch::Qwen4Exp
                | ModelArch::Qwen4Moe
        )
    {
        return Err(format!(
            "--ark-gdn is currently only supported for 'qwen3', 'qwen3_5_moe', 'qwen3_5', 'qwen4_exp', and 'qwen4_moe' checkpoints (detected '{}')",
            arch.as_str()
        )
        .into());
    }
    if opts.solospec_dir.is_some() {
        if !matches!(arch, ModelArch::Qwen35Dense | ModelArch::Qwen35Moe) {
            return Err(format!(
                "--solospec is currently only supported for 'qwen3_5' and 'qwen3_5_moe' checkpoints (detected '{}')",
                arch.as_str()
            )
            .into());
        }
        if opts.ark_gdn_dir.is_some() {
            return Err("--solospec is not yet supported together with --ark-gdn".into());
        }
        if opts.disable_drafter {
            return Err(
                "--solospec cannot be combined with --no-drafter (--solospec already disables external drafters)"
                    .into(),
            );
        }
        if opts.drafter_dir.is_some() {
            return Err("--solospec cannot be combined with --drafter".into());
        }
    }
    if opts.tiered_kv.cold_fmt == m3tis_cuda::tiered_kv::ColdKvFormat::CpuDdr5 {
        if !matches!(arch, ModelArch::Qwen4Exp | ModelArch::Qwen4Moe) {
            return Err(format!(
                "--kv-tier ddr5 is currently only supported for 'qwen4_exp' and 'qwen4_moe' checkpoints (detected '{}')",
                arch.as_str()
            )
            .into());
        }
        if opts.kv_offload_mib > 0 {
            return Err("--kv-tier ddr5 cannot be combined with --kv-offload-mib".into());
        }
        if opts.ark_gdn_dir.is_some() {
            return Err("--kv-tier ddr5 cannot be combined with --ark-gdn".into());
        }
        if opts.tiered_kv.n_sink % 4 != 0
            || opts.tiered_kv.flush_block == 0
            || opts.tiered_kv.flush_block % 4 != 0
        {
            return Err("--kv-tier ddr5 requires 4-token-aligned --kv-sink and flush_block".into());
        }
    }
    let st = m3tis_format::safetensors::SafetensorsIndex::open_dir(ckpt_dir)?;
    match arch {
        ModelArch::Glm5Next => {
            let catalog = m3tis_format::PackCatalog::open_exl3(pack_path)?;
            let cfg = crate::glm53::Glm53Config::default();
            if catalog.layers != cfg.moe_layers() || catalog.experts_per_layer != cfg.num_experts {
                return Err(format!(
                    "pack catalog mismatch: pack={}x{} vs GLM-5.3 config={}x{}",
                    catalog.layers,
                    catalog.experts_per_layer,
                    cfg.moe_layers(),
                    cfg.num_experts
                )
                .into());
            }
            cfg.block_map(pack_path, &catalog)?;
            validate_pack_live_experts(&catalog, cfg.top_k, "GLM-5.3")?;
        }
        ModelArch::Qwen3 => {
            let cfg = crate::dense_rope::DenseRopeConfig::from_ckpt_dir(ckpt_dir, &st)?;
            if let Some(ark_dir) = opts.ark_gdn_dir.as_deref() {
                let ad = m3tis_format::ark_gdn::ArkGdnAdapter::open(ark_dir)?;
                ad.validate_against_model(
                    cfg.num_layers,
                    cfg.hidden_size,
                    cfg.nh_q,
                    cfg.nh_kv,
                    cfg.head_dim,
                    cfg.qk_norm,
                )?;
                if ad.config.layer_sliding_windows.is_some() {
                    return Err(
                        "sliding-window hybrid adapters (Gemma 3) are not yet supported in DenseRopeEngine"
                            .into(),
                    );
                }
                validate_ark_gdn_kernel_limits(&ad.config)?;
            }
        }
        ModelArch::DeepseekV4 => {
            crate::deepseek_v4::DeepseekV4Engine::preflight_cpu(ckpt_dir, pack_path, opts, &st)?
        }
        ModelArch::Ernie55 => {
            crate::ernie55::Ernie55Engine::preflight_cpu(ckpt_dir, pack_path)?;
        }
        ModelArch::Mistral5 => {
            crate::mistral5::Mistral5Engine::preflight_cpu(ckpt_dir, pack_path)?;
        }
        ModelArch::MuseGlimmer => {
            crate::muse_glimmer::MuseGlimmerEngine::preflight_cpu(ckpt_dir)?;
        }
        ModelArch::NemotronH => {
            crate::nemotron_h::NemotronHEngine::preflight_cpu(ckpt_dir)?;
        }
        ModelArch::Qwen35Dense | ModelArch::Qwen35Moe => {
            let cfg = crate::qwen35_moe::Qwen35MoeConfig::from_checkpoint(ckpt_dir, &st)?;
            if !cfg.is_dense {
                let (eff_top_k, _) = resolve_moe_routing(cfg.num_experts_per_tok, cfg.num_experts, opts)?;
                let catalog = m3tis_format::PackCatalog::open_exl3(pack_path)?;
                if catalog.layers != cfg.num_hidden_layers
                    || catalog.experts_per_layer != cfg.num_experts
                {
                    return Err(format!(
                        "pack catalog mismatch: pack={}x{} vs config={}x{}",
                        catalog.layers,
                        catalog.experts_per_layer,
                        cfg.num_hidden_layers,
                        cfg.num_experts
                    )
                    .into());
                }
                validate_pack_live_experts(&catalog, eff_top_k, "Qwen3.5")?;
            }
            if let Some(ark_dir) = opts.ark_gdn_dir.as_deref() {
                let ad = m3tis_format::ark_gdn::ArkGdnAdapter::open(ark_dir)?;
                let full_attn_mask: Vec<bool> = cfg
                    .layer_types
                    .iter()
                    .map(|&t| t == crate::qwen35_moe::LayerKind::FullAttention)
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
                validate_ark_gdn_kernel_limits(&ad.config)?;
                if !opts.disable_drafter
                    && opts.drafter_dir.is_some()
                    && ad.config.local_window.saturating_sub(ad.config.block_span) < 16
                {
                    return Err(format!(
                        "ark_gdn local_window ({}) - block_span ({}) must be >= 16 for DFlash speculative verify",
                        ad.config.local_window, ad.config.block_span
                    )
                    .into());
                }
            }
            if let Some(ss_dir) = opts.solospec_dir.as_deref() {
                crate::qwen35_moe::validate_solospec_cpu(ckpt_dir, &cfg, ss_dir)?;
            }
        }
        ModelArch::Qwen4Exp | ModelArch::Qwen4Moe => {
            crate::qwen4_exp::preflight_cpu(ckpt_dir, &st, pack_path, opts)?;
        }
        ModelArch::Inkling2Loop | ModelArch::Inkling2 => {
            let cfg = crate::inkling2::Inkling2Config::from_ckpt_dir(ckpt_dir)?;
            let expert_prefix = "model.llm.layers.0.mlp.experts.0.gate_proj";
            let tiered_exl3 = !cfg.has_loop()
                || st.tensors.contains_key(&format!("{expert_prefix}.suh"))
                || st.tensors.contains_key(&format!("{expert_prefix}.trellis"));
            if tiered_exl3 {
                let eff_pack = if pack_path.as_os_str().is_empty() {
                    ckpt_dir.join("experts.m3tis")
                } else {
                    pack_path.to_path_buf()
                };
                let pack = m3tis_format::PackCatalog::open(&eff_pack).map_err(|e| {
                    format!(
                        "cannot open Inkling-2 expert pack {} ({e})",
                        eff_pack.display()
                    )
                })?;
                crate::inkling2_exl3::validate_pack(ckpt_dir, &st, &eff_pack, &pack, &cfg)?;
            }
        }
        other => {
            return Err(format!(
                "detected architecture '{}' from config.json, which is not yet wired into this build of M3TiS",
                other.as_str()
            )
            .into());
        }
    }
    Ok(arch)
}

/// Open the appropriate [`InferenceEngine`] implementation for `<ckpt_dir>`.
pub fn open_engine(
    ctx: &Arc<CudaContext>,
    ckpt_dir: &Path,
    pack_path: &Path,
    opts: &LoadOptions,
) -> Result<Box<dyn InferenceEngine>, Box<dyn Error>> {
    let arch = detect_model_arch(ckpt_dir)?;
    validate_moe_routing_arch(arch, opts)?;
    validate_lora_arch(arch, opts)?;
    if opts.ark_gdn_dir.is_some()
        && !matches!(
            arch,
            ModelArch::Qwen3
                | ModelArch::Qwen35Moe
                | ModelArch::Qwen35Dense
                | ModelArch::Qwen4Exp
                | ModelArch::Qwen4Moe
        )
    {
        return Err(format!(
            "--ark-gdn is currently only supported for 'qwen3', 'qwen3_5_moe', 'qwen3_5', 'qwen4_exp', and 'qwen4_moe' checkpoints (detected '{}')",
            arch.as_str()
        )
        .into());
    }
    if opts.solospec_dir.is_some() {
        if !matches!(arch, ModelArch::Qwen35Dense | ModelArch::Qwen35Moe) {
            return Err(format!(
                "--solospec is currently only supported for 'qwen3_5' and 'qwen3_5_moe' checkpoints (detected '{}')",
                arch.as_str()
            )
            .into());
        }
        if opts.ark_gdn_dir.is_some() {
            return Err("--solospec is not yet supported together with --ark-gdn".into());
        }
        if opts.disable_drafter {
            return Err(
                "--solospec cannot be combined with --no-drafter (--solospec already disables external drafters)"
                    .into(),
            );
        }
        if opts.drafter_dir.is_some() {
            return Err("--solospec cannot be combined with --drafter".into());
        }
    }
    if opts.tiered_kv.cold_fmt == m3tis_cuda::tiered_kv::ColdKvFormat::CpuDdr5 {
        if !matches!(arch, ModelArch::Qwen4Exp | ModelArch::Qwen4Moe) {
            return Err(format!(
                "--kv-tier ddr5 is currently only supported for 'qwen4_exp' and 'qwen4_moe' checkpoints (detected '{}')",
                arch.as_str()
            )
            .into());
        }
        if opts.kv_offload_mib > 0 {
            return Err("--kv-tier ddr5 cannot be combined with --kv-offload-mib".into());
        }
        if opts.ark_gdn_dir.is_some() {
            return Err("--kv-tier ddr5 cannot be combined with --ark-gdn".into());
        }
        if opts.tiered_kv.n_sink % 4 != 0
            || opts.tiered_kv.flush_block == 0
            || opts.tiered_kv.flush_block % 4 != 0
        {
            return Err("--kv-tier ddr5 requires 4-token-aligned --kv-sink and flush_block".into());
        }
    }
    match arch {
        ModelArch::Glm5Next => Ok(Box::new(Glm53Engine::load(ctx, ckpt_dir, pack_path, opts)?)),
        ModelArch::Qwen3 => Ok(Box::new(crate::dense_rope::DenseRopeEngine::load(ctx, ckpt_dir, opts)?)),
        ModelArch::DeepseekV4 => Ok(Box::new(crate::deepseek_v4::DeepseekV4Engine::load(ctx, ckpt_dir, pack_path, opts)?)),
        ModelArch::Ernie55 => Ok(Box::new(crate::ernie55::Ernie55Engine::load(ctx, ckpt_dir, pack_path, opts)?)),
        ModelArch::Mistral5 => Ok(Box::new(crate::mistral5::Mistral5Engine::load(ctx, ckpt_dir, pack_path, opts)?)),
        ModelArch::MuseGlimmer => Ok(Box::new(crate::muse_glimmer::MuseGlimmerEngine::load(ctx, ckpt_dir, opts)?)),
        ModelArch::NemotronH => Ok(Box::new(crate::nemotron_h::NemotronHEngine::load(ctx, ckpt_dir, opts)?)),
        ModelArch::Qwen35Dense | ModelArch::Qwen35Moe => {
            Ok(Box::new(Qwen35MoeEngine::load(ctx, ckpt_dir, pack_path, opts)?))
        }
        ModelArch::Qwen4Exp | ModelArch::Qwen4Moe => {
            Ok(Box::new(crate::qwen4_exp::Qwen4ExpEngine::load(ctx, ckpt_dir, pack_path, opts)?))
        }
        ModelArch::Inkling2Loop | ModelArch::Inkling2 => {
            Ok(Box::new(Inkling2LoopEngine::load_with_pack(ctx, ckpt_dir, pack_path, opts)?))
        }
        other => Err(format!(
            "detected architecture '{}' from config.json, which is not yet wired into this build of M3TiS",
            other.as_str()
        )
        .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_model_arch_from_config_json() {
        assert_eq!(
            detect_model_arch_from_json(r#"{"text_config":{"model_type":"glm5_next_text"},"model_type":"glm5_next"}"#)
                .unwrap(),
            ModelArch::Glm5Next
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"text_config":{"model_type":"qwen3_5_moe_text"}}"#).unwrap(),
            ModelArch::Qwen35Moe
        );
        assert_eq!(
            detect_model_arch_from_json(
                r#"{"vision_config":{"model_type":"qwen3_5_vision"},"text_config":{"model_type":"qwen3_5_text"},"model_type":"qwen3_5"}"#
            )
            .unwrap(),
            ModelArch::Qwen35Dense
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"text_config":{"model_type":"qwen4_exp_text"}}"#).unwrap(),
            ModelArch::Qwen4Exp
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"text_config":{"model_type":"qwen4_moe_text"},"model_type":"qwen4_moe"}"#)
                .unwrap(),
            ModelArch::Qwen4Moe
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"model_type":"mimo_v2"}"#).unwrap(),
            ModelArch::MiMoV2
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"text_config":{"model_type":"inkling2_loop_text"}}"#).unwrap(),
            ModelArch::Inkling2Loop
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"model_type":"inkling2"}"#).unwrap(),
            ModelArch::Inkling2
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"text_config":{"model_type":"inkling2_text"}}"#).unwrap(),
            ModelArch::Inkling2
        );
        assert_eq!(
            detect_model_arch_from_json(r#"{"model_type":"ernie5_5_moe"}"#).unwrap(),
            ModelArch::Ernie55
        );
        assert!(detect_model_arch_from_json(r#"{"model_type":"unknown_arch"}"#).is_err());
    }

    #[test]
    fn branch_max_suffix_steps_saturates_extreme_max_tokens() {
        // Must never wrap in release mode when `max_tokens == usize::MAX` + non-empty suffix
        assert_eq!(branch_max_suffix_steps(100, 5, usize::MAX, 0, 4096), 3996);
        assert_eq!(branch_max_suffix_steps(100, 0, usize::MAX, 1, 4096), 3996);
        // Exact counts for short runs
        assert_eq!(branch_max_suffix_steps(100, 0, 1, 1, 4096), 1);
        assert_eq!(branch_max_suffix_steps(100, 0, 10, 1, 4096), 9);
        assert_eq!(branch_max_suffix_steps(100, 3, 1, 0, 4096), 3);
        assert_eq!(branch_max_suffix_steps(100, 3, 10, 0, 4096), 12);
    }

    #[test]
    fn derive_branch_seed_avoids_rng_aliasing_across_all_engines() {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        let qwen_glm_eff = |s: u64| if s == 0 { GOLDEN } else { s };
        let inkling_eff = |s: u64| {
            let x = s ^ GOLDEN;
            if x == 0 { GOLDEN } else { x }
        };
        for base in [0u64, 1, 42, GOLDEN, u64::MAX] {
            let seeds: Vec<u64> = (0..MAX_SHARED_PREFIX_BATCH)
                .map(|i| derive_branch_seed(base, i))
                .collect();
            assert_eq!(seeds[0], base);
            let mut qset = std::collections::HashSet::new();
            let mut iset = std::collections::HashSet::new();
            for &s in &seeds {
                assert!(qset.insert(qwen_glm_eff(s)), "Qwen/GLM RNG alias for base={base}: {seeds:?}");
                assert!(iset.insert(inkling_eff(s)), "Inkling RNG alias for base={base}: {seeds:?}");
            }
        }
    }

    #[test]
    fn alloc_wave_with_oom_backoff_shrinks_falls_back_and_propagates_non_oom() {
        let oom_err = || -> Box<dyn Error> {
            Box::new(m3tis_cuda::CudaError {
                op: "cuMemAlloc",
                code: 2,
                msg: "CUDA_ERROR_OUT_OF_MEMORY".to_owned(),
            })
        };
        let other_err = || -> Box<dyn Error> {
            Box::new(m3tis_cuda::CudaError {
                op: "cuStreamSynchronize",
                code: 700,
                msg: "CUDA_ERROR_ILLEGAL_ADDRESS".to_owned(),
            })
        };

        // 1. Shrinks 8 -> 4 -> 2 and succeeds once wave_b <= 2, emitting tokens only after alloc
        let mut attempts = Vec::new();
        let outcome = alloc_wave_with_oom_backoff(8, |wb| {
            attempts.push(wb);
            if wb > 2 { Err(oom_err()) } else { Ok(wb * 10) }
        })
        .unwrap();
        assert_eq!(attempts, vec![8, 4, 2]);
        assert_eq!(outcome, WaveAllocOutcome::Allocated { ws: 20, wave_b: 2 });

        // 2. Falls back to scalar cleanly when even wave_b == 1 OOMs
        let mut attempts2 = Vec::new();
        let outcome2: WaveAllocOutcome<usize> = alloc_wave_with_oom_backoff(4, |wb| {
            attempts2.push(wb);
            Err(oom_err())
        })
        .unwrap();
        assert_eq!(attempts2, vec![4, 2, 1]);
        assert_eq!(outcome2, WaveAllocOutcome::FallbackScalar);

        // 3. Non-OOM CUDA error propagates immediately without retry
        let mut attempts3 = Vec::new();
        let res3: Result<WaveAllocOutcome<usize>, _> = alloc_wave_with_oom_backoff(4, |wb| {
            attempts3.push(wb);
            Err(other_err())
        });
        assert_eq!(attempts3, vec![4]);
        assert!(res3.is_err());

        // 4. Full-capacity (>512 rows) upfront reservation with deferred first tokens guarantees
        //    zero mid-stream growth and exactly one complete token stream per branch on OOM backoff.
        let need_rows = 1024usize;
        let max_vram_rows = 2048usize; // fits wave_b=2 * 1024 rows, OOMs wave_b=4 * 1024 rows
        let mut emitted: Vec<Vec<i32>> = vec![Vec::new(); 4];
        let mut cursor = 0usize;
        while cursor < 4 {
            let rem = 4 - cursor;
            let outcome = alloc_wave_with_oom_backoff(rem, |wb| {
                if wb * need_rows > max_vram_rows {
                    Err(oom_err())
                } else {
                    Ok(wb * need_rows)
                }
            })
            .unwrap();
            match outcome {
                WaveAllocOutcome::Allocated { ws: reserved_rows, wave_b } => {
                    assert_eq!(reserved_rows, wave_b * need_rows);
                    for bi in cursor..cursor + wave_b {
                        // Deferred first token + full >512 decode with zero mid-stream realloc!
                        emitted[bi].push(100 + bi as i32);
                        emitted[bi].push(200 + bi as i32);
                    }
                    cursor += wave_b;
                }
                WaveAllocOutcome::FallbackScalar => {
                    emitted[cursor].push(100 + cursor as i32);
                    emitted[cursor].push(200 + cursor as i32);
                    cursor += 1;
                }
            }
        }
        assert_eq!(
            emitted,
            vec![vec![100, 200], vec![101, 201], vec![102, 202], vec![103, 203]]
        );
    }

    #[test]
    fn aggregate_batch_metrics_is_order_independent_and_preserves_cold_shared_prefill() {
        let mut pf_delta = PoolStats::default();
        pf_delta.vram_hits = 120;
        let mut s_wave = PoolStats::default();
        s_wave.vram_hits = 120;
        let mut e_native = PoolStats::default();
        e_native.vram_hits = 170;
        let mut s_scalar = PoolStats::default();
        s_scalar.vram_hits = 170;
        let mut e_scalar = PoolStats::default();
        e_scalar.vram_hits = 200;

        let native_choice = BatchSeqResult {
            generated_tokens: vec![1],
            finish_reason: "length",
            prompt_tokens: 80,
            prefix_cached_tokens: 0,
            prefix_from_disk: false,
            executed_steps: 74,
            shared_prefill_tokens: 16,
            shared_prefill_secs: 0.1,
            shared_prefill_cached_tokens: Some(0),
            shared_prefill_pool_delta: pf_delta,
            wave_prefill_tokens: 16,
            wave_prefill_secs: 0.05,
            scalar_prefill_tokens: 0,
            scalar_prefill_secs: 0.0,
            decode_secs: 0.5,
            spec_stats: SpecDecodeStats::default(),
            wave_id: 1,
            pool_stats_start: s_wave,
            pool_stats: e_native,
            native_batched: true,
        };
        let scalar_fallback_choice = BatchSeqResult {
            generated_tokens: vec![2],
            finish_reason: "stop",
            prompt_tokens: 80,
            // Internal self-cache hit after shared prefill must NOT leak as cold cached_tokens!
            prefix_cached_tokens: 80,
            prefix_from_disk: false,
            executed_steps: 20,
            shared_prefill_tokens: 16,
            shared_prefill_secs: 0.1,
            shared_prefill_cached_tokens: Some(0),
            shared_prefill_pool_delta: pf_delta,
            wave_prefill_tokens: 0,
            wave_prefill_secs: 0.0,
            scalar_prefill_tokens: 80,
            scalar_prefill_secs: 0.3,
            decode_secs: 1.0,
            spec_stats: SpecDecodeStats {
                rounds: 4,
                total_drafted: 16,
                total_accepted: 12,
                ..SpecDecodeStats::default()
            },
            wave_id: 2,
            pool_stats_start: s_scalar,
            pool_stats: e_scalar,
            native_batched: false,
        };

        let native_first = aggregate_batch_metrics(&[
            native_choice.clone(),
            scalar_fallback_choice.clone(),
        ]);
        let scalar_first = aggregate_batch_metrics(&[
            scalar_fallback_choice.clone(),
            native_choice.clone(),
        ]);

        for agg in [native_first, scalar_first] {
            // 16 shared + 16 wave restore + 80 scalar = 112 timed prefill tokens matching 0.45s
            assert_eq!(agg.prefill_tokens, 112);
            assert!((agg.prefill_secs - 0.45).abs() < 1e-9, "expected 100ms + 50ms + 300ms = 450ms, got {}", agg.prefill_secs);
            assert!((agg.decode_secs - 1.5).abs() < 1e-9, "expected 0.5s + 1.0s = 1.5s, got {}", agg.decode_secs);
            assert_eq!(agg.prefix_cached_tokens, 0, "cold shared prefill must stay 0");
            assert!(agg.native_batched, "mixed native+scalar must report native_batched=true");
            assert_eq!(agg.pool_delta.vram_hits, 200, "expected 120 + 50 + 30 = 200");
            assert_eq!(agg.spec_stats.rounds, 4);
            assert_eq!(agg.spec_stats.total_accepted, 12);
        }

        // Native-only divergent batch counts shared + wave restore once (deduped across same wave).
        let native_only = aggregate_batch_metrics(&[native_choice.clone(), native_choice]);
        assert_eq!(native_only.prefill_tokens, 32);
        assert!((native_only.prefill_secs - 0.15).abs() < 1e-9);
        assert!((native_only.decode_secs - 0.5).abs() < 1e-9);

        // Two scalar passes (no shared prefill, e.g. n=2 with cache off) sum BOTH token counts & durations!
        let mut scalar_only = scalar_fallback_choice.clone();
        scalar_only.shared_prefill_tokens = 0;
        scalar_only.shared_prefill_secs = 0.0;
        scalar_only.shared_prefill_cached_tokens = None;
        scalar_only.shared_prefill_pool_delta = PoolStats::default();
        scalar_only.prefix_cached_tokens = 0;
        let two_scalar = aggregate_batch_metrics(&[scalar_only.clone(), scalar_only.clone()]);
        assert_eq!(two_scalar.prefill_tokens, 160, "expected 80 + 80 = 160 scalar prefill tokens");
        assert!((two_scalar.prefill_secs - 0.6).abs() < 1e-9);

        // Leading zero-token scalar no-op branch must not hide a real cache hit on the next scalar branch,
        // and scalar cache metrics must be invariant to choice order (selecting lowest wave_id).
        let mut zero_noop = scalar_only.clone();
        zero_noop.wave_id = 1;
        zero_noop.scalar_prefill_tokens = 0;
        zero_noop.scalar_prefill_secs = 0.0;
        zero_noop.decode_secs = 0.0;
        zero_noop.prefix_cached_tokens = 0;
        let mut warm_scalar = scalar_only.clone();
        warm_scalar.wave_id = 2;
        warm_scalar.prefix_cached_tokens = 64;
        assert_eq!(
            aggregate_batch_metrics(&[zero_noop.clone(), warm_scalar.clone()]).prefix_cached_tokens,
            64
        );
        assert_eq!(
            aggregate_batch_metrics(&[warm_scalar.clone(), zero_noop]).prefix_cached_tokens,
            64
        );
        let mut cold_wave1 = scalar_only;
        cold_wave1.wave_id = 1;
        cold_wave1.prefix_cached_tokens = 0;
        assert_eq!(
            aggregate_batch_metrics(&[cold_wave1.clone(), warm_scalar.clone()]).prefix_cached_tokens,
            0
        );
        assert_eq!(
            aggregate_batch_metrics(&[warm_scalar, cold_wave1]).prefix_cached_tokens,
            0
        );

        // Coalesced peer that ONLY took dynamic scalar fallback still reports cold cached=0, shared pf delta, and spec stats!
        let peer_only_scalar = aggregate_batch_metrics(&[scalar_fallback_choice]);
        assert_eq!(peer_only_scalar.prefill_tokens, 96, "expected 16 shared + 80 scalar");
        assert_eq!(peer_only_scalar.prefix_cached_tokens, 0);
        assert!((peer_only_scalar.prefill_secs - 0.4).abs() < 1e-9);
        assert!((peer_only_scalar.decode_secs - 1.0).abs() < 1e-9);
        assert_eq!(peer_only_scalar.pool_delta.vram_hits, 150, "expected 120 shared + 30 scalar = 150");
        assert_eq!(peer_only_scalar.spec_stats.rounds, 4);
        assert_eq!(peer_only_scalar.spec_stats.total_accepted, 12);
        assert!(!peer_only_scalar.native_batched);
    }

    #[test]
    fn default_batch_fallback_validates_all_prompt_lengths_before_callbacks() {
        struct MockEngine {
            max_ctx: usize,
            summary: LoadSummary,
            calls: usize,
        }
        impl InferenceEngine for MockEngine {
            fn arch(&self) -> ModelArch {
                ModelArch::Glm5Next
            }
            fn chat_template(&self) -> ChatTemplateKind {
                ChatTemplateKind::Glm5
            }
            fn load_summary(&self) -> &LoadSummary {
                &self.summary
            }
            fn max_ctx(&self) -> usize {
                self.max_ctx
            }
            fn has_drafter(&self) -> bool {
                false
            }
            fn pool_stats(&self) -> PoolStats {
                PoolStats::default()
            }
            fn expert_hits(&self) -> &[u64] {
                &[]
            }
            fn health(&self) -> EngineHealth {
                EngineHealth {
                    arch: "glm5_next",
                    pure_attention: false,
                    drafter: false,
                    vision: false,
                    max_ctx: self.max_ctx,
                    vram_slots: 0,
                    ram_slots: 0,
                    vram_am_pinned: 0,
                    ram_am_pinned: 0,
                    address_protected_layers: Vec::new(),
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
                self.calls += 1;
                let mut generated = Vec::new();
                if req.max_tokens > 0 {
                    generated.push(42);
                    let _ = on_token(42);
                }
                Ok(GenerateResult {
                    prompt_tokens: req.prompt_tokens.len(),
                    generated_tokens: generated,
                    finish_reason: "length",
                    ..GenerateResult::default()
                })
            }
        }

        let summary = LoadSummary {
            load_secs: 0.0,
            dense_vram_mib: 0.0,
            drafter_vram_mib: 0.0,
            state_vram_mib: 0.0,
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
        let mut eng = MockEngine {
            max_ctx: 8,
            summary,
            calls: 0,
        };
        let prefix = [1, 2, 3, 4];
        let ok_suffix = [5, 6, 7, 8]; // total 8 == max_ctx
        let over_suffix = [5, 6, 7, 8, 9]; // total 9 > max_ctx

        // 1. Oversized later branch (even with max_tokens == 0) must fail before branch 0 streams.
        let mut events = 0usize;
        let err = eng
            .generate_batch_shared_prefix(
                &SharedPrefixBatchRequest {
                    shared_prefix_tokens: &prefix,
                    shared_vision_spans: &[],
                    seqs: &[
                        BatchSeqSpec {
                            suffix_tokens: &ok_suffix,
                            max_tokens: 4,
                            temperature: 0.0,
                            top_p: 1.0,
                            min_p: 0.0,
                            seed: 1,
                        },
                        BatchSeqSpec {
                            suffix_tokens: &over_suffix,
                            max_tokens: 0,
                            temperature: 0.0,
                            top_p: 1.0,
                            min_p: 0.0,
                            seed: 2,
                        },
                    ],
                    max_drafts: 0,
                    conf_threshold: 0.0,
                    fwd_opts: ForwardOpts::default(),
                },
                &mut |_| {
                    events += 1;
                    true
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("max_ctx"), "unexpected error: {err}");
        assert_eq!(events, 0, "no callbacks may fire before prompt-length validation");
        assert_eq!(eng.calls, 0);

        // 2. Exact `len == max_ctx` succeeds.
        let ok = eng
            .generate_batch_shared_prefix(
                &SharedPrefixBatchRequest {
                    shared_prefix_tokens: &prefix,
                    shared_vision_spans: &[],
                    seqs: &[BatchSeqSpec {
                        suffix_tokens: &ok_suffix,
                        max_tokens: 1,
                        temperature: 0.0,
                        top_p: 1.0,
                        min_p: 0.0,
                        seed: 1,
                    }],
                    max_drafts: 0,
                    conf_threshold: 0.0,
                    fwd_opts: ForwardOpts::default(),
                },
                &mut |_| {
                    events += 1;
                    true
                },
            )
            .unwrap();
        assert_eq!(ok.seqs.len(), 1);
        assert_eq!(ok.seqs[0].prompt_tokens, 8);
        assert_eq!(eng.calls, 1);
        assert_eq!(events, 2); // Token + BranchDone
    }

    #[test]
    fn validate_ark_gdn_kernel_limits_enforces_shared_memory_bounds() {
        let mk = |sink: usize, local: usize, span: usize, rq: usize, rk: usize, rv: usize| {
            let s = format!(
                r#"{{
                    "adapter_type": "block_exit_ark_gdn",
                    "m3tis_adapter_version": 1,
                    "vocab_size": 16,
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_hidden_layers": 1,
                    "num_heads": 2,
                    "num_kv_heads": 2,
                    "head_dim": 128,
                    "qk_norm": false,
                    "sink_tokens": {sink},
                    "local_window": {local},
                    "block_span": {span},
                    "kv_block_size": 16,
                    "gdn_q_lora_rank": {rq},
                    "gdn_k_lora_rank": {rk},
                    "gdn_v_lora_rank": {rv},
                    "rope_linear_factor": 1.0
                }}"#
            );
            m3tis_format::ark_gdn::ArkGdnAdapterConfig::parse_json_str(&s).unwrap()
        };
        assert!(validate_ark_gdn_kernel_limits(&mk(4, 128, 16, 16, 16, 8)).is_ok());
        assert!(validate_ark_gdn_kernel_limits(&mk(4, 252, 16, 256, 256, 256)).is_ok());
        assert!(validate_ark_gdn_kernel_limits(&mk(5, 252, 16, 16, 16, 8)).is_err());
        let mut eq_span = mk(4, 32, 16, 16, 16, 8);
        eq_span.local_window = eq_span.block_span;
        assert!(validate_ark_gdn_kernel_limits(&eq_span).is_err());
        assert!(validate_ark_gdn_kernel_limits(&mk(4, 128, 16, 320, 16, 8)).is_err());
        assert!(validate_ark_gdn_kernel_limits(&mk(4, 128, 16, 16, 257, 8)).is_err());
        assert!(validate_ark_gdn_kernel_limits(&mk(4, 128, 16, 16, 16, 257)).is_err());

        let mut with_int = mk(4, 128, 16, 16, 16, 8);
        with_int.use_integral_state = true;
        let err = validate_ark_gdn_kernel_limits(&with_int)
            .unwrap_err()
            .to_string();
        assert!(err.contains("use_integral_state"), "{err}");

        let mut all_readers = mk(4, 128, 16, 16, 16, 8);
        all_readers.keep_reader_layers = vec![0];
        let err = validate_ark_gdn_kernel_limits(&all_readers)
            .unwrap_err()
            .to_string();
        assert!(err.contains("zero adapted"), "{err}");
    }

    #[test]
    fn resolve_moe_routing_and_arch_validation() {
        let mut opts = LoadOptions::default();
        assert_eq!(resolve_moe_routing(8, 256, &opts).unwrap(), (8, 0));
        assert!(validate_moe_routing_arch(ModelArch::Qwen3, &opts).is_ok());

        opts.moe_top_k = Some(4);
        opts.moe_topk_norm_calibration = MoeTopkNormCalibration::TokenAlpha;
        assert_eq!(resolve_moe_routing(8, 256, &opts).unwrap(), (4, 8));
        assert!(validate_moe_routing_arch(ModelArch::Qwen35Moe, &opts).is_ok());
        assert!(validate_moe_routing_arch(ModelArch::Qwen4Exp, &opts).is_ok());
        assert!(validate_moe_routing_arch(ModelArch::Qwen4Moe, &opts).is_ok());
        assert!(validate_moe_routing_arch(ModelArch::Qwen35Dense, &opts).is_err());
        assert!(validate_moe_routing_arch(ModelArch::Glm5Next, &opts).is_err());

        opts.moe_top_k = Some(16);
        assert_eq!(resolve_moe_routing(8, 256, &opts).unwrap(), (16, 8));
        assert_eq!(resolve_moe_routing(10, 512, &opts).unwrap(), (16, 10));

        // Same active top_k as k_train collapses exact norm_k to 0 (identity mass ratio).
        opts.moe_top_k = Some(8);
        assert_eq!(resolve_moe_routing(8, 256, &opts).unwrap(), (8, 0));

        // Out-of-bounds top_k rejected cleanly.
        opts.moe_top_k = Some(0);
        assert!(resolve_moe_routing(8, 256, &opts).is_err());
        opts.moe_top_k = Some(MAX_MOE_TOP_K + 1);
        assert!(resolve_moe_routing(8, 256, &opts).is_err());
        opts.moe_top_k = Some(12);
        assert!(resolve_moe_routing(4, 8, &opts).is_err());
    }

    #[test]
    fn default_generate_stream_with_cache_ops_enforces_hybrid_guard_and_excision() {
        struct CapEngine {
            pure_attention: bool,
            max_ctx: usize,
            summary: LoadSummary,
            seen_prompts: Vec<Vec<i32>>,
        }
        impl InferenceEngine for CapEngine {
            fn arch(&self) -> ModelArch {
                if self.pure_attention {
                    ModelArch::Qwen3
                } else {
                    ModelArch::Qwen35Moe
                }
            }
            fn chat_template(&self) -> ChatTemplateKind {
                ChatTemplateKind::ChatMl
            }
            fn load_summary(&self) -> &LoadSummary {
                &self.summary
            }
            fn max_ctx(&self) -> usize {
                self.max_ctx
            }
            fn has_drafter(&self) -> bool {
                false
            }
            fn pool_stats(&self) -> PoolStats {
                PoolStats::default()
            }
            fn expert_hits(&self) -> &[u64] {
                &[]
            }
            fn health(&self) -> EngineHealth {
                EngineHealth {
                    arch: self.arch().as_str(),
                    pure_attention: self.pure_attention,
                    drafter: false,
                    vision: false,
                    max_ctx: self.max_ctx,
                    vram_slots: 0,
                    ram_slots: 0,
                    vram_am_pinned: 0,
                    ram_am_pinned: 0,
                    address_protected_layers: Vec::new(),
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
                self.seen_prompts.push(req.prompt_tokens.to_vec());
                let _ = on_token(99);
                Ok(GenerateResult {
                    prompt_tokens: req.prompt_tokens.len(),
                    prefix_cached_tokens: 0,
                    prefix_from_disk: false,
                    generated_tokens: vec![99],
                    decode_steps: 1,
                    prefill_secs: 0.0,
                    decode_secs: 0.0,
                    spec_stats: SpecDecodeStats::default(),
                    finish_reason: "stop",
                })
            }
        }

        let prompt = [10, 20, 30, 40, 50, 60];
        let req = GenerateRequest {
            prompt_tokens: &prompt,
            vision_spans: &[],
            max_tokens: 4,
            max_drafts: 0,
            conf_threshold: 0.0,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 1,
            fwd_opts: ForwardOpts::default(),
        };

        let mut hybrid = CapEngine {
            pure_attention: false,
            max_ctx: 64,
            summary: LoadSummary::default(),
            seen_prompts: Vec::new(),
        };
        let ops_no_approx = AkvCacheOps::normalize(&[(2, 4)], true, false).unwrap();
        let err = hybrid
            .generate_stream_with_cache_ops(&req, Some(&ops_no_approx), &mut |_| true)
            .unwrap_err();
        assert!(err.to_string().contains("pure_attention=false"), "{err}");
        assert!(hybrid.seen_prompts.is_empty());

        let ops_approx = AkvCacheOps::normalize(&[(2, 4)], true, true).unwrap();
        let ok = hybrid
            .generate_stream_with_cache_ops(&req, Some(&ops_approx), &mut |_| true)
            .unwrap();
        assert_eq!(ok.prompt_tokens, 4);
        assert_eq!(hybrid.seen_prompts, vec![vec![10, 20, 50, 60]]);
    }

    #[test]
    fn gpu_wsp_unsupported_engines_and_preflight_reject_edits() {
        let ctx = CudaContext::new(0).unwrap();
        let dir = crate::wsp_probe::tests::TempDir::new("unsupported");
        let opts = LoadOptions {
            weight_patch_path: Some(dir.0.join("unused.safetensors")),
            ..LoadOptions::default()
        };
        for arch in ["qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4_moe", "inkling2",
                     "inkling2_loop", "ernie5_5_moe", "muse_glimmer", "mistral5"] {
            if arch == "mistral5" {
                fs::write(dir.0.join("params.json"),
                    r#"{"hybrid_layer_pattern":[],"gdp":true,"wide_residual":true}"#).unwrap();
            } else {
                fs::write(dir.0.join("config.json"), format!(r#"{{"model_type":"{arch}"}}"#)).unwrap();
            }
            let cpu = preflight_engine_cpu(&dir.0, Path::new(""), &opts).unwrap_err();
            let gpu = open_engine(&ctx, &dir.0, Path::new(""), &opts).err().unwrap();
            for error in [cpu, gpu] {
                assert!(error.to_string().contains("--weight-patch"), "{arch}: {error}");
            }
        }
    }

    #[test]
    fn gpu_lora_is_rejected_by_engines_that_ignore_it() {
        let ctx = CudaContext::new(0).unwrap();
        let dir = crate::wsp_probe::tests::TempDir::new("lora_unsupported");
        let opts = LoadOptions { lora_dir: Some(dir.0.join("adapter")), ..LoadOptions::default() };
        for arch in ["glm5_next", "qwen3", "mimo_v2", "ernie5_5_moe", "muse_glimmer", "nemotron_h", "deepseek_v4"] {
            fs::write(dir.0.join("config.json"), format!(r#"{{"model_type":"{arch}"}}"#)).unwrap();
            let cpu = preflight_engine_cpu(&dir.0, Path::new(""), &opts).unwrap_err();
            let gpu = open_engine(&ctx, &dir.0, Path::new(""), &opts).err().unwrap();
            for error in [cpu, gpu] {
                assert!(error.to_string().contains("does not yet support --lora"), "{arch}: {error}");
            }
        }
    }

    #[test]
    fn validate_lora_arch_accepts_only_engines_that_read_adapters() {
        use ModelArch::*;
        let opts = LoadOptions { lora_dir: Some("adapter".into()), ..LoadOptions::default() };
        for arch in [Qwen35Dense, Qwen35Moe, Qwen4Exp, Qwen4Moe, Inkling2Loop, Inkling2, Mistral5] {
            validate_lora_arch(arch, &opts).unwrap();
        }
        for arch in [Glm5Next, Qwen3, MiMoV2, Ernie55, MuseGlimmer, NemotronH, DeepseekV4] {
            let err = validate_lora_arch(arch, &opts).unwrap_err().to_string();
            assert!(err.contains("does not yet support --lora"), "{err}");
            validate_lora_arch(arch, &LoadOptions::default()).unwrap();
        }
    }

    #[test]
    fn preflight_solospec_guards_arch_and_conflicts() {
        let base = std::env::temp_dir().join(format!(
            "m3tis_preflight_solospec_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let q3_dir = base.join("qwen3");
        let q35_dir = base.join("qwen35");
        let fake_ss = base.join("ss");
        fs::create_dir_all(&q3_dir).unwrap();
        fs::create_dir_all(&q35_dir).unwrap();
        fs::create_dir_all(&fake_ss).unwrap();
        fs::write(q3_dir.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        fs::write(
            q35_dir.join("config.json"),
            r#"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text"}}"#,
        )
        .unwrap();

        // Unsupported arch rejected.
        let mut opts = LoadOptions::default();
        opts.solospec_dir = Some(fake_ss.clone());
        let err = preflight_engine_cpu(&q3_dir, Path::new(""), &opts).unwrap_err();
        assert!(err.to_string().contains("--solospec"), "{err}");

        // Conflict with --ark-gdn rejected.
        opts.ark_gdn_dir = Some(fake_ss.clone());
        let err = preflight_engine_cpu(&q35_dir, Path::new(""), &opts).unwrap_err();
        assert!(err.to_string().contains("--ark-gdn"), "{err}");

        // Conflict with --drafter rejected.
        opts.ark_gdn_dir = None;
        opts.drafter_dir = Some(fake_ss.clone());
        opts.disable_drafter = false;
        let err = preflight_engine_cpu(&q35_dir, Path::new(""), &opts).unwrap_err();
        assert!(err.to_string().contains("--drafter"), "{err}");

        // Conflict with --no-drafter rejected.
        opts.drafter_dir = None;
        opts.disable_drafter = true;
        let err = preflight_engine_cpu(&q35_dir, Path::new(""), &opts).unwrap_err();
        assert!(err.to_string().contains("--no-drafter"), "{err}");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn preflight_rejects_pruned_packs_below_active_top_k_s5() {
        let base = std::env::temp_dir().join(format!(
            "m3tis_preflight_reap_s5_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let qdir = base.join("qwen");
        let gdir = base.join("glm");
        fs::create_dir_all(&qdir).unwrap();
        fs::create_dir_all(&gdir).unwrap();

        // Empty minimal safetensors file so SafetensorsIndex::open_dir succeeds.
        let empty_st = b"\x02\x00\x00\x00\x00\x00\x00\x00{}";
        fs::write(qdir.join("model.safetensors"), empty_st).unwrap();
        fs::write(gdir.join("model.safetensors"), empty_st).unwrap();

        // Qwen3.5 MoE 1L x 16E, default top_k=8 (valid Qwen3.5 head_dim=256).
        fs::write(
            qdir.join("config.json"),
            r#"{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","num_hidden_layers":1,"hidden_size":256,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":256,"vocab_size":128,"num_experts":16,"num_experts_per_tok":8,"moe_intermediate_size":128,"shared_expert_intermediate_size":128}}"#,
        )
        .unwrap();
        // GLM-5.3 45L (3 dense + 42 MoE) x 288E, top_k=8.
        fs::write(gdir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();

        let payload = vec![0u8; 4096];
        let q_full = base.join("q_full.m3tis");
        let q_pruned = base.join("q_pruned.m3tis");
        let q_entries: Vec<_> = (0..16u32)
            .map(|k| (k, [(&payload[..], 3u8), (&payload[..], 3u8), (&payload[..], 3u8)]))
            .collect();
        m3tis_format::PackCatalog::write_v2(&q_full, 1, 16, &q_entries).unwrap();
        // Keep only 4 live experts (< default top_k=8).
        let q_mask: Vec<bool> = (0..16).map(|i| i < 4).collect();
        m3tis_format::PackCatalog::write_pruned_copy(&q_full, &q_pruned, &q_mask, None).unwrap();

        let mut opts = LoadOptions::default();
        let err = preflight_engine_cpu(&qdir, &q_pruned, &opts).unwrap_err().to_string();
        assert!(err.contains("4 live experts") && err.contains("top_k=8"), "{err}");

        // With --moe-top-k 4, 4 live experts is valid; with --moe-top-k 5, rejected.
        opts.moe_top_k = Some(4);
        preflight_engine_cpu(&qdir, &q_pruned, &opts).unwrap();
        opts.moe_top_k = Some(5);
        let err5 = preflight_engine_cpu(&qdir, &q_pruned, &opts).unwrap_err().to_string();
        assert!(err5.contains("4 live experts") && err5.contains("top_k=5"), "{err5}");

        // GLM-5.3 pack with 42 x 288 experts where layer 0 has only 4 live experts (< top_k=8).
        let g_full = base.join("g_full.m3tis");
        let g_pruned = base.join("g_pruned.m3tis");
        let g_entries: Vec<_> = (0..(42 * 288) as u32)
            .map(|k| (k, [(&payload[..], 3u8), (&payload[..], 3u8), (&payload[..], 3u8)]))
            .collect();
        m3tis_format::PackCatalog::write_v2(&g_full, 42, 288, &g_entries).unwrap();
        let mut g_mask = vec![true; 42 * 288];
        for e in 4..288 {
            g_mask[e] = false;
        }
        m3tis_format::PackCatalog::write_pruned_copy(&g_full, &g_pruned, &g_mask, None).unwrap();
        let g_err = preflight_engine_cpu(&gdir, &g_pruned, &LoadOptions::default())
            .unwrap_err()
            .to_string();
        assert!(g_err.contains("4 live experts") && g_err.contains("top_k=8"), "{g_err}");

        let _ = fs::remove_dir_all(&base);
    }
}

#[cfg(test)]
#[test]
fn dsa_prefix_identity() {
    let mut opts = LoadOptions::default();
    assert_eq!(opts.dsa_cache_tag(), "");
    opts.dsa_selector = DsaSelectorMode::Auto;
    let auto = opts.dsa_cache_tag();
    assert_ne!(auto, "");
    opts.dsa_selector = DsaSelectorMode::DosaPlus;
    assert_eq!(opts.dsa_cache_tag(), auto);
    opts.dsa_min_keys = 8192;
    assert_ne!(opts.dsa_cache_tag(), auto);
}
