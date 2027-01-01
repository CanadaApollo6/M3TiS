//! Mistral 5 (`NemoChonk-Nano-95B` & `NemoChonk-Flash-422B`) unified inference engine.
//!
//! Architecture highlights:
//! - 3-stream Wide Residual (`residual_in_fp32=false`, `max_forget=0.1`)
//! - Hybrid mixer: 3-Householder Gated Delta Product (`GDP`) + DSA Sparse NoPE MQA (`FP8` KV + `FP8` Indexer)
//! - Clamped-Squared-ReLU (`clamp_scale=16.0`) dense FFNs + Latent Shortcut MXFP4 MoE (`M3TISPK4` 2-matrix split)
//! - Supports both `"score"` (Nano) and `"logit"` (Flash) router bias spaces, optional GDP decay lower bound
//! - Sequential 1-layer `depth=3` MoE MTP speculative decoding with exact O(1) GDP snapshot rollback & DICE coupling
//! - Lazy 0-MiB-idle 30L Pixtral vision encoder (`VisionSpec::Pixtral`)
//! - RAM + `M3TISPFX` v2 persistent NVMe disk prefix cache + `M3TISWGT` v1 dense weight cache
//! - PEFT LoRA beside BF16 or Q4 projections, plus full router, DSA `wk`/`wv` and GDP decay overrides

pub mod config;
mod cpu_mxfp4;
mod decode_graph;
mod layers;
mod prefix_cache;
pub mod state;
mod weight_cache;
pub mod weights;
pub mod wo_probe;

use self::config::{EOS_TOKEN_ID, Mistral5Config, THINK_CLOSE_ID, THINK_OPEN_ID};
use self::layers::{RouteIo, Scratch};
use self::prefix_cache::PrefixCache;
use self::state::{MTP_MAX_VERIFY, Mistral5State};
use self::weights::{DenseMode, Mistral5Weights};
use crate::engine::{
    ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions, ModelArch,
};
use crate::glm53::{ForwardOpts, GenerateResult, LoadSummary, SpecDecodeStats};
use crate::reflex::{NeuralReflex, ReflexProfile, reflex_enabled};
use crate::vision::{
    EncodedImage, VisionSpanKey, VisionSpec, encode_images_on_demand, pixtral::PixtralVisionConfig,
    validate_vision_spans,
};
use m3tis_cache::{MxVram, PoolStats, TieredExpertPool};
use m3tis_cuda::dice::DiceOpsKernels;
use m3tis_cuda::glm_ops::GlmOpsKernels;
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::mistral5_ops::Mistral5Ops;
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use m3tis_format::image::DecodedImage;
use m3tis_format::reap::ReapProfile;
use m3tis_format::{PackCatalog, PackVersion};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const GIB: f64 = (1u64 << 30) as f64;
const MIB: f64 = (1u64 << 20) as f64;
const PREFILL_CHUNK_MAX: usize = 256;

/// Name of the dense projection precision selected for Mistral 5.
pub fn dense_format(opts: &LoadOptions) -> &'static str {
    DenseMode::select(opts).as_str()
}

pub struct Mistral5Engine {
    ctx: Arc<CudaContext>,
    ckpt_dir: PathBuf,
    pub cfg: Mistral5Config,
    pub(crate) stream: Stream,
    pub(crate) ops: Mistral5Ops,
    pub(crate) glm: GlmOpsKernels,
    pub(crate) linear: LinearKernels,
    dice: DiceOpsKernels,
    pub(crate) weights: Mistral5Weights,
    pub(crate) state: Mistral5State,
    pub(crate) pool: TieredExpertPool,
    pub(crate) all_experts_in_vram_plus_ram: bool,
    #[cfg(test)]
    pub(super) exclusive_staged_dispatches: usize,
    #[cfg(test)]
    pub(super) exclusive_overflow_dispatches: usize,
    #[cfg(test)]
    pub(super) layer_major_batches: usize,
    #[cfg(test)]
    pub(super) mtp_moe_dispatches: usize,
    /// Make the next exclusive dispatch fail before it runs this RAM wave.
    #[cfg(test)]
    pub(super) fail_ram_wave: Option<usize>,
    pub(crate) expert_half_ns: Vec<i32>,
    scratch: Scratch,
    route_io: RouteIo,
    cpu_route: Option<cpu_mxfp4::CpuRoute>,
    /// Run and download each trunk router before its mixer, and stage RAM waves before the VRAM wave.
    early_router: bool,
    /// Skip the MTP FFN when a commit only needs its KV and indexer rows.
    skip_commit_moe: bool,
    decode_graphs: decode_graph::DecodeGraphs,
    prefix_cache: PrefixCache,
    vision: Option<VisionSpec>,
    host_emb: Vec<u16>,
    fwd_opts: ForwardOpts,
    chunk_rows: usize,
    prefill_batch: usize,
    summary: LoadSummary,
    ngram_index: crate::ngram_index::FlatNgramIndex,
    use_ngram_lookup: bool,
    #[cfg(test)]
    lookup_rounds: usize,
    /// MTP rounds that kept some of their drafts but not all.
    #[cfg(test)]
    partial_mtp_rounds: usize,
    reap_traces: Option<TraceFiles>,
    pub(super) reap_profile: Option<ReapProfile>,
    pub(super) reap_bufs: Option<(DeviceBuf, DeviceBuf)>,
    pub(super) wo_probe: Option<wo_probe::WoProbeCollector>,
}

struct TraceFiles {
    dir: PathBuf,
    files: std::collections::HashMap<usize, std::fs::File>,
}

impl Mistral5Engine {
    /// CPU-only validation of `params.json` and `experts.m3tis` pack compatibility.
    pub fn preflight_cpu(ckpt_dir: &Path, pack_path: &Path) -> Result<()> {
        let raw = std::fs::read(ckpt_dir.join("params.json"))?;
        let cfg = Mistral5Config::parse(&raw)?;
        let catalog = PackCatalog::open(pack_path)?;
        validate_pack_catalog(&cfg, &catalog)?;
        Ok(())
    }

    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
    ) -> Result<Self> {
        opts.reject_weight_patch()?;
        crate::engine::validate_lora_arch(crate::engine::ModelArch::Mistral5, opts)?;
        let prune_dense_exp = if opts.lora_dir.is_some() { 0 } else { weights::select_prune_dense_exp() };
        Self::load_inner(
            ctx,
            ckpt_dir,
            pack_path,
            opts,
            prune_dense_exp,
        )
    }

    fn load_inner(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
        prune_dense_exp: u8,
    ) -> Result<Self> {
        Self::load_with_settings(ctx, ckpt_dir, pack_path, opts, prune_dense_exp, |k| std::env::var(k).ok())
    }

    fn load_with_settings(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
        prune_dense_exp: u8,
        setting: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let start = Instant::now();
        let adapter = opts.lora_dir.as_deref().map(weights::open_adapter).transpose()?;
        // Pruning drops and renumbers FFN neurons, but a LoRA is trained against the full matrices.
        let prune_dense_exp = if adapter.is_some() { 0 } else { prune_dense_exp };
        // Each switch restores the previous path. None of them changes GPU output bits.
        let on = |key: &str| setting(key).as_deref() != Some("0");
        let early_router = on("M3TIS_M5_EARLY_ROUTER");
        let skip_commit_moe = on("M3TIS_M5_SKIP_COMMIT_MOE");
        let fast_kernels = on("M3TIS_M5_FAST_KERNELS");
        let params_raw = std::fs::read(ckpt_dir.join("params.json"))?;
        let cfg = Mistral5Config::parse(&params_raw)?;
        let pack_meta = (opts.prefix_cache_slots != 0 && opts.prefix_cache_dir.is_some())
            .then(|| std::fs::metadata(pack_path))
            .transpose()?;
        let catalog = PackCatalog::open(pack_path)?;
        let expert_half_ns = validate_pack_catalog(&cfg, &catalog)?;
        let max_half_n = (cfg.expert_hidden_dim / 2) as i32;
        let reap_pruned_cnt = expert_half_ns.iter().filter(|&&h| h == 0).count();
        let compacted_cnt = expert_half_ns
            .iter()
            .filter(|&&h| h > 0 && h < max_half_n)
            .count();
        if reap_pruned_cnt > 0 || compacted_cnt > 0 {
            let full_bytes_per_exp = cfg.pack_component_lens().iter().sum::<usize>() as f64;
            let full_total = full_bytes_per_exp * expert_half_ns.len() as f64;
            let kept_total: f64 = catalog
                .entries
                .iter()
                .map(|e| e.components.iter().map(|c| c.len).sum::<usize>() as f64)
                .sum();
            let live_cnt = expert_half_ns.len() - reap_pruned_cnt;
            let mean_live_pct = if live_cnt > 0 {
                100.0
                    * expert_half_ns.iter().map(|&h| h as f64).sum::<f64>()
                    / (live_cnt as f64 * max_half_n as f64)
            } else {
                0.0
            };
            eprintln!(
                "[mistral5] pruned MXFP4 pack: {live_cnt}/{} live ({reap_pruned_cnt} REAP-pruned, {compacted_cnt} dead-neuron compacted, mean live width {mean_live_pct:.1}%, {:.2}/{:.2} GiB, -{:.2} GiB)",
                expert_half_ns.len(),
                kept_total / GIB,
                full_total / GIB,
                (full_total - kept_total) / GIB,
            );
        }

        let load_mtp = !opts.disable_drafter
            && std::env::var("M3TIS_MISTRAL5_NO_MTP").as_deref() != Ok("1")
            && cfg.mtp.is_some()
            && catalog.layers >= cfg.total_pack_layers_with_mtp();

        let stream = ctx.stream()?;
        let mut ops = Mistral5Ops::load(ctx)?;
        ops.fast_kernels = fast_kernels;
        let glm = GlmOpsKernels::load(ctx)?;
        let linear = LinearKernels::load(ctx)?;
        let dice = DiceOpsKernels::load(ctx)?;

        let (before_dense, _) = ctx.mem_info()?;
        let mut weights = Mistral5Weights::load(
            ctx,
            &stream,
            &linear,
            ckpt_dir,
            &params_raw,
            &cfg,
            opts,
            load_mtp,
            prune_dense_exp,
        )?;
        let max_ctx = opts.max_ctx.min(cfg.max_position_embeddings);
        let chunk_rows = opts
            .max_chunk_rows
            .clamp(MTP_MAX_VERIFY, PREFILL_CHUNK_MAX)
            .min(max_ctx);
        if let Some(adapter) = &adapter {
            weights.attach_adapter(ctx, &stream, &cfg, adapter, chunk_rows)?;
        }
        // Mask REAP-pruned experts in device router_biases AFTER `Mistral5Weights::load` returns so
        // the shared `M3TISWGT` dense weight cache is never mutated for unpruned runs.
        if catalog.has_pruned() {
            mask_pruned_router_biases(&stream, &catalog, &weights)?;
        }
        let (before_state, _) = ctx.mem_info()?;

        let state = Mistral5State::new(ctx, &stream, &cfg, max_ctx, weights.mtp.is_some())?;

        let prefill_batch = opts.prefill_batch.min(max_ctx).max(chunk_rows);
        let scratch = Scratch::new(ctx, &cfg, max_ctx, chunk_rows)?;
        let route_io = RouteIo::new(ctx, chunk_rows, cfg.num_experts_per_tok, catalog.layers)?;
        let (free_after_state, _) = ctx.mem_info()?;

        let vram_gib = opts.vram_gib.unwrap_or_else(|| {
            (free_after_state as f64 / GIB - opts.vram_headroom_gib.max(700.0 * MIB / GIB)).max(0.0)
        });
        let mut pool = TieredExpertPool::open_mx(
            ctx,
            pack_path,
            vram_gib,
            opts.ram_gib,
            opts.ram_policy,
            opts.sqpoll,
            (setting("M3TIS_PACKED_VRAM").as_deref() != Some("0")).then_some(MxVram::Mistral5),
        )?;
        let (vram_hot_slots, vram_cold_slots) = pool.vram_hot_cold_slots();
        let (ram_hot_slots, ram_cold_slots) = pool.ram_hot_cold_slots();
        let (live_hot, live_cold) = pool.live_hot_cold_counts();
        let live_experts = live_hot + live_cold;
        let fits_all_vram = vram_hot_slots >= live_hot && vram_cold_slots >= live_cold;
        let fits_vram_plus_ram = !fits_all_vram && pool.fits_exclusive_vram_plus_ram();
        let do_prewarm_vram = opts.prewarm_vram || fits_all_vram || fits_vram_plus_ram;
        let do_prewarm_cold = opts.prewarm_cold || fits_all_vram || fits_vram_plus_ram;
        let do_prewarm_ram = (opts.prewarm_ram || fits_vram_plus_ram) && !fits_all_vram;
        let (prewarm_loaded, prewarm_ram_loaded, prewarm_secs) = if do_prewarm_vram {
            pool.prewarm_vram_raw(&stream, do_prewarm_cold, do_prewarm_ram)?
        } else {
            (0, 0, 0.0)
        };
        let all_experts_in_vram_plus_ram = fits_vram_plus_ram
            && do_prewarm_cold
            && do_prewarm_ram
            && pool.all_experts_resident();
        if all_experts_in_vram_plus_ram {
            eprintln!(
                "[mistral5] exclusive VRAM+RAM residency armed for {live_experts} live experts in {prewarm_secs:.2}s (VRAM={prewarm_loaded}, RAM={prewarm_ram_loaded}, ram_buckets={}, ram_slab_bytes={}, vram_packed={})",
                pool.ram_bucket_count(), pool.ram_slab_bytes(), pool.vram_is_packed()
            );
        }

        let vision = cfg.vision.as_ref().and_then(|vc| {
            let st = m3tis_format::safetensors::SafetensorsIndex::open_dir(ckpt_dir).ok()?;
            st.tensors
                .contains_key("vision_encoder.patch_conv.weight")
                .then(|| VisionSpec::Pixtral(PixtralVisionConfig::from_mistral5(vc, cfg.dim)))
        });

        let prefix_cache = PrefixCache::new(
            opts,
            &params_raw,
            &weights,
            vision.as_ref(),
            pack_path,
            pack_meta.as_ref(),
            &pool,
        );

        let mtp_state_bytes = state.mtp.as_ref().map_or(0, |m| {
            m.dsa.kv_cache.len() + m.dsa.idx_k_cache.len() + m.last_h.len() + m.verify_h.len()
        });
        let summary = LoadSummary {
            load_secs: start.elapsed().as_secs_f64(),
            dense_vram_mib: before_dense
                .saturating_sub(before_state)
                .saturating_sub(weights.mtp_vram_bytes) as f64
                / MIB,
            drafter_vram_mib: (weights.mtp_vram_bytes + mtp_state_bytes) as f64 / MIB,
            state_vram_mib: before_state
                .saturating_sub(free_after_state)
                .saturating_sub(mtp_state_bytes) as f64
                / MIB,
            expert_vram_mib: pool.expert_vram_bytes() as f64 / MIB,
            vram_slots: vram_hot_slots + vram_cold_slots,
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

        Ok(Self {
            ctx: Arc::clone(ctx),
            ckpt_dir: ckpt_dir.to_path_buf(),
            cfg: cfg.clone(),
            stream,
            ops,
            glm,
            linear,
            dice,
            weights,
            state,
            pool,
            all_experts_in_vram_plus_ram,
            #[cfg(test)]
            exclusive_staged_dispatches: 0,
            #[cfg(test)]
            exclusive_overflow_dispatches: 0,
            #[cfg(test)]
            layer_major_batches: 0,
            #[cfg(test)]
            mtp_moe_dispatches: 0,
            #[cfg(test)]
            fail_ram_wave: None,
            expert_half_ns,
            scratch,
            route_io,
            cpu_route: cpu_mxfp4::CpuRoute::new(ctx, &cfg, all_experts_in_vram_plus_ram, setting)?,
            early_router,
            skip_commit_moe,
            decode_graphs: decode_graph::DecodeGraphs::new(cfg.blocks.len()),
            prefix_cache,
            vision,
            host_emb: Vec::with_capacity(chunk_rows * cfg.dim),
            fwd_opts: ForwardOpts::default(),
            chunk_rows,
            prefill_batch,
            summary,
            ngram_index: crate::ngram_index::FlatNgramIndex::new(),
            use_ngram_lookup: !crate::ngram_index::ngram_disabled_from_env(),
            #[cfg(test)]
            lookup_rounds: 0,
            #[cfg(test)]
            partial_mtp_rounds: 0,
            reap_traces: None,
            reap_profile: None,
            reap_bufs: None,
            wo_probe: None,
        })
    }

    /// Sample `rows` token IDs (`1..=MTP_MAX_VERIFY`) from `scratch.verify_logits[0..rows]`
    /// using optional `min_p` filtering followed by DICE (`sample_f32`), returning the IDs.
    ///
    /// Never mutates `scratch.verify_logits` or `state.last_logits` (uses `scratch.filtered_logits`
    /// whenever `min_p > 0.0`).
    fn sample_verify_rows(
        &self,
        rows: usize,
        pos_base: u64,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        eff_seed: u64,
    ) -> Result<Vec<i32>> {
        let vocab = self.cfg.vocab_size;
        let eff_temp = if temperature <= 0.0 || top_p <= 0.0 {
            0.0
        } else {
            temperature
        };
        let logits_ptr = if eff_temp > 0.0 && min_p > 0.0 {
            self.stream.dtod_async(
                self.scratch.filtered_logits.ptr(),
                self.scratch.verify_logits.ptr(),
                rows * vocab * 4,
            )?;
            self.ops.apply_min_p_f32(
                &self.stream,
                self.scratch.filtered_logits.ptr(),
                rows,
                vocab,
                eff_temp,
                min_p,
            )?;
            self.scratch.filtered_logits.ptr()
        } else {
            self.scratch.verify_logits.ptr()
        };
        self.dice.sample_f32(
            &self.stream,
            logits_ptr,
            self.scratch.greedy_id.ptr(),
            0,
            0,
            rows,
            vocab,
            vocab,
            eff_seed,
            pos_base,
            eff_temp,
            top_p,
            0.0,
        )?;
        let mut ids = vec![0i32; rows];
        unsafe {
            self.stream.dtoh_async(
                ids.as_mut_ptr() as *mut u8,
                self.scratch.greedy_id.ptr(),
                rows * 4,
            )?;
        }
        self.stream.synchronize()?;
        Ok(ids)
    }

    /// Sample 1 token from `state.last_logits` without mutating `state.last_logits`.
    fn sample_last_logits(
        &self,
        draw_pos: u64,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        eff_seed: u64,
    ) -> Result<i32> {
        let vocab = self.cfg.vocab_size;
        self.stream.dtod_async(
            self.scratch.verify_logits.ptr(),
            self.state.last_logits.ptr(),
            vocab * 4,
        )?;
        let ids = self.sample_verify_rows(1, draw_pos, temperature, top_p, min_p, eff_seed)?;
        Ok(ids[0])
    }

    /// Prefills `tokens` from an empty context and returns the last position's `[vocab]` logits.
    pub fn prefill_logits(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err("Mistral 5 prompt cannot be empty".into());
        }
        self.state.reset(&self.stream)?;
        self.forward_prefill(tokens, &[])?;
        self.read_last_logits()
    }

    /// Begin capturing per-bucket `attention.wo` activation statistics to `out_dir`.
    pub fn begin_wo_probe(
        &mut self,
        out_dir: &Path,
        sample_all_mixers: bool,
        keep_stride: u64,
        ramble_stride: u64,
    ) -> Result<()> {
        self.wo_probe = Some(wo_probe::WoProbeCollector::new(
            &self.cfg,
            &self.weights.blocks,
            out_dir,
            sample_all_mixers,
            keep_stride,
            ramble_stride,
        )?);
        Ok(())
    }

    /// Prefill one labeled sequence while `wo_probe` is active (skips final logit readback).
    pub fn prefill_wo_probe(&mut self, tokens: &[i32], buckets: &[u8]) -> Result<()> {
        if tokens.is_empty() || tokens.len() != buckets.len() {
            return Err("wo_probe tokens/buckets must be non-empty and equal length".into());
        }
        self.wo_probe
            .as_mut()
            .ok_or("begin_wo_probe must be called first")?
            .set_seq_buckets(buckets);
        self.state.reset(&self.stream)?;
        self.forward_prefill(tokens, &[])?;
        Ok(())
    }

    /// Flush and write `stats_means.bin` + per-layer `samples_L*.bin`, disabling the probe.
    pub fn finish_wo_probe(&mut self) -> Result<(PathBuf, Vec<(u32, u32)>)> {
        let probe = self
            .wo_probe
            .take()
            .ok_or("finish_wo_probe called without an active probe")?;
        probe.finish_and_save()
    }

    fn read_last_logits(&self) -> Result<Vec<f32>> {
        let mut logits = vec![0f32; self.cfg.vocab_size];
        unsafe {
            self.stream.dtoh_async(
                logits.as_mut_ptr() as *mut u8,
                self.state.last_logits.ptr(),
                logits.len() * 4,
            )?;
        }
        self.stream.synchronize()?;
        Ok(logits)
    }

    /// Dump top-5 FP32 logits from `state.last_logits` when `M3TIS_MISTRAL5_TRACE_LOGITS=1` (for parity testing).
    fn maybe_trace_logits(&self, tag: &str) -> Result<()> {
        if std::env::var("M3TIS_MISTRAL5_TRACE_LOGITS").as_deref() != Ok("1") {
            return Ok(());
        }
        let logits = self.read_last_logits()?;
        let mut top: Vec<(usize, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, x)| x.is_finite())
            .collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top.truncate(8);
        eprintln!("[m5-logits] {tag} pos={} top8={top:?}", self.state.pos);
        Ok(())
    }

    /// Fused exact greedy argmax + raw-logit top-1 softmax probability `p_max` for row 0 of
    /// `scratch.verify_logits` via ONE 8-byte GPU->host copy (`{int32 id, float p_max}`).
    fn argmax_prob_first_row(&self) -> Result<(i32, f32)> {
        let vocab = self.cfg.vocab_size;
        self.ops.argmax_prob_f32(
            &self.stream,
            self.scratch.verify_logits.ptr(),
            self.scratch.argmax_prob.ptr(),
            1,
            vocab,
        )?;
        let mut word = 0u64;
        unsafe {
            self.stream.dtoh_async(
                (&mut word as *mut u64).cast::<u8>(),
                self.scratch.argmax_prob.ptr(),
                8,
            )?;
        }
        self.stream.synchronize()?;
        let raw_id = word as i32;
        let p_max = f32::from_bits((word >> 32) as u32);
        let id = if (0..vocab as i32).contains(&raw_id) {
            raw_id
        } else {
            0
        };
        let p = if p_max.is_finite() {
            p_max.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Ok((id, p))
    }

    /// Run `draft_k` (`1..=3`) autoregressive MTP draft steps starting from `(tok_0, mtp.last_h)`
    /// at MTP position `state.pos - 1`.
    ///
    /// At greedy decode, reads `{int32 id, float p_max}` in ONE 8-byte GPU->host copy.
    /// At `T > 0`, samples via DICE (`sample_verify_rows`); when `tau > 0.0`, reads raw-logit
    /// distribution `p_max` (never the sampled token's probability!) for cumulative early stop.
    #[allow(clippy::too_many_arguments)]
    fn draft_mtp_tokens(
        &mut self,
        tok_0: i32,
        draft_k: usize,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        eff_seed: u64,
        tau: f32,
    ) -> Result<Vec<i32>> {
        let d = self.cfg.dim;
        let base_state_pos = self.state.pos;
        debug_assert!(base_state_pos >= 1);
        let is_greedy = temperature <= 0.0 || top_p <= 0.0;
        let mut drafts = Vec::with_capacity(draft_k);
        let mut cum_p = 1.0f32;

        // Step 0: `(emb(tok_0), mtp.last_h = h[L - 1])` at MTP pos `L - 1` -> predicts pos `L + 1`
        self.upload_embeddings(&[tok_0], 0, &[], self.scratch.mtp_emb.ptr())?;
        let h0_ptr = self.state.mtp.as_ref().unwrap().last_h.ptr();
        self.run_mtp_rows(1, base_state_pos - 1, self.scratch.mtp_emb.ptr(), h0_ptr)?;
        let (d0, p0) = if is_greedy {
            self.argmax_prob_first_row()?
        } else {
            // Read raw-logit `p_max` before sampling.
            let p = if tau > 0.0 {
                self.argmax_prob_first_row()?.1
            } else {
                1.0
            };
            let tok = self.sample_verify_rows(
                1,
                (base_state_pos + 1) as u64,
                temperature,
                top_p,
                min_p,
                eff_seed,
            )?[0];
            (tok, p)
        };
        drafts.push(d0);
        if d0 == EOS_TOKEN_ID {
            return Ok(drafts);
        }
        let (_, cont) = crate::mtp_tau_step(0, &mut cum_p, p0, tau);
        if !cont {
            return Ok(drafts);
        }

        // Steps 1..draft_k: feed `(emb(draft[k-1]), h_mtp_{k-1})` at MTP pos `L + k - 1`
        for step in 1..draft_k {
            // `scratch.x_attn[0..dim]` holds `h_mtp_{step-1}` from the previous `run_mtp_rows` -> copy to `scratch.mtp_h_in`
            self.stream
                .dtod_async(self.scratch.mtp_h_in.ptr(), self.scratch.x_attn.ptr(), d * 2)?;
            let prev_tok = drafts[step - 1];
            self.upload_embeddings(&[prev_tok], 0, &[], self.scratch.mtp_emb.ptr())?;
            self.run_mtp_rows(
                1,
                base_state_pos - 1 + step,
                self.scratch.mtp_emb.ptr(),
                self.scratch.mtp_h_in.ptr(),
            )?;
            let (dk, pk) = if is_greedy {
                self.argmax_prob_first_row()?
            } else {
                // Read raw-logit `p_max` before sampling.
                let p = if tau > 0.0 {
                    self.argmax_prob_first_row()?.1
                } else {
                    1.0
                };
                let tok = self.sample_verify_rows(
                    1,
                    (base_state_pos + 1 + step) as u64,
                    temperature,
                    top_p,
                    min_p,
                    eff_seed,
                )?[0];
                (tok, p)
            };
            let (keep, cont) = crate::mtp_tau_step(step, &mut cum_p, pk, tau);
            if keep {
                drafts.push(dk);
                if dk == EOS_TOKEN_ID {
                    break;
                }
            }
            if !cont {
                break;
            }
        }
        Ok(drafts)
    }
}

/// Validate a Mistral 5 `M3TISPK4` catalog (uniform or per-expert dead-neuron pruned) and derive
/// each expert's half-hidden width `e_half_n` (`16 <= e_half_n <= expert_hidden_dim/2`, mult of 16).
pub(crate) fn validate_pack_catalog(cfg: &Mistral5Config, catalog: &PackCatalog) -> Result<Vec<i32>> {
    validate_mxfp4_geometry(catalog, cfg.expert_latent_dim, cfg.expert_hidden_dim,
        cfg.num_moe_layers, cfg.num_experts, cfg.num_experts_per_tok)
}

/// Shared by checkpoint preflight and the standalone REAP++ pack writer.
pub fn validate_mxfp4_geometry(
    catalog: &PackCatalog, lat: usize, hidden: usize, layers: usize, experts: usize, topk: usize,
) -> Result<Vec<i32>> {
    if lat == 0
        || lat % 32 != 0
        || hidden < 32
        || hidden % 32 != 0
    {
        return Err(format!(
            "unsupported Mistral 5 MoE dims: latent={}, hidden={}",
            lat, hidden
        )
        .into());
    }
    let w1_row_bytes = lat / 2 + lat / 32;
    let w2 = w1_row_bytes.checked_mul(hidden).ok_or("Mistral 5 expert size overflow")?;
    if w2 > usize::MAX - m3tis_format::SECTOR_BYTES {
        return Err("Mistral 5 aligned size overflow".into());
    }
    let want_strides = [w2 / 2, w2 / 2, w2].map(m3tis_format::align_4k);
    if catalog.version != PackVersion::V4Mxfp4
        || catalog.layers < layers
        || catalog.experts_per_layer != experts
        || catalog.max_strides[0] != catalog.max_strides[1]
        || (0..3).any(|c| catalog.max_strides[c] == 0 || catalog.max_strides[c] > want_strides[c])
    {
        return Err(format!(
            "Mistral 5 requires an M3TISPK4 MXFP4 pack with at least {} layers x {} experts and max_strides <= {:?} (found {:?}, {}x{}, strides {:?})",
            layers,
            experts,
            want_strides,
            catalog.version,
            catalog.layers,
            catalog.experts_per_layer,
            catalog.max_strides
        )
        .into());
    }
    let max_half_n = hidden / 2;
    let mut half_ns = Vec::with_capacity(catalog.entries.len());
    for (idx, entry) in catalog.entries.iter().enumerate() {
        if entry.is_pruned() {
            half_ns.push(0);
            continue;
        }
        let l0 = entry.components[0].len;
        let l1 = entry.components[1].len;
        let l2 = entry.components[2].len;
        if l0 != l1
            || entry.components[0].aligned_len != entry.components[1].aligned_len
            || l0 == 0
            || l0 % w1_row_bytes != 0
        {
            return Err(format!(
                "Mistral 5 pack entry {idx} invalid w1_lo/w1_hi lengths ({l0}, {l1}) for w1_row_bytes={w1_row_bytes}"
            )
            .into());
        }
        let e_half_n = l0 / w1_row_bytes;
        if e_half_n < 16 || e_half_n > max_half_n || e_half_n % 16 != 0 {
            return Err(format!(
                "Mistral 5 pack entry {idx} derived half_n={e_half_n} out of valid range 16..={max_half_n} (mult of 16)"
            )
            .into());
        }
        let want_w2 = lat * e_half_n + lat * (e_half_n / 16);
        if l2 != want_w2 {
            return Err(format!(
                "Mistral 5 pack entry {idx} w2 len {l2} != expected {want_w2} for half_n={e_half_n}"
            )
            .into());
        }
        half_ns.push(e_half_n as i32);
    }
    crate::engine::validate_pack_live_experts(catalog, topk, "Mistral 5")?;
    Ok(half_ns)
}

fn mask_moe_router_biases(
    stream: &Stream,
    catalog: &PackCatalog,
    moe: &weights::MoeWeights,
) -> Result<()> {
    let layer = moe.pack_layer;
    let epl = catalog.experts_per_layer;
    if layer >= catalog.layers || catalog.layer_live_count(layer) == epl {
        return Ok(());
    }
    let mut biases = vec![0.0f32; epl];
    unsafe {
        stream.dtoh_async(
            biases.as_mut_ptr() as *mut u8,
            moe.router_biases.ptr(),
            epl * 4,
        )?;
    }
    stream.synchronize()?;
    let base = layer * epl;
    for (e, b) in biases.iter_mut().enumerate() {
        if catalog.entries[base + e].is_pruned() {
            *b = f32::NEG_INFINITY;
        }
    }
    unsafe {
        stream.htod_async(
            moe.router_biases.ptr(),
            biases.as_ptr() as *const u8,
            epl * 4,
        )?;
    }
    stream.synchronize()?;
    Ok(())
}

fn mask_pruned_router_biases(
    stream: &Stream,
    catalog: &PackCatalog,
    weights: &Mistral5Weights,
) -> Result<()> {
    for block in &weights.blocks {
        if let weights::BlockFfnWeights::Moe { moe, .. } = &block.ffn {
            mask_moe_router_biases(stream, catalog, moe)?;
        }
    }
    if let Some(mtp) = &weights.mtp {
        for layer in &mtp.layers {
            if let Some(moe) = &layer.moe {
                mask_moe_router_biases(stream, catalog, moe)?;
            }
        }
    }
    Ok(())
}

impl InferenceEngine for Mistral5Engine {
    fn arch(&self) -> ModelArch {
        ModelArch::Mistral5
    }

    fn chat_template(&self) -> ChatTemplateKind {
        ChatTemplateKind::Mistral5
    }

    fn load_summary(&self) -> &LoadSummary {
        &self.summary
    }

    fn decode_settings(&self) -> Option<String> {
        Some(format!(
            "dense={} head={} mtp={}",
            self.weights.dense_mode.as_str(),
            if self.weights.head_q4 { "q4" } else { "bf16" },
            if self.weights.mtp.is_some() {
                format!("depth={}", self.cfg.mtp.as_ref().map_or(3, |m| m.depth))
            } else {
                "off".to_owned()
            }
        ))
    }

    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }

    fn has_drafter(&self) -> bool {
        self.weights.mtp.is_some()
    }

    fn vision_spec(&self) -> Option<VisionSpec> {
        self.vision.clone()
    }

    fn encode_images(
        &mut self,
        images: &[DecodedImage],
    ) -> std::result::Result<Vec<EncodedImage>, Box<dyn Error>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let Some(spec) = self.vision.as_ref() else {
            return Err("this Mistral 5 checkpoint does not include a vision encoder".into());
        };
        encode_images_on_demand(
            spec,
            &self.ctx,
            &self.stream,
            &self.linear,
            None,
            &self.ckpt_dir,
            images,
        )
    }

    fn pool_stats(&self) -> PoolStats {
        self.pool.stats
    }

    fn reset_pool_stats(&mut self) {
        self.pool.stats = PoolStats::default();
    }

    fn apply_forward_options(&mut self, opts: ForwardOpts) {
        self.fwd_opts = opts;
    }

    fn expert_hits(&self) -> &[u64] {
        &self.pool.expert_hits
    }

    fn set_reap_trace_dir(&mut self, dir: Option<&Path>) -> Result<()> {
        self.reap_traces = if let Some(dir) = dir {
            std::fs::create_dir_all(dir)?;
            Some(TraceFiles { dir: dir.to_owned(), files: Default::default() })
        } else {
            None
        };
        Ok(())
    }

    fn set_reap_calibration(&mut self, enable: bool) -> Result<()> {
        if enable {
            self.reap_profile = Some(
                ReapProfile::new(
                    self.pool.catalog.layers,
                    self.pool.catalog.experts_per_layer,
                )
                .with_top_k(self.cfg.num_experts_per_tok),
            );
        } else {
            self.reap_profile = None;
            self.reap_bufs = None;
        }
        Ok(())
    }

    fn calibrate_reap_episodes(
        &mut self,
        episodes: &[&[i32]],
        macro_batch_tokens: Option<usize>,
        on_batch: &mut dyn FnMut(usize, usize, f64),
    ) -> Result<()> {
        for (i, ep) in episodes.iter().enumerate() {
            if ep.is_empty() || ep.len() > self.state.max_ctx {
                return Err(format!(
                    "Mistral 5 episode {} has {} tokens, expected 1..={}",
                    i + 1, ep.len(), self.state.max_ctx
                ).into());
            }
        }
        if episodes.len() <= 1 || macro_batch_tokens == Some(0) {
            return crate::engine::calibrate_reap_serial(self, episodes, on_batch);
        }
        // A loaded drafter contributes its own REAP observations during MTP catch-up.
        // The calibration CLI loads only the trunk.
        if self.state.mtp.is_some()
            || std::env::var("M3TIS_MISTRAL5_TRACE_LAYERS").as_deref() == Ok("1")
        {
            eprintln!("[mistral5] serial REAP prefill to preserve MTP or layer debug traces");
            return crate::engine::calibrate_reap_serial(self, episodes, on_batch);
        }
        self.calibrate_reap_batches(episodes, macro_batch_tokens, on_batch)
    }

    fn take_reap_profile(&mut self) -> Option<ReapProfile> {
        self.reap_bufs = None;
        self.reap_profile.take()
    }

    fn health(&self) -> EngineHealth {
        let (vram_slots, ram_slots) = (self.summary.vram_slots, self.summary.ram_slots);
        EngineHealth {
            arch: ModelArch::Mistral5.as_str(),
            pure_attention: false,
            drafter: self.weights.mtp.is_some(),
            vision: self.vision.is_some(),
            max_ctx: self.state.max_ctx,
            vram_slots,
            ram_slots,
            vram_am_pinned: 0,
            ram_am_pinned: 0,
            address_protected_layers: Vec::new(),
        }
    }

    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((THINK_OPEN_ID, THINK_CLOSE_ID))
    }

    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> std::result::Result<GenerateResult, Box<dyn Error>> {
        let prompt = req.prompt_tokens;
        if prompt.is_empty() {
            return Err("Mistral 5 prompt cannot be empty".into());
        }
        if prompt.len() > self.state.max_ctx {
            return Err(format!(
                "Mistral 5 prompt length {} exceeds max_ctx {}",
                prompt.len(),
                self.state.max_ctx
            )
            .into());
        }
        if !req.vision_spans.is_empty() && self.vision.is_none() {
            return Err("this Mistral 5 checkpoint does not have a vision encoder".into());
        }
        validate_vision_spans(prompt.len(), self.cfg.dim, req.vision_spans)
            .map_err(Box::<dyn Error>::from)?;

        let res = self.generate_stream_inner(req, on_token);
        if res.is_err() {
            let _ = self.stream.synchronize();
            let _ = self.state.reset(&self.stream);
            self.decode_graphs.clear();
        }
        res
    }
}

impl Mistral5Engine {
    fn generate_stream_inner(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> std::result::Result<GenerateResult, Box<dyn Error>> {
        let prompt = req.prompt_tokens;
        self.fwd_opts = req.fwd_opts;
        let req_keys: Vec<VisionSpanKey> =
            req.vision_spans.iter().map(VisionSpanKey::from_span).collect();

        // 1. Prefix cache lookup + prompt prefill (bypassed during REAP calibration so every chunk
        //    executes from a clean state without reading or polluting prefix caches).
        let reap_active = self.reap_profile.is_some() || self.reap_traces.is_some();
        let pf_t0 = Instant::now();
        let hit = if reap_active {
            self.state.reset(&self.stream)?;
            prefix_cache::PrefixHit::default()
        } else {
            self.prefix_cache.prepare(
                &self.stream,
                &self.cfg,
                &mut self.state,
                prompt,
                &req_keys,
            )?
        };
        if hit.tokens < prompt.len() {
            let tail = &prompt[hit.tokens..];
            self.forward_prefill(tail, req.vision_spans)?;
            self.state.vision_spans = req_keys;
        }
        let prefill_secs = pf_t0.elapsed().as_secs_f64();
        self.maybe_trace_logits("prefill")?;

        // Snapshot prompt prefix before generation mutates live state
        if !reap_active && self.prefix_cache.enabled() {
            let _ = self
                .prefix_cache
                .save(&self.stream, &self.cfg, &self.state, hit);
        }

        if req.max_tokens == 0 {
            return Ok(GenerateResult {
                prompt_tokens: prompt.len(),
                prefix_cached_tokens: hit.tokens,
                prefix_from_disk: hit.disk,
                generated_tokens: Vec::new(),
                decode_steps: 0,
                prefill_secs,
                decode_secs: 0.0,
                spec_stats: SpecDecodeStats::default(),
                finish_reason: "length",
            });
        }

        let eff_seed = if req.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            req.seed
        };
        let dec_t0 = Instant::now();
        let mut generated = Vec::with_capacity(req.max_tokens.min(4096));
        let mut decode_steps = 0usize;
        let mut spec_stats = SpecDecodeStats::default();
        let mut finish_reason = "length";

        // Sample first token from prefill logits
        let mut cur_tok = self.sample_last_logits(
            self.state.pos as u64,
            req.temperature,
            req.top_p,
            req.min_p,
            eff_seed,
        )?;
        generated.push(cur_tok);
        if cur_tok == EOS_TOKEN_ID {
            finish_reason = "stop";
            let _ = on_token(cur_tok);
        } else if !on_token(cur_tok) {
            finish_reason = "cancelled";
        } else if generated.len() < req.max_tokens && self.state.pos < self.state.max_ctx {
            let mtp_max_depth = self
                .cfg
                .mtp
                .as_ref()
                .filter(|_| self.weights.mtp.is_some() && self.state.mtp.is_some())
                .map_or(0, |m| m.depth)
                .min(MTP_MAX_VERIFY - 1);
            let max_drafts = req.max_drafts.min(mtp_max_depth);
            let adaptive = reflex_enabled(req.fwd_opts.adaptive_draft);
            let mut reflex = NeuralReflex::new(adaptive, max_drafts, ReflexProfile::SequentialMtp);
            let mtp_tau = crate::resolve_mtp_tau(req.fwd_opts.mtp_tau);
            if self.use_ngram_lookup {
                self.ngram_index.clear();
                self.ngram_index.extend_tokens(&self.state.prefix_tokens);
            }

            'decode: while generated.len() < req.max_tokens && self.state.pos < self.state.max_ctx {
                let rem_tokens = req.max_tokens - generated.len();
                let rem_ctx = self.state.max_ctx - self.state.pos;
                // How many speculative drafts can fit in both `rem_tokens` and `rem_ctx`?
                let avail_k = if max_drafts > 0
                    && rem_tokens > 1
                    && rem_ctx > 1
                    && self
                        .state
                        .mtp
                        .as_ref()
                        .is_some_and(|m| m.pos + 1 == self.state.pos)
                {
                    max_drafts.min(rem_tokens - 1).min(rem_ctx - 1)
                } else {
                    0
                };

                // A copy hit bypasses the neural policy, even during a serial pause.
                let t_draft = (avail_k > 0).then(Instant::now);
                let lookup_hit = if self.use_ngram_lookup && avail_k >= 2 {
                    self.ngram_index
                        .propose(cur_tok, avail_k)
                        .filter(|lp| lp.is_standalone_accepted())
                } else {
                    None
                };
                let (draft_k, was_probe) = if lookup_hit.is_some() {
                    (avail_k, false)
                } else {
                    reflex.choose_k(avail_k)
                };
                if draft_k == 0 {
                    let serial = (adaptive && avail_k > 0).then(Instant::now);
                    // Pure serial 1-token decode step
                    let start_pos = self.state.pos;
                    self.forward_decode_rows(&[cur_tok], false)?;
                    // Keep MTP synchronized if present (1-row ingest of `(emb(cur_tok), prev_h)`)
                    if self.weights.mtp.is_some()
                        && self
                            .state
                            .mtp
                            .as_ref()
                            .is_some_and(|m| m.pos + 1 == start_pos)
                    {
                        self.upload_embeddings(&[cur_tok], 0, &[], self.scratch.mtp_emb.ptr())?;
                        let prev_h = self.state.mtp.as_ref().unwrap().last_h.ptr();
                        self.commit_mtp_rows(
                            1,
                            start_pos - 1,
                            self.scratch.mtp_emb.ptr(),
                            prev_h,
                        )?;
                        let dst_lh = self.state.mtp.as_ref().unwrap().last_h.ptr();
                        self.stream.dtod_async(
                            dst_lh,
                            self.state.last_h.ptr(),
                            self.cfg.dim * 2,
                        )?;
                    }
                    self.state.pos += 1;
                    self.state.prefix_tokens.push(cur_tok);
                    if self.use_ngram_lookup {
                        self.ngram_index.record_accepted(0, false);
                        self.ngram_index.push_token(cur_tok);
                    }
                    self.state.has_logits = true;
                    decode_steps += 1;

                    let next_tok = self.sample_last_logits(
                        self.state.pos as u64,
                        req.temperature,
                        req.top_p,
                        req.min_p,
                        eff_seed,
                    )?;
                    if let Some(start) = serial {
                        reflex.observe_serial(start.elapsed().as_secs_f64() * 1000.0, was_probe);
                    }
                    generated.push(next_tok);
                    cur_tok = next_tok;
                    if next_tok == EOS_TOKEN_ID {
                        finish_reason = "stop";
                        let _ = on_token(next_tok);
                        break 'decode;
                    }
                    if !on_token(next_tok) {
                        finish_reason = "cancelled";
                        break 'decode;
                    }
                    continue;
                }

                // Speculative MTP / FlatNgramIndex round (`1 anchor + drafts`)
                let t_draft = t_draft.expect("positive draft width");
                let (drafts, used_lookup) = if let Some(lp) = lookup_hit {
                    #[cfg(test)]
                    {
                        self.lookup_rounds += 1;
                    }
                    let take = lp.tokens.len().min(draft_k);
                    (lp.tokens[..take].to_vec(), true)
                } else {
                    (
                        self.draft_mtp_tokens(
                            cur_tok,
                            draft_k,
                            req.temperature,
                            req.top_p,
                            req.min_p,
                            eff_seed,
                            mtp_tau,
                        )?,
                        false,
                    )
                };
                spec_stats.draft_secs += t_draft.elapsed().as_secs_f64();

                let mut verify_toks = Vec::with_capacity(1 + draft_k);
                verify_toks.push(cur_tok);
                verify_toks.extend_from_slice(&drafts);

                let base_pos = self.state.pos;
                let t_verify = Instant::now();
                self.forward_decode_rows(&verify_toks, true)?;
                // Sample all `1 + draft_k` target tokens at exact positions `base_pos + 1 ..`
                let target_toks = self.sample_verify_rows(
                    verify_toks.len(),
                    (base_pos + 1) as u64,
                    req.temperature,
                    req.top_p,
                    req.min_p,
                    eff_seed,
                )?;
                spec_stats.verify_secs += t_verify.elapsed().as_secs_f64();

                // Match drafts sequentially against coupled target draws and emit tokens immediately,
                // stopping cleanly on mismatch, EOS, max_tokens, or caller cancellation so trunk & MTP
                // commit the exact same prefix as serial decode.
                let actual_drafts = drafts.len();
                let mut committed = 0usize;
                let mut stop_loop = false;
                for i in 0..=actual_drafts {
                    let tok = target_toks[i];
                    committed = i + 1;
                    generated.push(tok);
                    cur_tok = tok;
                    if tok == EOS_TOKEN_ID {
                        finish_reason = "stop";
                        let _ = on_token(tok);
                        stop_loop = true;
                        break;
                    }
                    if !on_token(tok) {
                        finish_reason = "cancelled";
                        stop_loop = true;
                        break;
                    }
                    if generated.len() >= req.max_tokens {
                        finish_reason = "length";
                        stop_loop = true;
                        break;
                    }
                    if i == actual_drafts || tok != drafts[i] {
                        break;
                    }
                }
                decode_steps += committed;
                let accepted = committed - 1;

                spec_stats.rounds += 1;
                spec_stats.total_drafted += actual_drafts;
                spec_stats.total_accepted += accepted;
                #[cfg(test)]
                if !used_lookup && (1..actual_drafts).contains(&accepted) {
                    self.partial_mtp_rounds += 1;
                }

                // Roll back GDP recurrent state & finalize `last_h`/`last_logits` + MTP catch-up
                let t_commit = Instant::now();
                if committed < verify_toks.len() {
                    self.state.restore_gdp_snapshot(&self.stream, committed - 1)?;
                    let d = self.cfg.dim;
                    let v = self.cfg.vocab_size;
                    let vh_ptr = self.state.mtp.as_ref().unwrap().verify_h.at((committed - 1) * d * 2);
                    self.stream
                        .dtod_async(self.state.last_h.ptr(), vh_ptr, d * 2)?;
                    self.stream.dtod_async(
                        self.state.last_logits.ptr(),
                        self.scratch.verify_logits.at((committed - 1) * v * 4),
                        v * 4,
                    )?;
                }

                // MTP catch-up: when `used_lookup` skipped `draft_mtp_tokens`, first write the
                // exact anchor position `base_pos - 1` using `(emb(verify_toks[0]), mtp.last_h)`.
                if used_lookup && self.state.mtp.is_some() {
                    self.upload_embeddings(&verify_toks[..1], 0, &[], self.scratch.mtp_emb.ptr())?;
                    let prev_h = self.state.mtp.as_ref().unwrap().last_h.ptr();
                    self.commit_mtp_rows(
                        1,
                        base_pos - 1,
                        self.scratch.mtp_emb.ptr(),
                        prev_h,
                    )?;
                }
                // Overwrite provisional positions `base_pos .. base_pos + accepted`
                // with exact true-trunk `(emb(drafts[..accepted]), verify_h[..accepted])`.
                if accepted > 0 {
                    self.upload_embeddings(
                        &drafts[..accepted],
                        0,
                        &[],
                        self.scratch.mtp_emb.ptr(),
                    )?;
                    let vh_ptr = self.state.mtp.as_ref().unwrap().verify_h.ptr();
                    self.commit_mtp_rows(accepted, base_pos, self.scratch.mtp_emb.ptr(), vh_ptr)?;
                } else if let Some(m) = &mut self.state.mtp {
                    m.pos = base_pos;
                }
                if let Some(m) = &self.state.mtp {
                    self.stream.dtod_async(
                        m.last_h.ptr(),
                        self.state.last_h.ptr(),
                        self.cfg.dim * 2,
                    )?;
                }

                self.state.pos = base_pos + committed;
                self.state
                    .prefix_tokens
                    .extend_from_slice(&verify_toks[..committed]);
                if self.use_ngram_lookup {
                    self.ngram_index.record_accepted(accepted, used_lookup);
                    self.ngram_index.extend_tokens(&verify_toks[..committed]);
                }
                self.state.has_logits = true;
                spec_stats.commit_secs += t_commit.elapsed().as_secs_f64();
                if adaptive && !used_lookup {
                    reflex.observe_round(
                        actual_drafts,
                        accepted,
                        t_draft.elapsed().as_secs_f64() * 1000.0,
                        was_probe,
                        false,
                    );
                }

                if stop_loop {
                    break 'decode;
                }
            }
        }

        let decode_secs = dec_t0.elapsed().as_secs_f64();

        // Save end-of-turn state into prefix cache for multi-turn continuation hits
        if !reap_active && self.prefix_cache.enabled() && self.state.pos > prompt.len() {
            let _ = self
                .prefix_cache
                .save(&self.stream, &self.cfg, &self.state, hit);
        }

        Ok(GenerateResult {
            prompt_tokens: prompt.len(),
            prefix_cached_tokens: hit.tokens,
            prefix_from_disk: hit.disk,
            generated_tokens: generated,
            decode_steps,
            prefill_secs,
            decode_secs,
            spec_stats,
            finish_reason,
        })
    }
}

#[cfg(test)]
mod test_fixture;

#[cfg(test)]
mod tests {
    use super::*;
    use super::test_fixture::*;
    use crate::vision::VisionEmbedSpan;
    use std::io::Write;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    mod lora;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "m3tis-m5-test-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_synthetic_mistral5(dir: &Path, flash_mode: bool) -> (PathBuf, PathBuf) {
        write_synthetic_mistral5_with_experts(dir, flash_mode, 8, 2)
    }

    fn write_synthetic_mistral5_with_experts(
        dir: &Path, flash_mode: bool, num_exp: usize, topk: usize,
    ) -> (PathBuf, PathBuf) {
        write_mistral5_fixture(dir, flash_mode, num_exp, topk, 256)
    }

    #[test]
    fn mistral5_synthetic_nano_and_flash_mtp_sparse_dsa_min_p_and_prefix_cache() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        for flash_mode in [false, true] {
            let tag = if flash_mode { "flash" } else { "nano" };
            let dir = temp_dir(tag);
            let pfx_dir = dir.join("pfx");
            let (ckpt, pack) = write_synthetic_mistral5(&dir, flash_mode);

            let opts = LoadOptions {
                pack_dense_q4: true,
                pack_head_q4: true,
                max_ctx: 64,
                prefill_batch: 16,
                ram_gib: 0.0,
                vram_gib: Some(0.5),
                prewarm_vram: false,
                prewarm_ram: false,
                prefix_cache_dir: Some(pfx_dir.clone()),
                prefix_cache_max_gib: 0.1,
                ..LoadOptions::default()
            };

            let mut eng = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            assert_eq!(eng.cfg.router_bias_on_logits, flash_mode);
            assert_eq!(eng.cfg.gdp_decay_lower_bound.is_some(), flash_mode);

            // 18 prompt tokens (>= MIN_TOKENS(16) for prefix cache, > chunk_rows(16) for multi-chunk
            // prefill + MTP catch-up, and > dsa_topk(4) for FP8 indexer + sparse MQA!).
            let prompt = [
                1i32, 17, 42, 99, 13, 200, 77, 5, 31, 88, 120, 64, 9, 155, 211, 3, 44, 190,
            ];

            // 1. Greedy serial vs depth=3 MTP must be 100% bit-exact (including GDP O(1) rollback!).
            let req_serial = GenerateRequest {
                prompt_tokens: &prompt,
                vision_spans: &[],
                max_tokens: 12,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 7,
                max_drafts: 0,
                conf_threshold: 0.0,
                fwd_opts: ForwardOpts {
                    spec_prefetch_p: 0,
                    ..Default::default()
                },
            };
            let out_serial = eng.generate_stream(&req_serial, &mut |_| true).unwrap();
            assert_eq!(out_serial.generated_tokens.len(), 12);

            let req_mtp = GenerateRequest {
                max_drafts: 3,
                ..req_serial
            };
            let out_mtp = eng.generate_stream(&req_mtp, &mut |_| true).unwrap();
            assert_eq!(
                out_mtp.generated_tokens, out_serial.generated_tokens,
                "{tag}: depth=3 MTP must match serial greedy bit-for-bit"
            );
            assert_eq!(out_mtp.prefix_cached_tokens, prompt.len(), "{tag}: RAM prefix cache hit");

            // 2. Cross-engine M3TISPFX v2 disk prefix cache roundtrip must match bit-for-bit.
            let mut eng2 = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            let out_disk = eng2.generate_stream(&req_mtp, &mut |_| true).unwrap();
            assert_eq!(out_disk.prefix_cached_tokens, prompt.len(), "{tag}: disk prefix cache hit");
            assert!(out_disk.prefix_from_disk, "{tag}: expected disk hit");
            assert_eq!(
                out_disk.generated_tokens, out_serial.generated_tokens,
                "{tag}: disk prefix hit must match cold generation bit-for-bit"
            );

            // 3. Stochastic min_p sampling is deterministic for a fixed seed and never mutates last_logits.
            let req_stoch = GenerateRequest {
                temperature: 0.8,
                top_p: 1.0,
                min_p: 0.15,
                seed: 12345,
                max_tokens: 6,
                max_drafts: 3,
                ..req_serial
            };
            let s1 = eng.generate_stream(&req_stoch, &mut |_| true).unwrap();
            let s2 = eng.generate_stream(&req_stoch, &mut |_| true).unwrap();
            assert_eq!(s1.generated_tokens, s2.generated_tokens, "{tag}: DICE+min_p determinism");

            // 4. End-to-end Pixtral vision encoder + splice (replaces ONLY image_token_id(10), keeps [IMG_END](13)).
            let synth_img =
                DecodedImage::from_rgba(56, 28, vec![128u8; 56 * 28 * 4], false).unwrap();
            let encoded = eng.encode_images(&[synth_img]).unwrap();
            assert_eq!(encoded.len(), 1);
            assert_eq!(encoded[0].token_count, 3); // [IMG, IMG, IMG_END]
            let vis_prompt = [1i32, 10, 10, 13, 5];
            let vis_span = VisionEmbedSpan {
                token_start: 1,
                token_len: encoded[0].token_count,
                embeds_bf16: &encoded[0].embeds_bf16,
                content_sha256: encoded[0].content_sha256,
                grid_thw: encoded[0].grid_thw,
            };
            let req_vis = GenerateRequest {
                prompt_tokens: &vis_prompt,
                vision_spans: &[vis_span],
                max_tokens: 4,
                max_drafts: 0,
                ..req_serial
            };
            let out_vis = eng.generate_stream(&req_vis, &mut |_| true).unwrap();
            assert_eq!(out_vis.generated_tokens.len(), 4);

            // 5. S1 regression: a mid-decode error resets live recurrent state & clears graphs so
            //    a subsequent request sharing the prefix cannot reuse half-advanced state.
            let bad_prompt = prompt;
            let req_clean = GenerateRequest {
                prompt_tokens: &bad_prompt,
                max_tokens: 4,
                max_drafts: 0,
                ..req_serial
            };
            eng.state.reset(&eng.stream).unwrap();
            eng.prefix_cache = prefix_cache::PrefixCache::new(
                &LoadOptions {
                    prefix_cache_slots: 1,
                    ..LoadOptions::default()
                },
                &[],
                &eng.weights,
                eng.vision.as_ref(),
                &pack,
                None,
                &eng.pool,
            );
            eng.forward_prefill(&bad_prompt, &[]).unwrap();
            assert_eq!(eng.state.pos, bad_prompt.len());
            // With `prefix_cache_slots: 1`, `prepare` hits the live prefilled state and skips
            // prefill; shrinking `scratch.positions` to 2 bytes (< 4 bytes per i32) causes
            // `forward_decode_rows` to fail mid-decode, exercising the S1 error-reset wrapper.
            let saved_pos_buf = std::mem::replace(
                &mut eng.scratch.positions,
                ctx.alloc_device(2).unwrap(),
            );
            let decode_err = eng.generate_stream(&req_clean, &mut |_| true);
            assert!(decode_err.is_err(), "{tag}: expected decode-stage error");
            assert_eq!(eng.state.pos, 0, "{tag}: S1 decode error must reset state.pos");
            assert!(
                eng.state.prefix_tokens.is_empty(),
                "{tag}: S1 decode error must clear prefix_tokens"
            );
            assert!(
                !eng.state.has_logits,
                "{tag}: S1 decode error must clear has_logits"
            );
            eng.scratch.positions = saved_pos_buf;
            let out_recovered = eng.generate_stream(&req_clean, &mut |_| true).unwrap();
            assert_eq!(
                out_recovered.generated_tokens,
                out_serial.generated_tokens[..4],
                "{tag}: S1 recovery after decode error must match clean baseline bit-for-bit"
            );

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn mistral5_pruned_variable_width_and_dense_ffn_matches_unpruned_and_caches() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let dir = temp_dir("pruned");
        let wgt_dir = dir.join("wgt");
        let pfx_dir = dir.join("pfx");
        let (ckpt, _orig_pack) = write_synthetic_mistral5(&dir, false);

        // Rewrite consolidated.safetensors so:
        // - layers.1.ffn.ffn.w1.weight [512, 256] has rows 128..384 set to 0.0 (50% dead -> kept_h=256)
        // - layers.2.shared_experts.w1.weight [256, 256] has rows 128..256 set to 2^-20 (50% dead -> kept_h=128)
        // - mtp_layers.0.shared_experts.w1.weight [256, 256] has rows 64..192 set to 0.0 (50% dead -> kept_h=128)
        let st_path = ckpt.join("consolidated.safetensors");
        let st_idx = m3tis_format::safetensors::SafetensorsIndex::open_dir(&ckpt).unwrap();
        let mut st_mod = std::fs::read(&st_path).unwrap();
        let tiny_bf16 = weights::f32_to_bf16(2.0f32.powi(-20)).to_le_bytes();
        let zero_range = |buf: &mut [u8], name: &str, row_start: usize, row_end: usize, d: usize, val: [u8; 2]| {
            let loc = st_idx.get(name).unwrap();
            let base = loc.file_offset as usize;
            for r in row_start..row_end {
                for c in 0..d {
                    let off = base + (r * d + c) * 2;
                    buf[off] = val[0];
                    buf[off + 1] = val[1];
                }
            }
        };
        zero_range(&mut st_mod, "layers.1.ffn.ffn.w1.weight", 128, 384, 256, [0, 0]);
        zero_range(&mut st_mod, "layers.2.shared_experts.w1.weight", 128, 256, 256, tiny_bf16);
        zero_range(&mut st_mod, "mtp_layers.0.shared_experts.w1.weight", 64, 192, 256, [0, 0]);
        std::fs::write(&st_path, &st_mod).unwrap();

        // Build paired unpruned (uniform half_n=128) and per-expert pruned (half_n in {128, 80, 48, 16})
        // M3TISPK4 packs over the exact same live MXFP4 weights. Putting dead rows at `[2*kept_hn..256]`
        // (all multiples of 32) keeps every live w2 32-element block identical so unpruned vs pruned is
        // numerically identical up to dead 2^-27 residual!
        let layers = 2usize;
        let num_exp = 8usize;
        let lat = 256usize;
        let full_h = 256usize;
        let full_hn = full_h / 2;
        let mut rng = Lcg(0xDEAD_B33F_CAFE_0001);

        let kept_hns: Vec<usize> = (0..(layers * num_exp))
            .map(|k| match k % 4 {
                0 => 128, // full hot
                1 => 80,  // partial hot
                2 => 48,  // cold max
                _ => 16,  // tiny cold
            })
            .collect();

        // Generate raw per-expert full w1 (256 x 256) and w2 (256 x 256) with dead rows `[2*khn..256]`
        // having E8M0 scale = 100 (2^-27).
        struct ExpRaw {
            w1_nib: Vec<u8>,
            w1_sc: Vec<u8>,
            w2_nib: Vec<u8>,
            w2_sc: Vec<u8>,
        }
        let mut exps = Vec::with_capacity(layers * num_exp);
        for &khn in &kept_hns {
            let kh = 2 * khn;
            let mut w1_nib = vec![0u8; full_h * (lat / 2)];
            let mut w1_sc = vec![122u8; full_h * (lat / 32)];
            let mut w2_nib = vec![0u8; lat * (full_h / 2)];
            let w2_sc = vec![122u8; lat * (full_h / 32)];
            for b in &mut w1_nib {
                rng.0 = rng.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (rng.0 >> 56) as u8;
            }
            for b in &mut w2_nib {
                rng.0 = rng.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (rng.0 >> 56) as u8;
            }
            // Mark dead rows in w1 with scale=100 (2^-27 -> squared relu ~ 1e-16).
            for r in kh..full_h {
                for g in 0..(lat / 32) {
                    w1_sc[r * (lat / 32) + g] = 100;
                }
            }
            exps.push(ExpRaw {
                w1_nib,
                w1_sc,
                w2_nib,
                w2_sc,
            });
        }

        let write_pack = |path: &Path, pruned: bool| {
            use std::io::{Seek, SeekFrom};
            let align4k = |n: u64| (n + 4095) & !4095;
            let zeros = [0u8; 4096];
            let mut pf = std::fs::File::create(path).unwrap();
            pf.write_all(&zeros).unwrap();
            let mut written = 4096u64;
            let mut toc = Vec::with_capacity(layers * num_exp * 64);
            let mut max_strides = [0u64; 3];
            for (k, exp) in exps.iter().enumerate() {
                let hn = if pruned { kept_hns[k] } else { full_hn };
                let kh = 2 * hn;
                let w1_row_nib = lat / 2;
                let w1_row_sc = lat / 32;
                let mut w1_lo = Vec::with_capacity(hn * (w1_row_nib + w1_row_sc));
                w1_lo.extend_from_slice(&exp.w1_nib[..hn * w1_row_nib]);
                w1_lo.extend_from_slice(&exp.w1_sc[..hn * w1_row_sc]);
                let mut w1_hi = Vec::with_capacity(hn * (w1_row_nib + w1_row_sc));
                w1_hi.extend_from_slice(&exp.w1_nib[hn * w1_row_nib..kh * w1_row_nib]);
                w1_hi.extend_from_slice(&exp.w1_sc[hn * w1_row_sc..kh * w1_row_sc]);
                let mut w2 = Vec::with_capacity(lat * (kh / 2 + kh / 32));
                for r in 0..lat {
                    let s = r * (full_h / 2);
                    w2.extend_from_slice(&exp.w2_nib[s..s + kh / 2]);
                }
                for r in 0..lat {
                    let s = r * (full_h / 32);
                    w2.extend_from_slice(&exp.w2_sc[s..s + kh / 32]);
                }
                let comps = [&w1_lo, &w1_hi, &w2];
                let mut rec = [0u8; 64];
                for p in 0..3 {
                    let len = comps[p].len() as u64;
                    let stride = align4k(len);
                    max_strides[p] = max_strides[p].max(stride);
                    pf.write_all(comps[p]).unwrap();
                    pf.write_all(&zeros[..(stride - len) as usize]).unwrap();
                    rec[8 * p..8 * p + 8].copy_from_slice(&written.to_le_bytes());
                    rec[24 + 4 * p..28 + 4 * p].copy_from_slice(&(len as u32).to_le_bytes());
                    rec[36 + 4 * p..40 + 4 * p].copy_from_slice(&(stride as u32).to_le_bytes());
                    rec[52 + p] = 8;
                    written += stride;
                }
                rec[48..52].copy_from_slice(&(k as u32).to_le_bytes());
                toc.extend_from_slice(&rec);
            }
            let toc_offset = written;
            pf.write_all(&toc).unwrap();
            let mut header = [0u8; 56];
            header[..8].copy_from_slice(b"M3TISPK4");
            header[8..12].copy_from_slice(&(layers as u32).to_le_bytes());
            header[12..16].copy_from_slice(&(num_exp as u32).to_le_bytes());
            for (i, v) in [toc_offset, toc.len() as u64]
                .iter()
                .chain(&max_strides)
                .enumerate()
            {
                header[16 + 8 * i..24 + 8 * i].copy_from_slice(&v.to_le_bytes());
            }
            pf.seek(SeekFrom::Start(0)).unwrap();
            pf.write_all(&header).unwrap();
            pf.flush().unwrap();
        };

        let unpruned_pack = dir.join("unpruned.m3tis");
        let pruned_pack = dir.join("pruned.m3tis");
        write_pack(&unpruned_pack, false);
        write_pack(&pruned_pack, true);
        assert!(
            std::fs::metadata(&pruned_pack).unwrap().len()
                < std::fs::metadata(&unpruned_pack).unwrap().len()
        );

        let base_opts = LoadOptions {
            pack_dense_q4: false,
            pack_head_q4: false,
            max_ctx: 64,
            prefill_batch: 16,
            ram_gib: 0.0,
            vram_gib: Some(0.5),
            prewarm_vram: false,
            prewarm_ram: false,
            weight_cache_dir: Some(wgt_dir.clone()),
            weight_cache_max_gib: 1.0,
            prefix_cache_dir: Some(pfx_dir.clone()),
            prefix_cache_max_gib: 0.1,
            ..LoadOptions::default()
        };

        let prompt = [
            1i32, 17, 42, 99, 13, 200, 77, 5, 31, 88, 120, 64, 9, 155, 211, 3, 44, 190,
        ];
        let req = GenerateRequest {
            prompt_tokens: &prompt,
            vision_spans: &[],
            max_tokens: 10,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 7,
            max_drafts: 0,
            conf_threshold: 0.0,
            fwd_opts: ForwardOpts {
                spec_prefetch_p: 0,
                ..Default::default()
            },
        };

        // 1. Baseline: unpruned pack + unpruned dense/shared FFNs (prune_dense_exp = 0).
        let mut eng_base =
            Mistral5Engine::load_inner(&ctx, &ckpt, &unpruned_pack, &base_opts, 0).unwrap();
        let dense_w1_base = match &eng_base.weights.blocks[0].ffn {
            weights::BlockFfnWeights::Dense { ffn, .. } => ffn.w1.n(),
            _ => panic!("expected dense block 0"),
        };
        assert_eq!(dense_w1_base, 512);
        let out_base = eng_base.generate_stream(&req, &mut |_| true).unwrap();
        let mut logits_base = vec![0f32; eng_base.cfg.vocab_size];
        unsafe {
            eng_base
                .stream
                .dtoh_async(
                    logits_base.as_mut_ptr() as *mut u8,
                    eng_base.state.last_logits.ptr(),
                    logits_base.len() * 4,
                )
                .unwrap();
        }
        eng_base.stream.synchronize().unwrap();

        // 2. Pruned: variable-width split-slab MXFP4 pack + pruned dense/shared FFNs (exp = 112).
        let mut eng_pruned = Mistral5Engine::load_inner(
            &ctx,
            &ckpt,
            &pruned_pack,
            &base_opts,
            weights::DEFAULT_PRUNE_DENSE_EXP,
        )
        .unwrap();
        let (vhot, vcold) = eng_pruned.pool.vram_hot_cold_slots();
        assert!(vhot > 0 && vcold > 0, "expected split hot/cold VRAM slabs, got ({vhot}, {vcold})");
        let dense_w1_pruned = match &eng_pruned.weights.blocks[0].ffn {
            weights::BlockFfnWeights::Dense { ffn, .. } => ffn.w1.n(),
            _ => panic!("expected dense block 0"),
        };
        let shared_w1_pruned = match &eng_pruned.weights.blocks[1].ffn {
            weights::BlockFfnWeights::Moe { moe, .. } => moe.shared_w1.n(),
            _ => panic!("expected moe block 1"),
        };
        let mtp_shared_w1_pruned = eng_pruned
            .weights
            .mtp
            .as_ref()
            .unwrap()
            .layers[0]
            .moe
            .as_ref()
            .unwrap()
            .shared_w1
            .n();
        assert_eq!(dense_w1_pruned, 256, "dense FFN should prune 50% dead rows -> 256");
        assert_eq!(shared_w1_pruned, 128, "trunk shared FFN should prune 50% dead rows -> 128");
        assert_eq!(mtp_shared_w1_pruned, 128, "MTP shared FFN should prune 50% dead rows -> 128");

        let out_pruned = eng_pruned.generate_stream(&req, &mut |_| true).unwrap();
        let mut logits_pruned = vec![0f32; eng_pruned.cfg.vocab_size];
        unsafe {
            eng_pruned
                .stream
                .dtoh_async(
                    logits_pruned.as_mut_ptr() as *mut u8,
                    eng_pruned.state.last_logits.ptr(),
                    logits_pruned.len() * 4,
                )
                .unwrap();
        }
        eng_pruned.stream.synchronize().unwrap();
        let max_logit_diff = logits_base
            .iter()
            .zip(&logits_pruned)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            out_pruned.generated_tokens, out_base.generated_tokens,
            "pruned variable-width + dense/shared tokens must match unpruned baseline"
        );
        assert!(
            max_logit_diff < 1e-3,
            "pruned vs unpruned logit drift too large: {max_logit_diff}"
        );

        // 3. Depth=3 MTP on pruned engine must match serial greedy bit-for-bit.
        let req_mtp = GenerateRequest {
            max_drafts: 3,
            ..req
        };
        let out_mtp = eng_pruned.generate_stream(&req_mtp, &mut |_| true).unwrap();
        assert_eq!(out_mtp.generated_tokens, out_pruned.generated_tokens);

        // 4. Reload pruned engine from M3TISWGT weight cache + M3TISPFX disk prefix cache (and Q4 dense!).
        let mut eng_cached = Mistral5Engine::load_inner(
            &ctx,
            &ckpt,
            &pruned_pack,
            &base_opts,
            weights::DEFAULT_PRUNE_DENSE_EXP,
        )
        .unwrap();
        let cached_dense_w1 = match &eng_cached.weights.blocks[0].ffn {
            weights::BlockFfnWeights::Dense { ffn, .. } => ffn.w1.n(),
            _ => panic!("expected dense block 0"),
        };
        assert_eq!(cached_dense_w1, 256, "weight cache hit must restore pruned dense width");
        let out_cached = eng_cached.generate_stream(&req_mtp, &mut |_| true).unwrap();
        assert_eq!(out_cached.prefix_cached_tokens, prompt.len());
        assert!(out_cached.prefix_from_disk);
        assert_eq!(out_cached.generated_tokens, out_pruned.generated_tokens);

        // 5. Q4 dense mode with pruned dense/shared FFNs + weight-cache roundtrip!
        let q4_opts = LoadOptions {
            pack_dense_q4: true,
            pack_head_q4: true,
            ..base_opts.clone()
        };
        let mut eng_q4_1 = Mistral5Engine::load_inner(
            &ctx,
            &ckpt,
            &pruned_pack,
            &q4_opts,
            weights::DEFAULT_PRUNE_DENSE_EXP,
        )
        .unwrap();
        let out_q4_1 = eng_q4_1.generate_stream(&req_mtp, &mut |_| true).unwrap();
        let mut eng_q4_2 = Mistral5Engine::load_inner(
            &ctx,
            &ckpt,
            &pruned_pack,
            &q4_opts,
            weights::DEFAULT_PRUNE_DENSE_EXP,
        )
        .unwrap();
        let out_q4_2 = eng_q4_2.generate_stream(&req_mtp, &mut |_| true).unwrap();
        assert_eq!(out_q4_1.generated_tokens, out_q4_2.generated_tokens);

        // 6. Stack 50% REAP pruning directly on top of the variable-width `--prune-dead` pack!
        //    Keep half_ns {128, 80, 48, 16} across live trunk experts (0,1,2,3) and prune (4,5,6,7),
        //    preserving split hot/cold slabs alongside 0-byte REAP tombstones.
        let mut stacked_live = vec![true; layers * num_exp];
        for e in 4..num_exp {
            stacked_live[e] = false;
        }
        let stacked_pack = dir.join("pruned_dead_plus_reap50.m3tis");
        PackCatalog::write_pruned_copy(&pruned_pack, &stacked_pack, &stacked_live, None).unwrap();
        let mut eng_stacked = Mistral5Engine::load_inner(
            &ctx,
            &ckpt,
            &stacked_pack,
            &q4_opts,
            weights::DEFAULT_PRUNE_DENSE_EXP,
        )
        .unwrap();
        let (sh, sc) = eng_stacked.pool.vram_hot_cold_slots();
        assert!(sh > 0 && sc > 0, "stacked variable-width + REAP pack must preserve split slabs");
        let out_st_ser = eng_stacked.generate_stream(&req, &mut |_| true).unwrap();
        let out_st_mtp = eng_stacked.generate_stream(&req_mtp, &mut |_| true).unwrap();
        assert_eq!(out_st_ser.generated_tokens, out_st_mtp.generated_tokens);
        for e in 4..num_exp {
            assert_eq!(eng_stacked.expert_hits()[e], 0, "pruned expert {e} must never be routed");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mistral5_reap_calibrate_prune_and_masked_routing_nano_and_flash() {
        use m3tis_format::reap::{ReapMetric, ReapPlanOpts};
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        for flash_mode in [false, true] {
            let tag = if flash_mode { "reap-flash" } else { "reap-nano" };
            let dir = temp_dir(tag);
            let wgt_dir = dir.join("wgt");
            let pfx_dir = dir.join("pfx");
            let (ckpt, pack) = write_synthetic_mistral5(&dir, flash_mode);

            let opts = LoadOptions {
                pack_dense_q4: true,
                pack_head_q4: true,
                max_ctx: 64,
                prefill_batch: 16,
                ram_gib: 0.0,
                vram_gib: Some(0.5),
                prewarm_vram: false,
                prewarm_ram: false,
                weight_cache_dir: Some(wgt_dir.clone()),
                weight_cache_max_gib: 1.0,
                prefix_cache_dir: Some(pfx_dir.clone()),
                prefix_cache_max_gib: 0.1,
                ..LoadOptions::default()
            };

            let prompt = [
                1i32, 17, 42, 99, 13, 200, 77, 5, 31, 88, 120, 64, 9, 155, 211, 3, 44, 190,
            ];
            let cal_req = GenerateRequest {
                prompt_tokens: &prompt,
                vision_spans: &[],
                max_tokens: 0,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 7,
                max_drafts: 0,
                conf_threshold: 0.0,
                fwd_opts: ForwardOpts::default(),
            };
            let gen_req = GenerateRequest {
                max_tokens: 8,
                max_drafts: 0,
                ..cal_req
            };

            // 1. Baseline unpruned run (populates M3TISWGT + M3TISPFX)
            let mut eng_base = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            let out_base = eng_base.generate_stream(&gen_req, &mut |_| true).unwrap();

            // 2. Calibrate REAP with MTP disabled (mirrors `m3tis reap calibrate`)
            let cal_opts = LoadOptions {
                disable_drafter: true,
                prefix_cache_slots: 0,
                prefix_cache_dir: None,
                ..opts.clone()
            };
            let mut eng_cal = Mistral5Engine::load(&ctx, &ckpt, &pack, &cal_opts).unwrap();
            eng_cal.set_reap_calibration(true).unwrap();
            eng_cal.generate_stream(&cal_req, &mut |_| false).unwrap();
            let profile = eng_cal.take_reap_profile().expect("REAP profile");
            assert_eq!(profile.layers, 2);
            assert_eq!(profile.experts_per_layer, 8);
            assert_eq!(profile.top_k, 2);
            assert_eq!(profile.total_tokens, prompt.len() as u64);
            let trunk_obs: u64 = profile.stats[..8].iter().map(|s| s.count).sum();
            assert_eq!(trunk_obs, (prompt.len() * 2) as u64, "{tag}: expected T*top_k trunk observations");
            assert!(
                profile.stats[..8]
                    .iter()
                    .filter(|s| s.count > 0)
                    .all(|s| s.ean_sum > 0.0 && s.weighted_ean_sum > 0.0),
                "{tag}: positive REAP EAN sums expected"
            );
            assert_eq!(
                profile.stats[8..16].iter().map(|s| s.count).sum::<u64>(),
                0,
                "{tag}: disabled MTP layer should have 0 observations"
            );

            // 3. Build 50% REAP plan on trunk layer 0 (skipping MTP layer 1) and write pruned M3TISPK4 pack
            let plan = profile
                .build_plan(&ReapPlanOpts {
                    ratio: 0.5,
                    metric: ReapMetric::Reap,
                    min_live_per_layer: 2,
                    preserve_super_experts: false,
                    preserve_outliers: false,
                    protect_address_layers: false,
                    dense_prefix: 0,
                    skip_layers: vec![1],
                    global: false,
                })
                .unwrap();
            assert_eq!(plan.live_mask[..8].iter().filter(|&&v| v).count(), 4);
            assert_eq!(plan.live_mask[8..16].iter().filter(|&&v| v).count(), 8);

            let pruned_pack = dir.join("experts_reap50.m3tis");
            let ranks = profile.zipf_ranks(ReapMetric::Reap);
            PackCatalog::write_pruned_copy(&pack, &pruned_pack, &plan.live_mask, Some(&ranks))
                .unwrap();
            assert!(
                std::fs::metadata(&pruned_pack).unwrap().len()
                    < std::fs::metadata(&pack).unwrap().len(),
                "{tag}: pruned pack must be smaller"
            );

            // 4. Load pruned pack with shared M3TISWGT + M3TISPFX dirs; verify:
            //    - zero hits on pruned experts across prefill + decode + depth=3 MTP
            //    - serial vs MTP bit-exact parity
            //    - M3TISPFX v2 does NOT alias unpruned pack on first run, hits disk on second run
            let mut eng_pruned = Mistral5Engine::load(&ctx, &ckpt, &pruned_pack, &opts).unwrap();
            let out_pruned_serial = eng_pruned.generate_stream(&gen_req, &mut |_| true).unwrap();
            assert!(!out_pruned_serial.prefix_from_disk, "{tag}: must not alias unpruned M3TISPFX");
            let req_mtp = GenerateRequest {
                max_drafts: 3,
                ..gen_req
            };
            let out_pruned_mtp = eng_pruned.generate_stream(&req_mtp, &mut |_| true).unwrap();
            assert_eq!(
                out_pruned_mtp.generated_tokens, out_pruned_serial.generated_tokens,
                "{tag}: pruned depth=3 MTP must match serial bit-for-bit"
            );
            for (k, &live) in plan.live_mask.iter().enumerate() {
                if !live {
                    assert_eq!(
                        eng_pruned.expert_hits()[k],
                        0,
                        "{tag}: pruned expert key {k} must never be routed"
                    );
                }
            }

            // 5. Disk prefix roundtrip on pruned pack hits disk and matches bit-for-bit.
            let mut eng_pruned2 = Mistral5Engine::load(&ctx, &ckpt, &pruned_pack, &opts).unwrap();
            let out_pruned_disk = eng_pruned2.generate_stream(&req_mtp, &mut |_| true).unwrap();
            assert!(out_pruned_disk.prefix_from_disk, "{tag}: expected disk hit on pruned pack");
            assert_eq!(out_pruned_disk.generated_tokens, out_pruned_serial.generated_tokens);

            // 6. Reloading UNPRUNED pack from the same M3TISWGT cache must match baseline bit-for-bit
            //    (proves router_biases masking never mutated cached dense weights).
            let mut eng_base2 = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            let out_base2 = eng_base2.generate_stream(&gen_req, &mut |_| true).unwrap();
            assert_eq!(out_base2.generated_tokens, out_base.generated_tokens);

            // 7. Pack with fewer than top_k=2 live experts in a layer must be rejected by preflight.
            let mut too_few = vec![true; 16];
            for v in &mut too_few[1..8] {
                *v = false;
            }
            let bad_pack = dir.join("experts_too_few.m3tis");
            PackCatalog::write_pruned_copy(&pack, &bad_pack, &too_few, None).unwrap();
            assert!(
                Mistral5Engine::preflight_cpu(&ckpt, &bad_pack).is_err(),
                "{tag}: preflight must reject layer with 1 < top_k=2 live experts"
            );

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Trunk position, MTP position, and every live GDP, DSA, MTP KV/indexer, hidden and logits byte.
    fn dump_state_bytes(eng: &Mistral5Engine) -> (usize, Option<usize>, Vec<u8>) {
        let mut out = Vec::new();
        let mut push_prefix = |buf: &m3tis_cuda::DeviceBuf, len: usize| {
            if len == 0 {
                return;
            }
            let mut tmp = vec![0u8; len];
            unsafe {
                eng.stream
                    .dtoh_async(tmp.as_mut_ptr(), buf.ptr(), len)
                    .unwrap();
            }
            eng.stream.synchronize().unwrap();
            out.extend_from_slice(&tmp);
        };
        let max_ctx = eng.state.max_ctx;
        let trunk_pos = eng.state.pos;
        for g in &eng.state.gdp_layers {
            push_prefix(&g.conv_state, g.conv_state.len());
            push_prefix(&g.ssm_state, g.ssm_state.len());
        }
        for d in &eng.state.dsa_layers {
            let kv_row = d.kv_cache.len() / max_ctx;
            let idx_row = d.idx_k_cache.len() / max_ctx;
            push_prefix(&d.kv_cache, trunk_pos * kv_row);
            push_prefix(&d.idx_k_cache, trunk_pos * idx_row);
        }
        let mtp_pos = eng.state.mtp.as_ref().map(|m| m.pos);
        if let Some(m) = &eng.state.mtp {
            let kv_row = m.dsa.kv_cache.len() / max_ctx;
            let idx_row = m.dsa.idx_k_cache.len() / max_ctx;
            push_prefix(&m.dsa.kv_cache, m.pos * kv_row);
            push_prefix(&m.dsa.idx_k_cache, m.pos * idx_row);
            push_prefix(&m.last_h, m.last_h.len());
        }
        push_prefix(&eng.state.last_h, eng.state.last_h.len());
        push_prefix(&eng.state.last_logits, eng.state.last_logits.len());
        (trunk_pos, mtp_pos, out)
    }

    /// A prompt whose first round takes a >=6-gram lookup draft (`[70, 71, 72]`) that differs from
    /// the model's next token, so `cur_tok` after verify differs from `verify_toks[0]`.
    fn lookup_prompt(probe: &mut Mistral5Engine) -> Vec<i32> {
        let anchor = [21i32, 22, 23, 24, 25];
        let mut seen: Vec<i32> = Vec::new();
        let mut prompt = Vec::new();
        probe.use_ngram_lookup = false;
        for _ in 0..16 {
            prompt.clear();
            for &t in &seen {
                prompt.extend_from_slice(&anchor);
                prompt.push(t);
                prompt.extend_from_slice(&[70, 71, 72, 73]);
            }
            prompt.extend_from_slice(&anchor);
            let r = probe
                .generate_stream(
                    &GenerateRequest {
                        prompt_tokens: &prompt,
                        max_tokens: 1,
                        max_drafts: 0,
                        conf_threshold: 0.0,
                        temperature: 0.0,
                        top_p: 1.0,
                        min_p: 0.0,
                        seed: 7,
                        fwd_opts: ForwardOpts::default(),
                        vision_spans: &[],
                    },
                    &mut |_| true,
                )
                .unwrap();
            let t0 = r.generated_tokens[0];
            if seen.contains(&t0) {
                return prompt;
            }
            seen.push(t0);
        }
        panic!("no lookup-triggering prompt after 16 probes")
    }

    fn ragged_mxfp4_fixture(dir: &Path, flash: bool) -> (PathBuf, PathBuf) {
        write_mistral5_fixture_with_widths(dir, flash, 64, 8, 256, |k| {
            [256, 224, 192, 160][k % 4]
        })
    }

    #[test]
    fn cpu_mxfp4_fixture_geometry() {
        for flash in [false, true] {
            let dir = temp_dir("cpu_mxfp4_preflight");
            let (ckpt, pack) = ragged_mxfp4_fixture(&dir, flash);
            Mistral5Engine::preflight_cpu(&ckpt, &pack).unwrap();
            let cat = PackCatalog::open(&pack).unwrap();
            let widths = validate_mxfp4_geometry(&cat, 256, 256, 1, 64, 8).unwrap();
            assert!(widths.chunks_exact(4).all(|half| half == [128, 112, 96, 80]));
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn gpu_mistral5_packed_vram_parity() {
        let ctx = CudaContext::new(0).unwrap();
        let dir = temp_dir("packed_vram");
        // Width 64 (half_n=32, lat=256) rounds independently to w1=8192, w2=12288 (2*w1 - 4096),
        // matching real Mistral-5 packs where 4 KiB sector rounding breaks exact 1:1:2.
        let (ckpt, pack) = write_mistral5_fixture_with_widths(&dir, true, 256, 8, 256, |k| {
            [224, 160, 64, 32][k % 4]
        });
        let raw_cat = PackCatalog::open(&pack).unwrap();
        assert!(raw_cat.entries.iter().any(|e| {
            e.components[2].aligned_len + 4096 == 2 * e.components[0].aligned_len
        }));
        let ranked = dir.join("ranked.m3tis");
        let ranks: Vec<_> = (0..512).map(|i| i * 73 % 512).collect();
        PackCatalog::write_pruned_copy(&pack, &ranked, &[true; 512], Some(&ranks)).unwrap();
        let prompt = [1, 7, 13, 21, 5, 19, 3, 20, 17, 23, 12, 9];
        let request = GenerateRequest {
            prompt_tokens: &prompt, vision_spans: &[], max_tokens: 8, temperature: 0.,
            top_p: 1., min_p: 0., seed: 7, max_drafts: 3, conf_threshold: 0.,
            fwd_opts: ForwardOpts { spec_prefetch_p: 0, ..Default::default() },
        };
        for mixed in [false, true] {
            let opts = LoadOptions {
                vram_gib: Some(if mixed { 8. / 1024. } else { 0.0625 }),
                ram_gib: 0.0625, max_ctx: 64, max_chunk_rows: 4, prefill_batch: 12,
                prefix_cache_slots: 0, ..LoadOptions::default()
            };
            let run = |packed: bool, cpu: bool| {
                // Inject just these settings, avoiding mutation of the threaded test process.
                let mut eng = Mistral5Engine::load_with_settings(&ctx, &ckpt, &ranked, &opts, 0, |k| {
                    match k {
                        "M3TIS_PACKED_VRAM" => Some(u8::from(packed).to_string()),
                        "M3TIS_CPU_MXFP4" => Some(u8::from(cpu).to_string()),
                        "M3TIS_CPU_MXFP4_MAX_ROWS" => Some("4".into()),
                        _ => None,
                    }
                }).unwrap();
                assert_eq!(eng.pool.vram_is_packed(), packed);
                assert_eq!(eng.all_experts_in_vram_plus_ram, mixed);
                assert!(eng.pool.all_experts_resident());
                assert_eq!(eng.cpu_route.is_some(), cpu);
                let before = eng.pool.stats;
                let mut logits = Vec::<f32>::new();
                let mut read = |eng: &Mistral5Engine, ptr, rows| {
                    let start = logits.len();
                    let n = rows * eng.cfg.vocab_size;
                    logits.resize(start + n, 0.);
                    unsafe {
                        eng.stream.dtoh_async(logits[start..].as_mut_ptr().cast(), ptr, n * 4).unwrap();
                    }
                    eng.stream.synchronize().unwrap();
                };
                eng.forward_prefill(&prompt, &[]).unwrap();
                assert!(eng.layer_major_batches > 0);
                read(&eng, eng.state.last_logits.ptr(), 1usize);
                for tokens in [&[7][..], &[1, 7, 13, 21][..]] {
                    eng.forward_decode_rows(tokens, tokens.len() > 1).unwrap();
                    read(&eng, eng.scratch.verify_logits.ptr(), tokens.len());
                    eng.state.pos += tokens.len();
                }
                let output = eng.generate_stream(&request, &mut |_| true).unwrap();
                assert!(eng.mtp_moe_dispatches > 0);
                let stats = eng.pool.stats;
                assert_eq!(stats.disk_misses, before.disk_misses);
                assert!(stats.vram_hits > before.vram_hits);
                assert_eq!(stats.cpu_hits > before.cpu_hits, cpu);
                assert_eq!(stats.ram_hits > before.ram_hits, mixed);
                assert!(logits.iter().all(|x| x.is_finite()) && logits.iter().any(|&x| x != 0.));
                eprintln!("Mistral mixed={mixed} packed={packed} cpu={cpu} cpu_hits={} logits={} tokens={:?}",
                    stats.cpu_hits - before.cpu_hits, logits.len(), output.generated_tokens);
                (output.generated_tokens, logits)
            };
            let (tokens, gpu) = run(false, false);
            let (packed_tokens, packed) = run(true, false);
            assert_eq!(tokens, packed_tokens);
            assert!(gpu.iter().map(|x| x.to_bits()).eq(packed.iter().map(|x| x.to_bits())));
            if mixed {
                let (hybrid_tokens, hybrid) = run(true, true);
                assert_eq!(tokens, hybrid_tokens);
                for (a, b) in gpu.chunks_exact(256).zip(hybrid.chunks_exact(256)) {
                    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y)
                        .map(|(&x, &y)| f64::from(x) * f64::from(y)).sum::<f64>();
                    assert!(dot(a, b) / (dot(a, a) * dot(b, b)).sqrt() > 0.99999);
                }
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn gpu_mistral5_cpu_mxfp4_ragged_parity() {
        let ctx = CudaContext::new(0).unwrap();
        for flash in [false, true] {
            let dir = temp_dir("cpu_mxfp4");
            let (ckpt, pack) = ragged_mxfp4_fixture(&dir, flash);
            let opts = LoadOptions {
                vram_gib: Some(0.0001),
                ram_gib: 0.125,
                max_ctx: 64,
                max_chunk_rows: 16,
                prefill_batch: 16,
                ..LoadOptions::default()
            };
            for n in [1, 4] {
                let run = |flag: &str| {
                    let mut eng = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
                    assert!(eng.all_experts_in_vram_plus_ram);
                    // Inject the environment lookup locally. Changing the process environment
                    // while other CUDA tests and worker threads are live would be unsound.
                    eng.cpu_route = cpu_mxfp4::CpuRoute::new(&ctx, &eng.cfg, true, |k| {
                        (k == "M3TIS_CPU_MXFP4").then(|| flag.to_owned())
                    }).unwrap();
                    assert_eq!(eng.cpu_route.is_some(), flag == "1");
                    let before = eng.pool.stats;
                    eng.forward_decode_rows(&[1, 7, 13, 21][..n], n == 4).unwrap();
                    let mut logits = vec![0f32; n * eng.cfg.vocab_size];
                    unsafe {
                        eng.stream.dtoh_async(
                            logits.as_mut_ptr().cast(), eng.scratch.verify_logits.ptr(), logits.len() * 4,
                        ).unwrap();
                    }
                    eng.stream.synchronize().unwrap();
                    let stats = eng.pool.stats;
                    assert_eq!(stats.disk_misses, before.disk_misses);
                    assert_eq!(stats.ram_hits - before.ram_hits, stats.vram_misses - before.vram_misses);
                    assert_eq!(stats.cpu_hits > before.cpu_hits, flag == "1");
                    (logits, stats.ram_to_vram_bytes - before.ram_to_vram_bytes)
                };
                let (gpu, gpu_bytes) = run("0");
                let (hybrid, hybrid_bytes) = run("1");
                assert!(hybrid_bytes < gpu_bytes, "flash={flash} n={n}: {hybrid_bytes} >= {gpu_bytes}");
                let vocab = gpu.len() / n;
                let greedy = |row: &[f32]| {
                    row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
                };
                for (a, b) in gpu.chunks_exact(vocab).zip(hybrid.chunks_exact(vocab)) {
                    assert_eq!(greedy(a), greedy(b));
                    let dot = |x: &[f32], y: &[f32]| {
                        x.iter().zip(y).map(|(&u, &v)| u as f64 * v as f64).sum::<f64>()
                    };
                    let cos = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
                    assert!(cos > 0.99999, "flash={flash} n={n} cos={cos}");
                }
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn gpu_mistral5_exclusive_vram_plus_ram_zero_disk_and_exact_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");

        // Part A (S1 + S5): Zero-spare-RAM staged exclusive decode on 32 experts/layer (64 total,
        // 16 VRAM + 48 RAM = 64 exact -> 0 spare RAM slots -> every RAM miss MUST take staged decode!).
        // Exercises Astra's exact divergence reproducer prompt `[1,7,13,21,5,19,3,13]`.
        {
            let dir = temp_dir("excl_zero_spare");
            let (ckpt, pack) = write_synthetic_mistral5_with_experts(&dir, false, 32, 2);
            let wcache = dir.join("wcache");
            let cat = PackCatalog::open(&pack).unwrap();
            let stride: usize = cat.max_strides.iter().sum();
            // `V4Mxfp4` deducts `PF_STAGE_SLOTS` (16) streaming bounce slots from `ram_gib`.
            let ram_48_gib = ((48 + 16) * stride + 4096) as f64 / (1024.0 * 1024.0 * 1024.0);

            let base_opts = LoadOptions {
                vram_gib: Some(0.25),
                ram_gib: 0.25,
                max_ctx: 64,
                max_chunk_rows: 16,
                prefill_batch: 16,
                weight_cache_dir: Some(wcache.clone()),
                ..LoadOptions::default()
            };
            let prompt = vec![1, 7, 13, 21, 5, 19, 3, 13];
            let req_serial = GenerateRequest {
                prompt_tokens: &prompt,
                max_tokens: 16,
                max_drafts: 0,
                conf_threshold: 0.0,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 42,
                fwd_opts: ForwardOpts::default(),
                vision_spans: &[],
            };
            let req_mtp = GenerateRequest {
                max_drafts: 3,
                ..req_serial
            };

            let mut eng_ref = Mistral5Engine::load(&ctx, &ckpt, &pack, &base_opts).unwrap();
            assert!(!eng_ref.all_experts_in_vram_plus_ram);
            let out_ref = eng_ref.generate_stream(&req_serial, &mut |_| true).unwrap();

            let excl_opts = LoadOptions {
                vram_gib: Some(0.0001),
                ram_gib: ram_48_gib,
                max_ctx: 64,
                max_chunk_rows: 16,
                prefill_batch: 16,
                weight_cache_dir: Some(wcache),
                ..LoadOptions::default()
            };
            let mut eng_excl = Mistral5Engine::load(&ctx, &ckpt, &pack, &excl_opts).unwrap();
            assert!(eng_excl.all_experts_in_vram_plus_ram);
            assert_eq!(eng_excl.load_summary().vram_slots, 16);
            assert_eq!(eng_excl.load_summary().ram_slots, 48);
            let pre_disk = eng_excl.pool.stats.disk_misses;
            let pre_ram = eng_excl.pool.stats.ram_hits;

            let out_excl_serial = eng_excl.generate_stream(&req_serial, &mut |_| true).unwrap();
            let out_excl_mtp = eng_excl.generate_stream(&req_mtp, &mut |_| true).unwrap();

            assert!(
                eng_excl.exclusive_staged_dispatches > 0,
                "zero-spare exclusive decode must execute staged RAM decode dispatches"
            );
            assert_eq!(eng_excl.pool.stats.disk_misses, pre_disk, "0 disk misses required");
            assert!(eng_excl.pool.stats.ram_hits > pre_ram, "expected Tier-2 RAM hits");
            assert_eq!(
                out_excl_serial.generated_tokens, out_ref.generated_tokens,
                "zero-spare staged exclusive serial decode must match all-VRAM bit-for-bit"
            );
            assert_eq!(
                out_excl_mtp.generated_tokens, out_ref.generated_tokens,
                "zero-spare staged exclusive depth=3 MTP must match all-VRAM bit-for-bit"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        // Part B (REAP-25% + spare RAM promotions + 16-token cached prefix extended by 1 token):
        {
            let dir = temp_dir("excl_reap_prefix");
            let (ckpt, pack) = write_synthetic_mistral5_with_experts(&dir, false, 16, 2);
            let wcache = dir.join("wcache");

            let mut mask = vec![true; 32];
            for k in 12..16 {
                mask[k] = false;
            }
            let pruned_pack = dir.join("experts_reap25.m3tis");
            PackCatalog::write_pruned_copy(&pack, &pruned_pack, &mask, None).unwrap();

            let base_opts = LoadOptions {
                vram_gib: Some(0.25),
                ram_gib: 0.25,
                max_ctx: 64,
                max_chunk_rows: 16,
                prefill_batch: 16,
                prefix_cache_slots: 4,
                weight_cache_dir: Some(wcache.clone()),
                ..LoadOptions::default()
            };
            let prompt16 = vec![1, 7, 13, 21, 5, 19, 3, 11, 2, 9, 15, 4, 17, 8, 12, 6];
            let mut prompt17 = prompt16.clone();
            prompt17.push(14);
            let req16 = GenerateRequest {
                prompt_tokens: &prompt16,
                max_tokens: 12,
                max_drafts: 0,
                conf_threshold: 0.0,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 42,
                fwd_opts: ForwardOpts::default(),
                vision_spans: &[],
            };
            let req17 = GenerateRequest {
                prompt_tokens: &prompt17,
                max_drafts: 3,
                ..req16
            };

            let mut eng_ref = Mistral5Engine::load(&ctx, &ckpt, &pruned_pack, &base_opts).unwrap();
            let out_ref16 = eng_ref.generate_stream(&req16, &mut |_| true).unwrap();
            let out_ref17 = eng_ref.generate_stream(&req17, &mut |_| true).unwrap();

            let excl_opts = LoadOptions {
                vram_gib: Some(0.0001),
                ram_gib: 0.25,
                max_ctx: 64,
                max_chunk_rows: 16,
                prefill_batch: 16,
                prefix_cache_slots: 4,
                weight_cache_dir: Some(wcache),
                ..LoadOptions::default()
            };
            let mut eng_excl = Mistral5Engine::load(&ctx, &ckpt, &pruned_pack, &excl_opts).unwrap();
            assert!(eng_excl.all_experts_in_vram_plus_ram);
            let pre_disk = eng_excl.pool.stats.disk_misses;
            let pre_ram = eng_excl.pool.stats.ram_hits;

            let out_e16 = eng_excl.generate_stream(&req16, &mut |_| true).unwrap();
            let out_e17 = eng_excl.generate_stream(&req17, &mut |_| true).unwrap();

            assert!(
                out_e17.prefix_cached_tokens >= 16,
                "expected 16-token prefix cache hit on 1-token suffix, got {}",
                out_e17.prefix_cached_tokens
            );
            assert_eq!(eng_excl.pool.stats.disk_misses, pre_disk, "0 disk misses required");
            assert!(eng_excl.pool.stats.ram_hits > pre_ram, "expected Tier-2 RAM hits");
            assert!(eng_excl.all_experts_in_vram_plus_ram);
            assert_eq!(out_e16.generated_tokens, out_ref16.generated_tokens);
            assert_eq!(out_e17.generated_tokens, out_ref17.generated_tokens);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // Part C (S1/S2 overflow regression): active expert union across depth-3 MTP verify rows
        // exceeds `vram_slots` (`topk=16`, `16` VRAM + `48` RAM = `64` exact, prompt `[1,7,13,21,5,19,3,20]`).
        // Must stay on the exact FP32 zero-sync staged path (no fallback to BF16 prefill kernels).
        {
            let dir = temp_dir("excl_vram_overflow");
            let (ckpt, pack) = write_synthetic_mistral5_with_experts(&dir, false, 32, 16);
            let wcache = dir.join("wcache");
            let cat = PackCatalog::open(&pack).unwrap();
            let stride: usize = cat.max_strides.iter().sum();
            let ram_48_gib = ((48 + 16) * stride + 4096) as f64 / (1024.0 * 1024.0 * 1024.0);

            let base_opts = LoadOptions {
                vram_gib: Some(0.25),
                ram_gib: 0.25,
                max_ctx: 64,
                max_chunk_rows: 16,
                prefill_batch: 16,
                weight_cache_dir: Some(wcache.clone()),
                ..LoadOptions::default()
            };
            let prompt = vec![1, 7, 13, 21, 5, 19, 3, 20];
            let req_serial = GenerateRequest {
                prompt_tokens: &prompt,
                max_tokens: 16,
                max_drafts: 0,
                conf_threshold: 0.0,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 42,
                fwd_opts: ForwardOpts::default(),
                vision_spans: &[],
            };
            let req_mtp = GenerateRequest {
                max_drafts: 3,
                ..req_serial
            };

            let mut eng_ref = Mistral5Engine::load(&ctx, &ckpt, &pack, &base_opts).unwrap();
            let out_ref = eng_ref.generate_stream(&req_serial, &mut |_| true).unwrap();

            let excl_opts = LoadOptions {
                vram_gib: Some(0.0001),
                ram_gib: ram_48_gib,
                max_ctx: 64,
                max_chunk_rows: 16,
                prefill_batch: 16,
                weight_cache_dir: Some(wcache),
                ..LoadOptions::default()
            };
            let mut eng_excl = Mistral5Engine::load(&ctx, &ckpt, &pack, &excl_opts).unwrap();
            assert!(eng_excl.all_experts_in_vram_plus_ram);
            assert_eq!(eng_excl.load_summary().vram_slots, 16);
            assert_eq!(eng_excl.load_summary().ram_slots, 48);
            let pre_disk = eng_excl.pool.stats.disk_misses;
            let pre_ram = eng_excl.pool.stats.ram_hits;

            let out_excl_serial = eng_excl.generate_stream(&req_serial, &mut |_| true).unwrap();
            let out_excl_mtp = eng_excl.generate_stream(&req_mtp, &mut |_| true).unwrap();

            assert!(
                eng_excl.exclusive_overflow_dispatches > 0,
                "active union > vram_slots must execute exact staged overflow path"
            );
            assert_eq!(eng_excl.pool.stats.disk_misses, pre_disk, "0 disk misses required");
            assert!(eng_excl.pool.stats.ram_hits > pre_ram, "expected Tier-2 RAM hits");
            assert_eq!(
                out_excl_serial.generated_tokens, out_ref.generated_tokens,
                "overflowing exclusive serial decode must match all-VRAM bit-for-bit"
            );
            assert_eq!(
                out_excl_mtp.generated_tokens, out_ref.generated_tokens,
                "overflowing exclusive depth=3 MTP must match all-VRAM bit-for-bit"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn gpu_mistral5_reap_macro_batch_parity() -> Result<()> {
        use m3tis_format::reap::ReapTrace;

        let ctx = CudaContext::new(0)?;
        let inputs: Vec<Vec<i32>> = [19, 7, 37, 11, 29]
            .into_iter()
            .enumerate()
            .map(|(e, n)| (0..n).map(|t| ((e * 47 + t * 31) % 240 + 1) as i32).collect())
            .collect();
        let episodes: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        for flash in [false, true] {
            let dir = temp_dir("reap_macro");
            let (ckpt, pack) = write_mistral5_reap_fixture(&dir, flash);
            let opts = LoadOptions {
                vram_gib: Some(0.0001),
                ram_gib: 0.0,
                max_ctx: 40,
                max_chunk_rows: 8,
                prefill_batch: 32,
                disable_drafter: true,
                ..LoadOptions::default()
            };
            let mut eng = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts)?;
            assert_eq!(eng.cfg.mtp.as_ref().unwrap().shortcut_moe, !flash);
            assert_eq!(eng.cfg.expert_latent_dim, if flash { 1024 } else { 768 });
            assert!(eng.cfg.num_gdp_layers >= 2 && eng.cfg.dsa_topk < 7);
            let layers = eng.cfg.num_moe_layers;
            assert_eq!(layers, 3);
            for bad in [&[][..], &[1; 41][..]] {
                assert!(eng.calibrate_reap_episodes(&[episodes[0], bad], None, &mut |_, _, _| {
                    panic!("must validate all episodes before processing")
                }).is_err());
            }
            let calibrate = |eng: &mut Mistral5Engine, name: &str, cap| -> Result<_> {
                let traces = dir.join(name);
                eng.set_reap_calibration(true)?;
                eng.set_reap_trace_dir(Some(&traces))?;
                let mut batches = Vec::new();
                eng.layer_major_batches = 0;
                eng.calibrate_reap_episodes(&episodes, cap, &mut |n, rows, _| {
                    batches.push((n, rows));
                })?;
                eng.set_reap_trace_dir(None)?;
                let profile = eng.take_reap_profile().unwrap();
                assert_eq!(profile.total_tokens, 103);
                let mut files = Vec::new();
                for layer in 0..layers {
                    let bytes = std::fs::read(traces.join(format!("layer_{layer:02}.bin")))?;
                    let t = ReapTrace::read(&bytes, layer)?;
                    assert_eq!(t.latent_in.len(), 103 * eng.cfg.expert_latent_dim);
                    assert_eq!(t.tags.len(), 103 * 2);
                    assert_eq!(t.weights.len(), 103 * 2);
                    files.push(bytes);
                }
                Ok((profile, files, batches))
            };
            let before = eng.pool.stats.disk_bytes;
            let (serial, expected, calls) = calibrate(&mut eng, "serial", Some(0))?;
            let serial_bytes = eng.pool.stats.disk_bytes - before;
            assert_eq!(calls, [(1, 19), (1, 7), (1, 37), (1, 11), (1, 29)]);
            let before = eng.pool.stats.disk_bytes;
            let (batched, files, calls) = calibrate(&mut eng, "batched", Some(63))?;
            let batch_bytes = eng.pool.stats.disk_bytes - before;
            eprintln!("Flash={flash} serial={serial_bytes} batched={batch_bytes} disk bytes");
            assert!(batch_bytes > 0 && batch_bytes < serial_bytes);
            assert_eq!(calls, [(3, 63), (2, 40)]);
            assert_eq!(eng.layer_major_batches, calls.len());
            assert!(eng.state.prefix_tokens.is_empty() && !eng.state.has_logits);
            assert_eq!(eng.state.pos, 0);
            for (layer, (a, b)) in expected.iter().zip(&files).enumerate() {
                assert!(a == b, "Flash={flash} layer {layer} trace bytes differ");
            }
            for (i, (a, b)) in serial.stats.iter().zip(&batched.stats).enumerate() {
                assert_eq!(a, b, "Flash={flash} expert {i}");
            }
            assert_eq!(serial, batched);
            std::fs::remove_dir_all(dir)?;
        }
        Ok(())
    }

    #[test]
    fn gpu_mistral5_layer_major_prefill_matches_chunked_nano_flash_and_reap() {
        let ctx = CudaContext::new(0).expect("RTX 3090");

        for flash_mode in [false, true] {
            let tag = if flash_mode { "lm_flash" } else { "lm_nano" };
            let dir = temp_dir(tag);
            let (ckpt, pack) = write_synthetic_mistral5_with_experts(&dir, flash_mode, 32, 2);
            let wcache = dir.join("wcache");

            // 44-token prompt (> dsa_topk=4, spans >5 tiles of max_chunk_rows=8 and exercises
            // wave route-cap splitting + single-expert overflow_mid reallocation).
            let prompt: Vec<i32> = (0..44).map(|i| ((i * 37 + 13) % 240 + 1) as i32).collect();
            let req_prefill = GenerateRequest {
                prompt_tokens: &prompt,
                max_tokens: 0,
                max_drafts: 0,
                conf_threshold: 0.0,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 19,
                fwd_opts: ForwardOpts::default(),
                vision_spans: &[],
            };
            let req_serial = GenerateRequest {
                max_tokens: 12,
                ..req_prefill
            };
            let req_mtp = GenerateRequest {
                max_drafts: 3,
                ..req_serial
            };

            let chunked_opts = LoadOptions {
                vram_gib: Some(0.0001),
                ram_gib: 0.0001,
                max_ctx: 128,
                max_chunk_rows: 8,
                prefill_batch: 8,
                weight_cache_dir: Some(wcache.clone()),
                ..LoadOptions::default()
            };
            let mut eng_chunk = Mistral5Engine::load(&ctx, &ckpt, &pack, &chunked_opts).unwrap();
            let pre_bytes_chunk = eng_chunk.pool.stats.disk_bytes;
            let _ = eng_chunk.generate_stream(&req_prefill, &mut |_| true).unwrap();
            let read_chunk = eng_chunk.pool.stats.disk_bytes - pre_bytes_chunk;
            let state_chunk = dump_state_bytes(&eng_chunk);
            let out_chunk = eng_chunk.generate_stream(&req_serial, &mut |_| true).unwrap();

            // S1 + S2 + S3: test both aligned (`32`) and unaligned (`20` -> rounded down to `16`)
            // layer-major batch sizes; assert 0-byte trunk+MTP state parity and 0 MTP expert reads.
            for want_batch in [32usize, 20usize] {
                let lm_opts = LoadOptions {
                    vram_gib: Some(0.0001),
                    ram_gib: 0.0001,
                    max_ctx: 128,
                    max_chunk_rows: 8,
                    prefill_batch: want_batch,
                    weight_cache_dir: Some(wcache.clone()),
                    ..LoadOptions::default()
                };
                let mut eng_lm = Mistral5Engine::load(&ctx, &ckpt, &pack, &lm_opts).unwrap();
                let pre_bytes_lm = eng_lm.pool.stats.disk_bytes;
                let _ = eng_lm.generate_stream(&req_prefill, &mut |_| true).unwrap();
                let read_lm = eng_lm.pool.stats.disk_bytes - pre_bytes_lm;
                let state_lm = dump_state_bytes(&eng_lm);

                // S3 + S8: final MTP FFN/MoE is skipped during non-calibrating prefill catch-up
                // (counts every MTP MoE invocation, including 1-row demand dispatches).
                assert_eq!(
                    eng_lm.mtp_moe_dispatches, 0,
                    "{tag} B={want_batch}: non-calibrating prefill must not invoke final MTP MoE"
                );
                assert!(
                    eng_lm.layer_major_batches >= 1,
                    "{tag} B={want_batch}: expected layer-major prefill, got {}",
                    eng_lm.layer_major_batches
                );
                assert!(
                    read_lm < read_chunk,
                    "{tag} B={want_batch}: layer-major prefill must read fewer disk bytes ({read_lm} vs {read_chunk})"
                );
                assert_eq!(
                    state_lm, state_chunk,
                    "{tag} B={want_batch}: trunk GDP/DSA + MTP KV/indexer/logits state must match chunked prefill byte-for-byte"
                );

                let out_lm_serial = eng_lm.generate_stream(&req_serial, &mut |_| true).unwrap();
                let out_lm_mtp = eng_lm.generate_stream(&req_mtp, &mut |_| true).unwrap();
                assert_eq!(
                    out_lm_serial.generated_tokens, out_chunk.generated_tokens,
                    "{tag} B={want_batch}: layer-major serial decode must match chunked prefill bit-for-bit"
                );
                assert_eq!(
                    out_lm_mtp.generated_tokens, out_chunk.generated_tokens,
                    "{tag} B={want_batch}: layer-major depth=3 MTP must match chunked prefill bit-for-bit"
                );
            }

            // S5: prompt shorter than `prefill_batch` with an unaligned tail (`15` tokens, `chunk=8`,
            // `prefill_batch=32`) must execute in ONE layer-major batch rather than falling back to chunked.
            {
                let short_prompt: Vec<i32> = prompt[..15].to_vec();
                let req_short = GenerateRequest {
                    prompt_tokens: &short_prompt,
                    ..req_prefill
                };
                let mut eng_short_chunk = Mistral5Engine::load(&ctx, &ckpt, &pack, &chunked_opts).unwrap();
                let pre_c = eng_short_chunk.pool.stats.disk_bytes;
                let _ = eng_short_chunk.generate_stream(&req_short, &mut |_| true).unwrap();
                let read_c = eng_short_chunk.pool.stats.disk_bytes - pre_c;
                let st_c = dump_state_bytes(&eng_short_chunk);

                let lm_short_opts = LoadOptions {
                    vram_gib: Some(0.0001),
                    ram_gib: 0.0001,
                    max_ctx: 128,
                    max_chunk_rows: 8,
                    prefill_batch: 32,
                    weight_cache_dir: Some(wcache.clone()),
                    ..LoadOptions::default()
                };
                let mut eng_short_lm = Mistral5Engine::load(&ctx, &ckpt, &pack, &lm_short_opts).unwrap();
                let pre_l = eng_short_lm.pool.stats.disk_bytes;
                let _ = eng_short_lm.generate_stream(&req_short, &mut |_| true).unwrap();
                let read_l = eng_short_lm.pool.stats.disk_bytes - pre_l;
                let st_l = dump_state_bytes(&eng_short_lm);

                assert_eq!(
                    eng_short_lm.layer_major_batches, 1,
                    "{tag}: 15-token prompt with chunk=8, B=32 must run in 1 layer-major batch"
                );
                assert_eq!(eng_short_lm.mtp_moe_dispatches, 0);
                assert!(
                    read_l < read_c,
                    "{tag}: single-batch unaligned prompt must read fewer bytes ({read_l} vs {read_c})"
                );
                assert_eq!(st_l, st_c, "{tag}: single-batch unaligned live state must match byte-for-byte");
            }

            // REAP calibration parity between chunk-major and layer-major prefill
            let lm_opts = LoadOptions {
                vram_gib: Some(0.0001),
                ram_gib: 0.0001,
                max_ctx: 128,
                max_chunk_rows: 8,
                prefill_batch: 32,
                weight_cache_dir: Some(wcache.clone()),
                ..LoadOptions::default()
            };
            let mut eng_lm = Mistral5Engine::load(&ctx, &ckpt, &pack, &lm_opts).unwrap();

            let chunk_dir = dir.join("trace_chunk");
            let lm_dir = dir.join("trace_lm");
            eng_chunk.set_reap_trace_dir(Some(&chunk_dir)).unwrap();
            eng_lm.set_reap_trace_dir(Some(&lm_dir)).unwrap();
            eng_chunk.set_reap_calibration(true).unwrap();
            let _ = eng_chunk.generate_stream(&req_prefill, &mut |_| true).unwrap();
            let prof_chunk = eng_chunk.take_reap_profile().unwrap();

            eng_lm.set_reap_calibration(true).unwrap();
            let _ = eng_lm.generate_stream(&req_prefill, &mut |_| true).unwrap();
            let prof_lm = eng_lm.take_reap_profile().unwrap();
            eng_chunk.set_reap_trace_dir(None).unwrap();
            eng_lm.set_reap_trace_dir(None).unwrap();
            let read_trace = |path: &Path| {
                let bytes = std::fs::read(path.join("layer_00.bin")).unwrap();
                m3tis_format::reap::ReapTrace::read(&bytes, 0).unwrap()
            };
            let trace = read_trace(&chunk_dir);
            assert_eq!(trace.tags.len(), prompt.len() * trace.topk);
            assert_eq!(trace, read_trace(&lm_dir));

            assert_eq!(prof_lm.total_tokens, prof_chunk.total_tokens);
            assert_eq!(prof_lm.stats.len(), prof_chunk.stats.len());
            for (k, (a, b)) in prof_lm.stats.iter().zip(prof_chunk.stats.iter()).enumerate() {
                assert_eq!(a.count, b.count, "{tag}: expert {k} count mismatch");
                let sa = a.score(m3tis_format::reap::ReapMetric::Reap);
                let sb = b.score(m3tis_format::reap::ReapMetric::Reap);
                let d_score = (sa - sb).abs();
                assert!(
                    d_score <= 1e-4,
                    "{tag}: expert {k} reap_score drift {d_score} ({sa} vs {sb})"
                );
                let d_max = (a.max_activation - b.max_activation).abs();
                assert!(
                    d_max <= 1e-4,
                    "{tag}: expert {k} max_activation drift {d_max} ({} vs {})",
                    a.max_activation,
                    b.max_activation
                );
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn gpu_mistral5_lookup_and_mtp_tau_preserve_exact_mtp_kv_and_indexer() {
        let ctx = CudaContext::new(0).expect("cuda ctx");

        let dump_mtp_and_trunk = |eng: &Mistral5Engine| -> (usize, Option<usize>, Vec<u8>) {
            let mut out = Vec::new();
            let mut push_prefix = |buf: &m3tis_cuda::DeviceBuf, len: usize| {
                if len == 0 {
                    return;
                }
                let mut tmp = vec![0u8; len];
                unsafe {
                    eng.stream
                        .dtoh_async(tmp.as_mut_ptr(), buf.ptr(), len)
                        .unwrap();
                }
                eng.stream.synchronize().unwrap();
                out.extend_from_slice(&tmp);
            };
            let max_ctx = eng.state.max_ctx;
            let trunk_pos = eng.state.pos;
            for d in &eng.state.dsa_layers {
                let kv_row = d.kv_cache.len() / max_ctx;
                let idx_row = d.idx_k_cache.len() / max_ctx;
                push_prefix(&d.kv_cache, trunk_pos * kv_row);
                push_prefix(&d.idx_k_cache, trunk_pos * idx_row);
            }
            let mtp_pos = eng.state.mtp.as_ref().map(|m| m.pos);
            if let Some(m) = &eng.state.mtp {
                let kv_row = m.dsa.kv_cache.len() / max_ctx;
                let idx_row = m.dsa.idx_k_cache.len() / max_ctx;
                push_prefix(&m.dsa.kv_cache, m.pos * kv_row);
                push_prefix(&m.dsa.idx_k_cache, m.pos * idx_row);
                push_prefix(&m.last_h, m.last_h.len());
            }
            (trunk_pos, mtp_pos, out)
        };

        for flash_mode in [false, true] {
            let tag = if flash_mode { "m5_s1_flash" } else { "m5_s1_nano" };
            let dir = temp_dir(tag);
            let (ckpt, pack) = write_synthetic_mistral5_with_experts(&dir, flash_mode, 32, 2);
            let opts = LoadOptions {
                vram_gib: Some(0.5),
                ram_gib: 0.5,
                max_ctx: 256,
                ..LoadOptions::default()
            };

            let mut probe = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            let prompt = lookup_prompt(&mut probe);
            drop(probe);

            let base_req = GenerateRequest {
                prompt_tokens: &prompt,
                max_tokens: 10,
                max_drafts: 0,
                conf_threshold: 0.0,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 7,
                fwd_opts: ForwardOpts::default(),
                vision_spans: &[],
            };

            // 1. Fresh serial reference (max_drafts = 0)
            let mut eng_serial = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            eng_serial.use_ngram_lookup = false;
            let out_serial = eng_serial.generate_stream(&base_req, &mut |_| true).unwrap();
            let state_serial = dump_mtp_and_trunk(&eng_serial);

            // 2. Fresh lookup + MTP engine (must trigger >= 1 lookup round AND match ALL MTP KV
            //    & indexer rows byte-for-byte with serial!)
            let mut eng_lookup = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            eng_lookup.use_ngram_lookup = true;
            let out_lookup = eng_lookup
                .generate_stream(
                    &GenerateRequest {
                        max_drafts: 3,
                        ..base_req
                    },
                    &mut |_| true,
                )
                .unwrap();
            assert!(
                eng_lookup.lookup_rounds >= 1,
                "{tag}: expected >= 1 lookup round to exercise S1 catch-up"
            );
            assert_eq!(out_lookup.generated_tokens, out_serial.generated_tokens);
            assert_eq!(out_lookup.decode_steps, out_serial.decode_steps);
            assert_eq!(out_lookup.decode_steps + 1, out_lookup.generated_tokens.len());
            assert_eq!(
                dump_mtp_and_trunk(&eng_lookup),
                state_serial,
                "{tag}: MTP KV/indexer rows after lookup round diverged from serial!"
            );

            // Compare the adaptive path with the same serial reference, including
            // the one-row MTP catch-up after rejected drafts trigger calibration.
            let mut eng_reflex = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            eng_reflex.use_ngram_lookup = false;
            let adaptive = eng_reflex
                .generate_stream(
                    &GenerateRequest {
                        max_drafts: 3,
                        fwd_opts: ForwardOpts {
                            adaptive_draft: true,
                            ..base_req.fwd_opts
                        },
                        ..base_req
                    },
                    &mut |_| true,
                )
                .unwrap();
            assert!(adaptive.spec_stats.rounds >= 2, "{tag}: no MTP warmup");
            if reflex_enabled(true) {
                assert!(
                    adaptive.spec_stats.rounds + adaptive.spec_stats.total_accepted + 1
                        < adaptive.decode_steps,
                    "{tag}: expected a serial step before the final token"
                );
            }
            assert_eq!(adaptive.generated_tokens, out_serial.generated_tokens);
            assert_eq!(dump_mtp_and_trunk(&eng_reflex), state_serial);

            // 3. Fresh MTP tau=0.99 engine (greedy + DICE T=0.7 invariance)
            let mut eng_tau = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            eng_tau.use_ngram_lookup = false;
            let out_tau = eng_tau
                .generate_stream(
                    &GenerateRequest {
                        max_drafts: 3,
                        fwd_opts: ForwardOpts {
                            mtp_tau: 0.99,
                            ..ForwardOpts::default()
                        },
                        ..base_req
                    },
                    &mut |_| true,
                )
                .unwrap();
            assert_eq!(out_tau.generated_tokens, out_serial.generated_tokens);
            assert_eq!(dump_mtp_and_trunk(&eng_tau), state_serial);

            // DICE T=0.7 output invariance across tau=0.0 vs tau=0.99
            let dice_req = GenerateRequest {
                max_drafts: 3,
                temperature: 0.7,
                top_p: 0.95,
                min_p: 0.05,
                seed: 123,
                ..base_req
            };
            let mut eng_d0 = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            eng_d0.use_ngram_lookup = false;
            let out_d0 = eng_d0.generate_stream(&dice_req, &mut |_| true).unwrap();
            let mut eng_d1 = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
            eng_d1.use_ngram_lookup = false;
            let out_d1 = eng_d1
                .generate_stream(
                    &GenerateRequest {
                        fwd_opts: ForwardOpts {
                            mtp_tau: 0.99,
                            ..ForwardOpts::default()
                        },
                        ..dice_req
                    },
                    &mut |_| true,
                )
                .unwrap();
            assert_eq!(
                out_d1.generated_tokens, out_d0.generated_tokens,
                "{tag}: DICE output must be identical across mtp_tau=0.0 and 0.99"
            );

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// The three `M3TIS_M5_*` switches.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Switches {
        early_router: bool,
        skip_commit_moe: bool,
        fast_kernels: bool,
    }

    const ALL_OFF: Switches =
        Switches { early_router: false, skip_commit_moe: false, fast_kernels: false };
    const ALL_ON: Switches =
        Switches { early_router: true, skip_commit_moe: true, fast_kernels: true };
    const SWITCH_TOPK: usize = 10;

    /// Real routing geometry (512 experts, top-10), a 512-wide latent so the paired-load loop runs,
    /// ragged widths, and one expert in eleven REAP-pruned.
    fn switch_fixture(tag: &str, flash: bool) -> (PathBuf, PathBuf, PathBuf) {
        let dir = temp_dir(tag);
        let (ckpt, pack) =
            write_mistral5_fixture_with_widths(&dir, flash, 512, SWITCH_TOPK, 512, |k| {
                [224, 160, 64, 32][k % 4]
            });
        let live: Vec<_> = (0..1024).map(|k| k % 11 != 5).collect();
        let ranks: Vec<_> = (0..1024).map(|k| k * 73 % 1024).collect();
        let pruned = dir.join("pruned.m3tis");
        PackCatalog::write_pruned_copy(&pack, &pruned, &live, Some(&ranks)).unwrap();
        std::fs::remove_file(pack).unwrap();
        (dir, ckpt, pruned)
    }

    /// `vram_mib` of 16 leaves most of the fixture's experts in RAM, or on disk when `ram_mib` is 0.
    fn switch_opts(vram_mib: f64, ram_mib: f64) -> LoadOptions {
        LoadOptions {
            vram_gib: Some(vram_mib / 1024.),
            ram_gib: ram_mib / 1024.,
            max_ctx: 256,
            max_chunk_rows: 8,
            prefill_batch: 16,
            prefix_cache_slots: 0,
            ..LoadOptions::default()
        }
    }

    fn load_switched(
        ctx: &Arc<CudaContext>, ckpt: &Path, pack: &Path, opts: &LoadOptions,
        sw: Switches, packed: bool, cpu: bool,
    ) -> Mistral5Engine {
        let flag = |on: bool| Some(u8::from(on).to_string());
        let eng = Mistral5Engine::load_with_settings(ctx, ckpt, pack, opts, 0, |k| match k {
            "M3TIS_M5_EARLY_ROUTER" => flag(sw.early_router),
            "M3TIS_M5_SKIP_COMMIT_MOE" => flag(sw.skip_commit_moe),
            "M3TIS_M5_FAST_KERNELS" => flag(sw.fast_kernels),
            "M3TIS_PACKED_VRAM" => flag(packed),
            "M3TIS_CPU_MXFP4" => flag(cpu),
            "M3TIS_CPU_MXFP4_MAX_ROWS" => Some("4".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!((eng.early_router, eng.skip_commit_moe, eng.ops.fast_kernels),
            (sw.early_router, sw.skip_commit_moe, sw.fast_kernels));
        assert_eq!(eng.pool.vram_is_packed(), packed);
        assert_eq!(eng.cpu_route.is_some(), cpu);
        eng
    }

    fn verify_logit_bits(eng: &Mistral5Engine, rows: usize) -> Vec<u32> {
        let mut bits = vec![0u32; rows * eng.cfg.vocab_size];
        unsafe {
            eng.stream
                .dtoh_async(bits.as_mut_ptr().cast(), eng.scratch.verify_logits.ptr(), bits.len() * 4)
                .unwrap();
        }
        eng.stream.synchronize().unwrap();
        assert!(bits.iter().all(|&b| f32::from_bits(b).is_finite()) && bits.iter().any(|&b| b != 0));
        bits
    }

    fn switch_request(prompt: &[i32]) -> GenerateRequest<'_> {
        GenerateRequest {
            prompt_tokens: prompt, vision_spans: &[], max_tokens: 40, temperature: 0., top_p: 1.,
            min_p: 0., seed: 7, max_drafts: 3, conf_threshold: 0.,
            fwd_opts: ForwardOpts { spec_prefetch_p: 0, ..Default::default() },
        }
    }

    /// One generation: tokens, `[rounds, drafted, accepted, partial MTP rounds, lookup rounds]`,
    /// and the final engine state.
    #[derive(PartialEq)]
    struct Generation {
        tokens: Vec<i32>,
        rounds: [usize; 5],
        state: (usize, Option<usize>, Vec<u8>),
    }

    fn generate_observed(
        eng: &mut Mistral5Engine, req: &GenerateRequest<'_>, lookup: bool,
    ) -> (Generation, usize) {
        eng.use_ngram_lookup = lookup;
        let before = (eng.partial_mtp_rounds, eng.lookup_rounds, eng.mtp_moe_dispatches);
        let out = eng.generate_stream(req, &mut |_| true).unwrap();
        let s = &out.spec_stats;
        let rounds = [s.rounds, s.total_drafted, s.total_accepted,
            eng.partial_mtp_rounds - before.0, eng.lookup_rounds - before.1];
        (Generation { tokens: out.generated_tokens, rounds, state: dump_state_bytes(eng) },
            eng.mtp_moe_dispatches - before.2)
    }

    #[test]
    fn gpu_mistral5_speed_switches_change_no_bits() {
        let ctx = CudaContext::new(0).unwrap();
        for flash in [false, true] {
            let (dir, ckpt, pack) = switch_fixture("switches", flash);
            let mut probe = load_switched(
                &ctx, &ckpt, &pack, &switch_opts(256., 128.), ALL_ON, true, false);
            let prompt = lookup_prompt(&mut probe);
            drop(probe);

            // Exclusive VRAM+RAM (staged waves), everything in VRAM, and NVMe demand.
            let one = |early_router, skip_commit_moe, fast_kernels| {
                Switches { early_router, skip_commit_moe, fast_kernels }
            };
            let alone = [one(true, false, false), one(false, true, false), one(false, false, true)];
            let cases = [
                ("vram+ram", 16., 128., true, &[ALL_ON, alone[0], alone[1], alone[2]][..]),
                ("vram+ram", 16., 128., false, &[ALL_ON][..]),
                ("vram", 256., 128., true, &[ALL_ON][..]),
                // Packed VRAM needs every unpinned expert in RAM.
                ("nvme", 16., 0., false, &[ALL_ON][..]),
            ];
            for (tier, vram_mib, ram_mib, packed, variants) in cases {
                let mut opts = switch_opts(vram_mib, ram_mib);
                if tier == "nvme" {
                    opts.prefill_batch = opts.max_chunk_rows; // the chunk-major prefill path
                }
                let run = |sw: Switches| {
                    let tag = format!("flash={flash} {tier} packed={packed} {sw:?}");
                    let mut eng = load_switched(&ctx, &ckpt, &pack, &opts, sw, packed, false);
                    assert_eq!(eng.all_experts_in_vram_plus_ram, tier == "vram+ram", "{tag}");

                    eng.forward_prefill(&prompt, &[]).unwrap();
                    assert_eq!(eng.layer_major_batches > 0, tier != "nvme", "{tag}");
                    let mut states = vec![dump_state_bytes(&eng)];
                    let mut logits = Vec::new();
                    // Capture, then replay, each row count.
                    for tokens in [&[7][..], &[9], &[1, 7, 13, 21], &[5, 19, 3, 20], &[4, 8], &[2, 6, 11]] {
                        eng.forward_decode_rows(tokens, tokens.len() > 1).unwrap();
                        logits.extend(verify_logit_bits(&eng, tokens.len()));
                        eng.state.pos += tokens.len();
                    }
                    states.push(dump_state_bytes(&eng));

                    let greedy = switch_request(&prompt);
                    // DICE shares its noise between draft and target, so even this fixture's random
                    // MTP head gets real accepts, including partial ones.
                    let dice = GenerateRequest { temperature: 0.1, seed: 8, ..greedy };
                    let adaptive = GenerateRequest {
                        fwd_opts: ForwardOpts { adaptive_draft: true, ..greedy.fwd_opts }, ..greedy
                    };
                    let (gens, ffn_runs): (Vec<_>, Vec<_>) = [
                        (GenerateRequest { max_drafts: 0, ..greedy }, false),
                        (greedy, false),
                        (greedy, true),
                        (dice, false),
                        (adaptive, false),
                    ]
                    .iter()
                    .map(|(req, lookup)| generate_observed(&mut eng, req, *lookup))
                    .unzip();
                    if tier == "vram+ram" {
                        assert!(eng.exclusive_staged_dispatches > 0, "{tag}");
                    }
                    (logits, states, gens, ffn_runs, eng.pool.stats)
                };

                let (logits, states, gens, ffn_runs, stats) = run(ALL_OFF);
                let [serial, mtp, lookup, dice, _] = &gens[..] else { unreachable!() };
                assert_eq!(serial.tokens, mtp.tokens);
                assert_eq!(serial.tokens, lookup.tokens);
                assert!(serial.state == mtp.state && serial.state == lookup.state);
                assert!(mtp.rounds[0] >= 2, "MTP rounds {:?}", mtp.rounds);
                assert!(lookup.rounds[4] >= 1, "lookup rounds {:?}", lookup.rounds);
                assert!(dice.rounds[0] >= 2 && dice.rounds[3] >= 1, "DICE rounds {:?}", dice.rounds);
                for &sw in variants {
                    let tag = format!("flash={flash} {tier} packed={packed} {sw:?}");
                    let got = run(sw);
                    assert!(got.0 == logits, "{tag}: logits differ");
                    assert!(got.1 == states, "{tag}: prefill or decode state differs");
                    for (i, (a, b)) in got.2.iter().zip(&gens).enumerate() {
                        assert_eq!(a.tokens, b.tokens, "{tag}: generation {i}");
                        assert_eq!(a.rounds, b.rounds, "{tag}: generation {i}");
                        assert!(a.state == b.state, "{tag}: generation {i} state differs");
                    }
                    if sw.skip_commit_moe {
                        assert_eq!(got.3[0], 0, "{tag}: a serial step ran the MTP FFN");
                        assert!(got.3.iter().zip(&ffn_runs).all(|(a, b)| a <= b) && got.3[3] < ffn_runs[3],
                            "{tag}: {:?} vs {ffn_runs:?}", got.3);
                    } else {
                        assert_eq!(got.3, ffn_runs, "{tag}");
                        // Same experts touched in the same order, so the same residency.
                        assert_eq!(format!("{:?}", got.4), format!("{stats:?}"), "{tag}");
                    }
                    eprintln!(
                        "{tag}: 0 bit differences in {} logits and {} state bytes; [rounds, drafted, accepted, partial, lookup] mtp={:?} lookup={:?} dice={:?}; MTP FFN runs {ffn_runs:?} -> {:?}",
                        logits.len(),
                        states.iter().chain(gens.iter().map(|g| &g.state)).map(|s| s.2.len()).sum::<usize>(),
                        mtp.rounds, lookup.rounds, dice.rounds, got.3,
                    );
                }
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// Captured graphs must follow the switches, and a dispatch that fails between RAM waves must
    /// leave the engine usable.
    #[test]
    fn gpu_mistral5_speed_switches_flip_live_and_survive_a_failed_wave() {
        let ctx = CudaContext::new(0).unwrap();
        for flash in [false, true] {
            let (dir, ckpt, pack) = switch_fixture("switch_flip", flash);
            let opts = switch_opts(16., 128.);
            let prompt: Vec<i32> = (0..20).map(|i| (i * 37 + 13) % 240 + 1).collect();
            let load = |sw, cpu| load_switched(&ctx, &ckpt, &pack, &opts, sw, true, cpu);

            let steps = |eng: &mut Mistral5Engine, flip: bool| {
                eng.forward_prefill(&prompt, &[]).unwrap();
                let mut logits = Vec::new();
                // Two passes per setting: the first captures its graphs, the second replays them.
                for i in 0..16 {
                    if flip {
                        eng.early_router = i / 2 % 2 == 1;
                        eng.ops.fast_kernels = i / 4 % 2 == 1;
                    }
                    for tokens in [&[i + 1][..], &[i + 3, 7, 13, 21]] {
                        eng.forward_decode_rows(tokens, tokens.len() > 1).unwrap();
                        logits.extend(verify_logit_bits(eng, tokens.len()));
                        eng.state.pos += tokens.len();
                    }
                }
                (logits, dump_state_bytes(eng))
            };
            let want = steps(&mut load(ALL_OFF, false), false);
            assert!(steps(&mut load(ALL_OFF, false), true) == want, "flash={flash}: live flip");

            // Hot sampling keeps the tokens, and so the experts, varied enough to fill several waves.
            let req = GenerateRequest { temperature: 3., seed: 8, ..switch_request(&prompt) };
            let all_off = generate_observed(&mut load(ALL_OFF, false), &req, false).0;
            for sw in [ALL_OFF, ALL_ON] {
                for (cpu, waves) in [(false, 3), (true, 2)] {
                    let want = generate_observed(&mut load(sw, cpu), &req, false).0;
                    assert!(cpu || want == all_off, "flash={flash} {sw:?}: wrapped stage ring");
                    // The early path stages waves 0 and 1 up front and wave 2 in the loop.
                    for wave in 0..waves {
                        let mut eng = load(sw, cpu);
                        let disk = eng.pool.stats.disk_misses;
                        eng.fail_ram_wave = Some(wave);
                        let err = eng.generate_stream(&req, &mut |_| true).unwrap_err().to_string();
                        assert_eq!(err, format!("injected failure at RAM wave {wave}"));
                        assert!(eng.pool.vram_cache.current_keys().is_empty());
                        assert!(eng.all_experts_in_vram_plus_ram && eng.pool.all_experts_resident());
                        let got = generate_observed(&mut eng, &req, false).0;
                        assert_eq!(got.tokens, want.tokens, "flash={flash} {sw:?} cpu={cpu}");
                        // The CPU and GPU kernels round differently, and which expert runs where
                        // depends on what the failed call promoted.
                        assert!(cpu || got == want, "flash={flash} {sw:?}: state after recovery");
                        assert_eq!(eng.pool.stats.disk_misses, disk);
                    }
                    eprintln!("flash={flash} cpu={cpu} {sw:?}: recovered from a failure at each of RAM waves 0..{waves}");
                }
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn gpu_mistral5_speed_switches_with_cpu_experts() {
        let ctx = CudaContext::new(0).unwrap();
        for flash in [false, true] {
            let (dir, ckpt, pack) = switch_fixture("switch_cpu", flash);
            let opts = switch_opts(16., 128.);
            let prompt: Vec<i32> = (0..20).map(|i| (i * 37 + 13) % 240 + 1).collect();
            let run = |sw: Switches, cpu: bool| {
                let mut eng = load_switched(&ctx, &ckpt, &pack, &opts, sw, true, cpu);
                assert!(eng.all_experts_in_vram_plus_ram);
                let before = eng.pool.stats;
                let greedy = switch_request(&prompt);
                let gens = [GenerateRequest { max_drafts: 0, ..greedy }, greedy]
                    .map(|req| generate_observed(&mut eng, &req, false).0);
                let stats = eng.pool.stats;
                assert_eq!(stats.disk_misses, before.disk_misses);
                assert_eq!(stats.cpu_hits > before.cpu_hits, cpu);
                eprintln!("flash={flash} cpu={cpu} {sw:?}: cpu_hits={} disk_misses={} rounds={:?}",
                    stats.cpu_hits - before.cpu_hits, stats.disk_misses - before.disk_misses, gens[1].rounds);
                (gens, stats)
            };
            let (gpu, _) = run(ALL_OFF, false);
            let (off, off_stats) = run(ALL_OFF, true);
            let (on, _) = run(ALL_ON, true);
            for (i, g) in gpu.iter().enumerate() {
                assert_eq!(off[i].tokens, g.tokens, "flash={flash}");
                assert_eq!(on[i].tokens, g.tokens, "flash={flash}");
            }
            // Commit skipping changes which experts look hot, and so which ones the CPU gets. The
            // other two switches leave the split alone, so even hybrid output keeps its bits.
            let (same_split, stats) = run(Switches { skip_commit_moe: false, ..ALL_ON }, true);
            assert!(same_split == off, "flash={flash}: hybrid bits");
            assert_eq!(format!("{stats:?}"), format!("{off_stats:?}"));
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn gpu_mistral5_speed_switches_keep_reap_profile_and_traces() {
        let ctx = CudaContext::new(0).unwrap();
        for flash in [false, true] {
            let (dir, ckpt, pack) = switch_fixture("switch_reap", flash);
            let prompt: Vec<i32> = (0..20).map(|i| (i * 37 + 13) % 240 + 1).collect();
            for calibrate in [false, true] {
                let run = |sw: Switches| {
                    let mut eng = load_switched(
                        &ctx, &ckpt, &pack, &switch_opts(16., 128.), sw, true, false);
                    let traces = dir.join(format!("trace-{calibrate}-{}", sw.early_router));
                    eng.set_reap_trace_dir(Some(&traces)).unwrap();
                    eng.set_reap_calibration(calibrate).unwrap();
                    let (gen_, ffn_runs) = generate_observed(&mut eng, &switch_request(&prompt), false);
                    eng.set_reap_trace_dir(None).unwrap();
                    let mut files: Vec<_> = std::fs::read_dir(&traces).unwrap()
                        .map(|f| f.unwrap().path())
                        .map(|p| (p.file_name().unwrap().to_owned(), std::fs::read(&p).unwrap()))
                        .collect();
                    files.sort();
                    assert!(!files.is_empty() && files.iter().all(|(_, bytes)| !bytes.is_empty()));
                    (gen_, ffn_runs, eng.take_reap_profile(), files)
                };
                let (off, on) = (run(ALL_OFF), run(ALL_ON));
                let tag = format!("flash={flash} calibrate={calibrate}");
                assert!(on.0 == off.0 && on.1 == off.1, "{tag}: generation differs");
                assert!(on.3 == off.3, "{tag}: trace files differ");
                if calibrate {
                    let (a, b) = (on.2.unwrap(), off.2.unwrap());
                    assert!(a.total_tokens > 0 && b.stats.iter().any(|s| s.count > 0));
                    assert_eq!((a.total_tokens, a.stats.len()), (b.total_tokens, b.stats.len()));
                    // The calibration kernel sums each L2 norm with atomicAdd, so two identical runs
                    // already differ in the last bit. Everything else must match exactly.
                    let near = |x: f64, y: f64| (x - y).abs() <= 1e-6 * y.abs();
                    for (k, (a, b)) in a.stats.iter().zip(&b.stats).enumerate() {
                        assert_eq!(
                            (a.count, a.weighted_freq_sum.to_bits(), a.max_activation.to_bits()),
                            (b.count, b.weighted_freq_sum.to_bits(), b.max_activation.to_bits()),
                            "{tag}: expert {k}");
                        assert!(near(a.ean_sum, b.ean_sum) && near(a.weighted_ean_sum, b.weighted_ean_sum),
                            "{tag}: expert {k}: {a:?} vs {b:?}");
                    }
                }
                eprintln!("{tag}: {} identical trace files, {} bytes",
                    off.3.len(), off.3.iter().map(|f| f.1.len()).sum::<usize>());
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}
