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

pub mod config;
mod decode_graph;
mod layers;
mod prefix_cache;
pub mod state;
mod weight_cache;
pub mod weights;

use self::config::{EOS_TOKEN_ID, Mistral5Config, THINK_CLOSE_ID, THINK_OPEN_ID};
use self::layers::{RouteIo, Scratch};
use self::prefix_cache::PrefixCache;
use self::state::{MTP_MAX_VERIFY, Mistral5State};
use self::weights::{DenseMode, Mistral5Weights};
use crate::engine::{
    ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions, ModelArch,
};
use crate::glm53::{ForwardOpts, GenerateResult, LoadSummary, SpecDecodeStats};
use crate::vision::{
    EncodedImage, VisionSpanKey, VisionSpec, encode_images_on_demand, pixtral::PixtralVisionConfig,
    validate_vision_spans,
};
use m3tis_cache::{PoolStats, TieredExpertPool};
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
    pub(crate) expert_half_ns: Vec<i32>,
    scratch: Scratch,
    route_io: RouteIo,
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
    pub(super) reap_profile: Option<ReapProfile>,
    pub(super) reap_bufs: Option<(DeviceBuf, DeviceBuf)>,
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
        Self::load_inner(
            ctx,
            ckpt_dir,
            pack_path,
            opts,
            weights::select_prune_dense_exp(),
        )
    }

    fn load_inner(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
        prune_dense_exp: u8,
    ) -> Result<Self> {
        let start = Instant::now();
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
        let ops = Mistral5Ops::load(ctx)?;
        let glm = GlmOpsKernels::load(ctx)?;
        let linear = LinearKernels::load(ctx)?;
        let dice = DiceOpsKernels::load(ctx)?;

        let (before_dense, _) = ctx.mem_info()?;
        let weights = Mistral5Weights::load(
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
        // Mask REAP-pruned experts in device router_biases AFTER `Mistral5Weights::load` returns so
        // the shared `M3TISWGT` dense weight cache is never mutated for unpruned runs.
        if catalog.has_pruned() {
            mask_pruned_router_biases(&stream, &catalog, &weights)?;
        }
        let (before_state, _) = ctx.mem_info()?;

        let max_ctx = opts.max_ctx.min(cfg.max_position_embeddings);
        let state = Mistral5State::new(ctx, &stream, &cfg, max_ctx, weights.mtp.is_some())?;

        let chunk_rows = opts
            .max_chunk_rows
            .clamp(MTP_MAX_VERIFY, PREFILL_CHUNK_MAX)
            .min(max_ctx);
        let prefill_batch = opts.prefill_batch.min(max_ctx).max(chunk_rows);
        let scratch = Scratch::new(ctx, &cfg, max_ctx, chunk_rows)?;
        let route_io = RouteIo::new(ctx, chunk_rows, cfg.num_experts_per_tok, catalog.layers)?;
        let (free_after_state, _) = ctx.mem_info()?;

        let vram_gib = opts.vram_gib.unwrap_or_else(|| {
            (free_after_state as f64 / GIB - opts.vram_headroom_gib.max(700.0 * MIB / GIB)).max(0.0)
        });
        let mut pool = TieredExpertPool::open(
            ctx,
            pack_path,
            vram_gib,
            opts.ram_gib,
            opts.ram_policy,
            opts.sqpoll,
        )?;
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
            pool.prewarm_vram_raw(&stream, do_prewarm_cold, do_prewarm_ram)?
        } else {
            (0, 0, 0.0)
        };
        let all_experts_in_vram_plus_ram = fits_vram_plus_ram
            && do_prewarm_cold
            && do_prewarm_ram
            && (prewarm_loaded + prewarm_ram_loaded == live_experts);
        if all_experts_in_vram_plus_ram {
            eprintln!(
                "[mistral5] exclusive VRAM+RAM residency armed: {prewarm_loaded} VRAM + {prewarm_ram_loaded} RAM = {live_experts} live experts in {prewarm_secs:.2}s (0 disk misses)"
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
            expert_half_ns,
            scratch,
            route_io,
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
            reap_profile: None,
            reap_bufs: None,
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

    /// Dump top-5 FP32 logits from `state.last_logits` when `M3TIS_MISTRAL5_TRACE_LOGITS=1` (for parity testing).
    fn maybe_trace_logits(&self, tag: &str) -> Result<()> {
        if std::env::var("M3TIS_MISTRAL5_TRACE_LOGITS").as_deref() != Ok("1") {
            return Ok(());
        }
        let v = self.cfg.vocab_size;
        let mut logits = vec![0f32; v];
        unsafe {
            self.stream.dtoh_async(
                logits.as_mut_ptr() as *mut u8,
                self.state.last_logits.ptr(),
                v * 4,
            )?;
        }
        self.stream.synchronize()?;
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
        self.run_mtp_rows(1, base_state_pos - 1, self.scratch.mtp_emb.ptr(), h0_ptr, true)?;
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
                true,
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
    if cfg.expert_latent_dim == 0
        || cfg.expert_latent_dim % 32 != 0
        || cfg.expert_hidden_dim < 32
        || cfg.expert_hidden_dim % 32 != 0
    {
        return Err(format!(
            "unsupported Mistral 5 MoE dims: latent={}, hidden={}",
            cfg.expert_latent_dim, cfg.expert_hidden_dim
        )
        .into());
    }
    let want_strides = cfg.pack_component_strides();
    if catalog.version != PackVersion::V4Mxfp4
        || catalog.layers < cfg.num_moe_layers
        || catalog.experts_per_layer != cfg.num_experts
        || catalog.max_strides[0] != catalog.max_strides[1]
        || (0..3).any(|c| catalog.max_strides[c] == 0 || catalog.max_strides[c] > want_strides[c])
    {
        return Err(format!(
            "Mistral 5 requires an M3TISPK4 MXFP4 pack with at least {} layers x {} experts and max_strides <= {:?} (found {:?}, {}x{}, strides {:?})",
            cfg.num_moe_layers,
            cfg.num_experts,
            want_strides,
            catalog.version,
            catalog.layers,
            catalog.experts_per_layer,
            catalog.max_strides
        )
        .into());
    }
    let max_half_n = cfg.expert_hidden_dim / 2;
    let lat = cfg.expert_latent_dim;
    let w1_row_bytes = lat / 2 + lat / 32;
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
    crate::engine::validate_pack_live_experts(catalog, cfg.num_experts_per_tok, "Mistral 5")?;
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
        let reap_active = self.reap_profile.is_some();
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
            let mtp_tau = crate::resolve_mtp_tau(req.fwd_opts.mtp_tau);
            if self.use_ngram_lookup {
                self.ngram_index.clear();
                self.ngram_index.extend_tokens(&self.state.prefix_tokens);
            }

            'decode: while generated.len() < req.max_tokens && self.state.pos < self.state.max_ctx {
                let rem_tokens = req.max_tokens - generated.len();
                let rem_ctx = self.state.max_ctx - self.state.pos;
                // How many speculative drafts can fit in both `rem_tokens` and `rem_ctx`?
                let draft_k = if max_drafts > 0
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

                if draft_k == 0 {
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
                        self.run_mtp_rows(
                            1,
                            start_pos - 1,
                            self.scratch.mtp_emb.ptr(),
                            prev_h,
                            false,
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
                let t_draft = Instant::now();
                let lookup_hit = if self.use_ngram_lookup && draft_k >= 2 {
                    self.ngram_index
                        .propose(cur_tok, draft_k)
                        .filter(|lp| lp.is_standalone_accepted())
                } else {
                    None
                };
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
                decode_steps += 1;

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
                let accepted = committed - 1;

                spec_stats.rounds += 1;
                spec_stats.total_drafted += actual_drafts;
                spec_stats.total_accepted += accepted;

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
                    self.run_mtp_rows(
                        1,
                        base_pos - 1,
                        self.scratch.mtp_emb.ptr(),
                        prev_h,
                        false,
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
                    self.run_mtp_rows(accepted, base_pos, self.scratch.mtp_emb.ptr(), vh_ptr, false)?;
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
mod tests {
    use super::*;
    use crate::vision::VisionEmbedSpan;
    use std::io::Write;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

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

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = (self.0 >> 40) as u32;
            (bits as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }
        fn bf16_bytes(&mut self, elems: usize, scale: f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(elems * 2);
            for _ in 0..elems {
                let v = self.next_f32() * scale;
                let b = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&b.to_le_bytes());
            }
            out
        }
        fn f32_bytes(&mut self, elems: usize, scale: f32, bias: f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(elems * 4);
            for _ in 0..elems {
                let v = self.next_f32() * scale + bias;
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
    }

    fn write_synthetic_mistral5(dir: &Path, flash_mode: bool) -> (std::path::PathBuf, std::path::PathBuf) {
        write_synthetic_mistral5_with_experts(dir, flash_mode, 8, 2)
    }

    fn write_synthetic_mistral5_with_experts(
        dir: &Path,
        flash_mode: bool,
        num_exp: usize,
        topk: usize,
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let dim = 256usize;
        let hidden = 512usize;
        let vocab = 256usize;
        let n_heads = 2usize;
        let gdp_h = 2usize;
        let hh = 3usize;
        let dsa_h = 4usize;
        let dsa_hd = 128usize;
        let dsa_topk = 4usize;
        let exp_h = 256usize;
        let exp_lat = 256usize;
        let half_h = exp_h / 2;

        let lower_bound = if flash_mode { "-20.0" } else { "null" };
        let bias_space = if flash_mode { "logit" } else { "score" };
        let mtp_shortcut = if flash_mode { "false" } else { "true" };

        let params = format!(
            r#"{{
  "dim": {dim},
  "n_layers": 5,
  "head_dim": 256,
  "hidden_dim": {hidden},
  "n_heads": {n_heads},
  "n_kv_heads": 1,
  "norm_eps": 1e-5,
  "vocab_size": {vocab},
  "max_position_embeddings": 1024,
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "hybrid_layer_pattern": "M-*EM",
  "residual": {{
    "wide_residual": {{
      "num_residuals": 3,
      "retention": {{ "max_forget": 0.1 }}
    }}
  }},
  "gdp": {{
    "n_qk_heads": {gdp_h},
    "n_v_heads": {gdp_h},
    "qk_head_dim": 128,
    "v_head_dim": 64,
    "conv_kernel_size": 4,
    "num_householder": {hh},
    "decay": {{ "activation": "softplus", "lower_bound": {lower_bound} }}
  }},
  "dsa": {{
    "topk": {dsa_topk},
    "n_heads": {dsa_h},
    "head_dim": {dsa_hd},
    "norm_eps": 1e-6,
    "fp8_indexer": true,
    "fp8_kv_cache": true
  }},
  "moe": {{
    "num_experts": {num_exp},
    "num_experts_per_tok": {topk},
    "routed_scale": 2.0,
    "expert_hidden_dim": {exp_h},
    "expert_latent_dim": {exp_lat},
    "num_shared_experts": 1,
    "shortcut_moe_pos1": true,
    "router_bias_space": "{bias_space}"
  }},
  "mtp": {{
    "n_layers": 1,
    "depth": 3,
    "is_moe": true,
    "shortcut_moe": {mtp_shortcut},
    "dsa": {{
      "topk": {dsa_topk},
      "n_heads": {dsa_h},
      "head_dim": {dsa_hd},
      "norm_eps": 1e-6,
      "fp8_indexer": true,
      "fp8_kv_cache": false
    }}
  }},
  "vision_encoder": {{
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "hidden_size": 256,
    "intermediate_size": 256,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "patch_size": 14,
    "spatial_merge_size": 2,
    "max_image_size": 56,
    "rope_theta": 10000.0,
    "add_pre_mm_projector_layer_norm": true,
    "projector_gelu_tanh_approximate": true
  }}
}}"#
        );
        std::fs::write(dir.join("params.json"), params).unwrap();

        let mut rng = Lcg(if flash_mode { 0xF1A5_422B } else { 0x95B0_A7B0 });
        type TensorRec = (String, &'static str, Vec<usize>, Vec<u8>);
        let mut tensors: Vec<TensorRec> = Vec::new();
        fn push_bf16(tensors: &mut Vec<TensorRec>, name: String, shape: Vec<usize>, scale: f32, rng: &mut Lcg) {
            let n: usize = shape.iter().product();
            tensors.push((name, "BF16", shape, rng.bf16_bytes(n, scale)));
        }
        fn push_f32(tensors: &mut Vec<TensorRec>, name: String, shape: Vec<usize>, scale: f32, bias: f32, rng: &mut Lcg) {
            let n: usize = shape.iter().product();
            tensors.push((name, "F32", shape, rng.f32_bytes(n, scale, bias)));
        }
        fn add_conn(tensors: &mut Vec<TensorRec>, prefix: &str, rng: &mut Lcg) {
            push_f32(tensors, format!("{prefix}.reader.read_logit"), vec![3], 0.2, 0.0, rng);
            push_f32(tensors, format!("{prefix}.writer.write_logit"), vec![3], 0.2, -1.0, rng);
            push_f32(
                tensors,
                format!("{prefix}.writer.discount.retention_logit"),
                vec![3],
                0.2,
                3.0,
                rng,
            );
        }

        push_bf16(&mut tensors, "tok_embeddings.weight".into(), vec![vocab, dim], 0.08, &mut rng);
        push_bf16(&mut tensors, "output.weight".into(), vec![vocab, dim], 0.08, &mut rng);
        push_bf16(&mut tensors, "norm.weight".into(), vec![dim], 0.1, &mut rng);
        push_f32(&mut tensors, "wide_residual_readout.read_logit".into(), vec![3], 0.2, 0.0, &mut rng);

        // Block 0 (slot 0 GDP + slot 1 Dense FFN) and Block 2 (slot 4 GDP only)
        for &mslot in &[0usize, 4usize] {
            let mp = format!("layers.{mslot}");
            push_bf16(&mut tensors, format!("{mp}.attention_norm.weight"), vec![dim], 0.1, &mut rng);
            add_conn(&mut tensors, &format!("{mp}.attention_connection"), &mut rng);
            let q_dim = gdp_h * 128;
            let k_dim = gdp_h * hh * 128;
            let v_dim = gdp_h * hh * 64;
            push_bf16(&mut tensors, format!("{mp}.attention.wq.weight"), vec![q_dim, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{mp}.attention.wk.weight"), vec![k_dim, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{mp}.attention.wv.weight"), vec![v_dim, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{mp}.attention.wo_gate.weight"), vec![gdp_h * 64, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{mp}.attention.wo.weight"), vec![dim, gdp_h * 64], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{mp}.attention.q_conv1d.weight"), vec![q_dim, 4], 0.1, &mut rng);
            push_bf16(&mut tensors, format!("{mp}.attention.k_conv1d.weight"), vec![k_dim, 4], 0.1, &mut rng);
            push_bf16(&mut tensors, format!("{mp}.attention.v_conv1d.weight"), vec![v_dim, 4], 0.1, &mut rng);
            push_bf16(&mut tensors, format!("{mp}.attention.w_decay.weight"), vec![gdp_h, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{mp}.attention.w_beta.weight"), vec![gdp_h * hh, dim], 0.05, &mut rng);
            push_f32(&mut tensors, format!("{mp}.attention.decay.A_log"), vec![gdp_h], 0.2, 0.0, &mut rng);
            push_f32(&mut tensors, format!("{mp}.attention.decay.dt_bias"), vec![gdp_h], 0.2, -1.0, &mut rng);
            push_bf16(&mut tensors, format!("{mp}.attention.o_norm.weight"), vec![gdp_h * 64], 0.1, &mut rng);
        }
        // Slot 1 dense FFN
        push_bf16(&mut tensors, "layers.1.ffn_norm.weight".into(), vec![dim], 0.1, &mut rng);
        add_conn(&mut tensors, "layers.1.ffn_connection", &mut rng);
        push_bf16(&mut tensors, "layers.1.ffn.ffn.w1.weight".into(), vec![hidden, dim], 0.05, &mut rng);
        push_bf16(&mut tensors, "layers.1.ffn.ffn.w2.weight".into(), vec![dim, hidden], 0.05, &mut rng);

        // Block 1 (slot 2 DSA + slot 3 Shortcut MoE stored under layers.2.*)
        push_bf16(&mut tensors, "layers.2.attention_norm.weight".into(), vec![dim], 0.1, &mut rng);
        add_conn(&mut tensors, "layers.2.attention_connection", &mut rng);
        for pref in ["layers.2", "mtp_layers.0"] {
            push_bf16(&mut tensors, format!("{pref}.attention.wq.weight"), vec![n_heads * 256, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.attention.wk.weight"), vec![256, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.attention.wv.weight"), vec![256, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.attention.wo.weight"), vec![dim, n_heads * 256], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.attention.indexer.q_input_norm.weight"), vec![dim], 0.1, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.attention.indexer.q_input_norm.bias"), vec![dim], 0.02, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.attention.indexer.wq_b.weight"), vec![dsa_h * dsa_hd, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.attention.indexer.wk.weight"), vec![dsa_hd, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.attention.indexer.weights_proj.weight"), vec![dsa_h, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.attention.indexer.k_norm.weight"), vec![dsa_hd], 0.1, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.attention.indexer.k_norm.bias"), vec![dsa_hd], 0.02, &mut rng);

            push_bf16(&mut tensors, format!("{pref}.ffn_norm.weight"), vec![dim], 0.1, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.gate.weight"), vec![num_exp, dim], 0.08, &mut rng);
            push_f32(&mut tensors, format!("{pref}.router_biases"), vec![num_exp], 0.1, 0.0, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.routed_expert_down_proj.weight"), vec![exp_lat, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.routed_expert_norm.weight"), vec![exp_lat], 0.1, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.routed_expert_up_proj.weight"), vec![dim, exp_lat], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.shared_experts.w1.weight"), vec![exp_h, dim], 0.05, &mut rng);
            push_bf16(&mut tensors, format!("{pref}.shared_experts.w2.weight"), vec![dim, exp_h], 0.05, &mut rng);
        }
        add_conn(&mut tensors, "layers.2.ffn_connection", &mut rng);
        push_f32(&mut tensors, "layers.2.shortcut_moe_reader.read_logit".into(), vec![3], 0.2, 0.0, &mut rng);
        push_bf16(&mut tensors, "layers.2.shortcut_moe_pre_norm.weight".into(), vec![dim], 0.1, &mut rng);

        // MTP outer weights
        push_bf16(&mut tensors, "mtp_norm_e.weight".into(), vec![dim], 0.1, &mut rng);
        push_bf16(&mut tensors, "mtp_norm_h.weight".into(), vec![dim], 0.1, &mut rng);
        push_bf16(&mut tensors, "mtp_linear.weight".into(), vec![dim, 2 * dim], 0.05, &mut rng);
        push_bf16(&mut tensors, "mtp_norm.weight".into(), vec![dim], 0.1, &mut rng);
        push_bf16(&mut tensors, "mtp_layers.0.attention_norm.weight".into(), vec![dim], 0.1, &mut rng);
        if !flash_mode {
            push_bf16(&mut tensors, "mtp_layers.0.shortcut_moe_pre_norm.weight".into(), vec![dim], 0.1, &mut rng);
        }

        // 1-layer synthetic Pixtral vision encoder + patch merger + GELU(tanh) adapter
        let vd = 256usize;
        let vi = 256usize;
        push_bf16(&mut tensors, "vision_encoder.patch_conv.weight".into(), vec![vd, 3, 14, 14], 0.05, &mut rng);
        push_bf16(&mut tensors, "vision_encoder.ln_pre.weight".into(), vec![vd], 0.1, &mut rng);
        push_bf16(&mut tensors, "vision_encoder.transformer.layers.0.attention_norm.weight".into(), vec![vd], 0.1, &mut rng);
        push_bf16(&mut tensors, "vision_encoder.transformer.layers.0.attention.wq.weight".into(), vec![vd, vd], 0.05, &mut rng);
        push_bf16(&mut tensors, "vision_encoder.transformer.layers.0.attention.wk.weight".into(), vec![vd, vd], 0.05, &mut rng);
        push_bf16(&mut tensors, "vision_encoder.transformer.layers.0.attention.wv.weight".into(), vec![vd, vd], 0.05, &mut rng);
        push_bf16(&mut tensors, "vision_encoder.transformer.layers.0.attention.wo.weight".into(), vec![vd, vd], 0.05, &mut rng);
        push_bf16(&mut tensors, "vision_encoder.transformer.layers.0.ffn_norm.weight".into(), vec![vd], 0.1, &mut rng);
        push_bf16(&mut tensors, "vision_encoder.transformer.layers.0.feed_forward.w1.weight".into(), vec![vi, vd], 0.05, &mut rng);
        push_bf16(&mut tensors, "vision_encoder.transformer.layers.0.feed_forward.w2.weight".into(), vec![vd, vi], 0.05, &mut rng);
        push_bf16(&mut tensors, "vision_encoder.transformer.layers.0.feed_forward.w3.weight".into(), vec![vi, vd], 0.05, &mut rng);
        push_bf16(&mut tensors, "pre_mm_projector_norm.weight".into(), vec![vd], 0.1, &mut rng);
        push_bf16(&mut tensors, "patch_merger.merging_layer.weight".into(), vec![vd, vd * 4], 0.05, &mut rng);
        push_bf16(&mut tensors, "vision_language_adapter.w_in.weight".into(), vec![dim, vd], 0.05, &mut rng);
        push_bf16(&mut tensors, "vision_language_adapter.w_out.weight".into(), vec![dim, dim], 0.05, &mut rng);

        // Write single consolidated.safetensors
        let mut header_entries = Vec::with_capacity(tensors.len());
        let mut data_offset = 0usize;
        for (name, dtype, shape, bytes) in &tensors {
            let end = data_offset + bytes.len();
            let shape_s: Vec<String> = shape.iter().map(usize::to_string).collect();
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{data_offset},{end}]}}",
                shape_s.join(",")
            ));
            data_offset = end;
        }
        let header_json = format!("{{{}}}", header_entries.join(","));
        let st_path = dir.join("consolidated.safetensors");
        let mut sf = std::fs::File::create(&st_path).unwrap();
        sf.write_all(&(header_json.len() as u64).to_le_bytes()).unwrap();
        sf.write_all(header_json.as_bytes()).unwrap();
        for (_, _, _, bytes) in &tensors {
            sf.write_all(bytes).unwrap();
        }
        sf.flush().unwrap();

        // Write M3TISPK4 pack for 2 MoE layers (trunk + MTP) x 8 experts
        let pack_path = dir.join("experts.m3tis");
        let layers = 2usize;
        let w1_half_w = half_h * (exp_lat / 2);
        let w1_half_s = half_h * (exp_lat / 32);
        let w1_len = (w1_half_w + w1_half_s) as u64;
        let w2_w = exp_lat * (exp_h / 2);
        let w2_s = exp_lat * (exp_h / 32);
        let w2_len = (w2_w + w2_s) as u64;
        let align4k = |n: u64| (n + 4095) & !4095;
        let strides = [align4k(w1_len), align4k(w1_len), align4k(w2_len)];
        let zeros = [0u8; 4096];

        let mut pf = std::fs::File::create(&pack_path).unwrap();
        pf.write_all(&zeros).unwrap();
        let mut written = 4096u64;
        let mut toc = Vec::with_capacity(layers * num_exp * 64);

        for key in 0..(layers * num_exp) {
            let mut rec = [0u8; 64];
            let lens = [w1_len, w1_len, w2_len];
            let w_bytes = [w1_half_w, w1_half_w, w2_w];
            let s_bytes = [w1_half_s, w1_half_s, w2_s];
            for p in 0..3 {
                let mut wb = vec![0u8; w_bytes[p]];
                for b in &mut wb {
                    rng.0 = rng.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *b = (rng.0 >> 56) as u8;
                }
                // E8M0 scale = 123 (2^-4 = 0.0625) keeps activations well-scaled
                let sb = vec![123u8; s_bytes[p]];
                pf.write_all(&wb).unwrap();
                pf.write_all(&sb).unwrap();
                let pad = (strides[p] - lens[p]) as usize;
                pf.write_all(&zeros[..pad]).unwrap();
                rec[8 * p..8 * p + 8].copy_from_slice(&written.to_le_bytes());
                rec[24 + 4 * p..28 + 4 * p].copy_from_slice(&(lens[p] as u32).to_le_bytes());
                rec[36 + 4 * p..40 + 4 * p].copy_from_slice(&(strides[p] as u32).to_le_bytes());
                rec[52 + p] = 8; // k2=8 (4 bpw MXFP4)
                written += strides[p];
            }
            rec[48..52].copy_from_slice(&(key as u32).to_le_bytes());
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
            .chain(&strides)
            .enumerate()
        {
            header[16 + 8 * i..24 + 8 * i].copy_from_slice(&v.to_le_bytes());
        }
        use std::io::{Seek, SeekFrom};
        pf.seek(SeekFrom::Start(0)).unwrap();
        pf.write_all(&header).unwrap();
        pf.flush().unwrap();

        (dir.to_path_buf(), pack_path)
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
    fn gpu_mistral5_layer_major_prefill_matches_chunked_nano_flash_and_reap() {
        let ctx = CudaContext::new(0).expect("RTX 3090");

        let dump_state_bytes = |eng: &Mistral5Engine| -> (usize, Option<usize>, Vec<u8>) {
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
        };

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

            eng_chunk.set_reap_calibration(true).unwrap();
            let _ = eng_chunk.generate_stream(&req_prefill, &mut |_| true).unwrap();
            let prof_chunk = eng_chunk.take_reap_profile().unwrap();

            eng_lm.set_reap_calibration(true).unwrap();
            let _ = eng_lm.generate_stream(&req_prefill, &mut |_| true).unwrap();
            let prof_lm = eng_lm.take_reap_profile().unwrap();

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

            // Build a prompt that deterministically triggers a >=6-gram lookup hit on Round 1
            // where the lookup draft (`[70, 71, 72]`) differs from the model's next token, so
            // `cur_tok` after verify differs from `verify_toks[0]` (catching S1 immediately!).
            let anchor = [21i32, 22, 23, 24, 25];
            let mut seen: Vec<i32> = Vec::new();
            let mut prompt = Vec::new();
            {
                let mut probe = Mistral5Engine::load(&ctx, &ckpt, &pack, &opts).unwrap();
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
                        break;
                    }
                    seen.push(t0);
                }
            }
            assert!(
                !seen.is_empty(),
                "{tag}: failed to construct lookup-triggering prompt"
            );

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
            assert_eq!(
                dump_mtp_and_trunk(&eng_lookup),
                state_serial,
                "{tag}: MTP KV/indexer rows after lookup round diverged from serial!"
            );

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
}
