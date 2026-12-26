//! ERNIE-5.5 Flash Preview inference with C128, MLA-DSA and native MXFP4 experts.

mod batch;
mod config;
mod decode_graph;
mod dspark;
mod layers;
mod prefix_cache;
mod state;
mod weight_cache;
mod weights;

use self::config::*;
use self::dspark::{Dspark, verify_sample};
use self::layers::{RouteIo, Scratch};
use self::prefix_cache::{PrefixCache, PrefixHit};
use self::state::Ernie55State;
use self::weights::{DenseMode, Ernie55Weights, WeightLoader};
use crate::engine::{
    BatchEvent, ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions,
    ModelArch, SharedPrefixBatchRequest, SharedPrefixBatchResult,
};
use crate::glm53::{ForwardOpts, GenerateResult, LoadSummary};
use crate::reflex::{NeuralReflex, ReflexProfile, reflex_enabled};
use m3tis_cache::{PoolStats, TieredExpertPool};
use m3tis_cuda::dflash_gen::DFlashGenKernels;
use m3tis_cuda::ernie55_ops::Ernie55Ops;
use m3tis_cuda::glm_ops::GlmOpsKernels;
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::nvfp4_moe::Nvfp4MoeKernels;
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use m3tis_format::reap::ReapProfile;
use m3tis_format::{PackCatalog, PackVersion};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub use config::PREFILL_BATCH;

/// Name of the dense projection format that `opts` and the environment select.
pub fn dense_format(opts: &LoadOptions) -> &'static str {
    match DenseMode::select(opts) {
        DenseMode::Q4 => "q4",
        DenseMode::Bf16 => "bf16",
        DenseMode::Fp8 => "fp8",
    }
}

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const EOS: [i32; 2] = [2, 8];
const EXPERT_COMPONENT_BYTES: usize = LATENT * LATENT / 2 + LATENT * LATENT / 32;
const GIB: f64 = (1u64 << 30) as f64;
const MIB: f64 = (1u64 << 20) as f64;

/// Return one logical intermediate width per pack key, including any DSpark layers.
/// Tombstones have width zero. Only the packed weights shrink, never the activation pitch.
pub fn validate_ernie55_mxfp4_geometry(catalog: &PackCatalog) -> Result<Vec<i32>> {
    let full_stride = EXPERT_COMPONENT_BYTES.next_multiple_of(4096);
    if catalog.version != PackVersion::V4Mxfp4
        || catalog.layers < LAYERS - 1
        || catalog.experts_per_layer != EXPERTS
        || catalog.layers.checked_mul(EXPERTS) != Some(catalog.entries.len())
        || catalog
            .max_strides
            .iter()
            .any(|&s| s == 0 || s > full_stride)
    {
        return Err("ERNIE-5.5 requires a native MXFP4 pack with at least 42 layers of 512 experts and strides bounded by the full latent width".into());
    }
    let row_bytes = LATENT / 2 + LATENT / 32;
    let mut inters = Vec::with_capacity(catalog.entries.len());
    for (key, entry) in catalog.entries.iter().enumerate() {
        if entry.is_pruned() {
            if entry
                .components
                .iter()
                .any(|c| c.len != 0 || c.aligned_len != 0)
            {
                return Err(format!("ERNIE-5.5 partial tombstone at expert {key}").into());
            }
            inters.push(0);
            continue;
        }
        let [gate, up, down] = entry.components;
        let inter = gate.len / row_bytes;
        if gate.len != up.len
            || gate.aligned_len != up.aligned_len
            || gate.len % row_bytes != 0
            || !(32..=LATENT).contains(&inter)
            || inter % 32 != 0
            || down.len != LATENT * (inter / 2 + inter / 32)
            || entry
                .components
                .iter()
                .zip(catalog.max_strides)
                .any(|(c, stride)| c.len > c.aligned_len || c.aligned_len > stride)
        {
            return Err(format!(
                "ERNIE-5.5 expert {key} invalid MXFP4 gate/up/down lengths {}/{}/{} for width {inter}",
                gate.len, up.len, down.len
            ).into());
        }
        inters.push(inter as i32);
    }
    crate::engine::validate_pack_live_experts(catalog, TOP_K, "ERNIE-5.5")?;
    Ok(inters)
}

struct TraceFiles {
    dir: std::path::PathBuf,
    files: std::collections::HashMap<usize, std::fs::File>,
}

pub struct Ernie55Engine {
    decode_graphs: decode_graph::DecodeGraphs,
    ctx: Arc<CudaContext>,
    pub(crate) cfg: Ernie55Config,
    pub(crate) stream: Stream,
    pub(crate) ops: Ernie55Ops,
    dosa: Option<m3tis_cuda::dosa_plus::DosaPlusOps>,
    pub(crate) glm: GlmOpsKernels,
    pub(crate) linear: LinearKernels,
    add: DFlashGenKernels,
    nv: Nvfp4MoeKernels,
    pub(crate) weights: Ernie55Weights,
    pub(crate) state: Ernie55State,
    pub(crate) pool: TieredExpertPool,
    expert_inters: Vec<i32>,
    layer_inters: DeviceBuf,
    scratch: Scratch,
    dspark: Option<Dspark>,
    route_io: RouteIo,
    fwd_opts: ForwardOpts,
    prefill_batch: usize,
    chunk_rows: usize,
    prefix_cache: PrefixCache,
    ngram_index: crate::ngram_index::FlatNgramIndex,
    use_ngram_lookup: bool,
    summary: LoadSummary,
    reap_traces: Option<TraceFiles>,
    reap_profile: Option<ReapProfile>,
    reap_bufs: Option<(DeviceBuf, DeviceBuf)>,
}

impl Ernie55Engine {
    pub(crate) fn preflight_cpu(dir: &Path, pack: &Path) -> Result<()> {
        let raw_config = std::fs::read(dir.join("config.json"))?;
        let _cfg = Ernie55Config::parse(&raw_config)?;
        let catalog = PackCatalog::open(pack)?;
        validate_ernie55_mxfp4_geometry(&catalog)?;
        Ok(())
    }

    pub fn load(
        ctx: &Arc<CudaContext>,
        dir: &Path,
        pack: &Path,
        opts: &LoadOptions,
    ) -> Result<Self> {
        opts.reject_weight_patch()?;
        crate::engine::validate_lora_arch(crate::engine::ModelArch::Ernie55, opts)?;
        let start = Instant::now();
        let raw_config = std::fs::read(dir.join("config.json"))?;
        let cfg = Ernie55Config::parse(&raw_config)?;
        let pack_meta = (opts.prefix_cache_slots != 0 && opts.prefix_cache_dir.is_some())
            .then(|| std::fs::metadata(pack))
            .transpose()?;
        let catalog = PackCatalog::open(pack)?;
        let expert_inters = validate_ernie55_mxfp4_geometry(&catalog)?;
        let pruned = expert_inters.iter().filter(|&&n| n == 0).count();
        let compacted = expert_inters
            .iter()
            .filter(|&&n| n > 0 && n < LATENT as i32)
            .count();
        if pruned + compacted > 0 {
            let live = expert_inters.len() - pruned;
            let total_width = expert_inters.iter().map(|&n| n as f64).sum::<f64>();
            let mean = 100.0 * total_width / (live * LATENT) as f64;
            let full = 3.0 * EXPERT_COMPONENT_BYTES as f64 * expert_inters.len() as f64 / GIB;
            let kept = 3.0 * (LATENT / 2 + LATENT / 32) as f64 * total_width / GIB;
            eprintln!(
                "[ernie55] pruned MXFP4 pack: {live}/{} live ({pruned} REAP-pruned, {compacted} dead-neuron compacted, mean live width {mean:.1}%, {kept:.2}/{full:.2} GiB, -{:.2} GiB)",
                expert_inters.len(),
                full - kept,
            );
        }
        let chunk_rows = opts.max_chunk_rows.clamp(1, PREFILL_ROWS).min(opts.max_ctx);
        let stream = ctx.stream()?;
        let ops = Ernie55Ops::load(ctx)?;
        let dosa = opts.load_dosa(ctx)?;
        let glm = GlmOpsKernels::load(ctx)?;
        let linear = LinearKernels::load(ctx)?;
        let add = DFlashGenKernels::load(ctx)?;
        let nv = Nvfp4MoeKernels::load(ctx)?;
        let (before_dense, _) = ctx.mem_info()?;
        let weights = WeightLoader {
            ctx,
            stream: &stream,
            ops: &ops,
            linear: &linear,
        }
        .load(
            dir,
            &raw_config,
            &cfg,
            opts,
            catalog.layers >= FIRST_DRAFT_PACK_LAYER + DRAFT_LAYERS,
        )?;
        // Mask pruned experts in router bias AFTER WeightLoader::load so M3TISWGT caches stay unmutated.
        if catalog.has_pruned() {
            let mask_bias = |bias_buf: &DeviceBuf, pack_layer: usize| -> Result<()> {
                let mut host = download::<f32>(&stream, bias_buf, EXPERTS)?;
                let base = pack_layer * EXPERTS;
                let mut changed = false;
                for e in 0..EXPERTS {
                    if catalog.entries[base + e].is_pruned() {
                        host[e] = f32::NEG_INFINITY;
                        changed = true;
                    }
                }
                if changed {
                    upload(&stream, bias_buf, &host)?;
                    stream.synchronize()?;
                }
                Ok(())
            };
            for (l, layer) in weights.dense.layers.iter().enumerate() {
                if let self::weights::FeedForward::Moe(ref moe) = layer.ffn {
                    mask_bias(&moe.bias, l - 1)?;
                }
            }
            if let Some(ref dspark_w) = weights.dspark {
                for (dl, layer) in dspark_w.layers.iter().enumerate() {
                    mask_bias(&layer.moe.bias, FIRST_DRAFT_PACK_LAYER + dl)?;
                }
            }
        }
        let (before_state, _) = ctx.mem_info()?;
        let state = Ernie55State::new(ctx, &stream, &cfg, opts.max_ctx)?;
        let dspark = weights
            .dspark
            .as_ref()
            .map(|_| Dspark::new(ctx))
            .transpose()?;
        let micro = chunk_rows.max(DECODE_ROWS);
        let mut prefill_batch = opts.prefill_batch.max(chunk_rows).min(opts.max_ctx);
        let requested = prefill_batch;
        let scratch = loop {
            let attempt = Scratch::new(
                ctx,
                opts.max_ctx,
                micro,
                prefill_batch.max(micro),
                weights.dense_mode,
            );
            match attempt {
                Ok(scratch) => {
                    // Leave staging slabs and allocator headroom even with an explicit expert budget.
                    let (free, _) = ctx.mem_info()?;
                    let reserve = opts.vram_gib.unwrap_or(0.0) * GIB + 700.0 * MIB;
                    if prefill_batch <= chunk_rows || free as f64 >= reserve {
                        break scratch;
                    }
                }
                Err(err)
                    if prefill_batch > chunk_rows
                        && crate::engine::is_cuda_oom_error(err.as_ref()) => {}
                Err(err) => return Err(err),
            }
            prefill_batch = (prefill_batch / 2).max(chunk_rows);
        };
        if prefill_batch < requested {
            eprintln!(
                "[ernie55] prefill batch reduced from {requested} to {prefill_batch} for available VRAM"
            );
        }
        let layer_inters = ctx.alloc_device(expert_inters.len() * 4)?;
        upload(&stream, &layer_inters, &expert_inters)?;
        let route_io = RouteIo::new(ctx, prefill_batch.max(micro), catalog.layers)?;
        let (free, _) = ctx.mem_info()?;
        let draft_weights = weights.dspark.as_ref().map_or(0, |w| w.vram_bytes);
        let draft_state = dspark.as_ref().map_or(0, Dspark::vram_bytes);
        let vram = opts.vram_gib.unwrap_or_else(|| {
            (free as f64 / GIB - opts.vram_headroom_gib.max(700.0 * MIB / GIB)).max(0.0)
        });
        let mut pool =
            TieredExpertPool::open(ctx, pack, vram, opts.ram_gib, opts.ram_policy, opts.sqpoll)?;
        let (vram_hot_slots, vram_cold_slots) = pool.vram_hot_cold_slots();
        let (ram_hot_slots, ram_cold_slots) = pool.ram_hot_cold_slots();
        let (live_hot, live_cold) = pool.live_hot_cold_counts();
        let live_experts = live_hot + live_cold;
        let fits_all_vram = vram_hot_slots >= live_hot && vram_cold_slots >= live_cold;
        let fits_vram_plus_ram = !fits_all_vram && pool.fits_exclusive_vram_plus_ram();
        let do_prewarm_vram = opts.prewarm_vram || fits_vram_plus_ram;
        let do_prewarm_cold = opts.prewarm_cold || fits_vram_plus_ram;
        let do_prewarm_ram = (opts.prewarm_ram || fits_vram_plus_ram) && !fits_all_vram;
        let (prewarm_loaded, prewarm_ram_loaded, prewarm_secs) = if do_prewarm_vram {
            pool.prewarm_vram_raw(&stream, do_prewarm_cold, do_prewarm_ram)?
        } else {
            (0, 0, 0.0)
        };
        if fits_vram_plus_ram
            && do_prewarm_cold
            && do_prewarm_ram
            && pool.all_experts_resident()
        {
            eprintln!(
                "[ernie55] exclusive VRAM+RAM residency armed for {live_experts} live experts in {prewarm_secs:.2}s (VRAM={prewarm_loaded}, RAM={prewarm_ram_loaded}, ram_buckets={}, ram_slab_bytes={})",
                pool.ram_bucket_count(),
                pool.ram_slab_bytes()
            );
        }
        let prefix_cache =
            PrefixCache::new(opts, &raw_config, &weights, pack, pack_meta.as_ref(), &pool);
        let summary = LoadSummary {
            load_secs: start.elapsed().as_secs_f64(),
            dense_vram_mib: before_dense
                .saturating_sub(before_state)
                .saturating_sub(draft_weights) as f64
                / MIB,
            drafter_vram_mib: (draft_weights + draft_state) as f64 / MIB,
            state_vram_mib: before_state
                .saturating_sub(free)
                .saturating_sub(draft_state) as f64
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
            decode_graphs: decode_graph::DecodeGraphs::new(),
            ctx: Arc::clone(ctx),
            cfg,
            stream,
            ops,
            dosa,
            glm,
            linear,
            add,
            nv,
            weights,
            state,
            pool,
            expert_inters,
            layer_inters,
            scratch,
            dspark,
            route_io,
            fwd_opts: ForwardOpts::default(),
            prefill_batch,
            chunk_rows,
            prefix_cache,
            ngram_index: crate::ngram_index::FlatNgramIndex::new(),
            use_ngram_lookup: !crate::ngram_index::ngram_disabled_from_env(),
            summary,
            reap_profile: None,
            reap_traces: None,
            reap_bufs: None,
        })
    }

    fn sample(&self, temperature: f32, top_p: f32, rng: &mut u64) -> Result<i32> {
        self.sample_from(&self.state.last_logits, 0, temperature, top_p, rng)
    }

    fn sample_from(
        &self,
        logits: &DeviceBuf,
        row: usize,
        temperature: f32,
        top_p: f32,
        rng: &mut u64,
    ) -> Result<i32> {
        let ptr = logits.at(row * VOCAB * 4);
        if temperature <= 0.0 {
            self.glm.argmax_f32(
                &self.stream,
                ptr,
                self.scratch.greedy_id.ptr(),
                self.scratch.greedy_value.ptr(),
                1,
                VOCAB,
            )?;
            return Ok(download::<i32>(&self.stream, &self.scratch.greedy_id, 1)?[0]);
        }
        let logits = download_at::<f32>(&self.stream, logits, row * VOCAB, VOCAB)?;
        Ok(crate::qwen35_moe::sample_top_p(
            &logits,
            temperature,
            top_p,
            rng,
        ))
    }
}

impl InferenceEngine for Ernie55Engine {
    fn arch(&self) -> ModelArch {
        ModelArch::Ernie55
    }
    fn chat_template(&self) -> ChatTemplateKind {
        ChatTemplateKind::Ernie55
    }
    fn load_summary(&self) -> &LoadSummary {
        &self.summary
    }
    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }
    fn has_drafter(&self) -> bool {
        self.dspark.is_some()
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
            Some(TraceFiles {
                dir: dir.to_owned(),
                files: Default::default(),
            })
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
                .with_top_k(TOP_K),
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
        EngineHealth {
            arch: self.arch().as_str(),
            pure_attention: false,
            drafter: self.has_drafter(),
            vision: false,
            max_ctx: self.max_ctx(),
            vram_slots: self.summary.vram_slots,
            ram_slots: self.summary.ram_slots,
            vram_am_pinned: self.pool.vram_cache.protected_count(),
            ram_am_pinned: self.pool.ram_cache.protected_count(),
            address_protected_layers: m3tis_format::moe_guardrail::MoEAddressGuardrail::for_num_layers(
                LAYERS,
            )
            .effective_protected_layers(&self.pool.catalog, 1),
        }
    }
    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((19, 20))
    }

    fn generate_batch_shared_prefix(
        &mut self,
        req: &SharedPrefixBatchRequest<'_>,
        on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool,
    ) -> Result<SharedPrefixBatchResult> {
        self.generate_shared_batch(req, on_event)
    }

    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult> {
        let prompt = req.prompt_tokens;
        if prompt.is_empty()
            || prompt.len() > self.max_ctx()
            || prompt.iter().any(|&id| !(0..VOCAB as i32).contains(&id))
        {
            return Err("invalid ERNIE-5.5 prompt length or token ID".into());
        }
        if !req.vision_spans.is_empty() {
            return Err("ERNIE-5.5 Flash Preview requires a text prompt".into());
        }
        let mut result = GenerateResult {
            prompt_tokens: prompt.len(),
            finish_reason: "length",
            ..Default::default()
        };
        let limit = req.max_tokens.min(self.max_ctx() - prompt.len());
        let reap_active = self.reap_active();
        if limit == 0 && !reap_active {
            return Ok(result);
        }
        self.apply_forward_options(req.fwd_opts);
        let start = Instant::now();
        let generation = if reap_active {
            self.state.reset();
            if let Some(draft) = &mut self.dspark {
                draft.reset();
            }
            if limit == 0 {
                self.forward_prefill(prompt).and_then(|()| {
                    self.stream.synchronize()?;
                    result.prefill_secs = start.elapsed().as_secs_f64();
                    Ok(())
                })
            } else {
                self.generate_from_prefix(
                    prompt,
                    PrefixHit::default(),
                    req,
                    limit,
                    start,
                    on_token,
                    &mut result,
                )
            }
        } else {
            self.prepare_prefix(prompt).and_then(|hit| {
                self.generate_from_prefix(prompt, hit, req, limit, start, on_token, &mut result)
            })
        };
        if generation.is_err() {
            let _ = self.stream.synchronize();
            self.state.reset();
            if let Some(draft) = &mut self.dspark {
                draft.reset();
            }
        }
        generation?;
        Ok(result)
    }
}

impl Ernie55Engine {
    fn reap_active(&self) -> bool {
        self.reap_profile.is_some() || self.reap_traces.is_some()
    }

    fn generate_from_prefix(
        &mut self,
        prompt: &[i32],
        hit: PrefixHit,
        req: &GenerateRequest<'_>,
        limit: usize,
        start: Instant,
        on_token: &mut dyn FnMut(i32) -> bool,
        result: &mut GenerateResult,
    ) -> Result<()> {
        self.forward_prefill(&prompt[hit.tokens..])?;
        self.stream.synchronize()?;
        result.prefix_cached_tokens = hit.tokens;
        result.prefix_from_disk = hit.disk;
        result.prefill_secs = start.elapsed().as_secs_f64();
        if !self.reap_active() {
            self.save_prefix(hit)?;
        }
        if std::env::var_os("M3TIS_ERNIE55_TRACE_LOGITS").is_some() {
            let scores = download::<f32>(&self.stream, &self.state.last_logits, VOCAB)?;
            let mut top: Vec<_> = scores.into_iter().enumerate().collect();
            top.select_nth_unstable_by(5, |a, b| b.1.total_cmp(&a.1));
            top[..5].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("[ernie55] first top5: {:?}", &top[..5]);
        }
        let mut rng = seed_or_default(req.seed);
        let start = Instant::now();
        let mut anchor = self.sample(req.temperature, req.top_p, &mut rng)?;
        if self.use_ngram_lookup {
            self.ngram_index.clear();
            self.ngram_index.extend_tokens(&self.state.prefix_tokens);
        }
        // Note: at temperature > 0 ERNIE draws from one sequential RNG, so wall-clock
        // adaptive step choices preserve the exact target distribution but can change
        // fixed-seed draw order relative to static width.
        let adaptive = reflex_enabled(req.fwd_opts.adaptive_draft);
        let mut reflex = NeuralReflex::new(adaptive, req.max_drafts, ReflexProfile::MoEDSpark);
        while emit(anchor, result, on_token) && result.generated_tokens.len() < limit {
            let pos = self.state.pos;
            let avail = self.weights.dspark.as_ref().map_or(0, |w| {
                if pos + w.cfg.block_size > self.max_ctx() {
                    return 0;
                }
                // Make room for the anchor and any mismatch or bonus token.
                req.max_drafts
                    .min(w.cfg.block_size)
                    .min(limit - result.generated_tokens.len())
            });
            // Resolve n-gram copies first at full width so adaptive pauses never suppress them.
            let copy = if self.use_ngram_lookup && avail >= 2 {
                self.ngram_index
                    .propose(anchor, avail)
                    .filter(|p| p.is_standalone_accepted())
            } else {
                None
            };
            let (k, was_probe) = if copy.is_some() {
                (avail, false)
            } else {
                reflex.choose_k(avail)
            };
            if k == 0 {
                let serial = (adaptive && avail > 0).then(Instant::now);
                self.forward_decode_rows(&[anchor], None)?;
                self.ingest_draft(pos, 1)?;
                if self.use_ngram_lookup {
                    self.ngram_index.record_accepted(0, false);
                    self.ngram_index.push_token(anchor);
                }
                result.decode_steps += 1;
                anchor = self.sample(req.temperature, req.top_p, &mut rng)?;
                if let Some(t) = serial {
                    reflex.observe_serial(t.elapsed().as_secs_f64() * 1000.0, was_probe);
                }
                continue;
            }

            let round_start = Instant::now();
            let proposal = if let Some(hit) = copy {
                let take = hit.tokens.len().min(avail);
                let tokens = hit.tokens[..take].to_vec();
                dspark::Proposal {
                    cumulative: vec![1.0; tokens.len() + 1],
                    tokens,
                    used_lookup: true,
                }
            } else {
                self.propose_block(anchor, k, req)?
            };
            result.spec_stats.draft_secs += round_start.elapsed().as_secs_f64();
            result.spec_stats.rounds += 1;
            result.spec_stats.total_drafted += proposal.tokens.len();
            let mut verify = Vec::with_capacity(proposal.tokens.len() + 1);
            verify.push(anchor);
            verify.extend_from_slice(&proposal.tokens);

            let t = Instant::now();
            let rows = self.forward_decode_rows(&verify, Some(&proposal.cumulative))?;
            let greedy = req.temperature <= 0.0;
            let logits = &self.scratch.logits;
            let picks = if greedy {
                self.glm.argmax_f32(
                    &self.stream,
                    logits.ptr(),
                    self.scratch.greedy_id.ptr(),
                    self.scratch.greedy_value.ptr(),
                    rows,
                    VOCAB,
                )?;
                download::<i32>(&self.stream, &self.scratch.greedy_id, rows)?
            } else {
                Vec::new()
            };
            let mut accepted = 0;
            let mut stopped = false;
            let mut stopped_on_pushed = false;
            let mut replacement = None;
            for (row, &token) in proposal.tokens.iter().take(rows - 1).enumerate() {
                let (keep, sampled) = if greedy {
                    (picks[row] == token, picks[row])
                } else {
                    let scores = download_at::<f32>(&self.stream, logits, row * VOCAB, VOCAB)?;
                    verify_sample(&scores, token, req.temperature, req.top_p, &mut rng)
                };
                if !keep {
                    replacement = Some(sampled);
                    break;
                }
                let emitted_before = result.generated_tokens.len();
                let continue_generation = emit(token, result, on_token);
                let pushed = result.generated_tokens.len() - emitted_before;
                accepted += pushed;
                if !continue_generation || result.generated_tokens.len() == limit {
                    stopped = true;
                    stopped_on_pushed = pushed > 0;
                    break;
                }
            }
            if !stopped {
                anchor = match replacement {
                    Some(token) => token,
                    None if greedy => picks[accepted],
                    None => {
                        self.sample_from(logits, accepted, req.temperature, req.top_p, &mut rng)?
                    }
                };
            }
            result.spec_stats.verify_secs += t.elapsed().as_secs_f64();

            let t = Instant::now();
            let committed = accepted + 1;
            result.decode_steps += committed - usize::from(stopped_on_pushed);
            if committed < rows {
                if !self.state.try_rewind(pos + committed) {
                    return Err("ERNIE-5.5 could not retain the verified prefix".into());
                }
                self.keep_logits(committed - 1)?;
            }
            self.ingest_draft(pos, committed)?;
            if self.use_ngram_lookup {
                self.ngram_index.record_accepted(accepted, proposal.used_lookup);
                self.ngram_index.extend_tokens(&verify[..committed]);
            }
            self.stream.synchronize()?;
            result.spec_stats.total_accepted += accepted;
            result.spec_stats.commit_secs += t.elapsed().as_secs_f64();
            if adaptive && !proposal.used_lookup {
                reflex.observe_round(
                    proposal.tokens.len().min(rows - 1),
                    accepted,
                    round_start.elapsed().as_secs_f64() * 1000.0,
                    was_probe,
                    false,
                );
            }
            if stopped {
                break;
            }
        }
        result.decode_secs = start.elapsed().as_secs_f64();
        Ok(())
    }
}

fn seed_or_default(seed: u64) -> u64 {
    if seed == 0 {
        0x9e37_79b9_7f4a_7c15
    } else {
        seed
    }
}

fn emit(token: i32, result: &mut GenerateResult, on_token: &mut dyn FnMut(i32) -> bool) -> bool {
    if !EOS.contains(&token) {
        result.generated_tokens.push(token);
        if on_token(token) {
            return true;
        }
    }
    result.finish_reason = "stop";
    false
}

fn upload<T>(stream: &Stream, buf: &DeviceBuf, data: &[T]) -> Result<()> {
    let bytes = std::mem::size_of_val(data);
    if bytes > buf.len() {
        return Err("ERNIE-5.5 upload exceeds device buffer".into());
    }
    // The source slice stays alive until the stream completes.
    unsafe { stream.htod_async(buf.ptr(), data.as_ptr().cast(), bytes)? };
    stream.synchronize()?;
    Ok(())
}

fn download<T: Copy + Default>(stream: &Stream, buf: &DeviceBuf, n: usize) -> Result<Vec<T>> {
    download_at(stream, buf, 0, n)
}

fn download_at<T: Copy + Default>(
    stream: &Stream,
    buf: &DeviceBuf,
    offset: usize,
    n: usize,
) -> Result<Vec<T>> {
    let mut data = vec![T::default(); n];
    let bytes = std::mem::size_of_val(data.as_slice());
    let offset = offset * std::mem::size_of::<T>();
    if offset + bytes > buf.len() {
        return Err("ERNIE-5.5 download exceeds device buffer".into());
    }
    // The callers use integer and floating-point types with no invalid bit patterns.
    unsafe { stream.dtoh_async(data.as_mut_ptr().cast(), buf.at(offset), bytes)? };
    stream.synchronize()?;
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mx_entry(key: usize, width: usize) -> m3tis_format::ExpertEntry {
        let len = width * (LATENT / 2 + LATENT / 32);
        m3tis_format::ExpertEntry {
            key,
            layer: (key / EXPERTS) as u16,
            expert: (key % EXPERTS) as u16,
            zipf_rank: 0,
            components: [m3tis_format::ComponentSpan {
                offset: 0,
                len,
                aligned_len: len.next_multiple_of(4096),
                k2: if width == 0 { 0 } else { 8 },
            }; 3],
        }
    }

    fn mx_catalog(layers: usize, width: usize) -> PackCatalog {
        PackCatalog {
            version: PackVersion::V4Mxfp4,
            layers,
            experts_per_layer: EXPERTS,
            max_strides: [mx_entry(0, width).components[0].aligned_len; 3],
            file_bytes: 0,
            entries: (0..layers * EXPERTS)
                .map(|key| mx_entry(key, width))
                .collect(),
            pruned_provenance: None,
        }
    }

    #[test]
    fn validate_ernie55_mxfp4_geometry_uniform_and_ragged() {
        let full = mx_catalog(LAYERS - 1, LATENT);
        assert_eq!(
            validate_ernie55_mxfp4_geometry(&full).unwrap(),
            vec![2048; full.entries.len()]
        );
        let mut pack = mx_catalog(FIRST_DRAFT_PACK_LAYER + DRAFT_LAYERS, 160);
        let last = pack.entries.len() - 1;
        for (key, width) in [(0, 32), (1, 96), (2, 0), (last, 96)] {
            pack.entries[key] = mx_entry(key, width);
        }
        let widths = validate_ernie55_mxfp4_geometry(&pack).unwrap();
        assert_eq!(&widths[..4], &[32, 96, 0, 160]);
        assert_eq!(widths[last], 96);
    }

    #[test]
    fn validate_ernie55_mxfp4_geometry_rejects_invalid_sizes() {
        let mut pack = mx_catalog(LAYERS - 1, LATENT);
        let rejects = |pack: &PackCatalog| assert!(validate_ernie55_mxfp4_geometry(pack).is_err());
        for width in [16, 48, 161, LATENT + 32] {
            pack.entries[0] = mx_entry(0, width);
            rejects(&pack);
        }
        for c in 0..3 {
            pack.entries[0] = mx_entry(0, 96);
            pack.entries[0].components[c].len -= 1;
            rejects(&pack);
        }
        pack.entries[0] = mx_entry(0, 96);
        pack.entries[0].components[0].len -= 1;
        pack.entries[0].components[1].len -= 1;
        rejects(&pack);
        pack.entries[0] = mx_entry(0, 96);
        pack.entries[0].components[1].aligned_len += 4096;
        rejects(&pack);
        pack.entries[0] = mx_entry(0, 0);
        pack.entries[0].components[1] = mx_entry(0, 32).components[1];
        rejects(&pack);
        pack.entries[0] = mx_entry(0, LATENT);
        for stride in [0, 4096, EXPERT_COMPONENT_BYTES + 4096] {
            pack.max_strides[2] = stride;
            rejects(&pack);
        }
        pack.max_strides[2] = EXPERT_COMPONENT_BYTES;
        pack.version = PackVersion::V5Mxfp8;
        rejects(&pack);
        pack.version = PackVersion::V4Mxfp4;
        pack.experts_per_layer -= 1;
        rejects(&pack);
        rejects(&mx_catalog(LAYERS - 2, LATENT));
    }

    #[test]
    fn validate_ernie55_mxfp4_geometry_requires_top_k_live_including_draft() {
        let mut pack = mx_catalog(FIRST_DRAFT_PACK_LAYER + DRAFT_LAYERS, 160);
        let last = pack.entries.len() - EXPERTS;
        for key in last + TOP_K..pack.entries.len() {
            pack.entries[key] = mx_entry(key, 0);
        }
        assert!(validate_ernie55_mxfp4_geometry(&pack).is_ok());
        pack.entries[last] = mx_entry(last, 0);
        assert!(
            validate_ernie55_mxfp4_geometry(&pack)
                .unwrap_err()
                .to_string()
                .contains("layer 44")
        );
    }

    fn default_test_checkpoint_dir() -> std::path::PathBuf {
        std::env::var_os("M3TIS_ERNIE55_TEST_CHECKPOINT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                let home = std::path::PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
                let slim = home.join(".cache/m3tis/models/ERNIE-5.5-Flash-Preview-M3TiS-v2");
                if slim.is_dir() {
                    slim
                } else {
                    home.join(".cache/m3tis/models/ERNIE-5.5-Flash-Preview")
                }
            })
    }

    #[test]
    #[ignore = "requires ERNIE-5.5 checkpoint and GPU"]
    fn ernie55_checkpoint_reap_trace_dir() {
        use m3tis_format::reap::ReapTrace;

        let mut engine = checkpoint_engine(128);
        let prompt = [83093, 7, 19, 20, 83093];
        let request = GenerateRequest {
            prompt_tokens: &prompt,
            vision_spans: &[],
            max_tokens: 0,
            max_drafts: 0,
            conf_threshold: 0.,
            temperature: 0.,
            top_p: 1.,
            min_p: 0.,
            seed: 1,
            fwd_opts: ForwardOpts::default(),
        };
        let dir = std::env::temp_dir().join(format!(
            "ernie55-trace-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        engine.set_reap_trace_dir(Some(&dir)).unwrap();
        // A short prompt normally takes the decode path. Trace-only and trace+profile
        // must both record every row, even on a repeated prompt and at limit zero.
        for profile in [false, true] {
            engine.set_reap_calibration(profile).unwrap();
            let result = engine
                .generate_stream(&request, &mut |_| panic!("unexpected token"))
                .unwrap();
            assert_eq!(result.prefix_cached_tokens, 0);
            assert_eq!(engine.state.pos, prompt.len());
        }
        engine.set_reap_trace_dir(None).unwrap();
        let profile = engine.take_reap_profile().unwrap();
        assert_eq!(profile.total_tokens, prompt.len() as u64);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), LAYERS - 1);
        for layer in 0..LAYERS - 1 {
            let bytes = std::fs::read(dir.join(format!("layer_{layer:02}.bin"))).unwrap();
            let trace = ReapTrace::read(&bytes, layer).unwrap();
            assert_eq!((trace.lat, trace.topk), (LATENT, TOP_K));
            let n = prompt.len() * TOP_K;
            assert_eq!(trace.latent_in.len(), 2 * prompt.len() * LATENT);
            assert_eq!(trace.tags.len(), 2 * n);
            assert_eq!(trace.weights.len(), 2 * n);
            assert_eq!(&trace.tags[..n], &trace.tags[n..]);
            assert_eq!(&trace.weights[..n], &trace.weights[n..]);
            assert_eq!(
                &trace.latent_in[..prompt.len() * LATENT],
                &trace.latent_in[prompt.len() * LATENT..]
            );
            assert!(trace.latent_in.iter().any(|&v| v != 0));
            let mut counts = [0u64; EXPERTS];
            let mut mass = [0f64; EXPERTS];
            for (tags, weights) in trace.tags[..n]
                .chunks_exact(TOP_K)
                .zip(trace.weights.chunks_exact(TOP_K))
            {
                for (i, (&tag, &weight)) in tags.iter().zip(weights).enumerate() {
                    assert!(!tags[..i].contains(&tag));
                    assert!((0..EXPERTS as i32).contains(&tag) && weight.is_finite());
                    counts[tag as usize] += 1;
                    mass[tag as usize] += weight as f64;
                }
            }
            for id in 0..EXPERTS {
                let stats = profile.stats[layer * EXPERTS + id];
                assert_eq!(stats.count, counts[id]);
                assert_eq!(stats.weighted_freq_sum, mass[id]);
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn checkpoint_engine(max_ctx: usize) -> Ernie55Engine {
        let dir = default_test_checkpoint_dir();
        let opts = LoadOptions {
            max_ctx,
            vram_gib: Some(8.0),
            ram_gib: 8.0,
            weight_cache_dir: std::env::var_os("M3TIS_ERNIE55_TEST_WEIGHT_CACHE").map(Into::into),
            ..LoadOptions::default()
        };
        let ctx = CudaContext::new(0).unwrap();
        Ernie55Engine::load(&ctx, &dir, &dir.join("experts.m3tis"), &opts).unwrap()
    }

    #[test]
    #[ignore = "requires the full ERNIE-5.5 checkpoint, expert pack, and an RTX 3090"]
    fn ernie55_checkpoint_decode_rewind_is_lossless() {
        let mut engine = checkpoint_engine(512);
        engine.decode_graphs = decode_graph::DecodeGraphs::with_enabled(false);
        engine.forward_prefill(&[83093; C128 - 4]).unwrap();
        let rows = [7, 19, 20, 83093, 7, 83093, 19, 20];
        engine.forward_decode_rows(&rows, None).unwrap();
        let first =
            download::<u32>(&engine.stream, &engine.scratch.logits, rows.len() * VOCAB).unwrap();
        assert!(engine.state.try_rewind(C128 - 4));
        engine.decode_graphs = decode_graph::DecodeGraphs::with_enabled(true);
        engine.forward_decode_rows(&rows, None).unwrap();
        let replay =
            download::<u32>(&engine.stream, &engine.scratch.logits, rows.len() * VOCAB).unwrap();
        assert!(
            first.iter().zip(&replay).all(|(a, b)| a == b),
            "decode logits changed after crossing and rewinding a C128 block"
        );
        assert_eq!(engine.state.pos, C128 + 4);
    }

    #[test]
    #[ignore = "requires the full ERNIE-5.5 checkpoint, expert pack, and an RTX 3090"]
    fn ernie55_checkpoint_graph_dense_sparse_and_resident_logit_parity() {
        use self::prefix_cache::Snapshot;

        let mut engine = checkpoint_engine(2304);
        engine.fwd_opts.spec_prefetch_p = 0;
        let boundary = IDX_TOPK + SWA;
        engine.forward_prefill(&vec![83093; boundary - 4]).unwrap();
        let snapshot =
            Snapshot::capture(&engine.stream, &engine.state, engine.dspark.as_ref()).unwrap();
        let rows = [7, 19, 20, 83093];
        let pass = |engine: &mut Ernie55Engine, tokens| {
            engine.forward_decode_rows(tokens, None).unwrap();
            download::<u32>(&engine.stream, &engine.scratch.logits, tokens.len() * VOCAB).unwrap()
        };

        engine.decode_graphs = decode_graph::DecodeGraphs::with_enabled(false);
        let dense = pass(&mut engine, &rows);
        let sparse = pass(&mut engine, &rows);

        snapshot
            .restore(&engine.stream, &mut engine.state, engine.dspark.as_mut())
            .unwrap();
        engine.decode_graphs = decode_graph::DecodeGraphs::with_enabled(true);
        let experts: Vec<_> = (0..EXPERTS)
            .filter(|&key| engine.expert_inters[key] != 0)
            .collect();
        engine
            .pool
            .demand(&engine.stream, 0, EXPERTS, &experts)
            .unwrap();
        engine.stream.synchronize().unwrap();
        assert!(
            experts
                .iter()
                .all(|&key| engine.pool.vram_cache.peek(key).is_some())
        );
        assert_eq!(dense, pass(&mut engine, &rows));
        assert!(
            engine
                .decode_graphs
                .layer(rows.len(), 1)
                .unwrap()
                .resident
                .is_some()
        );
        assert_eq!(sparse, pass(&mut engine, &rows));
        assert_eq!(engine.state.pos, boundary + 4);
    }

    #[test]
    #[ignore = "requires the full ERNIE-5.5 checkpoint, expert pack, and an RTX 3090"]
    fn ernie55_checkpoint_batch_preserves_prefix_and_cancels_one_branch() {
        use crate::engine::BatchSeqSpec;

        let mut engine = checkpoint_engine(512);
        let prefix = [83093; C128 - 2];
        let spec = BatchSeqSpec {
            suffix_tokens: &[],
            max_tokens: 3,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 42,
        };
        let seqs = [
            BatchSeqSpec {
                max_tokens: 0,
                ..spec
            },
            BatchSeqSpec {
                suffix_tokens: &[7],
                ..spec
            },
            BatchSeqSpec {
                suffix_tokens: &[19, 20, 83093],
                ..spec
            },
            spec,
        ];
        let fwd_opts = ForwardOpts {
            spec_prefetch_p: 0,
            ..Default::default()
        };
        let request = SharedPrefixBatchRequest {
            shared_prefix_tokens: &prefix,
            shared_vision_spans: &[],
            seqs: &seqs,
            max_drafts: 0,
            conf_threshold: 0.0,
            fwd_opts,
        };
        let mut done = Vec::new();
        let batch = engine
            .generate_batch_shared_prefix(&request, &mut |event| match event {
                BatchEvent::Token { seq_idx, .. } => seq_idx != 1,
                BatchEvent::BranchDone { seq_idx, result } => {
                    if seq_idx == 1 {
                        assert_eq!(result.wave_prefill_tokens, 2);
                    }
                    done.push(seq_idx);
                    true
                }
            })
            .unwrap();
        assert_eq!(done.len(), seqs.len());
        assert_eq!(&done[..2], &[0, 1]);
        assert_eq!(batch.seqs[1].finish_reason, "stop");
        assert!(batch.seqs[1].generated_tokens.len() <= 1);
        assert!(batch.native_batched);
        assert_eq!(batch.wave_count, 1);
        assert_eq!(batch.prefill_tokens, prefix.len() + 4);
        assert_eq!(engine.state.prefix_tokens, prefix);
        assert_eq!(engine.dspark.as_ref().unwrap().pos, prefix.len());

        for idx in [2, 3] {
            let prompt = [prefix.as_slice(), seqs[idx].suffix_tokens].concat();
            let scalar = engine
                .generate_stream(
                    &GenerateRequest {
                        prompt_tokens: &prompt,
                        vision_spans: &[],
                        max_tokens: 3,
                        max_drafts: 0,
                        conf_threshold: 0.0,
                        temperature: 0.0,
                        top_p: 1.0,
                        min_p: 0.0,
                        seed: 42,
                        fwd_opts,
                    },
                    &mut |_| true,
                )
                .unwrap();
            assert_eq!(scalar.generated_tokens, batch.seqs[idx].generated_tokens);
            assert_eq!(scalar.prefix_cached_tokens, prefix.len());
        }
    }

    #[test]
    #[ignore = "requires the full ERNIE-5.5 checkpoint, expert pack, and an RTX 3090"]
    fn ernie55_checkpoint_fp8_vs_bf16_dense_kl() {
        let dir = default_test_checkpoint_dir();
        let tok = m3tis_format::tokenizer::BpeTokenizer::from_path(&dir).unwrap();
        let prompts = [
            (
                "paris",
                "<|ERNIE_MASK|><|ernie:im_start|>system\n<ernie:global_setting>\n</ernie:global_setting><|ernie:im_end|>\n<|ernie:im_start|>user\nWhat is the capital of France? Reply in one word.<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think></ernie:think>",
            ),
            (
                "count",
                "<|ERNIE_MASK|><|ernie:im_start|>system\n<ernie:global_setting>\n</ernie:global_setting><|ernie:im_end|>\n<|ernie:im_start|>user\nCount from 1 to 10 separated by commas, nothing else.<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think></ernie:think>",
            ),
            (
                "rust_fib",
                "<|ERNIE_MASK|><|ernie:im_start|>system\n<ernie:global_setting>\n</ernie:global_setting><|ernie:im_end|>\n<|ernie:im_start|>user\nWrite a short Rust function `fn fib(n: u64) -> u64` iteratively.<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think></ernie:think>",
            ),
            (
                "math_mul",
                "<|ERNIE_MASK|><|ernie:im_start|>system\n<ernie:global_setting>\n</ernie:global_setting><|ernie:im_end|>\n<|ernie:im_start|>user\nWhat is 17 * 23? Reply with just the number.<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think></ernie:think>",
            ),
            (
                "prose",
                "<|ERNIE_MASK|><|ernie:im_start|>system\n<ernie:global_setting>\n</ernie:global_setting><|ernie:im_end|>\n<|ernie:im_start|>user\nExplain in one sentence why the sky appears blue.<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think></ernie:think>",
            ),
        ];
        let encoded: Vec<(&str, Vec<i32>)> = prompts
            .iter()
            .map(|(name, text)| (*name, tok.encode(text)))
            .collect();

        // Two passes per prompt. The first only prefills, which dequantizes FP8 to BF16. The second
        // runs the last 17 tokens as 1, 8 and 8 decode rows on the native FP8 kernel.
        const DECODED: usize = 1 + 2 * DECODE_ROWS;
        let eval = |pack_dense_q4: bool, pack_head_q4: bool| -> [Vec<Vec<f32>>; 2] {
            let ctx = CudaContext::new(0).unwrap();
            let opts = LoadOptions {
                max_ctx: 256,
                max_chunk_rows: 64,
                prefill_batch: 64,
                pack_dense_q4,
                pack_head_q4,
                disable_drafter: true,
                vram_gib: None,
                vram_headroom_gib: 0.35,
                ram_gib: 8.0,
                prefix_cache_slots: 0,
                ..LoadOptions::default()
            };
            let want_fmt = if pack_dense_q4 { "fp8" } else { "bf16" };
            assert_eq!(
                dense_format(&opts),
                want_fmt,
                "unset M3TIS_ERNIE55_BF16_DENSE / M3TIS_ERNIE55_Q4_DENSE before running the FP8 KL gate"
            );
            let mut engine =
                Ernie55Engine::load(&ctx, &dir, &dir.join("experts.m3tis"), &opts).unwrap();
            let ls = engine.load_summary();
            eprintln!(
                "[kl-eval] dense={} head_q4={pack_head_q4} dense={:.1} MiB vram_slots={} load={:.2}s",
                dense_format(&opts),
                ls.dense_vram_mib,
                ls.vram_slots,
                ls.load_secs
            );
            [0, DECODED].map(|decoded| {
                let mut logits = Vec::with_capacity(encoded.len());
                for (_, ids) in &encoded {
                    let (prefill, decode) = ids.split_at(ids.len() - decoded);
                    assert!(prefill.len() > DECODE_ROWS && prefill.len() <= 64);
                    engine.state.reset();
                    engine.forward_prefill(prefill).unwrap();
                    if let Some((anchor, verify)) = decode.split_first() {
                        engine.forward_decode_rows(&[*anchor], None).unwrap();
                        for rows in verify.chunks(DECODE_ROWS) {
                            engine.forward_decode_rows(rows, None).unwrap();
                        }
                    }
                    logits.push(
                        download::<f32>(&engine.stream, &engine.state.last_logits, VOCAB).unwrap(),
                    );
                }
                logits
            })
        };

        let reference = eval(false, false);
        let native = eval(true, true);

        let log_softmax = |v: &[f32]| -> Vec<f64> {
            let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum: f64 = v.iter().map(|&x| ((x as f64) - m).exp()).sum();
            let lse = m + sum.ln();
            v.iter().map(|&x| (x as f64) - lse).collect()
        };
        let top1 = |v: &[f32]| {
            let (id, &value) = v
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            (id, value)
        };
        for ((path, reference), native) in ["prefill", "decode"].iter().zip(&reference).zip(&native)
        {
            let mut top1_matches = 0usize;
            let mut max_kl = 0.0f64;
            for (((name, _), want), got) in encoded.iter().zip(reference).zip(native) {
                let kl: f64 = log_softmax(want)
                    .iter()
                    .zip(log_softmax(got))
                    .map(|(&p, q)| {
                        if p.exp() > 0.0 {
                            p.exp() * (p - q)
                        } else {
                            0.0
                        }
                    })
                    .sum();
                let (want, got) = (top1(want), top1(got));
                top1_matches += usize::from(want.0 == got.0);
                max_kl = max_kl.max(kl);
                eprintln!(
                    "[kl-eval] {path:7} {name:10} bf16_top1={} ({:.4}) | fp8_top1={} ({:.4}) | KL(bf16||fp8+q4head)={kl:.6}",
                    want.0, want.1, got.0, got.1
                );
            }
            eprintln!(
                "[kl-eval] {path} SUMMARY: top1={top1_matches}/{} max_KL={max_kl:.6}",
                encoded.len()
            );
            assert_eq!(
                top1_matches,
                encoded.len(),
                "{path} top-1 diverged from BF16"
            );
            assert!(max_kl <= 0.001, "{path} KL {max_kl} against BF16");
        }
    }
}
