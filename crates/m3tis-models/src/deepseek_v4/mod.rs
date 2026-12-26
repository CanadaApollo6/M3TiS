//! DeepSeek-V4 and V4.1 single-sequence inference.
pub mod config;
mod cpu_mxfp4;
mod decode_graph;
mod dspark;
use crate::vision::{self, EncodedImage, VisionEmbedSpan, VisionSpanKey, VisionSpec};
use m3tis_format::image::DecodedImage;
pub mod engram;
mod engram_unicode;
mod layers;
mod prefix_cache;
mod state;
#[cfg(test)]
mod tests;
mod weights;
use self::{
    cpu_mxfp4::CpuRoute,
    layers::{Kernels, Scratch},
    prefix_cache::PrefixCache,
    state::State,
    weights::Weights,
};
use crate::engine::{
    ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions, ModelArch,
};
use crate::glm53::{GenerateResult, LoadSummary};
use crate::ngram_index::FlatNgramIndex;
use crate::reflex::{NeuralReflex, ReflexProfile, reflex_enabled};
pub use config::{DeepseekV4Config, Variant, validate_mx_pack_geometry};
use m3tis_cache::{MxVram, PoolStats, TieredExpertPool};
use m3tis_cuda::{CudaContext, CudaGraphExec, DeviceBuf, Stream, deepseek_v4_ops::Tensor};
use m3tis_format::{PackCatalog, reap::ReapProfile, safetensors::SafetensorsIndex};
use std::{error::Error, path::Path, sync::Arc, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const GIB: f64 = 1073741824.;
const MIB: f64 = 1048576.;
struct TraceFiles {
    dir: std::path::PathBuf,
    files: std::collections::HashMap<usize, std::fs::File>,
}

pub struct DeepseekV4Engine {
    graphs: Vec<Option<CudaGraphExec>>,
    graphs_early_router: bool,
    ctx: Arc<CudaContext>,
    ckpt_dir: std::path::PathBuf,
    vision_spec: Option<VisionSpec>,
    dspark: Option<dspark::Dspark>,
    graphs_enabled: bool,
    all_resident: bool,
    pub cfg: DeepseekV4Config,
    template: ChatTemplateKind,
    stream: Stream,
    kernels: Kernels,
    weights: Weights,
    state: State,
    pool: TieredExpertPool,
    expert_inters: Vec<i32>,
    scratch: Scratch,
    wave: Option<layers::WaveIo>,
    head_batch: Option<layers::HeadBatch>,
    chunk_rows: usize,
    prefill_batch: usize,
    #[cfg(test)]
    layer_major_batches: Vec<usize>,
    /// Target layers run by [`Self::chunk`], including replays.
    #[cfg(test)]
    layer_dispatches: usize,
    prefix_cache: PrefixCache,
    summary: LoadSummary,
    reap_profile: Option<ReapProfile>,
    reap_traces: Option<TraceFiles>,
    ngram: FlatNgramIndex,
}
impl DeepseekV4Engine {
    fn validate(c: &DeepseekV4Config, cat: &PackCatalog, opts: &LoadOptions) -> Result<Vec<i32>> {
        opts.reject_weight_patch()?;
        crate::engine::validate_lora_arch(crate::engine::ModelArch::DeepseekV4, opts)?;
        if opts.max_ctx == 0 || opts.max_ctx > c.max_positions {
            return Err("invalid DeepSeek context length".into());
        }
        if c.kind == config::ExpertKind::Exl3 && (c.h % 128 != 0 || c.inter % 128 != 0) {
            return Err("EXL3 dimensions must be multiples of 128".into());
        }
        if opts.engram_dir.is_some() && c.engram.is_none() {
            return Err("checkpoint has no Engram layers".into());
        }
        if c.engram.as_ref().is_some_and(|e| e.head_dim != 256) {
            return Err("Engram requires head_dim=256".into());
        }
        c.pack_inters(cat)
    }
    pub(crate) fn preflight_cpu(
        dir: &Path,
        pack: &Path,
        opts: &LoadOptions,
        st: &SafetensorsIndex,
    ) -> Result<()> {
        let mut c = DeepseekV4Config::parse(&std::fs::read(dir.join("config.json"))?)?;
        c.chat_template(dir)?;
        let cat = PackCatalog::open(pack)?;
        Self::validate(&c, &cat, opts)?;
        let ext = opts
            .engram_dir
            .as_deref()
            .map(weights::external)
            .transpose()?;
        let src = ext.as_ref().unwrap_or(st);
        let active = ext.is_some() || weights::table_present(src);
        let vision = vision::detect_vision_spec_from_loaded(
            dir,
            &std::fs::read(dir.join("config.json"))?,
            st,
        )?;
        weights::validate_headers(&c, st, src, active, &cat, "layers", vision.is_some())?;
        weights::draft_geometry(&c, opts, dir, st)?;
        if active && let Some(layout) = &c.engram {
            engram::EngramHashTables::from_checkpoint(layout.clone(), dir, Some(c.vocab))
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    pub fn load(
        ctx: &Arc<CudaContext>,
        dir: &Path,
        pack: &Path,
        opts: &LoadOptions,
    ) -> Result<Self> {
        Self::load_with_settings(ctx, dir, pack, opts, |k| std::env::var(k).ok())
    }

    fn load_with_settings(
        ctx: &Arc<CudaContext>,
        dir: &Path,
        pack: &Path,
        opts: &LoadOptions,
        setting: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let start = Instant::now();
        // Each switch restores the previous path. Only the last one can change output bits: with it
        // on, BF16 projections in a verify batch round like serial decode instead of like prefill.
        let on = |key: &str| setting(key).as_deref() != Some("0");
        let fast_dense = on("M3TIS_DS4_FAST_DENSE");
        let batch_head = fast_dense && on("M3TIS_DS4_BATCH_HEAD");
        let early_router = on("M3TIS_DS4_EARLY_ROUTER");
        let no_replay = on("M3TIS_DS4_NO_REPLAY");
        let raw = std::fs::read(dir.join("config.json"))?;
        let mut cfg = DeepseekV4Config::parse(&raw)?;
        let template = cfg.chat_template(dir)?;
        let meta = std::fs::metadata(pack)?;
        let cat = PackCatalog::open(pack)?;
        let expert_inters = Self::validate(&cfg, &cat, opts)?;
        let mut st = SafetensorsIndex::open_dir(dir)?;
        let vision_spec = vision::detect_vision_spec_from_loaded(dir, &raw, &st)?;
        let draft_cfg = weights::draft_geometry(&cfg, opts, dir, &st)?;
        if draft_cfg.is_none() {
            cfg.dspark = None;
        }
        let tile_cap = if opts.prefill_batch == 0 {
            16
        } else {
            opts.prefill_batch
        }
        .min(opts.max_ctx);
        let chunk_rows = opts
            .max_chunk_rows
            .clamp(1, 256)
            .min(opts.max_ctx)
            .min(tile_cap)
            .max(
                cfg.dspark
                    .as_ref()
                    .map_or(1, |ds| (ds.block_size + 1).min(opts.max_ctx)),
            );
        let prefill_batch = if opts.prefill_batch == 0 {
            chunk_rows
        } else {
            tile_cap.max(chunk_rows)
        };
        let stream = ctx.stream()?;
        let (before_dense, _) = ctx.mem_info()?;
        let kernels = Kernels::load(ctx, &cfg, chunk_rows, opts, fast_dense)?;
        st.enable_content_digest();
        let weights = Weights::load(
            ctx,
            &stream,
            dir,
            &cfg,
            &cat,
            opts,
            &kernels,
            vision_spec.is_some(),
            &st,
        )?;
        let (before_state, _) = ctx.mem_info()?;
        let verify_rows = if no_replay { chunk_rows } else { 0 };
        let mut state = State::new(ctx, &stream, &cfg, opts.max_ctx, &weights, verify_rows)?;
        let before_draft = ctx.mem_info()?.0;
        let draft = if let Some(dc) = draft_cfg {
            let cat = PackCatalog::open(&dir.join(weights::DSPARK_PACK_NAME))?;
            dc.check_pack(&cat)?;
            let w = weights::DraftWeights::load(ctx, &stream, &st, &dc, &cat, opts, &kernels)?;
            state.draft = Some(dspark::DraftState::new(ctx, &stream, &dc)?);
            Some((dc, w, cat))
        } else {
            None
        };
        let (free, _) = ctx.mem_info()?;
        let staging = cat.max_strides.iter().sum::<usize>() * cfg.topk;
        let vram = opts.vram_gib.unwrap_or_else(|| {
            ((free.saturating_sub(staging)) as f64 / GIB - opts.vram_headroom_gib.max(0.75)).max(0.)
        });
        let mut ram = opts.ram_gib;
        let mut vram = vram;
        let dspark = if let Some((dc, w, cat)) = draft {
            let path = dir.join(weights::DSPARK_PACK_NAME);
            let stride = cat.max_strides.iter().sum::<usize>();
            let full = (cat.live_experts() + m3tis_cache::PF_STAGE_SLOTS) * stride;
            let reserve = |total: f64, pct: f64, cap: f64| {
                (full as f64 / GIB)
                    .min((total * pct).clamp(0.5, cap))
                    .min(total)
            };
            let dv = reserve(vram, 0.12, 2.);
            let dr = reserve(ram, 0.20, 8.);
            match TieredExpertPool::open_bounded(
                ctx,
                &path,
                dv,
                dr,
                opts.ram_policy,
                opts.sqpoll,
                1,
            ) {
                Ok(mut pool) => {
                    let draft_inters = dc.pack_inters(&pool.catalog)?;
                    let resident = if opts.prewarm_vram || dv * GIB >= full as f64 {
                        pool.prewarm_vram_raw(&stream, true, opts.prewarm_ram)?.0
                            == cat.live_experts()
                    } else {
                        false
                    };
                    ram -= dr;
                    vram -= dv;
                    Some(dspark::Dspark::new(
                        ctx,
                        &stream,
                        dc,
                        w,
                        pool,
                        draft_inters,
                        resident,
                        chunk_rows,
                        early_router,
                    )?)
                }
                Err(e)
                    if e.to_string().contains("bounded expert cache minimum required")
                        || e.to_string().contains("packed RAM budget") =>
                {
                    eprintln!(
                        "[deepseek_v4] DSpark disabled: expert cache budget too small ({e})"
                    );
                    drop(w);
                    state.draft = None;
                    if opts.vram_gib.is_none() {
                        let (free, _) = ctx.mem_info()?;
                        vram = ((free.saturating_sub(staging)) as f64 / GIB
                            - opts.vram_headroom_gib.max(0.75))
                            .max(0.);
                    }
                    None
                }
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        let draft_bytes = if dspark.is_some() {
            before_draft.saturating_sub(ctx.mem_info()?.0)
        } else {
            0
        };
        let packing = (cfg.pack_kind(&cat) != config::ExpertKind::Exl3
            && setting("M3TIS_PACKED_VRAM").as_deref() != Some("0"))
            .then_some(MxVram::DeepseekV4);
        let mut pool = TieredExpertPool::open_mx(
            ctx, pack, vram, ram, opts.ram_policy, opts.sqpoll, packing,
        )?;
        let (vram_hot_slots, vram_cold_slots) = pool.vram_hot_cold_slots();
        let (ram_hot_slots, ram_cold_slots) = pool.ram_hot_cold_slots();
        let (live_hot, live_cold) = pool.live_hot_cold_counts();
        let live_experts = live_hot + live_cold;
        let fits_all_vram = vram_hot_slots >= live_hot && vram_cold_slots >= live_cold;
        let fits_vram_plus_ram = !fits_all_vram && pool.fits_exclusive_vram_plus_ram();
        let do_prewarm_vram = opts.prewarm_vram || fits_vram_plus_ram || pool.vram_is_packed();
        let do_prewarm_cold = opts.prewarm_cold || fits_vram_plus_ram || pool.vram_is_packed();
        let do_prewarm_ram = (opts.prewarm_ram || fits_vram_plus_ram) && !fits_all_vram;
        let (prewarm_loaded, prewarm_ram_loaded, prewarm_secs) = if do_prewarm_vram {
            pool.prewarm_vram_raw(&stream, do_prewarm_cold, do_prewarm_ram)?
        } else {
            (0, 0, 0.)
        };
        if fits_vram_plus_ram
            && do_prewarm_cold
            && do_prewarm_ram
            && pool.all_experts_resident()
        {
            eprintln!(
                "[deepseek_v4] exclusive VRAM+RAM residency armed for {live_experts} live experts in {prewarm_secs:.2}s (VRAM={prewarm_loaded}, RAM={prewarm_ram_loaded}, ram_buckets={}, ram_slab_bytes={}, vram_packed={})",
                pool.ram_bucket_count(),
                pool.ram_slab_bytes(),
                pool.vram_is_packed(),
            );
        }
        let all_resident = prewarm_loaded == cat.live_experts();
        let scratch = Scratch::new(
            ctx,
            &stream,
            &cfg,
            chunk_rows,
            opts.max_ctx,
            &pool,
            &expert_inters,
        )?;
        let cpu_route = if !all_resident
            && cfg.pack_kind(&pool.catalog) == config::ExpertKind::Mxfp4
            && pool.all_experts_resident()
        {
            CpuRoute::new(ctx, &cfg, &setting)?
        } else {
            None
        };
        let wave = layers::WaveIo::new(ctx, &cfg, chunk_rows, cpu_route, early_router)?;
        let head_batch = if batch_head {
            layers::HeadBatch::new(ctx, &cfg, &weights.head, chunk_rows)?
        } else {
            None
        };
        let prefix_cache = PrefixCache::new(
            opts,
            &raw,
            &weights,
            pack,
            &meta,
            &pool,
            vision_spec.as_ref(),
            dspark.as_ref(),
            dir,
        );
        let summary = LoadSummary {
            load_secs: start.elapsed().as_secs_f64(),
            dense_vram_mib: before_dense.saturating_sub(before_state) as f64 / MIB,
            drafter_vram_mib: draft_bytes as f64 / MIB,
            state_vram_mib: before_state
                .saturating_sub(ctx.mem_info()?.0)
                .saturating_sub(draft_bytes)
                .saturating_sub(pool.expert_vram_bytes()) as f64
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
            ctx: ctx.clone(),
            ckpt_dir: dir.to_owned(),
            vision_spec,
            dspark,
            graphs: (0..cfg.layers).map(|_| None).collect(),
            graphs_early_router: false,
            graphs_enabled: std::env::var("M3TIS_NO_GRAPH").as_deref() != Ok("1"),
            all_resident,
            cfg,
            template,
            stream,
            kernels,
            weights,
            state,
            pool,
            expert_inters,
            scratch,
            wave,
            head_batch,
            chunk_rows,
            prefill_batch,
            #[cfg(test)]
            layer_major_batches: Vec::new(),
            #[cfg(test)]
            layer_dispatches: 0,
            prefix_cache,
            summary,
            reap_profile: None,
            reap_traces: None,
            ngram: FlatNgramIndex::new(),
        })
    }
    fn reap_active(&self) -> bool {
        self.reap_profile.is_some() || self.reap_traces.is_some()
    }
    fn reset_after_error(&mut self) {
        let _ = self.stream.synchronize();
        self.graphs.iter_mut().for_each(|g| *g = None);
        let _ = self.state.reset(&self.stream);
        self.ngram.clear()
    }
    fn validate_tokens(&self, tokens: &[i32]) -> Result<()> {
        if tokens.is_empty()
            || tokens.len() > self.max_ctx()
            || tokens.iter().any(|&id| id as usize >= self.cfg.vocab)
        {
            return Err("invalid DeepSeek prompt length or token".into());
        }
        Ok(())
    }
    pub fn forward_logits(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        self.validate_tokens(tokens)?;
        let result = self
            .state
            .reset(&self.stream)
            .and_then(|_| self.ingest(tokens))
            .and_then(|_| self.last_logits_host());
        if result.is_err() {
            self.reset_after_error()
        }
        result
    }
    pub fn last_logits_host(&self) -> Result<Vec<f32>> {
        if self.state.pos == 0 {
            return Err("no DeepSeek logits".into());
        }
        download(&self.stream, &self.state.last_logits, self.cfg.vocab)
    }
    #[cfg(test)]
    fn prepare(&mut self, tokens: &[i32]) -> Result<prefix_cache::PrefixHit> {
        self.prepare_prompt(tokens, &[])
    }
    fn prepare_prompt(
        &mut self,
        tokens: &[i32],
        spans: &[VisionEmbedSpan<'_>],
    ) -> Result<prefix_cache::PrefixHit> {
        let keys = spans
            .iter()
            .map(VisionSpanKey::from_span)
            .collect::<Vec<_>>();
        let reap_active = self.reap_active();
        let hit = if reap_active {
            self.state.reset(&self.stream)?;
            Default::default()
        } else {
            self.prefix_cache
                .prepare(&self.stream, &self.cfg, &mut self.state, tokens, &keys)?
        };
        self.ingest_with_vision(&tokens[hit.tokens..], spans)?;
        self.state.vision_spans = keys;
        if !reap_active
            && self.prefix_cache.enabled()
            && let Err(e) = self
                .prefix_cache
                .save(&self.stream, &self.cfg, &self.state, hit)
        {
            eprintln!("[deepseek_v4] prefix save failed: {e}")
        }
        Ok(hit)
    }
    fn generate(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult> {
        let start = Instant::now();
        let hit = self.prepare_prompt(req.prompt_tokens, req.vision_spans)?;
        let mut result = GenerateResult {
            prompt_tokens: req.prompt_tokens.len(),
            prefix_cached_tokens: hit.tokens,
            prefix_from_disk: hit.disk,
            prefill_secs: start.elapsed().as_secs_f64(),
            finish_reason: "length",
            ..Default::default()
        };
        let start = Instant::now();
        let limit = req.max_tokens.min(self.max_ctx() - self.state.pos);
        let greedy = crate::dice::is_effective_greedy(req.temperature, req.top_p);
        let reap_active = self.reap_active();
        let lookup = greedy
            && !crate::ngram_index::ngram_disabled_from_env()
            && req.max_drafts > 0
            && self.chunk_rows > 1
            && !reap_active;
        self.ngram.clear();
        if lookup {
            self.ngram.extend_tokens(req.prompt_tokens)
        }
        let adaptive = reflex_enabled(req.fwd_opts.adaptive_draft);
        let mut reflex = NeuralReflex::new(adaptive, req.max_drafts, ReflexProfile::MoEDSpark);
        let mut correction = None;
        'decode: while result.generated_tokens.len() < limit {
            let token = match correction.take() {
                Some(id) => id,
                None => sample_target(
                    &self.last_logits_host()?,
                    req,
                    result.generated_tokens.len(),
                ),
            };
            if self.cfg.eos_tokens.contains(&token) {
                result.finish_reason = "stop";
                break;
            }
            result.generated_tokens.push(token);
            if !on_token(token) {
                result.finish_reason = "stop";
                break;
            }
            let remaining = limit - result.generated_tokens.len();
            if remaining == 0 {
                break;
            }
            let avail = req.max_drafts.min(self.chunk_rows - 1).min(remaining);
            let proposal = if lookup && avail >= 2 {
                self.ngram
                    .propose(token, avail)
                    .filter(|p| p.is_standalone_accepted())
            } else {
                None
            };
            let copied = proposal.is_some();
            let (k, was_probe) = if !copied && avail > 0 && !reap_active && self.dspark.is_some() {
                reflex.choose_k(avail)
            } else {
                (0, false)
            };
            let mut round_start = None;
            let drafts = if let Some(p) = proposal {
                p.tokens
            } else if k > 0 {
                let t = Instant::now();
                let d = self.propose_block(token, k, req.conf_threshold)?;
                result.spec_stats.draft_secs += t.elapsed().as_secs_f64();
                round_start = adaptive.then_some(t);
                d
            } else {
                vec![]
            };
            // The anchor is consumed in both paths. Count only drafts reached before cancellation.
            result.decode_steps += 1;
            if !drafts.is_empty() {
                let mut batch = vec![token];
                batch.extend_from_slice(&drafts);
                let verify = Instant::now();
                let (matched, next) = self.verify_batch(
                    &batch,
                    (!greedy).then_some((req, result.generated_tokens.len())),
                )?;
                correction = next;
                let stats = &mut result.spec_stats;
                stats.rounds += 1;
                stats.total_drafted += drafts.len();
                stats.total_accepted += matched;
                stats.verify_secs += verify.elapsed().as_secs_f64();
                if let Some(t) = round_start {
                    reflex.observe_round(
                        drafts.len(),
                        matched,
                        t.elapsed().as_secs_f64() * 1000.0,
                        was_probe,
                        false,
                    );
                }
                if lookup {
                    self.ngram.record_accepted(matched, copied);
                    self.ngram.extend_tokens(&batch[..=matched]);
                }
                for &id in &drafts[..matched] {
                    result.generated_tokens.push(id);
                    if !on_token(id) {
                        result.finish_reason = "stop";
                        // A cancelled stream cannot retain unreported speculative tokens.
                        self.state.reset(&self.stream)?;
                        break 'decode;
                    }
                    if result.generated_tokens.len() < req.max_tokens {
                        result.decode_steps += 1;
                    }
                }
            } else {
                if lookup {
                    self.ngram.record_accepted(0, false);
                    self.ngram.push_token(token);
                }
                let serial = (adaptive && !copied && self.dspark.is_some()).then(Instant::now);
                self.ingest(&[token])?;
                if let Some(t) = serial {
                    reflex.observe_serial(t.elapsed().as_secs_f64() * 1000.0, was_probe);
                }
            }
        }
        result.decode_secs = start.elapsed().as_secs_f64();
        Ok(result)
    }
}
impl InferenceEngine for DeepseekV4Engine {
    fn arch(&self) -> ModelArch {
        ModelArch::DeepseekV4
    }
    fn chat_template(&self) -> ChatTemplateKind {
        self.template
    }
    fn load_summary(&self) -> &LoadSummary {
        &self.summary
    }
    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }
    fn vision_spec(&self) -> Option<VisionSpec> {
        self.vision_spec.clone()
    }
    fn encode_images(&mut self, images: &[DecodedImage]) -> Result<Vec<EncodedImage>> {
        let spec = self
            .vision_spec
            .as_ref()
            .ok_or("DeepSeek checkpoint has no vision tower")?;
        vision::encode_images_on_demand(
            spec,
            &self.ctx,
            &self.stream,
            &self.kernels.linear,
            None,
            &self.ckpt_dir,
            images,
        )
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
                .with_top_k(self.cfg.topk),
            );
        } else {
            self.reap_profile = None;
        }
        Ok(())
    }
    fn take_reap_profile(&mut self) -> Option<ReapProfile> {
        self.reap_profile.take()
    }
    fn health(&self) -> EngineHealth {
        EngineHealth {
            arch: self.arch().as_str(),
            pure_attention: false,
            drafter: self.has_drafter(),
            vision: self.vision_spec.is_some(),
            max_ctx: self.max_ctx(),
            vram_slots: self.summary.vram_slots,
            ram_slots: self.summary.ram_slots,
            vram_am_pinned: self.pool.vram_cache.protected_count(),
            ram_am_pinned: self.pool.ram_cache.protected_count(),
            address_protected_layers:
                m3tis_format::moe_guardrail::MoEAddressGuardrail::for_num_layers(self.cfg.layers)
                    .effective_protected_layers(&self.pool.catalog, 1),
        }
    }
    fn decode_settings(&self) -> Option<String> {
        Some(format!(
            "{:?} {:?}, Engram {}, chunk {}",
            self.cfg.variant,
            self.cfg.pack_kind(&self.pool.catalog),
            self.weights
                .store
                .as_ref()
                .map_or("off", |s| if s.uses_uring() { "io_uring" } else { "pread" }),
            self.chunk_rows
        ))
    }
    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((128821, 128822))
    }
    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult> {
        vision::validate_vision_spans(req.prompt_tokens.len(), self.cfg.h, req.vision_spans)?;
        if !req.vision_spans.is_empty() && self.vision_spec.is_none() {
            return Err("DeepSeek V4 requires a text prompt".into());
        }
        self.validate_tokens(req.prompt_tokens)?;
        let result = self.generate(req, on_token);
        if result.is_err() {
            self.reset_after_error()
        }
        result
    }
}
fn sample_target(logits: &[f32], req: &GenerateRequest<'_>, step: usize) -> i32 {
    if crate::dice::is_effective_greedy(req.temperature, req.top_p) {
        argmax(logits)
    } else {
        crate::nemotron_h::sample_logits_host(
            logits,
            req.temperature,
            req.top_p,
            req.min_p,
            req.seed,
            step as u64,
        )
    }
}
fn argmax(logits: &[f32]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .unwrap()
        .0 as i32
}
fn upload<T>(stream: &Stream, buf: &DeviceBuf, data: &[T]) -> Result<()> {
    let bytes = std::mem::size_of_val(data);
    if bytes > buf.len() {
        return Err("DeepSeek upload exceeds device buffer".into());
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
        return Err("DeepSeek download exceeds device buffer".into());
    }
    // The callers use integer and floating-point types with no invalid bit patterns.
    unsafe { stream.dtoh_async(data.as_mut_ptr().cast(), buf.at(offset), bytes)? };
    stream.synchronize()?;
    Ok(data)
}
