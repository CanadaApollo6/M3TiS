//! DeepSeek-V4 and V4.1 single-sequence inference.
pub mod config;
mod decode_graph;
pub mod engram;
mod engram_unicode;
mod layers;
mod prefix_cache;
mod state;
#[cfg(test)]
mod tests;
mod weights;
use self::{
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
pub use config::{DeepseekV4Config, Variant};
use m3tis_cache::{PoolStats, TieredExpertPool};
use m3tis_cuda::{CudaContext, CudaGraphExec, DeviceBuf, Stream, deepseek_v4_ops::Tensor};
use m3tis_format::{PackCatalog, reap::ReapProfile, safetensors::SafetensorsIndex};
use std::{error::Error, path::Path, sync::Arc, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const GIB: f64 = 1073741824.;
const MIB: f64 = 1048576.;
pub struct DeepseekV4Engine {
    graphs: Vec<Option<CudaGraphExec>>,
    graphs_enabled: bool,
    all_resident: bool,
    pub cfg: DeepseekV4Config,
    template: ChatTemplateKind,
    stream: Stream,
    kernels: Kernels,
    weights: Weights,
    state: State,
    pool: TieredExpertPool,
    scratch: Scratch,
    chunk_rows: usize,
    prefix_cache: PrefixCache,
    summary: LoadSummary,
    reap_profile: Option<ReapProfile>,
    ngram: FlatNgramIndex,
}
impl DeepseekV4Engine {
    fn validate(c: &DeepseekV4Config, cat: &PackCatalog, opts: &LoadOptions) -> Result<()> {
        opts.reject_weight_patch()?;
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
        c.check_pack(cat)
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
        weights::validate_headers(&c, st, src, active, &cat)?;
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
        let start = Instant::now();
        let raw = std::fs::read(dir.join("config.json"))?;
        let mut cfg = DeepseekV4Config::parse(&raw)?;
        let template = cfg.chat_template(dir)?;
        let meta = std::fs::metadata(pack)?;
        let cat = PackCatalog::open(pack)?;
        Self::validate(&cfg, &cat, opts)?;
        let prefill = if opts.prefill_batch == 0 {
            16
        } else {
            opts.prefill_batch
        };
        let chunk_rows = opts
            .max_chunk_rows
            .clamp(1, 256)
            .min(opts.max_ctx)
            .min(prefill);
        let stream = ctx.stream()?;
        let (before_dense, _) = ctx.mem_info()?;
        let kernels = Kernels::load(ctx, &cfg, chunk_rows)?;
        let weights = Weights::load(ctx, &stream, dir, &cfg, &cat, opts, &kernels)?;
        let (before_state, _) = ctx.mem_info()?;
        let state = State::new(ctx, &stream, &cfg, opts.max_ctx, &weights)?;
        let (free, _) = ctx.mem_info()?;
        let staging = cat.max_strides.iter().sum::<usize>() * cfg.topk;
        let vram = opts.vram_gib.unwrap_or_else(|| {
            ((free.saturating_sub(staging)) as f64 / GIB - opts.vram_headroom_gib.max(0.75)).max(0.)
        });
        let mut pool =
            TieredExpertPool::open(ctx, pack, vram, opts.ram_gib, opts.ram_policy, opts.sqpoll)?;
        let (prewarm_loaded, prewarm_ram_loaded, prewarm_secs) = if opts.prewarm_vram {
            pool.prewarm_vram_raw(&stream, opts.prewarm_cold, opts.prewarm_ram)?
        } else {
            (0, 0, 0.)
        };
        let all_resident = prewarm_loaded == cat.live_experts();
        let (vram_hot_slots, vram_cold_slots) = pool.vram_hot_cold_slots();
        let (ram_hot_slots, ram_cold_slots) = pool.ram_hot_cold_slots();
        let scratch = Scratch::new(ctx, &stream, &cfg, chunk_rows, opts.max_ctx, &pool)?;
        let prefix_cache = PrefixCache::new(opts, &raw, &weights, pack, &meta, &pool);
        let summary = LoadSummary {
            load_secs: start.elapsed().as_secs_f64(),
            dense_vram_mib: before_dense.saturating_sub(before_state) as f64 / MIB,
            drafter_vram_mib: 0.,
            state_vram_mib: before_state
                .saturating_sub(ctx.mem_info()?.0)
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
            graphs: (0..cfg.layers).map(|_| None).collect(),
            graphs_enabled: std::env::var("M3TIS_NO_GRAPH").as_deref() != Ok("1"),
            all_resident,
            cfg,
            template,
            stream,
            kernels,
            weights,
            state,
            pool,
            scratch,
            chunk_rows,
            prefix_cache,
            summary,
            reap_profile: None,
            ngram: FlatNgramIndex::new(),
        })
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
    fn prepare(&mut self, tokens: &[i32]) -> Result<prefix_cache::PrefixHit> {
        let hit = if self.reap_profile.is_some() {
            self.state.reset(&self.stream)?;
            Default::default()
        } else {
            self.prefix_cache
                .prepare(&self.stream, &self.cfg, &mut self.state, tokens)?
        };
        self.ingest(&tokens[hit.tokens..])?;
        if self.reap_profile.is_none()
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
        let hit = self.prepare(req.prompt_tokens)?;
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
        let lookup = greedy
            && !crate::ngram_index::ngram_disabled_from_env()
            && req.max_drafts > 0
            && self.chunk_rows > 1
            && self.reap_profile.is_none();
        self.ngram.clear();
        if lookup {
            self.ngram.extend_tokens(req.prompt_tokens)
        }
        'decode: while result.generated_tokens.len() < limit {
            let logits = self.last_logits_host()?;
            let token = if greedy {
                argmax(&logits)
            } else {
                crate::nemotron_h::sample_logits_host(
                    &logits,
                    req.temperature,
                    req.top_p,
                    req.min_p,
                    req.seed,
                    result.generated_tokens.len() as u64,
                )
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
            let want = req.max_drafts.min(self.chunk_rows - 1).min(remaining);
            let proposal = if lookup {
                self.ngram
                    .propose(token, want)
                    .filter(|p| p.is_standalone_accepted())
            } else {
                None
            };
            result.decode_steps += 1;
            if let Some(proposal) = proposal {
                let mut batch = vec![token];
                batch.extend_from_slice(&proposal.tokens);
                let verify = Instant::now();
                let matched = self.verify_lookup(&batch)?;
                let stats = &mut result.spec_stats;
                stats.rounds += 1;
                stats.total_drafted += proposal.tokens.len();
                stats.total_accepted += matched;
                stats.verify_secs += verify.elapsed().as_secs_f64();
                self.ngram.record_accepted(matched, true);
                self.ngram.extend_tokens(&batch[..=matched]);
                for &id in &proposal.tokens[..matched] {
                    result.generated_tokens.push(id);
                    if !on_token(id) {
                        result.finish_reason = "stop";
                        // A cancelled stream cannot retain unreported speculative tokens.
                        self.state.reset(&self.stream)?;
                        break 'decode;
                    }
                }
            } else {
                if lookup {
                    self.ngram.record_accepted(0, false);
                    self.ngram.push_token(token);
                }
                self.ingest(&[token])?;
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
    fn has_drafter(&self) -> bool {
        false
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
            vision: false,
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
            self.cfg.kind,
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
        if !req.vision_spans.is_empty() {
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
