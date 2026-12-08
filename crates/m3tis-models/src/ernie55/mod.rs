//! ERNIE-5.5 Flash Preview inference with C128, MLA-DSA and native MXFP4 experts.

mod config;
mod dspark;
mod layers;
mod state;
mod weight_cache;
mod weights;

use self::config::*;
use self::dspark::{Dspark, verify_sample};
use self::layers::{RouteIo, Scratch};
use self::state::Ernie55State;
use self::weights::{Ernie55Weights, WeightLoader};
use crate::engine::{
    ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions, ModelArch,
};
use crate::glm53::{ForwardOpts, GenerateResult, LoadSummary};
use m3tis_cache::{PoolStats, TieredExpertPool};
use m3tis_cuda::dflash_gen::DFlashGenKernels;
use m3tis_cuda::ernie55_ops::Ernie55Ops;
use m3tis_cuda::glm_ops::GlmOpsKernels;
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::nvfp4_moe::Nvfp4MoeKernels;
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use m3tis_format::{PackCatalog, PackVersion};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub use config::PREFILL_BATCH;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const EOS: [i32; 2] = [2, 8];
const EXPERT_COMPONENT_BYTES: usize = LATENT * LATENT / 2 + LATENT * LATENT / 32;
const GIB: f64 = (1u64 << 30) as f64;
const MIB: f64 = (1u64 << 20) as f64;

pub struct Ernie55Engine {
    pub(crate) cfg: Ernie55Config,
    pub(crate) stream: Stream,
    pub(crate) ops: Ernie55Ops,
    pub(crate) glm: GlmOpsKernels,
    pub(crate) linear: LinearKernels,
    add: DFlashGenKernels,
    nv: Nvfp4MoeKernels,
    pub(crate) weights: Ernie55Weights,
    pub(crate) state: Ernie55State,
    pub(crate) pool: TieredExpertPool,
    scratch: Scratch,
    dspark: Option<Dspark>,
    route_io: RouteIo,
    fwd_opts: ForwardOpts,
    prefill_batch: usize,
    chunk_rows: usize,
    prefix_cache: bool,
    summary: LoadSummary,
}

impl Ernie55Engine {
    pub fn load(
        ctx: &Arc<CudaContext>,
        dir: &Path,
        pack: &Path,
        opts: &LoadOptions,
    ) -> Result<Self> {
        let start = Instant::now();
        let raw_config = std::fs::read(dir.join("config.json"))?;
        let cfg = Ernie55Config::parse(&raw_config)?;
        let catalog = PackCatalog::open(pack)?;
        if catalog.version != PackVersion::V4Mxfp4
            || catalog.layers < LAYERS - 1
            || catalog.experts_per_layer != EXPERTS
            || catalog.max_strides != [EXPERT_COMPONENT_BYTES.next_multiple_of(4096); 3]
            || catalog
                .entries
                .iter()
                .flat_map(|entry| entry.components)
                .any(|part| part.len != EXPERT_COMPONENT_BYTES)
        {
            return Err("ERNIE-5.5 requires a native MXFP4 pack with at least 42 layers of 512 2048×2048 experts".into());
        }
        let chunk_rows = opts.max_chunk_rows.clamp(1, PREFILL_ROWS).min(opts.max_ctx);
        let stream = ctx.stream()?;
        let ops = Ernie55Ops::load(ctx)?;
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
        let (before_state, _) = ctx.mem_info()?;
        let state = Ernie55State::new(ctx, &stream, &cfg, opts.max_ctx)?;
        let dspark = weights
            .dspark
            .as_ref()
            .map(|_| Dspark::new(ctx))
            .transpose()?;
        let micro = chunk_rows.max(DECODE_ROWS.min(opts.max_ctx));
        let mut prefill_batch = opts.prefill_batch.max(chunk_rows).min(opts.max_ctx);
        let requested = prefill_batch;
        let scratch = loop {
            let attempt = Scratch::new(ctx, opts.max_ctx, micro, prefill_batch.max(micro));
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
        let route_io = RouteIo::new(ctx, prefill_batch.max(micro), catalog.layers)?;
        let (free, _) = ctx.mem_info()?;
        let draft_weights = weights.dspark.as_ref().map_or(0, |w| w.vram_bytes);
        let draft_state = dspark.as_ref().map_or(0, Dspark::vram_bytes);
        let vram = opts.vram_gib.unwrap_or_else(|| {
            (free as f64 / GIB - opts.vram_headroom_gib.max(700.0 * MIB / GIB)).max(0.0)
        });
        let mut pool =
            TieredExpertPool::open(ctx, pack, vram, opts.ram_gib, opts.ram_policy, opts.sqpoll)?;
        let (prewarm_loaded, prewarm_ram_loaded, prewarm_secs) = if opts.prewarm_vram {
            pool.prewarm_vram_raw(&stream, opts.prewarm_cold, opts.prewarm_ram)?
        } else {
            (0, 0, 0.0)
        };
        let (vram_hot_slots, vram_cold_slots) = pool.vram_hot_cold_slots();
        let (ram_hot_slots, ram_cold_slots) = pool.ram_hot_cold_slots();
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
            cfg,
            stream,
            ops,
            glm,
            linear,
            add,
            nv,
            weights,
            state,
            pool,
            scratch,
            dspark,
            route_io,
            fwd_opts: ForwardOpts::default(),
            prefill_batch,
            chunk_rows,
            prefix_cache: opts.prefix_cache_slots != 0,
            summary,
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
    fn health(&self) -> EngineHealth {
        EngineHealth {
            arch: self.arch().as_str(),
            drafter: self.has_drafter(),
            vision: false,
            max_ctx: self.max_ctx(),
            vram_slots: self.summary.vram_slots,
            ram_slots: self.summary.ram_slots,
            vram_am_pinned: self.pool.vram_cache.protected_count(),
            ram_am_pinned: self.pool.ram_cache.protected_count(),
        }
    }
    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((19, 20))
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
        if limit == 0 {
            return Ok(result);
        }
        self.apply_forward_options(req.fwd_opts);
        let start = Instant::now();
        let mut cached = if self.prefix_cache {
            self.state.reuse_prefix(prompt)
        } else {
            self.state.reset();
            0
        };
        if let Some(draft) = &mut self.dspark
            && !draft.rewind(cached, prompt.len())
        {
            self.state.reset();
            draft.reset();
            cached = 0;
        }
        let generation =
            self.generate_from_prefix(prompt, cached, req, limit, start, on_token, &mut result);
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
    fn generate_from_prefix(
        &mut self,
        prompt: &[i32],
        cached: usize,
        req: &GenerateRequest<'_>,
        limit: usize,
        start: Instant,
        on_token: &mut dyn FnMut(i32) -> bool,
        result: &mut GenerateResult,
    ) -> Result<()> {
        self.forward_prefill(&prompt[cached..])?;
        self.stream.synchronize()?;
        result.prefix_cached_tokens = cached;
        result.prefill_secs = start.elapsed().as_secs_f64();
        if std::env::var_os("M3TIS_ERNIE55_TRACE_LOGITS").is_some() {
            let scores = download::<f32>(&self.stream, &self.state.last_logits, VOCAB)?;
            let mut top: Vec<_> = scores.into_iter().enumerate().collect();
            top.select_nth_unstable_by(5, |a, b| b.1.total_cmp(&a.1));
            top[..5].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("[ernie55] first top5: {:?}", &top[..5]);
        }
        let mut rng = if req.seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            req.seed
        };
        let start = Instant::now();
        let mut anchor = self.sample(req.temperature, req.top_p, &mut rng)?;
        while emit(anchor, result, on_token) && result.generated_tokens.len() < limit {
            let pos = self.state.pos;
            let want = self.weights.dspark.as_ref().map_or(0, |w| {
                if pos + w.cfg.block_size > self.max_ctx() {
                    return 0;
                }
                // Make room for the anchor and any mismatch or bonus token.
                req.max_drafts
                    .min(w.cfg.block_size)
                    .min(limit - result.generated_tokens.len())
            });
            if want == 0 {
                self.forward_decode_rows(&[anchor], None)?;
                self.ingest_draft(pos, 1)?;
                result.decode_steps += 1;
                anchor = self.sample(req.temperature, req.top_p, &mut rng)?;
                continue;
            }

            let t = Instant::now();
            let proposal = self.propose_block(anchor, want, req)?;
            result.spec_stats.draft_secs += t.elapsed().as_secs_f64();
            result.spec_stats.rounds += 1;
            result.spec_stats.total_drafted += proposal.tokens.len();
            let mut verify = Vec::with_capacity(proposal.tokens.len() + 1);
            verify.push(anchor);
            verify.extend_from_slice(&proposal.tokens);

            let t = Instant::now();
            let rows = self.forward_decode_rows(&verify, Some(&proposal.cumulative))?;
            result.decode_steps += 1;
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
                accepted += result.generated_tokens.len() - emitted_before;
                if !continue_generation || result.generated_tokens.len() == limit {
                    stopped = true;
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
            if committed < rows {
                if !self.state.try_rewind(pos + committed) {
                    return Err("ERNIE-5.5 could not retain the verified prefix".into());
                }
                self.keep_logits(committed - 1)?;
            }
            self.ingest_draft(pos, committed)?;
            self.stream.synchronize()?;
            result.spec_stats.total_accepted += accepted;
            result.spec_stats.commit_secs += t.elapsed().as_secs_f64();
            if stopped {
                break;
            }
        }
        result.decode_secs = start.elapsed().as_secs_f64();
        Ok(())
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

    #[test]
    #[ignore = "requires the full ERNIE-5.5 checkpoint, expert pack, and an RTX 3090"]
    fn ernie55_checkpoint_decode_rewind_is_lossless() {
        let dir = std::env::var_os("M3TIS_ERNIE55_TEST_CHECKPOINT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(&std::env::var_os("HOME").unwrap_or_default())
                    .join(".cache/m3tis/models/ERNIE-5.5-Flash-Preview")
            });
        let opts = LoadOptions {
            max_ctx: 512,
            vram_gib: Some(8.0),
            ram_gib: 4.0,
            weight_cache_dir: std::env::var_os("M3TIS_ERNIE55_TEST_WEIGHT_CACHE").map(Into::into),
            ..LoadOptions::default()
        };
        let ctx = CudaContext::new(0).unwrap();
        let mut engine =
            Ernie55Engine::load(&ctx, &dir, &dir.join("experts.m3tis"), &opts).unwrap();
        engine.forward_prefill(&[83093; C128 - 4]).unwrap();
        let rows = [7, 19, 20, 83093, 7, 83093, 19, 20];
        engine.forward_decode_rows(&rows, None).unwrap();
        let first =
            download::<u32>(&engine.stream, &engine.scratch.logits, rows.len() * VOCAB).unwrap();
        assert!(engine.state.try_rewind(C128 - 4));
        engine.forward_decode_rows(&rows, None).unwrap();
        let replay =
            download::<u32>(&engine.stream, &engine.scratch.logits, rows.len() * VOCAB).unwrap();
        assert!(
            first.iter().zip(&replay).all(|(a, b)| a == b),
            "decode logits changed after crossing and rewinding a C128 block"
        );
        assert_eq!(engine.state.pos, C128 + 4);
    }
}
