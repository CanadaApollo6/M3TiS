use super::{
    EOS, Ernie55Engine, Ernie55State, GenerateRequest, GenerateResult, InferenceEngine, Result,
    config::*,
    prefix_cache::{PrefixHit, Snapshot},
    state::{HcaState, LayerState, MlaState, PARTIAL_BANKS},
};
use crate::engine::{
    BatchEvent, BatchSeqResult, BatchSeqSpec, MAX_SHARED_PREFIX_BATCH, SharedPrefixBatchRequest,
    SharedPrefixBatchResult, WaveAllocOutcome, aggregate_batch_metrics,
    alloc_wave_with_oom_backoff, pool_stats_delta,
};
use m3tis_cache::PoolStats;
use m3tis_cuda::{CudaContext, Stream};
use std::sync::Arc;
use std::time::Instant;

pub(super) struct BranchCache {
    pub(super) pos: usize,
    pub(super) layers: Vec<LayerState>,
}

impl BranchCache {
    fn new(ctx: &Arc<CudaContext>, shared: &Ernie55State, steps: usize) -> Result<Self> {
        let end = shared.pos + steps;
        let partial = || ctx.alloc_device(C128 * KV_RANK * 4);
        let mut layers = Vec::with_capacity(LAYERS);
        for layer in &shared.layers {
            layers.push(match layer {
                LayerState::Hca(_) => LayerState::Hca(HcaState {
                    comp_kv_cache: (end >= C128)
                        .then(|| ctx.alloc_device(end / C128 * KV_RANK * 2))
                        .transpose()?,
                    swa_kv_cache: ctx.alloc_device(SWA_RING * KV_RANK * 2)?,
                    partial_kv: [partial()?, partial()?],
                    partial_score: [partial()?, partial()?],
                }),
                LayerState::Mla(_) => LayerState::Mla(MlaState {
                    mla_cache: ctx.alloc_device(steps * MLA_STRIDE * 2)?,
                    idx_k_cache: ctx.alloc_device(steps * IDX_DIM * 2)?,
                }),
            });
        }
        Ok(Self {
            layers,
            pos: shared.pos,
        })
    }

    fn seed(&self, stream: &Stream, shared: &Ernie55State) -> Result<()> {
        let nc = shared.pos / C128;
        let rem = shared.pos % C128;
        let swa_rows = shared.pos.min(SWA);
        let first = (shared.pos - swa_rows) % SWA_RING;
        let before_wrap = swa_rows.min(SWA_RING - first);
        let copy = |dst: &m3tis_cuda::DeviceBuf, src: &m3tis_cuda::DeviceBuf, offset, bytes| {
            if bytes != 0 {
                stream.dtod_async(dst.at(offset), src.at(offset), bytes)?;
            }
            Ok::<_, m3tis_cuda::CudaError>(())
        };
        for (dst, src) in self.layers.iter().zip(&shared.layers) {
            if let (LayerState::Hca(dst), LayerState::Hca(src)) = (dst, src) {
                if let (Some(dst_comp), Some(src_comp)) = (&dst.comp_kv_cache, &src.comp_kv_cache) {
                    copy(dst_comp, src_comp, 0, nc * KV_RANK * 2)?;
                }
                if dst.comp_kv_cache.is_some() && rem != 0 {
                    let bank = nc % PARTIAL_BANKS;
                    copy(
                        &dst.partial_kv[bank],
                        &src.partial_kv[bank],
                        0,
                        rem * KV_RANK * 4,
                    )?;
                    copy(
                        &dst.partial_score[bank],
                        &src.partial_score[bank],
                        0,
                        rem * KV_RANK * 4,
                    )?;
                }
                copy(
                    &dst.swa_kv_cache,
                    &src.swa_kv_cache,
                    first * KV_RANK * 2,
                    before_wrap * KV_RANK * 2,
                )?;
                copy(
                    &dst.swa_kv_cache,
                    &src.swa_kv_cache,
                    0,
                    (swa_rows - before_wrap) * KV_RANK * 2,
                )?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct SharedPrefill {
    hit: PrefixHit,
    tokens: usize,
    secs: f64,
    pool_delta: PoolStats,
}

impl SharedPrefill {
    fn result(self, prompt_tokens: usize) -> BatchSeqResult {
        BatchSeqResult {
            generated_tokens: Vec::new(),
            finish_reason: "length",
            prompt_tokens,
            prefix_cached_tokens: self.hit.tokens,
            prefix_from_disk: self.hit.disk,
            executed_steps: 0,
            shared_prefill_tokens: self.tokens,
            shared_prefill_secs: self.secs,
            shared_prefill_cached_tokens: (self.tokens != 0).then_some(self.hit.tokens),
            shared_prefill_pool_delta: self.pool_delta,
            wave_prefill_tokens: 0,
            wave_prefill_secs: 0.0,
            scalar_prefill_tokens: 0,
            scalar_prefill_secs: 0.0,
            decode_secs: 0.0,
            spec_stats: Default::default(),
            wave_id: 0,
            pool_stats_start: PoolStats::default(),
            pool_stats: PoolStats::default(),
            native_batched: false,
        }
    }
}

struct Branch<'a> {
    idx: usize,
    spec: BatchSeqSpec<'a>,
    limit: usize,
    rng: u64,
    cache: BranchCache,
    next: Option<i32>,
    result: BatchSeqResult,
}

impl Branch<'_> {
    fn emit(&mut self, token: i32, on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool) -> bool {
        let stopped = EOS.contains(&token) || {
            self.result.generated_tokens.push(token);
            !on_event(BatchEvent::Token {
                seq_idx: self.idx,
                token,
            })
        };
        if stopped || self.result.generated_tokens.len() == self.limit {
            self.result.finish_reason = if stopped { "stop" } else { "length" };
            return false;
        }
        self.next = Some(token);
        true
    }

    fn complete(
        &mut self,
        stats: PoolStats,
        results: &mut [Option<BatchSeqResult>],
        on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool,
    ) {
        self.result.pool_stats = stats;
        on_event(BatchEvent::BranchDone {
            seq_idx: self.idx,
            result: &self.result,
        });
        results[self.idx] = Some(self.result.clone());
    }
}

impl Ernie55Engine {
    pub(super) fn generate_shared_batch(
        &mut self,
        req: &SharedPrefixBatchRequest<'_>,
        on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool,
    ) -> Result<SharedPrefixBatchResult> {
        let prefix = req.shared_prefix_tokens;
        if req.seqs.is_empty() {
            return Err("empty shared-prefix batch request".into());
        }
        if prefix.is_empty() {
            return Err("empty shared_prefix_tokens".into());
        }
        if !req.shared_vision_spans.is_empty() {
            return Err("ERNIE-5.5 Flash Preview requires a text prompt".into());
        }
        let valid = |tokens: &[i32]| tokens.iter().all(|&id| (0..VOCAB as i32).contains(&id));
        if !valid(prefix) {
            return Err("invalid ERNIE-5.5 shared-prefix token ID".into());
        }
        let max_ctx = self.max_ctx();
        let mut results = vec![None; req.seqs.len()];
        let mut work = Vec::with_capacity(req.seqs.len());
        for (idx, spec) in req.seqs.iter().enumerate() {
            let prompt = prefix.len().saturating_add(spec.suffix_tokens.len());
            if prompt > max_ctx {
                return Err(
                    format!("branch {idx} prompt length {prompt} > max_ctx {max_ctx}").into(),
                );
            }
            if !valid(spec.suffix_tokens) {
                return Err(format!("invalid ERNIE-5.5 token ID in branch {idx}").into());
            }
            let limit = spec.max_tokens.min(max_ctx - prompt);
            if limit == 0 {
                results[idx] = Some(SharedPrefill::default().result(prompt));
            } else {
                work.push((idx, limit));
            }
        }
        for (seq_idx, result) in results.iter().enumerate() {
            if let Some(result) = result {
                on_event(BatchEvent::BranchDone { seq_idx, result });
            }
        }
        self.apply_forward_options(req.fwd_opts);
        let mut waves = 0;
        if !work.is_empty() {
            let prefill = self.prefill_batch_prefix(prefix)?;
            let mut fallback = None;
            let mut remaining = work.as_slice();
            let mut cap = MAX_SHARED_PREFIX_BATCH;
            while !remaining.is_empty() {
                waves += 1;
                let alloc = alloc_wave_with_oom_backoff(cap.min(remaining.len()), |count| {
                    remaining[..count]
                        .iter()
                        .map(|&(idx, limit)| {
                            let spec = req.seqs[idx];
                            let steps = (spec.suffix_tokens.len() + limit - 1).max(1);
                            Ok(Branch {
                                idx,
                                spec,
                                limit,
                                rng: super::seed_or_default(spec.seed),
                                cache: BranchCache::new(&self.ctx, &self.state, steps)?,
                                next: None,
                                result: prefill.result(prefix.len() + spec.suffix_tokens.len()),
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                })?;
                let count = match alloc {
                    WaveAllocOutcome::Allocated { mut ws, wave_b } => {
                        cap = wave_b;
                        let run = self.run_native_wave(&mut ws, waves, &mut results, on_event);
                        if run.is_err() {
                            let _ = self.stream.synchronize();
                        }
                        run?;
                        wave_b
                    }
                    WaveAllocOutcome::FallbackScalar => {
                        cap = 1;
                        let (idx, limit) = remaining[0];
                        let snapshot = match &fallback {
                            Some(snapshot) => snapshot,
                            None => fallback.insert(Snapshot::capture(
                                &self.stream,
                                &self.state,
                                self.dspark.as_ref(),
                            )?),
                        };
                        let result =
                            self.run_scalar_branch(req, prefill, idx, limit, waves, on_event);
                        let restored =
                            snapshot.restore(&self.stream, &mut self.state, self.dspark.as_mut());
                        if restored.is_err() {
                            self.state.reset();
                            if let Some(draft) = &mut self.dspark {
                                draft.reset();
                            }
                        }
                        results[idx] = Some(result?);
                        restored?;
                        1
                    }
                };
                remaining = &remaining[count..];
            }
        }
        let seqs: Vec<_> = results
            .into_iter()
            .map(|result| result.expect("completed branch"))
            .collect();
        let agg = aggregate_batch_metrics(&seqs);
        Ok(SharedPrefixBatchResult {
            seqs,
            shared_prefix_tokens: prefix.len(),
            prefill_tokens: agg.prefill_tokens,
            prefix_cached_tokens: agg.prefix_cached_tokens,
            prefix_from_disk: agg.prefix_from_disk,
            prefill_secs: agg.prefill_secs,
            decode_secs: agg.decode_secs,
            native_batched: agg.native_batched,
            wave_count: waves,
        })
    }

    fn prefill_batch_prefix(&mut self, prefix: &[i32]) -> Result<SharedPrefill> {
        let pool_start = self.pool.stats;
        let start = Instant::now();
        let hit = match self.prepare_prefix(prefix) {
            Ok(hit) => hit,
            Err(err) => {
                let _ = self.stream.synchronize();
                self.state.reset();
                if let Some(draft) = &mut self.dspark {
                    draft.reset();
                }
                return Err(err);
            }
        };
        if let Err(err) = self
            .forward_prefill(&prefix[hit.tokens..])
            .and_then(|()| Ok(self.stream.synchronize()?))
        {
            let _ = self.stream.synchronize();
            self.state.reset();
            if let Some(draft) = &mut self.dspark {
                draft.reset();
            }
            return Err(err);
        }
        let prefill = SharedPrefill {
            hit,
            tokens: prefix.len(),
            secs: start.elapsed().as_secs_f64(),
            pool_delta: pool_stats_delta(self.pool.stats, pool_start),
        };
        self.save_prefix(hit)?;
        Ok(prefill)
    }

    fn run_native_wave(
        &mut self,
        wave: &mut Vec<Branch<'_>>,
        wave_id: usize,
        results: &mut [Option<BatchSeqResult>],
        on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool,
    ) -> Result<()> {
        let pool_start = self.pool.stats;
        let start = Instant::now();
        let prefix = self.state.pos;
        let has_suffix = wave
            .iter()
            .any(|branch| !branch.spec.suffix_tokens.is_empty());
        for branch in wave.iter_mut() {
            branch.cache.seed(&self.stream, &self.state)?;
            branch.result.wave_id = wave_id;
            branch.result.pool_stats_start = pool_start;
            branch.result.native_batched = true;
        }
        for branch in wave
            .iter_mut()
            .filter(|branch| branch.spec.suffix_tokens.is_empty())
        {
            let token = self.sample(branch.spec.temperature, branch.spec.top_p, &mut branch.rng)?;
            if !branch.emit(token, on_event) {
                if has_suffix {
                    branch.result.wave_prefill_secs = start.elapsed().as_secs_f64();
                } else {
                    branch.result.decode_secs = start.elapsed().as_secs_f64();
                }
                branch.complete(self.pool.stats, results, on_event);
            }
        }
        wave.retain(|branch| results[branch.idx].is_none());

        let mut suffix_rows = 0;
        loop {
            let mut ready = Vec::with_capacity(wave.len());
            let mut tokens = Vec::with_capacity(wave.len());
            for branch in wave.iter_mut() {
                if let Some(&token) = branch.spec.suffix_tokens.get(branch.cache.pos - prefix) {
                    ready.push(branch);
                    tokens.push(token);
                }
            }
            if ready.is_empty() {
                break;
            }
            suffix_rows += tokens.len();
            let mut caches: Vec<_> = ready.iter_mut().map(|branch| &mut branch.cache).collect();
            self.forward_batch_rows(&mut caches, &tokens)?;
            for (row, branch) in ready.into_iter().enumerate() {
                if branch.cache.pos - prefix == branch.spec.suffix_tokens.len() {
                    let token = self.sample_from(
                        &self.scratch.logits,
                        row,
                        branch.spec.temperature,
                        branch.spec.top_p,
                        &mut branch.rng,
                    )?;
                    if !branch.emit(token, on_event) {
                        branch.result.wave_prefill_tokens = suffix_rows;
                        branch.result.wave_prefill_secs = start.elapsed().as_secs_f64();
                        branch.complete(self.pool.stats, results, on_event);
                    }
                }
            }
            wave.retain(|branch| results[branch.idx].is_none());
        }
        let decode_start = if has_suffix { Instant::now() } else { start };
        for branch in wave.iter_mut() {
            branch.result.wave_prefill_tokens = suffix_rows;
            if has_suffix {
                branch.result.wave_prefill_secs = decode_start.duration_since(start).as_secs_f64();
            }
        }
        while !wave.is_empty() {
            let tokens: Vec<_> = wave
                .iter()
                .map(|branch| branch.next.expect("sampled branch"))
                .collect();
            let mut caches: Vec<_> = wave.iter_mut().map(|branch| &mut branch.cache).collect();
            self.forward_batch_rows(&mut caches, &tokens)?;
            for (row, branch) in wave.iter_mut().enumerate() {
                branch.result.executed_steps += 1;
                let token = self.sample_from(
                    &self.scratch.logits,
                    row,
                    branch.spec.temperature,
                    branch.spec.top_p,
                    &mut branch.rng,
                )?;
                if !branch.emit(token, on_event) {
                    branch.result.decode_secs = decode_start.elapsed().as_secs_f64();
                    branch.complete(self.pool.stats, results, on_event);
                }
            }
            wave.retain(|branch| results[branch.idx].is_none());
        }
        Ok(())
    }

    fn run_scalar_branch(
        &mut self,
        req: &SharedPrefixBatchRequest<'_>,
        prefill: SharedPrefill,
        idx: usize,
        limit: usize,
        wave_id: usize,
        on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool,
    ) -> Result<BatchSeqResult> {
        let spec = &req.seqs[idx];
        let prompt = [req.shared_prefix_tokens, spec.suffix_tokens].concat();
        let request = GenerateRequest {
            prompt_tokens: &prompt,
            vision_spans: &[],
            max_tokens: limit,
            max_drafts: req.max_drafts,
            conf_threshold: req.conf_threshold,
            temperature: spec.temperature,
            top_p: spec.top_p,
            min_p: spec.min_p,
            seed: spec.seed,
            fwd_opts: req.fwd_opts,
        };
        let mut generated = GenerateResult {
            prompt_tokens: prompt.len(),
            finish_reason: "length",
            ..Default::default()
        };
        let pool_start = self.pool.stats;
        let hit = PrefixHit {
            tokens: req.shared_prefix_tokens.len(),
            disk: false,
        };
        self.generate_from_prefix(
            &prompt,
            hit,
            &request,
            limit,
            Instant::now(),
            &mut |token| {
                on_event(BatchEvent::Token {
                    seq_idx: idx,
                    token,
                })
            },
            &mut generated,
        )?;
        let mut result = prefill.result(prompt.len());
        result.generated_tokens = generated.generated_tokens;
        result.finish_reason = generated.finish_reason;
        result.executed_steps = generated.decode_steps;
        result.scalar_prefill_tokens = spec.suffix_tokens.len();
        result.scalar_prefill_secs = generated.prefill_secs;
        result.decode_secs = generated.decode_secs;
        result.spec_stats = generated.spec_stats;
        result.wave_id = wave_id;
        result.pool_stats_start = pool_start;
        result.pool_stats = self.pool.stats;
        on_event(BatchEvent::BranchDone {
            seq_idx: idx,
            result: &result,
        });
        Ok(result)
    }
}
