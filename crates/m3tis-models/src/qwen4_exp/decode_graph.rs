mod cache_graph;
mod verify_graph;
use cache_graph::CacheGraph;
pub(super) use cache_graph::SplitUse;
use verify_graph::VerifyGraph;
pub(super) use verify_graph::MAX_ROWS as MAX_VERIFY_GRAPH_ROWS;
use super::*;
use m3tis_cuda::{CudaGraphExec, Event, PinnedHostBuf};

struct Buffers {
    x: DeviceBuf,
    embedding: DeviceBuf,
    packed: DeviceBuf,
    mixed: DeviceBuf,
    post: DeviceBuf,
    picks: DeviceBuf,
    weights: DeviceBuf,
    shared: DeviceBuf,
    gate: DeviceBuf,
    slots: DeviceBuf,
    routed: DeviceBuf,
}

impl Buffers {
    fn prefix(&self, d: &Device, l: &Layer, layer_idx: usize, state: &mut MixerState, pos: usize) -> Result<()> {
        let (mixed, post) = d.mlp_input_layer(&self.x, l, layer_idx, 0, state, pos, 1)?;
        d.s.dtod_async(self.mixed.ptr(), mixed.ptr(), self.mixed.len())?;
        d.s.dtod_async(self.post.ptr(), post.ptr(), self.post.len())?;
        d.route(&self.mixed, &l.moe, Some(layer_idx), &self.picks, &self.weights, 1, None)
    }

    fn shared(&self, d: &Device, l: &Layer) -> Result<()> {
        let (shared, gate) = d.shared(&self.mixed, &l.moe, 1)?;
        d.s.dtod_async(self.shared.ptr(), shared.ptr(), self.shared.len())?;
        d.s.dtod_async(self.gate.ptr(), gate.ptr(), self.gate.len())?;
        Ok(())
    }

    /// A first wave writes individual expert outputs into the fixed slot_y scratch. The
    /// second wave computes the missing slots, then combines all picks in original router order.
    fn wave(&self, d: &Device, runtime: &MoeRuntime, finish: bool) -> Result<()> {
        let dims = d.dims;
        let view = runtime.view(dims.d, dims.moe_inter, Codebook::Mul1);
        d.experts.run_moe_ext(&d.s, &view, &d.es, self.mixed.ptr(), dims.d, InputDType::F32,
            self.slots.ptr(), if finish { self.weights.ptr() } else { 0 }, self.routed.ptr(),
            1, dims.top_k, true, dims.top_k, false)?;
        if finish {
            d.q.shared_residual_add(&d.s, self.routed.ptr(), self.shared.ptr(), self.gate.ptr(), 1, dims.d)?;
            d.op.apply(&d.s, self.x.ptr(), self.post.ptr(), self.routed.ptr(), dims.d, dims.hd)?;
        }
        Ok(())
    }

    fn tail(&self, d: &Device, pool: &MoeRuntime, i: usize) -> Result<()> {
        let dims = d.dims;
        let routed = d.routed(&self.mixed, pool, i, &self.picks, &self.weights, 1, dims.top_k)?;
        d.q.shared_residual_add(&d.s, routed.ptr(), self.shared.ptr(), self.gate.ptr(), 1, dims.d)?;
        d.op.apply(&d.s, self.x.ptr(), self.post.ptr(), routed.ptr(), dims.d, dims.hd)?;
        Ok(())
    }
}

// One bank per engine state. Graph kernels refer to its recurrent states, weights,
// fixed temporaries and mutable slot tables. Reset clears state in place.
pub(super) struct DecodeGraphs {
    schedule: Schedule,
    host_embedding: PinnedHostBuf,
    host_packed: PinnedHostBuf,
    input_done: Event,
    position: DeviceBuf,
    buffers: Buffers,
    taps: Option<DeviceBuf>,
    _scratch: Scratch,
    /// Verify graphs by width (index `rows - 2`), captured on first use.
    verify: Vec<Option<VerifyGraph>>,
    /// Width of the last `rows` call, so `check` reads that graph's fault word.
    last: usize,
    /// `Qwen4ExpState::ark_pool_gen` at capture time so any global KV pool reallocation forces recapture.
    pub(super) ark_pool_gen: u64,
    /// True if the 1-token Ark-GDN decode graph was captured in zero-tax short-context mode
    /// (`min_evict_pos > 0 && pos + 1 <= min_evict_pos`). Must be dropped before crossing `min_evict_pos`.
    pub(super) ark_short_ctx_graph: bool,
}

enum Schedule {
    Whole(CacheGraph),
    Layers(LayerGraphs),
}

struct LayerGraphs {
    ple: CudaGraphExec,
    prefix: Vec<CudaGraphExec>,
    sparse_prefix: Vec<Option<CudaGraphExec>>,
    shared: Vec<CudaGraphExec>,
    tail: Vec<CudaGraphExec>,
    hit_wave: CudaGraphExec,
    miss_wave: CudaGraphExec,
    host_slots: PinnedHostBuf,
    host_ids: PinnedHostBuf,
    route_ready: Event,
}

fn record(s: &Stream, operations: impl FnOnce() -> Result<()>) -> Result<CudaGraphExec> {
    s.begin_capture()?;
    if let Err(e) = operations() {
        s.abort_capture();
        return Err(e);
    }
    Ok(s.end_capture_instantiate()?)
}

impl DecodeGraphs {
    pub fn capture(model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState) -> Result<Self> {
        let resident = cache_graph::resident_graph_enabled()
            && model.all_experts_vram_resident()
            && std::env::var_os("M3TIS_QWEN4_ROUTE_DUMP").is_none();
        let d = &mut model.dev;
        let dims = d.dims;
        let buffers = Buffers {
            x: d.ctx.alloc_device(dims.hd * 4)?,
            embedding: d.ctx.alloc_device(dims.d * 4)?,
            packed: d.ctx.alloc_device(dims.ngram_token_bytes)?,
            mixed: d.ctx.alloc_device(dims.d * 4)?,
            post: d.ctx.alloc_device(4 * 4)?,
            picks: d.ctx.alloc_device(dims.top_k * 4)?,
            weights: d.ctx.alloc_device(dims.top_k * 4)?,
            shared: d.ctx.alloc_device(dims.d * 4)?,
            gate: d.ctx.alloc_device(4)?,
            slots: d.ctx.alloc_device(dims.top_k * 4)?,
            routed: d.ctx.alloc_device(dims.d * 4)?,
        };
        let host_embedding = d.ctx.alloc_pinned(dims.d * 4)?;
        let host_packed = d.ctx.alloc_pinned(dims.ngram_token_bytes)?;
        let input_done = d.ctx.event()?;
        // The shared RoPE control also reads the rotary offset from word five.
        let position = d.ctx.alloc_device(6 * 4)?;
        d.s.memset_d32_async(position.ptr(), 0, 6)?;
        let taps = match &model.dflash_taps {
            Some(capture) => Some(d.ctx.alloc_device(capture.layers.len() * dims.d * 2)?),
            None => None,
        };
        let graph_scratch = Scratch::for_graph(
            &d.ctx,
            dims,
            state.max_ctx,
            d.is_ark_gdn(),
            d.has_attn_kv(),
            model.lora_label.is_some(),
        )?;
        let old = std::mem::replace(&mut d.scratch, graph_scratch);
        d.decode_position = position.ptr();
        if let (Some(t), Some(capture)) = (&taps, &model.dflash_taps) {
            *d.tap_capture.borrow_mut() = Some(TapCapture::new(
                t.ptr(),
                capture,
                model.layers.len(),
            ));
        }
        let ark_short_ctx_graph = d.ark_gdn.as_deref().is_some_and(|ark| {
            ark.params.min_evict_pos > 0 && state.position + 1 <= ark.params.min_evict_pos
        });
        d.ark_short_ctx_capture.set(ark_short_ctx_graph);
        let result = if d.kv_pool.is_none() && d.ddr5_kv.is_none() && std::env::var_os("M3TIS_QWEN4_LAYER_GRAPHS").is_some() {
            LayerGraphs::capture(d, &model.layers, state, &model.moe, &model.ple, &buffers).map(Schedule::Layers)
        } else {
            CacheGraph::capture(d, &model.layers, state, &model.moe, &model.ple, &buffers, resident).map(Schedule::Whole)
        };
        d.ark_short_ctx_capture.set(false);
        *d.tap_capture.borrow_mut() = None;
        d.decode_position = 0;
        let scratch = std::mem::replace(&mut d.scratch, old);
        Ok(Self { schedule: result?, position, buffers, taps, host_embedding, host_packed, input_done, _scratch: scratch,
                  verify: Vec::new(), last: 1, ark_pool_gen: state.ark_pool_gen, ark_short_ctx_graph })
    }

    pub fn step(&mut self, model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState, token: i32) -> Result<Temporary> {
        let pos = state.position;
        self.advance(model, state, token)?;
        state.commit_kv(&model.dev, pos, 1)?;
        model.last_device_logits(&self.buffers.x, 1)
    }

    /// Capture the verify graphs of `widths` now rather than on first use.
    pub fn prepare_verify(&mut self, model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState,
                          widths: impl IntoIterator<Item = usize>) -> Result<()> {
        for rows in widths {
            self.verify_graph(model, state, rows)?;
        }
        Ok(())
    }

    fn verify_graph(&mut self, model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState, rows: usize)
        -> Result<&mut VerifyGraph> {
        if !(2..=verify_graph::MAX_ROWS).contains(&rows) {
            return Err(format!("no Flash-Next verify graph for {rows} rows").into());
        }
        if self.verify.len() < rows - 1 {
            self.verify.resize_with(rows - 1, || None);
        }
        let slot = &mut self.verify[rows - 2];
        if slot.is_none() {
            *slot = Some(VerifyGraph::capture(model, state, rows)?);
        }
        Ok(slot.as_mut().unwrap())
    }

    /// Advance `state` by `tokens`: one row through the decode graph, or 2 to 8 verify rows
    /// through that width's verify graph. Returns `(stacks, optional_dflash_taps)`.
    pub fn rows_with_taps(&mut self, model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState, tokens: &[i32])
        -> Result<(CuDevicePtr, Option<CuDevicePtr>)> {
        if let [token] = tokens {
            self.advance(model, state, *token)?;
            return Ok((self.buffers.x.ptr(), self.taps.as_ref().map(DeviceBuf::ptr)));
        }
        self.last = tokens.len();
        let graph = self.verify_graph(model, state, tokens.len())?;
        graph.run(model, state, tokens)?;
        Ok((graph.stacks(), graph.taps()))
    }

    pub fn rows(&mut self, model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState, tokens: &[i32])
        -> Result<CuDevicePtr> {
        Ok(self.rows_with_taps(model, state, tokens)?.0)
    }

    /// Returns whether verify graph `verify_width` is already captured and its read-only GDN mode.
    pub fn cached_verify_readonly_gdn(&self, verify_width: usize) -> Option<bool> {
        if verify_width < 2 {
            return None;
        }
        self.verify
            .get(verify_width - 2)
            .and_then(|slot| slot.as_ref())
            .map(VerifyGraph::is_readonly_gdn)
    }

    /// Replay only the GDN + PLE state transitions for the first `accepted_tokens.len()` rows
    /// of the last `verify_width`-row verify graph. In read-only HybridSpec mode this commits all
    /// `1..=verify_width` accepted lengths via 2 fused multi-layer launches.
    pub fn replay_commit(
        &self,
        model: &Qwen4ExpModel,
        state: &mut Qwen4ExpState,
        verify_width: usize,
        accepted_tokens: &[i32],
    ) -> Result<bool> {
        if verify_width < 2 || accepted_tokens.is_empty() || accepted_tokens.len() > verify_width {
            return Ok(false);
        }
        let Some(Some(graph)) = self.verify.get(verify_width - 2) else {
            return Ok(false);
        };
        graph.replay_commit(model, state, accepted_tokens)
    }

    /// One decode step returning the trunk pre-collapse residual stack (`[HD]` f32) alongside
    /// the device logits, used by adaptive MTP to keep the MTP head synced during serial pauses.
    pub fn step_with_stack(
        &mut self,
        model: &mut Qwen4ExpModel,
        state: &mut Qwen4ExpState,
        token: i32,
    ) -> Result<(Temporary, CuDevicePtr)> {
        let pos = state.position;
        self.advance(model, state, token)?;
        state.commit_kv(&model.dev, pos, 1)?;
        let stack = self.buffers.x.ptr();
        let logits = model.last_device_logits(&self.buffers.x, 1)?;
        Ok((logits, stack))
    }

    /// One decode step without the final mix and logits.
    fn advance(&mut self, model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState, token: i32) -> Result<()> {
        // `check` reads the fault word of the graph that ran last: this decode graph, not a
        // verify graph from an earlier MTP request (plain steps come through here too).
        self.last = 1;
        if state.position >= state.max_ctx {
            return Err("Flash-Next decode exceeds allocated context".into());
        }
        let b = &self.buffers;
        state.write_graph_position(&model.dev.s, &self.position)?;
        let mut pending = if model.layers.len() > 1 { Some(model.store.start(&[token], state.history)?) } else { None };
        if !(0..VOCAB as i32).contains(&token) { return Err("invalid Flash-Next decode token".into()); }
        // A previous call can return early. Fence both host inputs before writing them again.
        self.input_done.synchronize()?;
        model.embed.gather_f32(&[token], self.host_embedding.as_f32_mut());
        let d = &model.dev;
        let dims = d.dims;
        unsafe { d.s.htod_async(b.embedding.ptr(), self.host_embedding.as_ptr(), b.embedding.len())?; }
        self.input_done.record(&d.s)?;
        d.op.expand(&d.s, b.embedding.ptr(), b.x.ptr(), dims.d, dims.hd)?;
        if let Schedule::Whole(graph) = &mut self.schedule {
            if let Some(pending) = pending.take() {
                let packed = pending.finish(&mut state.history)?;
                self.host_packed.as_mut_slice().copy_from_slice(&packed);
                unsafe { d.s.htod_async(b.packed.ptr(), self.host_packed.as_ptr(), b.packed.len())?; }
                self.input_done.record(&d.s)?;
            }
            graph.run(model, state)?;
            state.position += 1;
            return Ok(());
        }
        let Schedule::Layers(layers) = &mut self.schedule else { unreachable!() };
        let completed_taps = self.taps.as_ref().zip(model.dflash_taps.as_ref())
            .filter(|(_, taps)| taps.source == TapSource::CompletedHcMean);
        let top_k = dims.top_k;
        let num_experts = dims.num_experts;
        for i in 0..model.layers.len() {
            if i == 1 {
                let packed = pending.take().expect("layer one n-grams").finish(&mut state.history)?;
                self.host_packed.as_mut_slice().copy_from_slice(&packed);
                unsafe { d.s.htod_async(b.packed.ptr(), self.host_packed.as_ptr(), b.packed.len())?; }
                self.input_done.record(&d.s)?;
                layers.ple.launch(&d.s)?;
            }
            let d = &model.dev;
            let prefix = if d.has_attn_kv() && state.position >= DENSE_LIMIT {
                layers.sparse_prefix[i].as_ref().unwrap_or(&layers.prefix[i])
            } else {
                &layers.prefix[i]
            };
            prefix.launch(&d.s)?;
            // Only the router download gates host demand. The shared expert uses no
            // routed weight slots and can run while the pool reads or promotes misses.
            unsafe { d.s.dtoh_async(layers.host_ids.as_mut_ptr(), b.picks.ptr(), b.picks.len())?; }
            layers.route_ready.record(&d.s)?;
            layers.shared[i].launch(&d.s)?;
            layers.route_ready.synchronize()?;
            let ids = layers.host_ids.as_i32_mut();
            let runtime = &mut model.moe;
            let mut keys = [0usize; crate::engine::MAX_MOE_TOP_K];
            let keys = &mut keys[..top_k];
            for (key, &id) in keys.iter_mut().zip(ids[..top_k].iter()) {
                *key = i * num_experts + id as usize;
            }
            let nonresident = keys.iter().filter(|&&k| runtime.pool.vram_cache.peek(k).is_none()).count();
            if (1..top_k).contains(&nonresident) {
                let (hits, misses) = runtime.pool.prepare_split_demand(&d.s, keys, &[], false, true,
                    &mut runtime.scales, &mut Vec::new())?;
                debug_assert_eq!((hits, misses), (top_k - nonresident, nonresident));
                let (first, second) = layers.host_slots.as_i32_mut().split_at_mut(top_k);
                for (slot, &k) in first.iter_mut().zip(keys.iter()) {
                    *slot = runtime.pool.vram_cache.peek(k).map_or(-1, |s| s as i32);
                }
                unsafe { d.s.htod_async(b.slots.ptr(), first.as_ptr().cast(), top_k * 4)?; }
                layers.hit_wave.launch(&d.s)?;
                runtime.pool.finish_split_demand(&d.s, &mut runtime.scales)?;
                for ((slot, &previous), &key) in second.iter_mut().zip(first.iter()).zip(keys.iter()) {
                    *slot = if previous < 0 {
                        runtime.pool.vram_cache.peek(key).ok_or("missing promoted Flash-Next expert")? as i32
                    } else { -1 };
                }
                unsafe { d.s.htod_async(b.slots.ptr(), second.as_ptr().cast(), top_k * 4)?; }
                layers.miss_wave.launch(&d.s)?;
            } else {
                d.demand(runtime, i, &ids[..top_k])?;
                layers.tail[i].launch(&d.s)?;
            }
            if let Some((dst, taps)) = completed_taps
                && let Some(slot) = taps.layers.iter().position(|&layer| layer == i)
            {
                d.op.tap_copy_bf16(&d.s, b.x.ptr(), dst.ptr(), 1, dims.d,
                    taps.layers.len(), slot, taps.source.kernel_mode())?;
            }
            model.moe.pool.mark_compute_done(&d.s)?;
        }
        state.position += 1;
        Ok(())
    }

    /// Call after the step's logits have been read. Fails a step whose graph stopped
    /// waiting for the host to load its experts.
    pub fn check(&self, d: &Device) -> Result<()> {
        if self.last > 1 {
            return self.verify[self.last - 2].as_ref().map_or(Ok(()), |graph| graph.check(d));
        }
        match &self.schedule {
            Schedule::Whole(graph) => graph.check_fault(d),
            Schedule::Layers(_) => Ok(()),
        }
    }

    pub(super) fn pregate_stats(&self) -> Option<[u64; 4]> {
        match &self.schedule {
            Schedule::Whole(graph) => graph.pregate_stats(),
            Schedule::Layers(_) => None,
        }
    }

    /// The split graphs' scope, pre-gate and miss branch. None for per-layer graphs.
    pub(super) fn split_use(&self) -> Option<SplitUse> {
        match &self.schedule {
            Schedule::Whole(graph) => Some(graph.split_use()),
            Schedule::Layers(_) => None,
        }
    }
}


impl LayerGraphs {
    fn capture(d: &Device, layers: &[Layer], state: &mut Qwen4ExpState, moe: &MoeRuntime,
               ple: &Ple, buffers: &Buffers) -> Result<Self> {
        let host_slots = d.ctx.alloc_pinned(2 * d.dims.top_k * 4)?;
        let host_ids = d.ctx.alloc_pinned(d.dims.top_k * 4)?;
        let route_ready = d.ctx.event()?;
        let mut prefix = Vec::with_capacity(layers.len());
        let mut sparse_prefix = Vec::with_capacity(layers.len());
        let mut shared = Vec::with_capacity(layers.len());
        let mut tail = Vec::with_capacity(layers.len());
            for (i, l) in layers.iter().enumerate() {
                prefix.push(record(&d.s, || buffers.prefix(d, l, i, &mut state.mixers[i], 0))?);
                sparse_prefix.push(if matches!(state.mixers[i], MixerState::Attn { .. }) && state.max_ctx > DENSE_LIMIT {
                    // The score grid covers the allocation. Its kernels bound reads by the
                    // position supplied at replay, including incomplete four-token blocks.
                    Some(record(&d.s, || buffers.prefix(d, l, i, &mut state.mixers[i], state.max_ctx - 1))?)
                } else {
                    None
                });
                shared.push(record(&d.s, || buffers.shared(d, l))?);
                tail.push(record(&d.s, || buffers.tail(d, moe, i))?);
            }
        let ple = record(&d.s, || d.ple_from_device(&buffers.x, ple, buffers.packed.ptr(), state.ple_conv.ptr(), 1));
        let hit_wave = record(&d.s, || buffers.wave(d, moe, false))?;
        let miss_wave = record(&d.s, || buffers.wave(d, moe, true))?;
        Ok(Self { ple: ple?, prefix, sparse_prefix, shared, tail, hit_wave, miss_wave, host_slots,
                  host_ids, route_ready })
    }
}
