//! Verify forwards of 2 to 8 rows (MTP speculative decode) replayed as CUDA graphs.
//!
//! Each graph records the eager verify forward (`Qwen4ExpModel::verify`) kernel for kernel:
//! per-row INT8 hyper-connection sites, the multi-row mixers reading the position from a
//! device word, and the grouped MoE. Only the expert demand moves to the host: every layer
//! publishes its 10 x rows routes to a mapped row, the host demands them while the GPU runs
//! the shared expert, and the GPU waits for the host's grant only when an expert was missing.
//! The grouped MoE's split-K does not depend on the number of distinct experts, so a fixed
//! upper bound keeps every row bit-identical to the eager forward and to one-row decode.
use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

/// Widest verify graph: the q4_flash_decode and per-row HC site limit.
pub(in crate::qwen4_exp) const MAX_ROWS: usize = 8;
/// Words per layer in the mapped route rows: up to 96 expert IDs, the status, the grant.
const WORDS: usize = 128;
const STATUS: usize = 96;
const GRANT: usize = 97;
/// Same bounds as the decode graph's waits (see `cache_graph`).
const GRANT_TIMEOUT_NS: u64 = 2_000_000_000;
const ROUTE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Each layer's routed experts run on a side branch beside the shared expert, as the decode
/// graph does (3 rows at 6K: 14.97 -> 14.43 ms, exact); `M3TIS_QWEN4_VERIFY_OVERLAP=0` runs them
/// after it on one stream.
fn overlap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_VERIFY_OVERLAP").as_deref() != Ok("0"))
}

pub(super) struct VerifyGraph {
    rows: usize,
    dense: CudaGraphExec,
    sparse: Option<CudaGraphExec>,
    /// The rows' residual stacks: input embeddings expanded in place, output stacks after a run.
    x: DeviceBuf,
    embedding: DeviceBuf,
    packed: DeviceBuf,
    position: DeviceBuf,
    host_embedding: PinnedHostBuf,
    host_packed: PinnedHostBuf,
    /// One route row per layer, then a control row whose first word is the timeout fault.
    words: PinnedHostBuf,
    _missing: DeviceBuf,
    /// The overlapped routed branch: its stream, slots and output, which no scratch reuse touches.
    _routed: Option<(Stream, DeviceBuf, DeviceBuf)>,
    service: Stream,
    input_done: Event,
    done: Event,
    _scratch: Scratch,
}

fn record_relaxed(s: &Stream, operations: impl FnOnce() -> Result<()>) -> Result<CudaGraphExec> {
    s.begin_capture_relaxed()?;
    if let Err(e) = operations() {
        s.abort_capture();
        return Err(e);
    }
    Ok(s.end_capture_instantiate()?)
}

/// Releases every layer's grant if the host stops servicing a replay early, then waits for it.
struct Release<'a> {
    words: *mut u32,
    layers: usize,
    stream: &'a Stream,
    armed: bool,
}

impl Release<'_> {
    fn word(&self, layer: usize, offset: usize) -> &AtomicU32 {
        // Page-aligned mapped allocation, one 512-byte row per layer, shared with the device
        // through system-scope atomics (see `cache_graph::Grants`).
        unsafe { AtomicU32::from_ptr(self.words.add(layer * WORDS + offset)) }
    }
}

impl Drop for Release<'_> {
    fn drop(&mut self) {
        if self.armed {
            for layer in 0..self.layers {
                self.word(layer, GRANT).store(1, Ordering::Release);
            }
            let _ = self.stream.synchronize();
        }
    }
}

impl VerifyGraph {
    pub(super) fn capture(model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState, rows: usize) -> Result<Self> {
        if !(2..=MAX_ROWS).contains(&rows) || rows > state.max_ctx {
            return Err(format!("no Flash-Next verify graph for {rows} rows").into());
        }
        if !flash_decode() {
            return Err("Flash-Next verify graphs need the flash decode attention".into());
        }
        let layers = model.layers.len();
        let d = &mut model.dev;
        let x = d.ctx.alloc_device(rows * HD * 4)?;
        let embedding = d.ctx.alloc_device(rows * D * 4)?;
        let packed = d.ctx.alloc_device(rows * ngram::TOKEN_BYTES)?;
        // Word five is the rotary offset the shared RoPE control also reads; it stays zero.
        let position = d.ctx.alloc_device(6 * 4)?;
        d.s.memset_d32_async(position.ptr(), 0, 6)?;
        let words = d.ctx.alloc_pinned((layers + 1) * WORDS * 4)?;
        let mapped = words.device_ptr()?;
        let fault = mapped + (layers * WORDS * 4) as u64;
        let missing = d.ctx.alloc_device(4)?;
        let branch = if overlap() {
            Some((d.ctx.stream()?, d.ctx.alloc_device(rows * 10 * 4)?, d.ctx.alloc_device(rows * D * 4)?))
        } else {
            None
        };
        let (routes_ready, experts_done) = (d.ctx.event()?, d.ctx.event()?);
        let old = std::mem::replace(&mut d.scratch, Scratch::growing());
        d.decode_position = position.ptr();
        d.exact_rows.set(true);
        let graphs = (|| {
            let d = &model.dev;
            let mut capture = |pos: usize| record_relaxed(&d.s, || {
                for (i, l) in model.layers.iter().enumerate() {
                    if i == 1 {
                        d.ple_from_device(&x, &model.ple, packed.ptr(), state.ple_conv.ptr(), rows)?;
                    }
                    let (mixed, post) = d.mlp_input(&x, l, &mut state.mixers[i], pos, rows)?;
                    let picks = d.temp(rows * 10 * 4)?;
                    let weights = d.temp(rows * 10 * 4)?;
                    d.route(&mixed, &l.moe, &picks, &weights, rows, None)?;
                    let map = model.moe.pool.dev_map_ptr() + (i * 512 * 4) as u64;
                    let row = mapped + (i * WORDS * 4) as u64;
                    d.op.publish_rows(&d.s, picks.ptr(), map, row, missing.ptr(), rows * 10)?;
                    if let Some((stream, slots, routed)) = &branch {
                        // `Device::routed` on the side branch with fixed buffers. The scratch
                        // buffers it reads (mixed, picks, weights) live until after the join.
                        routes_ready.record(&d.s)?;
                        stream.wait(&routes_ready)?;
                        d.op.wait_rows(stream, row + (GRANT * 4) as u64, missing.ptr(), fault, GRANT_TIMEOUT_NS)?;
                        d.remap.remap_i32(stream, picks.ptr(), slots.ptr(), map, (rows * 10) as i32, 512, 512,
                            model.moe.pool.vram_slots() as i32)?;
                        d.experts.run_moe_ext(stream, &model.moe.view(D, 640, Codebook::Mul1), &d.es, mixed.ptr(), D,
                            InputDType::F32, slots.ptr(), weights.ptr(), routed.ptr(), rows, 10, true, rows * 10, false)?;
                        experts_done.record(stream)?;
                        let (shared, gate) = d.shared(&mixed, &l.moe, rows)?;
                        d.s.wait(&experts_done)?;
                        d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), rows, D)?;
                        d.op.apply(&d.s, x.ptr(), post.ptr(), routed.ptr(), D, rows * HD)?;
                        continue;
                    }
                    // The shared expert overlaps the host's demand for the routed experts.
                    let (shared, gate) = d.shared(&mixed, &l.moe, rows)?;
                    d.op.wait_rows(&d.s, row + (GRANT * 4) as u64, missing.ptr(), fault, GRANT_TIMEOUT_NS)?;
                    let routed = d.routed(&mixed, &model.moe, i, &picks, &weights, rows, rows * 10)?;
                    d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), rows, D)?;
                    d.op.apply(&d.s, x.ptr(), post.ptr(), routed.ptr(), D, rows * HD)?;
                }
                Ok(())
            });
            // Positions decide only between the dense and sparse attention regimes, as in
            // `select_blocks`; kernels read the replay position from the device word.
            let dense = capture(0)?;
            let sparse = if state.max_ctx > DENSE_LIMIT { Some(capture(state.max_ctx - rows)?) } else { None };
            Ok::<_, Box<dyn std::error::Error>>((dense, sparse))
        })();
        let d = &mut model.dev;
        d.exact_rows.set(false);
        d.decode_position = 0;
        let scratch = std::mem::replace(&mut d.scratch, old);
        scratch.seal();
        let (dense, sparse) = graphs?;
        Ok(Self {
            rows, dense, sparse, x, embedding, packed, position,
            host_embedding: d.ctx.alloc_pinned(rows * D * 4)?,
            host_packed: d.ctx.alloc_pinned(rows * ngram::TOKEN_BYTES)?,
            words, _missing: missing, _routed: branch, service: d.ctx.stream()?, input_done: d.ctx.event()?,
            done: d.ctx.event()?, _scratch: scratch,
        })
    }

    /// The rows' output stacks of the last run.
    pub(super) fn stacks(&self) -> CuDevicePtr {
        self.x.ptr()
    }

    /// Advance `state` by the verify rows `tokens`. The stacks are ready on the model stream;
    /// call `check` after reading anything computed from them.
    pub(super) fn run(&mut self, model: &mut Qwen4ExpModel, state: &mut Qwen4ExpState, tokens: &[i32]) -> Result<()> {
        let rows = self.rows;
        if tokens.len() != rows {
            return Err("verify graph width mismatch".into());
        }
        if state.position + rows > state.max_ctx {
            return Err("Flash-Next verify exceeds allocated context".into());
        }
        if tokens.iter().any(|&t| !(0..VOCAB as i32).contains(&t)) {
            return Err("invalid Flash-Next verify token".into());
        }
        let sparse = state.position + rows > DENSE_LIMIT;
        if sparse && self.sparse.is_none() {
            return Err("Flash-Next verify graph has no sparse regime".into());
        }
        let pending = if model.layers.len() > 1 { Some(model.store.start(tokens, state.history)?) } else { None };
        // A previous run's host inputs and mapped rows must be idle before they are rewritten.
        self.done.synchronize()?;
        self.input_done.synchronize()?;
        model.embed.gather_f32(tokens, self.host_embedding.as_f32_mut());
        let d = &model.dev;
        d.s.memset_d32_async(self.position.ptr(), state.position as u32, 1)?;
        unsafe { d.s.htod_async(self.embedding.ptr(), self.host_embedding.as_ptr(), self.embedding.len())?; }
        if let Some(pending) = pending {
            let packed = pending.finish(&mut state.history)?;
            self.host_packed.as_mut_slice().copy_from_slice(&packed);
            unsafe { d.s.htod_async(self.packed.ptr(), self.host_packed.as_ptr(), self.packed.len())?; }
        }
        self.input_done.record(&d.s)?;
        d.op.expand(&d.s, self.embedding.ptr(), self.x.ptr(), D, rows * HD)?;
        self.words.as_mut_slice().fill(0);
        let words = self.words.as_mut_ptr().cast::<u32>();
        let layers = model.layers.len();
        let mut release = Release { words, layers, stream: &d.s, armed: true };
        let runtime = &mut model.moe;
        runtime.pool.flush_dev_map_if_dirty(&d.s)?;
        let graph = if sparse { self.sparse.as_ref().unwrap() } else { &self.dense };
        graph.launch(&d.s)?;
        self.done.record(&d.s)?;
        for layer in 0..layers {
            let ready = release.word(layer, STATUS);
            let started = std::time::Instant::now();
            let mut spins = 0u32;
            let status = loop {
                let status = ready.load(Ordering::Acquire);
                if status != 0 { break status; }
                spins += 1;
                if spins == 2048 {
                    if d.s.is_complete()? && ready.load(Ordering::Acquire) == 0 {
                        return Err("Flash-Next verify graph completed before publishing a layer's routes".into());
                    }
                    if started.elapsed() > ROUTE_TIMEOUT {
                        return Err(format!("Flash-Next verify graph did not publish layer {layer} routes within {ROUTE_TIMEOUT:?}").into());
                    }
                    spins = 0;
                }
                std::hint::spin_loop();
            };
            // As `Device::demand`: distinct experts, ordered by their last use in row order.
            let mut seen = [false; 512];
            let mut keys = Vec::with_capacity(rows * 10);
            for slot in (0..rows * 10).rev() {
                // Only the GPU writes the IDs, before releasing this layer's status word.
                let id = unsafe { words.add(layer * WORDS + slot).read_volatile() } as usize;
                if id >= 512 { return Err("invalid Flash-Next verify expert ID".into()); }
                if !std::mem::replace(&mut seen[id], true) {
                    keys.push(layer * 512 + id);
                }
            }
            keys.reverse();
            if let Err(error) = runtime.pool.demand_with_scales(&self.service, layer * 512, 512, &keys, &mut runtime.scales) {
                // Finish partially submitted transfers before the guard releases the graph.
                let _ = runtime.pool.copy_stream.synchronize();
                let _ = self.service.synchronize();
                return Err(error);
            }
            if status == 2 {
                runtime.pool.flush_dev_map_if_dirty(&self.service)?;
                self.service.synchronize()?;
                release.word(layer, GRANT).store(1, Ordering::Release);
            }
        }
        runtime.pool.mark_compute_done(&d.s)?;
        release.armed = false;
        state.position += rows;
        Ok(())
    }

    /// After the replay completes: fail a run whose graph stopped waiting for expert slots.
    pub(super) fn check(&self) -> Result<()> {
        let layers = self.words.len() / (WORDS * 4) - 1;
        // The GPU stores the word with system-scope release before the replay completes.
        let word = unsafe { AtomicU32::from_ptr(self.words.as_ptr().cast::<u32>().add(layers * WORDS).cast_mut()) };
        if word.load(Ordering::Acquire) != 0 {
            return Err("Flash-Next verify graph timed out waiting for expert slots".into());
        }
        Ok(())
    }
}
