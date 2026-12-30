use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

const WORDS: usize = 32;
const ROUTES_READY: usize = 16;
const SLOTS_READY: usize = 17;
/// `M3TIS_QWEN4_PREGATE=<n>`: in a split graph, each layer also runs the next layer's
/// router on its own MoE input and publishes the top ten to a hint row (same layout as a
/// route row). After servicing a layer, the host stages up to `n` hinted experts of the
/// next layer that are not in VRAM, flushes the map and sets the hint row's SLOTS_READY
/// word, which the GPU waits on before that layer routes. Default 2; 0 turns it off.
/// `M3TIS_QWEN4_PREGATE_RANKS=<r>` stages only from the hint's top `r` (default all ten).
fn pregate_ranks() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("M3TIS_QWEN4_PREGATE_RANKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(crate::engine::MAX_MOE_TOP_K)
            .min(crate::engine::MAX_MOE_TOP_K)
    })
}
fn pregate_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("M3TIS_QWEN4_PREGATE").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}
/// Gate pre-gating on rolling miss pressure so warm working sets skip speculative staging
/// (`M3TIS_QWEN4_PREGATE_ADAPTIVE=0` keeps static always-on staging).
fn pregate_adaptive() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_PREGATE_ADAPTIVE").map_or(true, |v| v != "0"))
}

/// Hysteresis controller for adaptive pre-gating.
///
/// Tracks `raw_miss_signal = step_miss_layers + step_staged_used` so useful pre-gating does not
/// mask its own demand signal and oscillate. Starts inactive when adaptive so warm repeats never
/// pay wrong-guess eviction thrash, activates immediately when miss pressure rises, and pauses
/// after two consecutive low-miss steps.
#[derive(Clone, Copy, Debug)]
struct AdaptivePregate {
    enabled: bool,
    active: bool,
    low_streak: u8,
}

impl AdaptivePregate {
    const HIGH_THRESHOLD: usize = 8;
    const LOW_THRESHOLD: usize = 5;
    const LOW_STREAK_OFF: u8 = 2;

    fn new(adaptive: bool) -> Self {
        Self { enabled: adaptive, active: !adaptive, low_streak: 0 }
    }

    fn should_stage(&self) -> bool {
        !self.enabled || self.active
    }

    fn observe_step(&mut self, miss_layers: usize, staged_used: usize) {
        if !self.enabled {
            return;
        }
        let raw_signal = miss_layers + staged_used;
        if !self.active {
            if raw_signal >= Self::HIGH_THRESHOLD {
                self.active = true;
                self.low_streak = 0;
            }
        } else if raw_signal <= Self::LOW_THRESHOLD {
            self.low_streak = self.low_streak.saturating_add(1);
            if self.low_streak >= Self::LOW_STREAK_OFF {
                self.active = false;
                self.low_streak = 0;
            }
        } else {
            self.low_streak = 0;
        }
    }
}
/// A split graph runs each layer's miss wave on a branch beside the hit wave, with its
/// own scratch (`M3TIS_QWEN4_MISS_BRANCH=0`: after the hit wave on the routed stream).
fn miss_branch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_MISS_BRANCH").map_or(true, |v| v != "0"))
}
/// Short positions (below `DENSE_LIMIT`) split each layer's experts into hit and miss
/// waves and pre-gate the next layer, as the sparse graph does. Routes and the combine
/// order are unchanged (`M3TIS_QWEN4_SHORT_SPLIT=0`: the unsplit dense graph).
fn short_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_SHORT_SPLIT").map_or(true, |v| v != "0"))
}
/// Zero-sync 100%-VRAM resident graphs (no host route polling, pre-gating, or miss branch)
/// when every expert is resident in VRAM (`M3TIS_QWEN4_RESIDENT_GRAPH=0` keeps tiered graphs).
pub(super) fn resident_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_RESIDENT_GRAPH").as_deref() != Ok("0"))
}

/// Where the captured graphs split hit and miss waves: below `DENSE_LIMIT` (`short`) and
/// from it on (`long`). `pregate` is the experts staged per layer, 0 when none are.
#[derive(Clone, Copy)]
pub(in crate::qwen4_exp) struct SplitUse {
    pub resident: bool,
    pub short: bool,
    pub long: bool,
    pub pregate: usize,
    pub miss_branch: bool,
}
/// The GPU stops waiting for a layer's slots after this long and sets the fault word.
/// Servicing ten misses from NVMe takes milliseconds.
const GRANT_TIMEOUT_NS: u64 = 2_000_000_000;
/// The host stops waiting for a layer's routes after this long. A layer normally takes
/// well under a millisecond, and after a GPU timeout later layers no longer wait.
const ROUTE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

pub(super) struct CacheGraph {
    dims: Qwen4Dims,
    resident: bool,
    dense: CudaGraphExec,
    sparse: Option<CudaGraphExec>,
    rows: PinnedHostBuf,
    /// Pre-gating hint rows, one per layer, and the side branch's buffers.
    hints: PinnedHostBuf,
    _pregate: Vec<DeviceBuf>,
    pregate: bool,
    adaptive: AdaptivePregate,
    /// The dense graph splits and pre-gates too (`short_split`).
    dense_split: bool,
    staged: Vec<usize>,
    stats: [u64; 4],
    _miss: DeviceBuf,
    /// The miss wave branch the sparse graph launches into (kept alive with it).
    _miss_wave: Option<(Stream, Event, Exl3MoeScratch, DeviceBuf)>,
    service: Stream,
    done: Event,
}

struct Grants<'a> {
    words: *mut u32,
    /// The pre-gate hint rows, or null when the graph has none.
    hints: *mut u32,
    layers: usize,
    stream: &'a Stream,
    armed: bool,
}

impl Grants<'_> {
    fn word(&self, layer: usize, offset: usize) -> &AtomicU32 {
        // The allocation is page aligned, every layer has a distinct cache line, and
        // these words are shared with the device using system-scope atomic operations.
        unsafe { AtomicU32::from_ptr(self.words.add(layer * WORDS + offset)) }
    }
    fn hint(&self, layer: usize, offset: usize) -> &AtomicU32 {
        // Same layout and sharing as `word`.
        unsafe { AtomicU32::from_ptr(self.hints.add(layer * WORDS + offset)) }
    }
}

impl Drop for Grants<'_> {
    fn drop(&mut self) {
        if self.armed {
            for layer in 0..self.layers {
                self.word(layer, SLOTS_READY).store(1, Ordering::Release);
                if !self.hints.is_null() {
                    self.hint(layer, SLOTS_READY).store(1, Ordering::Release);
                }
            }
            let _ = self.stream.synchronize();
        }
    }
}

impl Drop for CacheGraph {
    fn drop(&mut self) {
        if self.pregate {
            let [hinted, staged, used, missed] = self.stats;
            eprintln!("[qwen4 pregate] hint layers with non-resident picks={hinted} staged={staged} staged-then-used={used} layers still missing={missed}");
        }
    }
}

impl CacheGraph {
    /// Pre-gate counters so far: hint layers with non-resident picks, experts staged,
    /// staged experts the layer then used, layers that still missed. None when off.
    pub(super) fn pregate_stats(&self) -> Option<[u64; 4]> {
        self.pregate.then_some(self.stats)
    }

    /// What the captured graphs run, as opposed to what the switches ask for.
    pub(super) fn split_use(&self) -> SplitUse {
        if self.resident {
            return SplitUse { resident: true, short: false, long: false, pregate: 0, miss_branch: false };
        }
        let split = self.dense_split || self.sparse.is_some();
        SplitUse {
            resident: false,
            short: self.dense_split,
            long: self.sparse.is_some(),
            pregate: if self.pregate && pregate_ranks() > 0 { pregate_max() } else { 0 },
            miss_branch: split && miss_branch(),
        }
    }

    pub(super) fn capture(d: &Device, layers: &[Layer], state: &mut Qwen4ExpState, moe: &MoeRuntime,
                          ple: &Ple, b: &Buffers, resident: bool) -> Result<Self> {
        let dims = d.dims;
        if resident {
            let routed = d.ctx.stream()?;
            let routes_ready = d.ctx.event()?;
            let experts_done = d.ctx.event()?;
            let mut capture_resident = |pos| record(&d.s, || {
                let mut carry: Option<(Temporary, Option<(Temporary, Temporary)>)> = None;
                let view = moe.view(dims.d, dims.moe_inter, Codebook::Mul1);
                let vram_slots = moe.pool.vram_slots() as i32;
                for (i, l) in layers.iter().enumerate() {
                    if i == 1 {
                        if let Some((post, _)) = carry.take() {
                            d.op.apply(&d.s, b.x.ptr(), post.ptr(), b.routed.ptr(), dims.d, dims.hd)?;
                        }
                        d.ple_from_device(&b.x, ple, b.packed.ptr(), state.ple_conv.ptr(), 1)?;
                    }
                    let pending = carry.as_ref().map(|(post, _)| (post.ptr(), b.routed.ptr()));
                    let shared = carry.as_ref().and_then(|(_, residual)| residual.as_ref())
                        .map(|(shared, gate)| (shared.ptr(), gate.ptr()));
                    let (mixed, post) = d.mlp_input_after_layer(&b.x, l, i, 0, &mut state.mixers[i], pos, 1, pending, shared, None)?;
                    drop(carry.take());
                    let map = moe.pool.dev_map_ptr() + (i * dims.num_experts * 4) as u64;
                    let groups = [b.slots.ptr(), d.es.uids.ptr(), d.es.ucount.ptr(), d.es.members.ptr()];
                    if dims.uses_default_routing() && fused_route() {
                        let logits = d.temp(dims.num_experts * 4)?;
                        d.q.q4_route_one(
                            &d.s, mixed.ptr(), l.moe.router.ptr(), logits.ptr(), b.picks.ptr(),
                            b.weights.ptr(), map, 0, d.route_counter.ptr(), Some((0, groups)),
                            d.layer_live_mask(i),
                        )?;
                        routes_ready.record(&d.s)?;
                        routed.wait(&routes_ready)?;
                        d.experts.run_moe_ext_pregrouped_part(
                            &routed, &view, &d.es, mixed.ptr(), dims.d, InputDType::F32,
                            b.slots.ptr(), b.weights.ptr(), b.routed.ptr(), 1, dims.top_k,
                            true, dims.top_k, false, MoePart::All,
                        )?;
                    } else {
                        d.route(&mixed, &l.moe, Some(i), &b.picks, &b.weights, 1, None)?;
                        routes_ready.record(&d.s)?;
                        routed.wait(&routes_ready)?;
                        d.remap.remap_i32(
                            &routed, b.picks.ptr(), b.slots.ptr(), map, dims.top_k as i32,
                            dims.num_experts as i32, dims.num_experts as i32, vram_slots,
                        )?;
                        d.experts.run_moe_ext(
                            &routed, &view, &d.es, mixed.ptr(), dims.d, InputDType::F32,
                            b.slots.ptr(), b.weights.ptr(), b.routed.ptr(), 1, dims.top_k,
                            true, dims.top_k, false,
                        )?;
                    }
                    experts_done.record(&routed)?;
                    let (shared, gate) = d.shared(&mixed, &l.moe, 1)?;
                    d.s.wait(&experts_done)?;
                    let tap_completed = d.captures_completed_tap(i);
                    let residual = if fold_residual() && i != 0 && i + 1 < layers.len() && !tap_completed {
                        Some((shared, gate))
                    } else {
                        d.q.shared_residual_add(&d.s, b.routed.ptr(), shared.ptr(), gate.ptr(), 1, dims.d)?;
                        None
                    };
                    if tap_completed {
                        d.op.apply(&d.s, b.x.ptr(), post.ptr(), b.routed.ptr(), dims.d, dims.hd)?;
                        d.maybe_capture_completed_tap(i, b.x.ptr(), 0, 1)?;
                    } else {
                        carry = Some((post, residual));
                    }
                }
                if let Some((post, _)) = carry {
                    d.op.apply(&d.s, b.x.ptr(), post.ptr(), b.routed.ptr(), dims.d, dims.hd)?;
                }
                Ok(())
            });
            let dense = capture_resident(0)?;
            let sparse = if d.has_attn_kv() && state.max_ctx > DENSE_LIMIT {
                Some(capture_resident(state.max_ctx - 1)?)
            } else {
                None
            };
            return Ok(Self {
                dims,
                resident: true,
                dense,
                sparse,
                rows: d.ctx.alloc_pinned(4)?,
                hints: d.ctx.alloc_pinned(4)?,
                _pregate: Vec::new(),
                pregate: false,
                adaptive: AdaptivePregate::new(false),
                dense_split: false,
                staged: Vec::new(),
                stats: [0; 4],
                _miss: d.ctx.alloc_device(4)?,
                _miss_wave: None,
                service: d.ctx.stream()?,
                done: d.ctx.event()?,
            });
        }
        // One row per layer, then a control row whose first word is the timeout fault.
        let rows = d.ctx.alloc_pinned((layers.len() + 1) * WORDS * 4)?;
        let mapped = rows.device_ptr()?;
        let fault = mapped + (layers.len() * WORDS * 4) as u64;
        let missing = d.ctx.alloc_device(4)?;
        let hints = d.ctx.alloc_pinned(layers.len() * WORDS * 4)?;
        let hinted = hints.device_ptr()?;
        // Logits, picks, weights and a miss mask the hint publish writes but nobody reads.
        let pregate = [
            d.ctx.alloc_device(dims.num_experts * 4)?,
            d.ctx.alloc_device(dims.top_k * 4)?,
            d.ctx.alloc_device(dims.top_k * 4)?,
            d.ctx.alloc_device(4)?,
        ];
        let gate_stream = d.ctx.stream()?;
        let gate_ready = d.ctx.event()?;
        let gate_done = d.ctx.event()?;
        let routed = d.ctx.stream()?;
        let publisher = d.ctx.stream()?;
        let routes_ready = d.ctx.event()?;
        let published = d.ctx.event()?;
        let experts_done = d.ctx.event()?;
        // The split graphs' miss wave branch: stream, join event, scratch and slot IDs.
        let miss_wave = if miss_branch() {
            Some((
                d.ctx.stream()?,
                d.ctx.event()?,
                Exl3MoeScratch::alloc(&d.ctx, 1, dims.top_k, dims.d, dims.moe_inter, 16)?,
                d.ctx.alloc_device(dims.top_k * 4)?,
            ))
        } else { None };
        let mut capture = |pos, split: bool| record(&d.s, || {
            // The MLP site's post of the previous layer. Its apply (with b.routed) folds
            // into the next layer's first HC site, except before PLE and after the last layer.
            // So does its shared-expert residual add (shared, gate) when one is carried.
            let mut carry: Option<(Temporary, Option<(Temporary, Temporary)>)> = None;
            for (i, l) in layers.iter().enumerate() {
                if i == 1 {
                    if let Some((post, _)) = carry.take() {
                        d.op.apply(&d.s, b.x.ptr(), post.ptr(), b.routed.ptr(), dims.d, dims.hd)?;
                    }
                    d.ple_from_device(&b.x, ple, b.packed.ptr(), state.ple_conv.ptr(), 1)?;
                }
                // Within a single capture the scratch owner keeps the producer's
                // pointer valid until its last same-stream consumer is enqueued.
                let pending = carry.as_ref().map(|(post, _)| (post.ptr(), b.routed.ptr()));
                let shared = carry.as_ref().and_then(|(_, residual)| residual.as_ref())
                    .map(|(shared, gate)| (shared.ptr(), gate.ptr()));
                let (mixed, post) = d.mlp_input_after_layer(&b.x, l, i, 0, &mut state.mixers[i], pos, 1, pending, shared, None)?;
                drop(carry.take());
                let map = moe.pool.dev_map_ptr() + (i * dims.num_experts * 4) as u64;
                let row = mapped + (i * WORDS * 4) as u64;
                // With `split`, compute resident routes while the host fetches the rest.
                // Both waves retain the original combine order.
                let gated = split && pregate_max() > 0;
                if gated && i + 1 < layers.len() {
                    // Side branch: the next layer's router on this layer's input. It joins
                    // the main stream before this layer's scratch can be reused.
                    gate_ready.record(&d.s)?;
                    gate_stream.wait(&gate_ready)?;
                    let [logits, picks, weights, unread] = &pregate;
                    d.op.linear(&gate_stream, mixed.ptr(), layers[i + 1].moe.router.ptr(), logits.ptr(),
                        dims.d, dims.num_experts, 1, Projection::Plain)?;
                    let next_mask = d.layer_live_mask(i + 1);
                    if next_mask != 0 {
                        d.q.mask_router_logits(
                            &gate_stream, logits.ptr(), next_mask, 1, dims.num_experts, dims.num_experts,
                        )?;
                    }
                    d.q.softmax_topk_calibrated(
                        &gate_stream, logits.ptr(), picks.ptr(), weights.ptr(), 1, dims.num_experts, dims.top_k, dims.norm_k)?;
                    d.op.publish_routes(&gate_stream, picks.ptr(), map + (dims.num_experts * 4) as u64,
                        hinted + ((i + 1) * WORDS * 4) as u64, unread.ptr(), None)?;
                    gate_done.record(&gate_stream)?;
                }
                if gated && i > 0 {
                    // The host has staged this layer's hinted experts and flushed the map.
                    // (Waiting on the side branch instead measured no faster.)
                    d.op.wait_flag(&d.s, hinted + ((i * WORDS + SLOTS_READY) * 4) as u64, fault, GRANT_TIMEOUT_NS)?;
                }
                let groups = [b.slots.ptr(), d.es.uids.ptr(), d.es.ucount.ptr(), d.es.members.ptr()];
                if split {
                    d.route_publish(&mixed, &l.moe, i, &b.picks, &b.weights, map, missing.ptr(), row, groups)?;
                    routes_ready.record(&d.s)?;
                } else {
                    // The router stores the miss mask that wait_routes reads. The host row,
                    // which only the host waits on, goes out on a side branch. It reads the
                    // map before its release, so before the host can change this layer's slots.
                    d.route(&mixed, &l.moe, Some(i), &b.picks, &b.weights, 1, Some((map, missing.ptr())))?;
                    routes_ready.record(&d.s)?;
                    publisher.wait(&routes_ready)?;
                    d.op.publish_routes(&publisher, b.picks.ptr(), map, row, 0, None)?;
                    published.record(&publisher)?;
                }
                // The routed branch owns ES and the output slots. The shared
                // expert uses dense scratch. Both read the same live mixed input.
                routed.wait(&routes_ready)?;
                let view = moe.view(dims.d, dims.moe_inter, Codebook::Mul1);
                let wave = |s: &Stream, sc: &Exl3MoeScratch, mapped: CuDevicePtr, wts: CuDevicePtr, part|
                    d.experts.run_moe_ext_pregrouped_part(s, &view, sc, mixed.ptr(), dims.d, InputDType::F32, mapped,
                        wts, b.routed.ptr(), 1, dims.top_k, true, dims.top_k, false, part);
                let wait = |s: &Stream, sc: &Exl3MoeScratch, mapped: CuDevicePtr| d.op.wait_routes(s, row,
                    missing.ptr(), b.picks.ptr(), map, moe.pool.vram_slots(), mapped, sc.uids.ptr(),
                    sc.ucount.ptr(), sc.members.ptr(), split, fault, GRANT_TIMEOUT_NS);
                if split {
                    // The hit wave stores each resident pick's output in d.es.slot_y.
                    wave(&routed, &d.es, b.slots.ptr(), 0, MoePart::All)?;
                }
                match (split, &miss_wave) {
                    (true, Some((miss_stream, miss_done, miss_es, miss_slots))) => {
                        // The miss wave waits and computes on its own scratch beside the hit wave,
                        // so a layer with no misses no longer pays for its empty kernels in series.
                        // The combine then reads hits from the hit wave's slot outputs as before.
                        miss_stream.wait(&routes_ready)?;
                        wait(miss_stream, miss_es, miss_slots.ptr())?;
                        wave(miss_stream, miss_es, miss_slots.ptr(), b.weights.ptr(), MoePart::Compute)?;
                        miss_done.record(miss_stream)?;
                        routed.wait(miss_done)?;
                        wave(&routed, miss_es, miss_slots.ptr(), b.weights.ptr(), MoePart::Combine(d.es.slot_y.ptr()))?;
                    }
                    _ => {
                        wait(&routed, &d.es, b.slots.ptr())?;
                        wave(&routed, &d.es, b.slots.ptr(), b.weights.ptr(), MoePart::All)?;
                    }
                }
                experts_done.record(&routed)?;
                let (shared, gate) = d.shared(&mixed, &l.moe, 1)?;
                d.s.wait(&experts_done)?;
                if !split {
                    // The next layer's router rewrites the picks this publish reads.
                    d.s.wait(&published)?;
                }
                // Plain apply needs the separate residual add before PLE, at a tap, or at the end.
                let tap_completed = d.captures_completed_tap(i);
                let residual = if fold_residual() && i != 0 && i + 1 < layers.len() && !tap_completed {
                    Some((shared, gate))
                } else {
                    d.q.shared_residual_add(&d.s, b.routed.ptr(), shared.ptr(), gate.ptr(), 1, dims.d)?;
                    None
                };
                if gated && i + 1 < layers.len() {
                    // The pre-gate side branch reads this layer's MoE input.
                    d.s.wait(&gate_done)?;
                }
                if tap_completed {
                    d.op.apply(&d.s, b.x.ptr(), post.ptr(), b.routed.ptr(), dims.d, dims.hd)?;
                    d.maybe_capture_completed_tap(i, b.x.ptr(), 0, 1)?;
                } else {
                    carry = Some((post, residual));
                }
            }
            if let Some((post, _)) = carry {
                d.op.apply(&d.s, b.x.ptr(), post.ptr(), b.routed.ptr(), dims.d, dims.hd)?;
            }
            Ok(())
        });
        let dense_split = short_split();
        let dense = capture(0, dense_split)?;
        let sparse = if d.has_attn_kv() && state.max_ctx > DENSE_LIMIT { Some(capture(state.max_ctx - 1, true)?) } else { None };
        let gated = (sparse.is_some() || dense_split) && pregate_max() > 0;
        Ok(Self { dims, resident: false, dense, sparse, rows, hints, _pregate: pregate.into(), pregate: gated,
                  adaptive: AdaptivePregate::new(pregate_adaptive()), dense_split, staged: Vec::new(), stats: [0; 4],
                  _miss: missing, _miss_wave: miss_wave, service: d.ctx.stream()?, done: d.ctx.event()? })
    }

    pub(super) fn run(&mut self, model: &mut Qwen4ExpModel, state: &Qwen4ExpState) -> Result<()> {
        let d = &model.dev;
        d.activate_kv_session(state)?;
        let pos = state.position;
        let is_sparse = d.has_attn_kv() && pos >= DENSE_LIMIT;
        let session = state.kv_session.as_deref().copied();
        let mut pool = d.kv_pool.as_ref().filter(|_| is_sparse).map(RefCell::borrow_mut);
        let ddr5_pool = d.ddr5_kv.as_ref().map(RefCell::borrow);
        if self.resident {
            debug_assert!(model.all_experts_vram_resident());
            model.moe.pool.flush_dev_map_if_dirty(&model.dev.s)?;
            let graph = if is_sparse {
                self.sparse.as_ref().unwrap_or(&self.dense)
            } else {
                &self.dense
            };
            let _ddr5_guard = ddr5_pool
                .as_deref()
                .map(m3tis_cache::ddr5_kv::Ddr5KvPool::prepare_graph_replay)
                .transpose()?;
            let guard = pool.as_deref_mut().map(|p| p.prepare_graph_replay(&d.s)).transpose()?;
            graph.launch(&d.s)?;
            if let Some(mut guard) = guard {
                for layer in 0..model.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn(_))).count() {
                    guard.service_graph_layer(session.ok_or("no active paged KV session")?, layer)?;
                }
                guard.finish()?;
            }
            model.moe.pool.stats.vram_hits += (model.layers.len() * self.dims.top_k) as u64;
            return Ok(());
        }
        // The host never clears a flag from an earlier launch still using the mapped allocation.
        self.done.synchronize()?;
        self.rows.as_mut_slice().fill(0);
        self.hints.as_mut_slice().fill(0);
        let words = self.rows.as_mut_ptr().cast::<u32>();
        let hints = self.hints.as_mut_ptr().cast::<u32>();
        let gated = self.pregate && (is_sparse || self.dense_split);
        let stage_this_step = gated && self.adaptive.should_stage();
        let mut step_miss_layers = 0usize;
        let mut step_staged_used = 0usize;
        let _ddr5_guard = ddr5_pool
            .as_deref()
            .map(m3tis_cache::ddr5_kv::Ddr5KvPool::prepare_graph_replay)
            .transpose()?;
        let mut kv_guard = pool.as_deref_mut().map(|p| p.prepare_graph_replay(&d.s)).transpose()?;
        let mut grants = Grants { words, hints, layers: model.layers.len(), stream: &d.s, armed: true };
        let runtime = &mut model.moe;
        runtime.pool.flush_dev_map_if_dirty(&d.s)?;
        let result = (|| -> Result<()> {
            let graph = if is_sparse { self.sparse.as_ref().unwrap_or(&self.dense) } else { &self.dense };
            graph.launch(&d.s)?;
            self.done.record(&d.s)?;
            let mut attn_layer = 0;
            for (layer, weights) in model.layers.iter().enumerate() {
                if let Some(guard) = &mut kv_guard && matches!(weights.mixer, Mixer::Attn(_)) {
                    guard.service_graph_layer(session.ok_or("no active paged KV session")?, attn_layer)?;
                    attn_layer += 1;
                }
                let ready = grants.word(layer, ROUTES_READY);
                let started = std::time::Instant::now();
                let mut spins = 0u32;
                let status = loop {
                    let status = ready.load(Ordering::Acquire);
                    if status != 0 { break status; }
                    spins += 1;
                    if spins == 2048 {
                        if d.s.is_complete()? && ready.load(Ordering::Acquire) == 0 {
                            return Err("Flash-Next graph completed before publishing a layer's routes".into());
                        }
                        if started.elapsed() > ROUTE_TIMEOUT {
                            return Err(format!("Flash-Next graph did not publish layer {layer} routes within {ROUTE_TIMEOUT:?}").into());
                        }
                        spins = 0;
                    }
                    std::hint::spin_loop();
                };
                let top_k = self.dims.top_k;
                let num_experts = self.dims.num_experts;
                let mut keys_buf = [0usize; crate::engine::MAX_MOE_TOP_K];
                let keys = &mut keys_buf[..top_k];
                for (slot, key) in keys.iter_mut().enumerate() {
                    // Only the GPU writes the IDs, before publishing this layer's ready flag.
                    let id = unsafe { words.add(layer * WORDS + slot).read_volatile() } as usize;
                    if id >= num_experts { return Err("invalid Flash-Next graph expert ID".into()); }
                    *key = layer * num_experts + id;
                }
                let mut ids_i32 = [0i32; crate::engine::MAX_MOE_TOP_K];
                for (dst, &k) in ids_i32[..top_k].iter_mut().zip(keys.iter()) {
                    *dst = (k - layer * num_experts) as i32;
                }
                dump_routes(1, layer, &ids_i32[..top_k]);
                if gated && layer > 0 {
                    let used = self.staged.iter().filter(|k| keys.contains(k)).count();
                    self.stats[2] += used as u64;
                    self.stats[3] += u64::from(status == 2);
                    step_staged_used += used;
                    step_miss_layers += usize::from(status == 2);
                }
                if let Err(error) = runtime.pool.demand_with_scales(
                    &self.service, layer * num_experts, num_experts, keys, &mut runtime.scales,
                ) {
                    // Finish any partially submitted transfers before the guard releases
                    // the graph. The authoritative pack can supply aborted slots on reset.
                    let _ = runtime.pool.copy_stream.synchronize();
                    let _ = self.service.synchronize();
                    return Err(error);
                }
                if status == 2 {
                    runtime.pool.flush_dev_map_if_dirty(&self.service)?;
                    self.service.synchronize()?;
                    grants.word(layer, SLOTS_READY).store(1, Ordering::Release);
                }
                if gated && layer + 1 < model.layers.len() {
                    if let Err(error) = self.prefetch(&grants, runtime, &d.s, layer + 1, stage_this_step) {
                        // As for a failed demand: finish partially submitted transfers before the
                        // guard releases the graph.
                        let _ = runtime.pool.copy_stream.synchronize();
                        let _ = self.service.synchronize();
                        return Err(error);
                    }
                }
            }
            if gated {
                self.adaptive.observe_step(step_miss_layers, step_staged_used);
            }
            runtime.pool.mark_compute_done(&d.s)?;
            Ok(())
        })();
        if result.is_err() && let Some(guard) = &kv_guard {
            // Release paging waits before the expert grant guard drains the graph.
            guard.signal_abort();
        }
        result?;
        grants.armed = false;
        if let Some(guard) = kv_guard {
            guard.finish()?;
        }
        Ok(())
    }

    /// Stage the hinted experts of `layer` that are not in VRAM, then release its route.
    fn prefetch(&mut self, grants: &Grants, runtime: &mut MoeRuntime, s: &Stream, layer: usize, stage: bool) -> Result<()> {
        let ready = grants.hint(layer, ROUTES_READY);
        let started = std::time::Instant::now();
        let mut spins = 0u32;
        let status = loop {
            let status = ready.load(Ordering::Acquire);
            if status != 0 { break status; }
            spins += 1;
            if spins == 2048 {
                if s.is_complete()? && ready.load(Ordering::Acquire) == 0 {
                    return Err("Flash-Next graph completed before publishing a layer's hints".into());
                }
                if started.elapsed() > ROUTE_TIMEOUT {
                    return Err(format!("Flash-Next graph did not publish layer {layer} hints within {ROUTE_TIMEOUT:?}").into());
                }
                spins = 0;
            }
            std::hint::spin_loop();
        };
        self.staged.clear();
        if status == 2 && stage {
            let top_k = self.dims.top_k;
            let num_experts = self.dims.num_experts;
            let mut keys_buf = [0usize; crate::engine::MAX_MOE_TOP_K];
            let keys = &mut keys_buf[..top_k];
            for (slot, key) in keys.iter_mut().enumerate() {
                let id = unsafe { grants.hints.add(layer * WORDS + slot).read_volatile() } as usize;
                if id >= num_experts { return Err("invalid Flash-Next pre-gate expert ID".into()); }
                *key = layer * num_experts + id;
            }
            // The map goes out only after the staged copies on the same stream, and the GPU
            // routes this layer only after the flag. Releasing the flag before the copies land
            // is unsafe: an unsynced map upload already queued on the copy stream reads the
            // host map late and can publish a staged slot before its transfer.
            let ranks = pregate_ranks().min(top_k);
            let staged = runtime.pool.prefetch_vram(&keys[..ranks], pregate_max(), &mut runtime.scales,
                &mut self.staged)?;
            if staged > 0 {
                runtime.pool.flush_dev_map_if_dirty(&self.service)?;
                self.service.synchronize()?;
            }
            self.stats[0] += 1;
            self.stats[1] += staged as u64;
        }
        grants.hint(layer, SLOTS_READY).store(1, Ordering::Release);
        Ok(())
    }

    /// After the replay completes, report a layer that stopped waiting for its slots and
    /// so computed with missing experts. The next `run` clears the word.
    pub(super) fn check_fault(&self, d: &Device) -> Result<()> {
        d.check_kv_fault()?;
        if self.resident {
            return Ok(());
        }
        let layers = self.rows.len() / (WORDS * 4) - 1;
        // The GPU stores the word with system-scope release before the replay completes.
        let word = unsafe { AtomicU32::from_ptr(self.rows.as_ptr().cast::<u32>().add(layers * WORDS).cast_mut()) };
        if word.load(Ordering::Acquire) != 0 {
            return Err("Flash-Next graph timed out waiting for expert slots".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_pregate_hysteresis_protects_warm_repeats_and_activates_on_misses() {
        let mut ctrl = AdaptivePregate::new(true);
        assert!(!ctrl.should_stage(), "starts paused so warm repeats do not thrash VRAM");
        for _ in 0..5 {
            ctrl.observe_step(2, 0);
            assert!(!ctrl.should_stage());
        }
        // Cold prompt arrives: activates immediately on first high-miss step.
        ctrl.observe_step(18, 0);
        assert!(ctrl.should_stage());
        // Staged hits keep raw miss signal high even when demand misses drop.
        ctrl.observe_step(4, 6);
        assert!(ctrl.should_stage());
        // Single low-miss dip does not flip off (hysteresis streak = 2).
        ctrl.observe_step(3, 1);
        assert!(ctrl.should_stage());
        ctrl.observe_step(2, 0);
        assert!(!ctrl.should_stage(), "turns off after two consecutive low-miss steps");

        let mut static_ctrl = AdaptivePregate::new(false);
        assert!(static_ctrl.should_stage());
        static_ctrl.observe_step(0, 0);
        static_ctrl.observe_step(0, 0);
        assert!(static_ctrl.should_stage(), "non-adaptive mode stays always on");
    }

    #[test]
    #[ignore = "requires CUDA mapped host memory and a physical graph replay"]
    fn unit5_graph_service_error_releases_later_layers() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.stream()?;
        let op = Qwen4ExpOps::load(&ctx)?;
        let picks = ctx.alloc_device(10 * 4)?;
        let map = ctx.alloc_device(512 * 4)?;
        let missing = ctx.alloc_device(4)?;
        let mut host = ctx.alloc_pinned(3 * WORDS * 4)?;
        let mapped = host.device_ptr()?;
        let fault = mapped + (2 * WORDS * 4) as u64;
        let groups = ctx.alloc_device(31 * 4)?;
        for i in 0..10 {
            stream.memset_d32_async(picks.at(i * 4), (7 + i) as u32, 1)?;
        }
        stream.memset_d32_async(map.ptr(), u32::MAX, 512)?;
        stream.synchronize()?;
        let graph = record(&stream, || {
            for layer in 0..2 {
                let row = mapped + (layer * WORDS * 4) as u64;
                op.publish_routes(&stream, picks.ptr(), map.ptr(), row, missing.ptr(), None)?;
                op.wait_routes(&stream, row, missing.ptr(), picks.ptr(), map.ptr(), 512,
                               groups.ptr(), groups.at(40), groups.at(80), groups.at(84), false,
                               fault, GRANT_TIMEOUT_NS)?;
            }
            Ok(())
        })?;
        for early_exit in [true, false] {
            host.as_mut_slice().fill(0);
            let words = host.as_mut_ptr().cast::<u32>();
            let mut grants = Grants { words, hints: std::ptr::null_mut(), layers: 2, stream: &stream, armed: true };
            graph.launch(&stream)?;
            for layer in 0..2 {
                let started = std::time::Instant::now();
                while grants.word(layer, ROUTES_READY).load(Ordering::Acquire) == 0 {
                    assert!(started.elapsed() < std::time::Duration::from_secs(10));
                    std::hint::spin_loop();
                }
                assert_eq!(grants.word(layer, ROUTES_READY).load(Ordering::Acquire), 2);
                assert_eq!(unsafe { words.add(layer * WORDS + 9).read_volatile() }, 16);
                if early_exit { break; }
                grants.word(layer, SLOTS_READY).store(1, Ordering::Release);
            }
            grants.armed = early_exit;
            drop(grants);
            stream.synchronize()?;
            assert_eq!(host.as_i32_mut()[WORDS + ROUTES_READY], 2);
            assert_eq!(host.as_i32_mut()[2 * WORDS], 0, "no wait timed out");
        }
        // The same captured graph handles all hits without a host grant.
        for i in 0..10 {
            stream.memset_d32_async(map.at((7 + i) * 4), (100 - i) as u32, 1)?;
        }
        host.as_mut_slice().fill(0);
        graph.launch(&stream)?;
        let mut result = ctx.alloc_pinned(31 * 4)?;
        unsafe { stream.dtoh_async(result.as_mut_ptr(), groups.ptr(), groups.len())?; }
        stream.synchronize()?;
        assert_eq!(host.as_i32_mut()[WORDS + ROUTES_READY], 1);
        let data = result.as_i32_mut();
        for i in 0..10 {
            assert_eq!((data[i], data[10 + i], data[21 + i]), (100 - i as i32, 100 - i as i32, i as i32));
        }
        assert_eq!(data[20], 10);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA mapped host memory and a physical graph replay"]
    fn unit5b_graph_wait_times_out_without_grant() -> Result<()> {
        const LAYERS: usize = 4;
        const TIMEOUT_NS: u64 = 200_000_000;
        let ctx = CudaContext::new(0)?;
        let stream = ctx.stream()?;
        let op = Qwen4ExpOps::load(&ctx)?;
        let picks = ctx.alloc_device(10 * 4)?;
        let map = ctx.alloc_device(512 * 4)?;
        let missing = ctx.alloc_device(4)?;
        let mut host = ctx.alloc_pinned((LAYERS + 1) * WORDS * 4)?;
        let mapped = host.device_ptr()?;
        let fault = mapped + (LAYERS * WORDS * 4) as u64;
        let groups = ctx.alloc_device(31 * 4)?;
        for i in 0..10 {
            stream.memset_d32_async(picks.at(i * 4), (7 + i) as u32, 1)?;
        }
        stream.memset_d32_async(map.ptr(), u32::MAX, 512)?;
        stream.synchronize()?;
        let graph = record(&stream, || {
            for layer in 0..LAYERS {
                let row = mapped + (layer * WORDS * 4) as u64;
                op.publish_routes(&stream, picks.ptr(), map.ptr(), row, missing.ptr(), None)?;
                op.wait_routes(&stream, row, missing.ptr(), picks.ptr(), map.ptr(), 512,
                               groups.ptr(), groups.at(40), groups.at(80), groups.at(84), false,
                               fault, TIMEOUT_NS)?;
            }
            Ok(())
        })?;
        // Every layer misses and the host never grants. The first wait times out, and the
        // fault releases the other three at once.
        host.as_mut_slice().fill(0);
        let started = std::time::Instant::now();
        graph.launch(&stream)?;
        stream.synchronize()?;
        let elapsed = started.elapsed();
        let words = host.as_i32_mut();
        assert_eq!(words[LAYERS * WORDS], 1, "fault word set");
        for layer in 0..LAYERS {
            assert_eq!(words[layer * WORDS + ROUTES_READY], 2, "layer {layer} published with misses");
        }
        assert!(elapsed >= std::time::Duration::from_nanos(TIMEOUT_NS), "{elapsed:?}");
        assert!(elapsed < std::time::Duration::from_nanos(2 * TIMEOUT_NS), "later layers waited: {elapsed:?}");
        Ok(())
    }

    #[test]
    fn unit5c_publish_and_wait_routes_support_top_k_4_and_16() -> Result<()> {
        let Ok(ctx) = CudaContext::new(0) else {
            return Ok(());
        };
        let stream = ctx.stream()?;
        for &(dim, e_cnt, top_k) in &[(2048usize, 256usize, 4usize), (2048, 256, 16), (2560, 512, 16)] {
            let op = Qwen4ExpOps::load_for_dim_with_top_k(&ctx, dim, top_k)?;
            let picks = ctx.alloc_device(top_k * 4)?;
            let map = ctx.alloc_device(e_cnt * 4)?;
            let missing = ctx.alloc_device(4)?;
            let mut host = ctx.alloc_pinned(2 * WORDS * 4)?;
            let mapped = host.device_ptr()?;
            let fault = mapped + (WORDS * 4) as u64;
            let groups = ctx.alloc_device((top_k * 3 + 1) * 4)?;
            for i in 0..top_k {
                stream.memset_d32_async(picks.at(i * 4), (10 + i * 3) as u32, 1)?;
            }
            stream.memset_d32_async(map.ptr(), u32::MAX, e_cnt)?;
            for i in 0..top_k {
                stream.memset_d32_async(map.at((10 + i * 3) * 4), (200 - i) as u32, 1)?;
            }
            host.as_mut_slice().fill(0);
            op.publish_routes(&stream, picks.ptr(), map.ptr(), mapped, missing.ptr(), None)?;
            op.wait_routes(
                &stream,
                mapped,
                missing.ptr(),
                picks.ptr(),
                map.ptr(),
                e_cnt,
                groups.ptr(),
                groups.at(top_k * 4),
                groups.at(2 * top_k * 4),
                groups.at((2 * top_k + 1) * 4),
                false,
                fault,
                GRANT_TIMEOUT_NS,
            )?;
            let mut result = ctx.alloc_pinned((top_k * 3 + 1) * 4)?;
            unsafe {
                stream.dtoh_async(result.as_mut_ptr(), groups.ptr(), result.len())?;
            }
            stream.synchronize()?;
            let words = host.as_i32_mut();
            assert_eq!(words[ROUTES_READY], 1, "all-hit status for dim={dim} top_k={top_k}");
            for i in 0..top_k {
                assert_eq!(words[i], (10 + i * 3) as i32);
            }
            let data = result.as_i32_mut();
            assert_eq!(data[2 * top_k], top_k as i32);
            for i in 0..top_k {
                assert_eq!(
                    (data[i], data[top_k + i], data[2 * top_k + 1 + i]),
                    (200 - i as i32, 200 - i as i32, i as i32)
                );
            }
        }
        Ok(())
    }
}
