//! Verify forwards of 2 to 8 rows (MTP speculative decode) replayed as CUDA graphs.
//!
//! Each graph records the eager verify forward (`Qwen4ExpModel::verify`) kernel for kernel:
//! per-row INT8 hyper-connection sites, the multi-row mixers reading the position from a
//! device word, and split hit/miss routed MoE waves overlapping host RAM->VRAM demand copies.
//! It also tees the compact GDN (`raw`, `a`, `b`) and PLE (`norm`) inputs into fixed replay
//! buffers and captures `commit_graphs` for `1..rows` so partial acceptance replays ONLY the
//! 36 GDN + 1 PLE recurrent updates (~0.35 ms) instead of re-running all 48 trunk layers.
use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

/// Widest verify graph: the q4_flash_decode and per-row HC site limit.
pub(in crate::qwen4_exp) const MAX_ROWS: usize = 8;
/// Words per layer in the mapped route rows: up to 128 expert IDs, the status, the grant.
const WORDS: usize = 160;
const STATUS: usize = 128;
const GRANT: usize = 129;
/// Control row offsets (at `layers * WORDS + offset`): timeout fault and layer-1 PLE ready flag.
const CTRL_FAULT: usize = 0;
const CTRL_PLE_READY: usize = 1;
/// Same bounds as the decode graph's waits (see `cache_graph`).
const GRANT_TIMEOUT_NS: u64 = 2_000_000_000;
const ROUTE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Each layer's routed experts run on a side branch beside the shared expert, as the decode
/// graph does; `M3TIS_QWEN4_VERIFY_OVERLAP=0` runs them after it on one stream.
fn overlap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_VERIFY_OVERLAP").as_deref() != Ok("0"))
}

/// Split resident vs missing routed experts into concurrent hit/miss waves inside `VerifyGraph`
/// (`M3TIS_QWEN4_VERIFY_SPLIT=0` restores single-wave wait-before-compute).
fn verify_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_VERIFY_SPLIT").as_deref() != Ok("0"))
}

/// Capture fast GDN+PLE replay-commit graphs for partial acceptance (`M3TIS_QWEN4_VERIFY_REPLAY=0`
/// falls back to re-running the accepted prefix through the full trunk).
fn verify_replay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_VERIFY_REPLAY").as_deref() != Ok("0"))
}

struct ReplayTrace {
    readonly_gdn: bool,
    _ple_norm: DeviceBuf,
    _gdn_raw: Vec<DeviceBuf>,
    _gdn_cv_layers: Vec<DeviceBuf>,
    _gdn_a: Vec<DeviceBuf>,
    _gdn_b: Vec<DeviceBuf>,
    _gdn_descs: Option<DeviceBuf>,
    _dummy_ple: DeviceBuf,
    _gdn_cv: Option<DeviceBuf>,
    _gdn_o: Option<DeviceBuf>,
    _gdn_pf_sc: Option<DeviceBuf>,
    commit_graphs: Vec<CudaGraphExec>,
}

struct SplitBranch {
    _miss_stream: Stream,
    _miss_done: Event,
    _miss_es: Exl3MoeScratch,
    _miss_slots: DeviceBuf,
    _miss_flags: DeviceBuf,
}

pub(super) struct VerifyGraph {
    dims: Qwen4Dims,
    resident: bool,
    rows: usize,
    has_ple: bool,
    dense: CudaGraphExec,
    sparse: Option<CudaGraphExec>,
    /// The rows' residual stacks: input embeddings expanded in place, output stacks after a run.
    x: DeviceBuf,
    taps: Option<DeviceBuf>,
    embedding: DeviceBuf,
    packed: DeviceBuf,
    position: DeviceBuf,
    host_embedding: PinnedHostBuf,
    host_packed: PinnedHostBuf,
    /// One route row per layer, then a control row (word 0 = timeout fault, word 1 = PLE ready).
    words: PinnedHostBuf,
    _missing: DeviceBuf,
    /// The overlapped routed branch: its stream, slots and output, which no scratch reuse touches.
    _routed: Option<(Stream, DeviceBuf, DeviceBuf)>,
    _split: Option<SplitBranch>,
    replay: Option<ReplayTrace>,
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

/// Abort sentinel distinct from `1` (successful grant): releases waiting kernels while instructing
/// `q4_wait_rows_split` to suppress unresolved miss-wave reads instead of trusting unpublished map slots.
const GRANT_ABORT: u32 = 2;

/// Releases every layer's grant and the PLE flag with abort status if the host stops servicing
/// a replay early, draining service and graph streams before returning.
struct Release<'a> {
    words: *mut u32,
    layers: usize,
    stream: &'a Stream,
    service: &'a Stream,
    armed: bool,
}

impl Release<'_> {
    fn word(&self, layer: usize, offset: usize) -> &AtomicU32 {
        // Page-aligned mapped allocation, one 512-byte row per layer, shared with the device
        // through system-scope atomics (see `cache_graph::Grants`).
        unsafe { AtomicU32::from_ptr(self.words.add(layer * WORDS + offset)) }
    }

    fn ctrl(&self, offset: usize) -> &AtomicU32 {
        unsafe { AtomicU32::from_ptr(self.words.add(self.layers * WORDS + offset)) }
    }
}

impl Drop for Release<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.service.synchronize();
            self.ctrl(CTRL_FAULT).store(1, Ordering::Release);
            self.ctrl(CTRL_PLE_READY).store(1, Ordering::Release);
            for layer in 0..self.layers {
                self.word(layer, GRANT).store(GRANT_ABORT, Ordering::Release);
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
        let has_ple = layers > 1;
        let resident = cache_graph::resident_graph_enabled() && model.all_experts_vram_resident();
        let n_gdn = model
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Gdn(_)))
            .count();
        let d = &mut model.dev;
        let dims = d.dims;
        let x = d.ctx.alloc_device(rows * dims.hd * 4)?;
        let embedding = d.ctx.alloc_device(rows * dims.d * 4)?;
        let packed = d.ctx.alloc_device(rows * dims.ngram_token_bytes)?;
        // Word five is the rotary offset the shared RoPE control also reads; it stays zero.
        let position = d.ctx.alloc_device(6 * 4)?;
        d.s.memset_d32_async(position.ptr(), 0, 6)?;
        let words = d.ctx.alloc_pinned(if resident { 4 } else { (layers + 1) * WORDS * 4 })?;
        let mapped = words.device_ptr()?;
        let fault = mapped + ((layers * WORDS + CTRL_FAULT) * 4) as u64;
        let ple_flag = mapped + ((layers * WORDS + CTRL_PLE_READY) * 4) as u64;
        let missing = d.ctx.alloc_device(4)?;
        let use_overlap = overlap();
        let use_split = !resident && use_overlap && verify_split();
        let branch = if use_overlap {
            Some((
                d.ctx.stream()?,
                d.ctx.alloc_device(rows * dims.top_k * 4)?,
                d.ctx.alloc_device(rows * dims.d * 4)?,
            ))
        } else {
            None
        };
        let split_branch = if use_split {
            Some((
                d.ctx.stream()?,
                d.ctx.event()?,
                Exl3MoeScratch::alloc(&d.ctx, rows, dims.top_k, dims.d, dims.moe_inter, 16)?,
                d.ctx.alloc_device(rows * dims.top_k * 4)?,
                d.ctx.alloc_device((rows * dims.top_k).next_multiple_of(128))?,
            ))
        } else {
            None
        };
        let (routes_ready, experts_done) = (d.ctx.event()?, d.ctx.event()?);

        // Allocate compact GDN + PLE replay buffers when replay commit is enabled.
        let readonly_gdn = verify_replay() && crate::hybridspec::hybridspec_enabled();
        let replay_bufs = if verify_replay() {
            let ple_norm = d.ctx.alloc_device(rows * dims.hd * 4)?;
            let mut gdn_raw = Vec::with_capacity(n_gdn);
            let mut gdn_cv_layers = Vec::with_capacity(if readonly_gdn { n_gdn } else { 0 });
            let mut gdn_a = Vec::with_capacity(n_gdn);
            let mut gdn_b = Vec::with_capacity(n_gdn);
            for _ in 0..n_gdn {
                gdn_raw.push(d.ctx.alloc_device(rows * dims.hd * 2)?);
                if readonly_gdn {
                    gdn_cv_layers.push(d.ctx.alloc_device(rows * dims.hd * 2)?);
                }
                gdn_a.push(d.ctx.alloc_device(rows * dims.gdn_v_heads * 4)?);
                gdn_b.push(d.ctx.alloc_device(rows * dims.gdn_v_heads * 4)?);
            }
            let dummy_ple = d.ctx.alloc_device(rows * dims.hd * 4)?;
            let (gdn_cv, gdn_o, gdn_pf_sc) = if readonly_gdn {
                (None, None, None)
            } else {
                (
                    Some(d.ctx.alloc_device(rows * dims.hd * 2)?),
                    Some(d.ctx.alloc_device(rows * dims.gdn_v_dim * 4)?),
                    Some(d.ctx.alloc_device(rows * (16 * 256 + dims.gdn_v_heads * 2) * 4)?),
                )
            };
            Some((ple_norm, gdn_raw, gdn_cv_layers, gdn_a, gdn_b, dummy_ple, gdn_cv, gdn_o, gdn_pf_sc))
        } else {
            None
        };

        let taps = match &model.dflash_taps {
            Some(capture) => Some(d.ctx.alloc_device(rows * capture.layers.len() * dims.d * 2)?),
            None => None,
        };
        let old = std::mem::replace(&mut d.scratch, Scratch::growing());
        d.decode_position = position.ptr();
        d.exact_rows.set(true);
        d.ark_verify_mode.set(true);
        d.gdn_readonly_verify.set(readonly_gdn);
        if let (Some(t), Some(capture)) = (&taps, &model.dflash_taps) {
            *d.tap_capture.borrow_mut() = Some(TapCapture::new(
                t.ptr(),
                capture,
                layers,
            ));
        }
        if let Some((ref ple_norm, ref gdn_raw, ref gdn_cv_layers, ref gdn_a, ref gdn_b, ..)) = replay_bufs {
            *d.replay_capture.borrow_mut() = Some(ReplayCapture {
                ple_norm: if has_ple { ple_norm.ptr() } else { 0 },
                gdn_raw: gdn_raw.iter().map(DeviceBuf::ptr).collect(),
                gdn_cv: gdn_cv_layers.iter().map(DeviceBuf::ptr).collect(),
                gdn_a: gdn_a.iter().map(DeviceBuf::ptr).collect(),
                gdn_b: gdn_b.iter().map(DeviceBuf::ptr).collect(),
                gdn_cursor: 0,
            });
        }

        let graphs = (|| {
            let d = &model.dev;
            let vram_slots = model.moe.pool.vram_slots();
            let view = model.moe.view(dims.d, dims.moe_inter, Codebook::Mul1);
            let mut capture = |pos: usize| {
                if let Some(rc) = d.replay_capture.borrow_mut().as_mut() {
                    rc.gdn_cursor = 0;
                }
                record_relaxed(&d.s, || {
                    for (i, l) in model.layers.iter().enumerate() {
                        if i == 1 {
                            if !resident {
                                d.op.wait_flag(&d.s, ple_flag, fault, GRANT_TIMEOUT_NS)?;
                            }
                            d.ple_from_device(&x, &model.ple, packed.ptr(), state.ple_conv.ptr(), rows)?;
                        }
                        let (mixed, post) = d.mlp_input_layer(&x, l, i, 0, &mut state.mixers[i], pos, rows)?;
                        let picks = d.temp(rows * dims.top_k * 4)?;
                        let weights = d.temp(rows * dims.top_k * 4)?;
                        d.route(&mixed, &l.moe, Some(i), &picks, &weights, rows, None)?;
                        let map = model.moe.pool.dev_map_ptr() + (i * dims.num_experts * 4) as u64;
                        let row = mapped + (i * WORDS * 4) as u64;
                        if resident {
                            if let Some((stream, slots, routed)) = &branch {
                                routes_ready.record(&d.s)?;
                                stream.wait(&routes_ready)?;
                                d.remap.remap_i32(
                                    stream, picks.ptr(), slots.ptr(), map,
                                    (rows * dims.top_k) as i32, dims.num_experts as i32,
                                    dims.num_experts as i32, vram_slots as i32,
                                )?;
                                d.experts.run_moe_ext(
                                    stream, &view, &d.es, mixed.ptr(), dims.d, InputDType::F32,
                                    slots.ptr(), weights.ptr(), routed.ptr(), rows, dims.top_k,
                                    true, rows * dims.top_k, false,
                                )?;
                                experts_done.record(stream)?;
                                let (shared, gate) = d.shared(&mixed, &l.moe, rows)?;
                                d.s.wait(&experts_done)?;
                                d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), rows, dims.d)?;
                                d.op.apply(&d.s, x.ptr(), post.ptr(), routed.ptr(), dims.d, rows * dims.hd)?;
                            } else {
                                let (shared, gate) = d.shared(&mixed, &l.moe, rows)?;
                                let routed = d.routed(&mixed, &model.moe, i, &picks, &weights, rows, rows * dims.top_k)?;
                                d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), rows, dims.d)?;
                                d.op.apply(&d.s, x.ptr(), post.ptr(), routed.ptr(), dims.d, rows * dims.hd)?;
                            }
                        } else if let (
                            Some((routed_stream, hit_slots, routed_out)),
                            Some((miss_stream, miss_done, miss_es, miss_slots, miss_flags)),
                        ) = (&branch, &split_branch)
                        {
                            // Split-wave verify: hits run immediately beside host demand & shared expert;
                            // misses run on `miss_stream` once granted; combine joins in exact slot order.
                            d.op.publish_rows_split(
                                &d.s,
                                picks.ptr(),
                                map,
                                row,
                                missing.ptr(),
                                hit_slots.ptr(),
                                miss_flags.ptr(),
                                vram_slots,
                                rows * dims.top_k,
                            )?;
                            routes_ready.record(&d.s)?;
                            routed_stream.wait(&routes_ready)?;
                            d.experts.run_moe_ext_part(
                                routed_stream,
                                &view,
                                &d.es,
                                mixed.ptr(),
                                dims.d,
                                InputDType::F32,
                                hit_slots.ptr(),
                                0,
                                routed_out.ptr(),
                                rows,
                                dims.top_k,
                                true,
                                rows * dims.top_k,
                                false,
                                MoePart::All,
                            )?;
                            miss_stream.wait(&routes_ready)?;
                            d.op.wait_rows_split(
                                miss_stream,
                                row + (GRANT * 4) as u64,
                                missing.ptr(),
                                picks.ptr(),
                                map,
                                miss_flags.ptr(),
                                miss_slots.ptr(),
                                vram_slots,
                                rows * dims.top_k,
                                fault,
                                GRANT_TIMEOUT_NS,
                            )?;
                            d.experts.run_moe_ext_part(
                                miss_stream,
                                &view,
                                miss_es,
                                mixed.ptr(),
                                dims.d,
                                InputDType::F32,
                                miss_slots.ptr(),
                                weights.ptr(),
                                routed_out.ptr(),
                                rows,
                                dims.top_k,
                                true,
                                rows * dims.top_k,
                                false,
                                MoePart::Compute,
                            )?;
                            miss_done.record(miss_stream)?;
                            routed_stream.wait(miss_done)?;
                            d.experts.run_moe_ext_part(
                                routed_stream,
                                &view,
                                miss_es,
                                mixed.ptr(),
                                dims.d,
                                InputDType::F32,
                                miss_slots.ptr(),
                                weights.ptr(),
                                routed_out.ptr(),
                                rows,
                                dims.top_k,
                                true,
                                rows * dims.top_k,
                                false,
                                MoePart::Combine(d.es.slot_y.ptr()),
                            )?;
                            experts_done.record(routed_stream)?;
                            let (shared, gate) = d.shared(&mixed, &l.moe, rows)?;
                            d.s.wait(&experts_done)?;
                            d.q.shared_residual_add(&d.s, routed_out.ptr(), shared.ptr(), gate.ptr(), rows, dims.d)?;
                            d.op.apply(&d.s, x.ptr(), post.ptr(), routed_out.ptr(), dims.d, rows * dims.hd)?;
                        } else {
                            d.op.publish_rows(&d.s, picks.ptr(), map, row, missing.ptr(), rows * dims.top_k)?;
                            if let Some((stream, slots, routed)) = &branch {
                                routes_ready.record(&d.s)?;
                                stream.wait(&routes_ready)?;
                                d.op.wait_rows(stream, row + (GRANT * 4) as u64, missing.ptr(), fault, GRANT_TIMEOUT_NS)?;
                                d.remap.remap_i32(stream, picks.ptr(), slots.ptr(), map, (rows * dims.top_k) as i32,
                                    dims.num_experts as i32, dims.num_experts as i32, vram_slots as i32)?;
                                d.experts.run_moe_ext(stream, &view, &d.es, mixed.ptr(), dims.d,
                                    InputDType::F32, slots.ptr(), weights.ptr(), routed.ptr(), rows, dims.top_k, true,
                                    rows * dims.top_k, false)?;
                                experts_done.record(stream)?;
                                let (shared, gate) = d.shared(&mixed, &l.moe, rows)?;
                                d.s.wait(&experts_done)?;
                                d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), rows, dims.d)?;
                                d.op.apply(&d.s, x.ptr(), post.ptr(), routed.ptr(), dims.d, rows * dims.hd)?;
                            } else {
                                let (shared, gate) = d.shared(&mixed, &l.moe, rows)?;
                                d.op.wait_rows(&d.s, row + (GRANT * 4) as u64, missing.ptr(), fault, GRANT_TIMEOUT_NS)?;
                                let routed = d.routed(&mixed, &model.moe, i, &picks, &weights, rows, rows * dims.top_k)?;
                                d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), rows, dims.d)?;
                                d.op.apply(&d.s, x.ptr(), post.ptr(), routed.ptr(), dims.d, rows * dims.hd)?;
                            }
                        }
                        d.maybe_capture_completed_tap(i, x.ptr(), 0, rows)?;
                    }
                    Ok(())
                })
            };
            let dense = capture(0)?;
            let sparse = if d.has_attn_kv() && state.max_ctx > DENSE_LIMIT {
                Some(capture(state.max_ctx - rows)?)
            } else {
                None
            };
            Ok::<_, Box<dyn std::error::Error>>((dense, sparse))
        })();

        let d = &mut model.dev;
        *d.tap_capture.borrow_mut() = None;
        *d.replay_capture.borrow_mut() = None;
        d.gdn_readonly_verify.set(false);
        d.ark_verify_mode.set(false);
        d.exact_rows.set(false);
        d.decode_position = 0;
        let scratch = std::mem::replace(&mut d.scratch, old);
        scratch.seal();
        let (dense, sparse) = graphs?;

        // Capture lightweight GDN+PLE replay-commit graphs.
        // In HybridSpec read-only mode, captures `1..=rows` using 2 fused multi-layer launches
        // (eliminating the 115 MiB GDN snapshot and 72 sequential per-layer launches!).
        let replay = if let Some((ple_norm, gdn_raw, gdn_cv_layers, gdn_a, gdn_b, dummy_ple, gdn_cv, gdn_o, gdn_pf_sc)) = replay_bufs {
            let d = &model.dev;
            if readonly_gdn {
                let gdn_descs = if n_gdn > 0 {
                    let mut descs = Vec::with_capacity(n_gdn);
                    let mut gi = 0usize;
                    for (layer, mstate) in model.layers.iter().zip(&state.mixers) {
                        if let (Mixer::Gdn(gdn), MixerState::Gdn { conv, recurrent }) = (&layer.mixer, mstate) {
                            descs.push(GdnCommitLayerDesc {
                                qkv_raw: gdn_raw[gi].ptr(),
                                conv_state: conv.ptr(),
                                qkv_conv: gdn_cv_layers[gi].ptr(),
                                a_f32: gdn_a[gi].ptr(),
                                b_f32: gdn_b[gi].ptr(),
                                a_log: gdn.a_log.ptr(),
                                dt_bias: gdn.dt.ptr(),
                                s_io: recurrent.ptr(),
                            });
                            gi += 1;
                        }
                    }
                    let bytes = descs.len() * std::mem::size_of::<GdnCommitLayerDesc>();
                    let buf = d.ctx.alloc_device(bytes)?;
                    unsafe {
                        d.s.htod_async(buf.ptr(), descs.as_ptr() as *const u8, bytes)?;
                    }
                    d.s.synchronize()?;
                    Some(buf)
                } else {
                    None
                };
                let mut commit_graphs = Vec::with_capacity(rows);
                for keep in 1..=rows {
                    let g = record_relaxed(&d.s, || {
                        if has_ple && keep < rows {
                            d.op.ple_conv(
                                &d.s,
                                dummy_ple.ptr(),
                                dummy_ple.ptr(),
                                ple_norm.ptr(),
                                model.ple.conv.ptr(),
                                state.ple_conv.ptr(),
                                dims.hd,
                                keep,
                            )?;
                        }
                        if let Some(ref descs_buf) = gdn_descs {
                            d.q.conv1d_commit_multi(
                                &d.s,
                                descs_buf.ptr(),
                                n_gdn,
                                keep,
                                dims.hd,
                                dims.hd,
                                0,
                            )?;
                            if crate::hybridspec::hybridspec_wy_enabled() {
                                d.q.gdn_commit_wy_multi(
                                    &d.s,
                                    descs_buf.ptr(),
                                    n_gdn,
                                    keep,
                                    16,
                                    dims.gdn_v_heads,
                                    dims.gdn_v_heads,
                                    0,
                                )?;
                            } else {
                                d.q.gdn_commit_exact_multi(
                                    &d.s,
                                    descs_buf.ptr(),
                                    n_gdn,
                                    keep,
                                    16,
                                    dims.gdn_v_heads,
                                    dims.gdn_v_heads,
                                    0,
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                    commit_graphs.push(g);
                }
                Some(ReplayTrace {
                    readonly_gdn: true,
                    _ple_norm: ple_norm,
                    _gdn_raw: gdn_raw,
                    _gdn_cv_layers: gdn_cv_layers,
                    _gdn_a: gdn_a,
                    _gdn_b: gdn_b,
                    _gdn_descs: gdn_descs,
                    _dummy_ple: dummy_ple,
                    _gdn_cv: gdn_cv,
                    _gdn_o: gdn_o,
                    _gdn_pf_sc: gdn_pf_sc,
                    commit_graphs,
                })
            } else {
                let gdn_cv_buf = gdn_cv.as_ref().unwrap();
                let gdn_o_buf = gdn_o.as_ref().unwrap();
                let gdn_pf_sc_buf = gdn_pf_sc.as_ref().unwrap();
                let mut commit_graphs = Vec::with_capacity(rows - 1);
                for keep in 1..rows {
                    let g = record_relaxed(&d.s, || {
                        if has_ple {
                            d.op.ple_conv(
                                &d.s,
                                dummy_ple.ptr(),
                                dummy_ple.ptr(),
                                ple_norm.ptr(),
                                model.ple.conv.ptr(),
                                state.ple_conv.ptr(),
                                dims.hd,
                                keep,
                            )?;
                        }
                        let mut gi = 0usize;
                        for (layer, mstate) in model.layers.iter().zip(&state.mixers) {
                            if let (Mixer::Gdn(gdn), MixerState::Gdn { conv, recurrent }) = (&layer.mixer, mstate) {
                                if keep == 1 && fused_gdn() {
                                    d.op.gdn_conv_step(
                                        &d.s,
                                        gdn_raw[gi].ptr(),
                                        gdn.conv.ptr(),
                                        conv.ptr(),
                                        gdn_a[gi].ptr(),
                                        gdn_b[gi].ptr(),
                                        gdn.a_log.ptr(),
                                        gdn.dt.ptr(),
                                        recurrent.ptr(),
                                        gdn_o_buf.ptr(),
                                        d.gdn_done.ptr(),
                                    )?;
                                } else {
                                    d.q.conv1d_silu(
                                        &d.s,
                                        gdn_raw[gi].ptr(),
                                        gdn.conv.ptr(),
                                        conv.ptr(),
                                        gdn_cv_buf.ptr(),
                                        keep,
                                        dims.hd,
                                        true,
                                    )?;
                                    if keep > 1 && gdn_prefill() {
                                        d.op.gdn_prefill(
                                            &d.s,
                                            gdn_cv_buf.ptr(),
                                            gdn_a[gi].ptr(),
                                            gdn_b[gi].ptr(),
                                            gdn.a_log.ptr(),
                                            gdn.dt.ptr(),
                                            recurrent.ptr(),
                                            gdn_o_buf.ptr(),
                                            gdn_pf_sc_buf.ptr(),
                                            keep,
                                            16,
                                            dims.gdn_v_heads,
                                        )?;
                                    } else {
                                        d.q.gdn_step(
                                            &d.s,
                                            gdn_cv_buf.ptr(),
                                            gdn_a[gi].ptr(),
                                            gdn_b[gi].ptr(),
                                            gdn.a_log.ptr(),
                                            gdn.dt.ptr(),
                                            recurrent.ptr(),
                                            recurrent.ptr(),
                                            gdn_o_buf.ptr(),
                                            keep,
                                            16,
                                            dims.gdn_v_heads,
                                        )?;
                                    }
                                }
                                gi += 1;
                            }
                        }
                        Ok(())
                    })?;
                    commit_graphs.push(g);
                }
                Some(ReplayTrace {
                    readonly_gdn: false,
                    _ple_norm: ple_norm,
                    _gdn_raw: gdn_raw,
                    _gdn_cv_layers: gdn_cv_layers,
                    _gdn_a: gdn_a,
                    _gdn_b: gdn_b,
                    _gdn_descs: None,
                    _dummy_ple: dummy_ple,
                    _gdn_cv: gdn_cv,
                    _gdn_o: gdn_o,
                    _gdn_pf_sc: gdn_pf_sc,
                    commit_graphs,
                })
            }
        } else {
            None
        };

        let d = &model.dev;
        Ok(Self {
            dims,
            resident,
            rows,
            has_ple,
            dense,
            sparse,
            x,
            taps,
            embedding,
            packed,
            position,
            host_embedding: d.ctx.alloc_pinned(rows * dims.d * 4)?,
            host_packed: d.ctx.alloc_pinned(rows * dims.ngram_token_bytes)?,
            words,
            _missing: missing,
            _routed: branch,
            _split: split_branch.map(|(_miss_stream, _miss_done, _miss_es, _miss_slots, _miss_flags)| {
                SplitBranch { _miss_stream, _miss_done, _miss_es, _miss_slots, _miss_flags }
            }),
            replay,
            service: d.ctx.stream()?,
            input_done: d.ctx.event()?,
            done: d.ctx.event()?,
            _scratch: scratch,
        })
    }

    /// The rows' output stacks of the last run.
    pub(super) fn stacks(&self) -> CuDevicePtr {
        self.x.ptr()
    }

    /// Fixed `[rows, n_taps * D]` BF16 DFlash2 tap buffer captured inside the verify graph.
    pub(super) fn taps(&self) -> Option<CuDevicePtr> {
        self.taps.as_ref().map(DeviceBuf::ptr)
    }

    pub(super) fn is_readonly_gdn(&self) -> bool {
        self.replay.as_ref().is_some_and(|r| r.readonly_gdn)
    }

    /// Replay only the GDN + PLE recurrent transitions for `accepted_tokens`.
    /// In read-only GDN mode (`readonly_gdn == true`), handles `1..=self.rows` (for `keep == self.rows`,
    /// `ple_conv`/`history`/`position` were already advanced by `run` so only GDN is committed).
    pub(super) fn replay_commit(
        &self,
        model: &Qwen4ExpModel,
        state: &mut Qwen4ExpState,
        accepted_tokens: &[i32],
    ) -> Result<bool> {
        let Some(ref replay) = self.replay else {
            return Ok(false);
        };
        let keep = accepted_tokens.len();
        if replay.readonly_gdn {
            if keep == 0 || keep > self.rows {
                return Ok(false);
            }
            replay.commit_graphs[keep - 1].launch(&model.dev.s)?;
            if keep < self.rows {
                let eos = model.cfg.eos;
                for &t in accepted_tokens {
                    state.history = if t == eos { [t, t] } else { [state.history[1], t] };
                }
                state.position += keep;
            }
            return Ok(true);
        }
        if keep == 0 || keep >= self.rows {
            return Ok(false);
        }
        replay.commit_graphs[keep - 1].launch(&model.dev.s)?;
        let eos = model.cfg.eos;
        for &t in accepted_tokens {
            state.history = if t == eos { [t, t] } else { [state.history[1], t] };
        }
        state.position += keep;
        Ok(true)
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
        let sparse = model.dev.has_attn_kv() && state.position + rows > DENSE_LIMIT;
        if sparse && self.sparse.is_none() {
            return Err("Flash-Next verify graph has no sparse regime".into());
        }
        let mut pending = if self.has_ple {
            Some(model.store.start(tokens, state.history)?)
        } else {
            None
        };
        let d = &model.dev;
        d.activate_kv_session(state)?;
        state.write_graph_position(&d.s, &self.position)?;
        let session = state.kv_session.as_deref().copied();
        let mut pool = d.kv_pool.as_ref().filter(|_| sparse).map(RefCell::borrow_mut);
        let ddr5_pool = d.ddr5_kv.as_ref().map(RefCell::borrow);
        if self.resident {
            debug_assert!(model.all_experts_vram_resident());
            self.input_done.synchronize()?;
            model.embed.gather_f32(tokens, self.host_embedding.as_f32_mut());
            if let Some(p) = pending.take() {
                let packed = p.finish(&mut state.history)?;
                self.host_packed.as_mut_slice().copy_from_slice(&packed);
            }
            let d = &model.dev;
            let dims = self.dims;
            unsafe {
                d.s.htod_async(self.embedding.ptr(), self.host_embedding.as_ptr(), self.embedding.len())?;
                if self.has_ple {
                    d.s.htod_async(self.packed.ptr(), self.host_packed.as_ptr(), self.packed.len())?;
                }
            }
            self.input_done.record(&d.s)?;
            d.op.expand(&d.s, self.embedding.ptr(), self.x.ptr(), dims.d, rows * dims.hd)?;
            model.moe.pool.flush_dev_map_if_dirty(&d.s)?;
            let graph = if sparse { self.sparse.as_ref().unwrap() } else { &self.dense };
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
            model.moe.pool.stats.vram_hits += (model.layers.len() * rows * dims.top_k) as u64;
            state.position += rows;
            return Ok(());
        }
        // A previous run's host inputs and mapped rows must be idle before they are rewritten.
        self.done.synchronize()?;
        self.input_done.synchronize()?;
        model.embed.gather_f32(tokens, self.host_embedding.as_f32_mut());
        let d = &model.dev;
        let dims = self.dims;
        unsafe { d.s.htod_async(self.embedding.ptr(), self.host_embedding.as_ptr(), self.embedding.len())?; }
        self.input_done.record(&d.s)?;
        d.op.expand(&d.s, self.embedding.ptr(), self.x.ptr(), dims.d, rows * dims.hd)?;
        self.words.as_mut_slice().fill(0);
        let words = self.words.as_mut_ptr().cast::<u32>();
        let layers = model.layers.len();
        let runtime = &mut model.moe;
        if let Err(error) = runtime.pool.flush_dev_map_if_dirty(&d.s) {
            let _ = runtime.pool.copy_stream.synchronize();
            let _ = d.s.synchronize();
            return Err(error.into());
        }
        let _ddr5_guard = ddr5_pool
            .as_deref()
            .map(m3tis_cache::ddr5_kv::Ddr5KvPool::prepare_graph_replay)
            .transpose()?;
        let mut kv_guard = pool.as_deref_mut().map(|p| p.prepare_graph_replay(&d.s)).transpose()?;
        let mut release = Release { words, layers, stream: &d.s, service: &self.service, armed: true };
        let graph = if sparse { self.sparse.as_ref().unwrap() } else { &self.dense };
        let result = (|| -> Result<()> {
            graph.launch(&d.s)?;
            self.done.record(&d.s)?;
            let mut attn_layer = 0;
            for (layer, weights) in model.layers.iter().enumerate() {
                if layer == 1 {
                    // Finish layer-1 n-gram gather (overlapped with layer 0) and release PLE flag.
                    if let Some(p) = pending.take() {
                        let packed = p.finish(&mut state.history)?;
                        self.host_packed.as_mut_slice().copy_from_slice(&packed);
                        unsafe {
                            self.service.htod_async(
                                self.packed.ptr(),
                                self.host_packed.as_ptr(),
                                self.packed.len(),
                            )?;
                        }
                        self.service.synchronize()?;
                    }
                    release.ctrl(CTRL_PLE_READY).store(1, Ordering::Release);
                }
                if let Some(guard) = &mut kv_guard && matches!(weights.mixer, Mixer::Attn(_)) {
                    guard.service_graph_layer(session.ok_or("no active paged KV session")?, attn_layer)?;
                    attn_layer += 1;
                }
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
                let num_experts = dims.num_experts;
                let top_k = dims.top_k;
                let mut seen = [false; 512];
                let mut keys = Vec::with_capacity(rows * top_k);
                for slot in (0..rows * top_k).rev() {
                    // Only the GPU writes the IDs, before releasing this layer's status word.
                    let id = unsafe { words.add(layer * WORDS + slot).read_volatile() } as usize;
                    if id >= num_experts { return Err("invalid Flash-Next verify expert ID".into()); }
                    if !std::mem::replace(&mut seen[id], true) {
                        keys.push(layer * num_experts + id);
                    }
                }
                keys.reverse();
                if let Err(error) = runtime.pool.demand_with_scales(&self.service, layer * num_experts, num_experts, &keys, &mut runtime.scales) {
                    // Finish partially submitted transfers before the guard releases the graph.
                    let _ = runtime.pool.copy_stream.synchronize();
                    let _ = self.service.synchronize();
                    return Err(error);
                }
                if status == 2 {
                    if let Err(error) = runtime.pool.flush_dev_map_if_dirty(&self.service)
                        .and_then(|_| self.service.synchronize())
                    {
                        let _ = runtime.pool.copy_stream.synchronize();
                        let _ = self.service.synchronize();
                        return Err(error.into());
                    }
                    release.word(layer, GRANT).store(1, Ordering::Release);
                }
            }
            runtime.pool.mark_compute_done(&d.s)?;
            Ok(())
        })();
        if result.is_err() && let Some(guard) = &kv_guard {
            guard.signal_abort();
        }
        result?;
        release.armed = false;
        if let Some(guard) = kv_guard {
            guard.finish()?;
        }
        state.position += rows;
        Ok(())
    }

    /// After the replay completes: fail a run whose graph stopped waiting for expert slots.
    pub(super) fn check(&self, d: &Device) -> Result<()> {
        d.check_kv_fault()?;
        if self.resident {
            return Ok(());
        }
        let layers = self.words.len() / (WORDS * 4) - 1;
        // The GPU stores the word with system-scope release before the replay completes.
        let word = unsafe { AtomicU32::from_ptr(self.words.as_ptr().cast::<u32>().add(layers * WORDS + CTRL_FAULT).cast_mut()) };
        if word.load(Ordering::Acquire) != 0 {
            return Err("Flash-Next verify graph timed out waiting for expert slots".into());
        }
        Ok(())
    }
}
