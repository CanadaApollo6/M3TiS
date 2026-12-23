use super::{
    Ernie55Engine, Result, TraceFiles,
    batch::BranchCache,
    config::*,
    decode_graph::{self, LayerGraphs},
    download,
    state::{Ernie55State, HcaState, LayerState, MlaState, PARTIAL_BANKS},
    upload,
    weights::{
        Attention, DenseMode, DenseWeight, FeedForward, GroupedAttention, Hca, Layer, Mix, Mla,
        Mlp, Moe,
    },
};
use crate::glm53::ForwardOpts;
use m3tis_cache::{PF_RING_BUFS, PF_WAVE_SLOTS, TieredExpertPool};
use m3tis_cuda::ernie55_ops::{Bf16, Bytes, ExpertGroups, ExpertMatrix, F32, I32, KvCache, Tensor};
use m3tis_cuda::{CudaContext, DeviceBuf, Event, PinnedHostBuf, Stream};
use m3tis_format::reap::ReapProfile;
use std::ops::Range;
use std::sync::Arc;

const SELECTION: usize = IDX_TOPK + SWA;

fn slice_rows<'a, T: Copy>(
    tensor: Tensor<'a, T>,
    rows: &Range<usize>,
    width: usize,
) -> m3tis_cuda::Result<Tensor<'a, T>> {
    tensor.slice(rows.start * width, rows.len() * width)
}
const INDEX_SCRATCH_BYTES: usize = 16 << 20;
/// BF16 tile for FP8 prefill projections, at least 1,024 weight rows of the widest matrix.
const FP8_DEQUANT_BYTES: usize = 32 << 20;

/// A BF16 buffer, its first element and its row stride.
type Rows<'a> = (&'a DeviceBuf, usize, usize);

pub(super) struct Scratch {
    embed: DeviceBuf,
    pub(super) pos: DeviceBuf,
    residual: [DeviceBuf; 2],
    post: DeviceBuf,
    comb: DeviceBuf,
    pub(super) x: DeviceBuf,
    pub(super) y: DeviceBuf,
    shared: DeviceBuf,
    q_low: DeviceBuf,
    pub(super) kv: DeviceBuf,
    pub(super) kv_norm: DeviceBuf,
    q: DeviceBuf,
    q_nope: DeviceBuf,
    q_pe: DeviceBuf,
    k_pe: DeviceBuf,
    attn: DeviceBuf,
    mixed: DeviceBuf,
    grouped: DeviceBuf,
    gate: DeviceBuf,
    comp_kv: DeviceBuf,
    comp_score: DeviceBuf,
    idx_q: DeviceBuf,
    idx_k: DeviceBuf,
    idx_weights: DeviceBuf,
    idx_heads: DeviceBuf,
    idx_selected: DeviceBuf,
    idx_scores: Option<DeviceBuf>,
    idx_score_elements: usize,
    idx_indices: DeviceBuf,
    idx_lens: DeviceBuf,
    mlp_gate: DeviceBuf,
    mlp_up: DeviceBuf,
    mlp_hidden: DeviceBuf,
    latent_in: DeviceBuf,
    latent_out: DeviceBuf,
    router: DeviceBuf,
    router_ids: DeviceBuf,
    router_weights: DeviceBuf,
    router_ranks: DeviceBuf,
    expert_slots: DeviceBuf,
    expert_inters: DeviceBuf,
    expert_offsets: DeviceBuf,
    expert_group_counts: DeviceBuf,
    expert_tokens: DeviceBuf,
    expert_weights: DeviceBuf,
    expert_inverse: DeviceBuf,
    expert_mid: DeviceBuf,
    expert_out: DeviceBuf,
    fp8_dequant: Option<DeviceBuf>,
    pub(super) logits: DeviceBuf,
    pub(super) greedy_id: DeviceBuf,
    pub(super) greedy_value: DeviceBuf,
}

impl Scratch {
    pub(super) fn new(
        ctx: &Arc<CudaContext>,
        max_ctx: usize,
        rows: usize,
        batch: usize,
        dense_mode: DenseMode,
    ) -> Result<Self> {
        let a = |n| ctx.alloc_device(n);
        let bf = |n| a(rows * n * 2);
        let f32 = |n| a(rows * n * 4);
        let wide = |n| a(batch * n * 2);
        let mlp = || a((rows * DENSE_FFN).max(batch * LATENT) * 2);
        let idx_score_elements = (INDEX_SCRATCH_BYTES / 4).min(rows * max_ctx);
        Ok(Self {
            embed: bf(D)?,
            pos: a(batch * 4)?,
            residual: [wide(HC_STREAMS * D)?, wide(HC_STREAMS * D)?],
            post: a(batch * HC_STREAMS * 4)?,
            comb: a(batch * HC_STREAMS * HC_STREAMS * 4)?,
            x: wide(D)?,
            y: wide(D)?,
            shared: wide(D)?,
            q_low: bf(Q_RANK)?,
            kv: bf(MLA_STRIDE)?,
            kv_norm: bf(KV_RANK)?,
            q: bf(HEADS * KV_RANK)?,
            q_nope: bf(HEADS * MLA_NOPE)?,
            q_pe: bf(HEADS * ROPE)?,
            k_pe: bf(ROPE)?,
            attn: bf(HEADS * KV_RANK)?,
            mixed: bf(HEADS * KV_RANK)?,
            grouped: bf(O_GROUPS * O_RANK)?,
            gate: bf(HEADS * MLA_V)?,
            comp_kv: f32(KV_RANK)?,
            comp_score: f32(KV_RANK)?,
            idx_q: bf(HEADS * IDX_DIM)?,
            idx_k: bf(IDX_DIM)?,
            idx_weights: f32(HEADS)?,
            idx_heads: f32(8)?,
            idx_selected: f32(8)?,
            idx_scores: (max_ctx > SELECTION)
                .then(|| a(idx_score_elements * 4))
                .transpose()?,
            idx_score_elements,
            idx_indices: f32(SELECTION)?,
            idx_lens: f32(1)?,
            mlp_gate: mlp()?,
            mlp_up: mlp()?,
            mlp_hidden: mlp()?,
            latent_in: wide(LATENT)?,
            latent_out: wide(LATENT)?,
            router: a(batch * 2 * EXPERTS * 4)?,
            router_ids: a(batch * TOP_K * 4)?,
            router_weights: a(batch * TOP_K * 4)?,
            router_ranks: a(DECODE_ROWS * TOP_K * 4)?,
            expert_slots: a(EXPERTS * 4)?,
            expert_inters: a(EXPERTS * 4)?,
            expert_offsets: a(2 * EXPERTS * 4)?,
            expert_group_counts: a(EXPERTS * 4)?,
            expert_tokens: a(batch * TOP_K * 4)?,
            expert_weights: a(batch * TOP_K * 4)?,
            expert_inverse: a(batch * TOP_K * 4)?,
            expert_mid: wide(TOP_K * LATENT)?,
            expert_out: wide(TOP_K * LATENT)?,
            fp8_dequant: (matches!(dense_mode, DenseMode::Fp8) && batch > DECODE_ROWS)
                .then(|| a(FP8_DEQUANT_BYTES))
                .transpose()?,
            logits: a(DECODE_ROWS * VOCAB * 4)?,
            greedy_id: a(DECODE_ROWS * 4)?,
            greedy_value: a(DECODE_ROWS * 4)?,
        })
    }
}

pub(super) struct RouteIo {
    ids: PinnedHostBuf,
    weights: PinnedHostBuf,
    ranks: PinnedHostBuf,
    slots: PinnedHostBuf,
    inters: PinnedHostBuf,
    ready: Event,
    resident_ids: PinnedHostBuf,
    resident_rows: [usize; LAYERS - 1],
    // Route predictions from the most recent visit, ordered by router rank.
    recent: Vec<Vec<usize>>,
}

impl RouteIo {
    pub(super) fn new(ctx: &Arc<CudaContext>, batch: usize, layers: usize) -> Result<Self> {
        Ok(Self {
            ids: ctx.alloc_pinned(batch * TOP_K * 4)?,
            weights: ctx.alloc_pinned(batch * TOP_K * 4)?,
            ranks: ctx.alloc_pinned(DECODE_ROWS * TOP_K * 4)?,
            slots: ctx.alloc_pinned(DECODE_ROWS * TOP_K * 4)?,
            inters: ctx.alloc_pinned(DECODE_ROWS * TOP_K * 4)?,
            ready: ctx.event()?,
            resident_ids: ctx.alloc_pinned((LAYERS - 1) * DECODE_ROWS * TOP_K * 4)?,
            resident_rows: [0; LAYERS - 1],
            recent: vec![Vec::new(); layers],
        })
    }

    fn record_resident(
        &mut self,
        stream: &Stream,
        ids: &DeviceBuf,
        layer: usize,
        rows: usize,
    ) -> Result<()> {
        let offset = layer * DECODE_ROWS * TOP_K * 4;
        // Each layer has its own pinned range, read after the final stream drain.
        unsafe {
            stream.dtoh_async(
                self.resident_ids.as_mut_ptr().add(offset),
                ids.ptr(),
                rows * TOP_K * 4,
            )?;
        }
        self.resident_rows[layer] = rows;
        Ok(())
    }

    fn account_resident(&mut self, pool: &mut TieredExpertPool) -> Result<()> {
        for (layer, rows) in self.resident_rows.iter_mut().enumerate() {
            let start = layer * DECODE_ROWS * TOP_K;
            let ids = &self.resident_ids.as_i32_mut()[start..start + *rows * TOP_K];
            let mut selected = [false; EXPERTS];
            for &id in ids {
                let entry = selected
                    .get_mut(id as usize)
                    .ok_or("invalid ERNIE-5.5 resident expert ID")?;
                *entry = true;
            }
            for (id, &used) in selected.iter().enumerate() {
                if used {
                    let key = layer * EXPERTS + id;
                    pool.stats.vram_hits += 1;
                    pool.vram_cache.touch_hit(key);
                }
            }
            *rows = 0;
        }
        Ok(())
    }
}

impl Ernie55Engine {
    pub(crate) fn forward_prefill(&mut self, tokens: &[i32]) -> Result<()> {
        let tap_start = (self.state.pos + tokens.len()).saturating_sub(SWA);
        for batch in tokens.chunks(self.prefill_batch) {
            let start = self.state.pos;
            let rows = self.forward_rows(batch, false, None, tap_start)?;
            let end = start + rows;
            if end > tap_start && self.dspark.is_some() {
                self.ingest_draft(start.max(tap_start), rows.min(end - tap_start))?;
            }
        }
        Ok(())
    }

    /// Append up to eight verify rows and keep logits and DSpark taps for the surviving prefix.
    pub(crate) fn forward_decode_rows(
        &mut self,
        tokens: &[i32],
        cumulative_confidence: Option<&[f32]>,
    ) -> Result<usize> {
        if !(1..=DECODE_ROWS).contains(&tokens.len()) {
            return Err("ERNIE-5.5 decode requires 1 to 8 rows".into());
        }
        self.forward_rows(tokens, true, cumulative_confidence, self.state.pos)
    }

    fn forward_rows(
        &mut self,
        tokens: &[i32],
        decode: bool,
        cumulative_confidence: Option<&[f32]>,
        tap_start: usize,
    ) -> Result<usize> {
        let end = self.state.pos + tokens.len();
        if end > self.state.max_ctx || tokens.iter().any(|&id| !(0..VOCAB as i32).contains(&id)) {
            return Err("ERNIE-5.5 context or token ID out of range".into());
        }
        let prefill = !decode || self.reap_active();
        let ahead = if prefill {
            self.pool.pf_begin(&self.stream)?;
            (tokens.len() > self.chunk_rows)
                .then(|| AheadPlan::start(&mut self.pool))
                .flatten()
        } else {
            None
        };
        let run = self.run_target(
            tokens,
            decode,
            cumulative_confidence,
            tap_start,
            ahead.as_ref(),
        );
        if run.is_err() {
            let _ = self.pool.pf_reap_nvme_wave();
        }
        let drained = if prefill { self.pool.pf_end() } else { Ok(()) };
        match run.and_then(|rows| {
            drained?;
            Ok(rows)
        }) {
            Ok(rows) => {
                self.state.commit(&tokens[..rows]);
                self.state.record_partial_forward(end);
                Ok(rows)
            }
            Err(err) => {
                let _ = self.stream.synchronize();
                self.state.reset();
                if let Some(draft) = &mut self.dspark {
                    draft.reset();
                }
                Err(err)
            }
        }
    }

    fn run_target(
        &mut self,
        tokens: &[i32],
        decode: bool,
        cumulative_confidence: Option<&[f32]>,
        tap_start: usize,
        ahead: Option<&AheadPlan>,
    ) -> Result<usize> {
        let e = self;
        let reap_active = e.reap_active();
        e.route_io.resident_rows.fill(0);
        let s = &e.scratch;
        let pos = e.state.pos;
        let mut rows = tokens.len();
        let tile = if decode { rows } else { e.chunk_rows };
        let positions: Vec<i32> = (pos as i32..(pos + rows) as i32).collect();
        upload(&e.stream, &s.pos, &positions)?;
        for (i, tokens) in tokens.chunks(tile).enumerate() {
            s.embed(&e.stream, &e.glm, &e.weights.embed, tokens, i * tile)?;
        }
        let mut block = Block {
            stream: &e.stream,
            ops: &e.ops,
            dosa: e.dosa.as_ref(),
            glm: &e.glm,
            linear: &e.linear,
            add: &e.add,
            nv: &e.nv,
            cfg: &e.cfg,
            state: &e.state,
            expert_inters: &e.expert_inters,
            s,
            rows,
            end: pos + rows,
            offset: 0,
        };
        for (l, (w, st)) in e
            .weights
            .dense
            .layers
            .iter()
            .zip(&e.state.layers)
            .enumerate()
        {
            let mut graphs = if decode {
                e.decode_graphs.layer(rows, l)
            } else {
                None
            };
            let index_capacity = if matches!(st, LayerState::Mla(_))
                && let Some(g) = &mut graphs
            {
                g.selection_capacity(pos + rows, e.state.max_ctx)
            } else {
                pos + rows
            };
            if let (FeedForward::Moe(moe), Some(g)) = (&w.ffn, &mut graphs)
                && !reap_active
                && resident_layer(&e.pool, l - 1, e.fwd_opts)
            {
                block.rows = rows;
                block.offset = 0;
                block.end = pos + rows;
                e.pool.flush_dev_map_if_dirty(&e.stream)?;
                let map = e.pool.dev_map_ptr() + ((l - 1) * EXPERTS * 4) as u64;
                // The pool owns this fixed table and orders updates on the copy stream.
                let map = unsafe { I32::from_raw(&e.ctx, map, EXPERTS)? };
                decode_graph::launch(Some(&mut g.resident), &e.stream, || {
                    block.layer_attention(w, st, true, index_capacity)?;
                    block.pre(&w.ffn_mix, 1)?;
                    block.route(moe, false)?;
                    e.ops.map_expert_slots(
                        &e.stream,
                        I32::new(&s.router_ids)?,
                        map,
                        I32::new(&e.layer_inters)?.slice((l - 1) * EXPERTS, EXPERTS)?,
                        I32::new(&s.expert_slots)?,
                        I32::new(&s.expert_inters)?,
                        (rows * TOP_K) as u32,
                        EXPERTS as u32,
                    )?;
                    block.moe_shared(moe)?;
                    block.run_decode_experts(&e.pool)?;
                    block.moe_finish(moe)
                })?;
                e.route_io
                    .record_resident(&e.stream, &s.router_ids, l - 1, rows)?;
                e.pool.mark_compute_done(&e.stream)?;
            } else {
                for start in (0..rows).step_by(tile) {
                    block.rows = tile.min(rows - start);
                    block.offset = start;
                    block.end = pos + start + block.rows;
                    decode_graph::launch(
                        graphs.as_mut().map(|g| &mut g.attention),
                        &e.stream,
                        || {
                            block.layer_attention(
                                w,
                                st,
                                decode,
                                if decode { index_capacity } else { block.end },
                            )?;
                            if decode && let FeedForward::Moe(moe) = &w.ffn {
                                block.pre(&w.ffn_mix, 1)?;
                                block.route(moe, true)?;
                            }
                            Ok(())
                        },
                    )?;
                }
                if let FeedForward::Moe(moe) = &w.ffn {
                    block.rows = rows;
                    block.offset = 0;
                    block.end = pos + rows;
                    if !decode {
                        block.pre(&w.ffn_mix, 1)?;
                    }
                    let layer = l - 1;
                    let reap_arg = e
                        .reap_profile
                        .as_mut()
                        .map(|prof| (&e.ctx, prof, &mut e.reap_bufs));
                    rows = block.moe(
                        moe,
                        layer,
                        &mut e.pool,
                        &mut e.route_io,
                        if reap_active {
                            None
                        } else if decode {
                            Some(DecodeRouting {
                                opts: e.fwd_opts,
                                cumulative_confidence,
                                next_layer: (l + 1 < LAYERS).then_some(layer + 1),
                            })
                        } else if rows <= DECODE_ROWS {
                            Some(DecodeRouting {
                                opts: ForwardOpts {
                                    spec_prefetch_p: 0,
                                    ..ForwardOpts::default()
                                },
                                cumulative_confidence: None,
                                next_layer: None,
                            })
                        } else {
                            None
                        },
                        ahead,
                        decode,
                        graphs,
                        reap_arg,
                        e.reap_traces.as_mut(),
                    )?;
                }
            }
            if let Some(draft) = &e.dspark
                && let Ok(slot) = e
                    .weights
                    .dspark
                    .as_ref()
                    .unwrap()
                    .cfg
                    .target_layers
                    .binary_search(&l)
                && pos + rows > tap_start
            {
                let first = tap_start.saturating_sub(pos);
                draft.capture(
                    &e.stream,
                    &e.ops,
                    &e.glm,
                    &s.residual[0],
                    first,
                    rows - first,
                    slot,
                )?;
            }
        }
        if let Some(ref mut prof) = e.reap_profile {
            prof.add_tokens(rows as u64);
        }
        let (first, n) = if decode { (0, rows) } else { (rows - 1, 1) };
        e.project_logits(first, n)?;
        e.keep_logits(n - 1)?;
        e.stream.synchronize()?;
        e.route_io.account_resident(&mut e.pool)?;
        Ok(rows)
    }

    pub(super) fn keep_logits(&self, row: usize) -> Result<()> {
        self.stream.dtod_async(
            self.state.last_logits.ptr(),
            self.scratch.logits.at(row * VOCAB * 4),
            VOCAB * 4,
        )?;
        Ok(())
    }

    pub(super) fn forward_batch_rows(
        &mut self,
        branches: &mut [&mut BranchCache],
        tokens: &[i32],
    ) -> Result<()> {
        let e = self;
        let s = &e.scratch;
        let rows = branches.len();
        let positions: Vec<_> = branches.iter().map(|branch| branch.pos as i32).collect();
        upload(&e.stream, &s.pos, &positions)?;
        s.embed(&e.stream, &e.glm, &e.weights.embed, tokens, 0)?;
        let prefix = e.state.pos;
        let mut block = Block {
            stream: &e.stream,
            ops: &e.ops,
            dosa: e.dosa.as_ref(),
            glm: &e.glm,
            linear: &e.linear,
            add: &e.add,
            nv: &e.nv,
            cfg: &e.cfg,
            state: &e.state,
            expert_inters: &e.expert_inters,
            s,
            rows,
            end: 0,
            offset: 0,
        };
        let max_end = branches.iter().map(|branch| branch.pos + 1).max().unwrap();
        for (l, (w, shared)) in e
            .weights
            .dense
            .layers
            .iter()
            .zip(&e.state.layers)
            .enumerate()
        {
            block.pre(&w.attn_mix, 0)?;
            match (&w.attn, shared) {
                (Attention::Hca(w), LayerState::Hca(_)) => {
                    block.hca_project(w, e.state.max_ctx >= C128)?;
                    for (row, branch) in branches.iter().enumerate() {
                        let LayerState::Hca(cache) = &branch.layers[l] else {
                            return Err("ERNIE-5.5 batch layer weights and state disagree".into());
                        };
                        block.hca_cache(w, cache, row..row + 1, branch.pos + 1, false)?;
                    }
                    block.grouped_output(&w.attn, F32::new(&e.state.hca_rope)?)?;
                }
                (Attention::Mla(w), LayerState::Mla(shared)) => {
                    block.mla_project(w, max_end > SELECTION)?;
                    let prefix_mla = Bf16::new(&shared.mla_cache)?.slice(0, prefix * MLA_STRIDE)?;
                    let prefix_index =
                        Bf16::new(&shared.idx_k_cache)?.slice(0, prefix * IDX_DIM)?;
                    for (row, branch) in branches.iter().enumerate() {
                        let LayerState::Mla(cache) = &branch.layers[l] else {
                            return Err("ERNIE-5.5 batch layer weights and state disagree".into());
                        };
                        let index = Bf16::new(&cache.idx_k_cache)?;
                        let end = branch.pos + 1;
                        block.mla_cache(
                            w,
                            KvCache::split(prefix_mla, Bf16::new(&cache.mla_cache)?),
                            KvCache::split(prefix_index, index),
                            KvCache::split(prefix_index, index.slice(0, (end - prefix) * IDX_DIM)?),
                            row..row + 1,
                            end,
                            end > SELECTION,
                        )?;
                    }
                    block.mla_output(w)?;
                }
                _ => return Err("ERNIE-5.5 batch layer weights and state disagree".into()),
            }
            block.post(0)?;
            block.pre(&w.ffn_mix, 1)?;
            match &w.ffn {
                FeedForward::Dense(w) => {
                    block.mlp(w, &s.y)?;
                    block.post(1)?;
                }
                FeedForward::Moe(w) => {
                    block.moe(
                        w,
                        l - 1,
                        &mut e.pool,
                        &mut e.route_io,
                        Some(DecodeRouting {
                            // Each row is an independent decode anchor.
                            opts: ForwardOpts {
                                nvme_tail_row: 0,
                                nvme_prune_row: 0,
                                nvme_prune_prob: 0.0,
                                ..e.fwd_opts
                            },
                            cumulative_confidence: None,
                            next_layer: (l + 1 < LAYERS).then_some(l),
                        }),
                        None,
                        false,
                        e.decode_graphs.layer(rows, l),
                        None,
                        None,
                    )?;
                }
            }
        }
        e.project_logits(0, rows)?;
        for branch in branches {
            branch.pos += 1;
        }
        Ok(())
    }

    fn project_logits(&self, first: usize, rows: usize) -> Result<()> {
        let s = &self.scratch;
        let w = &self.weights.dense;
        s.contract(
            &self.stream,
            &self.ops,
            &self.cfg,
            &w.head_mix,
            first,
            rows,
            Some(&w.head_mix.norm),
        )?;
        w.head.project(
            &self.stream,
            &self.linear,
            s.x.ptr(),
            s.logits.ptr(),
            rows,
            D,
        )?;
        self.ops.multimax_f32(
            &self.stream,
            F32::new(&s.logits)?,
            F32::new(&w.ranges)?,
            F32::new(&w.ts)?,
            rows as u32,
            VOCAB as u32,
        )?;
        Ok(())
    }
}

impl Scratch {
    pub(super) fn embed(
        &self,
        stream: &Stream,
        glm: &m3tis_cuda::glm_ops::GlmOpsKernels,
        table: &crate::qwen35_moe::EmbedTable,
        tokens: &[i32],
        first: usize,
    ) -> Result<()> {
        let mut embed = vec![0u16; tokens.len() * D];
        table.gather_bf16(tokens, -1, None, &mut embed);
        upload(stream, &self.embed, &embed)?;
        glm.embed_broadcast_bf16(
            stream,
            self.embed.ptr(),
            self.residual[0].at(first * HC_STREAMS * D * 2),
            tokens.len(),
            D,
            HC_STREAMS,
        )?;
        Ok(())
    }

    pub(super) fn contract(
        &self,
        stream: &Stream,
        ops: &m3tis_cuda::ernie55_ops::Ernie55Ops,
        cfg: &Ernie55Config,
        mix: &Mix,
        first: usize,
        rows: usize,
        norm: Option<&DeviceBuf>,
    ) -> Result<()> {
        ops.hc_head(
            stream,
            Bf16::new(&self.residual[0])?.slice(first * HC_STREAMS * D, rows * HC_STREAMS * D)?,
            F32::new(&mix.projection)?,
            F32::new(&mix.scale)?,
            F32::new(&mix.bias)?,
            norm.map(Bf16::new).transpose()?,
            Bf16::new(&self.x)?,
            rows as u32,
            D as u32,
            cfg.eps,
            cfg.hc_eps,
            cfg.eps,
        )?;
        Ok(())
    }
}

pub(super) struct Block<'a> {
    pub(super) stream: &'a m3tis_cuda::Stream,
    pub(super) ops: &'a m3tis_cuda::ernie55_ops::Ernie55Ops,
    pub(super) dosa: Option<&'a m3tis_cuda::dosa_plus::DosaPlusOps>,
    pub(super) glm: &'a m3tis_cuda::glm_ops::GlmOpsKernels,
    pub(super) linear: &'a m3tis_cuda::linear::LinearKernels,
    pub(super) add: &'a m3tis_cuda::dflash_gen::DFlashGenKernels,
    pub(super) nv: &'a m3tis_cuda::nvfp4_moe::Nvfp4MoeKernels,
    pub(super) cfg: &'a Ernie55Config,
    pub(super) state: &'a Ernie55State,
    pub(super) expert_inters: &'a [i32],
    pub(super) s: &'a Scratch,
    pub(super) rows: usize,
    pub(super) end: usize,
    pub(super) offset: usize,
}

impl Block<'_> {
    pub(super) fn pre(&self, w: &Mix, src: usize) -> Result<()> {
        let s = self.s;
        self.ops.mhc_pre(
            self.stream,
            self.residual(src)?,
            F32::new(&w.projection)?,
            F32::new(&w.scale)?,
            F32::new(&w.bias)?,
            Bf16::new(&w.norm)?,
            F32::new(&s.post)?,
            F32::new(&s.comb)?,
            Bf16::new(&s.x)?,
            self.rows as u32,
            D as u32,
            self.cfg.eps,
            self.cfg.hc_eps,
            self.cfg.eps,
            self.cfg.sinkhorn_iters,
        )?;
        Ok(())
    }

    pub(super) fn post(&self, src: usize) -> Result<()> {
        let s = self.s;
        self.ops.mhc_post(
            self.stream,
            self.residual(src)?,
            Bf16::new(&s.y)?,
            F32::new(&s.post)?,
            F32::new(&s.comb)?,
            self.residual(1 - src)?,
            self.rows as u32,
            D as u32,
        )?;
        Ok(())
    }

    fn residual(&self, index: usize) -> Result<Bf16<'_>> {
        Ok(Bf16::new(&self.s.residual[index])?
            .slice(self.offset * HC_STREAMS * D, self.rows * HC_STREAMS * D)?)
    }

    fn positions(&self) -> Result<I32<'_>> {
        Ok(I32::new(&self.s.pos)?.slice(self.offset, self.rows)?)
    }

    pub(super) fn dense(&self, x: &DeviceBuf, w: &DenseWeight, out: &DeviceBuf) -> Result<()> {
        self.dense_at((x, 0, w.k()), w, (out, 0, w.n()))
    }

    pub(super) fn dense_at(
        &self,
        (x, x0, x_stride): Rows,
        w: &DenseWeight,
        (out, y0, y_stride): Rows,
    ) -> Result<()> {
        let (stream, rows) = (self.stream, self.rows);
        let bf16 = |weights: &DeviceBuf, first: usize, n: usize, k: usize| {
            self.linear.linear_bf16(
                stream,
                x.at(x0 * 2),
                x_stride,
                weights.ptr(),
                out.at((y0 + first) * 2),
                y_stride,
                rows,
                n,
                k,
                false,
            )
        };
        match w {
            DenseWeight::Q4(w) => self.linear.linear_q4(
                stream,
                x.at(x0 * 2),
                x_stride,
                w,
                out.at(y0 * 2),
                y_stride,
                rows,
                false,
            )?,
            DenseWeight::Bf16 { buf, n, k } => bf16(buf, 0, *n, *k)?,
            DenseWeight::Fp8 { w, scale, n, k } if rows <= DECODE_ROWS => {
                self.ops.linear_fp8_block128(
                    stream,
                    Bf16::new(x)?.slice(x0, (rows - 1) * x_stride + k)?,
                    Bytes::new(w)?,
                    F32::new(scale)?,
                    Bf16::new(out)?.slice(y0, (rows - 1) * y_stride + n)?,
                    rows as u32,
                    *n as u32,
                    *k as u32,
                    x_stride as u32,
                    y_stride as u32,
                    128,
                    128,
                )?
            }
            DenseWeight::Fp8 { w, scale, n, k } => {
                let temp = self
                    .s
                    .fp8_dequant
                    .as_ref()
                    .ok_or("missing ERNIE-5.5 FP8 prefill scratch")?;
                let (w, scale, scales) = (Bytes::new(w)?, F32::new(scale)?, k.div_ceil(128));
                // Tiles start on a scale block.
                let tile = temp.len() / 2 / k / 128 * 128;
                for first in (0..*n).step_by(tile) {
                    let n = tile.min(n - first);
                    self.ops.dequant_fp8_block128_to_bf16(
                        stream,
                        w.slice(first * k, n * k)?,
                        scale.slice(first / 128 * scales, n.div_ceil(128) * scales)?,
                        Bf16::new(temp)?,
                        n as u32,
                        *k as u32,
                        128,
                        128,
                    )?;
                    bf16(temp, first, n, *k)?;
                }
            }
        }
        Ok(())
    }

    fn bf16(
        &self,
        x: &DeviceBuf,
        w: &DeviceBuf,
        out: &DeviceBuf,
        n: usize,
        k: usize,
        f32: bool,
    ) -> Result<()> {
        self.linear.linear_bf16(
            self.stream,
            x.ptr(),
            k,
            w.ptr(),
            out.ptr(),
            n,
            self.rows,
            n,
            k,
            f32,
        )?;
        Ok(())
    }

    pub(super) fn norm(
        &self,
        x: &DeviceBuf,
        stride: usize,
        w: &DeviceBuf,
        out: &DeviceBuf,
        d: usize,
    ) -> Result<()> {
        self.glm.rmsnorm_bf16(
            self.stream,
            x.ptr(),
            stride,
            w.ptr(),
            out.ptr(),
            d,
            self.rows,
            d,
            self.cfg.eps,
        )?;
        Ok(())
    }

    fn query(&self, w: &super::weights::AttnCommon) -> Result<()> {
        let s = self.s;
        self.dense(&s.x, &w.qa, &s.q_low)?;
        self.norm(&s.q_low, Q_RANK, &w.qan, &s.q_low, Q_RANK)?;
        self.dense(&s.q_low, &w.qb, &s.q)?;
        self.dense(&s.x, &w.kva, &s.kv)?;
        self.norm(&s.kv, w.kva.n(), &w.kvan, &s.kv_norm, KV_RANK)?;
        Ok(())
    }

    fn attention_out(&self, w: &super::weights::AttnCommon, features: &DeviceBuf) -> Result<()> {
        let s = self.s;
        self.dense(&s.q_low, &w.gate, &s.gate)?;
        // Separate output keeps the checked kernel's read/write spans disjoint.
        self.ops.sigmoid_mul_bf16(
            self.stream,
            Bf16::new(features)?,
            Bf16::new(&s.gate)?,
            Bf16::new(&s.q)?,
            (self.rows * w.gate.n()) as u32,
        )?;
        self.dense(&s.q, &w.out, &s.y)
    }

    fn layer_attention(
        &self,
        w: &Layer,
        st: &LayerState,
        decode: bool,
        index_capacity: usize,
    ) -> Result<()> {
        self.pre(&w.attn_mix, 0)?;
        match (&w.attn, st) {
            (Attention::Hca(w), LayerState::Hca(st)) => {
                self.hca_project(w, st.comp_kv_cache.is_some())?;
                self.hca_cache(w, st, 0..self.rows, self.end, decode)?;
                self.grouped_output(&w.attn, F32::new(&self.state.hca_rope)?)?;
            }
            (Attention::Mla(w), LayerState::Mla(st)) => self.mla(w, st, index_capacity)?,
            _ => return Err("ERNIE-5.5 layer weights and state disagree".into()),
        }
        self.post(0)?;
        if let FeedForward::Dense(dense) = &w.ffn {
            self.pre(&w.ffn_mix, 1)?;
            self.mlp(dense, &self.s.y)?;
            self.post(1)?;
        }
        Ok(())
    }

    fn hca_project(&self, w: &Hca, compressed: bool) -> Result<()> {
        let s = self.s;
        self.query(&w.attn.common)?;
        if compressed {
            self.bf16(&s.x, &w.comp_kv, &s.comp_kv, KV_RANK, D, true)?;
            self.bf16(&s.x, &w.comp_gate, &s.comp_score, KV_RANK, D, true)?;
        }
        Ok(())
    }

    fn hca_cache(
        &self,
        w: &Hca,
        st: &HcaState,
        rows: Range<usize>,
        end: usize,
        decode: bool,
    ) -> Result<()> {
        let (s, stream) = (self.s, self.stream);
        let t = rows.len() as u32;
        let pos = slice_rows(self.positions()?, &rows, 1)?;
        let rope = F32::new(&self.state.hca_rope)?;
        let q = slice_rows(Bf16::new(&s.q)?, &rows, HEADS * KV_RANK)?;
        let ring = Bf16::new(&st.swa_kv_cache)?;
        self.ops.hca_qnorm_rope_kv_insert(
            stream,
            Some(q),
            slice_rows(Bf16::new(&s.kv_norm)?, &rows, KV_RANK)?,
            pos,
            rope,
            ring,
            t,
            SWA_RING as u32,
            self.cfg.eps,
        )?;
        let comp = st.comp_kv_cache.as_ref().map(Bf16::new).transpose()?;
        if let Some(comp) = comp {
            let ape = F32::new(&w.comp_ape)?;
            let norm = Bf16::new(&w.comp_norm)?;
            if decode {
                self.ops.hca_compress_two_banks(
                    stream,
                    slice_rows(F32::new(&s.comp_kv)?, &rows, KV_RANK)?,
                    slice_rows(F32::new(&s.comp_score)?, &rows, KV_RANK)?,
                    ape,
                    pos,
                    [
                        (
                            F32::new(&st.partial_kv[0])?,
                            F32::new(&st.partial_score[0])?,
                        ),
                        (
                            F32::new(&st.partial_kv[1])?,
                            F32::new(&st.partial_score[1])?,
                        ),
                    ],
                    norm,
                    rope,
                    comp,
                    t,
                    self.cfg.eps,
                )?;
            } else {
                let first = end - rows.len();
                let mut start = first;
                while start < end {
                    let block = start / C128;
                    let bank = block % PARTIAL_BANKS;
                    let n = ((block + 1) * C128).min(end) - start;
                    let row = start - first;
                    let tile = rows.start + row..rows.start + row + n;
                    self.ops.hca_compress_save_and_flush(
                        stream,
                        slice_rows(F32::new(&s.comp_kv)?, &tile, KV_RANK)?,
                        slice_rows(F32::new(&s.comp_score)?, &tile, KV_RANK)?,
                        ape,
                        pos.slice(row, n)?,
                        F32::new(&st.partial_kv[bank])?,
                        F32::new(&st.partial_score[bank])?,
                        norm,
                        rope,
                        comp,
                        n as u32,
                        self.cfg.eps,
                    )?;
                    start += n;
                }
            }
        }
        self.ops.hca_attend(
            stream,
            q,
            ring,
            comp,
            F32::new(&w.attn.common.sink)?,
            pos,
            None,
            slice_rows(Bf16::new(&s.attn)?, &rows, HEADS * KV_RANK)?,
            t,
            SWA_RING as u32,
            SWA as u32,
        )?;
        Ok(())
    }

    pub(super) fn dspark_attention(
        &self,
        w: &GroupedAttention,
        ring: &DeviceBuf,
        prefix: &DeviceBuf,
    ) -> Result<()> {
        self.query(&w.common)?;
        let rope = F32::new(&self.state.mla_rope)?;
        self.ops.hca_qnorm_rope_kv_insert(
            self.stream,
            Some(Bf16::new(&self.s.q)?),
            Bf16::new(&self.s.kv_norm)?,
            self.positions()?,
            rope,
            Bf16::new(ring)?,
            self.rows as u32,
            SWA_RING as u32,
            self.cfg.eps,
        )?;
        self.ops.hca_attend(
            self.stream,
            Bf16::new(&self.s.q)?,
            Bf16::new(ring)?,
            None,
            F32::new(&w.common.sink)?,
            self.positions()?,
            Some(I32::new(prefix)?),
            Bf16::new(&self.s.attn)?,
            self.rows as u32,
            SWA_RING as u32,
            SWA as u32,
        )?;
        self.grouped_output(w, rope)
    }

    fn grouped_output(&self, w: &GroupedAttention, rope: F32) -> Result<()> {
        let (s, t, stream) = (self.s, self.rows as u32, self.stream);
        let pos = self.positions()?;
        self.ops.vha_postmix_inv_rope(
            stream,
            Bf16::new(&s.attn)?,
            F32::new(&w.common.vha)?,
            pos,
            Some(rope),
            Bf16::new(&s.mixed)?,
            t,
            KV_RANK as u32,
        )?;
        for (g, proj) in w.grouped.iter().enumerate() {
            self.dense_at(
                (&s.mixed, g * D, O_GROUPS * D),
                proj,
                (&s.grouped, g * O_RANK, O_GROUPS * O_RANK),
            )?;
        }
        self.attention_out(&w.common, &s.grouped)
    }

    fn mla(&self, w: &Mla, st: &MlaState, index_capacity: usize) -> Result<()> {
        let sparse = index_capacity > SELECTION;
        let index = Bf16::new(&st.idx_k_cache)?;
        self.mla_project(w, sparse)?;
        self.mla_cache(
            w,
            Bf16::new(&st.mla_cache)?.into(),
            index.into(),
            if sparse {
                index.slice(0, index_capacity * IDX_DIM)?.into()
            } else {
                index.into()
            },
            0..self.rows,
            index_capacity,
            sparse,
        )?;
        self.mla_output(w)
    }

    fn mla_project(&self, w: &Mla, sparse: bool) -> Result<()> {
        let (s, stream) = (self.s, self.stream);
        self.query(&w.common)?;
        let head_width = MLA_NOPE + ROPE;
        self.glm.copy_bf16_strided(
            stream,
            s.q.ptr(),
            head_width,
            s.q_nope.ptr(),
            MLA_NOPE,
            self.rows * HEADS,
            MLA_NOPE,
        )?;
        self.glm.copy_bf16_strided(
            stream,
            s.q.at(MLA_NOPE * 2),
            head_width,
            s.q_pe.ptr(),
            ROPE,
            self.rows * HEADS,
            ROPE,
        )?;
        self.glm.copy_bf16_strided(
            stream,
            s.kv.at(KV_RANK * 2),
            MLA_STRIDE,
            s.k_pe.ptr(),
            ROPE,
            self.rows,
            ROPE,
        )?;
        self.glm.mla_absorb_q(
            stream,
            s.q_nope.ptr(),
            w.uk.ptr(),
            s.q.ptr(),
            self.rows,
            HEADS,
            MLA_NOPE,
            KV_RANK,
        )?;
        self.dense(&s.q_low, &w.idx_q, &s.idx_q)?;
        self.bf16(&s.x, &w.idx_k, &s.idx_k, IDX_DIM, D, false)?;
        if sparse {
            self.bf16(&s.x, &w.idx_w, &s.idx_weights, HEADS, D, true)?;
            if let Some(flash) = w.flash.as_ref().filter(|_| self.rows > DECODE_ROWS) {
                self.ops.flashindexer_select(
                    stream,
                    Bf16::new(&s.x)?,
                    Bf16::new(&flash.gate)?,
                    F32::new(&flash.bias)?,
                    F32::new(&s.idx_weights)?,
                    I32::new(&s.idx_heads)?,
                    F32::new(&s.idx_selected)?,
                    self.rows as u32,
                    D as u32,
                )?;
            }
        }
        Ok(())
    }

    fn mla_cache(
        &self,
        w: &Mla,
        mla: KvCache<'_>,
        index: KvCache<'_>,
        index_scored: KvCache<'_>,
        rows: Range<usize>,
        index_capacity: usize,
        sparse: bool,
    ) -> Result<()> {
        let (s, stream) = (self.s, self.stream);
        let t = rows.len() as u32;
        let pos = slice_rows(self.positions()?, &rows, 1)?;
        let rope = F32::new(&self.state.mla_rope)?;
        let q_pe = slice_rows(Bf16::new(&s.q_pe)?, &rows, HEADS * ROPE)?;
        self.ops.dsa_rope_store(
            stream,
            q_pe,
            slice_rows(Bf16::new(&s.k_pe)?, &rows, ROPE)?,
            slice_rows(Bf16::new(&s.kv_norm)?, &rows, KV_RANK)?,
            pos,
            rope,
            mla,
            t,
            ROPE as u32,
        )?;
        let q = slice_rows(Bf16::new(&s.idx_q)?, &rows, HEADS * IDX_DIM)?;
        self.ops.indexer_prep(
            stream,
            q,
            slice_rows(Bf16::new(&s.idx_k)?, &rows, IDX_DIM)?,
            Bf16::new(&w.idx_kn)?,
            Bf16::new(&w.idx_kb)?,
            pos,
            rope,
            index,
            t,
        )?;
        let selection = if sparse {
            let (weights, heads, stride) = if w.flash.is_some() && self.rows > DECODE_ROWS {
                (F32::new(&s.idx_selected)?, Some(I32::new(&s.idx_heads)?), 8)
            } else {
                (F32::new(&s.idx_weights)?, None, HEADS)
            };
            let weights = slice_rows(weights, &rows, stride)?;
            let heads = heads.map(|h| slice_rows(h, &rows, stride)).transpose()?;
            let indices = slice_rows(I32::new(&s.idx_indices)?, &rows, SELECTION)?;
            let lens = slice_rows(I32::new(&s.idx_lens)?, &rows, 1)?;
            let scores = F32::new(
                s.idx_scores
                    .as_ref()
                    .ok_or("missing ERNIE-5.5 indexer scratch")?,
            )?;
            let tile = (s.idx_score_elements / index_capacity).max(1);
            for start in (0..rows.len()).step_by(tile) {
                let n = tile.min(rows.len() - start);
                let q_stride = HEADS * IDX_DIM;
                let q = q.slice(start * q_stride, n * q_stride)?;
                let weights = weights.slice(start * stride, n * stride)?;
                let pos = pos.slice(start, n)?;
                let indices = indices.slice(start * SELECTION, n * SELECTION)?;
                let lens = lens.slice(start, n)?;
                if let Some(op) = self.dosa.filter(|op| {
                    heads.is_none() && op.eligible(index_capacity as u32, 1, IDX_TOPK as u32)
                }) {
                    self.ops.indexer_dosa(
                        op, stream, q, index_scored, weights, pos, scores, indices, lens,
                        n as u32, IDX_TOPK as u32, SWA as u32,
                    )?;
                } else {
                    let heads = heads.map(|h| h.slice(start * stride, n * stride)).transpose()?;
                    self.ops.indexer_score_topk(
                        stream, q, index_scored, weights, heads, pos, scores, indices, lens,
                        n as u32, IDX_TOPK as u32, SWA as u32,
                    )?;
                }
            }
            Some((indices, lens, SELECTION as u32))
        } else {
            None
        };
        self.ops.mla_attend_sink(
            stream,
            slice_rows(Bf16::new(&s.q)?, &rows, HEADS * KV_RANK)?,
            q_pe,
            mla,
            F32::new(&w.common.sink)?,
            pos,
            selection,
            slice_rows(Bf16::new(&s.attn)?, &rows, HEADS * KV_RANK)?,
            t,
            ROPE as u32,
        )?;
        Ok(())
    }

    fn mla_output(&self, w: &Mla) -> Result<()> {
        let (s, t, stream) = (self.s, self.rows as u32, self.stream);
        let pos = self.positions()?;
        self.glm.mla_expand_v(
            stream,
            s.attn.ptr(),
            w.uv.ptr(),
            s.q.ptr(),
            self.rows,
            HEADS,
            MLA_V,
            KV_RANK,
        )?;
        self.ops.vha_postmix_inv_rope(
            stream,
            Bf16::new(&s.q)?,
            F32::new(&w.common.vha)?,
            pos,
            None,
            Bf16::new(&s.mixed)?,
            t,
            MLA_V as u32,
        )?;
        self.attention_out(&w.common, &s.mixed)
    }

    fn mlp(&self, w: &Mlp, out: &DeviceBuf) -> Result<()> {
        let s = self.s;
        self.dense(&s.x, &w.gate, &s.mlp_gate)?;
        self.dense(&s.x, &w.up, &s.mlp_up)?;
        self.ops.situ_mul_bf16(
            self.stream,
            Bf16::new(&s.mlp_gate)?,
            Bf16::new(&s.mlp_up)?,
            Bf16::new(&s.mlp_hidden)?,
            (self.rows * w.gate.n()) as u32,
            self.cfg.situ_beta,
            self.cfg.situ_linear_beta,
        )?;
        self.dense(&s.mlp_hidden, &w.down, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe(
        &mut self,
        w: &Moe,
        layer: usize,
        pool: &mut TieredExpertPool,
        io: &mut RouteIo,
        decode: Option<DecodeRouting<'_>>,
        ahead: Option<&AheadPlan>,
        route_prepared: bool,
        mut graphs: Option<&mut LayerGraphs>,
        reap: Option<(
            &Arc<CudaContext>,
            &mut ReapProfile,
            &mut Option<(DeviceBuf, DeviceBuf)>,
        )>,
        traces: Option<&mut TraceFiles>,
    ) -> Result<usize> {
        let (s, stream) = (self.s, self.stream);
        let base = layer * EXPERTS;
        let needs_rank = decode.is_some();
        let original_rows = self.rows;
        if !route_prepared {
            self.route(w, needs_rank)?;
        }
        let routes = self.rows * TOP_K;
        unsafe {
            stream.dtoh_async(io.ids.as_mut_ptr(), s.router_ids.ptr(), routes * 4)?;
            stream.dtoh_async(io.weights.as_mut_ptr(), s.router_weights.ptr(), routes * 4)?;
            if needs_rank {
                stream.dtoh_async(io.ranks.as_mut_ptr(), s.router_ranks.ptr(), routes * 4)?;
            }
        }
        io.ready.record(stream)?;
        decode_graph::launch(graphs.as_mut().map(|g| &mut g.shared), stream, || {
            self.moe_shared(w)
        })?;
        io.ready.synchronize()?;

        let tags = &mut io.ids.as_i32_mut()[..routes];
        let weights = &mut io.weights.as_f32_mut()[..routes];
        if tags.iter().any(|&id| {
            !(0..EXPERTS as i32).contains(&id) || self.expert_inters[base + id as usize] == 0
        }) {
            return Err("ERNIE-5.5 router returned an invalid expert".into());
        }
        if let Some(decode) = decode {
            // Observe ready prefetches before deciding which routed experts would need disk.
            pool.poll_spec_only()?;
            let ranks = &io.ranks.as_i32_mut()[..routes];
            self.rows = gate_routes(pool, base, tags, weights, ranks, decode);
            if decode.opts.spec_prefetch_p > 0 {
                let mut seen = [false; EXPERTS];
                let recent = &mut io.recent[layer];
                recent.clear();
                for rank in 0..TOP_K as i32 {
                    for i in 0..self.rows * TOP_K {
                        if ranks[i] == rank && tags[i] >= 0 {
                            let id = tags[i] as usize;
                            if !std::mem::replace(&mut seen[id], true) {
                                recent.push(base + id);
                            }
                        }
                    }
                }
            }
        }
        let routes = self.rows * TOP_K;
        let tags = &tags[..routes];
        let weights = &mut weights[..routes];
        let mut selected = [false; EXPERTS];
        for &tag in tags.iter().filter(|&&tag| tag >= 0) {
            selected[tag as usize] = true;
        }
        let keys: Vec<_> = selected
            .iter()
            .enumerate()
            .filter_map(|(id, &use_it)| use_it.then_some(base + id))
            .collect();
        if let Some(decode) = decode {
            if pool.can_demand(&keys) {
                self.stage_decode_experts(
                    base,
                    pool,
                    tags,
                    weights,
                    &keys,
                    &mut io.slots,
                    &mut io.inters,
                )?;
                decode_graph::launch(
                    graphs
                        .as_mut()
                        .filter(|_| self.rows == original_rows)
                        .map(|g| &mut g.experts),
                    stream,
                    || {
                        self.run_decode_experts(pool)?;
                        self.moe_finish(w)
                    },
                )?;
                let launch = (|| -> Result<()> {
                    if let Some(next) = decode
                        .next_layer
                        .filter(|_| decode.opts.spec_prefetch_p > 0)
                    {
                        let next_keys = &io.recent[next];
                        pool.promote_next_layer_ram_async_raw(next_keys, 1)?;
                        pool.start_spec_prefetch(next_keys, decode.opts.spec_prefetch_p)?;
                    }
                    Ok(())
                })();
                let release = pool.mark_compute_done(stream);
                launch?;
                release?;
                return Ok(self.rows);
            } else {
                pool.pf_begin(stream)?;
                let run = self.moe_prefill(base, pool, tags, weights, &keys, None, reap, traces);
                if run.is_err() {
                    let _ = pool.pf_reap_nvme_wave();
                }
                let drained = pool.pf_end();
                run?;
                drained?;
            }
        } else {
            self.moe_prefill(base, pool, tags, weights, &keys, ahead, reap, traces)?;
        }
        let graphs = if self.rows == original_rows {
            graphs
        } else {
            None
        };
        decode_graph::launch(graphs.map(|g| &mut g.finish), stream, || self.moe_finish(w))?;
        Ok(self.rows)
    }

    fn route(&self, w: &Moe, needs_rank: bool) -> Result<()> {
        let (s, stream) = (self.s, self.stream);
        self.bf16(&s.x, &w.router, &s.router, 2 * EXPERTS, D, true)?;
        self.ops.split_router_with_ranks(
            stream,
            F32::new(&s.router)?,
            F32::new(&w.bias)?,
            F32::new(&w.scale)?,
            I32::new(&s.router_ids)?,
            F32::new(&s.router_weights)?,
            needs_rank.then(|| I32::new(&s.router_ranks)).transpose()?,
            self.rows as u32,
            EXPERTS as u32,
            TOP_K as u32,
        )?;
        Ok(())
    }

    fn moe_shared(&self, w: &Moe) -> Result<()> {
        let s = self.s;
        self.dense(&s.x, &w.fc1, &s.latent_in)?;
        self.mlp(&w.shared, &s.shared)
    }

    fn moe_finish(&self, w: &Moe) -> Result<()> {
        let (s, stream) = (self.s, self.stream);
        self.norm(&s.latent_out, LATENT, &w.norm, &s.latent_out, LATENT)?;
        self.dense(&s.latent_out, &w.fc2, &s.y)?;
        self.add
            .add_bf16(stream, s.y.ptr(), s.shared.ptr(), self.rows * D)?;
        self.post(1)
    }

    fn stage_decode_experts(
        &self,
        base: usize,
        pool: &mut TieredExpertPool,
        tags: &[i32],
        weights: &mut [f32],
        keys: &[usize],
        staging: &mut PinnedHostBuf,
        widths: &mut PinnedHostBuf,
    ) -> Result<()> {
        let (s, stream) = (self.s, self.stream);
        pool.demand(stream, base, EXPERTS, keys)?;
        let slots = staging.as_i32_mut();
        let inters = widths.as_i32_mut();
        for ((slot, inter), &tag) in slots.iter_mut().zip(inters).zip(tags) {
            if tag < 0 {
                *slot = -1;
                *inter = 0;
            } else {
                let key = base + tag as usize;
                *slot = pool
                    .vram_cache
                    .peek(key)
                    .ok_or("missing demanded expert slot")? as i32;
                *inter = self.expert_inters[key];
            }
        }
        // The next layer waits for its router-read event before reusing these host buffers.
        unsafe {
            stream.htod_async(s.expert_slots.ptr(), staging.as_ptr(), tags.len() * 4)?;
            stream.htod_async(s.expert_inters.ptr(), widths.as_ptr(), tags.len() * 4)?;
            if tags.contains(&-1) {
                stream.htod_async(
                    s.router_weights.ptr(),
                    weights.as_ptr().cast(),
                    tags.len() * 4,
                )?;
            }
        }
        Ok(())
    }

    fn run_decode_experts(&self, pool: &TieredExpertPool) -> Result<()> {
        let (s, stream, t) = (self.s, self.stream, self.rows as u32);
        let [gate, up, down] = expert_matrices(pool, false)?;
        let slots = I32::new(&s.expert_slots)?;
        let inters = I32::new(&s.expert_inters)?;
        let x = Bf16::new(&s.latent_in)?;
        let mid = Bf16::new(&s.expert_mid)?;
        let weights = F32::new(&s.router_weights)?;
        let out = Bf16::new(&s.latent_out)?;
        if self.rows == 1 {
            self.ops.mxfp4_moe_gate_up_situ(
                stream,
                x,
                gate,
                up,
                slots,
                inters,
                mid,
                TOP_K as u32,
            )?;
            self.ops.mxfp4_moe_down_reduce(
                stream,
                mid,
                down,
                slots,
                inters,
                weights,
                out,
                TOP_K as u32,
            )?;
        } else {
            self.ops.mxfp4_moe_gate_up_situ_batched(
                stream,
                x,
                gate,
                up,
                slots,
                inters,
                mid,
                t,
                TOP_K as u32,
            )?;
            self.ops.mxfp4_moe_down_reduce_batched(
                stream,
                mid,
                down,
                slots,
                inters,
                weights,
                out,
                t,
                TOP_K as u32,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_prefill(
        &self,
        base: usize,
        pool: &mut TieredExpertPool,
        tags: &[i32],
        weights: &[f32],
        keys: &[usize],
        ahead: Option<&AheadPlan>,
        reap: Option<(
            &Arc<CudaContext>,
            &mut ReapProfile,
            &mut Option<(DeviceBuf, DeviceBuf)>,
        )>,
        traces: Option<&mut TraceFiles>,
    ) -> Result<()> {
        let s = self.s;
        let layer = base / EXPERTS;
        if let Some(traces) = traces {
            // Record the original token-major routes before grouping by expert or storage tier.
            let x = download::<u16>(self.stream, &s.latent_in, self.rows * LATENT)?;
            let file = match traces.files.entry(layer) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let path = traces.dir.join(format!("layer_{layer:02}.bin"));
                    e.insert(std::fs::File::create_new(path)?)
                }
            };
            m3tis_format::reap::write_trace_frame(file, layer, LATENT, TOP_K, &x, tags, weights)?;
        }
        let plan = PrefillPlan::new(pool, base, tags, weights, keys, ahead, self.expert_inters);
        upload(self.stream, &s.expert_inters, &plan.inters)?;
        upload(self.stream, &s.expert_slots, &plan.slots)?;
        upload(self.stream, &s.expert_offsets, &plan.offsets)?;
        upload(self.stream, &s.expert_group_counts, &plan.counts)?;
        upload(self.stream, &s.expert_tokens, &plan.tokens)?;
        upload(self.stream, &s.expert_weights, &plan.weights)?;
        upload(self.stream, &s.expert_inverse, &plan.inverse)?;

        let n_routes = plan.tokens.len();
        let mut reap = reap;
        if let Some((ctx, _, ref mut reap_bufs)) = reap
            && n_routes > 0
        {
            let need_bytes = n_routes * 4;
            let realloc = reap_bufs
                .as_ref()
                .is_none_or(|(sq, ord)| sq.len() < need_bytes || ord.len() < need_bytes);
            if realloc {
                **reap_bufs = Some((ctx.alloc_device(need_bytes)?, ctx.alloc_device(need_bytes)?));
            }
            let (d_sq, d_ord) = reap_bufs.as_ref().unwrap();
            self.stream.memset_d32_async(d_sq.ptr(), 0, n_routes)?;
            self.stream.memset_d32_async(d_ord.ptr(), 0, n_routes)?;
        }

        // Submit the first disk wave before launching the resident waves.
        let mut nvme_waves = plan.waves.iter().filter_map(|wave| match wave.tier {
            Tier::Nvme(buf) => Some((buf, &wave.keys)),
            _ => None,
        });
        if ahead.is_none()
            && let Some((buf, keys)) = nvme_waves.next()
        {
            pool.pf_submit_nvme_wave(buf, keys)?;
        }
        let mut released = ahead.map_or(0, |plan| plan.layer_end[layer]);
        let mut release_on_copy = [None; PF_RING_BUFS];
        for (i, wave) in plan.waves.iter().enumerate() {
            match wave.tier {
                Tier::Vram => {}
                Tier::Ram(buf) => {
                    pool.pf_stage_htod_wave_raw(self.stream, buf, &wave.keys, true)?
                }
                Tier::Nvme(buf) => {
                    if let Some(ahead) = ahead {
                        let entries: Vec<_> = wave
                            .keys
                            .iter()
                            .map(|&key| (key, ahead.index[key]))
                            .collect();
                        let first = entries[0].1;
                        let last = entries.last().unwrap().1;
                        let ring = ahead.ring_slots;
                        // Sparse routing may skip more experts than fit in the producer ring.
                        if last >= released + ring {
                            pool.pf_sync_copies_and_release_ahead(first)?;
                            release_on_copy.fill(None);
                            released = first;
                        }
                        pool.ahead.as_ref().unwrap().wait_ready(last)?;
                        let release = release_on_copy[buf].replace(last + 1);
                        pool.pf_stage_htod_from_ahead_raw(self.stream, buf, &entries, release)?;
                        released = released.max(release.unwrap_or(0));
                    } else {
                        pool.pf_reap_nvme_wave()?;
                        pool.pf_stage_htod_wave_raw(self.stream, buf, &wave.keys, false)?;
                        if let Some((buf, keys)) = nvme_waves.next() {
                            pool.pf_submit_nvme_wave(buf, keys)?;
                        }
                    }
                }
            }
            let reap_pair = reap
                .as_ref()
                .and_then(|(_, _, bufs)| bufs.as_ref().map(|(sq, ord)| (sq, ord)));
            self.run_wave(pool, wave, i, reap_pair)?;
            if let Tier::Ram(buf) | Tier::Nvme(buf) = wave.tier {
                pool.pf_mark_wave_compute_done(self.stream, buf)?;
            }
        }
        if let Some(ahead) = ahead {
            pool.pf_sync_copies_and_release_ahead(ahead.layer_end[layer + 1])?;
        }
        if let Some((_, profile, reap_bufs)) = reap
            && n_routes > 0
        {
            let (d_sq, d_ord) = reap_bufs.as_ref().unwrap();
            let h_sq = download::<f32>(self.stream, d_sq, n_routes)?;
            let h_ord = download::<i32>(self.stream, d_ord, n_routes)?;
            for r in 0..n_routes {
                let l2 = h_sq[r].max(0.0).sqrt();
                let mx = m3tis_cuda::ernie55_ops::Ernie55Ops::decode_ordered_f32(h_ord[r] as u32);
                profile.observe(plan.experts[r], plan.weights[r], l2, mx);
            }
        }
        self.nv.reduce_sorted_slots_bf16(
            self.stream,
            s.expert_out.ptr(),
            s.expert_inverse.ptr(),
            s.latent_out.ptr(),
            self.rows,
            TOP_K,
            LATENT,
        )?;
        Ok(())
    }

    fn run_wave(
        &self,
        pool: &TieredExpertPool,
        wave: &Wave,
        i: usize,
        reap_bufs: Option<(&DeviceBuf, &DeviceBuf)>,
    ) -> Result<()> {
        let s = self.s;
        let [gate, up, down] = expert_matrices(pool, !matches!(wave.tier, Tier::Vram))?;
        let n = wave.routes.len();
        let groups = ExpertGroups {
            slots: I32::new(&s.expert_slots)?.slice(wave.slots.start, wave.slots.len())?,
            inters: I32::new(&s.expert_inters)?.slice(wave.slots.start, wave.slots.len())?,
            offsets: I32::new(&s.expert_offsets)?.slice(wave.offsets, wave.slots.len() + 1)?,
            active: I32::new(&s.expert_group_counts)?.slice(i, 1)?,
            groups: wave.slots.len() as u32,
            routes: n as u32,
        };
        let start = wave.routes.start;
        let mid = Bf16::new(&s.expert_mid)?.slice(start * LATENT, n * LATENT)?;
        self.ops.mxfp4_moe_pf_gate_up_situ(
            self.stream,
            Bf16::new(&s.latent_in)?,
            gate,
            up,
            groups,
            I32::new(&s.expert_tokens)?.slice(start, n)?,
            mid,
            self.rows as u32,
        )?;
        if let Some((d_sq, d_ord)) = reap_bufs {
            self.ops.mxfp4_moe_pf_down_reap(
                self.stream,
                mid,
                down,
                groups,
                F32::new(&s.expert_weights)?.slice(start, n)?,
                Bf16::new(&s.expert_out)?.slice(start * LATENT, n * LATENT)?,
                F32::new(d_sq)?.slice(start, n)?,
                I32::new(d_ord)?.slice(start, n)?,
            )?;
        } else {
            self.ops.mxfp4_moe_pf_down(
                self.stream,
                mid,
                down,
                groups,
                F32::new(&s.expert_weights)?.slice(start, n)?,
                Bf16::new(&s.expert_out)?.slice(start * LATENT, n * LATENT)?,
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) struct DecodeRouting<'a> {
    pub(super) opts: ForwardOpts,
    pub(super) cumulative_confidence: Option<&'a [f32]>,
    pub(super) next_layer: Option<usize>,
}

fn resident_layer(pool: &TieredExpertPool, layer: usize, opts: ForwardOpts) -> bool {
    // Avoid changing the live residency decisions of approximate routing or
    // lossless pruning when later layers may have misses.
    opts.nvme_mass == 0.0
        && opts.nvme_strict_k == 0
        && opts.nvme_prune_row == 0
        && opts.nvme_prune_prob == 0.0
        && pool.vram_slots() >= pool.catalog.layer_live_count(layer)
        && (layer * EXPERTS..(layer + 1) * EXPERTS).all(|key| {
            pool.catalog.entries[key].is_pruned() || pool.vram_cache.peek(key).is_some()
        })
}

fn gate_routes(
    pool: &mut TieredExpertPool,
    base: usize,
    tags: &mut [i32],
    weights: &mut [f32],
    ranks: &[i32],
    decode: DecodeRouting<'_>,
) -> usize {
    let opts = decode.opts;
    let budgeted = opts.nvme_mass > 0.0 || (1..TOP_K).contains(&opts.nvme_strict_k);
    let pruning = opts.nvme_prune_row > 0 || opts.nvme_prune_prob > 0.0;
    if !budgeted && !pruning {
        return tags.len() / TOP_K;
    }
    for (row, (tags, weights)) in tags
        .chunks_exact_mut(TOP_K)
        .zip(weights.chunks_exact_mut(TOP_K))
        .enumerate()
    {
        let ranks = &ranks[row * TOP_K..][..TOP_K];
        let strict_k =
            if opts.nvme_mass > 0.0 && opts.nvme_tail_row > 0 && row >= opts.nvme_tail_row {
                0
            } else {
                opts.nvme_strict_k
            };
        let total: f32 = weights.iter().sum();
        let mut cold = [false; TOP_K];
        let mut keep = [true; TOP_K];
        let mut kept = 0.0;
        for i in 0..TOP_K {
            let key = base + tags[i] as usize;
            cold[i] = pool.vram_cache.peek(key).is_none() && pool.ram_cache.peek(key).is_none();
            keep[i] = !budgeted || !cold[i] || ranks[i] < strict_k as i32;
            if keep[i] {
                kept += weights[i];
            }
        }
        for rank in 0..TOP_K as i32 {
            if kept > 0.0 && kept >= opts.nvme_mass * total {
                break;
            }
            if let Some(i) = ranks.iter().position(|&r| r == rank)
                && !keep[i]
            {
                keep[i] = true;
                kept += weights[i];
            }
        }
        let would_stall = (0..TOP_K).any(|i| keep[i] && cold[i]);
        let low_confidence = decode
            .cumulative_confidence
            .and_then(|probs| probs.get(row))
            .is_some_and(|&p| p < opts.nvme_prune_prob);
        if would_stall
            && row > 0
            && ((opts.nvme_prune_row > 0 && row >= opts.nvme_prune_row) || low_confidence)
        {
            return row;
        }
        let skipped = keep.contains(&false);
        for i in 0..TOP_K {
            if !keep[i] {
                tags[i] = -1;
                weights[i] = 0.0;
                pool.stats.nvme_tail_skipped += 1;
            } else if kept > 0.0 && skipped {
                weights[i] *= total / kept;
            }
        }
    }
    tags.len() / TOP_K
}

pub(super) struct AheadPlan {
    index: Vec<usize>,
    layer_end: Vec<usize>,
    ring_slots: usize,
}

impl AheadPlan {
    fn start(pool: &mut TieredExpertPool) -> Option<Self> {
        let ahead = pool.ahead.as_mut()?;
        let mut keys = Vec::new();
        let mut index = vec![usize::MAX; (LAYERS - 1) * EXPERTS];
        let mut layer_end = vec![0];
        for layer in 0..LAYERS - 1 {
            let start = keys.len();
            keys.extend((layer * EXPERTS..(layer + 1) * EXPERTS).filter(|&key| {
                !pool.catalog.entries[key].is_pruned()
                    && pool.vram_cache.peek(key).is_none()
                    && pool.ram_cache.peek(key).is_none()
            }));
            keys[start..]
                .sort_unstable_by_key(|&key| pool.catalog.entries[key].components[0].offset);
            for (i, &key) in keys.iter().enumerate().skip(start) {
                index[key] = i;
            }
            layer_end.push(keys.len());
        }
        ahead.start_plan(&pool.catalog, &keys);
        Some(Self {
            index,
            layer_end,
            ring_slots: ahead.ring_slots(),
        })
    }
}

fn expert_matrices(pool: &TieredExpertPool, staged: bool) -> Result<[ExpertMatrix<'_>; 3]> {
    let (hot, cold) = if staged {
        (PF_RING_BUFS * PF_WAVE_SLOTS, 0)
    } else {
        pool.vram_hot_cold_slots()
    };
    let make = |p| {
        let slab = if staged {
            pool.pf_stage_vram(p)
        } else {
            pool.vram_slab(p)
        };
        ExpertMatrix::ragged(
            Bytes::new(slab)?,
            LATENT as u32,
            hot,
            cold,
            pool.hot_stride(p),
            pool.cold_stride(p),
        )
    };
    Ok([make(0)?, make(1)?, make(2)?])
}

#[derive(Clone, Copy)]
enum Tier {
    Vram,
    Ram(usize),
    Nvme(usize),
}

struct Wave {
    tier: Tier,
    keys: Vec<usize>,
    slots: Range<usize>,
    offsets: usize,
    routes: Range<usize>,
}

struct PrefillPlan {
    waves: Vec<Wave>,
    slots: Vec<i32>,
    inters: Vec<i32>,
    offsets: Vec<i32>,
    counts: Vec<i32>,
    tokens: Vec<i32>,
    experts: Vec<usize>,
    weights: Vec<f32>,
    inverse: Vec<i32>,
}

impl PrefillPlan {
    fn new(
        pool: &mut TieredExpertPool,
        base: usize,
        tags: &[i32],
        weights: &[f32],
        keys: &[usize],
        ahead: Option<&AheadPlan>,
        expert_inters: &[i32],
    ) -> Self {
        let mut residents = Vec::new();
        let mut ram = Vec::new();
        let mut nvme = Vec::new();
        for &key in keys {
            pool.expert_hits[key] += 1;
            if let Some(slot) = pool.vram_cache.peek(key) {
                pool.vram_cache.touch_hit(key);
                pool.stats.vram_hits += 1;
                residents.push((key, slot));
            } else if pool.ram_cache.peek(key).is_some() {
                pool.ram_cache.touch_hit(key);
                ram.push(key);
            } else {
                nvme.push(key);
            }
        }
        // Keep disk requests ordered by physical file offset.
        nvme.sort_unstable_by_key(|&key| pool.catalog.entries[key].components[0].offset);
        let mut sorted = vec![Vec::new(); EXPERTS];
        for (route, &expert) in tags.iter().enumerate().filter(|&(_, &expert)| expert >= 0) {
            sorted[expert as usize].push(route);
        }
        let mut plan = Self {
            waves: Vec::new(),
            slots: Vec::new(),
            inters: Vec::new(),
            offsets: Vec::new(),
            counts: Vec::new(),
            tokens: Vec::with_capacity(tags.len()),
            experts: Vec::with_capacity(tags.len()),
            weights: Vec::with_capacity(tags.len()),
            inverse: vec![-1; tags.len()],
        };
        if !residents.is_empty() {
            plan.wave(
                Tier::Vram,
                &residents,
                base,
                &sorted,
                weights,
                expert_inters,
            );
        }
        let mut wave_index = 0;
        for (is_ram, mut keys) in [(true, ram.as_slice()), (false, nvme.as_slice())] {
            while !keys.is_empty() {
                let mut n = keys.len().min(PF_WAVE_SLOTS);
                if !is_ram && let Some(ahead) = ahead {
                    // The producer cannot reach the end of a wave that spans more
                    // slots than the ring. Sparse routes may have large index gaps.
                    let limit = ahead.index[keys[0]] + ahead.ring_slots;
                    n = keys[..n].partition_point(|&key| ahead.index[key] < limit);
                }
                let (wave, rest) = keys.split_at(n);
                keys = rest;
                let buf = wave_index % PF_RING_BUFS;
                wave_index += 1;
                let tier = if is_ram {
                    Tier::Ram(buf)
                } else {
                    Tier::Nvme(buf)
                };
                let entries = wave
                    .iter()
                    .enumerate()
                    .map(|(i, &key)| (key, buf * PF_WAVE_SLOTS + i))
                    .collect::<Vec<_>>();
                plan.wave(tier, &entries, base, &sorted, weights, expert_inters);
            }
        }
        plan
    }

    fn wave(
        &mut self,
        tier: Tier,
        entries: &[(usize, usize)],
        base: usize,
        routes: &[Vec<usize>],
        weights: &[f32],
        expert_inters: &[i32],
    ) {
        let slot_start = self.slots.len();
        let offset_start = self.offsets.len();
        let route_start = self.tokens.len();
        for &(key, slot) in entries {
            self.slots.push(slot as i32);
            self.inters.push(expert_inters[key]);
            self.offsets.push((self.tokens.len() - route_start) as i32);
            for &route in &routes[key - base] {
                self.inverse[route] = self.tokens.len() as i32;
                self.tokens.push((route / TOP_K) as i32);
                self.experts.push(key);
                self.weights.push(weights[route]);
            }
        }
        self.offsets.push((self.tokens.len() - route_start) as i32);
        self.counts.push(entries.len() as i32);
        self.waves.push(Wave {
            tier,
            keys: entries.iter().map(|&(key, _)| key).collect(),
            slots: slot_start..self.slots.len(),
            offsets: offset_start,
            routes: route_start..self.tokens.len(),
        });
    }
}
