use super::{
    Ernie55Engine, Result,
    config::*,
    download,
    state::{Ernie55State, HcaState, LayerState, MlaState, PARTIAL_BANKS},
    upload,
    weights::{Attention, FeedForward, Hca, Head, Mix, Mla, Mlp, Moe},
};
use m3tis_cache::{PF_RING_BUFS, PF_WAVE_SLOTS, TieredExpertPool};
use m3tis_cuda::ernie55_ops::{Bf16, Bytes, ExpertGroups, ExpertMatrix, F32, I32};
use m3tis_cuda::linear::Q4Weight;
use m3tis_cuda::{CudaContext, DeviceBuf};
use std::ops::Range;
use std::sync::Arc;

const SELECTION: usize = IDX_TOPK + SWA;
const INDEX_SCRATCH_BYTES: usize = 16 << 20;

pub(super) struct Scratch {
    embed: DeviceBuf,
    pos: DeviceBuf,
    residual: [DeviceBuf; 2],
    post: DeviceBuf,
    comb: DeviceBuf,
    x: DeviceBuf,
    y: DeviceBuf,
    shared: DeviceBuf,
    q_low: DeviceBuf,
    kv: DeviceBuf,
    kv_norm: DeviceBuf,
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
    expert_slots: DeviceBuf,
    expert_offsets: DeviceBuf,
    expert_group_counts: DeviceBuf,
    expert_tokens: DeviceBuf,
    expert_weights: DeviceBuf,
    expert_inverse: DeviceBuf,
    expert_mid: DeviceBuf,
    expert_out: DeviceBuf,
    pub(super) logits: DeviceBuf,
    pub(super) greedy_id: DeviceBuf,
    pub(super) greedy_value: DeviceBuf,
}

impl Scratch {
    pub(super) fn new(ctx: &Arc<CudaContext>, max_ctx: usize, rows: usize) -> Result<Self> {
        let a = |n| ctx.alloc_device(n);
        let bf = |n| a(rows * n * 2);
        let f32 = |n| a(rows * n * 4);
        let idx_score_elements = (INDEX_SCRATCH_BYTES / 4).min(rows * max_ctx);
        Ok(Self {
            embed: bf(D)?,
            pos: f32(1)?,
            residual: [bf(HC_STREAMS * D)?, bf(HC_STREAMS * D)?],
            post: f32(HC_STREAMS)?,
            comb: f32(HC_STREAMS * HC_STREAMS)?,
            x: bf(D)?,
            y: bf(D)?,
            shared: bf(D)?,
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
            mlp_gate: bf(DENSE_FFN)?,
            mlp_up: bf(DENSE_FFN)?,
            mlp_hidden: bf(DENSE_FFN)?,
            latent_in: bf(LATENT)?,
            latent_out: bf(LATENT)?,
            router: f32(2 * EXPERTS)?,
            router_ids: f32(TOP_K)?,
            router_weights: f32(TOP_K)?,
            expert_slots: a(EXPERTS * 4)?,
            expert_offsets: a(2 * EXPERTS * 4)?,
            expert_group_counts: a(EXPERTS * 4)?,
            expert_tokens: f32(TOP_K)?,
            expert_weights: f32(TOP_K)?,
            expert_inverse: f32(TOP_K)?,
            expert_mid: bf(TOP_K * LATENT)?,
            expert_out: bf(TOP_K * LATENT)?,
            logits: a(DECODE_ROWS.min(max_ctx) * VOCAB * 4)?,
            greedy_id: a(4)?,
            greedy_value: a(4)?,
        })
    }
}

struct Forward<'a> {
    engine: &'a mut Ernie55Engine,
    rows: usize,
    end: usize,
}

impl Ernie55Engine {
    pub(crate) fn forward_prefill(&mut self, tokens: &[i32]) -> Result<()> {
        for chunk in tokens.chunks(self.chunk_rows) {
            self.forward_rows(chunk, false, None)?;
        }
        Ok(())
    }

    /// Append up to eight rows and retain each row's logits in order for verification.
    /// Optional DSpark taps receive the four-stream mean after layers 40, 41 and 42.
    pub(crate) fn forward_decode_rows(
        &mut self,
        tokens: &[i32],
        aux_states: Option<&[DeviceBuf; 3]>,
    ) -> Result<&DeviceBuf> {
        if !(1..=DECODE_ROWS).contains(&tokens.len()) {
            return Err("ERNIE-5.5 decode requires 1 to 8 rows".into());
        }
        self.forward_rows(tokens, true, aux_states)?;
        Ok(&self.scratch.logits)
    }

    fn forward_rows(
        &mut self,
        tokens: &[i32],
        all_logits: bool,
        aux: Option<&[DeviceBuf; 3]>,
    ) -> Result<()> {
        let end = self
            .state
            .pos
            .checked_add(tokens.len())
            .ok_or("ERNIE-5.5 context overflow")?;
        if end > self.state.max_ctx || tokens.iter().any(|&id| id < 0 || id as usize >= VOCAB) {
            return Err("ERNIE-5.5 context or token ID out of range".into());
        }
        let mut f = Forward {
            engine: self,
            rows: tokens.len(),
            end,
        };
        match f.run(tokens, all_logits, aux) {
            Ok(()) => {
                self.state.commit(tokens);
                Ok(())
            }
            Err(err) => {
                let _ = self.stream.synchronize();
                self.state.reset();
                Err(err)
            }
        }
    }
}

impl Forward<'_> {
    fn run(
        &mut self,
        tokens: &[i32],
        all_logits: bool,
        aux: Option<&[DeviceBuf; 3]>,
    ) -> Result<()> {
        // The layer traversal borrows immutable parameters independently from the mutable expert pool.
        let e = &mut *self.engine;
        let s = &e.scratch;
        let mut embed = vec![0u16; self.rows * D];
        e.weights.embed.gather_bf16(tokens, -1, None, &mut embed);
        upload(&e.stream, &s.embed, &embed)?;
        let positions: Vec<i32> = (e.state.pos as i32..self.end as i32).collect();
        upload(&e.stream, &s.pos, &positions)?;
        e.glm.embed_broadcast_bf16(
            &e.stream,
            s.embed.ptr(),
            s.residual[0].ptr(),
            self.rows,
            D,
            HC_STREAMS,
        )?;

        let block = Block {
            stream: &e.stream,
            ops: &e.ops,
            glm: &e.glm,
            linear: &e.linear,
            add: &e.add,
            nv: &e.nv,
            cfg: &e.cfg,
            state: &e.state,
            s,
            rows: self.rows,
            end: self.end,
        };
        for (l, (w, st)) in e
            .weights
            .dense
            .layers
            .iter()
            .zip(&e.state.layers)
            .enumerate()
        {
            block.pre(&w.attn_mix, 0)?;
            match (&w.attn, st) {
                (Attention::Hca(w), LayerState::Hca(st)) => block.hca(w, st)?,
                (Attention::Mla(w), LayerState::Mla(st)) => block.mla(w, st)?,
                _ => return Err("ERNIE-5.5 layer weights and state disagree".into()),
            }
            block.post(0)?;
            block.pre(&w.ffn_mix, 1)?;
            match &w.ffn {
                FeedForward::Dense(w) => block.mlp(w, &s.y)?,
                FeedForward::Moe(w) => block.moe(w, (l - 1) * EXPERTS, &mut e.pool)?,
            }
            block.post(1)?;
            if let Some(aux) = aux.filter(|_| l >= LAYERS - 3) {
                e.ops.stream_mean_bf16(
                    &e.stream,
                    Bf16::new(&s.residual[0])?,
                    Bf16::new(&aux[l - (LAYERS - 3)])?,
                    self.rows as u32,
                    D as u32,
                )?;
            }
        }
        let w = &e.weights.dense;
        let (start, n) = if all_logits {
            (0, self.rows)
        } else {
            (self.rows - 1, 1)
        };
        e.ops.hc_head(
            &e.stream,
            Bf16::new(&s.residual[0])?.slice(start * HC_STREAMS * D, n * HC_STREAMS * D)?,
            F32::new(&w.head_mix.projection)?,
            F32::new(&w.head_mix.scale)?,
            F32::new(&w.head_mix.bias)?,
            Some(Bf16::new(&w.head_mix.norm)?),
            Bf16::new(&s.x)?,
            n as u32,
            D as u32,
            e.cfg.eps,
            e.cfg.hc_eps,
            e.cfg.eps,
        )?;
        match &w.head {
            Head::Bf16(head) => e.linear.linear_bf16(
                &e.stream,
                s.x.ptr(),
                D,
                head.ptr(),
                s.logits.ptr(),
                VOCAB,
                n,
                VOCAB,
                D,
                true,
            )?,
            Head::Q4(head) => e.linear.linear_q4(
                &e.stream,
                s.x.ptr(),
                D,
                head,
                s.logits.ptr(),
                VOCAB,
                n,
                true,
            )?,
        }
        e.ops.multimax_f32(
            &e.stream,
            F32::new(&s.logits)?,
            F32::new(&w.ranges)?,
            F32::new(&w.ts)?,
            n as u32,
            VOCAB as u32,
        )?;
        e.stream.dtod_async(
            e.state.last_logits.ptr(),
            s.logits.at((n - 1) * VOCAB * 4),
            VOCAB * 4,
        )?;
        e.stream.synchronize()?;
        Ok(())
    }
}

struct Block<'a> {
    stream: &'a m3tis_cuda::Stream,
    ops: &'a m3tis_cuda::ernie55_ops::Ernie55Ops,
    glm: &'a m3tis_cuda::glm_ops::GlmOpsKernels,
    linear: &'a m3tis_cuda::linear::LinearKernels,
    add: &'a m3tis_cuda::dflash_gen::DFlashGenKernels,
    nv: &'a m3tis_cuda::nvfp4_moe::Nvfp4MoeKernels,
    cfg: &'a Ernie55Config,
    state: &'a Ernie55State,
    s: &'a Scratch,
    rows: usize,
    end: usize,
}

impl Block<'_> {
    fn pre(&self, w: &Mix, src: usize) -> Result<()> {
        let s = self.s;
        self.ops.mhc_pre(
            self.stream,
            Bf16::new(&s.residual[src])?,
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

    fn post(&self, src: usize) -> Result<()> {
        let s = self.s;
        self.ops.mhc_post(
            self.stream,
            Bf16::new(&s.residual[src])?,
            Bf16::new(&s.y)?,
            F32::new(&s.post)?,
            F32::new(&s.comb)?,
            Bf16::new(&s.residual[1 - src])?,
            self.rows as u32,
            D as u32,
        )?;
        Ok(())
    }

    fn q4(&self, x: &DeviceBuf, w: &Q4Weight, out: &DeviceBuf) -> Result<()> {
        self.linear.linear_q4(
            self.stream,
            x.ptr(),
            w.k,
            w,
            out.ptr(),
            w.n,
            self.rows,
            false,
        )?;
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

    fn norm(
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
        self.q4(&s.x, &w.qa, &s.q_low)?;
        self.norm(&s.q_low, Q_RANK, &w.qan, &s.q_low, Q_RANK)?;
        self.q4(&s.q_low, &w.qb, &s.q)?;
        self.q4(&s.x, &w.kva, &s.kv)?;
        self.norm(&s.kv, w.kva.n, &w.kvan, &s.kv_norm, KV_RANK)?;
        Ok(())
    }

    fn attention_out(&self, w: &super::weights::AttnCommon, features: &DeviceBuf) -> Result<()> {
        let s = self.s;
        self.q4(&s.q_low, &w.gate, &s.gate)?;
        // Separate output keeps the checked kernel's read/write spans disjoint.
        self.ops.sigmoid_mul_bf16(
            self.stream,
            Bf16::new(features)?,
            Bf16::new(&s.gate)?,
            Bf16::new(&s.q)?,
            (self.rows * w.gate.n) as u32,
        )?;
        self.q4(&s.q, &w.out, &s.y)
    }

    fn hca(&self, w: &Hca, st: &HcaState) -> Result<()> {
        let (s, t, stream) = (self.s, self.rows as u32, self.stream);
        let pos = I32::new(&s.pos)?;
        let rope = F32::new(&self.state.hca_rope)?;
        self.query(&w.common)?;
        self.ops.hca_qnorm_rope_kv_insert(
            stream,
            Some(Bf16::new(&s.q)?),
            Bf16::new(&s.kv_norm)?,
            pos,
            rope,
            Bf16::new(&st.swa_kv_cache)?,
            t,
            SWA_RING as u32,
            self.cfg.eps,
        )?;
        let comp = st.comp_kv_cache.as_ref().map(Bf16::new).transpose()?;
        if let Some(comp) = comp {
            self.bf16(&s.x, &w.comp_kv, &s.comp_kv, KV_RANK, D, true)?;
            self.bf16(&s.x, &w.comp_gate, &s.comp_score, KV_RANK, D, true)?;
            let kv = F32::new(&s.comp_kv)?;
            let score = F32::new(&s.comp_score)?;
            let ape = F32::new(&w.comp_ape)?;
            let norm = Bf16::new(&w.comp_norm)?;
            let mut start = self.state.pos;
            while start < self.end {
                let block = start / C128;
                let bank = block % PARTIAL_BANKS;
                let n = ((block + 1) * C128).min(self.end) - start;
                let row = start - self.state.pos;
                self.ops.hca_compress_save_and_flush(
                    stream,
                    kv.slice(row * KV_RANK, n * KV_RANK)?,
                    score.slice(row * KV_RANK, n * KV_RANK)?,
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
        self.ops.hca_attend(
            stream,
            Bf16::new(&s.q)?,
            Bf16::new(&st.swa_kv_cache)?,
            comp,
            F32::new(&w.common.sink)?,
            pos,
            None,
            Bf16::new(&s.attn)?,
            t,
            SWA_RING as u32,
            SWA as u32,
        )?;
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
            self.linear.linear_q4(
                stream,
                s.mixed.at(g * D * 2),
                O_GROUPS * D,
                proj,
                s.grouped.at(g * O_RANK * 2),
                O_GROUPS * O_RANK,
                self.rows,
                false,
            )?;
        }
        self.attention_out(&w.common, &s.grouped)
    }

    fn mla(&self, w: &Mla, st: &MlaState) -> Result<()> {
        let (s, t, stream) = (self.s, self.rows as u32, self.stream);
        let pos = I32::new(&s.pos)?;
        let rope = F32::new(&self.state.mla_rope)?;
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
        let mla_cache = Bf16::new(&st.mla_cache)?;
        self.ops.dsa_rope_store(
            stream,
            Bf16::new(&s.q_pe)?,
            Bf16::new(&s.k_pe)?,
            Bf16::new(&s.kv_norm)?,
            pos,
            rope,
            mla_cache,
            t,
            ROPE as u32,
        )?;

        self.q4(&s.q_low, &w.idx_q, &s.idx_q)?;
        self.bf16(&s.x, &w.idx_k, &s.idx_k, IDX_DIM, D, false)?;
        let idx_cache = Bf16::new(&st.idx_k_cache)?.slice(0, self.end * IDX_DIM)?;
        self.ops.indexer_prep(
            stream,
            Bf16::new(&s.idx_q)?,
            Bf16::new(&s.idx_k)?,
            Bf16::new(&w.idx_kn)?,
            Bf16::new(&w.idx_kb)?,
            pos,
            rope,
            idx_cache,
            t,
        )?;
        let selection = if self.end > SELECTION {
            self.bf16(&s.x, &w.idx_w, &s.idx_weights, HEADS, D, true)?;
            let (weights, heads, stride) =
                if let Some(flash) = w.flash.as_ref().filter(|_| self.rows > DECODE_ROWS) {
                    self.ops.flashindexer_select(
                        stream,
                        Bf16::new(&s.x)?,
                        Bf16::new(&flash.gate)?,
                        F32::new(&flash.bias)?,
                        F32::new(&s.idx_weights)?,
                        I32::new(&s.idx_heads)?,
                        F32::new(&s.idx_selected)?,
                        t,
                        D as u32,
                    )?;
                    (F32::new(&s.idx_selected)?, Some(I32::new(&s.idx_heads)?), 8)
                } else {
                    (F32::new(&s.idx_weights)?, None, HEADS)
                };
            let indices = I32::new(&s.idx_indices)?;
            let lens = I32::new(&s.idx_lens)?;
            let scores = F32::new(
                s.idx_scores
                    .as_ref()
                    .ok_or("missing ERNIE-5.5 indexer scratch")?,
            )?;
            let tile = s.idx_score_elements / self.end;
            let q = Bf16::new(&s.idx_q)?;
            for start in (0..self.rows).step_by(tile) {
                let n = tile.min(self.rows - start);
                let q_stride = HEADS * IDX_DIM;
                self.ops.indexer_score_topk(
                    stream,
                    q.slice(start * q_stride, n * q_stride)?,
                    idx_cache,
                    weights.slice(start * stride, n * stride)?,
                    heads
                        .map(|h| h.slice(start * stride, n * stride))
                        .transpose()?,
                    pos.slice(start, n)?,
                    scores,
                    indices.slice(start * SELECTION, n * SELECTION)?,
                    lens.slice(start, n)?,
                    n as u32,
                    IDX_TOPK as u32,
                    SWA as u32,
                )?;
            }
            Some((indices, lens, SELECTION as u32))
        } else {
            None
        };
        self.ops.mla_attend_sink(
            stream,
            Bf16::new(&s.q)?,
            Bf16::new(&s.q_pe)?,
            mla_cache,
            F32::new(&w.common.sink)?,
            pos,
            selection,
            Bf16::new(&s.attn)?,
            t,
            ROPE as u32,
        )?;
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
        self.q4(&s.x, &w.gate, &s.mlp_gate)?;
        self.q4(&s.x, &w.up, &s.mlp_up)?;
        self.ops.situ_mul_bf16(
            self.stream,
            Bf16::new(&s.mlp_gate)?,
            Bf16::new(&s.mlp_up)?,
            Bf16::new(&s.mlp_hidden)?,
            (self.rows * w.gate.n) as u32,
            self.cfg.situ_beta,
            self.cfg.situ_linear_beta,
        )?;
        self.q4(&s.mlp_hidden, &w.down, out)
    }

    fn moe(&self, w: &Moe, base: usize, pool: &mut TieredExpertPool) -> Result<()> {
        let (s, stream) = (self.s, self.stream);
        self.bf16(&s.x, &w.router, &s.router, 2 * EXPERTS, D, true)?;
        self.ops.split_router(
            stream,
            F32::new(&s.router)?,
            F32::new(&w.bias)?,
            F32::new(&w.scale)?,
            I32::new(&s.router_ids)?,
            F32::new(&s.router_weights)?,
            self.rows as u32,
            EXPERTS as u32,
            TOP_K as u32,
        )?;
        self.q4(&s.x, &w.fc1, &s.latent_in)?;
        self.mlp(&w.shared, &s.shared)?;
        let tags: Vec<i32> = download(stream, &s.router_ids, self.rows * TOP_K)?;
        if tags.iter().any(|&id| !(0..EXPERTS as i32).contains(&id)) {
            return Err("ERNIE-5.5 router returned an invalid expert".into());
        }
        let mut keys = tags
            .iter()
            .map(|&id| base + id as usize)
            .collect::<Vec<_>>();
        keys.sort_unstable();
        keys.dedup();
        if self.rows <= DECODE_ROWS && pool.can_demand(&keys) {
            self.moe_decode(base, pool, &tags, &keys)?;
        } else {
            self.moe_prefill(base, pool, &tags, &keys)?;
        }
        self.norm(&s.latent_out, LATENT, &w.norm, &s.latent_out, LATENT)?;
        self.q4(&s.latent_out, &w.fc2, &s.y)?;
        self.add
            .add_bf16(stream, s.y.ptr(), s.shared.ptr(), self.rows * D)?;
        Ok(())
    }

    fn moe_decode(
        &self,
        base: usize,
        pool: &mut TieredExpertPool,
        tags: &[i32],
        keys: &[usize],
    ) -> Result<()> {
        let (s, stream, t) = (self.s, self.stream, self.rows as u32);
        pool.demand(stream, base, EXPERTS, keys)?;
        let compute = (|| -> Result<()> {
            let slots = tags
                .iter()
                .map(|&id| {
                    pool.vram_cache
                        .peek(base + id as usize)
                        .map(|slot| slot as i32)
                        .ok_or("missing demanded expert slot")
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            upload(stream, &s.expert_slots, &slots)?;
            let [gate, up, down] = expert_matrices(pool, false)?;
            let slots = I32::new(&s.expert_slots)?;
            let x = Bf16::new(&s.latent_in)?;
            let mid = Bf16::new(&s.expert_mid)?;
            let weights = F32::new(&s.router_weights)?;
            let out = Bf16::new(&s.latent_out)?;
            if self.rows == 1 {
                self.ops
                    .mxfp4_moe_gate_up_situ(stream, x, gate, up, slots, mid, TOP_K as u32)?;
                self.ops.mxfp4_moe_down_reduce(
                    stream,
                    mid,
                    down,
                    slots,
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
                    mid,
                    t,
                    TOP_K as u32,
                )?;
                self.ops.mxfp4_moe_down_reduce_batched(
                    stream,
                    mid,
                    down,
                    slots,
                    weights,
                    out,
                    t,
                    TOP_K as u32,
                )?;
            }
            Ok(())
        })();
        let release = pool.mark_compute_done(stream);
        compute?;
        Ok(release?)
    }

    fn moe_prefill(
        &self,
        base: usize,
        pool: &mut TieredExpertPool,
        tags: &[i32],
        keys: &[usize],
    ) -> Result<()> {
        let s = self.s;
        let weights = download::<f32>(self.stream, &s.router_weights, tags.len())?;
        pool.pf_begin(self.stream)?;
        let plan = PrefillPlan::new(pool, base, tags, &weights, keys);
        upload(self.stream, &s.expert_slots, &plan.slots)?;
        upload(self.stream, &s.expert_offsets, &plan.offsets)?;
        upload(self.stream, &s.expert_group_counts, &plan.counts)?;
        upload(self.stream, &s.expert_tokens, &plan.tokens)?;
        upload(self.stream, &s.expert_weights, &plan.weights)?;
        upload(self.stream, &s.expert_inverse, &plan.inverse)?;

        if let Some(wave) = plan.waves.first() {
            if let Tier::Nvme(buf) = wave.tier {
                pool.pf_submit_nvme_wave(buf, &wave.keys)?;
            }
        }
        for (i, wave) in plan.waves.iter().enumerate() {
            match wave.tier {
                Tier::Vram => {}
                Tier::Ram(buf) => {
                    pool.pf_stage_htod_wave_raw(self.stream, buf, &wave.keys, true)?
                }
                Tier::Nvme(buf) => {
                    pool.pf_reap_nvme_wave()?;
                    pool.pf_stage_htod_wave_raw(self.stream, buf, &wave.keys, false)?;
                }
            }
            // Keep one NVMe wave in flight while the current wave's kernels run.
            if let Some(next) = plan.waves.get(i + 1) {
                if let Tier::Nvme(buf) = next.tier {
                    pool.pf_submit_nvme_wave(buf, &next.keys)?;
                }
            }
            self.run_wave(pool, wave, i)?;
            if let Tier::Ram(buf) | Tier::Nvme(buf) = wave.tier {
                pool.pf_mark_wave_compute_done(self.stream, buf)?;
            }
        }
        pool.pf_end()?;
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

    fn run_wave(&self, pool: &TieredExpertPool, wave: &Wave, i: usize) -> Result<()> {
        let s = self.s;
        let [gate, up, down] = expert_matrices(pool, !matches!(wave.tier, Tier::Vram))?;
        let n = wave.routes.len();
        let groups = ExpertGroups {
            slots: I32::new(&s.expert_slots)?.slice(wave.slots.start, wave.slots.len())?,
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
        self.ops.mxfp4_moe_pf_down(
            self.stream,
            mid,
            down,
            groups,
            F32::new(&s.expert_weights)?.slice(start, n)?,
            Bf16::new(&s.expert_out)?.slice(start * LATENT, n * LATENT)?,
        )?;
        Ok(())
    }
}

fn expert_matrices(pool: &TieredExpertPool, staged: bool) -> Result<[ExpertMatrix<'_>; 3]> {
    let make = |p| {
        ExpertMatrix::new(
            Bytes::new(if staged {
                pool.pf_stage_vram(p)
            } else {
                pool.vram_slab(p)
            })?,
            LATENT as u32,
            LATENT as u32,
            pool.hot_stride(p),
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
    offsets: Vec<i32>,
    counts: Vec<i32>,
    tokens: Vec<i32>,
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
        for (route, &expert) in tags.iter().enumerate() {
            sorted[expert as usize].push(route);
        }
        let mut plan = Self {
            waves: Vec::new(),
            slots: Vec::new(),
            offsets: Vec::new(),
            counts: Vec::new(),
            tokens: Vec::with_capacity(tags.len()),
            weights: Vec::with_capacity(tags.len()),
            inverse: vec![0; tags.len()],
        };
        if !residents.is_empty() {
            plan.wave(Tier::Vram, &residents, base, &sorted, weights);
        }
        let mut wave_index = 0;
        for (is_ram, keys) in [(true, ram), (false, nvme)] {
            for wave in keys.chunks(PF_WAVE_SLOTS) {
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
                plan.wave(tier, &entries, base, &sorted, weights);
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
    ) {
        let slot_start = self.slots.len();
        let offset_start = self.offsets.len();
        let route_start = self.tokens.len();
        for &(key, slot) in entries {
            self.slots.push(slot as i32);
            self.offsets.push((self.tokens.len() - route_start) as i32);
            for &route in &routes[key - base] {
                self.inverse[route] = self.tokens.len() as i32;
                self.tokens.push((route / TOP_K) as i32);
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
