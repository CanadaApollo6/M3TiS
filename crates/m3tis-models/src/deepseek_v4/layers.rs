mod prefill;
mod wave;
pub(super) use wave::WaveIo;

use super::{config::ExpertKind, state::PartialGroup, weights::*, *};
use crate::nemotron_h::weights::upload_slice;
use m3tis_cuda::{
    PinnedHostBuf,
    deepseek_v4_ops::{ExpertKind as Mx, *},
    exl3::Codebook,
    exl3_dense::{Exl3DenseKernels, Exl3DenseScratch, Exl3Weight},
    glm_ops::GlmOpsKernels,
    linear::LinearKernels,
    nvfp4_moe::Nvfp4MoeKernels,
};
pub(super) struct Kernels {
    pub ops: DeepseekV4Ops,
    dosa: Option<m3tis_cuda::dosa_plus::DosaPlusOps>,
    pub linear: LinearKernels,
    pub glm: GlmOpsKernels,
    reduce: Nvfp4MoeKernels,
    exl: Option<(Exl3DenseKernels, Exl3DenseScratch)>,
}
impl Kernels {
    pub fn load(
        ctx: &Arc<CudaContext>,
        c: &DeepseekV4Config,
        rows: usize,
        opts: &LoadOptions,
        fast_dense: bool,
    ) -> Result<Self> {
        let exl = if c.kind == ExpertKind::Exl3 {
            let k = [
                c.h,
                c.dspark
                    .as_ref()
                    .map_or(0, |ds| ds.target_layers.len() * c.h),
                c.inter,
                c.q_rank,
                c.heads * 512 / c.groups,
                c.groups * c.o_rank,
                c.engram
                    .as_ref()
                    .map_or(0, |e| e.head_dim * e.n_hash_cols()),
            ]
            .into_iter()
            .max()
            .unwrap();
            Some((
                Exl3DenseKernels::load(ctx)?,
                // Keep prefill on the same split-K path as verification and decode.
                Exl3DenseScratch::alloc(ctx, rows.min(8), k)?,
            ))
        } else {
            None
        };
        let mut ops = DeepseekV4Ops::load(ctx)?;
        ops.fast_dense = fast_dense;
        Ok(Self {
            ops,
            dosa: opts.load_dosa(ctx)?,
            linear: LinearKernels::load(ctx)?,
            glm: GlmOpsKernels::load(ctx)?,
            reduce: Nvfp4MoeKernels::load(ctx)?,
            exl,
        })
    }
}
struct ResidentMap {
    slots: DeviceBuf,
    inters: DeviceBuf,
}

pub(super) struct Scratch {
    pos: DeviceBuf,
    tokens: DeviceBuf,
    image_mask: DeviceBuf,
    engram_mask: DeviceBuf,
    h: DeviceBuf,
    res: DeviceBuf,
    x: DeviceBuf,
    /// FFN input after activation QAT, when the shared expert launches after the router fence.
    xq: DeviceBuf,
    pre: DeviceBuf,
    next: DeviceBuf,
    post: DeviceBuf,
    comb: DeviceBuf,
    qr: DeviceBuf,
    qn: DeviceBuf,
    q: DeviceBuf,
    kv: DeviceBuf,
    win: DeviceBuf,
    history: DeviceBuf,
    o: DeviceBuf,
    oa: DeviceBuf,
    y: DeviceBuf,
    pool_k: DeviceBuf,
    pool_s: DeviceBuf,
    latent: DeviceBuf,
    ik: DeviceBuf,
    ikn: DeviceBuf,
    iq: DeviceBuf,
    iw: DeviceBuf,
    scores: DeviceBuf,
    indices: DeviceBuf,
    mask: DeviceBuf,
    ew: DeviceBuf,
    es: DeviceBuf,
    embed: DeviceBuf,
    ekv: DeviceBuf,
    logits: DeviceBuf,
    ids: DeviceBuf,
    weights: DeviceBuf,
    slots: DeviceBuf,
    inters: DeviceBuf,
    gate: DeviceBuf,
    up: DeviceBuf,
    mid: DeviceBuf,
    shared: DeviceBuf,
    combined: DeviceBuf,
    slot_order: DeviceBuf,
    shared_offset: usize,
    qat: DeviceBuf,
    route: DeviceBuf,
    stage: [DeviceBuf; 3],
    pub exl: Option<Exl3Weight>,
    maps: Vec<Option<ResidentMap>>,
}
impl Scratch {
    pub fn new(
        ctx: &Arc<CudaContext>,
        s: &Stream,
        c: &DeepseekV4Config,
        rows: usize,
        max: usize,
        pool: &TieredExpertPool,
        expert_inters: &[i32],
    ) -> Result<Self> {
        let alloc = |n: usize| ctx.alloc_device(n.max(4));
        let b = |n: usize| alloc(rows * n * 2);
        let f = |n: usize| alloc(rows * n * 4);
        let h = c.h;
        let i = c.inter;
        let a = c.heads * 512;
        let e = c
            .engram
            .as_ref()
            .map_or(0, |e| e.head_dim * e.n_hash_cols());
        let strides = pool.catalog.max_strides;
        if expert_inters.iter().any(|&i| i != c.inter as i32) {
            let pruned = expert_inters.iter().filter(|&&i| i == 0).count();
            let compact = expert_inters
                .iter()
                .filter(|&&i| i > 0 && i < c.inter as i32)
                .count();
            let live = expert_inters.len() - pruned;
            let mean_pct = 100. * expert_inters.iter().map(|&i| f64::from(i)).sum::<f64>()
                / (live as f64 * c.inter as f64);
            eprintln!(
                "[deepseek_v4] {:?} pack, {live}/{} live, {pruned} pruned, {compact} compacted, mean live width {mean_pct:.1}%",
                c.pack_kind(&pool.catalog),
                expert_inters.len()
            );
        }
        let mut maps = vec![];
        for l in 0..c.layers {
            let ids: Vec<i32> = (l * c.experts..(l + 1) * c.experts)
                .map(|key| pool.vram_cache.peek(key).map_or(-1, |v| pool.vram_block(v) as i32))
                .collect();
            maps.push(
                if c.kind != ExpertKind::Exl3
                    && ids.iter().filter(|&&id| id >= 0).count() == pool.catalog.layer_live_count(l)
                {
                    Some(ResidentMap {
                        slots: upload_slice(ctx, s, &ids)?,
                        inters: upload_slice(
                            ctx,
                            s,
                            &expert_inters[l * c.experts..(l + 1) * c.experts],
                        )?,
                    })
                } else {
                    None
                },
            )
        }
        let exl = if c.kind == ExpertKind::Exl3 {
            Some(Exl3Weight {
                trellis: alloc(*strides.iter().max().unwrap())?,
                suh: alloc(h.max(i) * 2)?,
                svh: alloc(h.max(i) * 2)?,
                k: h,
                n: i,
                k2: 0,
                cb: Codebook::Mul1,
            })
        } else {
            None
        };
        Ok(Self {
            pos: f(1)?,
            tokens: f(1)?,
            image_mask: alloc(rows)?,
            engram_mask: alloc(rows)?,
            h: b(h * 4)?,
            res: b(h * 4)?,
            x: b(h)?,
            xq: b(h)?,
            pre: f(4)?,
            next: f(4)?,
            post: f(4)?,
            comb: f(16)?,
            qr: b(c.q_rank)?,
            qn: b(c.q_rank)?,
            q: b(a)?,
            kv: b(512)?,
            win: b(512)?,
            history: alloc(c.window * 1024)?,
            o: b(a)?,
            oa: b(c.groups * c.o_rank)?,
            y: b(h)?,
            pool_k: f(1024)?,
            pool_s: f(1024)?,
            latent: b(512)?,
            ik: b(128)?,
            ikn: b(128)?,
            iq: b(128 * c.index_heads)?,
            iw: b(c.index_heads)?,
            scores: f(max)?,
            indices: f(c.index_topk)?,
            mask: alloc(rows * max)?,
            ew: alloc(rows * e)?,
            es: alloc(rows * e / 32)?,
            embed: b(e)?,
            ekv: b(h * 5)?,
            logits: f(c.experts)?,
            ids: f(c.topk)?,
            weights: f(c.topk)?,
            slots: f(c.topk)?,
            inters: f(c.topk)?,
            gate: b(i)?,
            up: b(i)?,
            mid: b(i * c.topk)?,
            shared: b(h)?,
            combined: b(h * (c.topk + 1))?,
            shared_offset: rows * c.topk * h * 2,
            slot_order: upload_slice(
                ctx,
                s,
                &(0..rows)
                    .flat_map(|r| {
                        (r * c.topk..(r + 1) * c.topk).chain(std::iter::once(rows * c.topk + r))
                    })
                    .map(|p| p as i32)
                    .collect::<Vec<_>>(),
            )?,
            qat: b([
                h,
                i * c.topk,
                c.q_rank,
                e,
                c.o_rank * c.groups,
                c.dspark.as_ref().map_or(0, |ds| ds.target_layers.len() * h),
            ]
            .into_iter()
            .max()
            .unwrap())?,
            route: b(h)?,
            stage: [
                alloc(
                    strides[0]
                        * if c.kind == ExpertKind::Exl3 {
                            1
                        } else {
                            c.topk
                        },
                )?,
                alloc(
                    strides[1]
                        * if c.kind == ExpertKind::Exl3 {
                            1
                        } else {
                            c.topk
                        },
                )?,
                alloc(
                    strides[2]
                        * if c.kind == ExpertKind::Exl3 {
                            1
                        } else {
                            c.topk
                        },
                )?,
            ],
            maps,
            exl,
        })
    }
}
struct Block<'a> {
    s: &'a Stream,
    c: &'a DeepseekV4Config,
    k: &'a Kernels,
    b: &'a Scratch,
    expert_inters: &'a [i32],
    rows: usize,
    /// A verify batch that may be rolled back in place. The accepted rows stay as they are, so
    /// BF16 projections round like one call per row and compressors journal their input rows.
    journal: bool,
}
fn compression<'a>(
    m: &'a Compressor,
    p: &'a PartialGroup,
    [kv, score]: [&'a DeviceBuf; 2],
    ratio: usize,
) -> Result<Compression<'a>> {
    Ok(Compression {
        kv: view(kv)?,
        score: view(score)?,
        ape: m.ape.as_ref().map(view).transpose()?,
        kv_state: view(&p.kv)?,
        score_state: view(&p.score)?,
        ratio: ratio as u32,
    })
}
fn view<T: Copy>(b: &DeviceBuf) -> Result<Tensor<'_, T>> {
    Ok(Tensor::new(b)?)
}
impl Block<'_> {
    fn qat_block(&self, d: usize) -> usize {
        let block = self.c.block[1];
        if block != 0 && d % block == 0 {
            block
        } else {
            0
        }
    }
    fn qat(&self, x: &DeviceBuf, n: usize, d: usize) -> Result<()> {
        let block = self.qat_block(d);
        if block != 0 {
            self.k.ops.act_quant_fp8_inplace(
                self.s,
                view(x)?,
                n as u32,
                d as u32,
                d as u32,
                block as u32,
            )?
        }
        Ok(())
    }
    fn project(
        &self,
        w: &DenseWeight,
        x: &DeviceBuf,
        y: &DeviceBuf,
        n: usize,
        f32_out: bool,
    ) -> Result<()> {
        let s = self.s;
        match w {
            DenseWeight::Fp8 { k, .. } => {
                if f32_out {
                    return Err("FP8 requires BF16 output".into());
                }
                s.dtod_async(self.b.qat.ptr(), x.ptr(), n * k * 2)?;
                self.qat(&self.b.qat, n, *k)?;
                self.linear_fp8(w.matrix()?, &self.b.qat, y, n)?;
            }
            DenseWeight::Bf16(buf, out, k) if self.journal => {
                let bytes = if f32_out { 4 } else { 2 };
                for start in (0..n).step_by(8) {
                    self.k.linear.linear_bf16_rowwise(
                        s,
                        x.at(start * k * 2),
                        *k,
                        buf.ptr(),
                        y.at(start * out * bytes),
                        *out,
                        (n - start).min(8),
                        *out,
                        *k,
                        f32_out,
                    )?
                }
            }
            DenseWeight::Bf16(buf, out, k) => self.k.linear.linear_bf16(
                s,
                x.ptr(),
                *k,
                buf.ptr(),
                y.ptr(),
                *out,
                n,
                *out,
                *k,
                f32_out,
            )?,
            DenseWeight::Q4(w) => {
                self.k
                    .linear
                    .linear_q4(s, x.ptr(), w.k, w, y.ptr(), w.n, n, f32_out)?
            }
            DenseWeight::Exl3(w) => {
                let (kernels, sc) = self.k.exl.as_ref().ok_or("missing EXL3 kernels")?;
                kernels.linear_exl3(s, sc, x.ptr(), w.k, w, y.ptr(), w.n, n, f32_out)?
            }
        }
        Ok(())
    }
    /// The native FP8 GEMV kernel accepts up to eight rows per launch.
    fn linear_fp8(&self, m: Fp8Matrix, xq: &DeviceBuf, y: &DeviceBuf, n: usize) -> Result<()> {
        let (k, out) = (m.k as usize, m.n as usize);
        for start in (0..n).step_by(8) {
            let rows = (n - start).min(8);
            self.k.ops.linear_fp8(
                self.s,
                Bf16::new(xq)?.slice(start * k, rows * k)?,
                m,
                Bf16::new(y)?.slice(start * out, rows * out)?,
                rows as u32,
            )?;
        }
        Ok(())
    }
    fn pre(&self, m: &Mix, norm: &DeviceBuf, ffn: bool) -> Result<()> {
        let b = self.b;
        let c = self.c;
        let n = self.rows as u32;
        let (res, cur, prev) = if ffn {
            (&b.res, &b.pre, &b.next)
        } else {
            (&b.h, &b.next, &b.pre)
        };
        self.k.ops.mhc_mixes(
            self.s,
            view(res)?,
            view(&m.projection)?,
            view(&m.scale)?,
            view(&m.base)?,
            view(cur)?,
            view(&b.post)?,
            view(&b.comb)?,
            n,
            c.h as u32,
            c.eps,
            c.hc_eps,
            c.iters,
        )?;
        self.k.ops.mhc_pre_norm(
            self.s,
            view(res)?,
            view(if c.variant == Variant::V41 { prev } else { cur })?,
            Some(view(norm)?),
            view(&b.x)?,
            n,
            c.h as u32,
            c.eps,
        )?;
        Ok(())
    }
    fn post(&self, ffn: bool) -> Result<()> {
        let b = self.b;
        let (res, out) = if ffn { (&b.res, &b.h) } else { (&b.h, &b.res) };
        self.k.ops.mhc_post(
            self.s,
            view(res)?,
            view(&b.y)?,
            view(&b.post)?,
            view(&b.comb)?,
            view(out)?,
            self.rows as u32,
            self.c.h as u32,
        )?;
        Ok(())
    }
    fn compress(
        &self,
        m: &Compressor,
        p: Option<&PartialGroup>,
        r: usize,
        d: usize,
        out: &DeviceBuf,
    ) -> Result<()> {
        let b = self.b;
        let s = self.s;
        let n = self.rows;
        if let Some(gate) = &m.gate {
            let p = p.ok_or("missing compressor state")?;
            let [kv, score] = match &p.journal {
                Some(journal) if self.journal => journal.each_ref(),
                _ => [&b.pool_k, &b.pool_s],
            };
            self.project(&m.kv, &b.x, kv, n, true)?;
            self.project(gate, &b.x, score, n, true)?;
            self.k.ops.compress_pool(
                s,
                compression(m, p, [kv, score], r)?,
                view(&b.pos)?,
                view(&m.norm)?,
                view(out)?,
                n as u32,
                d as u32,
                self.c.eps,
            )?
        } else {
            self.project(&m.kv, &b.x, &b.pool_k, n, false)?;
            self.k.ops.compress_direct(
                s,
                view(&b.pool_k)?,
                view(&m.norm)?,
                view(out)?,
                n as u32,
                self.c.eps,
            )?
        }
        Ok(())
    }
    fn project_qkv(&self, w: &Layer, cs: F32) -> Result<()> {
        let (s, b, c, n, ops) = (self.s, self.b, self.c, self.rows, &self.k.ops);
        let rows = n as u32;
        let v41 = c.variant == Variant::V41;
        let pos = view(&b.pos)?;
        self.project(&w.qa, &b.x, &b.qr, n, false)?;
        self.k.glm.rmsnorm_bf16(
            s,
            b.qr.ptr(),
            c.q_rank,
            w.qnorm.ptr(),
            b.qn.ptr(),
            c.q_rank,
            n,
            c.q_rank,
            c.eps,
        )?;
        self.project(&w.qb, &b.qn, &b.q, n, false)?;
        ops.q_prep(
            s,
            view(&b.q)?,
            pos,
            cs,
            rows,
            c.heads as u32,
            (!v41).then_some(c.eps),
        )?;
        self.project(&w.kv, &b.x, &b.kv, n, false)?;
        Ok(())
    }
    fn attention(&self, l: usize, w: &Layer, state: &State) -> Result<()> {
        let s = self.s;
        let b = self.b;
        let c = self.c;
        let ops = &self.k.ops;
        let n = self.rows;
        let rows = n as u32;
        let v41 = c.variant == Variant::V41;
        let r = c.ratios[l];
        let st = &state.layers[l];
        let src = &state.layers[c.kv_owner[l]];
        let pos = view(&b.pos)?;
        let cs = view(if r == 0 {
            &state.rope
        } else {
            &state.compressed_rope
        })?;
        self.project_qkv(w, cs)?;
        let history = (n > 1).then(|| view(&b.history)).transpose()?;
        let linear = (n > 1).then(|| view(&b.win)).transpose()?;
        ops.win_kv_insert(
            s,
            view(&b.kv)?,
            view(&w.kvnorm)?,
            pos,
            cs,
            view(&st.ring)?,
            linear,
            history,
            rows,
            c.eps,
            v41,
        )?;
        let window = match (history, linear) {
            (Some(history), Some(linear)) => Window::Chunk { history, linear },
            _ => Window::Ring(view(&st.ring)?),
        };
        let compressed = if r > 0 {
            let cache = view(src.compressed.as_ref().ok_or("missing compressed cache")?)?;
            if let Some(m) = &w.compressor {
                if v41 && r > 1 && !n.is_multiple_of(r) {
                    // A partial group may not emit the last latent. The fixed-shape
                    // index projection runs before idx_prep_k discards this row.
                    s.memset_d32_async(b.latent.at(n.div_ceil(r) * 1024 - 1024), 0, 256)?;
                }
                self.compress(m, st.pool.as_ref(), r, 512, &b.latent)?;
                ops.compress_store_kv(
                    s,
                    view(&b.latent)?,
                    pos,
                    cs,
                    cache,
                    rows,
                    r as u32,
                    if v41 {
                        CacheMode::V41Kv
                    } else {
                        CacheMode::V4Kv
                    },
                )?;
            }
            let width = (state.max_ctx / r).max(1) as u32;
            if let Some(i) = &w.indexer {
                let keys = view(src.keys.as_ref().ok_or("missing index cache")?)?;
                match &i.keys {
                    IndexKeys::Latent(wk, kn) => {
                        let count = n.div_ceil(r);
                        self.project(wk, &b.latent, &b.ik, count, false)?;
                        self.k.glm.rmsnorm_bf16(
                            s,
                            b.ik.ptr(),
                            128,
                            kn.ptr(),
                            b.ikn.ptr(),
                            128,
                            count,
                            128,
                            c.eps,
                        )?;
                        ops.idx_prep_k(s, view(&b.ikn)?, pos, cs, keys, rows, r as u32, false)?
                    }
                    IndexKeys::Overlap(m) => {
                        self.compress(m, st.index_pool.as_ref(), r, 128, &b.ikn)?;
                        ops.idx_prep_k(s, view(&b.ikn)?, pos, cs, keys, rows, r as u32, true)?
                    }
                    IndexKeys::Shared => (),
                }
                self.project(&i.q, &b.qn, &b.iq, n, false)?;
                ops.idx_prep_q(s, view(&b.iq)?, pos, cs, rows, c.index_heads as u32, !v41)?;
                self.project(&i.weights, &b.x, &b.iw, n, false)?;
                let mask = c
                    .candidate
                    .is_some_and(|i| l > i)
                    .then(|| view(&b.mask))
                    .transpose()?;
                // The CED producer also needs all scores to construct the next mask.
                if let Some(op) = self.k.dosa.as_ref().filter(|op| {
                    mask.is_none() && c.candidate != Some(l)
                        && op.eligible(width, r as u32, c.index_topk as u32)
                }) {
                    ops.idx_dosa(
                        op, s, view(&b.iq)?, keys, view(&b.iw)?, pos, view(&b.scores)?,
                        view(&b.indices)?, rows, c.index_heads as u32, width, r as u32,
                        c.index_topk as u32,
                    )?;
                } else {
                    ops.idx_score(
                        s,
                        view(&b.iq)?,
                        keys,
                        view(&b.iw)?,
                        pos,
                        mask,
                        view(&b.scores)?,
                        rows,
                        c.index_heads as u32,
                        width,
                        r as u32,
                    )?;
                    if c.candidate == Some(l) {
                        ops.select_candidate_blocks(
                            s,
                            view(&b.scores)?,
                            pos,
                            view(&b.mask)?,
                            rows,
                            width,
                            r as u32,
                            c.candidate_blocks as u32,
                        )?
                    }
                    ops.idx_topk(
                        s,
                        view(&b.scores)?,
                        pos,
                        view(&b.indices)?,
                        rows,
                        width,
                        r as u32,
                        c.index_topk as u32,
                        0,
                    )?;
                }
            }
            Some(Compressed {
                cache,
                ratio: r as u32,
                indices: if r != 128 {
                    Some((view(&b.indices)?, c.index_topk as u32, 0))
                } else {
                    None
                },
            })
        } else {
            None
        };
        ops.sparse_attend(
            s,
            view(&b.q)?,
            window,
            c.window as u32,
            compressed,
            view(&w.sink)?,
            pos,
            view(&b.o)?,
            rows,
            c.heads as u32,
        )?;
        ops.inv_rope_o(s, view(&b.o)?, pos, cs, rows, c.heads as u32, v41)?;
        self.output(w)
    }
    fn output(&self, w: &Layer) -> Result<()> {
        let (s, b, c, n, ops) = (self.s, self.b, self.c, self.rows, &self.k.ops);
        let rows = n as u32;
        let gi = c.heads * 512 / c.groups;
        match &w.oa {
            GroupedWoA::Bf16(buf) => ops.grouped_wo_a_bf16(
                s,
                view(&b.o)?,
                view(buf)?,
                view(&b.oa)?,
                rows,
                c.groups as u32,
                gi as u32,
                c.o_rank as u32,
            )?,
            GroupedWoA::Fp8(w) => ops.grouped_wo_a_fp8(
                s,
                view(&b.o)?,
                w.matrix()?,
                view(&b.oa)?,
                rows,
                c.groups as u32,
            )?,
            GroupedWoA::Exl3Slices(slices) => {
                let (exl, sc) = self.k.exl.as_ref().ok_or("missing EXL3 kernels")?;
                for (g, w) in slices.iter().enumerate() {
                    exl.linear_exl3(
                        s,
                        sc,
                        b.o.at(g * gi * 2),
                        gi * c.groups,
                        w,
                        b.oa.at(g * c.o_rank * 2),
                        c.groups * c.o_rank,
                        n,
                        false,
                    )?
                }
            }
        }
        self.project(&w.ob, &b.oa, &b.y, n, false)
    }
    fn before_experts(
        &self,
        l: usize,
        w: &Layer,
        state: &State,
        images: bool,
        draft: Option<(&dspark::Dspark, &DeviceBuf, usize)>,
        early_router: bool,
    ) -> Result<()> {
        let b = self.b;
        let c = self.c;
        let n = self.rows;
        let s = self.s;
        let ops = &self.k.ops;
        if let Some(e) = &w.engram {
            let cols = c.engram.as_ref().unwrap().n_hash_cols();
            ops.engram_dequant_rows(
                s,
                view(&b.ew)?,
                view(&b.es)?,
                view(&b.embed)?,
                n as u32,
                cols as u32,
            )?;
            self.project(&e.wkv, &b.embed, &b.ekv, n, false)?;
            ops.engram_gate_add(
                s,
                view(&b.h)?,
                view(&b.ekv)?,
                view(&e.qk)?,
                images.then(|| view(&b.engram_mask)).transpose()?,
                n as u32,
                c.h as u32,
                c.eps,
            )?;
        }
        if let Some((d, taps, start)) = draft {
            let targets = &d.config().target_layers;
            if let Ok(slot) = targets.binary_search(&l) {
                let width = targets.len() * c.h;
                ops.stream_mean_tap(
                    s,
                    view(&b.h)?,
                    Bf16::new(taps)?.slice(start * width, n * width)?,
                    n as u32,
                    c.h as u32,
                    targets.len() as u32,
                    slot as u32,
                )?;
            }
        }
        self.pre(&w.attn, &w.attn_norm, false)?;
        self.attention(l, w, state)?;
        self.feed_forward(w, images, early_router)
    }
    /// With `early_router`, stop after the router and leave the QAT input in `xq`.
    /// The exclusive wave then launches the shared expert behind its router download.
    fn feed_forward(&self, w: &Layer, images: bool, early_router: bool) -> Result<()> {
        let (s, b, c, n, ops) = (self.s, self.b, self.c, self.rows, &self.k.ops);
        self.post(false)?;
        self.pre(&w.ffn, &w.ffn_norm, true)?;
        self.project(&w.router, &b.x, &b.logits, n, true)?;
        let mode = if let Some(t) = &w.tid {
            Routing::Hash {
                tid2eid: view(t)?,
                token_ids: view(&b.tokens)?,
            }
        } else {
            Routing::Score {
                bias: w.bias.as_ref().map(view).transpose()?,
                vision: if images {
                    Some((
                        view(w.bias_vl.as_ref().ok_or("missing vision bias")?)?,
                        view(&b.image_mask)?,
                    ))
                } else {
                    None
                },
            }
        };
        ops.router_sqrtsoftplus(
            s,
            view(&b.logits)?,
            mode,
            view(&b.ids)?,
            view(&b.weights)?,
            n as u32,
            c.experts as u32,
            c.topk as u32,
            1.,
            c.route_scale,
            c.variant == Variant::V4 || c.topk > 1,
            if c.variant == Variant::V41 { 1e-20 } else { 0. },
        )?;
        if early_router {
            s.dtod_async(b.xq.ptr(), b.x.ptr(), n * c.h * 2)?;
            return self.qat(&b.xq, n, c.h);
        }
        self.project(&w.shared[0], &b.x, &b.gate, n, false)?;
        self.project(&w.shared[1], &b.x, &b.up, n, false)?;
        self.shared_down(w)?;
        if c.kind != ExpertKind::Exl3 {
            self.qat(&b.x, n, c.h)?
        }
        Ok(())
    }
    /// The shared expert after an `early_router` [`Self::feed_forward`].
    fn shared_expert(&self, w: &Layer) -> Result<()> {
        let (b, n) = (self.b, self.rows);
        for (w, y) in [(&w.shared[0], &b.gate), (&w.shared[1], &b.up)] {
            if let DenseWeight::Fp8 { .. } = w {
                self.linear_fp8(w.matrix()?, &b.xq, y, n)?;
            } else {
                // Only FP8 weights take a QAT input.
                self.project(w, &b.x, y, n, false)?;
            }
        }
        self.shared_down(w)
    }
    fn shared_down(&self, w: &Layer) -> Result<()> {
        let (s, b, c, n, ops) = (self.s, self.b, self.c, self.rows, &self.k.ops);
        ops.swiglu_clamped_bf16(
            s,
            view(&b.gate)?,
            view(&b.up)?,
            None,
            view(&b.mid)?,
            n as u32,
            c.inter as u32,
            c.limit,
        )?;
        self.project(&w.shared[2], &b.mid, &b.shared, n, false)
    }
    fn finish(&self) -> Result<()> {
        self.finish_with_order(self.b.slot_order.ptr())
    }
    fn finish_with_order(&self, order: u64) -> Result<()> {
        // The upstream MoE accumulates per-expert BF16 outputs and the shared
        // branch in FP32. Rounding the partial routed sum changes the next mix.
        let b = self.b;
        self.s.dtod_async(
            b.combined.at(b.shared_offset),
            b.shared.ptr(),
            self.rows * self.c.h * 2,
        )?;
        self.k.reduce.reduce_sorted_slots_bf16(
            self.s,
            b.combined.ptr(),
            order,
            b.y.ptr(),
            self.rows,
            self.c.topk + 1,
            self.c.h,
        )?;
        self.post(true)
    }
}

enum MxBatch<'a> {
    Resident,
    Staged(usize),
    Calibrate {
        row: usize,
        pick: usize,
    },
    Grouped {
        staged: bool,
        slots: I32<'a>,
        inters: I32<'a>,
        x: Bf16<'a>,
        weights: Option<F32<'a>>,
        out: Bf16<'a>,
    },
}

impl Block<'_> {
    fn mx(&self, pool: &TieredExpertPool, batch: MxBatch<'_>) -> Result<()> {
        let c = self.c;
        let b = self.b;
        let s = self.s;
        let (row, rows, k, start) = match batch {
            MxBatch::Resident => (0, self.rows, c.topk, 0),
            MxBatch::Staged(row) => (row, 1, c.topk, 0),
            MxBatch::Calibrate { row, pick } => (row, 1, 1, pick),
            MxBatch::Grouped { .. } => (0, self.rows, 1, 0),
        };
        let (slots, inters) = match batch {
            MxBatch::Grouped { slots, inters, .. } => (slots, inters),
            _ => (
                I32::new(&b.slots)?.slice(start, rows * k)?,
                I32::new(&b.inters)?.slice(start, rows * k)?,
            ),
        };
        let ops = &self.k.ops;
        let kind = if c.pack_kind(&pool.catalog) == ExpertKind::Mxfp4 {
            Mx::Mxfp4
        } else {
            Mx::Mxfp8
        };
        let (i, h) = (c.inter, c.h);
        let matrix = |p: usize, n: usize, k: usize| {
            let (slab, stride, split) = if matches!(
                batch,
                MxBatch::Resident | MxBatch::Grouped { staged: false, .. }
            ) {
                if pool.vram_is_packed() {
                    // ExpertMatrix derives capacity from slab length / cold stride.
                    debug_assert_eq!(pool.vram_slab(p).len() / 128, pool.vram_blocks());
                    (pool.vram_slab(p), 128, Some((0, 128)))
                } else {
                    let (hot, cold) = pool.vram_hot_cold_slots();
                    (
                        pool.vram_slab(p),
                        pool.hot_stride(p),
                        (cold != 0).then(|| (hot, pool.cold_stride(p))),
                    )
                }
            } else if matches!(batch, MxBatch::Grouped { .. }) {
                (pool.pf_stage_vram(p), pool.hot_stride(p), None)
            } else {
                (&b.stage[p], pool.hot_stride(p), None)
            };
            ExpertMatrix::ragged(
                Bytes::new(slab)?,
                kind,
                n as u32,
                k as u32,
                stride,
                inters,
                split,
            )
        };
        let gate = matrix(0, i, h)?;
        let up = matrix(1, i, h)?;
        let down = matrix(2, h, i)?;
        let mid = view(&b.mid)?;
        let (x, weights, out) = match batch {
            MxBatch::Grouped {
                x, weights, out, ..
            } => (x, weights, out),
            _ => {
                let x = Bf16::new(&b.x)?.slice(row * h, rows * h)?;
                if matches!(batch, MxBatch::Calibrate { .. }) {
                    (x, None, view(&b.route)?)
                } else {
                    let weights = F32::new(&b.weights)?.slice(row * k, rows * k)?;
                    let out = Bf16::new(&b.combined)?.slice(row * k * h, rows * k * h)?;
                    (x, Some(weights), out)
                }
            }
        };
        let gate_op = if kind == Mx::Mxfp4 {
            DeepseekV4Ops::mxfp4_moe_gate_up_swiglu
        } else {
            DeepseekV4Ops::mxfp8_moe_gate_up_swiglu
        };
        let down_op = if kind == Mx::Mxfp4 {
            DeepseekV4Ops::mxfp4_moe_down_reduce
        } else {
            DeepseekV4Ops::mxfp8_moe_down_reduce
        };
        gate_op(
            ops,
            s,
            x,
            gate,
            up,
            slots,
            weights,
            mid,
            rows as u32,
            k as u32,
            c.limit,
        )?;
        // Gate writes zero through the full row stride. Widths end on QAT boundaries.
        self.qat(&b.mid, rows * k, i)?;
        down_op(ops, s, mid, down, slots, None, out, (rows * k) as u32, 1)?;
        Ok(())
    }
    fn resident(&self, l: usize, pool: &TieredExpertPool) -> Result<()> {
        let b = self.b;
        let c = self.c;
        let map = b.maps[l].as_ref().unwrap();
        self.k.ops.map_expert_slots_with_inters(
            self.s,
            view(&b.ids)?,
            view(&map.slots)?,
            view(&b.slots)?,
            Some((view(&map.inters)?, view(&b.inters)?)),
            (self.rows * c.topk) as u32,
            c.experts as u32,
        )?;
        self.mx(pool, MxBatch::Resident)?;
        self.finish()
    }
    fn routes(
        &self,
        l: usize,
        need_weights: bool,
        traces: Option<&mut TraceFiles>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let (b, s, c) = (self.b, self.s, self.c);
        let (k, h) = (c.topk, c.h);
        let ids = download::<i32>(s, &b.ids, self.rows * k)?;
        if ids.iter().any(|&id| id as usize >= c.experts) {
            return Err("invalid expert route".into());
        }
        let weights = if need_weights || traces.is_some() {
            download::<f32>(s, &b.weights, self.rows * k)?
        } else {
            vec![]
        };
        if let Some(traces) = traces {
            // feed_forward has already applied MX activation QAT. EXL3 uses the original BF16.
            let x = download::<u16>(s, &b.x, self.rows * h)?;
            let file = match traces.files.entry(l) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let path = traces.dir.join(format!("layer_{l:02}.bin"));
                    e.insert(std::fs::File::create_new(path)?)
                }
            };
            m3tis_format::reap::write_trace_frame(file, l, h, k, &x, &ids, &weights)?;
        }
        Ok((ids, weights))
    }
    #[allow(clippy::too_many_arguments)]
    fn streamed(
        &self,
        l: usize,
        w: &Layer,
        pool: &mut TieredExpertPool,
        mut exl: Option<&mut Exl3Weight>,
        mut reap: Option<&mut ReapProfile>,
        traces: Option<&mut TraceFiles>,
        wave: Option<&mut WaveIo>,
    ) -> Result<()> {
        if let Some(io) = wave {
            return self.exclusive_wave(l, w, pool, io);
        }
        let b = self.b;
        let s = self.s;
        let c = self.c;
        let k = c.topk;
        let h = c.h;
        let (ids, weights) = self.routes(l, reap.is_some(), traces)?;
        let base = l * c.experts;
        for (row, picks) in ids.chunks_exact(k).enumerate() {
            let mut slots = vec![];
            let mut inters = vec![];
            for (j, &id) in picks.iter().enumerate() {
                let key = base + id as usize;
                pool.expert_hits[key] += 1;
                if pool.vram_cache.peek(key).is_none() && pool.ram_cache.peek(key).is_none() {
                    pool.demand(s, base, c.experts, &[key])?;
                } else if pool.vram_cache.peek(key).is_some() {
                    pool.stats.vram_hits += 1;
                    pool.vram_cache.touch_hit(key)
                } else {
                    pool.stats.vram_misses += 1;
                    pool.stats.ram_hits += 1;
                    pool.ram_cache.touch_hit(key)
                }
                let entry = &pool.catalog.entries[key];
                let slot = pool.vram_cache.peek(key);
                let ram = pool.ram_expert_ptrs(key);
                let mut uploaded = 0u64;
                let mut copy = |p: usize, dst: u64| -> Result<()> {
                    let len = entry.components[p].len;
                    if let Some(slot) = slot {
                        let off = pool.vram_slot_byte_offset(p, slot);
                        s.dtod_async(dst, pool.vram_slab(p).at(off), len)?;
                    } else {
                        let src = ram.ok_or("missing expert after demand")?.0[p];
                        // Pinned entry stays leased until this stream is drained, before a later demand.
                        unsafe { s.htod_async(dst, src.cast(), len)? }
                        uploaded += len as u64;
                    }
                    Ok(())
                };
                if let Some(tmp) = exl.as_deref_mut() {
                    let route = row * k + j;
                    Block { rows: 1, ..*self }.exl_routes(
                        w,
                        entry,
                        tmp,
                        copy,
                        b.x.at(row * h * 2),
                        F32::new(&b.weights)?.slice(route, 1)?,
                        reap.as_deref_mut().map(|p| (p, &weights[route..=route])),
                    )?;
                    s.dtod_async(b.combined.at(route * h * 2), b.y.ptr(), h * 2)?;
                } else {
                    for p in 0..3 {
                        copy(p, b.stage[p].at(j * pool.catalog.max_strides[p]))?
                    }
                    slots.push(j as i32);
                    inters.push(self.expert_inters[key]);
                }
                pool.stats.htod_bytes += uploaded;
                pool.stats.ram_to_vram_bytes += uploaded;
                // An eviction must never race a staging copy, including reads from pinned RAM.
                s.synchronize()?;
                pool.mark_compute_done(s)?;
            }
            if exl.is_none() {
                upload(s, &b.slots, &slots)?;
                upload(s, &b.inters, &inters)?;
                if let Some(profile) = reap.as_deref_mut() {
                    for (j, &id) in picks.iter().enumerate() {
                        self.mx(pool, MxBatch::Calibrate { row, pick: j })?;
                        self.observe(
                            profile,
                            base + id as usize,
                            &b.route,
                            &[weights[row * k + j]],
                        )?;
                    }
                }
                self.mx(pool, MxBatch::Staged(row))?;
            }
        }
        self.finish()
    }
    #[allow(clippy::too_many_arguments)]
    fn exl_routes(
        &self,
        w: &Layer,
        entry: &m3tis_format::ExpertEntry,
        tmp: &mut Exl3Weight,
        mut copy: impl FnMut(usize, u64) -> Result<()>,
        x: u64,
        weights: F32<'_>,
        reap: Option<(&mut ReapProfile, &[f32])>,
    ) -> Result<()> {
        let (s, b, c, n) = (self.s, self.b, self.c, self.rows);
        let (ex, sc) = self.k.exl.as_ref().unwrap();
        let mut proj = |p: usize, x, y| -> Result<()> {
            let (a, z) = w.scales[entry.expert as usize][p]
                .as_ref()
                .ok_or("missing MUL1 scales")?;
            tmp.k = a.len() / 2;
            tmp.n = z.len() / 2;
            tmp.k2 = entry.components[p].k2 as i32;
            copy(p, tmp.trellis.ptr())?;
            s.dtod_async(tmp.suh.ptr(), a.ptr(), a.len())?;
            s.dtod_async(tmp.svh.ptr(), z.ptr(), z.len())?;
            ex.linear_exl3(s, sc, x, tmp.k, tmp, y, tmp.n, n, false)?;
            Ok(())
        };
        proj(0, x, b.gate.ptr())?;
        proj(1, x, b.up.ptr())?;
        let mut run = |weight| -> Result<()> {
            self.k.ops.swiglu_clamped_bf16(
                s,
                view(&b.gate)?,
                view(&b.up)?,
                weight,
                view(&b.mid)?,
                n as u32,
                c.inter as u32,
                c.limit,
            )?;
            proj(2, b.mid.ptr(), b.y.ptr())
        };
        if let Some((profile, host_weights)) = reap {
            run(None)?;
            self.observe(profile, entry.key, &b.y, host_weights)?;
        }
        run(Some(weights))
    }
    fn observe(
        &self,
        profile: &mut ReapProfile,
        key: usize,
        output: &DeviceBuf,
        weights: &[f32],
    ) -> Result<()> {
        let h = self.c.h;
        let rows = download::<u16>(self.s, output, weights.len() * h)?;
        for (&weight, row) in weights.iter().zip(rows.chunks_exact(h)) {
            let mut sq = 0.;
            let mut max = f32::NEG_INFINITY;
            for &bits in row {
                let x = f32::from_bits((bits as u32) << 16);
                sq += x * x;
                max = max.max(x)
            }
            profile.observe(key, weight, sq.sqrt(), max);
        }
        Ok(())
    }
}

struct Tile {
    images: bool,
    engram: Vec<engram::EngramRows>,
}

impl Tile {
    fn upload_engram(&self, s: &Stream, b: &Scratch, w: &Layer) -> Result<()> {
        if let Some(e) = &w.engram {
            upload(s, &b.ew, &self.engram[e.layer].weights)?;
            upload(s, &b.es, &self.engram[e.layer].scales)?;
        }
        Ok(())
    }
}

/// FP32 logits of up to [`HEAD_ROWS`] verification rows from one head launch.
pub(super) struct HeadBatch {
    device: DeviceBuf,
    host: PinnedHostBuf,
}
const HEAD_ROWS: usize = 8;
impl HeadBatch {
    /// None when verification has to run the head row by row to keep the serial bits.
    pub fn new(
        ctx: &Arc<CudaContext>,
        c: &DeepseekV4Config,
        head: &HeadWeight,
        rows: usize,
    ) -> Result<Option<Self>> {
        let exact = match head {
            DenseWeight::Bf16(..) => true,
            // One to eight rows share the tensor-core GEMV at these widths.
            DenseWeight::Q4(w) => w.k % 256 == 0,
            DenseWeight::Fp8 { .. } | DenseWeight::Exl3(_) => false,
        };
        if rows < 2 || !exact {
            return Ok(None);
        }
        let bytes = rows.min(HEAD_ROWS) * c.vocab * 4;
        Ok(Some(Self {
            device: ctx.alloc_device(bytes)?,
            host: ctx.alloc_pinned(bytes)?,
        }))
    }
}

impl Block<'_> {
    /// Project `rows` final states starting at `start`. Several rows give the bits of
    /// one call per row only for the heads that [`HeadBatch::new`] accepts.
    fn project_logits(
        &self,
        w: &Weights,
        start: usize,
        rows: usize,
        out: &DeviceBuf,
    ) -> Result<()> {
        let (s, b, c, h) = (self.s, self.b, self.c, self.c.h);
        let res = Bf16::new(&b.h)?.slice(start * 4 * h, rows * 4 * h)?;
        if let Some(head) = &w.hc {
            self.k.ops.hc_head_norm(
                s,
                res,
                view(&head.projection)?,
                view(&head.scale)?,
                view(&head.base)?,
                view(&w.norm)?,
                view(&b.x)?,
                rows as u32,
                h as u32,
                c.eps,
                c.hc_eps,
            )?
        } else {
            self.k.ops.mhc_pre_norm(
                s,
                res,
                F32::new(&b.pre)?.slice(start * 4, rows * 4)?,
                Some(view(&w.norm)?),
                view(&b.x)?,
                rows as u32,
                h as u32,
                c.eps,
            )?
        }
        if let DenseWeight::Bf16(head, n, k) = &w.head {
            self.k.linear.linear_bf16_rowwise(
                s,
                b.x.ptr(),
                *k,
                head.ptr(),
                out.ptr(),
                *n,
                rows,
                *n,
                *k,
                true,
            )?;
            return Ok(());
        }
        self.project(&w.head, &b.x, out, rows, true)
    }
}

impl DeepseekV4Engine {
    pub(super) fn ingest(&mut self, tokens: &[i32]) -> Result<()> {
        self.ingest_with_vision(tokens, &[])
    }
    pub(super) fn ingest_with_vision(
        &mut self,
        tokens: &[i32],
        spans: &[VisionEmbedSpan<'_>],
    ) -> Result<()> {
        if self.state.pos + tokens.len() > self.state.max_ctx {
            return Err("DeepSeek context full".into());
        }
        if tokens.len() > self.chunk_rows && self.prefill_batch > self.chunk_rows {
            let result = self.prefill_batches(tokens, spans);
            if result.is_err() {
                self.reset_after_error();
            }
            return result;
        }
        self.ingest_chunks(tokens, spans)
    }
    fn ingest_chunks(&mut self, tokens: &[i32], spans: &[VisionEmbedSpan<'_>]) -> Result<()> {
        for chunk in tokens.chunks(self.chunk_rows) {
            let mut tmp = self.scratch.exl.take();
            let result = self.chunk(chunk, tmp.as_mut(), None, spans);
            self.scratch.exl = tmp;
            result?;
            self.ingest_draft(chunk.len())?;
            self.state.pos += chunk.len();
            self.state.prefix_tokens.extend_from_slice(chunk);
            if let Some(profile) = &mut self.reap_profile {
                profile.add_tokens(chunk.len() as u64)
            }
        }
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn verify_lookup(&mut self, batch: &[i32]) -> Result<usize> {
        Ok(self.verify_batch(batch, None)?.0)
    }
    pub(super) fn verify_batch(
        &mut self,
        batch: &[i32],
        sample: Option<(&GenerateRequest<'_>, usize)>,
    ) -> Result<(usize, Option<i32>)> {
        if batch.len() < 2
            || batch.len() > self.chunk_rows
            || self.state.pos + batch.len() > self.max_ctx()
        {
            return Err("invalid DeepSeek draft length".into());
        }
        let n = batch.len();
        self.state.save(&self.stream, n)?;
        let hash = self.state.hash.as_ref().map(|h| h.snapshot_tail());
        let mut tmp = self.scratch.exl.take();
        let mut predictions = Vec::with_capacity(n - 1);
        let result = self.chunk(batch, tmp.as_mut(), Some((&mut predictions, sample)), &[]);
        self.scratch.exl = tmp;
        result?;
        let matched = predictions
            .iter()
            .zip(&batch[1..])
            .take_while(|&(&next, &draft)| self.cfg.accepts(next, draft))
            .count();
        let next = predictions.get(matched).copied();
        let accepted = &batch[..=matched];
        if accepted.len() < n {
            let in_place = n <= self.state.journal_rows;
            let keep = if in_place { accepted.len() } else { 0 };
            self.state.restore(&self.stream, n, keep)?;
            if let (Some(h), Some(tail)) = (&mut self.state.hash, hash) {
                h.restore_tail(&tail).map_err(|e| e.to_string())?;
                h.advance(&accepted[..keep]);
            }
            if !in_place {
                self.ingest(accepted)?;
                return Ok((matched, next));
            }
            self.rebuild_groups(keep)?;
        }
        self.ingest_draft(accepted.len())?;
        self.state.pos += accepted.len();
        self.state.prefix_tokens.extend_from_slice(accepted);
        Ok((matched, next))
    }
    /// Fold the leading `rows` journaled rows of a rolled-back batch into the restored groups.
    fn rebuild_groups(&self, rows: usize) -> Result<()> {
        for ((w, st), &r) in self
            .weights
            .layers
            .iter()
            .zip(&self.state.layers)
            .zip(&self.cfg.ratios)
        {
            let index = w.indexer.as_ref().and_then(|i| match &i.keys {
                IndexKeys::Overlap(m) => Some(m),
                _ => None,
            });
            for (m, p, d) in [
                (w.compressor.as_ref(), &st.pool, 512),
                (index, &st.index_pool, 128),
            ] {
                let (Some(m), Some(p)) = (m, p) else { continue };
                let journal = p.journal.as_ref().ok_or("missing compressor journal")?;
                self.kernels.ops.compress_state(
                    &self.stream,
                    compression(m, p, journal.each_ref(), r)?,
                    view(&self.scratch.pos)?,
                    rows as u32,
                    d,
                )?;
            }
        }
        Ok(())
    }
    fn init_tile(
        &mut self,
        chunk: &[i32],
        pos: usize,
        spans: &[VisionEmbedSpan<'_>],
    ) -> Result<Tile> {
        let b = &self.scratch;
        let s = &self.stream;
        let c = &self.cfg;
        let n = chunk.len();
        let h = c.h;
        let mut embeddings = vec![];
        self.weights.embed.gather_into(chunk, &mut embeddings)?;
        let mut image_mask = None;
        for span in spans {
            let start = pos.max(span.token_start);
            let end = (pos + n).min(span.token_start + span.token_len);
            if start >= end {
                continue;
            }
            embeddings[(start - pos) * h..(end - pos) * h].copy_from_slice(
                &span.embeds_bf16[(start - span.token_start) * h..(end - span.token_start) * h],
            );
            image_mask.get_or_insert_with(|| vec![false; n])[start - pos..end - pos].fill(true);
        }
        let engram_mask = if let Some(mask) = &image_mask {
            upload(
                s,
                &b.image_mask,
                &mask.iter().map(|&x| u8::from(x)).collect::<Vec<_>>(),
            )?;
            upload(
                s,
                &b.engram_mask,
                &mask.iter().map(|&x| u8::from(!x)).collect::<Vec<_>>(),
            )?;
            Some(mask.iter().map(|&x| !x).collect::<Vec<_>>())
        } else {
            None
        };
        let repeated: Vec<u16> = embeddings
            .chunks_exact(h)
            .flat_map(|r| r.iter().copied().cycle().take(4 * h))
            .collect();
        upload(s, &b.h, &repeated)?;
        upload(s, &b.tokens, chunk)?;
        upload(
            s,
            &b.pos,
            &(pos as i32..(pos + n) as i32).collect::<Vec<_>>(),
        )?;
        if c.variant == Variant::V41 {
            upload(s, &b.pre, &vec![[1f32, 0., 0., 0.]; n])?
        }
        let engram = if let (Some(hash), Some(store)) = (&mut self.state.hash, &self.weights.store)
        {
            let ids = hash
                .push(chunk, engram_mask.as_deref())
                .map_err(|e| e.to_string())?;
            store.fetch_all_layers(&ids, n).map_err(|e| e.to_string())?
        } else {
            vec![]
        };
        Ok(Tile {
            images: image_mask.is_some(),
            engram,
        })
    }
    fn chunk(
        &mut self,
        chunk: &[i32],
        mut tmp: Option<&mut Exl3Weight>,
        mut predictions: Option<(&mut Vec<i32>, Option<(&GenerateRequest<'_>, usize)>)>,
        spans: &[VisionEmbedSpan<'_>],
    ) -> Result<()> {
        let tile = self.init_tile(chunk, self.state.pos, spans)?;
        let verify = predictions.is_some();
        let (s, b, c, n) = (&self.stream, &self.scratch, &self.cfg, chunk.len());
        let journal = verify && n <= self.state.journal_rows;
        let reap_active = self.reap_active();
        // Coverage scans the whole pack. No wave evicts or promotes between layers.
        let mut wave = self
            .wave
            .as_mut()
            .filter(|_| !self.all_resident && !reap_active && self.pool.all_experts_resident());
        let early_router = wave.as_ref().is_some_and(|io| io.early_router);
        if early_router != self.graphs_early_router {
            // Graphs captured in the other mode stop at a different launch.
            self.graphs.iter_mut().for_each(|g| *g = None);
            self.graphs_early_router = early_router;
        }
        let block = Block {
            expert_inters: &self.expert_inters,
            s,
            c,
            k: &self.kernels,
            b,
            rows: n,
            journal,
        };
        for (l, w) in self.weights.layers.iter().enumerate() {
            #[cfg(test)]
            {
                self.layer_dispatches += 1;
            }
            tile.upload_engram(s, b, w)?;
            let resident = b.maps[l].is_some() && !reap_active && self.all_resident;
            let graph = (self.graphs_enabled && n == 1 && !tile.images && !reap_active)
                .then(|| &mut self.graphs[l]);
            decode_graph::launch(graph, s, || {
                block.before_experts(
                    l,
                    w,
                    &self.state,
                    tile.images,
                    self.dspark.as_ref().map(|d| (d, &d.taps, 0)),
                    early_router,
                )?;
                if resident {
                    block.resident(l, &self.pool)?
                }
                Ok(())
            })?;
            if !resident {
                block.streamed(
                    l,
                    w,
                    &mut self.pool,
                    tmp.as_deref_mut(),
                    self.reap_profile.as_mut(),
                    self.reap_traces.as_mut(),
                    wave.as_deref_mut(),
                )?
            } else {
                for id in download::<i32>(s, &b.ids, n * c.topk)? {
                    if id as usize >= c.experts {
                        return Err("invalid expert route".into());
                    }
                    self.pool.expert_hits[l * c.experts + id as usize] += 1
                }
                self.pool.stats.vram_hits += (n * c.topk) as u64;
            }
        }
        let last = &self.state.last_logits;
        // Returns whether to check the next draft. A replay checks them all, as it did before
        // rollbacks worked in place.
        let mut predict = |row: usize, logits: &[f32]| {
            let Some((out, sample)) = predictions.as_mut() else {
                return true;
            };
            // For a point-mass proposal d, a single target draw accepts with
            // P(d). On a mismatch it is distributed as P conditional on !=d.
            // Carry that sample across rollback, even if replay uses a
            // different GEMM batch size and rounds the logits differently.
            let next = match sample {
                Some((req, step)) => sample_target(logits, req, *step + row),
                None => argmax(logits),
            };
            out.push(next);
            !journal || c.accepts(next, chunk[row + 1])
        };
        if !verify {
            block.project_logits(&self.weights, n - 1, 1, last)?;
        } else if let Some(HeadBatch { device, host }) = &mut self.head_batch {
            for start in (0..n).step_by(HEAD_ROWS) {
                let rows = (n - start).min(HEAD_ROWS);
                block.project_logits(&self.weights, start, rows, device)?;
                // The final row is the next token's distribution, not a check of a draft.
                let checked = rows.min(n - 1 - start);
                let mut rejected = None;
                if checked > 0 {
                    unsafe {
                        s.dtoh_async(host.as_mut_ptr(), device.ptr(), checked * c.vocab * 4)?
                    };
                    s.synchronize()?;
                    let logits = &host.as_f32_mut()[..checked * c.vocab];
                    rejected = logits
                        .chunks_exact(c.vocab)
                        .enumerate()
                        .position(|(i, row)| !predict(start + i, row));
                }
                // A rejected draft makes its row the last one that stays.
                if let Some(row) = rejected.or((checked < rows).then_some(checked)) {
                    s.dtod_async(last.ptr(), device.at(row * c.vocab * 4), c.vocab * 4)?;
                }
                if rejected.is_some() {
                    break;
                }
            }
        } else {
            for row in 0..n {
                block.project_logits(&self.weights, row, 1, last)?;
                if row + 1 < n && !predict(row, &download(s, last, c.vocab)?) {
                    break;
                }
            }
        }
        s.synchronize()?;
        Ok(())
    }
}

impl DeepseekV4Engine {
    /// The target has committed exactly the leading rows of the current tap matrix.
    fn ingest_draft(&mut self, n: usize) -> Result<()> {
        let Some(d) = &self.dspark else { return Ok(()) };
        let st = self.state.draft.as_mut().ok_or("missing DSpark state")?;
        let (s, c, k, b) = (&self.stream, &self.cfg, &self.kernels, &self.scratch);
        let start = self.state.pos;
        if start != st.pos {
            return Err("DSpark cursor out of sync".into());
        }
        let rows = n.min(c.window);
        let width = d.config().target_layers.len() * c.h;
        let block = Block {
            s,
            c,
            k,
            b,
            rows,
            expert_inters: &self.expert_inters,
            journal: false,
        };
        let taps = if rows == n {
            &d.taps
        } else {
            s.dtod_async(
                d.tail.ptr(),
                d.taps.at((n - rows) * width * 2),
                rows * width * 2,
            )?;
            &d.tail
        };
        block.project(&d.weights.main, taps, &b.y, rows, false)?;
        k.glm.rmsnorm_bf16(
            s,
            b.y.ptr(),
            c.h,
            d.weights.main_norm.ptr(),
            b.x.ptr(),
            c.h,
            rows,
            c.h,
            c.eps,
        )?;
        let pos = I32::new(&b.pos)?.slice(n - rows, rows)?;
        for (w, ring) in d.weights.layers.iter().zip(&st.rings) {
            block.project(&w.kv, &b.x, &b.kv, rows, false)?;
            k.ops.win_kv_insert(
                s,
                view(&b.kv)?,
                view(&w.kvnorm)?,
                pos,
                view(&self.state.rope)?,
                view(ring)?,
                None,
                None,
                rows as u32,
                c.eps,
                true,
            )?;
        }
        st.pos = start + n;
        st.valid_from = st.pos.saturating_sub(c.window);
        Ok(())
    }
}

impl dspark::Dspark {
    pub(super) fn forward(
        &mut self,
        s: &Stream,
        k: &Kernels,
        state: &State,
        target: &Weights,
        anchor: i32,
    ) -> Result<Vec<u16>> {
        let st = state.draft.as_ref().ok_or("missing DSpark state")?;
        if st.pos != state.pos || st.valid_from != st.pos.saturating_sub(self.cfg.window) {
            return Err("invalid DSpark context".into());
        }
        let rows = self.config().block_size;
        let mut tokens = vec![self.config().noise_id as i32; rows];
        tokens[0] = anchor;
        let mut embed = vec![];
        target.embed.gather_into(&tokens, &mut embed)?;
        let c = &self.cfg;
        let h = c.h;
        let mut tmp = self.scratch.exl.take();
        let b = &self.scratch;
        let mut wave = self
            .wave
            .as_mut()
            .filter(|_| !self.resident && self.pool.all_experts_resident());
        let mut run = || -> Result<Vec<u16>> {
            let repeated: Vec<u16> = embed
                .chunks_exact(h)
                .flat_map(|r| r.iter().copied().cycle().take(4 * h))
                .collect();
            upload(s, &b.h, &repeated)?;
            upload(s, &b.pre, &vec![[1f32, 0., 0., 0.]; rows])?;
            upload(
                s,
                &b.pos,
                &(st.pos as i32..(st.pos + rows) as i32).collect::<Vec<_>>(),
            )?;
            let pos = view(&b.pos)?;
            let cs = view(&state.rope)?;
            let block = Block {
                s,
                c,
                k,
                b,
                rows,
                expert_inters: &self.expert_inters,
                journal: false,
            };
            let n = rows as u32;
            let early_router = wave.as_ref().is_some_and(|io| io.early_router);
            for (l, w) in self.weights.layers.iter().enumerate() {
                block.pre(&w.attn, &w.attn_norm, false)?;
                block.project_qkv(w, cs)?;
                k.ops
                    .dspark_kv_prep(s, view(&b.kv)?, view(&w.kvnorm)?, pos, cs, n, c.eps)?;
                k.ops.dspark_attend(
                    s,
                    view(&b.q)?,
                    view(&st.rings[l])?,
                    view(&b.kv)?,
                    view(&w.sink)?,
                    view(&b.o)?,
                    c.window as u32,
                    (st.pos - st.valid_from) as u32,
                    n,
                    c.heads as u32,
                )?;
                k.ops
                    .inv_rope_o(s, view(&b.o)?, pos, cs, n, c.heads as u32, true)?;
                block.output(w)?;
                block.feed_forward(w, false, early_router)?;
                if self.resident && b.maps[l].is_some() {
                    block.resident(l, &self.pool)?;
                } else {
                    block.streamed(
                        l,
                        w,
                        &mut self.pool,
                        tmp.as_mut(),
                        None,
                        None,
                        wave.as_deref_mut(),
                    )?;
                }
            }
            k.ops.mhc_pre_norm(
                s,
                view(&b.h)?,
                view(&b.pre)?,
                None,
                view(&b.x)?,
                n,
                h as u32,
                c.eps,
            )?;
            k.glm.rmsnorm_bf16(
                s,
                b.x.ptr(),
                h,
                self.weights.norm.ptr(),
                b.y.ptr(),
                h,
                rows,
                h,
                c.eps,
            )?;
            block.project(&target.head, &b.y, &self.logits, rows, true)?;
            download(s, &b.x, rows * h)
        };
        let result = run();
        self.scratch.exl = tmp;
        result
    }
}
