//! ERNIE's checkpoint-native, three-layer DSpark drafter.

use super::{
    Ernie55Engine, GenerateRequest, Result,
    config::*,
    download,
    layers::{Block, DecodeRouting},
    upload,
};
use crate::glm53::ForwardOpts;
use crate::qwen35_moe::{top_p_candidates, xorshift64};
use m3tis_cuda::ernie55_ops::{Bf16, Ernie55Ops, F32, I32};
use m3tis_cuda::glm_ops::GlmOpsKernels;
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use std::sync::Arc;

pub(super) struct Dspark {
    taps: DeviceBuf,
    tap_column: DeviceBuf,
    pub(super) rings: [DeviceBuf; DRAFT_LAYERS],
    prefix: DeviceBuf,
    markov: DeviceBuf,
    logits: DeviceBuf,
    pub(super) valid_from: usize,
    pub(super) pos: usize,
}

impl Dspark {
    pub(super) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let ring = || ctx.alloc_device(SWA_RING * KV_RANK * 2);
        Ok(Self {
            taps: ctx.alloc_device(SWA * DRAFT_LAYERS * D * 2)?,
            tap_column: ctx.alloc_device(SWA * D * 2)?,
            rings: [ring()?, ring()?, ring()?],
            prefix: ctx.alloc_device(4)?,
            markov: ctx.alloc_device(MARKOV_RANK * 2)?,
            logits: ctx.alloc_device(VOCAB * 4)?,
            valid_from: 0,
            pos: 0,
        })
    }

    pub(super) fn vram_bytes(&self) -> usize {
        self.taps.len()
            + self.tap_column.len()
            + self.rings.iter().map(DeviceBuf::len).sum::<usize>()
            + self.prefix.len()
            + self.markov.len()
            + self.logits.len()
    }

    pub(super) fn reset(&mut self) {
        self.valid_from = 0;
        self.pos = 0;
    }

    pub(super) fn rewind(&mut self, pos: usize, prompt_len: usize) -> bool {
        if pos == 0 {
            self.reset();
            return true;
        }
        // A long uncached suffix replaces the full attention window.
        if prompt_len - pos >= SWA {
            self.valid_from = pos;
            self.pos = pos;
            true
        } else if pos <= self.pos && prompt_len.saturating_sub(SWA) >= self.valid_from {
            self.pos = pos;
            true
        } else {
            false
        }
    }

    pub(super) fn capture(
        &self,
        stream: &Stream,
        ops: &Ernie55Ops,
        glm: &GlmOpsKernels,
        residual: &DeviceBuf,
        first: usize,
        rows: usize,
        slot: usize,
    ) -> Result<()> {
        ops.stream_mean_bf16(
            stream,
            Bf16::new(residual)?.slice(first * HC_STREAMS * D, rows * HC_STREAMS * D)?,
            Bf16::new(&self.tap_column)?,
            rows as u32,
            D as u32,
        )?;
        glm.copy_bf16_strided(
            stream,
            self.tap_column.ptr(),
            D,
            self.taps.at(slot * D * 2),
            DRAFT_LAYERS * D,
            rows,
            D,
        )?;
        Ok(())
    }
}

pub(super) struct Proposal {
    pub(super) tokens: Vec<i32>,
    /// Row zero processes the committed anchor. Row i+1 processes draft i.
    pub(super) cumulative: Vec<f32>,
    pub(super) used_lookup: bool,
}

impl Ernie55Engine {
    pub(super) fn ingest_draft(&mut self, pos: usize, rows: usize) -> Result<()> {
        let Some(draft) = &mut self.dspark else {
            return Ok(());
        };
        let w = self.weights.dspark.as_ref().unwrap();
        // Ingest may use the 128-row tap buffer even when the attention microtile is smaller.
        for first in (0..rows).step_by(self.chunk_rows) {
            let n = self.chunk_rows.min(rows - first);
            let start = pos + first;
            let end = start + n;
            let positions: Vec<i32> = (start as i32..end as i32).collect();
            upload(&self.stream, &self.scratch.pos, &positions)?;
            let block = Block {
                stream: &self.stream,
                ops: &self.ops,
                dosa: self.dosa.as_ref(),
                glm: &self.glm,
                linear: &self.linear,
                add: &self.add,
                nv: &self.nv,
                cfg: &self.cfg,
                state: &self.state,
                expert_inters: &self.expert_inters,
                s: &self.scratch,
                rows: n,
                end,
                offset: 0,
            };
            let s = &self.scratch;
            block.dense_at(
                (&draft.taps, first * DRAFT_LAYERS * D, DRAFT_LAYERS * D),
                &w.feature,
                (&s.x, 0, D),
            )?;
            block.norm(&s.x, D, &w.feature_norm, &s.x, D)?;
            for (layer, ring) in w.layers.iter().zip(&draft.rings) {
                let a = &layer.attn.common;
                block.dense(&s.x, &a.kva, &s.kv)?;
                block.norm(&s.kv, KV_RANK, &a.kvan, &s.kv_norm, KV_RANK)?;
                self.ops.hca_qnorm_rope_kv_insert(
                    &self.stream,
                    None,
                    Bf16::new(&s.kv_norm)?,
                    I32::new(&s.pos)?,
                    F32::new(&self.state.mla_rope)?,
                    Bf16::new(ring)?,
                    n as u32,
                    SWA_RING as u32,
                    self.cfg.eps,
                )?;
            }
        }
        if draft.pos != pos {
            draft.valid_from = pos;
        }
        draft.pos = pos + rows;
        draft.valid_from = draft.valid_from.max(draft.pos.saturating_sub(SWA_RING));
        Ok(())
    }

    pub(super) fn propose_block(
        &mut self,
        anchor: i32,
        want: usize,
        req: &GenerateRequest,
    ) -> Result<Proposal> {
        let pos = self.state.pos;
        if self.use_ngram_lookup && want >= 2 {
            if let Some(lp) = self
                .ngram_index
                .propose(anchor, want)
                .filter(|p| p.is_standalone_accepted())
            {
                let take = lp.tokens.len().min(want);
                let tokens = lp.tokens[..take].to_vec();
                return Ok(Proposal {
                    cumulative: vec![1.0; tokens.len() + 1],
                    tokens,
                    used_lookup: true,
                });
            }
        }
        let draft = self.dspark.as_mut().unwrap();
        let w = self.weights.dspark.as_ref().unwrap();
        let rows = w.cfg.block_size;
        if pos != draft.pos || pos.saturating_sub(SWA) < draft.valid_from {
            return Err("ERNIE-5.5 DSpark context window is incomplete".into());
        }
        draft.valid_from = draft.valid_from.max((pos + rows).saturating_sub(SWA_RING));
        let positions: Vec<i32> = (pos as i32..(pos + rows) as i32).collect();
        let mut query = vec![w.cfg.noise_id; rows];
        query[0] = anchor;
        let s = &self.scratch;
        upload(&self.stream, &s.pos, &positions)?;
        upload(&self.stream, &draft.prefix, &[pos as i32])?;
        s.embed(&self.stream, &self.glm, &self.weights.embed, &query, 0)?;
        let mut block = Block {
            stream: &self.stream,
            ops: &self.ops,
            dosa: self.dosa.as_ref(),
            glm: &self.glm,
            linear: &self.linear,
            add: &self.add,
            nv: &self.nv,
            cfg: &self.cfg,
            state: &self.state,
            expert_inters: &self.expert_inters,
            s,
            rows,
            end: pos + rows,
            offset: 0,
        };
        for (i, (layer, ring)) in w.layers.iter().zip(&draft.rings).enumerate() {
            block.pre(&layer.attn_mix, 0)?;
            // The query block starts after committed context and cannot wrap into the live window.
            block.dspark_attention(&layer.attn, ring, &draft.prefix)?;
            block.post(0)?;
            block.pre(&layer.ffn_mix, 1)?;
            block.moe(
                &layer.moe,
                FIRST_DRAFT_PACK_LAYER + i,
                &mut self.pool,
                &mut self.route_io,
                Some(DecodeRouting {
                    opts: ForwardOpts {
                        spec_prefetch_p: req.fwd_opts.spec_prefetch_p,
                        ..ForwardOpts::default()
                    },
                    cumulative_confidence: None,
                    next_layer: (i + 1 < DRAFT_LAYERS).then_some(FIRST_DRAFT_PACK_LAYER + i + 1),
                }),
                None,
                false,
                None,
                None,
                None,
            )?;
        }
        s.contract(
            &self.stream,
            &self.ops,
            &self.cfg,
            &w.head_mix,
            0,
            rows,
            None,
        )?;
        block.norm(&s.x, D, &w.head_mix.norm, &s.y, D)?;
        let dense = &self.weights.dense;
        dense.head.project(
            &self.stream,
            &self.linear,
            s.y.ptr(),
            s.logits.ptr(),
            rows,
            D,
        )?;
        let h = download::<u16>(&self.stream, &s.x, want * D)?;
        let dot = |x: &[u16], weights: &[f32]| -> f32 {
            x.iter()
                .zip(weights)
                .map(|(&x, &w)| f32::from_bits(u32::from(x) << 16) * w)
                .sum()
        };
        let mut tokens = Vec::with_capacity(want);
        let mut cumulative = vec![1.0];
        let mut confs = Vec::with_capacity(want);
        let mut prev = anchor as usize;
        for i in 0..want {
            let markov = &w.markov_w1[prev * MARKOV_RANK..][..MARKOV_RANK];
            let score = dot(&h[i * D..][..D], &w.confidence[..D]) + dot(markov, &w.confidence[D..]);
            let confidence = 1.0 / (1.0 + (-score).exp());
            if i > 0 && f64::from(confidence) < req.conf_threshold {
                break;
            }
            upload(&self.stream, &draft.markov, markov)?;
            w.markov_w2.project(
                &self.stream,
                &self.linear,
                draft.markov.ptr(),
                draft.logits.ptr(),
                1,
                MARKOV_RANK,
            )?;
            self.glm.add_f32_inplace(
                &self.stream,
                draft.logits.ptr(),
                s.logits.at(i * VOCAB * 4),
                VOCAB,
            )?;
            self.ops.multimax_f32(
                &self.stream,
                F32::new(&draft.logits)?,
                F32::new(&dense.ranges)?,
                F32::new(&dense.ts)?,
                1,
                VOCAB as u32,
            )?;
            self.glm.argmax_f32(
                &self.stream,
                draft.logits.ptr(),
                s.greedy_id.ptr(),
                s.greedy_value.ptr(),
                1,
                VOCAB,
            )?;
            let token = download::<i32>(&self.stream, &s.greedy_id, 1)?[0];
            tokens.push(token);
            confs.push(confidence);
            cumulative.push(cumulative[i] * confidence);
            prev = token as usize;
        }
        if std::env::var_os("M3TIS_ERNIE55_TRACE_DRAFT").is_some() {
            eprintln!(
                "[ernie55] DSpark pos={pos} anchor={anchor} draft={tokens:?} confidence={confs:?}"
            );
        }
        Ok(Proposal {
            tokens,
            cumulative,
            used_lookup: false,
        })
    }
}

/// Both DSpark argmax and n-gram copy propose deterministically, so q is a point
/// mass. Accept with p(d), then sample the target distribution with d removed.
pub(super) fn verify_sample(
    logits: &[f32],
    draft: i32,
    temperature: f32,
    top_p: f32,
    rng: &mut u64,
) -> (bool, i32) {
    let (candidates, _) = top_p_candidates(logits, temperature, top_p);
    let rejected_mass: f64 = candidates
        .iter()
        .filter(|&&(id, _)| id != draft as usize)
        .map(|&(_, w)| f64::from(w))
        .sum();
    let draft_mass = candidates
        .iter()
        .find(|&&(id, _)| id == draft as usize)
        .map_or(0.0, |&(_, w)| f64::from(w));
    let uniform = |rng: &mut u64| (xorshift64(rng) >> 11) as f64 / (1u64 << 53) as f64;
    let mass = draft_mass + rejected_mass;
    if mass == 0.0 {
        return (draft == 0, 0);
    }
    if uniform(rng) * mass < draft_mass {
        return (true, draft);
    }
    let mut u = uniform(rng) * rejected_mass;
    let mut last = 0;
    for &(id, weight) in candidates.iter().filter(|&&(id, _)| id != draft as usize) {
        last = id as i32;
        u -= f64::from(weight);
        if u <= 0.0 {
            return (false, id as i32);
        }
    }
    (false, last)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ernie55_point_mass_draft_preserves_target_top_p() {
        let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()];
        for proposed in [0, 1, 2] {
            let mut rng = 42;
            let mut counts = [0usize; 3];
            for _ in 0..40_000 {
                let (accepted, token) = verify_sample(&logits, proposed, 1.0, 0.73, &mut rng);
                assert_eq!(accepted, token == proposed);
                counts[token as usize] += 1;
            }
            assert_eq!(counts[2], 0);
            assert!(
                (counts[0] as f32 / 40_000.0 - 0.625).abs() < 0.01,
                "{counts:?}"
            );
        }
    }
}
