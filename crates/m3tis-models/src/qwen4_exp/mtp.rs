//! Flash-Next MTP draft head: one QSA block over the trunk's pre-collapse stream stack plus
//! the next token's embedding, with its own 512 resident experts and a combine-less mixer.
//! It shares the trunk's embedding and lm head. `M3TIS_QWEN4_MTP=1` loads it (887 MB).
//!
//! The input combine follows exllamav3's `Qwen4ExpMTPInputLayer`, which says it is a guess:
//! `streams_i = fc_hidden(norm(stack)_i) + fc_embedding(norm(embed(token)))` per stream.
//! `M3TIS_QWEN4_MTP_TAP=mean` averages the normed streams first instead, and
//! `M3TIS_QWEN4_MTP_POS=1` places the draft one position later. Acceptance decides.
use super::*;
use m3tis_cuda::exl3::Exl3ExpertsView;

pub(super) fn enabled() -> bool {
    std::env::var("M3TIS_QWEN4_MTP").is_ok_and(|v| v == "1")
}
pub(super) fn mean_tap() -> bool {
    std::env::var("M3TIS_QWEN4_MTP_TAP").is_ok_and(|v| v == "mean")
}
pub(super) fn position_shift() -> usize {
    std::env::var("M3TIS_QWEN4_MTP_POS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

pub(super) struct MtpHead {
    norm_hidden: DeviceBuf,
    /// The embedding norm repeated per stream, so `q4_norm` can take one row per group.
    norm_embed: DeviceBuf,
    fc_hidden: Exl3Weight,
    fc_embedding: Exl3Weight,
    pub(super) layer: Layer,
    pub(super) final_site: HcSite,
    experts: Vec<[Exl3Weight; 3]>,
    tables: Vec<DeviceBuf>,
    scales: Vec<DeviceBuf>,
    state: Option<MixerState>,
}

impl MtpHead {
    pub(super) fn load(l: &mut Loader) -> Result<Self> {
        let norm_hidden = l.floats("mtp.pre_fc_norm_hidden.weight", HD)?;
        let embed = l.floats("mtp.pre_fc_norm_embedding.weight", D)?;
        let norm_embed = l.ctx.alloc_device(HD * 4)?;
        for s in 0..4 {
            l.s.dtod_async(norm_embed.at(s * D * 4), embed.ptr(), D * 4)?;
        }
        l.s.synchronize()?;
        let mut experts = Vec::with_capacity(512);
        for e in 0..512 {
            let base = format!("mtp.layers.0.mlp.experts.{e}");
            experts.push([
                l.dense(&format!("{base}.gate_proj"), 640, D)?,
                l.dense(&format!("{base}.up_proj"), 640, D)?,
                l.dense(&format!("{base}.down_proj"), D, 640)?,
            ]);
        }
        Ok(Self {
            norm_hidden,
            norm_embed,
            fc_hidden: l.dense("mtp.fc_hidden", D, D)?,
            fc_embedding: l.dense("mtp.fc_embedding", D, D)?,
            layer: l.block_weights("mtp.layers.0", true)?,
            final_site: l.site("mtp.hyper_connection_mixer", false)?,
            experts,
            tables: Vec::new(),
            scales: Vec::new(),
            state: None,
        })
    }

    /// Pointer, width and packed scale tables for the grouped kernels (all 512 resident,
    /// slot = expert id), and the attention state.
    pub(super) fn finish(&mut self, d: &Device, max_ctx: usize) -> Result<()> {
        for j in 0..3 {
            let ptrs: Vec<u64> = self.experts.iter().map(|e| e[j].trellis.ptr()).collect();
            self.tables.push(d.upload(&ptrs)?);
        }
        for j in 0..3 {
            let k2: Vec<i32> = self.experts.iter().map(|e| e[j].k2).collect();
            if k2.iter().any(|&k| k % 2 == 1 && k != 5) {
                return Err("MTP expert width has no grouped EXL3 kernel".into());
            }
            self.tables.push(d.upload(&k2)?);
        }
        // suh_g, suh_u, svh_g, svh_u, suh_d, svh_d
        for (j, suh) in [(0, true), (1, true), (0, false), (1, false), (2, true), (2, false)] {
            let len = |w: &Exl3Weight| if suh { w.suh.len() } else { w.svh.len() };
            let size = len(&self.experts[0][j]);
            let packed = d.ctx.alloc_device(512 * size)?;
            for (e, w) in self.experts.iter().enumerate() {
                let src = if suh { &w[j].suh } else { &w[j].svh };
                d.s.dtod_async(packed.at(e * size), src.ptr(), size)?;
            }
            self.scales.push(packed);
        }
        self.state = Some(Qwen4ExpModel::attn_state(d, max_ctx)?);
        d.s.synchronize()?;
        Ok(())
    }

    /// Pointer/width/scale tables allocated in `finish()` (excluding per-sequence KV state).
    pub(super) fn extra_weight_bytes(&self) -> usize {
        self.tables.iter().map(|b| b.len()).sum::<usize>()
            + self.scales.iter().map(|b| b.len()).sum::<usize>()
    }

    pub(super) fn state_ref(&self) -> Option<&MixerState> {
        self.state.as_ref()
    }

    pub(super) fn state_mut(&mut self) -> Option<&mut MixerState> {
        self.state.as_mut()
    }

    /// Positions the MTP block's KV cache and index planes hold (the trunk's `max_ctx`).
    fn capacity(&self) -> usize {
        match &self.state {
            Some(MixerState::Attn { kv, .. }) => kv.hot_cap,
            _ => 0,
        }
    }

    fn view(&self) -> Exl3ExpertsView {
        Exl3ExpertsView {
            gt_ptrs: self.tables[0].ptr(),
            ut_ptrs: self.tables[1].ptr(),
            dt_ptrs: self.tables[2].ptr(),
            k2_g: self.tables[3].ptr(),
            k2_u: self.tables[4].ptr(),
            k2_d: self.tables[5].ptr(),
            suh_g: self.scales[0].ptr(),
            suh_u: self.scales[1].ptr(),
            svh_g: self.scales[2].ptr(),
            svh_u: self.scales[3].ptr(),
            suh_d: self.scales[4].ptr(),
            svh_d: self.scales[5].ptr(),
            experts: 512,
            dims: D,
            inter: 640,
            swiglu_limit: 0.0,
            act_mode: 1,
            codebook: Codebook::Mul1,
        }
    }
}

impl Qwen4ExpModel {
    /// Cache positions the MTP block can still write at and after `pos`.
    pub(super) fn mtp_room(&self, pos: usize) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.capacity().saturating_sub(pos + position_shift()))
    }

    /// MTP rows at positions `pos..pos + r`: `stack` holds r pre-mixer stream stacks
    /// (`[r, HD]` f32, from the trunk or a previous MTP row) and `tokens` the r tokens that
    /// follow them. Returns the MTP output stacks (the next chained draft's input) and, with
    /// `draft`, the last row's greedy draft.
    pub(super) fn mtp_forward(&mut self, stack: CuDevicePtr, tokens: &[i32], pos: usize, draft: bool)
        -> Result<(DeviceBuf, Option<i32>)> {
        let r = tokens.len();
        let emb = self.embedding(tokens)?;
        let d = &self.dev;
        let mtp = self.mtp.as_mut().ok_or("MTP head not loaded (M3TIS_QWEN4_MTP=1)")?;
        // M3TIS_QWEN4_MTP_POS shifts every row's cache position.
        if pos + position_shift() + r > mtp.capacity() {
            return Err("MTP rows exceed the MTP cache".into());
        }
        let normed = d.temp(r * HD * 4)?;
        d.op.norm(&d.s, stack, mtp.norm_hidden.ptr(), normed.ptr(), D, r * 4)?;
        let h = d.exl(normed.ptr(), InputDType::F32, &mtp.fc_hidden, 4 * r, InputDType::F32)?;
        let en = d.temp(r * D * 4)?;
        d.op.norm(&d.s, emb.ptr(), mtp.norm_embed.ptr(), en.ptr(), D, r)?;
        let e = d.exl(en.ptr(), InputDType::F32, &mtp.fc_embedding, r, InputDType::F32)?;
        let x = d.ctx.alloc_device(r * HD * 4)?;
        d.op.mtp_combine(&d.s, h.ptr(), e.ptr(), x.ptr(), D, r, mean_tap())?;
        let view = mtp.view();
        let state = mtp.state.as_mut().expect("MTP state");
        let (y, post) = d.mlp_input(&x, &mtp.layer, state, pos + position_shift(), r)?;
        let picks = d.temp(r * 10 * 4)?;
        let weights = d.temp(r * 10 * 4)?;
        d.route(&y, &mtp.layer.moe, &picks, &weights, r, None)?;
        let routed = d.temp(r * D * 4)?;
        d.experts.run_moe_ext(&d.s, &view, &d.es, y.ptr(), D, InputDType::F32, picks.ptr(),
            weights.ptr(), routed.ptr(), r, 10, true, (10 * r).min(512), false)?;
        let (shared, gate) = d.shared(&y, &mtp.layer.moe, r)?;
        d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), r, D)?;
        d.op.apply(&d.s, x.ptr(), post.ptr(), routed.ptr(), D, r * HD)?;
        if !draft {
            return Ok((x, None));
        }
        let last = d.temp(HD * 4)?;
        d.s.dtod_async(last.ptr(), x.at((r - 1) * HD * 4), HD * 4)?;
        let (mixed, _) = d.mix(&last, &mtp.final_site, 1)?;
        let token = self.greedy_row(&mixed, 0)?;
        Ok((x, Some(token)))
    }
    /// Device argmax of one row's logits, the way greedy decode picks its token.
    pub(super) fn greedy_row(&self, mixed: &DeviceBuf, row: usize) -> Result<i32> {
        self.greedy(&*self.device_logits_row(mixed, row)?)
    }
    pub(super) fn greedy(&self, scores: &DeviceBuf) -> Result<i32> {
        let d = &self.dev;
        let values = d.temp(32 * 4)?;
        let indices = d.temp(32 * 4)?;
        let winner = d.temp(4)?;
        d.q.argmax_f32(&d.s, scores.ptr(), values.ptr(), indices.ptr(), winner.ptr(), 1, VOCAB)?;
        let id = d.read::<i32>(&winner)?[0];
        Ok(if (0..VOCAB as i32).contains(&id) { id } else { 0 })
    }
}

/// Greedy MTP acceptance counts. `accepted[j]` counts positions whose first `j + 1` chained
/// drafts all equal the trunk's greedy tokens.
#[derive(Debug, Clone, Default)]
pub struct MtpAcceptance {
    pub positions: usize,
    pub accepted: Vec<usize>,
}

impl Qwen4ExpEngine {
    /// Teacher-forced MTP acceptance over draft positions `start..end` of `tokens`, chaining
    /// up to `depth` drafts. The trunk runs once over `tokens[..end + depth]` for its stacks
    /// and greedy targets. The MTP block fills its cache from rows below `start`, then drafts
    /// one position at a time the way decode would: the first draft from the trunk stack at
    /// `t` and token `t + 1`, each later one from the previous MTP stack and draft.
    pub fn mtp_acceptance(&mut self, tokens: &[i32], start: usize, end: usize, depth: usize)
        -> Result<MtpAcceptance> {
        let n = end + depth;
        if start == 0 || start >= end || n > tokens.len() || depth == 0 || n + position_shift() > self.max_ctx() {
            return Err("invalid MTP acceptance range".into());
        }
        self.reset()?;
        let seq = &tokens[..n];
        let tiles = if seq.len() <= CHUNK {
            vec![self.model.forward(&mut self.state, seq)?]
        } else {
            self.model.prefill_streams(&mut self.state, seq)?
        };
        let stacks = self.model.dev.ctx.alloc_device(n * HD * 4)?;
        let mut targets = vec![-1; n];
        let mut row0 = 0;
        for x in &tiles {
            let rows = x.len() / (HD * 4);
            self.model.dev.s.dtod_async(stacks.at(row0 * HD * 4), x.ptr(), x.len())?;
            let (mixed, _) = self.model.dev.mix(x, &self.model.final_site, rows)?;
            for row in 0..rows {
                if row0 + row > start {
                    targets[row0 + row] = self.model.greedy_row(&mixed, row)?;
                }
            }
            row0 += rows;
        }
        drop(tiles);
        let mut p = 0;
        while p < start {
            let r = (start - p).min(CHUNK);
            self.model.mtp_forward(stacks.at(p * HD * 4), &tokens[p + 1..p + 1 + r], p, false)?;
            p += r;
        }
        let mut out = MtpAcceptance { positions: end - start, accepted: vec![0; depth] };
        for t in start..end {
            let (mut x, first) = self.model.mtp_forward(stacks.at(t * HD * 4), &tokens[t + 1..t + 2], t, true)?;
            let mut draft = first.expect("MTP draft");
            for j in 0..depth {
                if draft != targets[t + 1 + j] {
                    break;
                }
                out.accepted[j] += 1;
                if j + 1 < depth {
                    let (next, chained) = self.model.mtp_forward(x.ptr(), &[draft], t + 1 + j, true)?;
                    x = next;
                    draft = chained.expect("MTP draft");
                }
            }
        }
        Ok(out)
    }
}
