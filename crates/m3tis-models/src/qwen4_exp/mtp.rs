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

/// Whether the environment requests the built-in Qwen4 MTP head.
pub fn mtp_enabled() -> bool {
    std::env::var("M3TIS_QWEN4_MTP").is_ok_and(|v| v == "1")
}
pub(super) fn mean_tap() -> bool {
    std::env::var("M3TIS_QWEN4_MTP_TAP").is_ok_and(|v| v == "mean")
}
pub(super) fn position_shift() -> usize {
    std::env::var("M3TIS_QWEN4_MTP_POS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

pub(super) struct MtpHead {
    pub(super) norm_hidden: DeviceBuf,
    /// The embedding norm repeated per stream, so `q4_norm` can take one row per group.
    pub(super) norm_embed: DeviceBuf,
    pub(super) fc_hidden: Exl3Weight,
    pub(super) fc_embedding: Exl3Weight,
    pub(super) layer: Layer,
    pub(super) final_site: HcSite,
    pub(super) experts: Vec<[Exl3Weight; 3]>,
    tables: Vec<DeviceBuf>,
    scales: Vec<DeviceBuf>,
    state: Option<MixerState>,
    /// Pre-allocated small-batch staging (`r <= MAX_VERIFY_GRAPH_ROWS`) so chained MTP drafts
    /// perform zero `cuMemAlloc`/`cuMemFree` device syncs in the hot decode loop.
    draft_host_emb: Option<PinnedHostBuf>,
    draft_upload_done: Option<m3tis_cuda::Event>,
    draft_dev_emb: Option<DeviceBuf>,
    draft_x: Option<[DeviceBuf; 2]>,
    draft_ping: usize,
}

impl MtpHead {
    pub(super) fn from_cached(
        norm_hidden: DeviceBuf,
        norm_embed: DeviceBuf,
        fc_hidden: Exl3Weight,
        fc_embedding: Exl3Weight,
        layer: Layer,
        final_site: HcSite,
        experts: Vec<[Exl3Weight; 3]>,
    ) -> Self {
        Self {
            norm_hidden,
            norm_embed,
            fc_hidden,
            fc_embedding,
            layer,
            final_site,
            experts,
            tables: Vec::new(),
            scales: Vec::new(),
            state: None,
            draft_host_emb: None,
            draft_upload_done: None,
            draft_dev_emb: None,
            draft_x: None,
            draft_ping: 0,
        }
    }

    pub(super) fn load(l: &mut Loader) -> Result<Self> {
        let dims = l.dims;
        let norm_hidden = l.floats("mtp.pre_fc_norm_hidden.weight", dims.hd)?;
        let embed = l.floats("mtp.pre_fc_norm_embedding.weight", dims.d)?;
        let norm_embed = l.ctx.alloc_device(dims.hd * 4)?;
        for s in 0..4 {
            l.s.dtod_async(norm_embed.at(s * dims.d * 4), embed.ptr(), dims.d * 4)?;
        }
        l.s.synchronize()?;
        let mut experts = Vec::with_capacity(dims.num_experts);
        for e in 0..dims.num_experts {
            let base = format!("mtp.layers.0.mlp.experts.{e}");
            experts.push([
                l.dense(&format!("{base}.gate_proj"), dims.shared_inter, dims.d)?,
                l.dense(&format!("{base}.up_proj"), dims.shared_inter, dims.d)?,
                l.dense(&format!("{base}.down_proj"), dims.d, dims.shared_inter)?,
            ]);
        }
        Ok(Self {
            norm_hidden,
            norm_embed,
            fc_hidden: l.dense("mtp.fc_hidden", dims.d, dims.d)?,
            fc_embedding: l.dense("mtp.fc_embedding", dims.d, dims.d)?,
            layer: l.block_weights("mtp.layers.0", true)?,
            final_site: l.site("mtp.hyper_connection_mixer", false)?,
            experts,
            tables: Vec::new(),
            scales: Vec::new(),
            state: None,
            draft_host_emb: None,
            draft_upload_done: None,
            draft_dev_emb: None,
            draft_x: None,
            draft_ping: 0,
        })
    }

    /// Pointer, width and packed scale tables for the grouped kernels (all experts resident,
    /// slot = expert id), and the attention state.
    pub(super) fn finish(&mut self, d: &Device, max_ctx: usize, cfg: TieredKvConfig, paged_layer: Option<u16>) -> Result<()> {
        let dims = d.dims;
        for j in 0..3 {
            let ptrs: Vec<u64> = self.experts.iter().map(|e| e[j].trellis.ptr()).collect();
            self.tables.push(d.upload(&ptrs)?);
        }
        for j in 0..3 {
            let k2: Vec<i32> = self.experts.iter().map(|e| e[j].k2).collect();
            if k2.iter().any(|&k| k % 2 == 1 && !matches!(k, 5 | 7)) {
                return Err("MTP expert width has no grouped EXL3 kernel".into());
            }
            self.tables.push(d.upload(&k2)?);
        }
        // suh_g, suh_u, svh_g, svh_u, suh_d, svh_d
        for (j, suh) in [(0, true), (1, true), (0, false), (1, false), (2, true), (2, false)] {
            let len = |w: &Exl3Weight| if suh { w.suh.len() } else { w.svh.len() };
            let size = len(&self.experts[0][j]);
            let packed = d.ctx.alloc_device(dims.num_experts * size)?;
            for (e, w) in self.experts.iter().enumerate() {
                let src = if suh { &w[j].suh } else { &w[j].svh };
                d.s.dtod_async(packed.at(e * size), src.ptr(), size)?;
            }
            self.scales.push(packed);
        }
        // Optional native MTP head retains its single trained QSA layer even when trunk layers use --ark-gdn.
        self.state = Some(Qwen4ExpModel::attn_state_with_paging(d, max_ctx, cfg, paged_layer)?);
        let max_r = MAX_VERIFY_GRAPH_ROWS;
        self.draft_upload_done = Some(d.ctx.event()?);
        self.draft_host_emb = Some(d.ctx.alloc_pinned(max_r * dims.d * 4)?);
        self.draft_dev_emb = Some(d.ctx.alloc_device(max_r * dims.d * 4)?);
        self.draft_x = Some([
            d.ctx.alloc_device(max_r * dims.hd * 4)?,
            d.ctx.alloc_device(max_r * dims.hd * 4)?,
        ]);
        self.draft_ping = 0;
        d.s.synchronize()?;
        Ok(())
    }

    fn tile_rows(&self, pos: usize, rows: usize) -> usize {
        match &self.state {
            Some(MixerState::Attn { kv, .. }) => kv.next_eviction_boundary(pos)
                .map_or(rows, |end| rows.min(end - pos)),
            _ => rows,
        }
    }

    pub(super) fn reset_kv(&mut self, d: &Device) -> Result<()> {
        if let Some(paging) = self.state.as_mut().and_then(MixerState::paging_mut) {
            paging.tail_start = None;
        }
        if let Some(MixerState::Attn { kv, .. }) = &mut self.state { kv.reset(); }
        self.zero_shifted_prefix(d)
    }

    /// Zero any skipped leading KV / raw-index rows `[0..position_shift())` when `M3TIS_QWEN4_MTP_POS > 0`
    /// so shifted-position drafting and prefix snapshots never depend on uninitialized device memory.
    pub(super) fn zero_shifted_prefix(&mut self, d: &Device) -> Result<()> {
        let stream = &d.s;
        let shift = position_shift().min(self.capacity());
        if shift == 0 {
            return Ok(());
        }
        let Some(state) = &mut self.state else { return Ok(()) };
        let MixerState::Attn { kv, index, .. } = state else { return Ok(()) };
        let kv_words = shift.min(kv.hot_cap) * 2 * 256 * 2 / 4;
        stream.memset_d32_async(kv.hot_k.ptr(), 0, kv_words)?;
        stream.memset_d32_async(kv.hot_v.ptr(), 0, kv_words)?;
        if let Some(planes) = index {
            stream.memset_d32_async(planes.raw.ptr(), 0, shift * 128 * 2 / 4)?;
            if shift >= 4 {
                stream.memset_d32_async(planes.pooled.ptr(), 0, (shift / 4) * 128 * 2 / 4)?;
            }
        }
        let session = d.active_kv_session();
        // The entire ring contains zeroes, even when the shift wraps it.
        // Bound each archived range to the number of rows in the ring.
        let chunk = if kv.is_paged() { kv.cfg.flush_block } else { shift };
        for pos in (0..shift).step_by(chunk) {
            state.commit_trunk_kv(d, session, pos, chunk.min(shift - pos))?;
        }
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
            Some(MixerState::Attn { kv, .. }) => kv.max_ctx,
            _ => 0,
        }
    }

    fn view(&self, dims: Qwen4Dims) -> Exl3ExpertsView {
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
            experts: dims.num_experts,
            dims: dims.d,
            inter: dims.shared_inter,
            inters: None,
            swiglu_limit: 0.0,
            up_limit: 0.0,
            act_mode: 1,
            codebook: Codebook::Mul1,
        }
    }
}

impl Qwen4ExpModel {
    /// Cache positions the MTP block can still write at and after `pos`.
    pub(super) fn mtp_room(&self, pos: usize) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.capacity().saturating_sub(pos.saturating_add(position_shift())))
    }

    /// MTP rows at positions `pos..pos + r`: `stack` holds r pre-mixer stream stacks
    /// (`[r, HD]` f32, from the trunk or a previous MTP row) and `tokens` the r tokens that
    /// follow them. Returns the MTP output stacks (the next chained draft's input) and, with
    /// `draft`, the last row's greedy draft.
    pub(super) fn mtp_forward(&mut self, stack: CuDevicePtr, tokens: &[i32], pos: usize, draft: bool, commit_kv: bool)
        -> Result<(DeviceBuf, Option<i32>)> {
        self.mtp_forward_multimodal(stack, tokens, pos, 0, &[], None, draft, commit_kv)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn mtp_forward_multimodal(
        &mut self,
        stack: CuDevicePtr,
        tokens: &[i32],
        pos: usize,
        embed_pos0: usize,
        vision_spans: &[crate::vision::VisionEmbedSpan<'_>],
        mrope_pos: Option<&[i32]>,
        draft: bool,
        commit_kv: bool,
    ) -> Result<(DeviceBuf, Option<i32>)> {
        let r = tokens.len();
        if r > self.mtp_room(pos) { return Err("MTP rows exceed the MTP cache".into()); }
        let at = pos + position_shift();
        let first = self.mtp.as_ref().ok_or("MTP head not loaded")?.tile_rows(at, r);
        if commit_kv && first < r {
            let row_bytes = self.dev.dims.hd * 4;
            let (a, _) = self.mtp_forward_multimodal(stack, &tokens[..first], pos, embed_pos0,
                vision_spans, mrope_pos.map(|mp| &mp[..first * 3]), false, true)?;
            let (b, token) = self.mtp_forward_multimodal(stack + (first * row_bytes) as u64,
                &tokens[first..], pos + first, embed_pos0 + first, vision_spans,
                mrope_pos.map(|mp| &mp[first * 3..]), draft, true)?;
            let joined = self.dev.ctx.alloc_device(r * row_bytes)?;
            self.dev.s.dtod_async(joined.ptr(), a.ptr(), a.len())?;
            self.dev.s.dtod_async(joined.at(a.len()), b.ptr(), b.len())?;
            return Ok((joined, token));
        }
        let emb = self.embedding_with_vision(tokens, embed_pos0, vision_spans)?;
        let d_mrope = match mrope_pos {
            Some(mp) => Some(self.dev.upload(mp)?),
            None => None,
        };
        let d = &self.dev;
        let dims = d.dims;
        let mtp = self.mtp.as_mut().ok_or("MTP head not loaded (M3TIS_QWEN4_MTP=1)")?;
        // M3TIS_QWEN4_MTP_POS shifts every row's cache position.
        let normed = d.temp(r * dims.hd * 4)?;
        d.op.norm(&d.s, stack, mtp.norm_hidden.ptr(), normed.ptr(), dims.d, r * 4)?;
        let h = d.exl(normed.ptr(), InputDType::F32, &mtp.fc_hidden, 4 * r, InputDType::F32)?;
        let en = d.temp(r * dims.d * 4)?;
        d.op.norm(&d.s, emb.ptr(), mtp.norm_embed.ptr(), en.ptr(), dims.d, r)?;
        let e = d.exl(en.ptr(), InputDType::F32, &mtp.fc_embedding, r, InputDType::F32)?;
        let x = d.ctx.alloc_device(r * dims.hd * 4)?;
        d.op.mtp_combine(&d.s, h.ptr(), e.ptr(), x.ptr(), dims.d, r, mean_tap())?;
        let view = mtp.view(dims);
        let state = mtp.state.as_mut().expect("MTP state");
        let (y, post) = {
            let _mr = MropeGuard::set(&d.mrope_pos, d_mrope.as_ref().map_or(0, DeviceBuf::ptr));
            d.mlp_input(&x, &mtp.layer, state, pos + position_shift(), r)?
        };
        let picks = d.temp(r * dims.top_k * 4)?;
        let weights = d.temp(r * dims.top_k * 4)?;
        d.route(&y, &mtp.layer.moe, None, &picks, &weights, r, None)?;
        let routed = d.temp(r * dims.d * 4)?;
        d.experts.run_moe_ext(&d.s, &view, &d.es, y.ptr(), dims.d, InputDType::F32, picks.ptr(),
            weights.ptr(), routed.ptr(), r, dims.top_k, true, (dims.top_k * r).min(dims.num_experts), false)?;
        let (shared, gate) = d.shared(&y, &mtp.layer.moe, r)?;
        d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), r, dims.d)?;
        d.op.apply(&d.s, x.ptr(), post.ptr(), routed.ptr(), dims.d, r * dims.hd)?;
        if commit_kv { state.commit_trunk_kv(d, d.active_kv_session(), at, r)?; }
        if !draft {
            return Ok((x, None));
        }
        let last = d.temp(dims.hd * 4)?;
        d.s.dtod_async(last.ptr(), x.at((r - 1) * dims.hd * 4), dims.hd * 4)?;
        let (mixed, _) = d.mix(&last, &mtp.final_site, 1)?;
        let token = self.greedy_row(&mixed, 0)?;
        Ok((x, Some(token)))
    }
    /// Same as `mtp_forward`, but returns `(output_stacks, Some((greedy_id, p_max)))` using a single
    /// 8-byte GPU->host copy when `draft` is true.
    pub(super) fn mtp_forward_with_prob(
        &mut self,
        stack: CuDevicePtr,
        tokens: &[i32],
        pos: usize,
        draft: bool,
        commit_kv: bool,
    ) -> Result<(DeviceBuf, Option<(i32, f32)>)> {
        let r = tokens.len();
        if r > self.mtp_room(pos) { return Err("MTP rows exceed the MTP cache".into()); }
        let at = pos + position_shift();
        let first = self.mtp.as_ref().ok_or("MTP head not loaded")?.tile_rows(at, r);
        if commit_kv && first < r {
            let row_bytes = self.dev.dims.hd * 4;
            let (a, _) = self.mtp_forward(stack, &tokens[..first], pos, false, true)?;
            let (b, pair) = self.mtp_forward_with_prob(
                stack + (first * row_bytes) as u64,
                &tokens[first..],
                pos + first,
                draft,
                true,
            )?;
            let joined = self.dev.ctx.alloc_device(r * row_bytes)?;
            self.dev.s.dtod_async(joined.ptr(), a.ptr(), a.len())?;
            self.dev.s.dtod_async(joined.at(a.len()), b.ptr(), b.len())?;
            return Ok((joined, pair));
        }
        let emb = self.embedding_with_vision(tokens, 0, &[])?;
        let d = &self.dev;
        let dims = d.dims;
        let mtp = self.mtp.as_mut().ok_or("MTP head not loaded (M3TIS_QWEN4_MTP=1)")?;
        let normed = d.temp(r * dims.hd * 4)?;
        d.op.norm(&d.s, stack, mtp.norm_hidden.ptr(), normed.ptr(), dims.d, r * 4)?;
        let h = d.exl(normed.ptr(), InputDType::F32, &mtp.fc_hidden, 4 * r, InputDType::F32)?;
        let en = d.temp(r * dims.d * 4)?;
        d.op.norm(&d.s, emb.ptr(), mtp.norm_embed.ptr(), en.ptr(), dims.d, r)?;
        let e = d.exl(en.ptr(), InputDType::F32, &mtp.fc_embedding, r, InputDType::F32)?;
        let x = d.ctx.alloc_device(r * dims.hd * 4)?;
        d.op.mtp_combine(&d.s, h.ptr(), e.ptr(), x.ptr(), dims.d, r, mean_tap())?;
        let view = mtp.view(dims);
        let state = mtp.state.as_mut().expect("MTP state");
        let (y, post) = d.mlp_input(&x, &mtp.layer, state, pos + position_shift(), r)?;
        let picks = d.temp(r * dims.top_k * 4)?;
        let weights = d.temp(r * dims.top_k * 4)?;
        d.route(&y, &mtp.layer.moe, None, &picks, &weights, r, None)?;
        let routed = d.temp(r * dims.d * 4)?;
        d.experts.run_moe_ext(&d.s, &view, &d.es, y.ptr(), dims.d, InputDType::F32, picks.ptr(),
            weights.ptr(), routed.ptr(), r, dims.top_k, true, (dims.top_k * r).min(dims.num_experts), false)?;
        let (shared, gate) = d.shared(&y, &mtp.layer.moe, r)?;
        d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), r, dims.d)?;
        d.op.apply(&d.s, x.ptr(), post.ptr(), routed.ptr(), dims.d, r * dims.hd)?;
        if commit_kv { state.commit_trunk_kv(d, d.active_kv_session(), at, r)?; }
        if !draft {
            return Ok((x, None));
        }
        let last = d.temp(dims.hd * 4)?;
        d.s.dtod_async(last.ptr(), x.at((r - 1) * dims.hd * 4), dims.hd * 4)?;
        let (mixed, _) = d.mix(&last, &mtp.final_site, 1)?;
        let scores = self.device_logits_row(&mixed, 0)?;
        let pair = self.greedy_with_prob(&scores)?;
        Ok((x, Some(pair)))
    }
    /// Zero-alloc fast path for `r <= MAX_VERIFY_GRAPH_ROWS`: writes MTP output stacks into one
    /// of the two ping-pong buffers owned by `MtpHead`, returning its device pointer and optional
    /// greedy draft token (or full FP32 logits when `want_logits` is true for stochastic drafting).
    pub(super) fn mtp_forward_fast(
        &mut self,
        stack: CuDevicePtr,
        tokens: &[i32],
        pos: usize,
        draft_greedy: bool,
        want_logits: bool,
        commit_kv: bool,
    ) -> Result<(CuDevicePtr, Option<i32>, Option<Vec<f32>>)> {
        let (ptr, tok, logits, _) = self.mtp_forward_fast_impl(
            stack,
            tokens,
            pos,
            draft_greedy,
            want_logits,
            false,
            None,
            commit_kv,
        )?;
        Ok((ptr, tok, logits))
    }

    /// Zero-alloc greedy MTP draft step returning `(output_stack_ptr, token_id, p_max)` via a
    /// single 8-byte GPU->host copy (`{int32 id, float p_max}`).
    pub(super) fn mtp_forward_fast_greedy_prob(
        &mut self,
        stack: CuDevicePtr,
        tokens: &[i32],
        pos: usize,
        commit_kv: bool,
    ) -> Result<(CuDevicePtr, i32, f32)> {
        let (ptr, tok, _, p_max) = self.mtp_forward_fast_impl(
            stack,
            tokens,
            pos,
            true,
            false,
            true,
            None,
            commit_kv,
        )?;
        Ok((ptr, tok.expect("MTP greedy draft"), p_max))
    }

    pub(super) fn mtp_forward_fast_dice(
        &mut self,
        stack: CuDevicePtr,
        tokens: &[i32],
        pos: usize,
        draw_pos: u64,
        dcfg: crate::dice::DiceConfig,
        want_pmax: bool,
        commit_kv: bool,
    ) -> Result<(CuDevicePtr, i32, f32)> {
        let (ptr, tok, _, p_max) = self.mtp_forward_fast_impl(
            stack,
            tokens,
            pos,
            false,
            false,
            want_pmax,
            Some((draw_pos, dcfg)),
            commit_kv,
        )?;
        Ok((ptr, tok.expect("MTP DICE draft"), p_max))
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_forward_fast_impl(
        &mut self,
        stack: CuDevicePtr,
        tokens: &[i32],
        pos: usize,
        draft_greedy: bool,
        want_logits: bool,
        want_pmax: bool,
        dice_draft: Option<(u64, crate::dice::DiceConfig)>,
        commit_kv: bool,
    ) -> Result<(CuDevicePtr, Option<i32>, Option<Vec<f32>>, f32)> {
        let r = tokens.len();
        if r == 0 || r > MAX_VERIFY_GRAPH_ROWS {
            return Err(format!("mtp_forward_fast expects 1..={MAX_VERIFY_GRAPH_ROWS} rows, got {r}").into());
        }
        if r > self.mtp_room(pos) { return Err("MTP rows exceed the MTP cache".into()); }
        let at = pos + position_shift();
        let first = self.mtp.as_ref().ok_or("MTP head not loaded")?.tile_rows(at, r);
        if commit_kv && first < r {
            let row_bytes = self.dev.dims.hd * 4;
            let (before, _) = self.mtp_forward(stack, &tokens[..first], pos, false, true)?;
            let (after, token, logits, p_max) = self.mtp_forward_fast_impl(
                stack + (first * row_bytes) as u64,
                &tokens[first..],
                pos + first,
                draft_greedy,
                want_logits,
                want_pmax,
                dice_draft,
                true,
            )?;
            let mtp = self.mtp.as_mut().unwrap();
            let joined = mtp.draft_x.as_ref().unwrap()[mtp.draft_ping & 1].ptr();
            mtp.draft_ping ^= 1;
            self.dev.s.dtod_async(joined, before.ptr(), before.len())?;
            self.dev.s.dtod_async(joined + before.len() as u64, after, (r - first) * row_bytes)?;
            return Ok((joined, token, logits, p_max));
        }
        let d = &self.dev;
        let dims = d.dims;
        let mtp = self.mtp.as_mut().ok_or("MTP head not loaded (M3TIS_QWEN4_MTP=1)")?;
        let host_emb = mtp.draft_host_emb.as_mut().expect("MTP draft staging");
        let dev_emb = mtp.draft_dev_emb.as_ref().expect("MTP draft dev emb");
        let upload_done = mtp.draft_upload_done.as_ref().expect("MTP draft upload event");
        upload_done.synchronize()?;
        self.embed.gather_f32(tokens, &mut host_emb.as_f32_mut()[..r * dims.d]);
        unsafe {
            d.s.htod_async(dev_emb.ptr(), host_emb.as_ptr(), r * dims.d * 4)?;
        }
        upload_done.record(&d.s)?;
        let ping = mtp.draft_ping & 1;
        mtp.draft_ping ^= 1;
        let x_buf = &mtp.draft_x.as_ref().expect("MTP draft ping-pong")[ping];
        let x_ptr = x_buf.ptr();
        let normed = d.temp(r * dims.hd * 4)?;
        d.op.norm(&d.s, stack, mtp.norm_hidden.ptr(), normed.ptr(), dims.d, r * 4)?;
        let h = d.exl(normed.ptr(), InputDType::F32, &mtp.fc_hidden, 4 * r, InputDType::F32)?;
        let en = d.temp(r * dims.d * 4)?;
        d.op.norm(&d.s, dev_emb.ptr(), mtp.norm_embed.ptr(), en.ptr(), dims.d, r)?;
        let e = d.exl(en.ptr(), InputDType::F32, &mtp.fc_embedding, r, InputDType::F32)?;
        d.op.mtp_combine(&d.s, h.ptr(), e.ptr(), x_ptr, dims.d, r, mean_tap())?;
        let view = mtp.view(dims);
        let state = mtp.state.as_mut().expect("MTP state");
        let (y, post) = d.mlp_input(x_buf, &mtp.layer, state, pos + position_shift(), r)?;
        let picks = d.temp(r * dims.top_k * 4)?;
        let weights = d.temp(r * dims.top_k * 4)?;
        d.route(&y, &mtp.layer.moe, None, &picks, &weights, r, None)?;
        let routed = d.temp(r * dims.d * 4)?;
        d.experts.run_moe_ext(&d.s, &view, &d.es, y.ptr(), dims.d, InputDType::F32, picks.ptr(),
            weights.ptr(), routed.ptr(), r, dims.top_k, true, (dims.top_k * r).min(dims.num_experts), false)?;
        let (shared, gate) = d.shared(&y, &mtp.layer.moe, r)?;
        d.q.shared_residual_add(&d.s, routed.ptr(), shared.ptr(), gate.ptr(), r, dims.d)?;
        d.op.apply(&d.s, x_ptr, post.ptr(), routed.ptr(), dims.d, r * dims.hd)?;
        if commit_kv { state.commit_trunk_kv(d, d.active_kv_session(), at, r)?; }
        if !draft_greedy && !want_logits && dice_draft.is_none() {
            return Ok((x_ptr, None, None, 1.0));
        }
        let last = d.temp(dims.hd * 4)?;
        d.s.dtod_async(last.ptr(), x_ptr + ((r - 1) * dims.hd * 4) as CuDevicePtr, dims.hd * 4)?;
        let (mixed, _) = d.mix(&last, &mtp.final_site, 1)?;
        let scores = self.device_logits_row(&mixed, 0)?;
        if let Some((draw_pos, dcfg)) = dice_draft {
            // argmax(alpha * d_x + T * g) == argmax(d_x + (T / alpha) * g)
            let eff_cfg = crate::dice::DiceConfig {
                temperature: crate::dice::dice_draft_eff_temp(dcfg),
                top_p: if dcfg.top_p > 0.0 && dcfg.top_p < 1.0 {
                    (dcfg.top_p + 0.03).min(1.0)
                } else {
                    dcfg.top_p
                },
                ..dcfg
            };
            let p_max = if want_pmax {
                self.greedy_with_prob(&scores)?.1
            } else {
                1.0
            };
            let token = self.dice_pick(&scores, draw_pos, eff_cfg)?;
            Ok((x_ptr, Some(token), None, p_max))
        } else if want_logits {
            let host = d.read::<f32>(&scores)?;
            Ok((x_ptr, None, Some(host), 1.0))
        } else if want_pmax {
            let (token, p_max) = self.greedy_with_prob(&scores)?;
            Ok((x_ptr, Some(token), None, p_max))
        } else {
            let token = self.greedy(&scores)?;
            Ok((x_ptr, Some(token), None, 1.0))
        }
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
    /// Single-pass fused argmax + top-1 softmax probability `p_max` in ONE 8-byte GPU->host copy.
    pub(super) fn greedy_with_prob(&self, scores: &DeviceBuf) -> Result<(i32, f32)> {
        let d = &self.dev;
        let values = d.temp(32 * 4)?;
        let indices = d.temp(32 * 4)?;
        let sums = d.temp(32 * 4)?;
        let winner = d.temp(8)?;
        d.q.argmax_prob_f32(
            &d.s,
            scores.ptr(),
            values.ptr(),
            indices.ptr(),
            sums.ptr(),
            winner.ptr(),
            1,
            VOCAB,
        )?;
        let pair = d.read::<u32>(&winner)?;
        let raw_id = pair[0] as i32;
        let p_max = f32::from_bits(pair[1]);
        let id = if (0..VOCAB as i32).contains(&raw_id) { raw_id } else { 0 };
        let p = if p_max.is_finite() { p_max.clamp(0.0, 1.0) } else { 0.0 };
        Ok((id, p))
    }
    /// Batched device argmax across `rows` contiguous `[rows, VOCAB]` logit vectors (one D2H sync).
    pub(super) fn greedy_batch(&self, scores: &DeviceBuf, rows: usize) -> Result<Vec<i32>> {
        let d = &self.dev;
        let values = d.temp(rows * 32 * 4)?;
        let indices = d.temp(rows * 32 * 4)?;
        let winners = d.temp(rows * 4)?;
        d.q.argmax_f32(&d.s, scores.ptr(), values.ptr(), indices.ptr(), winners.ptr(), rows, VOCAB)?;
        let mut ids = d.read::<i32>(&winners)?;
        for id in &mut ids {
            if !(0..VOCAB as i32).contains(id) {
                *id = 0;
            }
        }
        Ok(ids)
    }

    /// Single-row GPU DICE Gumbel-Max sample (4-byte D2H).
    pub(super) fn dice_pick(
        &self,
        scores: &DeviceBuf,
        draw_pos: u64,
        dcfg: crate::dice::DiceConfig,
    ) -> Result<i32> {
        Ok(self.dice_pick_batch(scores, 1, draw_pos, dcfg)?[0])
    }

    /// Batched GPU DICE Gumbel-Max sample across `rows` contiguous `[rows, VOCAB]` logit vectors.
    pub(super) fn dice_pick_batch(
        &self,
        scores: &DeviceBuf,
        rows: usize,
        pos_base: u64,
        dcfg: crate::dice::DiceConfig,
    ) -> Result<Vec<i32>> {
        let d = &self.dev;
        let winners = d.temp(rows * 4)?;
        d.dice.sample_f32(
            &d.s,
            scores.ptr(),
            winners.ptr(),
            0,
            0,
            rows,
            VOCAB,
            VOCAB,
            dcfg.seed,
            pos_base,
            dcfg.temperature,
            dcfg.top_p,
            0.0,
        )?;
        let mut ids = d.read::<i32>(&winners)?;
        for id in &mut ids {
            if !(0..VOCAB as i32).contains(id) {
                *id = 0;
            }
        }
        Ok(ids)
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
        self.model.dev.activate_kv_session(&self.state)?;
        let row_bytes = self.model.dev.dims.hd * 4;
        let stacks = self.model.dev.ctx.alloc_device((end - start) * row_bytes)?;
        let mut targets = vec![-1; n];
        self.visit_prefill_tiles(&tokens[..n], |engine, row0, tile, rows| {
            // Consume prompt rows once. Only the draft interval needs retained trunk stacks.
            let prompt_rows = start.saturating_sub(row0).min(rows);
            for offset in (0..prompt_rows).step_by(CHUNK) {
                let pos = row0 + offset;
                let count = (prompt_rows - offset).min(CHUNK);
                engine.model.mtp_forward(tile.at(offset * row_bytes),
                    &tokens[pos + 1..pos + 1 + count], pos, false, true)?;
            }
            let first = row0.max(start);
            let last = (row0 + rows).min(end);
            if first < last {
                engine.model.dev.s.dtod_async(stacks.at((first - start) * row_bytes),
                    tile.at((first - row0) * row_bytes), (last - first) * row_bytes)?;
            }
            let first_target = (start + 1).saturating_sub(row0);
            if first_target < rows {
                let (mixed, _) = engine.model.dev.mix(tile, &engine.model.final_site, rows)?;
                for row in first_target..rows {
                    targets[row0 + row] = engine.model.greedy_row(&mixed, row)?;
                }
            }
            Ok(())
        })?;
        let mut out = MtpAcceptance { positions: end - start, accepted: vec![0; depth] };
        for t in start..end {
            let (mut x, first) = self.model.mtp_forward(stacks.at((t - start) * row_bytes), &tokens[t + 1..t + 2], t, true, true)?;
            let mut draft = first.expect("MTP draft");
            for j in 0..depth {
                if draft != targets[t + 1 + j] {
                    break;
                }
                out.accepted[j] += 1;
                if j + 1 < depth {
                    let (next, chained) = self.model.mtp_forward(x.ptr(), &[draft], t + 1 + j, true, false)?;
                    x = next;
                    draft = chained.expect("MTP draft");
                }
            }
        }
        Ok(out)
    }
}
