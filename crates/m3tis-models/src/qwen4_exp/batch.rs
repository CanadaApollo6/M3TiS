//! Shared-prefix `B=2..8` lockstep batched decode for `qwen4_exp` (Qwen3.8-Flash-Next).
//!
//! Architecture invariants:
//! - **0 MiB idle VRAM overhead**: ephemeral per-branch GDN/PLE/KV/QSA-index workspaces are
//!   allocated per wave with [`alloc_wave_with_oom_backoff`] (`8 -> 4 -> 2 -> 1 -> scalar`) and
//!   dropped immediately after synchronization when the batch finishes.
//! - **Read-only shared prefix**: `self.state` (`[0..prefix_len)`) is prefilled once (reusing
//!   Live > RAM > Disk `M3TISPFX` v2 prefix caching and 3D M-RoPE vision spans) and left
//!   untouched across waves so subsequent waves or follow-up requests keep an exact live prefix.
//! - **Single weight read across all active branches**: every dense EXL3 projection, INT8 HC
//!   site, router, grouped MoE expert union, shared expert, and `lm_head` runs once across all
//!   `b` active branches (`1 <= b <= 8`), multiplying aggregate throughput on bandwidth-bound decode.
//! - **Bit-exact dense and sparse QSA parity**: uses `m3tis_qwen4_flash_split_shared` +
//!   `m3tis_qwen4_flash_combine_shared` + batched QSA indexer updates (`q4_index_stage_batched` /
//!   `q4_index_pool_batched`), matching `B=1` `q4_flash_decode` across both dense (`<= 2051`)
//!   and sparse (`> 2051`) contexts.

use super::*;
use crate::engine::{
    aggregate_batch_metrics, alloc_wave_with_oom_backoff, branch_max_suffix_steps,
    pool_stats_delta, BatchEvent, BatchSeqResult, BatchSeqSpec, SharedPrefixBatchRequest,
    SharedPrefixBatchResult, WaveAllocOutcome,
};
use crate::glm53::SpecDecodeStats;
use m3tis_cache::PoolStats;

const MAX_WAVE_B: usize = 8;
const INDEX_ROW_BYTES: usize = 128 * 2;
const KV_ROW_BYTES: usize = 2 * 256 * 2;

fn is_stop_token(tok: i32, eos: i32) -> bool {
    tok == eos || tok == 248046
}

/// Scalar-equivalent output token allowance for a branch (`min(requested, max_ctx - full_prompt)`).
#[inline]
fn effective_branch_max_tokens(
    prefix_len: usize,
    suffix_len: usize,
    requested_max_tokens: usize,
    max_ctx: usize,
) -> usize {
    let full_len = prefix_len.saturating_add(suffix_len);
    requested_max_tokens.min(max_ctx.saturating_sub(full_len))
}

/// Conservative upper bound on the ephemeral GPU bytes a `wave_b`-branch workspace allocates,
/// including pre-allocated attention partials, index selection buffers, and output-head logits.
fn qwen4_wave_peak_vram_bytes(
    dims: Qwen4Dims,
    wave_b: usize,
    suffix_cap: usize,
    prefix_len: usize,
    n_gdn: usize,
    n_attn: usize,
    need_index: bool,
) -> usize {
    let suffix_cap = suffix_cap.max(1);
    let gdn_per_slot = n_gdn * (3 * dims.hd * 2 + dims.gdn_v_heads * 128 * 128 * 4);
    let ple_per_slot = dims.hd * 9 * 2;
    let kv_per_slot = n_attn * 2 * suffix_cap * KV_ROW_BYTES;
    let idx_per_slot = if need_index {
        let raw_cap = 3 + suffix_cap;
        let pooled_cap = ((prefix_len + suffix_cap) / 4).max(1);
        n_attn * (raw_cap + pooled_cap) * INDEX_ROW_BYTES
    } else {
        0
    };
    let step_flash = Qwen35Ops::q4_flash_scratch_bytes_for_heads(wave_b, dims.attn_heads);
    let step_logits = wave_b.saturating_mul(VOCAB * 4);
    let step_attn_out = wave_b.saturating_mul(dims.q_dim * 2);
    let step_idx = if need_index {
        let max_blocks = ((prefix_len + suffix_cap) / 4).next_power_of_two().max(1);
        wave_b.saturating_mul(512 * 4).saturating_add(max_blocks * 4)
    } else {
        0
    };
    let small_temp_margin = 16usize << 20;
    wave_b
        .saturating_mul(gdn_per_slot + ple_per_slot + kv_per_slot + idx_per_slot)
        .saturating_add(step_flash)
        .saturating_add(step_logits)
        .saturating_add(step_attn_out)
        .saturating_add(step_idx)
        .saturating_add(small_temp_margin)
}

/// Cap lockstep wave width against the tiered expert pool's VRAM/RAM slot counts so `wave_b * top_k`
/// distinct routed experts in one layer can never overflow either cache partition.
fn qwen4_cache_wave_cap(pool: &TieredExpertPool, dims: Qwen4Dims) -> usize {
    let (vh, vc) = pool.vram_hot_cold_slots();
    let (rh, rc) = pool.ram_hot_cold_slots();
    let v_min = if vc > 0 { vh.min(vc) } else { vh };
    let r_min = if rc > 0 { rh.min(rc) } else { rh };
    // Reserve headroom so one layer's union of `wave_b * top_k` experts always fits cleanly.
    let v_cap = v_min / dims.top_k;
    let r_cap = r_min / dims.top_k;
    v_cap.min(r_cap).min(MAX_WAVE_B)
}

struct BatchWorkspace {
    wave_b: usize,
    prefix_len: usize,
    suffix_cap: usize,
    need_index: bool,
    raw_base_pos: usize,
    raw_cap: usize,
    pooled_cap: usize,
    ple_conv: Vec<DeviceBuf>,
    gdn_conv: Vec<DeviceBuf>,
    gdn_rec: Vec<DeviceBuf>,
    kv_k: Vec<DeviceBuf>,
    kv_v: Vec<DeviceBuf>,
    idx_raw: Vec<DeviceBuf>,
    idx_pooled: Vec<DeviceBuf>,
    d_slot_map: DeviceBuf,
    d_row_pos: DeviceBuf,
    d_row_rope_pos: DeviceBuf,
    d_row_suffix_idx: DeviceBuf,
    d_row_lengths: DeviceBuf,
    d_emb: DeviceBuf,
    d_x: DeviceBuf,
    d_packed: DeviceBuf,
    d_attn_out: DeviceBuf,
    d_flash_sc: DeviceBuf,
    d_scores: DeviceBuf,
    d_selected: Option<DeviceBuf>,
    d_index_scores: Option<DeviceBuf>,
    host_emb: PinnedHostBuf,
    host_packed: PinnedHostBuf,
}

impl BatchWorkspace {
    fn alloc(
        dev: &Device,
        state: &Qwen4ExpState,
        wave_b: usize,
        prefix_len: usize,
        suffix_cap: usize,
        need_index: bool,
    ) -> Result<Self> {
        let ctx = &dev.ctx;
        let s = &dev.s;
        let suffix_cap = suffix_cap.max(1);
        let raw_base_pos = (prefix_len / 4) * 4;
        let raw_cap = 3 + suffix_cap;
        let pooled_cap = ((prefix_len + suffix_cap) / 4).max(1);

        let mut ple_conv = Vec::with_capacity(wave_b);
        for _ in 0..wave_b {
            let b = ctx.alloc_device(state.ple_conv.len())?;
            s.dtod_async(b.ptr(), state.ple_conv.ptr(), state.ple_conv.len())?;
            ple_conv.push(b);
        }

        let mut gdn_conv = Vec::new();
        let mut gdn_rec = Vec::new();
        let mut kv_k = Vec::new();
        let mut kv_v = Vec::new();
        let mut idx_raw = Vec::new();
        let mut idx_pooled = Vec::new();

        for mixer in &state.mixers {
            match mixer {
                MixerState::Gdn { conv, recurrent } => {
                    let c_bytes = conv.len();
                    let r_bytes = recurrent.len();
                    let bc = ctx.alloc_device(wave_b * c_bytes)?;
                    let br = ctx.alloc_device(wave_b * r_bytes)?;
                    for slot in 0..wave_b {
                        s.dtod_async(bc.at(slot * c_bytes), conv.ptr(), c_bytes)?;
                        s.dtod_async(br.at(slot * r_bytes), recurrent.ptr(), r_bytes)?;
                    }
                    gdn_conv.push(bc);
                    gdn_rec.push(br);
                }
                MixerState::Attn { index, .. } => {
                    kv_k.push(ctx.alloc_device(wave_b * suffix_cap * KV_ROW_BYTES)?);
                    kv_v.push(ctx.alloc_device(wave_b * suffix_cap * KV_ROW_BYTES)?);
                    if need_index {
                        let planes = index
                            .as_ref()
                            .ok_or("shared-prefix sparse QSA batch requires index planes")?;
                        let braw = ctx.alloc_device(wave_b * raw_cap * INDEX_ROW_BYTES)?;
                        let bpool = ctx.alloc_device(wave_b * pooled_cap * INDEX_ROW_BYTES)?;
                        let tail_rows = prefix_len - raw_base_pos;
                        let pref_blocks = prefix_len / 4;
                        for slot in 0..wave_b {
                            if tail_rows > 0 {
                                s.dtod_async(
                                    braw.at(slot * raw_cap * INDEX_ROW_BYTES),
                                    planes.raw.at(raw_base_pos * INDEX_ROW_BYTES),
                                    tail_rows * INDEX_ROW_BYTES,
                                )?;
                            }
                            if pref_blocks > 0 {
                                s.dtod_async(
                                    bpool.at(slot * pooled_cap * INDEX_ROW_BYTES),
                                    planes.pooled.ptr(),
                                    pref_blocks * INDEX_ROW_BYTES,
                                )?;
                            }
                        }
                        idx_raw.push(braw);
                        idx_pooled.push(bpool);
                    }
                }
                MixerState::ArkGdn { .. } => {
                    return Err("shared-prefix batched workspace is not supported with --ark-gdn".into());
                }
            }
        }

        let dims = dev.dims;
        let d_slot_map = ctx.alloc_device(wave_b * 4)?;
        let d_row_pos = ctx.alloc_device(wave_b * 4)?;
        let d_row_rope_pos = ctx.alloc_device(wave_b * 4)?;
        let d_row_suffix_idx = ctx.alloc_device(wave_b * 4)?;
        let d_row_lengths = ctx.alloc_device(wave_b * 4)?;
        let d_emb = ctx.alloc_device(wave_b * dims.d * 4)?;
        let d_x = ctx.alloc_device(wave_b * dims.hd * 4)?;
        let d_packed = ctx.alloc_device(wave_b * dims.ngram_token_bytes)?;
        let d_attn_out = ctx.alloc_device(wave_b * dims.q_dim * 2)?;
        let d_flash_sc = ctx.alloc_device(dev.q.q4_flash_scratch_bytes_for(wave_b))?;
        let d_scores = ctx.alloc_device(wave_b * VOCAB * 4)?;
        let (d_selected, d_index_scores) = if need_index {
            let max_blocks = ((prefix_len + suffix_cap) / 4).next_power_of_two().max(1);
            (
                Some(ctx.alloc_device(wave_b * 512 * 4)?),
                Some(ctx.alloc_device(max_blocks * 4)?),
            )
        } else {
            (None, None)
        };
        let host_emb = ctx.alloc_pinned(wave_b * dims.d * 4)?;
        let host_packed = ctx.alloc_pinned(wave_b * dims.ngram_token_bytes)?;
        s.synchronize()?;

        Ok(Self {
            wave_b,
            prefix_len,
            suffix_cap,
            need_index,
            raw_base_pos,
            raw_cap,
            pooled_cap,
            ple_conv,
            gdn_conv,
            gdn_rec,
            kv_k,
            kv_v,
            idx_raw,
            idx_pooled,
            d_slot_map,
            d_row_pos,
            d_row_rope_pos,
            d_row_suffix_idx,
            d_row_lengths,
            d_emb,
            d_x,
            d_packed,
            d_attn_out,
            d_flash_sc,
            d_scores,
            d_selected,
            d_index_scores,
            host_emb,
            host_packed,
        })
    }
}

enum StepOutputs {
    Skipped,
    Greedy(Vec<i32>),
    Logits(Vec<f32>),
}

struct ExactRowsGuard<'a>(&'a std::cell::Cell<bool>);
impl<'a> ExactRowsGuard<'a> {
    fn enable(cell: &'a std::cell::Cell<bool>) -> Self {
        cell.set(true);
        Self(cell)
    }
}
impl Drop for ExactRowsGuard<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

struct BranchState<'a> {
    orig_idx: usize,
    spec: BatchSeqSpec<'a>,
    effective_max_tokens: usize,
    rng: u64,
    suffix_consumed: usize,
    suffix_len: usize,
    next_input_tok: i32,
    pending_first_tok: Option<i32>,
    generated: Vec<i32>,
    executed_steps: usize,
    finish_reason: &'static str,
}

impl Qwen4ExpEngine {
    /// Prefill `shared_prefix` once (using Live > RAM > Disk `M3TISPFX` v2 + 3D M-RoPE vision)
    /// and return `(first_logits, cached_len, from_disk, rope_delta)`.
    fn prefill_shared_prefix(
        &mut self,
        prompt: &[i32],
        vision_spans: &[crate::vision::VisionEmbedSpan<'_>],
    ) -> Result<(Vec<f32>, usize, bool, i32)> {
        let mrope_all: Option<(Vec<i32>, i32)> = if !vision_spans.is_empty() {
            let spatial_merge = match self.vision.as_ref() {
                Some(crate::vision::VisionSpec::Qwen3Vl(c)) => c.spatial_merge_size,
                _ => 2,
            };
            Some(crate::vision::qwen3_vl::compute_qwen3_mrope_positions(
                prompt.len(),
                vision_spans,
                spatial_merge,
            ))
        } else {
            None
        };
        let use_cache = self.prefix_cache.enabled();
        let req_vision_keys: Vec<crate::vision::VisionSpanKey> = vision_spans
            .iter()
            .map(crate::vision::VisionSpanKey::from_span)
            .collect();
        let hit = if use_cache {
            self.prefix_cache.prepare_prefix(
                &mut self.model,
                &mut self.state,
                prompt,
                vision_spans,
                prefix_cache::DrafterNeed::None,
            )?
        } else {
            prefix_cache::PrefixHit {
                cached_len: 0,
                from_disk: false,
                rope_delta: 0,
                last_logits: None,
                last_stack: None,
                dflash: None,
            }
        };
        let final_rope_delta = if hit.cached_len == prompt.len() {
            hit.rope_delta
        } else {
            mrope_all.as_ref().map_or(0, |(_, d)| *d)
        };
        if hit.cached_len == prompt.len() {
            self.state.rope_delta = final_rope_delta;
            self.model.dev.rope_delta.set(final_rope_delta);
            let logits = hit
                .last_logits
                .expect("exact prefix hit must include last_logits");
            return Ok((logits, hit.cached_len, hit.from_disk, final_rope_delta));
        }
        if hit.cached_len == 0 {
            self.reset()?;
        } else {
            self.prefix_cache.invalidate_live();
            self.state.rope_delta = hit.rope_delta;
            self.model.dev.rope_delta.set(hit.rope_delta);
        }
        let mut first_logits: Option<Vec<f32>> = None;
        let mut base = hit.cached_len;
        let mut chunks = prompt[hit.cached_len..].chunks(self.chunk).peekable();
        while let Some(tokens) = chunks.next() {
            let _ngram_pf = self.arm_next_ngram_prefetch(tokens, chunks.peek().copied());
            let chunk_mr = mrope_all
                .as_ref()
                .map(|(mp, _)| &mp[base * 3..(base + tokens.len()) * 3]);
            let x = self.model.prefill_batch_multimodal(
                &mut self.state,
                tokens,
                vision_spans,
                chunk_mr,
            )?;
            base += tokens.len();
            if self.state.position == prompt.len() {
                self.state.rope_delta = final_rope_delta;
                self.model.dev.rope_delta.set(final_rope_delta);
                let last_rows = (tokens.len() - 1) % CHUNK + 1;
                let scores = self.model.last_device_logits(&x, last_rows)?;
                let host_logits = self.model.dev.read::<f32>(&scores)?;
                self.model.dev.check_kv_fault()?;
                if use_cache {
                    self.prefix_cache.record_live_after_prefill(
                        prompt,
                        &req_vision_keys,
                        final_rope_delta,
                        Some(host_logits.clone()),
                        None,
                        None,
                        None,
                    );
                    self.prefix_cache.save_current(
                        &self.model,
                        &self.state,
                        prompt,
                        &req_vision_keys,
                        final_rope_delta,
                        Some(host_logits.clone()),
                        None,
                        None,
                        None,
                    )?;
                }
                first_logits = Some(host_logits);
            }
        }
        Ok((
            first_logits.expect("nonempty shared prefix"),
            hit.cached_len,
            hit.from_disk,
            final_rope_delta,
        ))
    }

    /// Execute one lockstep batched forward step across `b` (`1..=8`) active branches.
    #[allow(clippy::too_many_arguments)]
    fn batch_step(
        &mut self,
        ws: &mut BatchWorkspace,
        slot_map: &[i32],
        tokens: &[i32],
        row_pos: &[i32],
        row_rope_pos: &[i32],
        row_suffix_idx: &[i32],
        row_lengths: &[i32],
        histories: &mut [[i32; 2]],
        any_needs_logits: bool,
        all_greedy: bool,
    ) -> Result<StepOutputs> {
        let b = slot_map.len();
        debug_assert!((1..=ws.wave_b).contains(&b));
        let dims = self.model.dev.dims;
        let _exact = ExactRowsGuard::enable(&self.model.dev.exact_rows);

        // 1. Gather embeddings + upload step metadata + expand residual streams.
        self.model
            .embed
            .gather_f32(tokens, &mut ws.host_emb.as_f32_mut()[..b * dims.d]);
        let has_ple = self.model.layers.len() > 1;
        let mut pending_ple = if has_ple {
            let items: Vec<(i32, [i32; 2])> = (0..b)
                .map(|k| (tokens[k], histories[slot_map[k] as usize]))
                .collect();
            Some(self.model.store.start_batch(&items)?)
        } else {
            None
        };

        let s = &self.model.dev.s;
        unsafe {
            s.htod_async(ws.d_slot_map.ptr(), slot_map.as_ptr().cast(), b * 4)?;
            s.htod_async(ws.d_row_pos.ptr(), row_pos.as_ptr().cast(), b * 4)?;
            s.htod_async(ws.d_row_rope_pos.ptr(), row_rope_pos.as_ptr().cast(), b * 4)?;
            s.htod_async(ws.d_row_suffix_idx.ptr(), row_suffix_idx.as_ptr().cast(), b * 4)?;
            s.htod_async(ws.d_row_lengths.ptr(), row_lengths.as_ptr().cast(), b * 4)?;
            s.htod_async(ws.d_emb.ptr(), ws.host_emb.as_ptr(), b * dims.d * 4)?;
        }
        self.model
            .dev
            .op
            .expand(s, ws.d_emb.ptr(), ws.d_x.ptr(), dims.d, b * dims.hd)?;

        let mut gdn_i = 0usize;
        let mut attn_i = 0usize;
        for layer_idx in 0..self.model.layers.len() {
            if layer_idx == 1 {
                let (bytes, next_hists) = pending_ple
                    .take()
                    .expect("layer one batched n-grams")
                    .finish()?;
                let tb = dims.ngram_token_bytes;
                ws.host_packed.as_mut_slice()[..b * tb].copy_from_slice(&bytes);
                for (k, next_h) in next_hists.into_iter().enumerate() {
                    histories[slot_map[k] as usize] = next_h;
                }
                let d = &self.model.dev;
                unsafe {
                    d.s.htod_async(ws.d_packed.ptr(), ws.host_packed.as_ptr(), b * tb)?;
                }
                let p = &self.model.ple;
                let e = d.temp(b * dims.d * 2)?;
                d.op.ngram(&d.s, ws.d_packed.ptr(), p.bias.ptr(), e.ptr(), b * 16)?;
                let k_proj = d.project(&e, &p.key, dims.d, dims.hd, b, Projection::Ple)?;
                let v_proj = d.project(&e, &p.value, dims.d, dims.d, b, Projection::Ple)?;
                let key = d.norm(&k_proj, &p.nk, b)?;
                let query = d.norm(&ws.d_x, &p.nq, b)?;
                let gated = d.temp(b * dims.hd * 4)?;
                d.op.ple_gate(&d.s, query.ptr(), key.ptr(), v_proj.ptr(), gated.ptr(), dims.d, b * 4)?;
                let norm = d.norm(&gated, &p.nc, b)?;
                for k in 0..b {
                    let slot = slot_map[k] as usize;
                    let off = (k * dims.hd * 4) as CuDevicePtr;
                    d.op.ple_conv(
                        &d.s,
                        ws.d_x.ptr() + off,
                        gated.ptr() + off,
                        norm.ptr() + off,
                        p.conv.ptr(),
                        ws.ple_conv[slot].ptr(),
                        dims.hd,
                        1,
                    )?;
                }
            }

            let d = &self.model.dev;
            let l = &self.model.layers[layer_idx];
            let (mixed, attn_post) = d.mix(&ws.d_x, &l.attn_site, b)?;

            let mixer_out = match (&l.mixer, &self.state.mixers[layer_idx]) {
                (Mixer::Gdn(g), MixerState::Gdn { .. }) => {
                    let qkv = d.exl(mixed.ptr(), InputDType::F32, &g.qkv, b, InputDType::Bf16)?;
                    let z = d.exl(mixed.ptr(), InputDType::F32, &g.z, b, InputDType::Bf16)?;
                    let a = d.temp(b * dims.gdn_v_heads * 4)?;
                    let b_buf = d.temp(b * dims.gdn_v_heads * 4)?;
                    d.op.small_projections(
                        &d.s,
                        mixed.ptr(),
                        [g.a.ptr(), g.b.ptr()],
                        [a.ptr(), b_buf.ptr()],
                        dims.gdn_v_heads,
                        b,
                    )?;
                    let cv = d.temp(b * dims.hd * 2)?;
                    d.q.conv1d_silu_batched(
                        &d.s,
                        qkv.ptr(),
                        g.conv.ptr(),
                        ws.gdn_conv[gdn_i].ptr(),
                        cv.ptr(),
                        ws.d_slot_map.ptr(),
                        b,
                        dims.hd,
                        dims.hd,
                    )?;
                    let o = d.temp(b * dims.gdn_v_dim * 4)?;
                    d.q.gdn_step_batched(
                        &d.s,
                        cv.ptr(),
                        a.ptr(),
                        b_buf.ptr(),
                        g.a_log.ptr(),
                        g.dt.ptr(),
                        ws.gdn_rec[gdn_i].ptr(),
                        o.ptr(),
                        ws.d_slot_map.ptr(),
                        b,
                        16,
                        dims.gdn_v_heads,
                        dims.gdn_v_heads,
                    )?;
                    let gated = d.temp(b * dims.gdn_v_dim * 2)?;
                    d.q.rmsnorm_gated_mode(
                        &d.s,
                        o.ptr(),
                        z.ptr(),
                        g.norm.ptr(),
                        gated.ptr(),
                        b * dims.gdn_v_heads,
                        dims.gdn_v_heads,
                        dims.gdn_v_dim,
                        1e-6,
                        true,
                    )?;
                    gdn_i += 1;
                    d.exl(gated.ptr(), InputDType::Bf16, &g.out, b, InputDType::F32)?
                }
                (Mixer::Attn(a), MixerState::Attn { kv: prefix_kv, .. }) => {
                    let qg = d.exl(mixed.ptr(), InputDType::F32, &a.q, b, InputDType::F16)?;
                    let (k_proj, v_proj) = d.exl_pair(&mixed, &a.k, &a.v, b, InputDType::F16)?;
                    d.apply_attn_qkv_lora(mixed.ptr(), a, qg.ptr(), k_proj.ptr(), v_proj.ptr(), b)?;
                    let q = d.temp(b * dims.q_dim * 2)?;
                    d.q.qkv_prep_rope_kv_batched_f16(
                        &d.s,
                        qg.ptr(),
                        k_proj.ptr(),
                        v_proj.ptr(),
                        a.qn.ptr(),
                        a.kn.ptr(),
                        q.ptr(),
                        ws.kv_k[attn_i].ptr(),
                        ws.kv_v[attn_i].ptr(),
                        ws.d_slot_map.ptr(),
                        ws.d_row_rope_pos.ptr(),
                        ws.d_row_suffix_idx.ptr(),
                        b,
                        dims.attn_heads,
                        2,
                        64,
                        ws.suffix_cap,
                        1e7,
                        1e-6,
                        dims.qg_dim,
                        2 * 256,
                        ws.prefix_len,
                    )?;

                    let mut selected_ptr: CuDevicePtr = 0;
                    if ws.need_index {
                        let qk = d.exl(
                            mixed.ptr(),
                            InputDType::F32,
                            &a.indexer.projection,
                            b,
                            InputDType::F16,
                        )?;
                        let queries = d.temp(b * 4 * 128 * 2)?;
                        d.op.index_update_batched(
                            &d.s,
                            qk.ptr(),
                            a.indexer.query_norm.ptr(),
                            a.indexer.key_norm.ptr(),
                            queries.ptr(),
                            ws.idx_raw[attn_i].ptr(),
                            ws.idx_pooled[attn_i].ptr(),
                            ws.d_slot_map.ptr(),
                            ws.d_row_pos.ptr(),
                            b,
                            ws.raw_base_pos,
                            ws.raw_cap,
                            ws.pooled_cap,
                            d.index_freqs.ptr(),
                        )?;
                        let any_sparse = row_lengths.iter().any(|&len| len as usize > DENSE_LIMIT);
                        if any_sparse {
                            let sel = ws
                                .d_selected
                                .as_ref()
                                .expect("need_index workspace must allocate d_selected");
                            let idx_scores = ws
                                .d_index_scores
                                .as_ref()
                                .expect("need_index workspace must allocate d_index_scores");
                            for k in 0..b {
                                if (row_lengths[k] as usize) > DENSE_LIMIT {
                                    let slot = slot_map[k] as usize;
                                    let pos = row_pos[k] as usize;
                                    d.op.index_select_ctrl(
                                        &d.s,
                                        queries.at(k * 4 * 128 * 2),
                                        ws.idx_pooled[attn_i]
                                            .at(slot * ws.pooled_cap * INDEX_ROW_BYTES),
                                        idx_scores.ptr(),
                                        sel.at(k * 512 * 4),
                                        pos,
                                        1,
                                        0,
                                    )?;
                                }
                            }
                            selected_ptr = sel.ptr();
                        }
                    }

                    if let Some(view) = prefix_kv.f16_view().filter(|kv| kv.cold_end > 0) {
                        d.q.q4_flash_decode_shared_tiered(
                            &d.s, q.ptr(), qg.ptr(), view, ws.kv_k[attn_i].ptr(), ws.kv_v[attn_i].ptr(),
                            ws.d_attn_out.ptr(), selected_ptr, ws.d_flash_sc.ptr(), ws.d_slot_map.ptr(),
                            ws.d_row_lengths.ptr(), b, ws.prefix_len, ws.suffix_cap,
                        )?;
                    } else {
                        d.q.q4_flash_decode_shared(
                            &d.s,
                            q.ptr(),
                            qg.ptr(),
                            prefix_kv.hot_k.ptr(),
                            prefix_kv.hot_v.ptr(),
                            ws.kv_k[attn_i].ptr(),
                            ws.kv_v[attn_i].ptr(),
                            ws.d_attn_out.ptr(),
                            selected_ptr,
                            ws.d_flash_sc.ptr(),
                            ws.d_slot_map.ptr(),
                            ws.d_row_lengths.ptr(),
                            b,
                            ws.prefix_len,
                            ws.suffix_cap,
                            prefix_kv.max_ctx,
                        )?;
                    }
                    attn_i += 1;
                    d.project_attn_out(ws.d_attn_out.ptr(), a, b)?
                }
                _ => return Err("mixer state mismatch in shared-prefix batch".into()),
            };

            let (y, mlp_post) = d.mix_after(
                &ws.d_x,
                &l.mlp_site,
                b,
                Some((attn_post.unwrap().ptr(), mixer_out.ptr())),
                None,
            )?;
            let (moe_out, _routes) = d.moe(&y, &l.moe, &mut self.model.moe, layer_idx, b)?;
            d.op.apply(&d.s, ws.d_x.ptr(), mlp_post.unwrap().ptr(), moe_out.ptr(), dims.d, b * dims.hd)?;
        }

        if !any_needs_logits {
            self.model.dev.s.synchronize()?;
            return Ok(StepOutputs::Skipped);
        }

        let d = &self.model.dev;
        let (final_mixed, _) = d.mix(&ws.d_x, &self.model.final_site, b)?;
        d.dense.linear_exl3_typed(
            &d.s,
            &d.ds,
            final_mixed.ptr(),
            self.model.head.k,
            InputDType::F32,
            &self.model.head,
            ws.d_scores.ptr(),
            self.model.head.n,
            b,
            InputDType::F32,
        )?;
        if all_greedy {
            let picks = self.model.greedy_batch(&ws.d_scores, b)?;
            Ok(StepOutputs::Greedy(picks))
        } else {
            let mut logits = vec![0f32; b * VOCAB];
            unsafe {
                d.s.dtoh_async(
                    logits.as_mut_ptr().cast(),
                    ws.d_scores.ptr(),
                    b * VOCAB * 4,
                )?;
            }
            d.s.synchronize()?;
            Ok(StepOutputs::Logits(logits))
        }
    }

    /// Native shared-prefix `B=2..8` lockstep batched decode entry point for `Qwen4ExpEngine`.
    pub(super) fn generate_batch_shared_prefix_impl(
        &mut self,
        req: &SharedPrefixBatchRequest<'_>,
        on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool,
    ) -> Result<SharedPrefixBatchResult> {
        if req.seqs.is_empty() {
            return Err("empty shared-prefix batch request".into());
        }
        let prefix = req.shared_prefix_tokens;
        let prefix_len = prefix.len();
        if prefix_len == 0
            || prefix_len > self.max_ctx()
            || prefix.iter().any(|&id| !(0..VOCAB as i32).contains(&id))
        {
            return Err("invalid Flash-Next shared_prefix_tokens".into());
        }
        if !req.shared_vision_spans.is_empty() {
            let Some(crate::vision::VisionSpec::Qwen3Vl(ref vcfg)) = self.vision else {
                return Err("Flash-Next checkpoint has no vision tower weights".into());
            };
            crate::vision::validate_vision_spans(prefix_len, self.model.dev.dims.d, req.shared_vision_spans)?;
            crate::vision::qwen3_vl::validate_qwen3_vision_span_grids(
                req.shared_vision_spans,
                vcfg.spatial_merge_size,
            )?;
        }
        let max_ctx = self.max_ctx();
        for (i, spec) in req.seqs.iter().enumerate() {
            if spec
                .suffix_tokens
                .iter()
                .any(|&id| !(0..VOCAB as i32).contains(&id))
            {
                return Err(format!("invalid token id in batch sequence {i} suffix_tokens").into());
            }
            let full_len = prefix_len
                .checked_add(spec.suffix_tokens.len())
                .ok_or("batch prompt length overflow")?;
            if full_len > max_ctx {
                return Err(format!(
                    "batch sequence {i} prompt length {full_len} exceeds max_ctx {max_ctx}"
                )
                .into());
            }
        }

        // Single-sequence batches delegate straight to `generate_stream` (keeps CUDA graphs + MTP!).
        if req.seqs.len() == 1 {
            let spec = req.seqs[0];
            let eff_max = effective_branch_max_tokens(
                prefix_len,
                spec.suffix_tokens.len(),
                spec.max_tokens,
                max_ctx,
            );
            let owned_prompt: Vec<i32>;
            let prompt_slice: &[i32] = if spec.suffix_tokens.is_empty() {
                prefix
            } else {
                owned_prompt = [prefix, spec.suffix_tokens].concat();
                &owned_prompt
            };
            let pool_start = self.pool_stats();
            let gen_req = GenerateRequest {
                prompt_tokens: prompt_slice,
                vision_spans: req.shared_vision_spans,
                max_tokens: spec.max_tokens,
                max_drafts: req.max_drafts,
                conf_threshold: req.conf_threshold,
                temperature: spec.temperature,
                top_p: spec.top_p,
                min_p: spec.min_p,
                seed: spec.seed,
                fwd_opts: req.fwd_opts,
            };
            let res = self.generate_stream(&gen_req, &mut |tok| {
                on_event(BatchEvent::Token {
                    seq_idx: 0,
                    token: tok,
                })
            })?;
            let agg_cached = res.prefix_cached_tokens.min(prefix_len);
            let pf_toks = if eff_max == 0 { 0 } else { res.prompt_tokens };
            let seq_res = BatchSeqResult {
                executed_steps: res.decode_steps,
                generated_tokens: res.generated_tokens,
                finish_reason: res.finish_reason,
                prompt_tokens: res.prompt_tokens,
                prefix_cached_tokens: res.prefix_cached_tokens,
                prefix_from_disk: res.prefix_from_disk,
                shared_prefill_tokens: 0,
                shared_prefill_secs: 0.0,
                shared_prefill_cached_tokens: None,
                shared_prefill_pool_delta: PoolStats::default(),
                wave_prefill_tokens: 0,
                wave_prefill_secs: 0.0,
                scalar_prefill_tokens: pf_toks,
                scalar_prefill_secs: res.prefill_secs,
                decode_secs: res.decode_secs,
                spec_stats: res.spec_stats,
                wave_id: 1,
                pool_stats_start: pool_start,
                pool_stats: self.pool_stats(),
                native_batched: false,
            };
            let _ = on_event(BatchEvent::BranchDone {
                seq_idx: 0,
                result: &seq_res,
            });
            return Ok(SharedPrefixBatchResult {
                seqs: vec![seq_res],
                shared_prefix_tokens: prefix_len,
                prefill_tokens: pf_toks,
                prefix_cached_tokens: agg_cached,
                prefix_from_disk: res.prefix_from_disk,
                prefill_secs: res.prefill_secs,
                decode_secs: res.decode_secs,
                native_batched: false,
                wave_count: usize::from(eff_max > 0),
            });
        }

        // All effective token budgets == 0: emit empty completions without running prefill.
        if req.seqs.iter().all(|s| {
            effective_branch_max_tokens(prefix_len, s.suffix_tokens.len(), s.max_tokens, max_ctx)
                == 0
        }) {
            let pool_now = self.pool_stats();
            let mut seqs = Vec::with_capacity(req.seqs.len());
            for (idx, spec) in req.seqs.iter().enumerate() {
                let seq_res = BatchSeqResult {
                    generated_tokens: Vec::new(),
                    finish_reason: "length",
                    prompt_tokens: prefix_len + spec.suffix_tokens.len(),
                    prefix_cached_tokens: 0,
                    prefix_from_disk: false,
                    executed_steps: 0,
                    shared_prefill_tokens: 0,
                    shared_prefill_secs: 0.0,
                    shared_prefill_cached_tokens: None,
                    shared_prefill_pool_delta: PoolStats::default(),
                    wave_prefill_tokens: 0,
                    wave_prefill_secs: 0.0,
                    scalar_prefill_tokens: 0,
                    scalar_prefill_secs: 0.0,
                    decode_secs: 0.0,
                    spec_stats: SpecDecodeStats::default(),
                    wave_id: 0,
                    pool_stats_start: pool_now,
                    pool_stats: pool_now,
                    native_batched: false,
                };
                let _ = on_event(BatchEvent::BranchDone {
                    seq_idx: idx,
                    result: &seq_res,
                });
                seqs.push(seq_res);
            }
            return Ok(SharedPrefixBatchResult {
                seqs,
                shared_prefix_tokens: prefix_len,
                prefill_tokens: 0,
                prefix_cached_tokens: 0,
                prefix_from_disk: false,
                prefill_secs: 0.0,
                decode_secs: 0.0,
                native_batched: false,
                wave_count: 0,
            });
        }

        let dims = self.model.dev.dims;
        let n_gdn = self
            .state
            .mixers
            .iter()
            .filter(|m| matches!(m, MixerState::Gdn { .. }))
            .count();
        let n_attn = self.state.mixers.len() - n_gdn;
        let max_cache_wave_b = qwen4_cache_wave_cap(&self.model.moe.pool, dims);

        // Pre-check whether at least a 1-branch wave fits in VRAM before running shared prefill.
        let (free_vram_pre, _) = self.model.dev.ctx.mem_info()?;
        let hard_floor_pre = free_vram_pre.saturating_sub(64 << 20);
        let branch_needs_wave = |spec: &BatchSeqSpec<'_>| -> bool {
            let eff_max = effective_branch_max_tokens(
                prefix_len,
                spec.suffix_tokens.len(),
                spec.max_tokens,
                max_ctx,
            );
            eff_max > 0 && !(spec.suffix_tokens.is_empty() && eff_max <= 1)
        };
        let any_needs_wave = req.seqs.iter().any(branch_needs_wave);
        let single_slot_fits_all = !self.is_ark_gdn()
            && self.model.dev.kv_pool.is_none()
            && self.model.dev.ddr5_kv.is_none()
            && flash_decode()
            && (!any_needs_wave || max_cache_wave_b >= 2)
            && req.seqs.iter().all(|spec| {
                if !branch_needs_wave(spec) {
                    return true;
                }
                let eff_max = effective_branch_max_tokens(
                    prefix_len,
                    spec.suffix_tokens.len(),
                    spec.max_tokens,
                    max_ctx,
                );
                let init_gen = usize::from(spec.suffix_tokens.is_empty());
                let need = branch_max_suffix_steps(
                    prefix_len,
                    spec.suffix_tokens.len(),
                    eff_max,
                    init_gen,
                    max_ctx,
                );
                let need_idx = prefix_len + need > DENSE_LIMIT;
                qwen4_wave_peak_vram_bytes(dims, 1, need, prefix_len, n_gdn, n_attn, need_idx)
                    <= hard_floor_pre
            });
        if !single_slot_fits_all {
            let mut warm_shared_prefix = None;
            if (self.model.dev.kv_pool.is_some() || self.model.dev.ddr5_kv.is_some())
                && self.prefix_cache.enabled()
            {
                let mut active = req.seqs.iter().filter(|spec| {
                    effective_branch_max_tokens(prefix_len, spec.suffix_tokens.len(), spec.max_tokens, max_ctx) > 0
                });
                if let Some(first) = active.next().filter(|spec| !spec.suffix_tokens.is_empty())
                    && active.next().is_some()
                {
                    // Use the same drafter mode as the branches so their prefix
                    // lookups can restore both the trunk and the drafter.
                    let prefill = GenerateRequest {
                        prompt_tokens: prefix,
                        vision_spans: req.shared_vision_spans,
                        max_tokens: 1,
                        max_drafts: req.max_drafts,
                        conf_threshold: req.conf_threshold,
                        temperature: first.temperature,
                        top_p: first.top_p,
                        min_p: first.min_p,
                        seed: first.seed,
                        fwd_opts: req.fwd_opts,
                    };
                    let start = self.pool_stats();
                    let result = self.generate_stream(&prefill, &mut |_| false)?;
                    warm_shared_prefix = Some((result, pool_stats_delta(self.pool_stats(), start)));
                }
            }
            let mut results = Vec::with_capacity(req.seqs.len());
            let mut executed_waves = 0usize;
            for (idx, spec) in req.seqs.iter().enumerate() {
                let eff_max = effective_branch_max_tokens(
                    prefix_len,
                    spec.suffix_tokens.len(),
                    spec.max_tokens,
                    max_ctx,
                );
                let owned_prompt: Vec<i32>;
                let prompt_slice: &[i32] = if spec.suffix_tokens.is_empty() {
                    prefix
                } else {
                    owned_prompt = [prefix, spec.suffix_tokens].concat();
                    &owned_prompt
                };
                let pool_start = self.pool_stats();
                let gen_req = GenerateRequest {
                    prompt_tokens: prompt_slice,
                    vision_spans: req.shared_vision_spans,
                    max_tokens: spec.max_tokens,
                    max_drafts: req.max_drafts,
                    conf_threshold: req.conf_threshold,
                    temperature: spec.temperature,
                    top_p: spec.top_p,
                    min_p: spec.min_p,
                    seed: spec.seed,
                    fwd_opts: req.fwd_opts,
                };
                let res = self.generate_stream(&gen_req, &mut |tok| {
                    on_event(BatchEvent::Token {
                        seq_idx: idx,
                        token: tok,
                    })
                })?;
                if eff_max > 0 {
                    executed_waves += 1;
                }
                let shared = warm_shared_prefix.as_ref().map(|(r, _)| r);
                let shared_tokens = if shared.is_some() && res.prefix_cached_tokens >= prefix_len {
                    prefix_len
                } else {
                    0
                };
                let seq_res = BatchSeqResult {
                    executed_steps: res.decode_steps,
                    generated_tokens: res.generated_tokens,
                    finish_reason: res.finish_reason,
                    prompt_tokens: res.prompt_tokens,
                    prefix_cached_tokens: res.prefix_cached_tokens,
                    prefix_from_disk: res.prefix_from_disk || shared.is_some_and(|r| r.prefix_from_disk),
                    shared_prefill_tokens: shared.map_or(0, |_| prefix_len),
                    shared_prefill_secs: shared.map_or(0.0, |r| r.prefill_secs),
                    shared_prefill_cached_tokens: shared.map(|r| r.prefix_cached_tokens),
                    shared_prefill_pool_delta: warm_shared_prefix.as_ref().map_or(
                        PoolStats::default(), |(_, delta)| *delta,
                    ),
                    wave_prefill_tokens: 0,
                    wave_prefill_secs: 0.0,
                    scalar_prefill_tokens: if eff_max == 0 {
                        0
                    } else {
                        res.prompt_tokens - shared_tokens
                    },
                    scalar_prefill_secs: res.prefill_secs,
                    decode_secs: res.decode_secs,
                    spec_stats: res.spec_stats,
                    wave_id: idx + 1,
                    pool_stats_start: pool_start,
                    pool_stats: self.pool_stats(),
                    native_batched: false,
                };
                let _ = on_event(BatchEvent::BranchDone {
                    seq_idx: idx,
                    result: &seq_res,
                });
                results.push(seq_res);
            }
            let agg = aggregate_batch_metrics(&results);
            return Ok(SharedPrefixBatchResult {
                seqs: results,
                shared_prefix_tokens: prefix_len,
                prefill_tokens: agg.prefill_tokens,
                prefix_cached_tokens: agg.prefix_cached_tokens.min(prefix_len),
                prefix_from_disk: agg.prefix_from_disk,
                prefill_secs: agg.prefill_secs,
                decode_secs: agg.decode_secs,
                native_batched: agg.native_batched,
                wave_count: executed_waves,
            });
        }

        // 1. Run shared prefix prefill ONCE!
        let prefill_pool_start = self.pool_stats();
        let t_pf = Instant::now();
        let (first_logits, prefix_cached_tokens, prefix_from_disk, mut rope_delta) =
            self.prefill_shared_prefix(prefix, req.shared_vision_spans)?;
        let prefill_secs = t_pf.elapsed().as_secs_f64();
        let shared_prefill_pool_delta = pool_stats_delta(self.pool_stats(), prefill_pool_start);
        let prefix_history = self.state.history;
        let eos = self.model.cfg.eos;

        let mut finalized: Vec<Option<BatchSeqResult>> = (0..req.seqs.len()).map(|_| None).collect();
        let finalize_branch = |br: &BranchState<'_>,
                               wave_pf_toks: usize,
                               wave_pf_secs: f64,
                               decode_secs: f64,
                               wave_id: usize,
                               pool_start: PoolStats,
                               pool_end: PoolStats,
                               native_batched: bool,
                               finalized: &mut [Option<BatchSeqResult>],
                               on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool| {
            let seq_res = BatchSeqResult {
                generated_tokens: br.generated.clone(),
                finish_reason: br.finish_reason,
                prompt_tokens: prefix_len + br.spec.suffix_tokens.len(),
                prefix_cached_tokens,
                prefix_from_disk,
                executed_steps: br.executed_steps,
                shared_prefill_tokens: prefix_len,
                shared_prefill_secs: prefill_secs,
                shared_prefill_cached_tokens: Some(prefix_cached_tokens),
                shared_prefill_pool_delta,
                wave_prefill_tokens: wave_pf_toks,
                wave_prefill_secs: wave_pf_secs,
                scalar_prefill_tokens: 0,
                scalar_prefill_secs: 0.0,
                decode_secs,
                spec_stats: SpecDecodeStats::default(),
                wave_id,
                pool_stats_start: pool_start,
                pool_stats: pool_end,
                native_batched,
            };
            let _ = on_event(BatchEvent::BranchDone {
                seq_idx: br.orig_idx,
                result: &seq_res,
            });
            finalized[br.orig_idx] = Some(seq_res);
        };

        // 2. Partition immediate completions (max_tokens==0, EOS on first token, max_tokens==1)
        //    vs branches that require GPU wave steps.
        let mut branches: Vec<BranchState<'_>> = Vec::with_capacity(req.seqs.len());
        let mut pending_indices: Vec<usize> = Vec::with_capacity(req.seqs.len());
        let pool_after_pf = self.pool_stats();

        for (orig_idx, &spec) in req.seqs.iter().enumerate() {
            let effective_max_tokens = effective_branch_max_tokens(
                prefix_len,
                spec.suffix_tokens.len(),
                spec.max_tokens,
                max_ctx,
            );
            let mut rng = if spec.seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                spec.seed
            };
            let mut br = BranchState {
                orig_idx,
                spec,
                effective_max_tokens,
                rng,
                suffix_consumed: 0,
                suffix_len: 0,
                next_input_tok: 0,
                pending_first_tok: None,
                generated: Vec::new(),
                executed_steps: 0,
                finish_reason: "length",
            };
            if br.effective_max_tokens == 0 {
                finalize_branch(
                    &br,
                    0,
                    0.0,
                    0.0,
                    0,
                    pool_after_pf,
                    pool_after_pf,
                    false,
                    &mut finalized,
                    on_event,
                );
                continue;
            }
            if spec.suffix_tokens.is_empty() {
                let dice_seed = if spec.seed == 0 {
                    0x9E37_79B9_7F4A_7C15
                } else {
                    spec.seed
                };
                let first_tok = if crate::dice::is_effective_greedy(spec.temperature, spec.top_p) {
                    argmax_host(&first_logits)
                } else if let Some(dcfg) =
                    crate::dice::dice_config(dice_seed, spec.temperature, spec.top_p)
                {
                    m3tis_cuda::dice::dice_sample_host_f32(
                        &first_logits,
                        VOCAB,
                        dcfg.seed,
                        prefix_len as u64,
                        dcfg.temperature,
                        dcfg.top_p,
                        0.0,
                    )
                } else {
                    crate::qwen35_moe::sample_next_token(
                        &first_logits,
                        spec.temperature,
                        spec.top_p,
                        &mut rng,
                    )
                };
                br.rng = rng;
                if is_stop_token(first_tok, eos) {
                    br.finish_reason = "stop";
                    finalize_branch(
                        &br,
                        0,
                        0.0,
                        0.0,
                        0,
                        pool_after_pf,
                        pool_after_pf,
                        false,
                        &mut finalized,
                        on_event,
                    );
                    continue;
                }
                if br.effective_max_tokens == 1 {
                    br.generated.push(first_tok);
                    let keep = on_event(BatchEvent::Token {
                        seq_idx: orig_idx,
                        token: first_tok,
                    });
                    if !keep {
                        br.finish_reason = "stop";
                    }
                    finalize_branch(
                        &br,
                        0,
                        0.0,
                        0.0,
                        0,
                        pool_after_pf,
                        pool_after_pf,
                        false,
                        &mut finalized,
                        on_event,
                    );
                    continue;
                }
                br.pending_first_tok = Some(first_tok);
            }
            let bi = branches.len();
            branches.push(br);
            pending_indices.push(bi);
        }

        // 3. Execute admitted waves in lockstep (`wave_b <= 8`, OOM backoff down to 1 -> scalar).
        let mut cursor = 0usize;
        let mut wave_count = 0usize;
        let mut next_metric_wave_id = 0usize;
        let mut state_at_prefix = true;

        while cursor < pending_indices.len() {
            let rem = &pending_indices[cursor..];
            let calc_wave_max = |wb: usize| -> usize {
                rem[..wb]
                    .iter()
                    .map(|&bi| {
                        let br = &branches[bi];
                        let init_gen = usize::from(br.pending_first_tok.is_some());
                        branch_max_suffix_steps(
                            prefix_len,
                            br.spec.suffix_tokens.len(),
                            br.effective_max_tokens,
                            init_gen,
                            max_ctx,
                        )
                    })
                    .max()
                    .unwrap_or(1)
            };

            let (free_vram, _) = self.model.dev.ctx.mem_info()?;
            let hard_floor = free_vram.saturating_sub(64 << 20);
            let budget = free_vram.saturating_sub(128 << 20);
            let mut wave_b = rem.len().min(max_cache_wave_b).max(1);
            let peak_est = loop {
                let needed = calc_wave_max(wave_b);
                let need_idx = prefix_len + needed > DENSE_LIMIT;
                let est = qwen4_wave_peak_vram_bytes(
                    dims,
                    wave_b,
                    needed,
                    prefix_len,
                    n_gdn,
                    n_attn,
                    need_idx,
                );
                if wave_b == 1 || est <= budget {
                    break est;
                }
                wave_b -= 1;
            };

            let pre_restore_stats = self.pool_stats();
            let mut wave_restore_tokens = 0usize;
            let mut wave_restore_secs = 0.0f64;

            let alloc_outcome = if wave_b == 1 && peak_est > hard_floor {
                WaveAllocOutcome::FallbackScalar
            } else {
                if !state_at_prefix {
                    let t_res = Instant::now();
                    let (_, _, _, rd) =
                        self.prefill_shared_prefix(prefix, req.shared_vision_spans)?;
                    wave_restore_secs = t_res.elapsed().as_secs_f64();
                    wave_restore_tokens = prefix_len;
                    rope_delta = rd;
                    state_at_prefix = true;
                }
                let dev_ref = &self.model.dev;
                let st_ref = &self.state;
                alloc_wave_with_oom_backoff(wave_b, |wb| {
                    let full_cap = calc_wave_max(wb).max(1);
                    let need_idx = prefix_len + full_cap > DENSE_LIMIT;
                    let res = BatchWorkspace::alloc(
                        dev_ref,
                        st_ref,
                        wb,
                        prefix_len,
                        full_cap,
                        need_idx,
                    );
                    if res.is_err() {
                        let _ = dev_ref.s.synchronize();
                    }
                    res
                })?
            };

            next_metric_wave_id += 1;
            let this_wave_id = next_metric_wave_id;

            let mut ws = match alloc_outcome {
                WaveAllocOutcome::Allocated { ws, wave_b: wb } => {
                    wave_b = wb;
                    ws
                }
                WaveAllocOutcome::FallbackScalar => {
                    let bi = rem[0];
                    let orig_idx = branches[bi].orig_idx;
                    let spec = branches[bi].spec;
                    let owned_prompt: Vec<i32>;
                    let prompt_slice: &[i32] = if spec.suffix_tokens.is_empty() {
                        prefix
                    } else {
                        owned_prompt = [prefix, spec.suffix_tokens].concat();
                        &owned_prompt
                    };
                    wave_count += 1;
                    state_at_prefix = false;
                    let gen_req = GenerateRequest {
                        prompt_tokens: prompt_slice,
                        vision_spans: req.shared_vision_spans,
                        max_tokens: spec.max_tokens,
                        max_drafts: req.max_drafts,
                        conf_threshold: req.conf_threshold,
                        temperature: spec.temperature,
                        top_p: spec.top_p,
                        min_p: spec.min_p,
                        seed: spec.seed,
                        fwd_opts: req.fwd_opts,
                    };
                    let res = self.generate_stream(&gen_req, &mut |tok| {
                        on_event(BatchEvent::Token {
                            seq_idx: orig_idx,
                            token: tok,
                        })
                    })?;
                    let seq_res = BatchSeqResult {
                        generated_tokens: res.generated_tokens,
                        finish_reason: res.finish_reason,
                        prompt_tokens: res.prompt_tokens,
                        prefix_cached_tokens,
                        prefix_from_disk,
                        executed_steps: res.decode_steps,
                        shared_prefill_tokens: prefix_len,
                        shared_prefill_secs: prefill_secs,
                        shared_prefill_cached_tokens: Some(prefix_cached_tokens),
                        shared_prefill_pool_delta,
                        wave_prefill_tokens: 0,
                        wave_prefill_secs: 0.0,
                        scalar_prefill_tokens: res.prompt_tokens,
                        scalar_prefill_secs: res.prefill_secs,
                        decode_secs: res.decode_secs,
                        spec_stats: res.spec_stats,
                        wave_id: this_wave_id,
                        pool_stats_start: pre_restore_stats,
                        pool_stats: self.pool_stats(),
                        native_batched: false,
                    };
                    let _ = on_event(BatchEvent::BranchDone {
                        seq_idx: orig_idx,
                        result: &seq_res,
                    });
                    finalized[orig_idx] = Some(seq_res);
                    cursor += 1;
                    continue;
                }
            };

            let post_restore_stats = self.pool_stats();
            let mut histories = vec![prefix_history; wave_b];
            let mut active: Vec<(i32, usize)> = Vec::with_capacity(wave_b);
            for slot in 0..wave_b {
                let bi = rem[slot];
                let br = &mut branches[bi];
                if let Some(tok) = br.pending_first_tok.take() {
                    br.generated.push(tok);
                    let keep = on_event(BatchEvent::Token {
                        seq_idx: br.orig_idx,
                        token: tok,
                    });
                    if !keep {
                        br.finish_reason = "stop";
                        finalize_branch(
                            br,
                            wave_restore_tokens,
                            wave_restore_secs,
                            0.0,
                            this_wave_id,
                            pre_restore_stats,
                            post_restore_stats,
                            false,
                            &mut finalized,
                            on_event,
                        );
                        continue;
                    }
                    br.next_input_tok = tok;
                }
                active.push((slot as i32, bi));
            }

            if !active.is_empty() {
                wave_count += 1;
            }
            // Hold widened scratch cap across the entire wave so no mid-step `cuMemFree` stalls occur.
            let _wide = self.model.dev.scratch.widen();
            let t_wave = Instant::now();
            let mut step_slots = Vec::with_capacity(wave_b);
            let mut step_toks = Vec::with_capacity(wave_b);
            let mut step_pos = Vec::with_capacity(wave_b);
            let mut step_rpos = Vec::with_capacity(wave_b);
            let mut step_sidx = Vec::with_capacity(wave_b);
            let mut step_rlen = Vec::with_capacity(wave_b);
            let mut needs_logits_mask = Vec::with_capacity(wave_b);

            let wave_res: Result<()> = (|| {
                while !active.is_empty() {
                    step_slots.clear();
                    step_toks.clear();
                    step_pos.clear();
                    step_rpos.clear();
                    step_sidx.clear();
                    step_rlen.clear();
                    needs_logits_mask.clear();

                    let mut any_needs_logits = false;
                    let mut all_greedy = true;
                    for &(slot, bi) in &active {
                        let br = &branches[bi];
                        let in_suffix = br.suffix_consumed < br.spec.suffix_tokens.len();
                        let (in_tok, needs_l) = if in_suffix {
                            (
                                br.spec.suffix_tokens[br.suffix_consumed],
                                br.suffix_consumed + 1 == br.spec.suffix_tokens.len(),
                            )
                        } else {
                            (br.next_input_tok, true)
                        };
                        if needs_l {
                            any_needs_logits = true;
                            if !crate::dice::is_effective_greedy(br.spec.temperature, br.spec.top_p) {
                                all_greedy = false;
                            }
                        }
                        let kv_pos = prefix_len + br.suffix_len;
                        step_slots.push(slot);
                        step_toks.push(in_tok);
                        step_pos.push(kv_pos as i32);
                        step_rpos.push(kv_pos as i32 + rope_delta);
                        step_sidx.push(br.suffix_len as i32);
                        step_rlen.push((kv_pos + 1) as i32);
                        needs_logits_mask.push(needs_l);
                    }

                    let out = self.batch_step(
                        &mut ws,
                        &step_slots,
                        &step_toks,
                        &step_pos,
                        &step_rpos,
                        &step_sidx,
                        &step_rlen,
                        &mut histories,
                        any_needs_logits,
                        all_greedy,
                    )?;

                    let mut next_active = Vec::with_capacity(active.len());
                    let step_elapsed = t_wave.elapsed().as_secs_f64();
                    let pool_now = self.pool_stats();

                    for (row, &(slot, bi)) in active.iter().enumerate() {
                        let br = &mut branches[bi];
                        let was_suffix = br.suffix_consumed < br.spec.suffix_tokens.len();
                        br.suffix_len += 1;
                        if was_suffix {
                            br.suffix_consumed += 1;
                        }
                        br.executed_steps += 1;
                        if !needs_logits_mask[row] {
                            next_active.push((slot, bi));
                            continue;
                        }

                        let sampled = match &out {
                            StepOutputs::Greedy(picks) => picks[row],
                            StepOutputs::Logits(flat) => {
                                let row_logits = &flat[row * VOCAB..(row + 1) * VOCAB];
                                if crate::dice::is_effective_greedy(br.spec.temperature, br.spec.top_p) {
                                    argmax_host(row_logits)
                                } else {
                                    crate::qwen35_moe::sample_next_token(
                                        row_logits,
                                        br.spec.temperature,
                                        br.spec.top_p,
                                        &mut br.rng,
                                    )
                                }
                            }
                            StepOutputs::Skipped => unreachable!("needs_logits_mask true"),
                        };

                        if is_stop_token(sampled, eos) {
                            br.finish_reason = "stop";
                            finalize_branch(
                                br,
                                wave_restore_tokens,
                                wave_restore_secs,
                                step_elapsed,
                                this_wave_id,
                                pre_restore_stats,
                                pool_now,
                                true,
                                &mut finalized,
                                on_event,
                            );
                            continue;
                        }
                        br.generated.push(sampled);
                        let keep = on_event(BatchEvent::Token {
                            seq_idx: br.orig_idx,
                            token: sampled,
                        });
                        let at_limit = br.generated.len() >= br.effective_max_tokens
                            || prefix_len + br.suffix_len >= max_ctx;
                        if !keep {
                            br.finish_reason = "stop";
                            finalize_branch(
                                br,
                                wave_restore_tokens,
                                wave_restore_secs,
                                step_elapsed,
                                this_wave_id,
                                pre_restore_stats,
                                pool_now,
                                true,
                                &mut finalized,
                                on_event,
                            );
                            continue;
                        }
                        if at_limit {
                            br.finish_reason = "length";
                            finalize_branch(
                                br,
                                wave_restore_tokens,
                                wave_restore_secs,
                                step_elapsed,
                                this_wave_id,
                                pre_restore_stats,
                                pool_now,
                                true,
                                &mut finalized,
                                on_event,
                            );
                            continue;
                        }
                        br.next_input_tok = sampled;
                        next_active.push((slot, bi));
                    }
                    active = next_active;
                }
                Ok(())
            })();

            // Always sync before dropping `ws` and releasing temporary scratch buffers (`0 MiB` idle VRAM).
            let sync_res = self.model.dev.s.synchronize();
            drop(_wide);
            drop(ws);
            self.model.dev.hc_expanded.borrow_mut().clear();
            self.model.dev.scratch.clear();
            wave_res?;
            sync_res?;
            cursor += wave_b;
        }

        let seqs: Vec<BatchSeqResult> = finalized
            .into_iter()
            .map(|o| o.expect("every batch sequence must be finalized"))
            .collect();
        let agg = aggregate_batch_metrics(&seqs);
        Ok(SharedPrefixBatchResult {
            seqs,
            shared_prefix_tokens: prefix_len,
            prefill_tokens: agg.prefill_tokens,
            prefix_cached_tokens: agg.prefix_cached_tokens.min(prefix_len),
            prefix_from_disk: agg.prefix_from_disk,
            prefill_secs: agg.prefill_secs,
            decode_secs: agg.decode_secs,
            native_batched: agg.native_batched,
            wave_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_wave_vram_estimate_scales_monotonically_with_dense_and_sparse_regimes() {
        let dense_1 = qwen4_wave_peak_vram_bytes(Qwen4Dims::EXP_125B, 1, 128, 512, 36, 12, false);
        let dense_8 = qwen4_wave_peak_vram_bytes(Qwen4Dims::EXP_125B, 8, 128, 512, 36, 12, false);
        let sparse_8 = qwen4_wave_peak_vram_bytes(Qwen4Dims::EXP_125B, 8, 128, 6144, 36, 12, true);
        let step_reserve_8 =
            Qwen35Ops::q4_flash_scratch_bytes(8) + 8 * VOCAB * 4 + 8 * 6144 * 2;
        assert!(dense_1 > 100 * 1024 * 1024 && dense_1 < 160 * 1024 * 1024);
        assert!(dense_8 > dense_1 * 6);
        assert!(dense_8 > step_reserve_8);
        assert!(sparse_8 > dense_8);
        let moe_8 = qwen4_wave_peak_vram_bytes(Qwen4Dims::MOE_35B, 8, 128, 512, 30, 10, false);
        assert!(moe_8 < dense_8, "35B-A3B wave footprint must be smaller than 125B");
    }

    #[test]
    fn effective_branch_max_tokens_matches_scalar_context_limit() {
        // max_ctx=8, prefix=6, suffix=1, requested=2 -> full prompt=7 -> permits only 1 output.
        assert_eq!(effective_branch_max_tokens(6, 1, 2, 8), 1);
        // max_ctx=8, prefix=6, suffix=2, requested=4 -> full prompt=8 -> permits 0 outputs cleanly.
        assert_eq!(effective_branch_max_tokens(6, 2, 4, 8), 0);
        // max_ctx=8, prefix=7, suffix=0, requested=2 -> full prompt=7 -> permits 1 output.
        assert_eq!(effective_branch_max_tokens(7, 0, 2, 8), 1);
        // Requested limit smaller than remaining context stays intact.
        assert_eq!(effective_branch_max_tokens(4, 1, 2, 8), 2);
    }
}
