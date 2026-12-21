//! Forward execution for Mistral 5 (`NemoChonk`):
//! - Prefill (`T` chunked tokens, grouped WMMA MXFP4 MoE waves)
//! - Decode & MTP verify (`T = 1..=4`, CUDA Driver Graphs, shortcut-MoE async router overlap,
//!   optional GDP conv/SSM snapshot capture for exact O(1) MTP rollback)
//! - 1-layer sequential MTP drafter (`depth = 3`, single-stream residual, BF16 DSA KV + FP8 indexer,
//!   dynamic `mtp.shortcut_moe` support for both Nano `true` and Flash `false`).

use super::config::{Mistral5Config, MixerKind};
use super::decode_graph;
use super::state::{DsaLayerState, GdpLayerState, MTP_MAX_VERIFY};
use super::weights::{BlockFfnWeights, BlockWeights, DsaWeights, GdpWeights, MixerWeights};
use super::Mistral5Engine;
use crate::vision::VisionEmbedSpan;
use m3tis_cache::{PF_RING_BUFS, PF_STAGE_SLOTS, PF_WAVE_SLOTS, TieredExpertPool};
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, Event, PinnedHostBuf, Stream};
use std::error::Error;
use std::ops::Range;
use std::sync::Arc;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const IDX_SCORE_BYTES_CAP: usize = 32 << 20; // 32 MiB -> 8M float scores
const IDX_AMAX_FLOOR: f32 = 0.0;

pub(super) struct Scratch {
    pub(super) positions: DeviceBuf,       // [max_rows] i32
    pub(super) streams: DeviceBuf,         // [max_rows, 3, dim] bf16
    pub(super) x_attn: DeviceBuf,          // [max_rows, dim] bf16
    pub(super) x_moe_pre: DeviceBuf,       // [max_rows, dim] bf16
    pub(super) x_shared: DeviceBuf,        // [max_rows, dim] bf16
    pub(super) y: DeviceBuf,               // [max_rows, dim] bf16
    pub(super) shared: DeviceBuf,          // [max_rows, dim] bf16
    pub(super) mtp_concat: DeviceBuf,      // [max_rows, 2 * dim] bf16
    pub(super) mtp_res: DeviceBuf,         // [max_rows, dim] bf16
    pub(super) mtp_emb: DeviceBuf,         // [max_rows, dim] bf16
    pub(super) mtp_h_in: DeviceBuf,        // [max_rows, dim] bf16 (untouched by run_mtp_rows)

    // GDP
    pub(super) gdp_qkv_in: DeviceBuf,      // [max_rows, conv_dim] bf16
    pub(super) gdp_qkv_act: DeviceBuf,     // [max_rows, conv_dim] bf16
    pub(super) gdp_gate: DeviceBuf,        // [max_rows, gdp_out_dim] bf16
    pub(super) gdp_o: DeviceBuf,           // [max_rows, gdp_out_dim] bf16
    pub(super) gdp_decay: DeviceBuf,       // [max_rows, gdp_n_v_heads] bf16
    pub(super) gdp_beta: DeviceBuf,        // [max_rows, gdp_n_v_heads * hh] bf16

    // DSA
    pub(super) dsa_q: DeviceBuf,           // [max_rows, n_heads * 256] bf16
    pub(super) dsa_k: DeviceBuf,           // [max_rows, 256] bf16
    pub(super) dsa_v: DeviceBuf,           // [max_rows, 256] bf16
    pub(super) dsa_attn: DeviceBuf,        // [max_rows, n_heads * 256] bf16
    pub(super) idx_q_norm: DeviceBuf,      // [max_rows, dim] bf16
    pub(super) idx_q_raw: DeviceBuf,       // [max_rows, max_dsa_heads * 128] bf16
    pub(super) idx_q_fp8: DeviceBuf,       // [max_rows, max_dsa_heads * 128] u8
    pub(super) idx_k_raw: DeviceBuf,       // [max_rows, 128] bf16
    pub(super) idx_w_raw: DeviceBuf,       // [max_rows, max_dsa_heads] bf16
    pub(super) idx_w_eff: DeviceBuf,       // [max_rows, max_dsa_heads] f32
    pub(super) idx_scores: Option<DeviceBuf>,
    pub(super) idx_score_elems: usize,
    pub(super) idx_indices: DeviceBuf,     // [max_rows, max_topk] i32
    pub(super) idx_lens: DeviceBuf,        // [max_rows] i32

    // Dense FFN & MoE
    pub(super) dense_ffn_mid: DeviceBuf,   // [max_rows, max(hidden_dim, shared_hidden)] bf16
    pub(super) latent_in: DeviceBuf,       // [max_rows, expert_latent] bf16
    pub(super) latent_out: DeviceBuf,      // [max_rows, expert_latent] bf16
    pub(super) router_logits: DeviceBuf,   // [max_rows, num_experts] f32
    pub(super) router_ids: DeviceBuf,      // [max_rows, topk] i32
    pub(super) router_weights: DeviceBuf,  // [max_rows, topk] f32
    pub(super) expert_slots: DeviceBuf,    // [max(max_rows * topk, num_experts)] i32
    pub(super) expert_half_ns: DeviceBuf,  // [max(max_rows * topk, num_experts)] i32
    pub(super) expert_offsets: DeviceBuf,  // [2 * num_experts + 16] i32
    pub(super) expert_counts: DeviceBuf,   // [num_experts] i32
    pub(super) expert_tokens: DeviceBuf,   // [max_rows * topk] i32
    pub(super) expert_weights: DeviceBuf,  // [max_rows * topk] f32
    pub(super) expert_inverse: DeviceBuf,  // [max_rows * topk] i32
    pub(super) expert_mid: DeviceBuf,      // [max_rows * topk, expert_hidden] bf16
    pub(super) expert_out: DeviceBuf,      // [max_rows * topk, expert_latent] bf16
    pub(super) decode_route_dots: DeviceBuf, // [MTP_MAX_VERIFY * topk, expert_latent] f32
    pub(super) decode_wave_slots: DeviceBuf, // [max_decode_waves * MTP_MAX_VERIFY * topk] i32

    // Output / sampling
    pub(super) verify_logits: DeviceBuf,   // [MTP_MAX_VERIFY, vocab_size] f32
    pub(super) filtered_logits: DeviceBuf, // [MTP_MAX_VERIFY, vocab_size] f32 (scratch for min_p so verify_logits/last_logits stay pristine)
    pub(super) greedy_id: DeviceBuf,       // [MTP_MAX_VERIFY] i32
}

impl Scratch {
    pub(super) fn new(
        ctx: &Arc<CudaContext>,
        cfg: &Mistral5Config,
        max_ctx: usize,
        max_rows: usize,
    ) -> Result<Self> {
        let a = |n: usize| ctx.alloc_device(n.max(4));
        let d = cfg.dim;
        let topk = cfg.num_experts_per_tok;
        let max_dsa_heads = cfg
            .dsa_n_heads
            .max(cfg.mtp.as_ref().map_or(0, |m| m.dsa_n_heads));
        let max_dsa_topk = cfg
            .dsa_topk
            .max(cfg.mtp.as_ref().map_or(0, |m| m.dsa_topk));
        let shared_h = cfg.expert_hidden_dim * cfg.num_shared_experts;
        let ffn_mid = cfg.hidden_dim.max(shared_h);
        let routes = max_rows * topk;

        let need_scores = max_ctx > cfg.dsa_topk
            || cfg.mtp.as_ref().is_some_and(|m| max_ctx > m.dsa_topk);
        let idx_score_elems = if need_scores {
            let cap_elems = IDX_SCORE_BYTES_CAP / 4;
            let min_decode = MTP_MAX_VERIFY * max_ctx;
            (max_rows * max_ctx).min(cap_elems.max(min_decode))
        } else {
            0
        };
        let idx_scores = need_scores
            .then(|| a(idx_score_elems * 4))
            .transpose()?;

        Ok(Self {
            positions: a(max_rows * 4)?,
            streams: a(max_rows * cfg.num_residuals * d * 2)?,
            x_attn: a(max_rows * d * 2)?,
            x_moe_pre: a(max_rows * d * 2)?,
            x_shared: a(max_rows * d * 2)?,
            y: a(max_rows * d * 2)?,
            shared: a(max_rows * d * 2)?,
            mtp_concat: a(max_rows * 2 * d * 2)?,
            mtp_res: a(max_rows * d * 2)?,
            mtp_emb: a(max_rows * d * 2)?,
            mtp_h_in: a(max_rows * d * 2)?,

            gdp_qkv_in: a(max_rows * cfg.gdp_conv_dim() * 2)?,
            gdp_qkv_act: a(max_rows * cfg.gdp_conv_dim() * 2)?,
            gdp_gate: a(max_rows * cfg.gdp_out_dim() * 2)?,
            gdp_o: a(max_rows * cfg.gdp_out_dim() * 2)?,
            gdp_decay: a(max_rows * cfg.gdp_n_v_heads * 2)?,
            gdp_beta: a(max_rows * cfg.gdp_n_v_heads * cfg.gdp_num_householder * 2)?,

            dsa_q: a(max_rows * cfg.n_heads * 256 * 2)?,
            dsa_k: a(max_rows * 256 * 2)?,
            dsa_v: a(max_rows * 256 * 2)?,
            dsa_attn: a(max_rows * cfg.n_heads * 256 * 2)?,
            idx_q_norm: a(max_rows * d * 2)?,
            idx_q_raw: a(max_rows * max_dsa_heads * 128 * 2)?,
            idx_q_fp8: a(max_rows * max_dsa_heads * 128)?,
            idx_k_raw: a(max_rows * 128 * 2)?,
            idx_w_raw: a(max_rows * max_dsa_heads * 2)?,
            idx_w_eff: a(max_rows * max_dsa_heads * 4)?,
            idx_scores,
            idx_score_elems,
            idx_indices: a(max_rows * max_dsa_topk * 4)?,
            idx_lens: a(max_rows * 4)?,

            dense_ffn_mid: a(max_rows * ffn_mid * 2)?,
            latent_in: a(max_rows * cfg.expert_latent_dim * 2)?,
            latent_out: a(max_rows * cfg.expert_latent_dim * 2)?,
            router_logits: a(max_rows * cfg.num_experts * 4)?,
            router_ids: a(routes * 4)?,
            router_weights: a(routes * 4)?,
            expert_slots: a(routes.max(cfg.num_experts) * 4)?,
            expert_half_ns: a(routes.max(cfg.num_experts) * 4)?,
            expert_offsets: a((2 * cfg.num_experts + 16) * 4)?,
            expert_counts: a(cfg.num_experts * 4)?,
            expert_tokens: a(routes * 4)?,
            expert_weights: a(routes * 4)?,
            expert_inverse: a(routes * 4)?,
            expert_mid: a(routes * cfg.expert_hidden_dim * 2)?,
            expert_out: a(routes * cfg.expert_latent_dim * 2)?,
            decode_route_dots: a(MTP_MAX_VERIFY * cfg.num_experts_per_tok * cfg.expert_latent_dim * 4)?,
            decode_wave_slots: a(
                (1 + (MTP_MAX_VERIFY * cfg.num_experts_per_tok).div_ceil(PF_WAVE_SLOTS))
                    * MTP_MAX_VERIFY
                    * cfg.num_experts_per_tok
                    * 4,
            )?,

            verify_logits: a(MTP_MAX_VERIFY * cfg.vocab_size * 4)?,
            filtered_logits: a(MTP_MAX_VERIFY * cfg.vocab_size * 4)?,
            greedy_id: a(MTP_MAX_VERIFY * 4)?,
        })
    }
}

pub(super) struct RouteIo {
    pub(super) ids: PinnedHostBuf,
    pub(super) weights: PinnedHostBuf,
    pub(super) slots: PinnedHostBuf,
    pub(super) wave_slots: PinnedHostBuf,
    pub(super) half_ns: PinnedHostBuf,
    pub(super) ready: Event,
    pub(super) recent: Vec<Vec<usize>>,
}

impl RouteIo {
    pub(super) fn new(
        ctx: &Arc<CudaContext>,
        max_rows: usize,
        topk: usize,
        pack_layers: usize,
    ) -> Result<Self> {
        let routes = (max_rows * topk).max(MTP_MAX_VERIFY * topk);
        let decode_routes = MTP_MAX_VERIFY * topk;
        let max_decode_waves = 1 + decode_routes.div_ceil(PF_WAVE_SLOTS);
        Ok(Self {
            ids: ctx.alloc_pinned(routes * 4)?,
            weights: ctx.alloc_pinned(routes * 4)?,
            slots: ctx.alloc_pinned(routes * 4)?,
            wave_slots: ctx.alloc_pinned(max_decode_waves * decode_routes * 4)?,
            half_ns: ctx.alloc_pinned(routes * 4)?,
            ready: ctx.event()?,
            recent: vec![Vec::new(); pack_layers],
        })
    }
}

fn upload_slice<T>(stream: &Stream, dst: &DeviceBuf, vals: &[T]) -> Result<()> {
    let bytes = std::mem::size_of_val(vals);
    if bytes == 0 {
        return Ok(());
    }
    if bytes > dst.len() {
        return Err(format!(
            "Mistral 5 upload of {bytes} bytes exceeds device buffer ({} bytes)",
            dst.len()
        )
        .into());
    }
    unsafe {
        stream.htod_async(dst.ptr(), vals.as_ptr() as *const u8, bytes)?;
    }
    stream.synchronize()?;
    Ok(())
}

impl Mistral5Engine {
    /// Gather BF16 token embeddings on host and splice any overlapping vision spans (only at
    /// positions where `tokens[t] == image_token_id`, leaving `[IMG_BREAK]`/`[IMG_END]` intact).
    pub(super) fn upload_embeddings(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        vision_spans: &[VisionEmbedSpan<'_>],
        dst: CuDevicePtr,
    ) -> Result<()> {
        let d = self.cfg.dim;
        self.weights.embed.gather_into(tokens, &mut self.host_emb)?;
        if !vision_spans.is_empty() {
            let img_tok = self
                .cfg
                .vision
                .as_ref()
                .map_or(10i32, |v| v.image_token_id as i32);
            let chunk_end = start_pos + tokens.len();
            for sp in vision_spans {
                let sp_end = sp.token_start + sp.token_len;
                let ov_start = start_pos.max(sp.token_start);
                let ov_end = chunk_end.min(sp_end);
                if ov_start >= ov_end {
                    continue;
                }
                for gpos in ov_start..ov_end {
                    let local_t = gpos - start_pos;
                    if tokens[local_t] == img_tok {
                        let vis_row = gpos - sp.token_start;
                        let src = vis_row * d;
                        let dst_off = local_t * d;
                        self.host_emb[dst_off..dst_off + d]
                            .copy_from_slice(&sp.embeds_bf16[src..src + d]);
                    }
                }
            }
        }
        let bytes = self.host_emb.len() * 2;
        unsafe {
            self.stream
                .htod_async(dst, self.host_emb.as_ptr() as *const u8, bytes)?;
        }
        self.stream.synchronize()?;
        Ok(())
    }

    /// Prefill `tokens` starting at `self.state.pos`, updating all trunk states + optional MTP KV/indexer
    /// (for aligned pairs `(tok[p+1], h[p])` across the prompt!).
    pub(crate) fn forward_prefill(
        &mut self,
        tokens: &[i32],
        vision_spans: &[VisionEmbedSpan<'_>],
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let end_total = self.state.pos + tokens.len();
        if end_total > self.state.max_ctx {
            return Err(format!(
                "Mistral 5 prompt length {end_total} exceeds max_ctx {}",
                self.state.max_ctx
            )
            .into());
        }

        let chunk = self.chunk_rows;
        let has_mtp = self.weights.mtp.is_some() && self.state.mtp.is_some();
        let mut cursor = 0usize;
        while cursor < tokens.len() {
            let n = chunk.min(tokens.len() - cursor);
            let slice = &tokens[cursor..cursor + n];
            let start_pos = self.state.pos;
            let is_last_chunk = cursor + n == tokens.len();

            // Run trunk chunk
            self.pool.pf_begin(&self.stream)?;
            let run = self.run_trunk_chunk(
                slice,
                start_pos,
                vision_spans,
                false,
                false,
                is_last_chunk,
            );
            if run.is_err() {
                let _ = self.pool.pf_reap_nvme_wave();
            }
            let drained = self.pool.pf_end();
            run?;
            drained?;

            // Save final token's `h_final` into `state.last_h` BEFORE MTP touches any scratch buffer.
            let d = self.cfg.dim;
            self.stream.dtod_async(
                self.state.last_h.ptr(),
                self.scratch.x_attn.at((n - 1) * d * 2),
                d * 2,
            )?;

            // MTP prefill catch-up: for each chunk of trunk outputs `h[start_pos..start_pos+n]`:
            // - If `start_pos > 0` and `mtp.pos == start_pos - 1`, pair `(emb(tok[start_pos]), prev_last_h)` at mtp pos `start_pos - 1`.
            // - For `i in 0..n-1`, pair `(emb(tok[start_pos + i + 1]), h[start_pos + i])` at mtp pos `start_pos + i`.
            // - Update `mtp.last_h = state.last_h` (`h[start_pos + n - 1]`).
            if has_mtp {
                let h_chunk_bytes = n * d * 2;
                self.stream.dtod_async(
                    self.scratch.mtp_h_in.ptr(),
                    self.scratch.x_attn.ptr(),
                    h_chunk_bytes,
                )?;

                let mtp_pos = self.state.mtp.as_ref().unwrap().pos;
                if start_pos > 0 && mtp_pos == start_pos - 1 {
                    self.upload_embeddings(
                        &slice[..1],
                        start_pos,
                        vision_spans,
                        self.scratch.mtp_emb.ptr(),
                    )?;
                    let prev_h = self.state.mtp.as_ref().unwrap().last_h.ptr();
                    self.run_mtp_rows(1, start_pos - 1, self.scratch.mtp_emb.ptr(), prev_h, false)?;
                }
                if n > 1 && self.state.mtp.as_ref().unwrap().pos == start_pos {
                    self.upload_embeddings(
                        &slice[1..n],
                        start_pos + 1,
                        vision_spans,
                        self.scratch.mtp_emb.ptr(),
                    )?;
                    self.run_mtp_rows(
                        n - 1,
                        start_pos,
                        self.scratch.mtp_emb.ptr(),
                        self.scratch.mtp_h_in.ptr(),
                        false,
                    )?;
                }
                let dst_last_h = self.state.mtp.as_ref().unwrap().last_h.ptr();
                self.stream
                    .dtod_async(dst_last_h, self.state.last_h.ptr(), d * 2)?;
            }

            self.state.pos += n;
            self.state.prefix_tokens.extend_from_slice(slice);
            cursor += n;
        }
        self.state.has_logits = true;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Decode / verify `1..=MTP_MAX_VERIFY` rows starting at `self.state.pos`.
    /// When `rows > 1 && capture_gdp_snaps`, captures post-row-t GDP conv & SSM snapshots so the
    /// caller can roll back cleanly to any accepted prefix `0..rows-1` in O(1).
    /// Logits for all `rows` tokens are written into `scratch.verify_logits[0..rows]`, and
    /// `h_final[0..rows]` are copied into `state.mtp.verify_h` (if MTP enabled) + `state.last_h` for row `rows - 1`.
    pub(crate) fn forward_decode_rows(
        &mut self,
        tokens: &[i32],
        capture_gdp_snaps: bool,
    ) -> Result<()> {
        let rows = tokens.len();
        if !(1..=MTP_MAX_VERIFY).contains(&rows) {
            return Err(format!("Mistral 5 decode requires 1..={MTP_MAX_VERIFY} rows, got {rows}").into());
        }
        let start_pos = self.state.pos;
        if start_pos + rows > self.state.max_ctx {
            return Err(format!(
                "Mistral 5 context overflow: {} + {rows} > {}",
                start_pos, self.state.max_ctx
            )
            .into());
        }
        self.run_trunk_chunk(tokens, start_pos, &[], true, capture_gdp_snaps, true)?;
        let d = self.cfg.dim;
        if let Some(m) = &self.state.mtp {
            self.stream
                .dtod_async(m.verify_h.ptr(), self.scratch.x_attn.ptr(), rows * d * 2)?;
        }
        self.stream.dtod_async(
            self.state.last_h.ptr(),
            self.scratch.x_attn.at((rows - 1) * d * 2),
            d * 2,
        )?;
        // Copy row `rows - 1` logits into `state.last_logits`
        let v = self.cfg.vocab_size;
        self.stream.dtod_async(
            self.state.last_logits.ptr(),
            self.scratch.verify_logits.at((rows - 1) * v * 4),
            v * 4,
        )?;
        Ok(())
    }

    /// Run `1..=chunk_rows` rows through the MTP layer (used for prefill catch-up, drafting, and commit).
    /// `emb_ptr`: `[rows, dim]` BF16, `h_ptr`: `[rows, dim]` BF16.
    /// Outputs post-`mtp_norm` hidden states in `scratch.x_attn[0..rows, dim]` BF16, and if
    /// `compute_logits` is true, computes FP32 logits for row `rows - 1` into `scratch.verify_logits[0]`.
    pub(crate) fn run_mtp_rows(
        &mut self,
        rows: usize,
        start_pos: usize,
        emb_ptr: CuDevicePtr,
        h_ptr: CuDevicePtr,
        compute_logits: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let Some(mc) = self.cfg.mtp.clone() else {
            return Ok(());
        };
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let pos_vals: Vec<i32> = (start_pos..start_pos + rows).map(|p| p as i32).collect();
        upload_slice(&self.stream, &self.scratch.positions, &pos_vals)?;

        // 1. [norm_e(emb), norm_h(h)] -> mtp_linear -> residual
        {
            let mtp_w = self.weights.mtp.as_ref().ok_or("missing MTP weights")?;
            self.ops.mtp_concat_norm(
                &self.stream,
                emb_ptr,
                h_ptr,
                mtp_w.norm_e.ptr(),
                mtp_w.norm_h.ptr(),
                self.scratch.mtp_concat.ptr(),
                rows,
                d,
                eps,
            )?;
            mtp_w.mtp_linear.project(
                &self.stream,
                &self.linear,
                self.scratch.mtp_concat.ptr(),
                2 * d,
                self.scratch.mtp_res.ptr(),
                d,
                rows,
                false,
            )?;
        }

        let end = start_pos + rows;
        let use_decode_moe = rows <= MTP_MAX_VERIFY;

        // 2. Single-stream MTP decoder layer(s)
        let n_layers = self.weights.mtp.as_ref().unwrap().layers.len();
        for layer_idx in 0..n_layers {
            // Attention norm: normed_attn = rmsnorm(mtp_res, attn_norm)
            {
                let mtp_w = self.weights.mtp.as_ref().unwrap();
                let lw = &mtp_w.layers[layer_idx];
                self.glm.rmsnorm_bf16(
                    &self.stream,
                    self.scratch.mtp_res.ptr(),
                    d,
                    lw.attn_norm.ptr(),
                    self.scratch.x_attn.ptr(),
                    d,
                    rows,
                    d,
                    eps,
                )?;
                // If shortcut_moe, compute `x_moe_pre = rmsnorm(mtp_res, shortcut_pre_norm)` BEFORE attn updates `mtp_res`!
                if let Some(moe) = &lw.moe
                    && let Some(snorm) = &moe.shortcut_pre_norm
                {
                    self.glm.rmsnorm_bf16(
                        &self.stream,
                        self.scratch.mtp_res.ptr(),
                        d,
                        snorm.ptr(),
                        self.scratch.x_moe_pre.ptr(),
                        d,
                        rows,
                        d,
                        eps,
                    )?;
                }
            }

            // DSA attention (with MTP's own DSA state)
            let dsa_cap = if end > mc.dsa_topk {
                end.min(self.state.max_ctx)
            } else {
                0
            };
            {
                let mtp_w = self.weights.mtp.as_ref().unwrap();
                let lw = &mtp_w.layers[layer_idx];
                let dsa_st = &self.state.mtp.as_ref().unwrap().dsa;
                Self::run_dsa_inner(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    &self.scratch,
                    &lw.dsa,
                    dsa_st,
                    self.cfg.dim,
                    self.cfg.n_heads,
                    mc.dsa_n_heads,
                    mc.dsa_topk,
                    mc.dsa_norm_eps,
                    self.state.max_ctx,
                    rows,
                    dsa_cap,
                )?;
            }

            // residual += attn_out, normed_ffn = rmsnorm(residual, ffn_norm)
            {
                let mtp_w = self.weights.mtp.as_ref().unwrap();
                let lw = &mtp_w.layers[layer_idx];
                self.ops.add_rmsnorm_bf16(
                    &self.stream,
                    self.scratch.mtp_res.ptr(),
                    self.scratch.y.ptr(),
                    lw.ffn_norm.ptr(),
                    self.scratch.x_shared.ptr(),
                    rows,
                    d,
                    eps,
                )?;
            }

            // FFN / MoE
            let is_moe = self.weights.mtp.as_ref().unwrap().layers[layer_idx]
                .moe
                .is_some();
            if is_moe {
                let has_shortcut = self.weights.mtp.as_ref().unwrap().layers[layer_idx]
                    .moe
                    .as_ref()
                    .unwrap()
                    .shortcut_pre_norm
                    .is_some();
                let routed_in_ptr = if has_shortcut {
                    self.scratch.x_moe_pre.ptr()
                } else {
                    self.scratch.x_shared.ptr()
                };
                if !use_decode_moe {
                    self.pool.pf_begin(&self.stream)?;
                }
                let run = self.run_mtp_moe(layer_idx, routed_in_ptr, rows, use_decode_moe);
                if !use_decode_moe {
                    if run.is_err() {
                        let _ = self.pool.pf_reap_nvme_wave();
                    }
                    let drained = self.pool.pf_end();
                    run?;
                    drained?;
                } else {
                    run?;
                }
                // `scratch.y` = routed_out, `scratch.shared` = shared_out -> mtp_res += routed_out + shared_out
                self.ops.add_bf16(
                    &self.stream,
                    self.scratch.y.ptr(),
                    self.scratch.shared.ptr(),
                    self.scratch.y.ptr(),
                    rows * d,
                )?;
                self.ops.add_bf16(
                    &self.stream,
                    self.scratch.mtp_res.ptr(),
                    self.scratch.y.ptr(),
                    self.scratch.mtp_res.ptr(),
                    rows * d,
                )?;
            } else {
                let mtp_w = self.weights.mtp.as_ref().unwrap();
                let ffn = mtp_w.layers[layer_idx]
                    .dense_ffn
                    .as_ref()
                    .ok_or("missing MTP dense FFN")?;
                let ffn_h = ffn.w1.n();
                ffn.w1.project(
                    &self.stream,
                    &self.linear,
                    self.scratch.x_shared.ptr(),
                    d,
                    self.scratch.dense_ffn_mid.ptr(),
                    ffn_h,
                    rows,
                    false,
                )?;
                self.ops.clamped_relu2_bf16(
                    &self.stream,
                    self.scratch.dense_ffn_mid.ptr(),
                    self.scratch.dense_ffn_mid.ptr(),
                    rows * ffn_h,
                    self.cfg.clamp_scale,
                )?;
                ffn.w2.project(
                    &self.stream,
                    &self.linear,
                    self.scratch.dense_ffn_mid.ptr(),
                    ffn_h,
                    self.scratch.y.ptr(),
                    d,
                    rows,
                    false,
                )?;
                self.ops.add_bf16(
                    &self.stream,
                    self.scratch.mtp_res.ptr(),
                    self.scratch.y.ptr(),
                    self.scratch.mtp_res.ptr(),
                    rows * d,
                )?;
            }
        }

        // 3. Final MTP RMSNorm -> `scratch.x_attn`
        {
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            self.glm.rmsnorm_bf16(
                &self.stream,
                self.scratch.mtp_res.ptr(),
                d,
                mtp_w.final_norm.ptr(),
                self.scratch.x_attn.ptr(),
                d,
                rows,
                d,
                eps,
            )?;
        }

        if compute_logits {
            self.weights.head.project(
                &self.stream,
                &self.linear,
                self.scratch.x_attn.at((rows - 1) * d * 2),
                self.scratch.verify_logits.ptr(),
                1,
                d,
                self.cfg.vocab_size,
            )?;
        }

        if let Some(m) = &mut self.state.mtp {
            m.pos = start_pos + rows;
        }
        Ok(())
    }

    fn run_mtp_moe(
        &mut self,
        layer_idx: usize,
        routed_in_ptr: CuDevicePtr,
        rows: usize,
        use_decode_moe: bool,
    ) -> Result<()> {
        let d = self.cfg.dim;
        let lat = self.cfg.expert_latent_dim;
        let num_experts = self.cfg.num_experts;
        let topk = self.cfg.num_experts_per_tok;

        // Compute router + down_proj + shared_experts
        let pack_layer = {
            let moe = self.weights.mtp.as_ref().unwrap().layers[layer_idx]
                .moe
                .as_ref()
                .unwrap();
            let shared_h = moe.shared_w1.n();
            self.linear.linear_bf16(
                &self.stream,
                routed_in_ptr,
                d,
                moe.gate.ptr(),
                self.scratch.router_logits.ptr(),
                num_experts,
                rows,
                num_experts,
                d,
                true,
            )?;
            self.ops.router_topk(
                &self.stream,
                self.scratch.router_logits.ptr(),
                moe.router_biases.ptr(),
                self.scratch.router_ids.ptr(),
                self.scratch.router_weights.ptr(),
                rows,
                num_experts,
                topk,
                self.cfg.routed_scale,
                self.cfg.router_bias_on_logits,
            )?;
            let routes = rows * topk;
            unsafe {
                self.stream.dtoh_async(
                    self.route_io.ids.as_mut_ptr(),
                    self.scratch.router_ids.ptr(),
                    routes * 4,
                )?;
                self.stream.dtoh_async(
                    self.route_io.weights.as_mut_ptr(),
                    self.scratch.router_weights.ptr(),
                    routes * 4,
                )?;
            }
            self.route_io.ready.record(&self.stream)?;
            moe.down_proj.project(
                &self.stream,
                &self.linear,
                routed_in_ptr,
                d,
                self.scratch.latent_in.ptr(),
                lat,
                rows,
                false,
            )?;
            moe.shared_w1.project(
                &self.stream,
                &self.linear,
                self.scratch.x_shared.ptr(),
                d,
                self.scratch.dense_ffn_mid.ptr(),
                shared_h,
                rows,
                false,
            )?;
            self.ops.clamped_relu2_bf16(
                &self.stream,
                self.scratch.dense_ffn_mid.ptr(),
                self.scratch.dense_ffn_mid.ptr(),
                rows * shared_h,
                self.cfg.clamp_scale,
            )?;
            moe.shared_w2.project(
                &self.stream,
                &self.linear,
                self.scratch.dense_ffn_mid.ptr(),
                shared_h,
                self.scratch.shared.ptr(),
                d,
                rows,
                false,
            )?;
            moe.pack_layer
        };

        self.route_io.ready.synchronize()?;
        self.dispatch_mxfp4_experts(pack_layer, rows, use_decode_moe, None)?;

        let moe = self.weights.mtp.as_ref().unwrap().layers[layer_idx]
            .moe
            .as_ref()
            .unwrap();
        self.glm.rmsnorm_bf16(
            &self.stream,
            self.scratch.latent_out.ptr(),
            lat,
            moe.routed_norm.ptr(),
            self.scratch.latent_out.ptr(),
            lat,
            rows,
            lat,
            self.cfg.norm_eps,
        )?;
        moe.up_proj.project(
            &self.stream,
            &self.linear,
            self.scratch.latent_out.ptr(),
            lat,
            self.scratch.y.ptr(),
            d,
            rows,
            false,
        )?;
        Ok(())
    }

    /// Execute the full Mistral 5 trunk over `tokens` starting at `start_pos`.
    /// Post-norm final hidden states `[rows, dim]` BF16 are written to `scratch.x_attn`.
    /// If `compute_logits` is true:
    /// - For `decode == true`: writes `[rows, vocab]` FP32 into `scratch.verify_logits`.
    /// - For `decode == false`: writes `[1, vocab]` FP32 for row `rows - 1` into `state.last_logits`.
    fn run_trunk_chunk(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        vision_spans: &[VisionEmbedSpan<'_>],
        decode: bool,
        capture_gdp_snaps: bool,
        compute_logits: bool,
    ) -> Result<()> {
        let rows = tokens.len();
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let end = start_pos + rows;
        let pos_vals: Vec<i32> = (start_pos..end).map(|p| p as i32).collect();
        upload_slice(&self.stream, &self.scratch.positions, &pos_vals)?;
        self.upload_embeddings(tokens, start_pos, vision_spans, self.scratch.x_attn.ptr())?;
        self.ops.wide_init(
            &self.stream,
            self.scratch.x_attn.ptr(),
            self.scratch.streams.ptr(),
            rows,
            d,
            self.cfg.num_residuals,
        )?;

        let trace_layers = std::env::var("M3TIS_MISTRAL5_TRACE_LAYERS").as_deref() == Ok("1");
        let n_blocks = self.weights.blocks.len();
        for block_idx in 0..n_blocks {
            let spec = self.weights.blocks[block_idx].spec;
            let is_moe = matches!(self.weights.blocks[block_idx].ffn, BlockFfnWeights::Moe { .. });
            let is_dense =
                matches!(self.weights.blocks[block_idx].ffn, BlockFfnWeights::Dense { .. });

            // Prepare CUDA graph slot for decode (`rows <= MTP_MAX_VERIFY`, no layer tracing/REAP)
            let use_graph = decode && !trace_layers && self.reap_profile.is_none();
            let dsa_cap = if matches!(spec.mixer, MixerKind::Dsa { .. }) {
                if use_graph {
                    if let Some(bg) = self.decode_graphs.block(rows, block_idx) {
                        bg.sync_dsa_cap(end, self.cfg.dsa_topk, self.state.max_ctx)
                    } else if end > self.cfg.dsa_topk {
                        end.min(self.state.max_ctx)
                    } else {
                        0
                    }
                } else if end > self.cfg.dsa_topk {
                    end.min(self.state.max_ctx)
                } else {
                    0
                }
            } else {
                0
            };
            if use_graph
                && matches!(spec.mixer, MixerKind::Gdp { .. })
                && let Some(bg) = self.decode_graphs.block(rows, block_idx)
            {
                bg.sync_snap_mode(capture_gdp_snaps);
            }

            if is_moe {
                self.run_moe_block(block_idx, rows, decode, use_graph, dsa_cap, capture_gdp_snaps)?;
            } else if is_dense {
                self.run_dense_block(
                    block_idx,
                    rows,
                    use_graph,
                    dsa_cap,
                    capture_gdp_snaps,
                )?;
            } else {
                self.run_mixer_only_block(
                    block_idx,
                    rows,
                    use_graph,
                    dsa_cap,
                    capture_gdp_snaps,
                )?;
            }

            if trace_layers {
                self.stream.synchronize()?;
                let ns = self.cfg.num_residuals;
                let mut tmp = vec![0u16; ns * d];
                let off = ((rows - 1) * ns) * d * 2;
                unsafe {
                    self.stream.dtoh_async(
                        tmp.as_mut_ptr() as *mut u8,
                        self.scratch.streams.at(off),
                        ns * d * 2,
                    )?;
                }
                self.stream.synchronize()?;
                let first4: Vec<f32> = tmp[..4]
                    .iter()
                    .map(|&b| f32::from_bits(u32::from(b) << 16))
                    .collect();
                let s_rms: Vec<f32> = (0..ns)
                    .map(|s| {
                        (tmp[s * d..(s + 1) * d]
                            .iter()
                            .map(|&b| {
                                let v = f32::from_bits(u32::from(b) << 16);
                                v * v
                            })
                            .sum::<f32>()
                            / d as f32)
                            .sqrt()
                    })
                    .collect();
                eprintln!(
                    "[m5-trace] block={block_idx:2} slot={:2} s0_rms={:.6} streams_rms={s_rms:.6?} s0[:4]={first4:?}",
                    spec.mixer_slot, s_rms[0]
                );
            }
        }

        if let Some(ref mut prof) = self.reap_profile {
            prof.add_tokens(rows as u64);
        }

        // Final wide_residual_readout + norm -> `scratch.x_attn[0..rows, dim]`
        self.ops.wide_read_norm(
            &self.stream,
            self.scratch.streams.ptr(),
            self.weights.readout_logit.ptr(),
            self.weights.final_norm.ptr(),
            self.scratch.x_attn.ptr(),
            rows,
            d,
            self.cfg.num_residuals,
            eps,
        )?;

        if compute_logits {
            if decode {
                self.weights.head.project(
                    &self.stream,
                    &self.linear,
                    self.scratch.x_attn.ptr(),
                    self.scratch.verify_logits.ptr(),
                    rows,
                    d,
                    self.cfg.vocab_size,
                )?;
            } else {
                self.weights.head.project(
                    &self.stream,
                    &self.linear,
                    self.scratch.x_attn.at((rows - 1) * d * 2),
                    self.state.last_logits.ptr(),
                    1,
                    d,
                    self.cfg.vocab_size,
                )?;
            }
        }

        Ok(())
    }

    fn run_mixer_only_block(
        &mut self,
        block_idx: usize,
        rows: usize,
        use_graph: bool,
        dsa_cap: usize,
        capture_gdp_snaps: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let ops = &self.ops;
        let linear = &self.linear;
        let stream = &self.stream;
        let scratch = &self.scratch;
        let block = &self.weights.blocks[block_idx];
        let state = &self.state;
        let graph = use_graph
            .then(|| self.decode_graphs.block(rows, block_idx))
            .flatten()
            .map(|b| &mut b.mixer);

        decode_graph::launch(graph, stream, || {
            ops.wide_read_norm(
                stream,
                scratch.streams.ptr(),
                block.attn_conn.read_logit.ptr(),
                block.attn_norm.ptr(),
                scratch.x_attn.ptr(),
                rows,
                cfg.dim,
                cfg.num_residuals,
                cfg.norm_eps,
            )?;
            Self::run_mixer_inner(
                ops,
                linear,
                stream,
                scratch,
                block,
                state,
                cfg,
                rows,
                dsa_cap,
                capture_gdp_snaps,
            )?;
            ops.wide_write(
                stream,
                scratch.streams.ptr(),
                scratch.y.ptr(),
                0,
                block.attn_conn.write_logit.ptr(),
                block.attn_conn.retention_logit.ptr(),
                rows,
                cfg.dim,
                cfg.num_residuals,
                cfg.wide_max_forget,
            )?;
            Ok(())
        })
    }

    fn run_dense_block(
        &mut self,
        block_idx: usize,
        rows: usize,
        use_graph: bool,
        dsa_cap: usize,
        capture_gdp_snaps: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let ops = &self.ops;
        let linear = &self.linear;
        let stream = &self.stream;
        let scratch = &self.scratch;
        let block = &self.weights.blocks[block_idx];
        let state = &self.state;
        let graph = use_graph
            .then(|| self.decode_graphs.block(rows, block_idx))
            .flatten()
            .map(|b| &mut b.dense_ffn);

        decode_graph::launch(graph, stream, || {
            ops.wide_read_norm(
                stream,
                scratch.streams.ptr(),
                block.attn_conn.read_logit.ptr(),
                block.attn_norm.ptr(),
                scratch.x_attn.ptr(),
                rows,
                cfg.dim,
                cfg.num_residuals,
                cfg.norm_eps,
            )?;
            Self::run_mixer_inner(
                ops,
                linear,
                stream,
                scratch,
                block,
                state,
                cfg,
                rows,
                dsa_cap,
                capture_gdp_snaps,
            )?;
            ops.wide_write(
                stream,
                scratch.streams.ptr(),
                scratch.y.ptr(),
                0,
                block.attn_conn.write_logit.ptr(),
                block.attn_conn.retention_logit.ptr(),
                rows,
                cfg.dim,
                cfg.num_residuals,
                cfg.wide_max_forget,
            )?;
            let BlockFfnWeights::Dense { norm, conn, ffn } = &block.ffn else {
                unreachable!()
            };
            ops.wide_read_norm(
                stream,
                scratch.streams.ptr(),
                conn.read_logit.ptr(),
                norm.ptr(),
                scratch.x_shared.ptr(),
                rows,
                cfg.dim,
                cfg.num_residuals,
                cfg.norm_eps,
            )?;
            let ffn_h = ffn.w1.n();
            ffn.w1.project(
                stream,
                linear,
                scratch.x_shared.ptr(),
                cfg.dim,
                scratch.dense_ffn_mid.ptr(),
                ffn_h,
                rows,
                false,
            )?;
            ops.clamped_relu2_bf16(
                stream,
                scratch.dense_ffn_mid.ptr(),
                scratch.dense_ffn_mid.ptr(),
                rows * ffn_h,
                cfg.clamp_scale,
            )?;
            ffn.w2.project(
                stream,
                linear,
                scratch.dense_ffn_mid.ptr(),
                ffn_h,
                scratch.y.ptr(),
                cfg.dim,
                rows,
                false,
            )?;
            ops.wide_write(
                stream,
                scratch.streams.ptr(),
                scratch.y.ptr(),
                0,
                conn.write_logit.ptr(),
                conn.retention_logit.ptr(),
                rows,
                cfg.dim,
                cfg.num_residuals,
                cfg.wide_max_forget,
            )?;
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_block(
        &mut self,
        block_idx: usize,
        rows: usize,
        decode: bool,
        use_graph: bool,
        dsa_cap: usize,
        capture_gdp_snaps: bool,
    ) -> Result<()> {
        let topk = self.cfg.num_experts_per_tok;
        let routes = rows * topk;

        // Phase 1 (Graphable): wide_read2_norm + gate + router_topk + down_proj + mixer + wide_write(attn) + wide_read_norm(ffn)
        let pack_layer = {
            let cfg = &self.cfg;
            let ops = &self.ops;
            let linear = &self.linear;
            let stream = &self.stream;
            let scratch = &self.scratch;
            let block = &self.weights.blocks[block_idx];
            let state = &self.state;
            let BlockFfnWeights::Moe { norm, conn, moe } = &block.ffn else {
                unreachable!()
            };
            let graph = use_graph
                .then(|| self.decode_graphs.block(rows, block_idx))
                .flatten()
                .map(|b| &mut b.mixer);

            decode_graph::launch(graph, stream, || {
                let s_read = moe
                    .shortcut_reader_logit
                    .as_ref()
                    .ok_or("missing trunk shortcut_moe_reader")?;
                let s_norm = moe
                    .shortcut_pre_norm
                    .as_ref()
                    .ok_or("missing trunk shortcut_moe_pre_norm")?;
                ops.wide_read2_norm(
                    stream,
                    scratch.streams.ptr(),
                    block.attn_conn.read_logit.ptr(),
                    block.attn_norm.ptr(),
                    scratch.x_attn.ptr(),
                    s_read.ptr(),
                    s_norm.ptr(),
                    scratch.x_moe_pre.ptr(),
                    rows,
                    cfg.dim,
                    cfg.num_residuals,
                    cfg.norm_eps,
                )?;
                // Compute router immediately from pre-mixer shortcut state
                linear.linear_bf16(
                    stream,
                    scratch.x_moe_pre.ptr(),
                    cfg.dim,
                    moe.gate.ptr(),
                    scratch.router_logits.ptr(),
                    cfg.num_experts,
                    rows,
                    cfg.num_experts,
                    cfg.dim,
                    true,
                )?;
                ops.router_topk(
                    stream,
                    scratch.router_logits.ptr(),
                    moe.router_biases.ptr(),
                    scratch.router_ids.ptr(),
                    scratch.router_weights.ptr(),
                    rows,
                    cfg.num_experts,
                    topk,
                    cfg.routed_scale,
                    cfg.router_bias_on_logits,
                )?;
                moe.down_proj.project(
                    stream,
                    linear,
                    scratch.x_moe_pre.ptr(),
                    cfg.dim,
                    scratch.latent_in.ptr(),
                    cfg.expert_latent_dim,
                    rows,
                    false,
                )?;
                Self::run_mixer_inner(
                    ops,
                    linear,
                    stream,
                    scratch,
                    block,
                    state,
                    cfg,
                    rows,
                    dsa_cap,
                    capture_gdp_snaps,
                )?;
                ops.wide_write(
                    stream,
                    scratch.streams.ptr(),
                    scratch.y.ptr(),
                    0,
                    block.attn_conn.write_logit.ptr(),
                    block.attn_conn.retention_logit.ptr(),
                    rows,
                    cfg.dim,
                    cfg.num_residuals,
                    cfg.wide_max_forget,
                )?;
                ops.wide_read_norm(
                    stream,
                    scratch.streams.ptr(),
                    conn.read_logit.ptr(),
                    norm.ptr(),
                    scratch.x_shared.ptr(),
                    rows,
                    cfg.dim,
                    cfg.num_residuals,
                    cfg.norm_eps,
                )?;
                Ok(())
            })?;
            moe.pack_layer
        };

        // Async DtoH router IDs/weights, then enqueue shared_experts while host syncs router + demands experts!
        unsafe {
            self.stream.dtoh_async(
                self.route_io.ids.as_mut_ptr(),
                self.scratch.router_ids.ptr(),
                routes * 4,
            )?;
            self.stream.dtoh_async(
                self.route_io.weights.as_mut_ptr(),
                self.scratch.router_weights.ptr(),
                routes * 4,
            )?;
        }
        self.route_io.ready.record(&self.stream)?;

        // Enqueue shared experts BEFORE syncing `route_io.ready` -> overlaps PCIe DtoH + CPU cache/NVMe demand!
        {
            let BlockFfnWeights::Moe { moe, .. } = &self.weights.blocks[block_idx].ffn else {
                unreachable!()
            };
            let shared_h = moe.shared_w1.n();
            moe.shared_w1.project(
                &self.stream,
                &self.linear,
                self.scratch.x_shared.ptr(),
                self.cfg.dim,
                self.scratch.dense_ffn_mid.ptr(),
                shared_h,
                rows,
                false,
            )?;
            self.ops.clamped_relu2_bf16(
                &self.stream,
                self.scratch.dense_ffn_mid.ptr(),
                self.scratch.dense_ffn_mid.ptr(),
                rows * shared_h,
                self.cfg.clamp_scale,
            )?;
            moe.shared_w2.project(
                &self.stream,
                &self.linear,
                self.scratch.dense_ffn_mid.ptr(),
                shared_h,
                self.scratch.shared.ptr(),
                self.cfg.dim,
                rows,
                false,
            )?;
        }

        self.route_io.ready.synchronize()?;

        // Next MoE pack layer for speculative prefetch
        let next_pack_layer = (pack_layer + 1 < self.cfg.num_moe_layers).then_some(pack_layer + 1);

        // Phase 2: MXFP4 routed experts + epilogue (`routed_norm -> up_proj -> wide_write(y + shared)`)
        if decode {
            let _used_fast_demand =
                self.dispatch_mxfp4_experts(pack_layer, rows, true, next_pack_layer)?;
            let tail_graph = use_graph
                .then(|| self.decode_graphs.block(rows, block_idx))
                .flatten();
            let cfg = &self.cfg;
            let ops = &self.ops;
            let glm = &self.glm;
            let linear = &self.linear;
            let stream = &self.stream;
            let scratch = &self.scratch;
            let BlockFfnWeights::Moe { conn, moe, .. } = &self.weights.blocks[block_idx].ffn
            else {
                unreachable!()
            };
            decode_graph::launch(tail_graph.map(|b| &mut b.moe_tail), stream, || {
                glm.rmsnorm_bf16(
                    stream,
                    scratch.latent_out.ptr(),
                    cfg.expert_latent_dim,
                    moe.routed_norm.ptr(),
                    scratch.latent_out.ptr(),
                    cfg.expert_latent_dim,
                    rows,
                    cfg.expert_latent_dim,
                    cfg.norm_eps,
                )?;
                moe.up_proj.project(
                    stream,
                    linear,
                    scratch.latent_out.ptr(),
                    cfg.expert_latent_dim,
                    scratch.y.ptr(),
                    cfg.dim,
                    rows,
                    false,
                )?;
                ops.wide_write(
                    stream,
                    scratch.streams.ptr(),
                    scratch.y.ptr(),
                    scratch.shared.ptr(),
                    conn.write_logit.ptr(),
                    conn.retention_logit.ptr(),
                    rows,
                    cfg.dim,
                    cfg.num_residuals,
                    cfg.wide_max_forget,
                )?;
                Ok(())
            })?;
        } else {
            self.dispatch_mxfp4_experts(pack_layer, rows, false, None)?;
            let BlockFfnWeights::Moe { conn, moe, .. } = &self.weights.blocks[block_idx].ffn
            else {
                unreachable!()
            };
            self.glm.rmsnorm_bf16(
                &self.stream,
                self.scratch.latent_out.ptr(),
                self.cfg.expert_latent_dim,
                moe.routed_norm.ptr(),
                self.scratch.latent_out.ptr(),
                self.cfg.expert_latent_dim,
                rows,
                self.cfg.expert_latent_dim,
                self.cfg.norm_eps,
            )?;
            moe.up_proj.project(
                &self.stream,
                &self.linear,
                self.scratch.latent_out.ptr(),
                self.cfg.expert_latent_dim,
                self.scratch.y.ptr(),
                self.cfg.dim,
                rows,
                false,
            )?;
            self.ops.wide_write(
                &self.stream,
                self.scratch.streams.ptr(),
                self.scratch.y.ptr(),
                self.scratch.shared.ptr(),
                conn.write_logit.ptr(),
                conn.retention_logit.ptr(),
                rows,
                self.cfg.dim,
                self.cfg.num_residuals,
                self.cfg.wide_max_forget,
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mixer_inner(
        ops: &m3tis_cuda::mistral5_ops::Mistral5Ops,
        linear: &m3tis_cuda::linear::LinearKernels,
        stream: &Stream,
        s: &Scratch,
        block: &BlockWeights,
        state: &super::state::Mistral5State,
        cfg: &Mistral5Config,
        rows: usize,
        dsa_cap: usize,
        capture_gdp_snaps: bool,
    ) -> Result<()> {
        match (&block.mixer, block.spec.mixer) {
            (MixerWeights::Gdp(w), MixerKind::Gdp { gdp_idx }) => {
                Self::run_gdp_inner(
                    ops,
                    linear,
                    stream,
                    s,
                    w,
                    &state.gdp_layers[gdp_idx],
                    cfg,
                    rows,
                    capture_gdp_snaps,
                )
            }
            (MixerWeights::Dsa(w), MixerKind::Dsa { dsa_idx }) => {
                Self::run_dsa_inner(
                    ops,
                    linear,
                    stream,
                    s,
                    w,
                    &state.dsa_layers[dsa_idx],
                    cfg.dim,
                    cfg.n_heads,
                    cfg.dsa_n_heads,
                    cfg.dsa_topk,
                    cfg.dsa_norm_eps,
                    state.max_ctx,
                    rows,
                    dsa_cap,
                )
            }
            _ => unreachable!("mixer weight / spec kind mismatch"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gdp_inner(
        ops: &m3tis_cuda::mistral5_ops::Mistral5Ops,
        linear: &m3tis_cuda::linear::LinearKernels,
        stream: &Stream,
        s: &Scratch,
        w: &GdpWeights,
        st: &GdpLayerState,
        cfg: &Mistral5Config,
        rows: usize,
        capture_snaps: bool,
    ) -> Result<()> {
        let d = cfg.dim;
        let conv_dim = cfg.gdp_conv_dim();
        let nh = cfg.gdp_n_v_heads;
        let hh = cfg.gdp_num_householder;
        let out_dim = cfg.gdp_out_dim();

        // 1. QKV + wo_gate + decay/beta projections from `s.x_attn`
        w.wqkv.project(
            stream,
            linear,
            s.x_attn.ptr(),
            d,
            s.gdp_qkv_in.ptr(),
            conv_dim,
            rows,
            false,
        )?;
        w.wo_gate.project(
            stream,
            linear,
            s.x_attn.ptr(),
            d,
            s.gdp_gate.ptr(),
            out_dim,
            rows,
            false,
        )?;
        linear.linear_bf16(
            stream,
            s.x_attn.ptr(),
            d,
            w.w_decay_beta.ptr(),
            s.gdp_decay.ptr(),
            nh,
            rows,
            nh,
            d,
            false,
        )?;
        linear.linear_bf16(
            stream,
            s.x_attn.ptr(),
            d,
            w.w_decay_beta.at(nh * d * 2),
            s.gdp_beta.ptr(),
            nh * hh,
            rows,
            nh * hh,
            d,
            false,
        )?;

        // 2. Depthwise causal conv1d + SiLU
        let conv_snap_ptr = if capture_snaps {
            st.conv_snaps.as_ref().map_or(0, DeviceBuf::ptr)
        } else {
            0
        };
        ops.gdp_conv1d_silu(
            stream,
            s.gdp_qkv_in.ptr(),
            w.conv_w.ptr(),
            st.conv_state.ptr(),
            conv_snap_ptr,
            s.gdp_qkv_act.ptr(),
            rows,
            conv_dim,
        )?;

        // 3. Register-resident 3-Householder GDP recurrence
        let ssm_snap_ptr = if capture_snaps {
            st.ssm_snaps.as_ref().map_or(0, DeviceBuf::ptr)
        } else {
            0
        };
        ops.gdp_recurrence(
            stream,
            s.gdp_qkv_act.ptr(),
            s.gdp_decay.ptr(),
            s.gdp_beta.ptr(),
            w.a_log.ptr(),
            w.dt_bias.ptr(),
            st.ssm_state.ptr(),
            ssm_snap_ptr,
            s.gdp_o.ptr(),
            rows,
            nh,
            hh,
            cfg.gdp_decay_lower_bound,
        )?;

        // 4. RMSNormGated(norm_before_gate=False) + wo -> `s.y`
        ops.rmsnorm_gated_bf16(
            stream,
            s.gdp_o.ptr(),
            s.gdp_gate.ptr(),
            w.o_norm.ptr(),
            s.gdp_o.ptr(),
            rows,
            nh,
            cfg.norm_eps,
        )?;
        w.wo.project(
            stream,
            linear,
            s.gdp_o.ptr(),
            out_dim,
            s.y.ptr(),
            d,
            rows,
            false,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dsa_inner(
        ops: &m3tis_cuda::mistral5_ops::Mistral5Ops,
        linear: &m3tis_cuda::linear::LinearKernels,
        stream: &Stream,
        s: &Scratch,
        w: &DsaWeights,
        st: &DsaLayerState,
        dim: usize,
        n_q_heads: usize,
        dsa_n_heads: usize,
        dsa_topk: usize,
        dsa_norm_eps: f32,
        max_ctx: usize,
        rows: usize,
        dsa_cap: usize,
    ) -> Result<()> {
        let q_dim = n_q_heads * 256;
        // 1. Project Q, K, V
        w.wq.project(
            stream,
            linear,
            s.x_attn.ptr(),
            dim,
            s.dsa_q.ptr(),
            q_dim,
            rows,
            false,
        )?;
        linear.linear_bf16(
            stream,
            s.x_attn.ptr(),
            dim,
            w.wk.ptr(),
            s.dsa_k.ptr(),
            256,
            rows,
            256,
            dim,
            false,
        )?;
        linear.linear_bf16(
            stream,
            s.x_attn.ptr(),
            dim,
            w.wv.ptr(),
            s.dsa_v.ptr(),
            256,
            rows,
            256,
            dim,
            false,
        )?;

        // 2. Write K & V into KV cache (FP8 528B/row for trunk, BF16 1024B/row for MTP)
        if st.fp8_kv {
            ops.kv_write_fp8(
                stream,
                s.dsa_k.ptr(),
                s.dsa_v.ptr(),
                s.positions.ptr(),
                st.kv_cache.ptr(),
                rows,
                max_ctx,
                0.0,
            )?;
        } else {
            ops.kv_write_bf16(
                stream,
                s.dsa_k.ptr(),
                s.dsa_v.ptr(),
                s.positions.ptr(),
                st.kv_cache.ptr(),
                rows,
                max_ctx,
            )?;
        }

        // 3. ALWAYS compute & write Indexer K cache (`idx_wk -> k_norm LayerNorm -> FP8 + UE8M0`)
        linear.linear_bf16(
            stream,
            s.x_attn.ptr(),
            dim,
            w.idx_wk.ptr(),
            s.idx_k_raw.ptr(),
            128,
            rows,
            128,
            dim,
            false,
        )?;
        ops.indexer_k_write(
            stream,
            s.idx_k_raw.ptr(),
            w.idx_k_norm_w.ptr(),
            w.idx_k_norm_b.ptr(),
            s.positions.ptr(),
            st.idx_k_cache.ptr(),
            rows,
            max_ctx,
            dsa_norm_eps,
            IDX_AMAX_FLOOR,
        )?;

        // 4. Sparse Indexer scoring & top-K when history exceeds `dsa_topk` (`dsa_cap > 0`)
        let (indices_ptr, lens_ptr) = if dsa_cap > 0 {
            let scores_buf = s
                .idx_scores
                .as_ref()
                .ok_or("missing DSA indexer scores scratch")?;
            ops.layernorm_bf16(
                stream,
                s.x_attn.ptr(),
                w.idx_q_norm_w.ptr(),
                w.idx_q_norm_b.ptr(),
                s.idx_q_norm.ptr(),
                rows,
                dim,
                dsa_norm_eps,
            )?;
            linear.linear_bf16(
                stream,
                s.idx_q_norm.ptr(),
                dim,
                w.idx_wq_b.ptr(),
                s.idx_q_raw.ptr(),
                dsa_n_heads * 128,
                rows,
                dsa_n_heads * 128,
                dim,
                false,
            )?;
            linear.linear_bf16(
                stream,
                s.x_attn.ptr(),
                dim,
                w.idx_weights_proj.ptr(),
                s.idx_w_raw.ptr(),
                dsa_n_heads,
                rows,
                dsa_n_heads,
                dim,
                false,
            )?;
            ops.indexer_q_prep(
                stream,
                s.idx_q_raw.ptr(),
                s.idx_w_raw.ptr(),
                s.idx_q_fp8.ptr(),
                s.idx_w_eff.ptr(),
                rows,
                dsa_n_heads,
                IDX_AMAX_FLOOR,
            )?;

            // Tile rows so `tile * dsa_cap <= idx_score_elems`
            let tile = (s.idx_score_elems / dsa_cap).max(1).min(rows);
            let mut r0 = 0usize;
            while r0 < rows {
                let tn = tile.min(rows - r0);
                ops.indexer_score_fp8(
                    stream,
                    s.idx_q_fp8.at(r0 * dsa_n_heads * 128),
                    s.idx_w_eff.at(r0 * dsa_n_heads * 4),
                    st.idx_k_cache.ptr(),
                    s.positions.at(r0 * 4),
                    scores_buf.ptr(),
                    tn,
                    dsa_cap,
                    dsa_n_heads,
                    dsa_cap,
                    dsa_topk,
                )?;
                ops.indexer_topk(
                    stream,
                    scores_buf.ptr(),
                    s.positions.at(r0 * 4),
                    s.idx_indices.at(r0 * dsa_topk * 4),
                    s.idx_lens.at(r0 * 4),
                    tn,
                    dsa_cap,
                    dsa_topk,
                )?;
                r0 += tn;
            }
            (s.idx_indices.ptr(), s.idx_lens.ptr())
        } else {
            (0, 0)
        };

        // 5. NoPE MQA attention (`scale = 1/sqrt(256) = 0.0625`)
        if st.fp8_kv {
            ops.mqa_attend_fp8(
                stream,
                s.dsa_q.ptr(),
                st.kv_cache.ptr(),
                s.positions.ptr(),
                indices_ptr,
                lens_ptr,
                s.dsa_attn.ptr(),
                rows,
                n_q_heads,
                dsa_topk,
                max_ctx,
            )?;
        } else {
            ops.mqa_attend_bf16(
                stream,
                s.dsa_q.ptr(),
                st.kv_cache.ptr(),
                s.positions.ptr(),
                indices_ptr,
                lens_ptr,
                s.dsa_attn.ptr(),
                rows,
                n_q_heads,
                dsa_topk,
                max_ctx,
            )?;
        }

        // 6. Output projection -> `s.y`
        w.wo.project(
            stream,
            linear,
            s.dsa_attn.ptr(),
            q_dim,
            s.y.ptr(),
            dim,
            rows,
            false,
        )?;
        Ok(())
    }

    /// Execute MXFP4 routed experts for `pack_layer` (`0..num_moe_layers` trunk, `num_moe_layers..` MTP).
    /// Reads `scratch.latent_in` `[rows, expert_latent]` -> writes `scratch.latent_out` `[rows, expert_latent]`.
    fn dispatch_mxfp4_experts(
        &mut self,
        pack_layer: usize,
        rows: usize,
        decode: bool,
        next_pack_layer: Option<usize>,
    ) -> Result<bool> {
        let num_experts = self.cfg.num_experts;
        let topk = self.cfg.num_experts_per_tok;
        let routes = rows * topk;
        let base = pack_layer * num_experts;
        let lat = self.cfg.expert_latent_dim;

        let tags = &self.route_io.ids.as_i32_mut()[..routes];
        let weights = &self.route_io.weights.as_f32_mut()[..routes];
        if tags.iter().any(|&id| {
            !(0..num_experts as i32).contains(&id)
                || self.expert_half_ns[base + id as usize] <= 0
        }) {
            return Err("Mistral 5 router produced out-of-range or pruned expert ID".into());
        }

        let mut seen = vec![false; num_experts];
        let mut keys = Vec::with_capacity(routes.min(num_experts));
        for &id in tags {
            let u = id as usize;
            if !std::mem::replace(&mut seen[u], true) {
                keys.push(base + u);
            }
        }
        if decode
            && !self.all_experts_in_vram_plus_ram
            && self.fwd_opts.spec_prefetch_p > 0
            && pack_layer < self.route_io.recent.len()
        {
            let rec = &mut self.route_io.recent[pack_layer];
            rec.clear();
            rec.extend_from_slice(&keys);
        }

        if decode
            && self.reap_profile.is_none()
            && self.all_experts_in_vram_plus_ram
            && rows <= MTP_MAX_VERIFY
        {
            let tags_owned = tags.to_vec();
            let can_promote = self.pool.can_demand(&keys);
            let (_vram_hits, ram_misses) =
                self.pool.prepare_exclusive_demand_raw(&self.stream, &keys)?;
            let res = (|| -> Result<bool> {
                let stream_keys = if ram_misses.is_empty() {
                    Vec::new()
                } else if !can_promote {
                    #[cfg(test)]
                    {
                        self.exclusive_overflow_dispatches += 1;
                    }
                    ram_misses
                } else {
                    match self
                        .pool
                        .finish_exclusive_promote_raw(&self.stream, &ram_misses, 2, 2)
                    {
                        Ok((_promoted, stream)) => stream,
                        Err(e) => {
                            self.all_experts_in_vram_plus_ram = false;
                            return Err(e);
                        }
                    }
                };
                let half_ns = &mut self.route_io.half_ns.as_i32_mut()[..routes];
                let mut step_max_half_n = 16usize;
                for (dst_h, &id) in half_ns.iter_mut().zip(tags_owned.iter()) {
                    let hn = self.expert_half_ns[base + id as usize];
                    *dst_h = hn;
                    step_max_half_n = step_max_half_n.max(hn as usize);
                }
                unsafe {
                    self.stream.htod_async(
                        self.scratch.expert_half_ns.ptr(),
                        self.route_io.half_ns.as_ptr(),
                        routes * 4,
                    )?;
                }
                let w1_hot = self.pool.hot_stride(0);
                let w1_cold = self.pool.cold_stride(0);
                let w2_hot = self.pool.hot_stride(2);
                let w2_cold = self.pool.cold_stride(2);
                debug_assert_eq!(w1_hot, self.pool.hot_stride(1));
                debug_assert_eq!(w1_cold, self.pool.cold_stride(1));
                let cap = self.pool.vram_slots();
                let hot_slots = self.pool.vram_hot_slots();

                if stream_keys.is_empty() {
                    let slots = &mut self.route_io.slots.as_i32_mut()[..routes];
                    for (dst_s, &id) in slots.iter_mut().zip(tags_owned.iter()) {
                        let key = base + id as usize;
                        *dst_s = self
                            .pool
                            .vram_cache
                            .peek(key)
                            .ok_or("missing exclusive Mistral 5 VRAM expert slot")?
                            as i32;
                    }
                    unsafe {
                        self.stream.htod_async(
                            self.scratch.expert_slots.ptr(),
                            self.route_io.slots.as_ptr(),
                            routes * 4,
                        )?;
                    }
                    self.ops.mxfp4_w1_act(
                        &self.stream,
                        self.scratch.latent_in.ptr(),
                        self.pool.vram_slab(0).ptr(),
                        self.pool.vram_slab(1).ptr(),
                        self.scratch.expert_slots.ptr(),
                        self.scratch.expert_half_ns.ptr(),
                        self.scratch.expert_mid.ptr(),
                        rows,
                        step_max_half_n,
                        lat,
                        topk,
                        cap,
                        hot_slots,
                        w1_hot,
                        w1_cold,
                        self.cfg.clamp_scale,
                    )?;
                    self.ops.mxfp4_w2_reduce(
                        &self.stream,
                        self.scratch.expert_mid.ptr(),
                        self.pool.vram_slab(2).ptr(),
                        self.scratch.expert_slots.ptr(),
                        self.scratch.expert_half_ns.ptr(),
                        self.scratch.router_weights.ptr(),
                        self.scratch.latent_out.ptr(),
                        rows,
                        lat,
                        2 * step_max_half_n,
                        topk,
                        cap,
                        hot_slots,
                        w2_hot,
                        w2_cold,
                    )?;
                    self.pool.mark_compute_done(&self.stream)?;
                    return Ok(true);
                }

                // Zero-sync, 0-ULP bit-exact staged exclusive decode: compute per-route FP32 dots
                // across Wave 0 (VRAM) + Wave 1..W (async Tier-2 RAM stage), then reduce in exact
                // original `0..topk` route order via `mxfp4_reduce_route_dots`.
                #[cfg(test)]
                {
                    self.exclusive_staged_dispatches += 1;
                }
                let mut covered_routes = 0usize;
                let mut any_vram = false;
                {
                    let w0 = &mut self.route_io.wave_slots.as_i32_mut()[..routes];
                    for (dst_s, &id) in w0.iter_mut().zip(tags_owned.iter()) {
                        let key = base + id as usize;
                        if let Some(vslot) = self.pool.vram_cache.peek(key) {
                            *dst_s = vslot as i32;
                            covered_routes += 1;
                            any_vram = true;
                        } else {
                            *dst_s = -1;
                        }
                    }
                }
                if any_vram {
                    unsafe {
                        self.stream.htod_async(
                            self.scratch.decode_wave_slots.ptr(),
                            self.route_io.wave_slots.as_ptr(),
                            routes * 4,
                        )?;
                    }
                    self.ops.mxfp4_w1_act_masked(
                        &self.stream,
                        self.scratch.latent_in.ptr(),
                        self.pool.vram_slab(0).ptr(),
                        self.pool.vram_slab(1).ptr(),
                        self.scratch.decode_wave_slots.ptr(),
                        self.scratch.expert_half_ns.ptr(),
                        self.scratch.expert_mid.ptr(),
                        rows,
                        step_max_half_n,
                        lat,
                        topk,
                        cap,
                        hot_slots,
                        w1_hot,
                        w1_cold,
                        self.cfg.clamp_scale,
                    )?;
                    self.ops.mxfp4_w2_route_dots(
                        &self.stream,
                        self.scratch.expert_mid.ptr(),
                        self.pool.vram_slab(2).ptr(),
                        self.scratch.decode_wave_slots.ptr(),
                        self.scratch.expert_half_ns.ptr(),
                        self.scratch.decode_route_dots.ptr(),
                        routes,
                        lat,
                        2 * step_max_half_n,
                        cap,
                        hot_slots,
                        w2_hot,
                        w2_cold,
                    )?;
                }

                for (wi, chunk) in stream_keys.chunks(PF_WAVE_SLOTS).enumerate() {
                    let buf = wi % PF_RING_BUFS;
                    for &ck in chunk {
                        self.pool.ram_cache.touch_hit(ck);
                    }
                    self.pool
                        .pf_stage_htod_wave_raw(&self.stream, buf, chunk, true)?;
                    let wave_byte_off = (wi + 1) * routes * 4;
                    {
                        let wslice = &mut self.route_io.wave_slots.as_i32_mut()
                            [(wi + 1) * routes..(wi + 2) * routes];
                        for (dst_s, &id) in wslice.iter_mut().zip(tags_owned.iter()) {
                            let key = base + id as usize;
                            if let Some(pos) = chunk.iter().position(|&ck| ck == key) {
                                *dst_s = (buf * PF_WAVE_SLOTS + pos) as i32;
                                covered_routes += 1;
                            } else {
                                *dst_s = -1;
                            }
                        }
                    }
                    unsafe {
                        self.stream.htod_async(
                            self.scratch.decode_wave_slots.at(wave_byte_off),
                            self.route_io.wave_slots.as_ptr().add(wave_byte_off),
                            routes * 4,
                        )?;
                    }
                    self.ops.mxfp4_w1_act_masked(
                        &self.stream,
                        self.scratch.latent_in.ptr(),
                        self.pool.pf_stage_vram(0).ptr(),
                        self.pool.pf_stage_vram(1).ptr(),
                        self.scratch.decode_wave_slots.at(wave_byte_off),
                        self.scratch.expert_half_ns.ptr(),
                        self.scratch.expert_mid.ptr(),
                        rows,
                        step_max_half_n,
                        lat,
                        topk,
                        PF_STAGE_SLOTS,
                        PF_STAGE_SLOTS,
                        w1_hot,
                        0,
                        self.cfg.clamp_scale,
                    )?;
                    self.ops.mxfp4_w2_route_dots(
                        &self.stream,
                        self.scratch.expert_mid.ptr(),
                        self.pool.pf_stage_vram(2).ptr(),
                        self.scratch.decode_wave_slots.at(wave_byte_off),
                        self.scratch.expert_half_ns.ptr(),
                        self.scratch.decode_route_dots.ptr(),
                        routes,
                        lat,
                        2 * step_max_half_n,
                        PF_STAGE_SLOTS,
                        PF_STAGE_SLOTS,
                        w2_hot,
                        0,
                    )?;
                    self.pool.pf_mark_wave_compute_done(&self.stream, buf)?;
                }

                if covered_routes != routes {
                    self.all_experts_in_vram_plus_ram = false;
                    return Err(format!(
                        "exclusive Mistral 5 decode covered {covered_routes}/{routes} routes"
                    )
                    .into());
                }
                self.ops.mxfp4_reduce_route_dots(
                    &self.stream,
                    self.scratch.decode_route_dots.ptr(),
                    self.scratch.router_weights.ptr(),
                    self.scratch.latent_out.ptr(),
                    rows,
                    lat,
                    topk,
                )?;
                self.pool.mark_compute_done(&self.stream)?;
                Ok(false)
            })();
            self.pool.vram_cache.release();
            return res;
        }

        if decode && self.reap_profile.is_none() && self.pool.can_demand(&keys) {
            self.pool.poll_spec_only()?;
            self.pool.demand(&self.stream, base, num_experts, &keys)?;
            let slots = &mut self.route_io.slots.as_i32_mut()[..routes];
            let half_ns = &mut self.route_io.half_ns.as_i32_mut()[..routes];
            let mut step_max_half_n = 16usize;
            for ((dst_s, dst_h), &id) in slots.iter_mut().zip(half_ns.iter_mut()).zip(tags.iter()) {
                let key = base + id as usize;
                *dst_s = self
                    .pool
                    .vram_cache
                    .peek(key)
                    .ok_or("missing demanded Mistral 5 expert slot")? as i32;
                let hn = self.expert_half_ns[key];
                *dst_h = hn;
                step_max_half_n = step_max_half_n.max(hn as usize);
            }
            unsafe {
                self.stream.htod_async(
                    self.scratch.expert_slots.ptr(),
                    self.route_io.slots.as_ptr(),
                    routes * 4,
                )?;
                self.stream.htod_async(
                    self.scratch.expert_half_ns.ptr(),
                    self.route_io.half_ns.as_ptr(),
                    routes * 4,
                )?;
            }
            let w1_hot = self.pool.hot_stride(0);
            let w1_cold = self.pool.cold_stride(0);
            let w2_hot = self.pool.hot_stride(2);
            let w2_cold = self.pool.cold_stride(2);
            debug_assert_eq!(w1_hot, self.pool.hot_stride(1));
            debug_assert_eq!(w1_cold, self.pool.cold_stride(1));
            let cap = self.pool.vram_slots();
            let hot_slots = self.pool.vram_hot_slots();
            self.ops.mxfp4_w1_act(
                &self.stream,
                self.scratch.latent_in.ptr(),
                self.pool.vram_slab(0).ptr(),
                self.pool.vram_slab(1).ptr(),
                self.scratch.expert_slots.ptr(),
                self.scratch.expert_half_ns.ptr(),
                self.scratch.expert_mid.ptr(),
                rows,
                step_max_half_n,
                lat,
                topk,
                cap,
                hot_slots,
                w1_hot,
                w1_cold,
                self.cfg.clamp_scale,
            )?;
            self.ops.mxfp4_w2_reduce(
                &self.stream,
                self.scratch.expert_mid.ptr(),
                self.pool.vram_slab(2).ptr(),
                self.scratch.expert_slots.ptr(),
                self.scratch.expert_half_ns.ptr(),
                self.scratch.router_weights.ptr(),
                self.scratch.latent_out.ptr(),
                rows,
                lat,
                2 * step_max_half_n,
                topk,
                cap,
                hot_slots,
                w2_hot,
                w2_cold,
            )?;
            if let Some(next_l) = next_pack_layer
                .filter(|_| self.fwd_opts.spec_prefetch_p > 0)
                .filter(|&l| l < self.route_io.recent.len())
            {
                let next_keys = &self.route_io.recent[next_l];
                if !next_keys.is_empty() {
                    self.pool.promote_next_layer_ram_async_raw(next_keys, 1)?;
                    self.pool
                        .start_spec_prefetch(next_keys, self.fwd_opts.spec_prefetch_p)?;
                }
            }
            self.pool.mark_compute_done(&self.stream)?;
            return Ok(true);
        }

        // Prefill / overflow wave pipeline (when `rows > 4` or `keys.len() > vram_slots`)
        let tags_owned = tags.to_vec();
        let weights_owned = weights.to_vec();
        if decode {
            self.pool.pf_begin(&self.stream)?;
        }
        let res = self.run_prefill_waves(base, rows, &tags_owned, &weights_owned, &keys);
        if decode {
            if res.is_err() {
                let _ = self.pool.pf_reap_nvme_wave();
            }
            let drained = self.pool.pf_end();
            res?;
            drained?;
        } else {
            res?;
        }
        if self.all_experts_in_vram_plus_ram {
            self.pool.mark_compute_done(&self.stream)?;
        }
        Ok(false)
    }

    fn run_prefill_waves(
        &mut self,
        base: usize,
        rows: usize,
        tags: &[i32],
        weights: &[f32],
        keys: &[usize],
    ) -> Result<()> {
        let num_experts = self.cfg.num_experts;
        let topk = self.cfg.num_experts_per_tok;
        let lat = self.cfg.expert_latent_dim;

        let plan = PrefillPlan::build(
            &mut self.pool,
            &self.expert_half_ns,
            base,
            num_experts,
            topk,
            tags,
            weights,
            keys,
        );
        upload_slice(&self.stream, &self.scratch.expert_slots, &plan.slots)?;
        upload_slice(&self.stream, &self.scratch.expert_half_ns, &plan.half_ns)?;
        upload_slice(&self.stream, &self.scratch.expert_offsets, &plan.offsets)?;
        upload_slice(&self.stream, &self.scratch.expert_counts, &plan.counts)?;
        upload_slice(&self.stream, &self.scratch.expert_tokens, &plan.tokens)?;
        upload_slice(&self.stream, &self.scratch.expert_weights, &plan.weights)?;
        upload_slice(&self.stream, &self.scratch.expert_inverse, &plan.inverse)?;

        let n_routes = plan.tokens.len();
        let reap_active = self.reap_profile.is_some() && n_routes > 0;
        if reap_active {
            let need_bytes = n_routes * 4;
            let realloc = self
                .reap_bufs
                .as_ref()
                .is_none_or(|(sq, ord)| sq.len() < need_bytes || ord.len() < need_bytes);
            if realloc {
                self.reap_bufs = Some((
                    self.ctx.alloc_device(need_bytes)?,
                    self.ctx.alloc_device(need_bytes)?,
                ));
            }
            let (d_sq, d_ord) = self.reap_bufs.as_ref().unwrap();
            self.stream.memset_d32_async(d_sq.ptr(), 0, n_routes)?;
            self.stream.memset_d32_async(d_ord.ptr(), 0, n_routes)?;
        }

        let mut nvme_waves = plan.waves.iter().filter_map(|w| match w.tier {
            WaveTier::Nvme(buf) => Some((buf, w.keys.as_slice())),
            _ => None,
        });
        if let Some((buf, wkeys)) = nvme_waves.next() {
            self.pool.pf_submit_nvme_wave(buf, wkeys)?;
        }

        let w1_hot = self.pool.hot_stride(0);
        let w2_hot = self.pool.hot_stride(2);
        debug_assert_eq!(w1_hot, self.pool.hot_stride(1));
        debug_assert_eq!(self.pool.cold_stride(0), self.pool.cold_stride(1));

        for (i, wave) in plan.waves.iter().enumerate() {
            match wave.tier {
                WaveTier::Vram => {}
                WaveTier::Ram(buf) => {
                    self.pool
                        .pf_stage_htod_wave_raw(&self.stream, buf, &wave.keys, true)?;
                }
                WaveTier::Nvme(buf) => {
                    self.pool.pf_reap_nvme_wave()?;
                    self.pool
                        .pf_stage_htod_wave_raw(&self.stream, buf, &wave.keys, false)?;
                    if let Some((next_buf, next_keys)) = nvme_waves.next() {
                        self.pool.pf_submit_nvme_wave(next_buf, next_keys)?;
                    }
                }
            }

            let staged = !matches!(wave.tier, WaveTier::Vram);
            let (w1_lo, w1_hi, w2, cap, hot_slots, w1_cold, w2_cold) = if staged {
                (
                    self.pool.pf_stage_vram(0),
                    self.pool.pf_stage_vram(1),
                    self.pool.pf_stage_vram(2),
                    PF_STAGE_SLOTS,
                    PF_STAGE_SLOTS,
                    0usize,
                    0usize,
                )
            } else {
                (
                    self.pool.vram_slab(0),
                    self.pool.vram_slab(1),
                    self.pool.vram_slab(2),
                    self.pool.vram_slots(),
                    self.pool.vram_hot_slots(),
                    self.pool.cold_stride(0),
                    self.pool.cold_stride(2),
                )
            };
            let wave_routes = wave.routes.len();
            let r_start = wave.routes.start;
            let wave_max_half_n = plan.half_ns[wave.slots.clone()]
                .iter()
                .copied()
                .max()
                .unwrap_or(16) as usize;

            self.ops.mxfp4_pf_w1_act(
                &self.stream,
                self.scratch.latent_in.ptr(),
                w1_lo.ptr(),
                w1_hi.ptr(),
                self.scratch.expert_slots.at(wave.slots.start * 4),
                self.scratch.expert_half_ns.at(wave.slots.start * 4),
                self.scratch.expert_offsets.at(wave.offsets * 4),
                self.scratch.expert_counts.at(i * 4),
                self.scratch.expert_tokens.at(r_start * 4),
                self.scratch.expert_mid.ptr(),
                rows,
                wave_routes,
                wave.slots.len(),
                wave_max_half_n,
                lat,
                cap,
                hot_slots,
                w1_hot,
                w1_cold,
                self.cfg.clamp_scale,
            )?;
            if reap_active {
                let (d_sq, d_ord) = self.reap_bufs.as_ref().unwrap();
                self.ops.mxfp4_pf_w2_reap(
                    &self.stream,
                    self.scratch.expert_mid.ptr(),
                    w2.ptr(),
                    self.scratch.expert_slots.at(wave.slots.start * 4),
                    self.scratch.expert_half_ns.at(wave.slots.start * 4),
                    self.scratch.expert_offsets.at(wave.offsets * 4),
                    self.scratch.expert_counts.at(i * 4),
                    self.scratch.expert_weights.at(r_start * 4),
                    self.scratch.expert_out.at(r_start * lat * 2),
                    d_sq.at(r_start * 4),
                    d_ord.at(r_start * 4),
                    wave_routes,
                    wave.slots.len(),
                    lat,
                    2 * wave_max_half_n,
                    cap,
                    hot_slots,
                    w2_hot,
                    w2_cold,
                )?;
            } else {
                self.ops.mxfp4_pf_w2(
                    &self.stream,
                    self.scratch.expert_mid.ptr(),
                    w2.ptr(),
                    self.scratch.expert_slots.at(wave.slots.start * 4),
                    self.scratch.expert_half_ns.at(wave.slots.start * 4),
                    self.scratch.expert_offsets.at(wave.offsets * 4),
                    self.scratch.expert_counts.at(i * 4),
                    self.scratch.expert_weights.at(r_start * 4),
                    self.scratch.expert_out.at(r_start * lat * 2),
                    wave_routes,
                    wave.slots.len(),
                    lat,
                    2 * wave_max_half_n,
                    cap,
                    hot_slots,
                    w2_hot,
                    w2_cold,
                )?;
            }

            if let WaveTier::Ram(buf) | WaveTier::Nvme(buf) = wave.tier {
                self.pool.pf_mark_wave_compute_done(&self.stream, buf)?;
            }
        }

        if reap_active {
            let (d_sq, d_ord) = self.reap_bufs.as_ref().unwrap();
            let mut h_sq = vec![0.0f32; n_routes];
            let mut h_ord = vec![0u32; n_routes];
            unsafe {
                self.stream.dtoh_async(
                    h_sq.as_mut_ptr() as *mut u8,
                    d_sq.ptr(),
                    n_routes * 4,
                )?;
                self.stream.dtoh_async(
                    h_ord.as_mut_ptr() as *mut u8,
                    d_ord.ptr(),
                    n_routes * 4,
                )?;
            }
            self.stream.synchronize()?;
            if let Some(ref mut profile) = self.reap_profile {
                for (orig_route, &sorted_idx) in plan.inverse.iter().enumerate() {
                    if sorted_idx < 0 {
                        continue;
                    }
                    let r = sorted_idx as usize;
                    let key = base + tags[orig_route] as usize;
                    let l2 = h_sq[r].max(0.0).sqrt();
                    let mx = m3tis_cuda::mistral5_ops::Mistral5Ops::decode_ordered_f32(h_ord[r]);
                    profile.observe(key, plan.weights[r], l2, mx);
                }
            }
        }

        self.ops.moe_scatter_reduce(
            &self.stream,
            self.scratch.expert_out.ptr(),
            self.scratch.expert_inverse.ptr(),
            self.scratch.latent_out.ptr(),
            rows,
            lat,
            topk,
        )?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum WaveTier {
    Vram,
    Ram(usize),
    Nvme(usize),
}

struct Wave {
    tier: WaveTier,
    keys: Vec<usize>,
    slots: Range<usize>,
    offsets: usize,
    routes: Range<usize>,
}

struct PrefillPlan {
    waves: Vec<Wave>,
    slots: Vec<i32>,
    half_ns: Vec<i32>,
    offsets: Vec<i32>,
    counts: Vec<i32>,
    tokens: Vec<i32>,
    weights: Vec<f32>,
    inverse: Vec<i32>,
}

impl PrefillPlan {
    #[allow(clippy::too_many_arguments)]
    fn build(
        pool: &mut TieredExpertPool,
        expert_half_ns: &[i32],
        base: usize,
        num_experts: usize,
        topk: usize,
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
        nvme.sort_unstable_by_key(|&key| pool.catalog.entries[key].components[0].offset);

        let mut sorted = vec![Vec::new(); num_experts];
        for (route, &expert) in tags.iter().enumerate().filter(|&(_, &e)| e >= 0) {
            sorted[expert as usize].push(route);
        }

        let mut plan = Self {
            waves: Vec::new(),
            slots: Vec::new(),
            half_ns: Vec::new(),
            offsets: Vec::new(),
            counts: Vec::new(),
            tokens: Vec::with_capacity(tags.len()),
            weights: Vec::with_capacity(tags.len()),
            inverse: vec![-1; tags.len()],
        };

        if !residents.is_empty() {
            plan.push_wave(
                WaveTier::Vram,
                &residents,
                expert_half_ns,
                base,
                topk,
                &sorted,
                weights,
            );
        }
        let mut wave_idx = 0usize;
        for (is_ram, mut slice) in [(true, ram.as_slice()), (false, nvme.as_slice())] {
            while !slice.is_empty() {
                let n = slice.len().min(PF_WAVE_SLOTS);
                let (head, rest) = slice.split_at(n);
                slice = rest;
                let buf = wave_idx % PF_RING_BUFS;
                wave_idx += 1;
                let tier = if is_ram {
                    WaveTier::Ram(buf)
                } else {
                    WaveTier::Nvme(buf)
                };
                let entries: Vec<(usize, usize)> = head
                    .iter()
                    .enumerate()
                    .map(|(i, &key)| (key, buf * PF_WAVE_SLOTS + i))
                    .collect();
                plan.push_wave(
                    tier,
                    &entries,
                    expert_half_ns,
                    base,
                    topk,
                    &sorted,
                    weights,
                );
            }
        }
        plan
    }

    #[allow(clippy::too_many_arguments)]
    fn push_wave(
        &mut self,
        tier: WaveTier,
        entries: &[(usize, usize)],
        expert_half_ns: &[i32],
        base: usize,
        topk: usize,
        routes_by_expert: &[Vec<usize>],
        weights: &[f32],
    ) {
        let slot_start = self.slots.len();
        let offset_start = self.offsets.len();
        let route_start = self.tokens.len();
        for &(key, slot) in entries {
            self.slots.push(slot as i32);
            self.half_ns.push(expert_half_ns[key]);
            self.offsets.push((self.tokens.len() - route_start) as i32);
            for &route in &routes_by_expert[key - base] {
                self.inverse[route] = self.tokens.len() as i32;
                self.tokens.push((route / topk) as i32);
                self.weights.push(weights[route]);
            }
        }
        self.offsets.push((self.tokens.len() - route_start) as i32);
        self.counts.push(entries.len() as i32);
        self.waves.push(Wave {
            tier,
            keys: entries.iter().map(|&(k, _)| k).collect(),
            slots: slot_start..self.slots.len(),
            offsets: offset_start,
            routes: route_start..self.tokens.len(),
        });
    }
}
