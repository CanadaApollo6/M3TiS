//! Clean-room Meta Muse-Glimmer-1.5 (`muse_glimmer` / `muse_glimmer_text`) inference engine.
//!
//! Native support for Meta's canonical QAD INT4 checkpoint (`meta-models/Muse-Glimmer-1.5-30B-INT4`,
//! `quant_method = "fractional_q4"`, `group_size = 256`) paired with the official QAT W4A16
//! DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`):
//! - Zero-repack `Fq4Weight` loading straight from safetensors into VRAM (`14.37 GB` LM + `1.75 GB` DFlash-2).
//! - Exact QAD `W4A8` (`INT4w / dynamic per-token symmetric INT8a`, `sm_86` `__dp4a` GEMV +
//!   `mma.m16n8k32.s8` Tensor Cores); optional `M3TIS_MG_W4A16=1` BF16-activation ablation.
//! - 3:1 hybrid attention: 39 local SWA-2048 RoPE (`theta=500,000`) BF16 ring layers +
//!   13 global NoPE (`2` KV heads, 16:1 GQA) QAT `fractional_q4` (`gs=32`) KV layers
//!   (`~4.06 KB/tok` -> hundreds of thousands to 1M+ context on a single 24 GB RTX 3090).
//! - Captured CUDA Driver Graphs on both serial decode and DFlash-2 16-token verification.

pub mod config;
pub mod state;
pub mod weights;

use self::config::MuseGlimmerConfig;
use self::state::{
    MuseGlimmerPrefixCache, MuseGlimmerState, MAX_PREFILL_CHUNK, MAX_VERIFY_ROWS,
};
use self::weights::MuseGlimmerWeights;
use crate::dflash_gen::{is_dflash_dir, DFlashGenDrafter};
use crate::engine::{
    ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions, ModelArch,
};
use crate::glm53::{ForwardOpts, GenerateResult, LoadSummary, SpecDecodeStats};
use crate::ngram_index::{
    DraftSource, FlatNgramIndex, HybridDraftDecision, MIN_AGREE_TOKENS,
    fuse_lookup_and_model_draft,
};
use crate::vision::{
    detect_vision_spec_from_loaded, encode_images_on_demand, validate_vision_spans, EncodedImage,
    VisionEmbedSpan, VisionSpanKey, VisionSpec,
};
use m3tis_cache::PoolStats;
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::muse_glimmer::MuseGlimmerKernels;
use m3tis_cuda::{CuDevicePtr, CudaContext, CudaGraphExec, Stream};
use m3tis_format::image::DecodedImage;
use m3tis_format::safetensors::SafetensorsIndex;
use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Auto-discover sibling `<dir>-assistant` DFlash-2 directory when `--drafter` is not explicitly set.
fn discover_sibling_assistant(ckpt_dir: &Path) -> Option<PathBuf> {
    let name = ckpt_dir.file_name()?.to_str()?;
    let parent = ckpt_dir.parent()?;
    let cand = parent.join(format!("{name}-assistant"));
    if cand.is_dir() && is_dflash_dir(&cand) {
        return Some(cand);
    }
    None
}

pub struct MuseGlimmerEngine {
    pub cfg: MuseGlimmerConfig,
    ctx: Arc<CudaContext>,
    ckpt_dir: PathBuf,
    vision_spec: Option<VisionSpec>,
    stream: Stream,
    mg: MuseGlimmerKernels,
    linear: LinearKernels,
    weights: MuseGlimmerWeights,
    state: MuseGlimmerState,
    prefix_cache: MuseGlimmerPrefixCache,
    drafter: Option<DFlashGenDrafter>,
    /// `true` = exact QAD W4A8 (`INT4w / INT8a`), `false` = W4A16 (`M3TIS_MG_W4A16=1`).
    use_w4a8: bool,
    graphs_enabled: bool,
    /// Captured graphs keyed by `(rows, capture_taps, run_argmax)`.
    step_graphs: HashMap<(usize, bool, bool), CudaGraphExec>,
    /// Per-request intrusive trigram suffix index + warm cursor for hybrid DFlash-2 / BurstEdit.
    ngram_index: FlatNgramIndex,
    use_ngram_lookup: bool,
    fwd_opts: ForwardOpts,
    summary: LoadSummary,
}

impl MuseGlimmerEngine {
    pub fn preflight_cpu(ckpt_dir: &Path) -> Result<MuseGlimmerConfig, Box<dyn Error>> {
        let st = SafetensorsIndex::open_dir(ckpt_dir)?;
        let cfg = MuseGlimmerConfig::from_ckpt_dir(ckpt_dir, &st)?;
        // Validate embed_tokens, lm_head, final norm, and layer 0 + last layer shapes without touching GPU.
        let wp = &cfg.weight_prefix;
        let (en, ek) = weights::inspect_fq4_shape(&st, &format!("{wp}.embed_tokens"))?;
        if en != cfg.vocab_size || ek != cfg.hidden_size {
            return Err(format!(
                "muse_glimmer embed_tokens [{en}, {ek}] != [{}, {}]",
                cfg.vocab_size, cfg.hidden_size
            )
            .into());
        }
        let (ln, lk) = weights::inspect_fq4_shape(&st, "lm_head")?;
        if ln != cfg.vocab_size || lk != cfg.hidden_size {
            return Err(format!(
                "muse_glimmer lm_head [{ln}, {lk}] != [{}, {}]",
                cfg.vocab_size, cfg.hidden_size
            )
            .into());
        }
        let _ = st.get(&format!("{wp}.norm.weight"))?;
        for l in [0usize, cfg.num_layers.saturating_sub(1)] {
            let lp = format!("{wp}.layers.{l}");
            let _ = st.get(&format!("{lp}.input_layernorm.weight"))?;
            let _ = st.get(&format!("{lp}.post_attention_layernorm.weight"))?;
            let _ = st.get(&format!("{lp}.pre_feedforward_layernorm.weight"))?;
            let _ = st.get(&format!("{lp}.post_feedforward_layernorm.weight"))?;
            let _ = weights::inspect_fq4_shape(&st, &format!("{lp}.self_attn.q_proj"))?;
            let _ = weights::inspect_fq4_shape(&st, &format!("{lp}.self_attn.k_proj"))?;
            let _ = weights::inspect_fq4_shape(&st, &format!("{lp}.self_attn.v_proj"))?;
            let _ = weights::inspect_fq4_shape(&st, &format!("{lp}.self_attn.gate_proj"))?;
            let _ = weights::inspect_fq4_shape(&st, &format!("{lp}.self_attn.o_proj"))?;
            let _ = weights::inspect_fq4_shape(&st, &format!("{lp}.mlp.gate_proj"))?;
            let _ = weights::inspect_fq4_shape(&st, &format!("{lp}.mlp.up_proj"))?;
            let _ = weights::inspect_fq4_shape(&st, &format!("{lp}.mlp.down_proj"))?;
        }
        Ok(cfg)
    }

    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        opts: &LoadOptions,
    ) -> Result<Self, Box<dyn Error>> {
        opts.reject_weight_patch()?;
        let t0 = Instant::now();
        let st = SafetensorsIndex::open_dir(ckpt_dir)?;
        let cfg = MuseGlimmerConfig::from_ckpt_dir(ckpt_dir, &st)?;
        let cfg_raw = std::fs::read(ckpt_dir.join("config.json"))?;
        let vision_spec = detect_vision_spec_from_loaded(ckpt_dir, &cfg_raw, &st)?;
        let stream = ctx.stream()?;
        let mg = MuseGlimmerKernels::load(ctx)?;
        let linear = LinearKernels::load(ctx)?;

        let use_w4a8 = std::env::var_os("M3TIS_MG_W4A16").is_none();
        let kv_q4 = std::env::var_os("M3TIS_MG_KV_BF16").is_none();
        let graphs_enabled = std::env::var_os("M3TIS_NO_GRAPH").is_none();
        let use_ngram_lookup = std::env::var_os("M3TIS_DISABLE_NGRAM").is_none();
        let max_ctx = opts.max_ctx.clamp(256, cfg.max_position_embeddings);

        let weights =
            MuseGlimmerWeights::load_with_verify(ctx, &stream, &st, &cfg, use_w4a8.then_some(&mg))?;

        let resolved_drafter_dir = if opts.disable_drafter {
            None
        } else {
            opts.drafter_dir
                .clone()
                .or_else(|| discover_sibling_assistant(ckpt_dir))
        };

        let drafter = if let Some(ref ddir) = resolved_drafter_dir {
            // Validate drafter config BEFORE allocating any VRAM (guards vocab mismatch, block_size 0/-1, etc.).
            let dcfg = crate::dflash_gen::DFlashGenConfig::from_dir(ddir)?;
            if dcfg.hidden_size != cfg.hidden_size {
                return Err(format!(
                    "Muse-Glimmer drafter hidden_size {} != target {}",
                    dcfg.hidden_size, cfg.hidden_size
                )
                .into());
            }
            if dcfg.vocab_size != cfg.vocab_size {
                return Err(format!(
                    "Muse-Glimmer drafter vocab_size {} != target {}",
                    dcfg.vocab_size, cfg.vocab_size
                )
                .into());
            }
            if !(2..=256).contains(&dcfg.block_size) {
                return Err(format!(
                    "Muse-Glimmer drafter block_size {} out of valid range 2..=256",
                    dcfg.block_size
                )
                .into());
            }
            if dcfg.mask_token_id < 0 || (dcfg.mask_token_id as usize) >= cfg.vocab_size {
                return Err(format!(
                    "Muse-Glimmer drafter mask_token_id {} out of range [0, {})",
                    dcfg.mask_token_id, cfg.vocab_size
                )
                .into());
            }
            for (i, &tid) in dcfg.target_layer_ids.iter().enumerate() {
                if tid >= cfg.num_layers {
                    return Err(format!(
                        "Muse-Glimmer drafter target_layer_id {tid} >= num_layers {}",
                        cfg.num_layers
                    )
                    .into());
                }
                if dcfg.target_layer_ids[..i].contains(&tid) {
                    return Err(format!(
                        "Muse-Glimmer drafter target_layer_ids contains duplicate layer {tid}"
                    )
                    .into());
                }
            }
            let mut dr = DFlashGenDrafter::load(
                ctx,
                &stream,
                &linear,
                ddir,
                opts.pack_dense_q4,
                opts.pack_dense_q3,
                max_ctx,
                MAX_PREFILL_CHUNK,
                opts.weight_cache_dir.as_deref(),
                opts.weight_cache_max_gib,
            )?;
            dr.set_valid_vocab_size(cfg.vocab_size);
            Some(dr)
        } else {
            None
        };

        let n_taps = drafter.as_ref().map_or(0, |d| d.cfg.target_layer_ids.len());
        let mut state = MuseGlimmerState::alloc(ctx, &cfg, max_ctx, kv_q4, n_taps)?;

        // Pre-fill `h_draft_tok_ids[1..]` with `mask_token_id` so each DFlash-2 draft round only updates `[0]`.
        if let Some(ref dr) = drafter {
            let mut init_ids = vec![dr.cfg.mask_token_id; MAX_VERIFY_ROWS];
            init_ids[0] = cfg.bos_token_id;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    init_ids.as_ptr(),
                    state.h_draft_tok_ids.as_mut_ptr() as *mut i32,
                    MAX_VERIFY_ROWS,
                );
                stream.htod_async(
                    state.d_draft_tok_ids.ptr(),
                    state.h_draft_tok_ids.as_ptr(),
                    MAX_VERIFY_ROWS * 4,
                )?;
            }
            stream.synchronize()?;
        }

        let drafter_vram = drafter.as_ref().map_or(0, |d| d.vram_bytes);
        let to_mib = |b: usize| b as f64 / (1024.0 * 1024.0);
        let summary = LoadSummary {
            load_secs: t0.elapsed().as_secs_f64(),
            dense_vram_mib: to_mib(weights.vram_bytes),
            drafter_vram_mib: to_mib(drafter_vram),
            state_vram_mib: to_mib(state.vram_bytes),
            expert_vram_mib: 0.0,
            vram_slots: 0,
            vram_hot_slots: 0,
            vram_cold_slots: 0,
            ram_slots: 0,
            ram_hot_slots: 0,
            ram_cold_slots: 0,
            direct_io: false,
            fixed_io: false,
            prewarm_loaded: 0,
            prewarm_ram_loaded: 0,
            prewarm_secs: 0.0,
        };

        let n_swa = cfg.layer_is_sliding.iter().filter(|&&s| s).count();
        let n_global = cfg.num_layers - n_swa;
        eprintln!(
            "[muse_glimmer] loaded {}L H={} ({} SWA-{} BF16 + {} Global NoPE {}) | {} | vision={} | LM={:.2} GiB KV+scratch={:.2} GiB DFlash2={:.2} GiB (max_ctx={}) in {:.2}s",
            cfg.num_layers,
            cfg.hidden_size,
            n_swa,
            cfg.sliding_window,
            n_global,
            if kv_q4 { "Q4-g32" } else { "BF16" },
            if use_w4a8 { "QAD-W4A8" } else { "W4A16" },
            vision_spec.as_ref().map_or("none", VisionSpec::arch_name),
            weights.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            state.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            drafter_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            max_ctx,
            summary.load_secs,
        );

        let prefix_cache = MuseGlimmerPrefixCache::new(opts.prefix_cache_slots);

        Ok(Self {
            cfg,
            ctx: Arc::clone(ctx),
            ckpt_dir: ckpt_dir.to_path_buf(),
            vision_spec,
            stream,
            mg,
            linear,
            weights,
            state,
            prefix_cache,
            drafter,
            use_w4a8,
            graphs_enabled,
            step_graphs: HashMap::new(),
            ngram_index: FlatNgramIndex::new(),
            use_ngram_lookup,
            fwd_opts: ForwardOpts::default(),
            summary,
        })
    }

    #[inline]
    fn is_eos(&self, tok: i32) -> bool {
        self.cfg.eos_tokens.contains(&tok)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fq4_linear(
        &self,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        w: &m3tis_cuda::muse_glimmer::Fq4Weight,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
        out_mult: f32,
        softcap: f32,
    ) -> Result<(), Box<dyn Error>> {
        if self.use_w4a8 {
            self.mg
                .quant_act_i8(&self.stream, x_ptr, x_stride, &self.state.act_i8, rows, w.k)?;
            self.mg.fq4_linear_w4a8(
                &self.stream,
                &self.state.act_i8,
                w,
                out_ptr,
                out_stride,
                rows,
                0,
                w.n,
                out_f32,
                out_mult,
                softcap,
            )?;
        } else {
            self.mg.fq4_linear_w4a16(
                &self.stream,
                x_ptr,
                x_stride,
                w,
                out_ptr,
                out_stride,
                rows,
                0,
                w.n,
                out_f32,
                out_mult,
                softcap,
            )?;
        }
        Ok(())
    }

    /// Launch all 52 Muse-Glimmer decoder layers + optional DFlash-2 tap captures + optional `lm_head` + argmax.
    /// When `ctrl_ptr != 0`, attention/KV kernels read `pos0` dynamically from `ctrl_ptr` (CUDA Graph safe).
    #[allow(clippy::too_many_arguments)]
    fn launch_forward_body(
        &self,
        rows: usize,
        pos0: i64,
        ctrl_ptr: CuDevicePtr,
        vision_spans: &[VisionEmbedSpan<'_>],
        capture_taps: bool,
        compute_logits_rows: usize,
        logits_from_row: usize,
        run_argmax: bool,
    ) -> Result<(), Box<dyn Error>> {
        let h = self.cfg.hidden_size;
        let ff = self.cfg.intermediate_size;
        let qh = self.cfg.num_attention_heads;
        let kvh = self.cfg.num_key_value_heads;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let qkvg_dim = self.cfg.qkvg_dim();
        let gate_col_off = q_dim + 2 * kv_dim;
        let eps = self.cfg.rms_norm_eps;
        let post_eps = self.cfg.post_norm_eps;
        let attn_scale = self.cfg.attn_scale();

        // 1. Embed text tokens (+ weightless embed_norm), then splice already-normed
        //    (`perception_emb_norm`) visual embeddings directly over `<|patch|>` rows.
        self.mg.embed_fq4(
            &self.stream,
            self.state.d_tok_ids.ptr(),
            &self.weights.embed_tokens,
            self.state.x.ptr(),
            rows,
            eps,
            true,
        )?;
        if !vision_spans.is_empty() {
            debug_assert_eq!(ctrl_ptr, 0, "vision_spans splice must not run inside CUDA graph capture");
            let chunk_start = pos0 as usize;
            let chunk_end = chunk_start + rows;
            for sp in vision_spans {
                let sp_start = sp.token_start;
                let sp_end = sp.token_start + sp.token_len;
                let ov_start = chunk_start.max(sp_start);
                let ov_end = chunk_end.min(sp_end);
                if ov_start < ov_end {
                    let dst_row = ov_start - chunk_start;
                    let src_row = ov_start - sp_start;
                    let n_rows = ov_end - ov_start;
                    let src = &sp.embeds_bf16[src_row * h..(src_row + n_rows) * h];
                    unsafe {
                        self.stream.htod_async(
                            self.state.x.at(dst_row * h * 2),
                            src.as_ptr() as *const u8,
                            n_rows * h * 2,
                        )?;
                    }
                }
            }
        }

        let tap_ids: &[usize] = if capture_taps {
            self.drafter
                .as_ref()
                .map_or(&[], |d| d.cfg.target_layer_ids.as_slice())
        } else {
            &[]
        };
        let taps_ptr = self.state.d_taps.as_ref().map_or(0, |b| b.ptr());

        // 2. 52 Decoder layers
        for l in 0..self.cfg.num_layers {
            let lw = &self.weights.layers[l];
            let is_swa = self.cfg.layer_is_sliding[l];
            let kv_idx = self.state.layer_kv_idx[l];

            // Pre-attention centered RMSNorm
            self.mg.rmsnorm(
                &self.stream,
                self.state.x.ptr(),
                lw.input_layernorm.ptr(),
                self.state.h.ptr(),
                rows,
                h,
                eps,
                true,
            )?;

            // Stacked [Q; K; V; Gate] projection (single activation quant + single GEMM!)
            self.launch_fq4_linear(
                self.state.h.ptr(),
                h,
                &lw.qkvg_proj,
                self.state.qkvg.ptr(),
                qkvg_dim,
                rows,
                false,
                1.0,
                0.0,
            )?;

            // QK-norm + RoPE/NoPE + KV write + Split-KV FlashDecoding
            if is_swa {
                let ring = &self.state.swa_kv[kv_idx];
                self.mg.qk_norm_rope_swa_write(
                    &self.stream,
                    self.state.qkvg.ptr(),
                    qkvg_dim,
                    self.state.q_buf.ptr(),
                    ring.ring_k.ptr(),
                    ring.ring_v.ptr(),
                    rows,
                    qh,
                    kvh,
                    ring.ring_cap,
                    pos0,
                    eps,
                    self.cfg.layer_rope_theta[l],
                    ctrl_ptr,
                )?;
                self.mg.swa_attn(
                    &self.stream,
                    self.state.q_buf.ptr(),
                    ring.ring_k.ptr(),
                    ring.ring_v.ptr(),
                    rows,
                    qh,
                    kvh,
                    ring.ring_cap,
                    self.cfg.sliding_window,
                    pos0,
                    attn_scale,
                    self.state.attn_pm.ptr(),
                    self.state.attn_pl.ptr(),
                    self.state.attn_pacc.ptr(),
                    self.state.attn_out.ptr(),
                    ctrl_ptr,
                )?;
            } else {
                let gkv = &self.state.global_kv[kv_idx];
                self.mg.qk_norm_nope_global_write(
                    &self.stream,
                    self.state.qkvg.ptr(),
                    qkvg_dim,
                    self.state.q_buf.ptr(),
                    gkv.k_cache.ptr(),
                    gkv.k_scales_ptr(),
                    gkv.v_cache.ptr(),
                    gkv.v_scales_ptr(),
                    rows,
                    qh,
                    kvh,
                    self.state.max_ctx,
                    pos0,
                    eps,
                    gkv.kv_q4,
                    ctrl_ptr,
                )?;
                self.mg.global_attn(
                    &self.stream,
                    self.state.q_buf.ptr(),
                    gkv.k_cache.ptr(),
                    gkv.k_scales_ptr(),
                    gkv.v_cache.ptr(),
                    gkv.v_scales_ptr(),
                    rows,
                    qh,
                    kvh,
                    pos0,
                    attn_scale,
                    gkv.kv_q4,
                    self.state.attn_pm.ptr(),
                    self.state.attn_pl.ptr(),
                    self.state.attn_pacc.ptr(),
                    self.state.attn_out.ptr(),
                    ctrl_ptr,
                )?;
            }

            // Gated attention output: sigmoid(gate) * attn_out -> o_proj
            self.mg.sigmoid_gate_mul(
                &self.stream,
                self.state.attn_out.ptr(),
                self.state.qkvg.ptr(),
                qkvg_dim,
                gate_col_off,
                self.state.gated_attn.ptr(),
                rows,
                q_dim,
            )?;
            self.launch_fq4_linear(
                self.state.gated_attn.ptr(),
                q_dim,
                &lw.o_proj,
                self.state.h.ptr(),
                h,
                rows,
                false,
                1.0,
                0.0,
            )?;

            // Fused centered post-attention RMSNorm + residual add
            self.mg.post_norm_add(
                &self.stream,
                self.state.x.ptr(),
                self.state.h.ptr(),
                lw.post_attention_layernorm.ptr(),
                rows,
                h,
                post_eps,
            )?;

            // Pre-FFN centered RMSNorm -> stacked [gate; up] -> SwiGLU -> down_proj
            self.mg.rmsnorm(
                &self.stream,
                self.state.x.ptr(),
                lw.pre_feedforward_layernorm.ptr(),
                self.state.h.ptr(),
                rows,
                h,
                eps,
                true,
            )?;
            self.launch_fq4_linear(
                self.state.h.ptr(),
                h,
                &lw.gate_up_proj,
                self.state.mlp_gu.ptr(),
                2 * ff,
                rows,
                false,
                1.0,
                0.0,
            )?;
            self.linear.swiglu_split_bf16(
                &self.stream,
                self.state.mlp_gu.ptr(),
                self.state.mlp_act.ptr(),
                rows,
                ff,
                0.0,
            )?;
            self.launch_fq4_linear(
                self.state.mlp_act.ptr(),
                ff,
                &lw.down_proj,
                self.state.h.ptr(),
                h,
                rows,
                false,
                1.0,
                0.0,
            )?;

            // Fused centered post-FFN RMSNorm + residual add
            self.mg.post_norm_add(
                &self.stream,
                self.state.x.ptr(),
                self.state.h.ptr(),
                lw.post_feedforward_layernorm.ptr(),
                rows,
                h,
                post_eps,
            )?;

            // Optional DFlash-2 tap capture (output of 0-indexed layer `l` == input of layer `l+1`)
            if !tap_ids.is_empty() {
                if let Some(slot) = tap_ids.iter().position(|&id| id == l) {
                    self.mg.copy_tap(
                        &self.stream,
                        self.state.x.ptr(),
                        taps_ptr,
                        rows,
                        h,
                        tap_ids.len(),
                        slot,
                    )?;
                }
            }
        }

        // 3. Final standard RMSNorm (NO +1.0!) + lm_head + output_multiplier + tanh softcap
        if compute_logits_rows > 0 {
            let x_src = self.state.x.at(logits_from_row * h * 2);
            self.mg.rmsnorm(
                &self.stream,
                x_src,
                self.weights.norm.ptr(),
                self.state.h.ptr(),
                compute_logits_rows,
                h,
                eps,
                false,
            )?;
            self.launch_fq4_linear(
                self.state.h.ptr(),
                h,
                &self.weights.lm_head,
                self.state.logits.ptr(),
                self.cfg.vocab_size,
                compute_logits_rows,
                true,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
            )?;
            if run_argmax {
                self.mg.argmax_f32(
                    &self.stream,
                    self.state.logits.ptr(),
                    self.cfg.vocab_size,
                    compute_logits_rows,
                    self.state.argmax_pval.ptr(),
                    self.state.argmax_pidx.ptr(),
                    self.state.argmax_out.ptr(),
                )?;
            }
        }

        Ok(())
    }

    /// Run a small decode or speculative verify step (`1..=MAX_VERIFY_ROWS` tokens), using CUDA Driver Graph when enabled.
    fn forward_step_rows(
        &mut self,
        tokens: &[i32],
        pos0: usize,
        capture_taps: bool,
        run_argmax: bool,
    ) -> Result<(), Box<dyn Error>> {
        let rows = tokens.len();
        assert!(rows > 0 && rows <= MAX_VERIFY_ROWS);
        unsafe {
            std::ptr::copy_nonoverlapping(
                tokens.as_ptr(),
                self.state.h_tok_ids.as_mut_ptr() as *mut i32,
                rows,
            );
            self.stream
                .htod_async(self.state.d_tok_ids.ptr(), self.state.h_tok_ids.as_ptr(), rows * 4)?;
        }

        if self.graphs_enabled {
            unsafe {
                *(self.state.h_ctrl.as_mut_ptr() as *mut i64) = pos0 as i64;
                self.stream
                    .htod_async(self.state.d_ctrl.ptr(), self.state.h_ctrl.as_ptr(), 16)?;
            }
            let gkey = (rows, capture_taps, run_argmax);
            if !self.step_graphs.contains_key(&gkey) {
                let ctrl_ptr = self.state.d_ctrl.ptr();
                self.stream.begin_capture()?;
                if let Err(e) = self.launch_forward_body(
                    rows,
                    pos0 as i64,
                    ctrl_ptr,
                    &[],
                    capture_taps,
                    rows,
                    0,
                    run_argmax,
                ) {
                    self.stream.abort_capture();
                    return Err(e);
                }
                let exec = self.stream.end_capture_instantiate()?;
                self.step_graphs.insert(gkey, exec);
            }
            self.step_graphs[&gkey].launch(&self.stream)?;
        } else {
            self.launch_forward_body(rows, pos0 as i64, 0, &[], capture_taps, rows, 0, run_argmax)?;
        }
        Ok(())
    }

    /// Prefill prompt tail `tokens` starting at `self.state.pos`, splicing any overlapping
    /// `vision_spans`, ingesting DFlash-2 taps if loaded, and populating `self.state.last_logits_f32`
    /// from the final prompt token.
    fn forward_prefill(
        &mut self,
        tokens: &[i32],
        vision_spans: &[VisionEmbedSpan<'_>],
        capture_ctx_log: bool,
    ) -> Result<(), Box<dyn Error>> {
        let total = tokens.len();
        if total == 0 {
            return Ok(());
        }
        let has_dr = self.drafter.is_some();
        let h_dim = self.cfg.hidden_size;
        let dr_ring_cap = self.drafter.as_ref().map_or(0, DFlashGenDrafter::max_ring_cap);
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(MAX_PREFILL_CHUNK);
            let is_last = off + chunk == total;
            let pos0 = self.state.pos;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    tokens[off..off + chunk].as_ptr(),
                    self.state.h_tok_ids.as_mut_ptr() as *mut i32,
                    chunk,
                );
                self.stream.htod_async(
                    self.state.d_tok_ids.ptr(),
                    self.state.h_tok_ids.as_ptr(),
                    chunk * 4,
                )?;
            }
            self.launch_forward_body(
                chunk,
                pos0 as i64,
                0,
                vision_spans,
                has_dr,
                usize::from(is_last),
                chunk - 1,
                false,
            )?;

            if let Some(ref mut dr) = self.drafter {
                let taps_ptr = self.state.d_taps.as_ref().unwrap().ptr();
                dr.ingest_taps(
                    &self.stream,
                    &self.linear,
                    taps_ptr,
                    chunk,
                    pos0,
                    if capture_ctx_log {
                        Some(&mut self.state.dflash_ctx_log)
                    } else {
                        None
                    },
                )?;
                if capture_ctx_log && dr_ring_cap > 0 {
                    self.state.trim_dflash_ctx_log(h_dim, dr_ring_cap);
                }
            }

            if is_last {
                let v = self.cfg.vocab_size;
                unsafe {
                    self.stream.dtoh_async(
                        self.state.h_logits.as_mut_ptr(),
                        self.state.logits.ptr(),
                        v * 4,
                    )?;
                }
                self.stream.synchronize()?;
                let src = unsafe {
                    std::slice::from_raw_parts(self.state.h_logits.as_ptr() as *const f32, v)
                };
                self.state.last_logits_f32.clear();
                self.state.last_logits_f32.extend_from_slice(src);
                self.state.has_logits = true;
            } else {
                self.stream.synchronize()?;
            }

            self.state.pos += chunk;
            self.state
                .prefix_tokens
                .extend_from_slice(&tokens[off..off + chunk]);
            off += chunk;
        }
        Ok(())
    }

    fn read_argmax_rows(&mut self, rows: usize) -> Result<Vec<i32>, Box<dyn Error>> {
        unsafe {
            self.stream.dtoh_async(
                self.state.h_argmax.as_mut_ptr(),
                self.state.argmax_out.ptr(),
                rows * 4,
            )?;
        }
        self.stream.synchronize()?;
        let src = unsafe {
            std::slice::from_raw_parts(self.state.h_argmax.as_ptr() as *const i32, rows)
        };
        Ok(src.to_vec())
    }

    fn read_logits_rows(&mut self, rows: usize) -> Result<Vec<f32>, Box<dyn Error>> {
        let n = rows * self.cfg.vocab_size;
        unsafe {
            self.stream
                .dtoh_async(self.state.h_logits.as_mut_ptr(), self.state.logits.ptr(), n * 4)?;
        }
        self.stream.synchronize()?;
        let src = unsafe {
            std::slice::from_raw_parts(self.state.h_logits.as_ptr() as *const f32, n)
        };
        Ok(src.to_vec())
    }

    /// Generate streaming response (serial or DFlash-2 speculative).
    fn generate_stream_inner(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        let prompt = req.prompt_tokens;
        self.fwd_opts = req.fwd_opts;
        let use_cache = self.prefix_cache.enabled();
        let greedy = req.temperature <= 1e-5;
        let mut rng = splitmix64(req.seed.wrapping_add(0x9e37_79b9_7f4a_7c15));

        // 1. Prefix cache lookup + prompt prefill
        let pf_t0 = Instant::now();
        let req_vision_keys: Vec<VisionSpanKey> = req
            .vision_spans
            .iter()
            .map(VisionSpanKey::from_span)
            .collect();
        let hit = self.prefix_cache.prepare(
            &self.stream,
            &self.cfg,
            &mut self.state,
            prompt,
            &req_vision_keys,
        )?;
        let prefix_cached_tokens = hit.tokens;

        if hit.tokens == 0 {
            if let Some(ref mut dr) = self.drafter {
                dr.reset(0);
            }
        } else if hit.restored_from_ram {
            if let Some(ref mut dr) = self.drafter {
                dr.reset(self.state.dflash_ctx_from_pos as i64);
                if !self.state.dflash_ctx_log.is_empty() {
                    dr.ingest_saved_ctx_host(
                        &self.stream,
                        &self.linear,
                        &self.state.dflash_ctx_log,
                        self.state.dflash_ctx_from_pos,
                    )?;
                }
            }
        }

        if hit.tokens < prompt.len() {
            let tail = &prompt[hit.tokens..];
            self.forward_prefill(tail, req.vision_spans, use_cache)?;
        }
        self.state.prefix_vision_spans = req_vision_keys;
        let prefill_secs = pf_t0.elapsed().as_secs_f64();

        // Snapshot prompt prefix before generation mutates live state
        if use_cache {
            if let Some(ref mut dr) = self.drafter {
                dr.flush_ctx_log(&mut self.state.dflash_ctx_log);
                let rc = dr.max_ring_cap();
                if rc > 0 {
                    self.state.trim_dflash_ctx_log(self.cfg.hidden_size, rc);
                }
            }
            let _ = self.prefix_cache.save(&self.stream, &self.cfg, &self.state);
        }

        if req.max_tokens == 0 {
            return Ok(GenerateResult {
                prompt_tokens: prompt.len(),
                prefix_cached_tokens,
                prefix_from_disk: false,
                generated_tokens: Vec::new(),
                decode_steps: 0,
                prefill_secs,
                decode_secs: 0.0,
                spec_stats: SpecDecodeStats::default(),
                finish_reason: "length",
            });
        }

        // 2. Sample first generated token from prompt's final logits
        let dec_t0 = Instant::now();
        let mut generated = Vec::with_capacity(req.max_tokens.min(256));
        let mut finish_reason: &'static str = "length";
        let mut executed_steps = 0usize;
        let mut spec_stats = SpecDecodeStats::default();

        let first_tok = sample_logits_filtered(
            &self.state.last_logits_f32,
            req.temperature,
            req.top_p,
            req.min_p,
            &mut rng,
        );
        generated.push(first_tok);
        let mut cur_tok = first_tok;
        if self.is_eos(first_tok) {
            finish_reason = "stop";
            let _ = on_token(first_tok);
            return Ok(GenerateResult {
                prompt_tokens: prompt.len(),
                prefix_cached_tokens,
                prefix_from_disk: false,
                generated_tokens: generated,
                decode_steps: executed_steps,
                prefill_secs,
                decode_secs: dec_t0.elapsed().as_secs_f64(),
                spec_stats,
                finish_reason,
            });
        }
        if !on_token(first_tok) {
            return Ok(GenerateResult {
                prompt_tokens: prompt.len(),
                prefix_cached_tokens,
                prefix_from_disk: false,
                generated_tokens: generated,
                decode_steps: executed_steps,
                prefill_secs,
                decode_secs: dec_t0.elapsed().as_secs_f64(),
                spec_stats,
                finish_reason: "cancelled",
            });
        }

        let use_dflash = self.drafter.is_some() && req.max_drafts > 0;
        let dr_max_drafts = self
            .drafter
            .as_ref()
            .map_or(0, |d| d.cfg.block_size.saturating_sub(1))
            .min(MAX_VERIFY_ROWS - 1);
        let dr_min_ring_cap = self
            .drafter
            .as_ref()
            .map_or(0, DFlashGenDrafter::min_ring_cap);
        let swa_ring_cap = self
            .state
            .swa_kv
            .first()
            .map_or(usize::MAX, |s| s.ring_cap);
        let max_safe_wide_drafts = MAX_VERIFY_ROWS
            .min(dr_min_ring_cap)
            .min(swa_ring_cap)
            .saturating_sub(1);
        let wide_max_drafts = if use_dflash && self.use_ngram_lookup {
            req.max_drafts.min(max_safe_wide_drafts)
        } else {
            req.max_drafts.min(dr_max_drafts)
        };
        if use_dflash && self.use_ngram_lookup {
            self.ngram_index.clear();
            self.ngram_index.extend_tokens(prompt);
        }

        // 3. Main decode loop
        'decode: while generated.len() < req.max_tokens {
            if self.state.pos >= self.state.max_ctx {
                finish_reason = "length";
                break;
            }
            let remaining = req.max_tokens - generated.len();
            let ctx_room = self.state.max_ctx - self.state.pos;
            let draft_k = if use_dflash {
                req.max_drafts
                    .min(dr_max_drafts)
                    .min(remaining.saturating_sub(1))
                    .min(ctx_room.saturating_sub(1))
            } else {
                0
            };
            let wide_k = if use_dflash && self.use_ngram_lookup {
                wide_max_drafts
                    .min(remaining.saturating_sub(1))
                    .min(ctx_room.saturating_sub(1))
            } else {
                draft_k
            };

            if draft_k == 0 {
                // Serial 1-token graphed decode
                let pos0 = self.state.pos;
                let cap_taps = self.drafter.is_some();
                self.forward_step_rows(&[cur_tok], pos0, cap_taps, greedy)?;

                let next_tok = if greedy {
                    self.read_argmax_rows(1)?[0]
                } else {
                    let row = self.read_logits_rows(1)?;
                    let tok = sample_logits_filtered(
                        &row,
                        req.temperature,
                        req.top_p,
                        req.min_p,
                        &mut rng,
                    );
                    self.state.last_logits_f32 = row;
                    tok
                };

                if let Some(ref mut dr) = self.drafter {
                    let taps_ptr = self.state.d_taps.as_ref().unwrap().ptr();
                    dr.ingest_taps_async(
                        &self.stream,
                        &self.linear,
                        taps_ptr,
                        1,
                        pos0,
                        if use_cache {
                            Some(&mut self.state.dflash_ctx_log)
                        } else {
                            None
                        },
                    )?;
                }

                self.state.pos = pos0 + 1;
                self.state.prefix_tokens.push(cur_tok);
                if use_dflash && self.use_ngram_lookup {
                    self.ngram_index.record_accepted(0, false);
                    self.ngram_index.push_token(cur_tok);
                }
                self.state.has_logits = !greedy;
                executed_steps += 1;

                generated.push(next_tok);
                cur_tok = next_tok;
                if self.is_eos(next_tok) {
                    finish_reason = "stop";
                    let _ = on_token(next_tok);
                    break 'decode;
                }
                if !on_token(next_tok) {
                    finish_reason = "cancelled";
                    break 'decode;
                }
                continue;
            }

            // Speculative DFlash-2 + Hybrid FlatNgramIndex / Wide M=32 BurstEdit round
            let base_pos = self.state.pos;
            let t_draft = Instant::now();
            let lookup = if self.use_ngram_lookup {
                self.ngram_index.propose(cur_tok, wide_k.max(draft_k))
            } else {
                None
            };
            // Enter the single wide M=32 CUDA graph strictly on a full 31-token high-confidence
            // burst (shared `qualifies_wide_burst` predicate, determined solely by history),
            // skipping the 15-token DFlash-2 draft pass while keeping target tap ingestion synced.
            let take_wide_burst = wide_k == MAX_VERIFY_ROWS - 1
                && lookup
                    .as_ref()
                    .is_some_and(|lp| lp.qualifies_wide_burst(MAX_VERIFY_ROWS - 1));

            let h_dim = self.cfg.hidden_size;
            let vocab = self.cfg.vocab_size;
            let eps = self.cfg.rms_norm_eps;

            let (drafts, draft_dists, used_lookup) = if take_wide_burst {
                let lp = lookup.as_ref().unwrap();
                let burst_toks = lp.tokens[..MAX_VERIFY_ROWS - 1].to_vec();
                let burst_dists = if greedy {
                    Vec::new()
                } else {
                    burst_toks
                        .iter()
                        .map(|&t| vec![(t as usize, 1.0f64)])
                        .collect()
                };
                (burst_toks, burst_dists, true)
            } else {
                // Update `d_draft_tok_ids[0] = cur_tok` (4 bytes async upload; `[1..]` already hold `mask_token_id`!).
                unsafe {
                    *(self.state.h_draft_tok_ids.as_mut_ptr() as *mut i32) = cur_tok;
                    self.stream.htod_async(
                        self.state.d_draft_tok_ids.ptr(),
                        self.state.h_draft_tok_ids.as_ptr(),
                        4,
                    )?;
                }

                let dr = self.drafter.as_mut().expect("dflash drafter");
                let mg_ref = &self.mg;
                let emb_w = &self.weights.embed_tokens;
                let head_w = &self.weights.lm_head;
                let d_draft_toks = self.state.d_draft_tok_ids.ptr();

                let (model_drafts, model_dists, _slot_probs) = dr
                    .propose_gpu_embed_sampled_with_probs(
                        &self.stream,
                        &self.linear,
                        // Raw un-normed embed_tokens for DFlash-2 (`apply_norm = false`)!
                        |s, dst_x, block| {
                            mg_ref
                                .embed_fq4(s, d_draft_toks, emb_w, dst_x, block, eps, false)
                                .map_err(|e| Box::new(e) as Box<dyn Error>)
                        },
                        // Raw un-scaled, un-softcapped W4A16 lm_head for DFlash-2 (`out_mult=1.0, softcap=0.0`)!
                        |s, hn_ptr, logits_ptr, rows| {
                            mg_ref
                                .fq4_linear_w4a16(
                                    s, hn_ptr, h_dim, head_w, logits_ptr, vocab, rows, 0, vocab,
                                    true, 1.0, 0.0,
                                )
                                .map_err(|e| Box::new(e) as Box<dyn Error>)
                        },
                        cur_tok,
                        base_pos,
                        draft_k,
                        req.conf_threshold,
                        req.temperature,
                        req.top_p,
                        if greedy { None } else { Some(&mut rng) },
                    )?;

                if self.use_ngram_lookup {
                    let decision =
                        fuse_lookup_and_model_draft(lookup.as_ref(), &model_drafts, draft_k);
                    if decision.source != DraftSource::ModelOnly {
                        let d_dists = if greedy {
                            Vec::new()
                        } else {
                            build_hybrid_draft_dists(&decision, &model_dists)
                        };
                        (decision.tokens, d_dists, true)
                    } else {
                        (model_drafts, model_dists, false)
                    }
                } else {
                    (model_drafts, model_dists, false)
                }
            };
            spec_stats.draft_secs += t_draft.elapsed().as_secs_f64();

            let drafted = drafts.len().min(wide_k.max(draft_k));
            let mut verify_toks = Vec::with_capacity(1 + drafted);
            verify_toks.push(cur_tok);
            verify_toks.extend_from_slice(&drafts[..drafted]);

            // Verify `[cur_tok, d0, ..., d_{drafted-1}]` in ONE captured CUDA Graph pass!
            let t_verify = Instant::now();
            self.forward_step_rows(&verify_toks, base_pos, true, greedy)?;
            let (accepted, bonus, last_row_logits) = if greedy {
                let picks = self.read_argmax_rows(verify_toks.len())?;
                let mut acc = 0usize;
                let b = loop {
                    let pick = picks[acc];
                    if acc < drafted && pick == drafts[acc] {
                        acc += 1;
                    } else {
                        break pick;
                    }
                };
                (acc, b, None)
            } else {
                let flat = self.read_logits_rows(verify_toks.len())?;
                let (acc, b) = speculative_reject_sample_filtered(
                    &drafts[..drafted],
                    &draft_dists[..drafted],
                    &flat,
                    vocab,
                    req.temperature,
                    req.top_p,
                    req.min_p,
                    &mut rng,
                );
                let row_slice = flat[acc * vocab..(acc + 1) * vocab].to_vec();
                (acc, b, Some(row_slice))
            };
            spec_stats.verify_secs += t_verify.elapsed().as_secs_f64();
            executed_steps += 1;
            spec_stats.rounds += 1;
            spec_stats.total_drafted += drafted;
            spec_stats.total_accepted += accepted;

            // Emit accepted draft tokens + bonus/correction token, stopping cleanly on EOS / max_tokens / cancel.
            let mut emitted_accepted = 0usize;
            let mut stop_loop = false;
            for &dt in &drafts[..accepted] {
                emitted_accepted += 1;
                generated.push(dt);
                cur_tok = dt;
                if self.is_eos(dt) {
                    finish_reason = "stop";
                    let _ = on_token(dt);
                    stop_loop = true;
                    break;
                }
                if !on_token(dt) {
                    finish_reason = "cancelled";
                    stop_loop = true;
                    break;
                }
                if generated.len() >= req.max_tokens {
                    finish_reason = "length";
                    stop_loop = true;
                    break;
                }
            }

            let committed_rows = if stop_loop {
                // Keep exact KV rows for `[cur_tok, drafts[0..emitted_accepted-1]]` (the row that predicted the stop token).
                emitted_accepted
            } else {
                generated.push(bonus);
                cur_tok = bonus;
                if self.is_eos(bonus) {
                    finish_reason = "stop";
                    let _ = on_token(bonus);
                    stop_loop = true;
                } else if !on_token(bonus) {
                    finish_reason = "cancelled";
                    stop_loop = true;
                } else if generated.len() >= req.max_tokens {
                    finish_reason = "length";
                    stop_loop = true;
                }
                accepted + 1
            };

            // Commit target KV position & ingest exact committed tap rows into DFlash-2!
            let t_commit = Instant::now();
            if committed_rows > 0 {
                let taps_ptr = self.state.d_taps.as_ref().unwrap().ptr();
                let dr = self.drafter.as_mut().expect("dflash drafter");
                dr.ingest_taps_async(
                    &self.stream,
                    &self.linear,
                    taps_ptr,
                    committed_rows,
                    base_pos,
                    if use_cache {
                        Some(&mut self.state.dflash_ctx_log)
                    } else {
                        None
                    },
                )?;
                self.state.pos = base_pos + committed_rows;
                self.state
                    .prefix_tokens
                    .extend_from_slice(&verify_toks[..committed_rows]);
                if self.use_ngram_lookup {
                    self.ngram_index.record_accepted(accepted, used_lookup);
                    self.ngram_index
                        .extend_tokens(&verify_toks[..committed_rows]);
                }
                if !stop_loop {
                    if let Some(logits_vec) = last_row_logits {
                        self.state.last_logits_f32 = logits_vec;
                        self.state.has_logits = true;
                    } else {
                        self.state.has_logits = false;
                    }
                } else {
                    self.state.has_logits = false;
                }
            }
            spec_stats.commit_secs += t_commit.elapsed().as_secs_f64();

            if stop_loop {
                break 'decode;
            }
        }

        // Flush any deferred DFlash-2 ctx staging DMA before returning.
        if let Some(ref mut dr) = self.drafter {
            if use_cache {
                dr.flush_ctx_log(&mut self.state.dflash_ctx_log);
                let rc = dr.max_ring_cap();
                if rc > 0 {
                    self.state.trim_dflash_ctx_log(self.cfg.hidden_size, rc);
                }
            }
        }
        self.stream.synchronize()?;

        Ok(GenerateResult {
            prompt_tokens: prompt.len(),
            prefix_cached_tokens,
            prefix_from_disk: false,
            generated_tokens: generated,
            decode_steps: executed_steps,
            prefill_secs,
            decode_secs: dec_t0.elapsed().as_secs_f64(),
            spec_stats,
            finish_reason,
        })
    }
}

impl InferenceEngine for MuseGlimmerEngine {
    fn arch(&self) -> ModelArch {
        ModelArch::MuseGlimmer
    }

    fn chat_template(&self) -> ChatTemplateKind {
        ChatTemplateKind::MuseGlimmer
    }

    fn load_summary(&self) -> &LoadSummary {
        &self.summary
    }

    fn decode_settings(&self) -> Option<String> {
        Some(format!(
            "weights={} kv={} dflash2={}",
            if self.use_w4a8 { "fq4-w4a8" } else { "fq4-w4a16" },
            if self.state.kv_q4 {
                "swa-bf16+global-fq4"
            } else {
                "bf16"
            },
            if let Some(ref dr) = self.drafter {
                format!("block={}", dr.cfg.block_size)
            } else {
                "off".to_owned()
            }
        ))
    }

    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }

    fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    fn vision_spec(&self) -> Option<VisionSpec> {
        self.vision_spec.clone()
    }

    fn encode_images(
        &mut self,
        images: &[DecodedImage],
    ) -> Result<Vec<EncodedImage>, Box<dyn Error>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let Some(spec) = self.vision_spec.as_ref() else {
            return Err("this Muse-Glimmer checkpoint does not include a vision encoder".into());
        };
        encode_images_on_demand(
            spec,
            &self.ctx,
            &self.stream,
            &self.linear,
            None,
            &self.ckpt_dir,
            images,
        )
    }

    fn pool_stats(&self) -> PoolStats {
        PoolStats::default()
    }

    fn reset_pool_stats(&mut self) {}

    fn apply_forward_options(&mut self, opts: ForwardOpts) {
        self.fwd_opts = opts;
    }

    fn expert_hits(&self) -> &[u64] {
        &[]
    }

    fn health(&self) -> EngineHealth {
        EngineHealth {
            arch: ModelArch::MuseGlimmer.as_str(),
            pure_attention: true,
            drafter: self.drafter.is_some(),
            vision: self.vision_spec.is_some(),
            max_ctx: self.state.max_ctx,
            vram_slots: 0,
            ram_slots: 0,
            vram_am_pinned: 0,
            ram_am_pinned: 0,
            address_protected_layers: Vec::new(),
        }
    }

    fn think_token_ids(&self) -> Option<(i32, i32)> {
        None
    }

    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        let prompt = req.prompt_tokens;
        if prompt.is_empty() {
            return Err("Muse-Glimmer prompt cannot be empty".into());
        }
        if prompt.len() > self.state.max_ctx {
            return Err(format!(
                "Muse-Glimmer prompt length {} exceeds max_ctx {}",
                prompt.len(),
                self.state.max_ctx
            )
            .into());
        }
        validate_vision_spans(prompt.len(), self.cfg.hidden_size, req.vision_spans)?;

        let res = self.generate_stream_inner(req, on_token);
        if res.is_err() {
            let _ = self.stream.synchronize();
            self.state.reset();
            if let Some(ref mut dr) = self.drafter {
                dr.reset(0);
            }
            self.step_graphs.clear();
        }
        res
    }
}

// -----------------------------------------------------------------------------
// Deterministic Sampling & Lossless Speculative Rejection Verification
// -----------------------------------------------------------------------------

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn rand_f64(rng: &mut u64) -> f64 {
    *rng = splitmix64(*rng);
    ((*rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn argmax_f32(logits: &[f32]) -> i32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i32
}

/// Build filtered normalized probability distribution (temperature + min_p + top_p).
fn build_target_probs(logits: &[f32], temperature: f32, top_p: f32, min_p: f32) -> Vec<(usize, f64)> {
    let inv_t = 1.0 / (temperature as f64);
    let mut max_l = f64::NEG_INFINITY;
    for &v in logits {
        let fv = v as f64;
        if fv.is_finite() && fv > max_l {
            max_l = fv;
        }
    }
    if !max_l.is_finite() {
        return vec![(0, 1.0)];
    }

    // Softmax weights; apply min_p threshold in log-space before sorting for speed.
    let min_p_log_cut = if min_p > 0.0 && min_p < 1.0 {
        (min_p as f64).ln()
    } else {
        f64::NEG_INFINITY
    };
    let mut cands: Vec<(usize, f64)> = Vec::with_capacity(256);
    let mut total = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let dl = (v as f64 - max_l) * inv_t;
        if dl >= min_p_log_cut && dl > -35.0 {
            let p = dl.exp();
            total += p;
            cands.push((i, p));
        }
    }
    if cands.is_empty() || total <= 0.0 {
        return vec![(argmax_f32(logits) as usize, 1.0)];
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let tp = (top_p as f64).clamp(1e-6, 1.0);
    let mut kept = Vec::with_capacity(cands.len().min(128));
    let mut cum = 0.0f64;
    let cutoff = tp * total;
    for (id, p) in cands {
        kept.push((id, p));
        cum += p;
        if cum >= cutoff {
            break;
        }
    }
    let inv_sum = 1.0 / cum;
    for (_, p) in &mut kept {
        *p *= inv_sum;
    }
    kept
}

fn sample_from_probs(probs: &[(usize, f64)], rng: &mut u64) -> i32 {
    let u = rand_f64(rng);
    let mut acc = 0.0f64;
    for &(id, p) in probs {
        acc += p;
        if u < acc {
            return id as i32;
        }
    }
    probs.last().map_or(0, |&(id, _)| id as i32)
}

fn sample_logits_filtered(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    min_p: f32,
    rng: &mut u64,
) -> i32 {
    if temperature <= 1e-5 {
        return argmax_f32(logits);
    }
    let probs = build_target_probs(logits, temperature, top_p, min_p);
    sample_from_probs(&probs, rng)
}

/// Exact lossless Leviathan/Chen rejection sampling with sparse top-16 draft distributions.
fn speculative_reject_sample_filtered(
    drafts: &[i32],
    draft_dists: &[Vec<(usize, f64)>],
    flat_logits: &[f32],
    vocab: usize,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    rng: &mut u64,
) -> (usize, i32) {
    let mut accepted = 0usize;
    for i in 0..drafts.len() {
        let row = &flat_logits[i * vocab..(i + 1) * vocab];
        let p_tgt = build_target_probs(row, temperature, top_p, min_p);
        let tok = drafts[i] as usize;
        let pt = p_tgt
            .iter()
            .find(|&&(id, _)| id == tok)
            .map_or(0.0, |&(_, p)| p);
        let qt = draft_dists
            .get(i)
            .and_then(|d| d.iter().find(|&&(id, _)| id == tok))
            .map_or(0.0, |&(_, q)| q);
        let accept_prob = if qt <= 0.0 {
            if pt > 0.0 { 1.0 } else { 0.0 }
        } else {
            (pt / qt).min(1.0)
        };
        if rand_f64(rng) < accept_prob {
            accepted += 1;
        } else {
            // Residual distribution `norm(max(0, p_tgt - q_draft))`
            let q_dist = draft_dists.get(i).map(Vec::as_slice).unwrap_or(&[]);
            let mut resid: Vec<(usize, f64)> = Vec::with_capacity(p_tgt.len());
            let mut rsum = 0.0f64;
            for &(id, p) in &p_tgt {
                let q = q_dist
                    .iter()
                    .find(|&&(qid, _)| qid == id)
                    .map_or(0.0, |&(_, qp)| qp);
                let diff = (p - q).max(0.0);
                if diff > 0.0 {
                    resid.push((id, diff));
                    rsum += diff;
                }
            }
            let corr = if rsum > 0.0 {
                let inv = 1.0 / rsum;
                for (_, p) in &mut resid {
                    *p *= inv;
                }
                sample_from_probs(&resid, rng)
            } else {
                sample_from_probs(&p_tgt, rng)
            };
            return (accepted, corr);
        }
    }
    // All drafts accepted -> sample bonus token from row `drafts.len()`
    let last_row = &flat_logits[drafts.len() * vocab..(drafts.len() + 1) * vocab];
    let bonus = sample_logits_filtered(last_row, temperature, top_p, min_p, rng);
    (accepted, bonus)
}

/// Build lossless per-position draft distributions for a hybrid lookup decision at `T > 0`.
///
/// For [`DraftSource::LookupAgreed`], the branch decision was conditioned on the model drafter's
/// sampled prefix agreeing with the lookup; preserving `model_dists` for that agreed prefix
/// ensures the unconditional proposal law matches across both branches, while positions past
/// the agreed prefix (reached only after the prefix is accepted) and history-only strong/wide
/// lookups safely use exact delta distributions `[(tok, 1.0)]`.
fn build_hybrid_draft_dists(
    decision: &HybridDraftDecision,
    model_dists: &[Vec<(usize, f64)>],
) -> Vec<Vec<(usize, f64)>> {
    let keep_model = match decision.source {
        DraftSource::LookupAgreed => model_dists
            .len()
            .min(MIN_AGREE_TOKENS)
            .min(decision.tokens.len()),
        _ => 0,
    };
    let mut out = Vec::with_capacity(decision.tokens.len());
    for (i, &tok) in decision.tokens.iter().enumerate() {
        if i < keep_model {
            out.push(model_dists[i].clone());
        } else {
            out.push(vec![(tok as usize, 1.0f64)]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash_gen::DFlashGenConfig;
    use crate::engine::{detect_model_arch, preflight_engine_cpu};

    #[test]
    fn muse_glimmer_cpu_preflight_and_drafter_config() {
        let dir = Path::new("/mnt/models/m3tis/Muse-Glimmer-1.5-30B-INT4");
        if !dir.join("config.json").exists() {
            return;
        }
        assert_eq!(detect_model_arch(dir).unwrap(), ModelArch::MuseGlimmer);
        assert_eq!(
            preflight_engine_cpu(dir, Path::new(""), &LoadOptions::default()).unwrap(),
            ModelArch::MuseGlimmer
        );
        let cfg = MuseGlimmerEngine::preflight_cpu(dir).unwrap();
        assert_eq!(cfg.num_layers, 52);
        assert_eq!(cfg.hidden_size, 6656);
        assert_eq!(cfg.intermediate_size, 19968);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.vocab_size, 202_048);
        assert_eq!(cfg.num_swa_layers(), 39);
        assert_eq!(cfg.num_global_layers(), 13);
        assert!(cfg.eos_tokens.contains(&200_001));
        assert!(cfg.eos_tokens.contains(&200_008));

        let sibling = discover_sibling_assistant(dir).expect("must auto-discover -assistant sibling");
        let df_cfg = DFlashGenConfig::from_dir(&sibling).unwrap();
        assert!(df_cfg.is_dflash2);
        assert_eq!(df_cfg.num_layers, 5);
        assert_eq!(df_cfg.hidden_size, 6656);
        assert_eq!(df_cfg.block_size, 16);
        assert_eq!(df_cfg.mask_token_id, 201_818);
        assert_eq!(df_cfg.target_layer_ids, vec![1, 13, 25, 37, 49]);
        assert_eq!(df_cfg.layer_sliding_windows, vec![2048; 5]);
        assert_eq!(df_cfg.layer_is_causal, vec![false; 5]);
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr = String::from("{");
        let mut off = 0usize;
        for (i, (name, dtype, shape, data)) in tensors.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let shape_s = shape
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let end = off + data.len();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{off},{end}]}}"
            ));
            off = end;
        }
        hdr.push('}');
        let hbytes = hdr.as_bytes();
        let mut out = Vec::with_capacity(8 + hbytes.len() + off);
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hbytes);
        for (_, _, _, data) in tensors {
            out.extend_from_slice(data);
        }
        std::fs::write(path, out).unwrap();
    }

    fn push_fq4_synth(
        tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        n: usize,
        k: usize,
        seed: &mut u64,
    ) {
        assert_eq!(k % 256, 0);
        let groups = k / 256;
        let mut packed = vec![0u8; n * (k / 2)];
        let mut sc = vec![0u8; n * groups * 2];
        let mut off = vec![0u8; n * groups * 2];
        // Varied per-group fp16 scales and offsets so non-exact FP32 sums exercise group-order parity!
        const SC_POOL: [u16; 8] = [0x20CD, 0x2266, 0x239A, 0x24CD, 0x259A, 0x2666, 0x2733, 0x2800];
        const OFF_POOL: [u16; 8] = [0xC700, 0xC733, 0xC766, 0xC780, 0xC79A, 0xC7CD, 0xC800, 0xC6CC];
        for r in 0..n {
            for g in 0..groups {
                *seed = splitmix64(*seed);
                let idx = (r * groups + g) * 2;
                let sc_bits = SC_POOL[(*seed as usize) & 7];
                let off_bits = OFF_POOL[((*seed >> 8) as usize) & 7];
                sc[idx..idx + 2].copy_from_slice(&sc_bits.to_le_bytes());
                off[idx..idx + 2].copy_from_slice(&off_bits.to_le_bytes());
            }
            for b in 0..(k / 2) {
                *seed = splitmix64(*seed);
                let q0 = (*seed & 0xF) as u8;
                let q1 = ((*seed >> 4) & 0xF) as u8;
                packed[r * (k / 2) + b] = q0 | (q1 << 4);
            }
        }
        tensors.push((format!("{prefix}.weight_packed"), "U8", vec![n, k / 2], packed));
        tensors.push((format!("{prefix}.weight_scale"), "F16", vec![n, groups], sc));
        tensors.push((format!("{prefix}.weight_offset"), "F16", vec![n, groups], off));
    }

    fn push_bf16_const(
        tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        val: f32,
    ) {
        let n: usize = shape.iter().product();
        let bits = m3tis_format::exl3_ref::f32_to_bf16(val).to_le_bytes();
        let mut data = Vec::with_capacity(n * 2);
        for _ in 0..n {
            data.extend_from_slice(&bits);
        }
        tensors.push((name.to_owned(), "BF16", shape, data));
    }

    #[test]
    fn muse_glimmer_synthetic_e2e_dflash2_prefix_cache_and_recovery() {
        struct DirGuard(std::path::PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let base = std::env::temp_dir().join(format!(
            "m3tis_mg_synth_{}_{}",
            std::process::id(),
            splitmix64(0xfeed_face) & 0xffff
        ));
        let _guard = DirGuard(base.clone());
        let ckpt = base.join("SynthGlimmer-INT4");
        let asst = base.join("SynthGlimmer-INT4-assistant");
        std::fs::create_dir_all(&ckpt).unwrap();
        std::fs::create_dir_all(&asst).unwrap();

        // H=1024, FF=1536 -> K >= 1024 (4..6 groups) on every projection so W4A8 4-group unroll + tail are exercised!
        let h = 1024usize;
        let ff = 1536usize;
        let qh = 8usize;
        let kvh = 2usize;
        let hd = 128usize;
        let q_dim = qh * hd;
        let kv_dim = kvh * hd;
        let vocab = 512usize;
        let n_layers = 4usize;
        let swin = 16usize;

        std::fs::write(
            ckpt.join("config.json"),
            format!(
                r#"{{
                  "architectures": ["MuseGlimmerForConditionalGeneration"],
                  "model_type": "muse_glimmer",
                  "quantization_config": {{"quant_method": "fractional_q4", "bits": 4, "group_size": 256}},
                  "text_config": {{
                    "model_type": "muse_glimmer_text",
                    "hidden_size": {h},
                    "intermediate_size": {ff},
                    "num_hidden_layers": {n_layers},
                    "num_attention_heads": {qh},
                    "num_key_value_heads": {kvh},
                    "head_dim": {hd},
                    "vocab_size": {vocab},
                    "max_position_embeddings": 1024,
                    "sliding_window": {swin},
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.19611613513818404,
                    "final_logit_softcapping": 20.0,
                    "bos_token_id": 1,
                    "eos_token_id": [2, 3]
                  }}
                }}"#
            ),
        )
        .unwrap();

        let mut seed = 0x55aa_1337u64;
        let mut tlist: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        push_fq4_synth(&mut tlist, "model.language_model.embed_tokens", vocab, h, &mut seed);
        push_fq4_synth(&mut tlist, "lm_head", vocab, h, &mut seed);
        push_bf16_const(&mut tlist, "model.language_model.norm.weight", vec![h], 1.0);
        for l in 0..n_layers {
            let lp = format!("model.language_model.layers.{l}");
            // Centered RMSNorm weights start near 0.0 -> (1 + 0.0) = 1.0
            push_bf16_const(&mut tlist, &format!("{lp}.input_layernorm.weight"), vec![h], 0.0);
            push_bf16_const(&mut tlist, &format!("{lp}.post_attention_layernorm.weight"), vec![h], 0.0);
            push_bf16_const(&mut tlist, &format!("{lp}.pre_feedforward_layernorm.weight"), vec![h], 0.0);
            push_bf16_const(&mut tlist, &format!("{lp}.post_feedforward_layernorm.weight"), vec![h], 0.0);
            push_fq4_synth(&mut tlist, &format!("{lp}.self_attn.q_proj"), q_dim, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.self_attn.k_proj"), kv_dim, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.self_attn.v_proj"), kv_dim, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.self_attn.gate_proj"), q_dim, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.self_attn.o_proj"), h, q_dim, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.mlp.gate_proj"), ff, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.mlp.up_proj"), ff, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.mlp.down_proj"), h, ff, &mut seed);
        }
        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tlist
            .iter()
            .map(|(n, dt, sh, d)| (n.as_str(), *dt, sh.clone(), d.clone()))
            .collect();
        write_safetensors(&ckpt.join("model.safetensors"), &refs);

        // Build matching synthetic fractional_q4 DFlash-2 assistant
        std::fs::write(
            asst.join("config.json"),
            format!(
                r#"{{
                  "architectures": ["DFlash2DraftModel"],
                  "model_type": "qwen3",
                  "hidden_size": {h},
                  "intermediate_size": {ff},
                  "num_hidden_layers": 2,
                  "num_attention_heads": {qh},
                  "num_key_value_heads": {kvh},
                  "head_dim": {hd},
                  "vocab_size": {vocab},
                  "rms_norm_eps": 1e-5,
                  "rope_parameters": {{"rope_theta": 500000.0, "rope_type": "default"}},
                  "sliding_window": {swin},
                  "is_causal": false,
                  "layer_types": ["sliding_attention", "sliding_attention"],
                  "dflash_config": {{
                    "block_size": 8,
                    "mask_token_id": 500,
                    "target_layer_ids": [0, 2],
                    "conv_kernel_size": 2,
                    "conv_group_size": 16,
                    "selector_rank": 32,
                    "selector_top_k": 16
                  }},
                  "quantization_config": {{"quant_method": "fractional_q4", "bits": 4, "group_size": 256}}
                }}"#
            ),
        )
        .unwrap();

        let mut dlist: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        push_fq4_synth(&mut dlist, "fc", h, 2 * h, &mut seed);
        push_bf16_const(&mut dlist, "hidden_norm.weight", vec![h], 1.0);
        push_bf16_const(&mut dlist, "norm.weight", vec![h], 1.0);
        push_bf16_const(&mut dlist, "candidate_selector.hidden_projection.weight", vec![32, h], 0.01);
        push_bf16_const(&mut dlist, "candidate_selector.predecessor_codebook", vec![vocab, 32], 0.01);
        push_bf16_const(&mut dlist, "candidate_selector.successor_codebook", vec![vocab, 32], 0.01);
        let dyn_dim = 4 * (h / 16);
        for l in 0..2 {
            let lp = format!("layers.{l}");
            push_bf16_const(&mut dlist, &format!("{lp}.input_layernorm.weight"), vec![h], 1.0);
            push_bf16_const(&mut dlist, &format!("{lp}.post_attention_layernorm.weight"), vec![h], 1.0);
            push_bf16_const(&mut dlist, &format!("{lp}.self_attn.q_norm.weight"), vec![hd], 1.0);
            push_bf16_const(&mut dlist, &format!("{lp}.self_attn.k_norm.weight"), vec![hd], 1.0);
            push_bf16_const(&mut dlist, &format!("{lp}.attention_conv.base_kernel"), vec![2, 2, h], 0.5);
            push_bf16_const(&mut dlist, &format!("{lp}.attention_conv.kernel_projection.weight"), vec![dyn_dim, h], 0.01);
            push_bf16_const(&mut dlist, &format!("{lp}.mlp_conv.base_kernel"), vec![2, 2, h], 0.5);
            push_bf16_const(&mut dlist, &format!("{lp}.mlp_conv.kernel_projection.weight"), vec![dyn_dim, h], 0.01);
            push_fq4_synth(&mut dlist, &format!("{lp}.self_attn.q_proj"), q_dim, h, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.self_attn.k_proj"), kv_dim, h, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.self_attn.v_proj"), kv_dim, h, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.self_attn.o_proj"), h, q_dim, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.mlp.gate_proj"), ff, h, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.mlp.up_proj"), ff, h, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.mlp.down_proj"), h, ff, &mut seed);
        }
        let drefs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = dlist
            .iter()
            .map(|(n, dt, sh, d)| (n.as_str(), *dt, sh.clone(), d.clone()))
            .collect();
        write_safetensors(&asst.join("model.safetensors"), &drefs);

        let ctx = CudaContext::new(0).expect("cuda ctx");
        let opts = LoadOptions {
            max_ctx: 128,
            prefix_cache_slots: 2,
            ..LoadOptions::default()
        };
        let mut engine = MuseGlimmerEngine::load(&ctx, &ckpt, &opts).expect("load synth muse_glimmer");
        assert!(engine.has_drafter(), "must auto-load sibling DFlash-2 assistant");

        // Prompt longer than sliding_window=16 to exercise SWA wrap-around + Global NoPE Q4 KV!
        let prompt: Vec<i32> = (10..34).collect();
        fn mk_req(p: &[i32], max_tokens: usize, max_drafts: usize, temp: f32) -> GenerateRequest<'_> {
            GenerateRequest {
                prompt_tokens: p,
                vision_spans: &[],
                max_tokens,
                max_drafts,
                conf_threshold: 0.0,
                temperature: temp,
                top_p: 0.95,
                min_p: 0.0,
                seed: 42,
                fwd_opts: ForwardOpts::default(),
            }
        }

        // 1. Serial greedy baseline (`max_drafts = 0`)
        let serial = engine
            .generate_stream(&mk_req(&prompt, 12, 0, 0.0), &mut |_| true)
            .expect("serial greedy");
        assert_eq!(serial.generated_tokens.len(), 12);

        // 2. DFlash-2 speculative greedy (`max_drafts = 7`) must match serial token-for-token!
        //    Also hits RAM prefix cache from run #1!
        let spec = engine
            .generate_stream(&mk_req(&prompt, 12, 7, 0.0), &mut |_| true)
            .expect("spec greedy");
        assert_eq!(spec.prefix_cached_tokens, prompt.len());
        assert!(spec.spec_stats.rounds > 0);
        assert_eq!(
            spec.generated_tokens, serial.generated_tokens,
            "DFlash-2 greedy tokens must match serial greedy exactly"
        );

        // 3. Multi-turn prefix extension (live-state hit + prefill tail + DFlash-2 decode)
        let mut ext_prompt = prompt.clone();
        ext_prompt.extend_from_slice(&[99, 100, 101]);
        let ext_cached = engine
            .generate_stream(&mk_req(&ext_prompt, 8, 7, 0.0), &mut |_| true)
            .expect("ext cached");
        assert_eq!(ext_cached.prefix_cached_tokens, prompt.len());

        // Compare against completely fresh cold run (prefix_cache disabled)
        let cold_opts = LoadOptions {
            max_ctx: 128,
            prefix_cache_slots: 0,
            disable_drafter: true,
            ..LoadOptions::default()
        };
        let mut cold_eng = MuseGlimmerEngine::load(&ctx, &ckpt, &cold_opts).unwrap();
        let ext_cold = cold_eng
            .generate_stream(&mk_req(&ext_prompt, 8, 0, 0.0), &mut |_| true)
            .expect("ext cold");
        assert_eq!(
            ext_cached.generated_tokens, ext_cold.generated_tokens,
            "RAM-snapshot prefix restore + tail prefill + DFlash-2 must match cold decode exactly"
        );

        // 4. Stochastic speculative decode produces valid tokens cleanly
        let stoch = engine
            .generate_stream(&mk_req(&prompt, 8, 7, 0.8), &mut |_| true)
            .expect("stochastic spec");
        assert_eq!(stoch.generated_tokens.len(), 8);
        assert!(stoch.generated_tokens.iter().all(|&t| (0..vocab as i32).contains(&t)));

        // 5. Error recovery: over-long prompt (> max_ctx=256) errors cleanly and next valid request still matches exact baseline!
        let too_long: Vec<i32> = vec![5; 300];
        assert!(engine
            .generate_stream(&mk_req(&too_long, 4, 7, 0.0), &mut |_| true)
            .is_err());
        let after_err = engine
            .generate_stream(&mk_req(&prompt, 12, 7, 0.0), &mut |_| true)
            .expect("recover after error");
        assert_eq!(after_err.generated_tokens, serial.generated_tokens);

        // 6. Pre-allocation drafter validation rejects vocab mismatch, block_size 0/-1, bad mask_id, dup taps cleanly!
        let bad_asst = base.join("BadAssistant");
        std::fs::create_dir_all(&bad_asst).unwrap();
        // Copy valid drafter weights alongside each bad config so failures come from pre-load validation, not missing weights!
        std::fs::copy(asst.join("model.safetensors"), bad_asst.join("model.safetensors")).unwrap();
        let valid_cfg = std::fs::read_to_string(asst.join("config.json")).unwrap();
        for (label, from, to, want_err) in [
            ("vocab mismatch", format!("\"vocab_size\": {vocab}"), "\"vocab_size\": 64".to_owned(), "vocab_size"),
            ("block_size 0", "\"block_size\": 8".to_owned(), "\"block_size\": 0".to_owned(), "block_size"),
            ("block_size -1", "\"block_size\": 8".to_owned(), "\"block_size\": -1".to_owned(), "block_size"),
            ("bad mask_id", "\"mask_token_id\": 500".to_owned(), "\"mask_token_id\": 999999".to_owned(), "mask_token_id"),
            ("dup target_layer_ids", "\"target_layer_ids\": [0, 2]".to_owned(), "\"target_layer_ids\": [2, 2]".to_owned(), "duplicate layer"),
        ] {
            std::fs::write(bad_asst.join("config.json"), valid_cfg.replace(&from, &to)).unwrap();
            let bad_opts = LoadOptions {
                max_ctx: 128,
                drafter_dir: Some(bad_asst.clone()),
                ..LoadOptions::default()
            };
            let err = match MuseGlimmerEngine::load(&ctx, &ckpt, &bad_opts) {
                Ok(_) => panic!("expected pre-load drafter rejection for {label}"),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains(want_err),
                "unexpected error for {label}: got '{err}', expected substring '{want_err}'"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn muse_glimmer_synthetic_vision_e2e_and_prefix_collision_safety() {
        use crate::vision::f32_to_bf16;
        let base = std::env::temp_dir().join(format!(
            "m3tis_mg_vis_synth_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let ckpt = base.join("Muse-Glimmer-Vis-Synth");
        std::fs::create_dir_all(&ckpt).unwrap();

        let h = 256usize;
        let ff = 256usize;
        let qh = 2usize;
        let kvh = 2usize;
        let hd = 128usize;
        let q_dim = qh * hd;
        let kv_dim = kvh * hd;
        let vocab = 512usize;
        let swin = 16usize;

        // Vision tower: non-square image 56x84 -> grid 4x6 (24 patches, 6 merged tokens),
        // pos_emb 2x2 -> 6 separate 2x2 windows in layer 0 ("window_attention") + 1 global
        // segment in layer 1 ("full_attention"), with `use_ij_pos_encoding: true`.
        let vh = 128usize;
        let vff = 256usize;
        let vnh = 4usize;
        let vhd = vh / vnh; // 32
        let ps = 14usize;
        let ms = 2usize;
        let pt = 2usize;
        let pe_h = 2usize;
        let pe_w = 2usize;
        let patch_dim = pt * 3 * ps * ps; // 1176
        let out_h = vh * ms * ms; // 512
        let proj_h = 256usize;
        let img_tok = 505i32;

        std::fs::write(
            ckpt.join("config.json"),
            format!(
                r#"{{
                  "architectures": ["MuseGlimmerForConditionalGeneration"],
                  "model_type": "muse_glimmer",
                  "image_token_id": {img_tok},
                  "out_hidden_size": {out_h},
                  "projector_hidden_size": {proj_h},
                  "projector_hidden_act": "gelu",
                  "text_config": {{
                    "model_type": "muse_glimmer_text",
                    "hidden_size": {h},
                    "intermediate_size": {ff},
                    "num_hidden_layers": 2,
                    "num_attention_heads": {qh},
                    "num_key_value_heads": {kvh},
                    "head_dim": {hd},
                    "vocab_size": {vocab},
                    "sliding_window": {swin},
                    "max_position_embeddings": 1024,
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.25,
                    "final_logit_softcapping": 20.0,
                    "bos_token_id": 1,
                    "eos_token_id": 2,
                    "pad_token_id": 0,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 0]
                  }},
                  "vision_config": {{
                    "model_type": "muse_glimmer_vision",
                    "hidden_size": {vh},
                    "intermediate_size": {vff},
                    "num_hidden_layers": 2,
                    "num_attention_heads": {vnh},
                    "patch_size": {ps},
                    "patch_temporal": {pt},
                    "merge_size": {ms},
                    "pos_emb_height": {pe_h},
                    "pos_emb_width": {pe_w},
                    "use_ij_pos_encoding": true,
                    "layer_norm_eps": 1e-5,
                    "hidden_act": "gelu",
                    "rope_parameters": {{"rope_theta": 10000.0, "rope_type": "default"}},
                    "layer_types": ["window_attention", "full_attention"]
                  }},
                  "quantization_config": {{"quant_method": "fractional_q4", "bits": 4, "group_size": 256}}
                }}"#
            ),
        )
        .unwrap();

        let mut seed = 0x5150_7777_1234_abcd_u64;
        let next_f = |s: &mut u64| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((*s >> 40) as i32) - 8_388_608) as f32 / 8_388_608.0
        };
        let f32_to_f16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32;
            let frac = bits & 0x7fffff;
            if exp == 255 {
                return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
            }
            let new_exp = exp - 127 + 15;
            if new_exp >= 31 {
                return sign | 0x7c00;
            }
            if new_exp <= 0 {
                if new_exp < -10 {
                    return sign;
                }
                let mant = (frac | 0x800000) >> (1 - new_exp);
                let round = (mant + 0x1000 + ((mant >> 13) & 1)) >> 13;
                return sign | (round as u16);
            }
            let round = frac + 0x0fff + ((frac >> 13) & 1);
            if round >= 0x800000 {
                sign | (((new_exp + 1) as u16) << 10)
            } else {
                sign | ((new_exp as u16) << 10) | ((round >> 13) as u16)
            }
        };
        let f16_to_f32 = |h: u16| -> f32 {
            let sign = ((h >> 15) & 1) as u32;
            let exp = ((h >> 10) & 0x1f) as u32;
            let frac = (h & 0x3ff) as u32;
            if exp == 0 {
                if frac == 0 {
                    f32::from_bits(sign << 31)
                } else {
                    let s = if sign != 0 { -1.0f32 } else { 1.0f32 };
                    s * (frac as f32) * 2.0f32.powi(-24)
                }
            } else if exp == 31 {
                f32::from_bits((sign << 31) | 0x7f80_0000 | (frac << 13))
            } else {
                f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
            }
        };
        let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits((b as u32) << 16) };

        let mut list: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let wp = "model.language_model";
        push_fq4_synth(&mut list, &format!("{wp}.embed_tokens"), vocab, h, &mut seed);
        push_fq4_synth(&mut list, "lm_head", vocab, h, &mut seed);
        push_bf16_const(&mut list, &format!("{wp}.norm.weight"), vec![h], 1.0);
        for l in 0..2 {
            let lp = format!("{wp}.layers.{l}");
            push_bf16_const(&mut list, &format!("{lp}.input_layernorm.weight"), vec![h], 0.0);
            push_bf16_const(&mut list, &format!("{lp}.post_attention_layernorm.weight"), vec![h], 0.0);
            push_bf16_const(&mut list, &format!("{lp}.pre_feedforward_layernorm.weight"), vec![h], 0.0);
            push_bf16_const(&mut list, &format!("{lp}.post_feedforward_layernorm.weight"), vec![h], 0.0);
            push_fq4_synth(&mut list, &format!("{lp}.self_attn.q_proj"), q_dim, h, &mut seed);
            push_fq4_synth(&mut list, &format!("{lp}.self_attn.k_proj"), kv_dim, h, &mut seed);
            push_fq4_synth(&mut list, &format!("{lp}.self_attn.v_proj"), kv_dim, h, &mut seed);
            push_fq4_synth(&mut list, &format!("{lp}.self_attn.gate_proj"), q_dim, h, &mut seed);
            push_fq4_synth(&mut list, &format!("{lp}.self_attn.o_proj"), h, q_dim, &mut seed);
            push_fq4_synth(&mut list, &format!("{lp}.mlp.gate_proj"), ff, h, &mut seed);
            push_fq4_synth(&mut list, &format!("{lp}.mlp.up_proj"), ff, h, &mut seed);
            push_fq4_synth(&mut list, &format!("{lp}.mlp.down_proj"), h, ff, &mut seed);
        }

        // Helpers that push vision tensors AND return exact BF16-dequantized FP32 values for CPU reference.
        let push_bf16_rand = |list: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                                  name: &str,
                                  shape: Vec<usize>,
                                  scale: f32,
                                  bias_add: f32,
                                  seed: &mut u64|
         -> Vec<f32> {
            let n: usize = shape.iter().product();
            let mut raw = Vec::with_capacity(n * 2);
            let mut fvals = Vec::with_capacity(n);
            for _ in 0..n {
                let b = f32_to_bf16(next_f(seed) * scale + bias_add);
                raw.extend_from_slice(&b.to_le_bytes());
                fvals.push(bf16_to_f32(b));
            }
            list.push((name.to_owned(), "BF16", shape, raw));
            fvals
        };
        let push_q4_affine = |list: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                                  base_name: &str,
                                  n: usize,
                                  k: usize,
                                  seed: &mut u64|
         -> Vec<f32> {
            let groups = k / 32;
            let mut pk = vec![0u8; n * (k / 2)];
            let mut sc = Vec::with_capacity(n * groups * 2);
            let mut mn = Vec::with_capacity(n * groups * 2);
            let mut sc_f = Vec::with_capacity(n * groups);
            let mut mn_f = Vec::with_capacity(n * groups);
            for _ in 0..(n * groups) {
                let sh = f32_to_f16(0.01 + 0.02 * (next_f(seed) * 0.5 + 0.5));
                let mh = f32_to_f16(-0.15 + 0.05 * next_f(seed));
                sc.extend_from_slice(&sh.to_le_bytes());
                mn.extend_from_slice(&mh.to_le_bytes());
                sc_f.push(f16_to_f32(sh));
                mn_f.push(f16_to_f32(mh));
            }
            let mut deq = vec![0.0f32; n * k];
            for r in 0..n {
                for b in 0..(k / 2) {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let byte = (*seed >> 40) as u8;
                    pk[r * (k / 2) + b] = byte;
                    let g = (2 * b) / 32;
                    let s = sc_f[r * groups + g];
                    let m = mn_f[r * groups + g];
                    deq[r * k + 2 * b] = bf16_to_f32(f32_to_bf16(((byte & 0xF) as f32).mul_add(s, m)));
                    deq[r * k + 2 * b + 1] = bf16_to_f32(f32_to_bf16(((byte >> 4) as f32).mul_add(s, m)));
                }
            }
            list.push((format!("{base_name}.weight_packed"), "U8", vec![n, k / 2], pk));
            list.push((format!("{base_name}.weight_scale"), "F16", vec![n, groups], sc));
            list.push((format!("{base_name}.weight_min"), "F16", vec![n, groups], mn));
            deq
        };
        let push_i8_sym = |list: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                               base_name: &str,
                               n: usize,
                               k: usize,
                               seed: &mut u64|
         -> Vec<f32> {
            let groups = k / 32;
            let mut w_raw = vec![0u8; n * k];
            let mut sc = Vec::with_capacity(n * groups * 2);
            let mut sc_f = Vec::with_capacity(n * groups);
            for _ in 0..(n * groups) {
                let sh = f32_to_f16(0.002 + 0.003 * (next_f(seed) * 0.5 + 0.5));
                sc.extend_from_slice(&sh.to_le_bytes());
                sc_f.push(f16_to_f32(sh));
            }
            let mut deq = vec![0.0f32; n * k];
            for r in 0..n {
                for c in 0..k {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let qi = ((*seed >> 48) as i8).clamp(-127, 127);
                    w_raw[r * k + c] = qi as u8;
                    let s = sc_f[r * groups + c / 32];
                    deq[r * k + c] = bf16_to_f32(f32_to_bf16((qi as f32) * s));
                }
            }
            list.push((format!("{base_name}.weight"), "I8", vec![n, k], w_raw));
            list.push((format!("{base_name}.weight_scale"), "F16", vec![n, groups], sc));
            deq
        };

        let patch_w = push_bf16_rand(&mut list, "model.vision_tower.patch_embedder.patch_embedding.weight", vec![vh, patch_dim], 0.05, 0.0, &mut seed);
        let pos_tbl = push_bf16_rand(&mut list, "model.vision_tower.patch_embedder.position_embedding_table.weight", vec![pe_h * pe_w, vh], 0.2, 0.0, &mut seed);
        let ln_pre_w = push_bf16_rand(&mut list, "model.vision_tower.ln_pre.weight", vec![vh], 0.1, 1.0, &mut seed);
        let ln_pre_b = push_bf16_rand(&mut list, "model.vision_tower.ln_pre.bias", vec![vh], 0.05, 0.0, &mut seed);
        let ln_post_w = push_bf16_rand(&mut list, "model.vision_tower.ln_post.weight", vec![vh], 0.1, 1.0, &mut seed);
        let ln_post_b = push_bf16_rand(&mut list, "model.vision_tower.ln_post.bias", vec![vh], 0.05, 0.0, &mut seed);

        struct RefBlock {
            n1w: Vec<f32>, n1b: Vec<f32>,
            n2w: Vec<f32>, n2b: Vec<f32>,
            wq: Vec<f32>, bq: Vec<f32>,
            wk: Vec<f32>, bk: Vec<f32>,
            wv: Vec<f32>, bv: Vec<f32>,
            wp: Vec<f32>, bp: Vec<f32>,
            fc1: Vec<f32>, b1: Vec<f32>,
            fc2: Vec<f32>, b2: Vec<f32>,
            is_win: bool,
        }
        let mut ref_blocks = Vec::new();
        for l in 0..2 {
            let p = format!("model.vision_tower.layers.{l}");
            ref_blocks.push(RefBlock {
                n1w: push_bf16_rand(&mut list, &format!("{p}.norm1.weight"), vec![vh], 0.1, 1.0, &mut seed),
                n1b: push_bf16_rand(&mut list, &format!("{p}.norm1.bias"), vec![vh], 0.05, 0.0, &mut seed),
                n2w: push_bf16_rand(&mut list, &format!("{p}.norm2.weight"), vec![vh], 0.1, 1.0, &mut seed),
                n2b: push_bf16_rand(&mut list, &format!("{p}.norm2.bias"), vec![vh], 0.05, 0.0, &mut seed),
                wq: push_q4_affine(&mut list, &format!("{p}.attn.q_proj"), vh, vh, &mut seed),
                bq: push_bf16_rand(&mut list, &format!("{p}.attn.q_proj.bias"), vec![vh], 0.05, 0.0, &mut seed),
                wk: push_q4_affine(&mut list, &format!("{p}.attn.k_proj"), vh, vh, &mut seed),
                bk: push_bf16_rand(&mut list, &format!("{p}.attn.k_proj.bias"), vec![vh], 0.05, 0.0, &mut seed),
                wv: push_i8_sym(&mut list, &format!("{p}.attn.v_proj"), vh, vh, &mut seed),
                bv: push_bf16_rand(&mut list, &format!("{p}.attn.v_proj.bias"), vec![vh], 0.05, 0.0, &mut seed),
                wp: push_q4_affine(&mut list, &format!("{p}.attn.proj"), vh, vh, &mut seed),
                bp: push_bf16_rand(&mut list, &format!("{p}.attn.proj.bias"), vec![vh], 0.05, 0.0, &mut seed),
                fc1: push_q4_affine(&mut list, &format!("{p}.mlp.fc1"), vff, vh, &mut seed),
                b1: push_bf16_rand(&mut list, &format!("{p}.mlp.fc1.bias"), vec![vff], 0.05, 0.0, &mut seed),
                fc2: push_i8_sym(&mut list, &format!("{p}.mlp.fc2"), vh, vff, &mut seed),
                b2: push_bf16_rand(&mut list, &format!("{p}.mlp.fc2.bias"), vec![vh], 0.05, 0.0, &mut seed),
                is_win: l == 0,
            });
        }
        let ad_fc1 = push_bf16_rand(&mut list, "model.vision_adapter.fc1.weight", vec![proj_h, out_h], 0.05, 0.0, &mut seed);
        let ad_fc2 = push_bf16_rand(&mut list, "model.vision_adapter.fc2.weight", vec![proj_h, proj_h], 0.05, 0.0, &mut seed);
        let vis_proj = push_bf16_rand(&mut list, "model.vision_projection.weight", vec![h, proj_h], 0.05, 0.0, &mut seed);

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = list
            .iter()
            .map(|(n, dt, sh, d)| (n.as_str(), *dt, sh.clone(), d.clone()))
            .collect();
        write_safetensors(&ckpt.join("model.safetensors"), &refs);

        let ctx = CudaContext::new(0).expect("cuda ctx");
        let opts = LoadOptions {
            max_ctx: 128,
            prefix_cache_slots: 4,
            disable_drafter: true,
            ..LoadOptions::default()
        };
        let mut engine = MuseGlimmerEngine::load(&ctx, &ckpt, &opts).expect("load vision synth");
        assert!(engine.health().vision, "health().vision must be true");
        let vspec = engine.vision_spec().expect("vision_spec must be Some");
        assert_eq!(vspec.arch_name(), "muse_glimmer_vision");
        assert_eq!(vspec.image_token_id(), img_tok);

        // Two distinct non-square 84x56 (W=84, H=56 -> grid_h=4, grid_w=6 -> 6 tokens) images!
        let mk_img = |phase: u32| {
            let (w, ht) = (84u32, 56u32);
            let mut rgba = Vec::with_capacity((w * ht * 4) as usize);
            for y in 0..ht {
                for x in 0..w {
                    rgba.push(((x * 3 + phase * 41) & 0xFF) as u8);
                    rgba.push(((y * 4 + phase * 83) & 0xFF) as u8);
                    rgba.push((((x ^ y) * 5 + phase * 127) & 0xFF) as u8);
                    rgba.push(255);
                }
            }
            DecodedImage::from_rgba(w, ht, rgba, false).unwrap()
        };
        let img_a = mk_img(1);
        let img_b = mk_img(2);
        let lay_a = vspec.plan_image(&img_a).unwrap();
        assert_eq!(lay_a.grid_thw, [1, 4, 6]);
        assert_eq!(lay_a.token_count, 6);

        let (free_before, _) = ctx.mem_info().unwrap();
        let enc = engine.encode_images(&[img_a.clone(), img_b.clone()]).expect("encode_images");
        let (free_after, _) = ctx.mem_info().unwrap();
        assert_eq!(enc.len(), 2);
        assert_eq!(enc[0].token_count, 6);
        assert_eq!(enc[0].hidden_size, h);
        assert!(
            free_before.abs_diff(free_after) <= 16 * 1024 * 1024,
            "vision encode leaked GPU memory: before={free_before} after={free_after}"
        );

        // Multi-image single-pass batching with mixed aspect ratios/sizes (84x56 + 56x112)
        // must be bit-for-bit identical to encoding each image individually!
        let img_c = {
            let (w, ht) = (56u32, 112u32); // grid_h=8, grid_w=4 -> 32 patches, 8 tokens (different from img_a's 4x6!)
            let mut rgba = Vec::with_capacity((w * ht * 4) as usize);
            for y in 0..ht {
                for x in 0..w {
                    rgba.push(((x * 7 + y * 2) & 0xFF) as u8);
                    rgba.push(((y * 5 + 19) & 0xFF) as u8);
                    rgba.push((((x + y) * 9) & 0xFF) as u8);
                    rgba.push(255);
                }
            }
            DecodedImage::from_rgba(w, ht, rgba, false).unwrap()
        };
        let enc_mixed = engine
            .encode_images(&[img_a.clone(), img_c.clone()])
            .expect("mixed-size batched encode");
        let enc_a_solo = engine.encode_images(&[img_a.clone()]).expect("solo img_a");
        let enc_c_solo = engine.encode_images(&[img_c.clone()]).expect("solo img_c");
        assert_eq!(enc_mixed[0].embeds_bf16, enc_a_solo[0].embeds_bf16, "batched img_a != solo img_a");
        assert_eq!(enc_mixed[1].embeds_bf16, enc_c_solo[0].embeds_bf16, "batched img_c != solo img_c");
        assert_eq!(enc_mixed[0].embeds_bf16, enc[0].embeds_bf16, "same-size batch != mixed-size batch");

        // Exact CPU FP32 reference for img_a through the entire ViT + adapter + projection + perception_emb_norm
        let pre = m3tis_format::image::preprocess_muse_glimmer_image(
            &img_a,
            ps as u32,
            ms as u32,
            pt as u32,
            4096,
            1.0 / 255.0,
            m3tis_format::image::MUSE_GLIMMER_IMAGE_MEAN,
            m3tis_format::image::MUSE_GLIMMER_IMAGE_STD,
        )
        .unwrap();
        let n_p = 24usize;
        let qbf = |v: &mut [f32]| {
            for x in v.iter_mut() {
                *x = bf16_to_f32(f32_to_bf16(*x));
            }
        };
        let lin_cpu = |x: &[f32], w: &[f32], b: Option<&[f32]>, rows: usize, n: usize, k: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; rows * n];
            for r in 0..rows {
                for j in 0..n {
                    let mut s = 0.0f64;
                    for i in 0..k {
                        s += x[r * k + i] as f64 * w[j * k + i] as f64;
                    }
                    let mut v = bf16_to_f32(f32_to_bf16(s as f32));
                    if let Some(bv) = b {
                        v = bf16_to_f32(f32_to_bf16(v + bv[j]));
                    }
                    out[r * n + j] = v;
                }
            }
            out
        };
        let ln_cpu = |x: &[f32], w: &[f32], b: &[f32], rows: usize, d: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; rows * d];
            for r in 0..rows {
                let row = &x[r * d..(r + 1) * d];
                let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
                let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
                let inv = (var + 1e-5).sqrt().recip();
                for c in 0..d {
                    let v = (((row[c] as f64 - mean) * inv) * w[c] as f64 + b[c] as f64) as f32;
                    out[r * d + c] = bf16_to_f32(f32_to_bf16(v));
                }
            }
            out
        };
        let gelu_exact = |v: f32| -> f32 {
            // Abramowitz-Stegun / libm-equivalent exact erf via Taylor/asymptotic (accurate to <1e-7)
            let x = (v as f64) * std::f64::consts::FRAC_1_SQRT_2;
            let sign = if x < 0.0 { -1.0 } else { 1.0 };
            let ax = x.abs();
            let t = 1.0 / (1.0 + 0.3275911 * ax);
            let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
            let erf = sign * (1.0 - poly * (-ax * ax).exp());
            (0.5 * (v as f64) * (1.0 + erf)) as f32
        };

        let pv_q: Vec<f32> = pre.pixel_values_patches.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        let mut x_ref = lin_cpu(&pv_q, &patch_w, None, n_p, vh, patch_dim);
        let (idx4, wt4) = crate::vision::muse_glimmer_vision::build_muse_glimmer_pos_embed_interp(4, 6, pe_h, pe_w, true);
        for r in 0..n_p {
            for c in 0..vh {
                let mut pe = 0.0f32;
                for t in 0..4 {
                    pe += wt4[r * 4 + t] * pos_tbl[idx4[r * 4 + t] as usize * vh + c];
                }
                let pe_b = bf16_to_f32(f32_to_bf16(pe));
                x_ref[r * vh + c] = bf16_to_f32(f32_to_bf16(x_ref[r * vh + c] + pe_b));
            }
        }
        x_ref = ln_cpu(&x_ref, &ln_pre_w, &ln_pre_b, n_p, vh);
        let (widx, ridx, cu_win, pos_wh) =
            crate::vision::muse_glimmer_vision::build_muse_glimmer_window_plan(4, 6, pe_h, pe_w);
        assert_eq!(cu_win, vec![0, 4, 8, 12, 16, 20, 24]);
        let mut xw = vec![0.0f32; n_p * vh];
        for (i, &oi) in widx.iter().enumerate() {
            xw[i * vh..(i + 1) * vh].copy_from_slice(&x_ref[oi as usize * vh..(oi as usize + 1) * vh]);
        }
        let full_cu = [0usize, n_p];
        for blk in &ref_blocks {
            let xn = ln_cpu(&xw, &blk.n1w, &blk.n1b, n_p, vh);
            let mut q = lin_cpu(&xn, &blk.wq, Some(&blk.bq), n_p, vh, vh);
            let mut k = lin_cpu(&xn, &blk.wk, Some(&blk.bk), n_p, vh, vh);
            let v = lin_cpu(&xn, &blk.wv, Some(&blk.bv), n_p, vh, vh);
            // 2D RoPE
            let half = vhd / 2;
            let qtr = vhd / 4;
            for r in 0..n_p {
                for hh in 0..vnh {
                    for p in 0..half {
                        let axis = if p < qtr { 0 } else { 1 };
                        let kf = if p < qtr { p } else { p - qtr };
                        let inv_f = 1.0f32 / 10_000.0f32.powf((2.0 * kf as f32) / half as f32);
                        let ang = (pos_wh[r * 2 + axis] as f32) * inv_f;
                        let sn = bf16_to_f32(f32_to_bf16(ang.sin()));
                        let cs = bf16_to_f32(f32_to_bf16(ang.cos()));
                        let b = (r * vnh + hh) * vhd;
                        let (q0, q1) = (q[b + p], q[b + p + half]);
                        q[b + p] = bf16_to_f32(f32_to_bf16(q0 * cs - q1 * sn));
                        q[b + p + half] = bf16_to_f32(f32_to_bf16(q1 * cs + q0 * sn));
                        let (k0, k1) = (k[b + p], k[b + p + half]);
                        k[b + p] = bf16_to_f32(f32_to_bf16(k0 * cs - k1 * sn));
                        k[b + p + half] = bf16_to_f32(f32_to_bf16(k1 * cs + k0 * sn));
                    }
                }
            }
            let mut ao = vec![0.0f32; n_p * vh];
            let segs: &[usize] = if blk.is_win { &cu_win } else { &full_cu };
            let sc = (vhd as f64).sqrt().recip();
            for pair in segs.windows(2) {
                let (s0, s1) = (pair[0], pair[1]);
                for hh in 0..vnh {
                    for qr in s0..s1 {
                        let mut scores = Vec::with_capacity(s1 - s0);
                        let mut mx = f64::NEG_INFINITY;
                        for kr in s0..s1 {
                            let mut dot = 0.0f64;
                            for d in 0..vhd {
                                dot += q[(qr * vnh + hh) * vhd + d] as f64
                                    * k[(kr * vnh + hh) * vhd + d] as f64;
                            }
                            let sv = dot * sc;
                            mx = mx.max(sv);
                            scores.push(sv);
                        }
                        let exps: Vec<f64> = scores.iter().map(|&sv| (sv - mx).exp()).collect();
                        let denom: f64 = exps.iter().sum();
                        for d in 0..vhd {
                            let mut acc = 0.0f64;
                            for (ki, &w_e) in exps.iter().enumerate() {
                                acc += (w_e / denom) * v[((s0 + ki) * vnh + hh) * vhd + d] as f64;
                            }
                            ao[(qr * vnh + hh) * vhd + d] = bf16_to_f32(f32_to_bf16(acc as f32));
                        }
                    }
                }
            }
            let pr = lin_cpu(&ao, &blk.wp, Some(&blk.bp), n_p, vh, vh);
            for i in 0..xw.len() {
                xw[i] = bf16_to_f32(f32_to_bf16(xw[i] + pr[i]));
            }
            let xn2 = ln_cpu(&xw, &blk.n2w, &blk.n2b, n_p, vh);
            let mut mh = lin_cpu(&xn2, &blk.fc1, Some(&blk.b1), n_p, vff, vh);
            for mv in &mut mh {
                *mv = bf16_to_f32(f32_to_bf16(gelu_exact(*mv)));
            }
            let mo = lin_cpu(&mh, &blk.fc2, Some(&blk.b2), n_p, vh, vff);
            for i in 0..xw.len() {
                xw[i] = bf16_to_f32(f32_to_bf16(xw[i] + mo[i]));
            }
        }
        // Un-window -> ln_post -> pixel_shuffle -> adapter -> projection -> perception_emb_norm
        let mut xu = vec![0.0f32; n_p * vh];
        for (i, &wi) in ridx.iter().enumerate() {
            xu[i * vh..(i + 1) * vh].copy_from_slice(&xw[wi as usize * vh..(wi as usize + 1) * vh]);
        }
        xu = ln_cpu(&xu, &ln_post_w, &ln_post_b, n_p, vh);
        let mut shuf = vec![0.0f32; 6 * out_h];
        for br in 0..2 {
            for bc in 0..3 {
                let tok = br * 3 + bc;
                for d in 0..vh {
                    for ir in 0..2 {
                        for ic in 0..2 {
                            let sr = (br * 2 + ir) * 6 + (bc * 2 + ic);
                            shuf[tok * out_h + d * 4 + ir * 2 + ic] = xu[sr * vh + d];
                        }
                    }
                }
            }
        }
        let mut a1 = lin_cpu(&shuf, &ad_fc1, None, 6, proj_h, out_h);
        for v in &mut a1 { *v = gelu_exact(*v); }
        qbf(&mut a1);
        let mut a2 = lin_cpu(&a1, &ad_fc2, None, 6, proj_h, proj_h);
        for v in &mut a2 { *v = gelu_exact(*v); }
        qbf(&mut a2);
        let mut vp = lin_cpu(&a2, &vis_proj, None, 6, h, proj_h);
        for tok in 0..6 {
            let row = &mut vp[tok * h..(tok + 1) * h];
            let ms_v = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / h as f64;
            let inv = (ms_v + 1e-5).sqrt().recip() as f32;
            for v in row {
                *v = bf16_to_f32(f32_to_bf16(*v * inv));
            }
        }
        let mut max_vis_err = 0.0f32;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (i, &got_b) in enc[0].embeds_bf16.iter().enumerate() {
            let gv = bf16_to_f32(got_b);
            assert!(gv.is_finite());
            max_vis_err = max_vis_err.max((gv - vp[i]).abs());
            dot += gv as f64 * vp[i] as f64;
            na += (gv as f64).powi(2);
            nb += (vp[i] as f64).powi(2);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(
            max_vis_err <= 0.04 && cos > 0.99995,
            "Muse-Glimmer synthetic ViT-G/14 parity failed: max_err={max_vis_err} cos={cos:.6}"
        );

        // Multimodal LLM splicing + prefix-cache collision safety!
        let prompt = vec![1, 10, img_tok, img_tok, img_tok, img_tok, img_tok, img_tok, 20, 21];
        let span_a = [VisionEmbedSpan {
            token_start: 2,
            token_len: 6,
            grid_thw: enc[0].grid_thw,
            embeds_bf16: &enc[0].embeds_bf16,
            content_sha256: enc[0].content_sha256,
        }];
        let span_b = [VisionEmbedSpan {
            token_start: 2,
            token_len: 6,
            grid_thw: enc[1].grid_thw,
            embeds_bf16: &enc[1].embeds_bf16,
            content_sha256: enc[1].content_sha256,
        }];
        fn mk_vreq<'a>(p: &'a [i32], sp: &'a [VisionEmbedSpan<'a>]) -> GenerateRequest<'a> {
            GenerateRequest {
                prompt_tokens: p,
                vision_spans: sp,
                max_tokens: 4,
                max_drafts: 0,
                conf_threshold: 0.0,
                temperature: 0.0,
                top_p: 0.95,
                min_p: 0.0,
                seed: 7,
                fwd_opts: ForwardOpts::default(),
            }
        }

        let run_a1 = engine.generate_stream(&mk_vreq(&prompt, &span_a), &mut |_| true).unwrap();
        assert_eq!(run_a1.prefix_cached_tokens, 0);
        let logits_a1 = engine.state.last_logits_f32.clone();

        // Same prompt + same image A -> exact RAM snapshot hit!
        let run_a2 = engine.generate_stream(&mk_vreq(&prompt, &span_a), &mut |_| true).unwrap();
        assert_eq!(run_a2.prefix_cached_tokens, prompt.len());
        assert_eq!(run_a2.generated_tokens, run_a1.generated_tokens);

        // Identical token IDs + DIFFERENT image B -> MUST miss cache and produce distinct logits!
        let run_b1 = engine.generate_stream(&mk_vreq(&prompt, &span_b), &mut |_| true).unwrap();
        assert_eq!(run_b1.prefix_cached_tokens, 0, "different image must not hit image A's prefix!");
        let logits_diff = logits_a1
            .iter()
            .zip(&engine.state.last_logits_f32)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(logits_diff > 1e-4, "spliced image B must change LLM logits (diff={logits_diff})");

        // Multi-turn extension on image B hits cached prefix B cleanly!
        let mut ext_b = prompt.clone();
        ext_b.extend_from_slice(&[30, 31]);
        let run_b_ext = engine.generate_stream(&mk_vreq(&ext_b, &span_b), &mut |_| true).unwrap();
        assert_eq!(run_b_ext.prefix_cached_tokens, prompt.len());

        // Invalid vision span (out of range) returns Err cleanly WITHOUT corrupting cached image A replay!
        let bad_span = [VisionEmbedSpan {
            token_start: 8,
            token_len: 6,
            grid_thw: enc[0].grid_thw,
            embeds_bf16: &enc[0].embeds_bf16,
            content_sha256: enc[0].content_sha256,
        }];
        assert!(engine.generate_stream(&mk_vreq(&prompt, &bad_span), &mut |_| true).is_err());
        let run_a3 = engine.generate_stream(&mk_vreq(&prompt, &span_a), &mut |_| true).unwrap();
        assert_eq!(run_a3.prefix_cached_tokens, prompt.len());
        assert_eq!(run_a3.generated_tokens, run_a1.generated_tokens);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn muse_glimmer_synthetic_wide_m32_burst_edit_and_parity() {
        struct DirGuard(std::path::PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let base = std::env::temp_dir().join(format!(
            "m3tis_mg_m32_{}_{}",
            std::process::id(),
            splitmix64(0x9e37_79b9) & 0xffff
        ));
        let _guard = DirGuard(base.clone());
        let ckpt = base.join("SynthGlimmerM32-INT4");
        let asst = base.join("SynthGlimmerM32-INT4-assistant");
        std::fs::create_dir_all(&ckpt).unwrap();
        std::fs::create_dir_all(&asst).unwrap();

        let h = 1024usize;
        let ff = 1536usize;
        let qh = 8usize;
        let kvh = 2usize;
        let hd = 128usize;
        let q_dim = qh * hd;
        let kv_dim = kvh * hd;
        let vocab = 512usize;
        let n_layers = 4usize;
        let swin = 64usize; // >= MAX_VERIFY_ROWS so wide M=32 BurstEdit + M=32 DFlash-2 ingest graphs engage!

        std::fs::write(
            ckpt.join("config.json"),
            format!(
                r#"{{
                  "architectures": ["MuseGlimmerForConditionalGeneration"],
                  "model_type": "muse_glimmer",
                  "quantization_config": {{"quant_method": "fractional_q4", "bits": 4, "group_size": 256}},
                  "text_config": {{
                    "model_type": "muse_glimmer_text",
                    "hidden_size": {h},
                    "intermediate_size": {ff},
                    "num_hidden_layers": {n_layers},
                    "num_attention_heads": {qh},
                    "num_key_value_heads": {kvh},
                    "head_dim": {hd},
                    "vocab_size": {vocab},
                    "max_position_embeddings": 1024,
                    "sliding_window": {swin},
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.2,
                    "final_logit_softcapping": 20.0,
                    "bos_token_id": 1,
                    "eos_token_id": [2, 3]
                  }}
                }}"#
            ),
        )
        .unwrap();

        fn push_fq4_const(
            tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
            prefix: &str,
            n: usize,
            k: usize,
            sc_f16: u16,
            off_f16: u16,
            q_nib: u8,
        ) {
            let groups = k / 256;
            let byte = (q_nib & 0xF) | ((q_nib & 0xF) << 4);
            let packed = vec![byte; n * (k / 2)];
            let mut sc = Vec::with_capacity(n * groups * 2);
            let mut off = Vec::with_capacity(n * groups * 2);
            for _ in 0..(n * groups) {
                sc.extend_from_slice(&sc_f16.to_le_bytes());
                off.extend_from_slice(&off_f16.to_le_bytes());
            }
            tensors.push((format!("{prefix}.weight_packed"), "U8", vec![n, k / 2], packed));
            tensors.push((format!("{prefix}.weight_scale"), "F16", vec![n, groups], sc));
            tensors.push((format!("{prefix}.weight_offset"), "F16", vec![n, groups], off));
        }

        let mut seed = 0x1234_5678u64;
        let mut tlist: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        // Positive embeddings + tiny residual deltas -> final RMSNorm output stays ~+1.0 in every dim.
        push_fq4_const(&mut tlist, "model.language_model.embed_tokens", vocab, h, 0x2400, 0x3800, 1);
        // Controlled lm_head: row 42 has logit ~+3.17 (strict greedy argmax), row 43 has ~+1.60
        // (stochastic competitor at T=0.8), all other rows have negative weights.
        {
            let groups = h / 256;
            let mut packed = vec![0x11u8; vocab * (h / 2)];
            let mut sc = vec![0u8; vocab * groups * 2];
            let mut off = vec![0u8; vocab * groups * 2];
            for r in 0..vocab {
                let (sc_b, off_b) = match r {
                    42 => (0x2400u16, 0x0000u16), // (1 + 0) * 0.015625 -> logit ~ +3.17
                    43 => (0x2000u16, 0x0000u16), // (1 + 0) * 0.0078125 -> logit ~ +1.60
                    _ => (0x2000u16, 0xCC00u16),  // (q - 16) * 0.0078125 < 0 -> negative logit
                };
                for g in 0..groups {
                    let idx = (r * groups + g) * 2;
                    sc[idx..idx + 2].copy_from_slice(&sc_b.to_le_bytes());
                    off[idx..idx + 2].copy_from_slice(&off_b.to_le_bytes());
                }
                if r != 42 && r != 43 {
                    for b in 0..(h / 2) {
                        seed = splitmix64(seed);
                        packed[r * (h / 2) + b] = (seed & 0xFF) as u8;
                    }
                }
            }
            tlist.push(("lm_head.weight_packed".to_owned(), "U8", vec![vocab, h / 2], packed));
            tlist.push(("lm_head.weight_scale".to_owned(), "F16", vec![vocab, groups], sc));
            tlist.push(("lm_head.weight_offset".to_owned(), "F16", vec![vocab, groups], off));
        }
        push_bf16_const(&mut tlist, "model.language_model.norm.weight", vec![h], 1.0);
        for l in 0..n_layers {
            let lp = format!("model.language_model.layers.{l}");
            push_bf16_const(&mut tlist, &format!("{lp}.input_layernorm.weight"), vec![h], 0.0);
            // Centered post-norm (1 + w = 0.05): preserves real non-zero W4A8 attn/MLP residuals
            // while keeping x strictly positive so final RMSNorm stays ~+1.0 and argmax == 42.
            push_bf16_const(&mut tlist, &format!("{lp}.post_attention_layernorm.weight"), vec![h], -0.95);
            push_bf16_const(&mut tlist, &format!("{lp}.pre_feedforward_layernorm.weight"), vec![h], 0.0);
            push_bf16_const(&mut tlist, &format!("{lp}.post_feedforward_layernorm.weight"), vec![h], -0.95);
            push_fq4_synth(&mut tlist, &format!("{lp}.self_attn.q_proj"), q_dim, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.self_attn.k_proj"), kv_dim, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.self_attn.v_proj"), kv_dim, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.self_attn.gate_proj"), q_dim, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.self_attn.o_proj"), h, q_dim, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.mlp.gate_proj"), ff, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.mlp.up_proj"), ff, h, &mut seed);
            push_fq4_synth(&mut tlist, &format!("{lp}.mlp.down_proj"), h, ff, &mut seed);
        }
        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tlist
            .iter()
            .map(|(n, dt, sh, d)| (n.as_str(), *dt, sh.clone(), d.clone()))
            .collect();
        write_safetensors(&ckpt.join("model.safetensors"), &refs);

        std::fs::write(
            asst.join("config.json"),
            format!(
                r#"{{
                  "architectures": ["DFlash2DraftModel"],
                  "model_type": "qwen3",
                  "hidden_size": {h},
                  "intermediate_size": {ff},
                  "num_hidden_layers": 2,
                  "num_attention_heads": {qh},
                  "num_key_value_heads": {kvh},
                  "head_dim": {hd},
                  "vocab_size": {vocab},
                  "rms_norm_eps": 1e-5,
                  "rope_parameters": {{"rope_theta": 500000.0, "rope_type": "default"}},
                  "sliding_window": {swin},
                  "is_causal": false,
                  "layer_types": ["sliding_attention", "sliding_attention"],
                  "dflash_config": {{
                    "block_size": 8,
                    "mask_token_id": 500,
                    "target_layer_ids": [0, 2],
                    "conv_kernel_size": 2,
                    "conv_group_size": 16,
                    "selector_rank": 32,
                    "selector_top_k": 16
                  }},
                  "quantization_config": {{"quant_method": "fractional_q4", "bits": 4, "group_size": 256}}
                }}"#
            ),
        )
        .unwrap();

        let mut dlist: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        push_fq4_synth(&mut dlist, "fc", h, 2 * h, &mut seed);
        push_bf16_const(&mut dlist, "hidden_norm.weight", vec![h], 1.0);
        push_bf16_const(&mut dlist, "norm.weight", vec![h], 1.0);
        push_bf16_const(&mut dlist, "candidate_selector.hidden_projection.weight", vec![32, h], 0.01);
        push_bf16_const(&mut dlist, "candidate_selector.predecessor_codebook", vec![vocab, 32], 0.01);
        push_bf16_const(&mut dlist, "candidate_selector.successor_codebook", vec![vocab, 32], 0.01);
        let dyn_dim = 4 * (h / 16);
        for l in 0..2 {
            let lp = format!("layers.{l}");
            push_bf16_const(&mut dlist, &format!("{lp}.input_layernorm.weight"), vec![h], 1.0);
            push_bf16_const(&mut dlist, &format!("{lp}.post_attention_layernorm.weight"), vec![h], 1.0);
            push_bf16_const(&mut dlist, &format!("{lp}.self_attn.q_norm.weight"), vec![hd], 1.0);
            push_bf16_const(&mut dlist, &format!("{lp}.self_attn.k_norm.weight"), vec![hd], 1.0);
            push_bf16_const(&mut dlist, &format!("{lp}.attention_conv.base_kernel"), vec![2, 2, h], 0.5);
            push_bf16_const(&mut dlist, &format!("{lp}.attention_conv.kernel_projection.weight"), vec![dyn_dim, h], 0.01);
            push_bf16_const(&mut dlist, &format!("{lp}.mlp_conv.base_kernel"), vec![2, 2, h], 0.5);
            push_bf16_const(&mut dlist, &format!("{lp}.mlp_conv.kernel_projection.weight"), vec![dyn_dim, h], 0.01);
            push_fq4_synth(&mut dlist, &format!("{lp}.self_attn.q_proj"), q_dim, h, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.self_attn.k_proj"), kv_dim, h, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.self_attn.v_proj"), kv_dim, h, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.self_attn.o_proj"), h, q_dim, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.mlp.gate_proj"), ff, h, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.mlp.up_proj"), ff, h, &mut seed);
            push_fq4_synth(&mut dlist, &format!("{lp}.mlp.down_proj"), h, ff, &mut seed);
        }
        let drefs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = dlist
            .iter()
            .map(|(n, dt, sh, d)| (n.as_str(), *dt, sh.clone(), d.clone()))
            .collect();
        write_safetensors(&asst.join("model.safetensors"), &drefs);

        let ctx = CudaContext::new(0).expect("cuda ctx");
        let opts = LoadOptions {
            max_ctx: 256,
            prefix_cache_slots: 2,
            ..LoadOptions::default()
        };
        let mut engine = MuseGlimmerEngine::load(&ctx, &ckpt, &opts).expect("load m32 synth");
        engine.use_ngram_lookup = true;

        fn mk_req(p: &[i32], max_tokens: usize, max_drafts: usize, temp: f32) -> GenerateRequest<'_> {
            GenerateRequest {
                prompt_tokens: p,
                vision_spans: &[],
                max_tokens,
                max_drafts,
                conf_threshold: 0.0,
                temperature: temp,
                top_p: 0.95,
                min_p: 0.0,
                seed: 77,
                fwd_opts: ForwardOpts::default(),
            }
        }

        fn dump_live_kv_bytes(eng: &MuseGlimmerEngine) -> Vec<u8> {
            eng.stream.synchronize().unwrap();
            let pos = eng.state.pos;
            let kvh = eng.cfg.num_key_value_heads;
            let kv_dim = eng.cfg.kv_dim();
            let swin = eng.cfg.sliding_window;
            let mut out = Vec::new();
            let lo = pos.saturating_sub(swin);
            for swa in &eng.state.swa_kv {
                let mut rk = vec![0u8; swa.ring_k.len()];
                let mut rv = vec![0u8; swa.ring_v.len()];
                unsafe {
                    eng.stream.dtoh_async(rk.as_mut_ptr(), swa.ring_k.ptr(), rk.len()).unwrap();
                    eng.stream.dtoh_async(rv.as_mut_ptr(), swa.ring_v.ptr(), rv.len()).unwrap();
                }
                eng.stream.synchronize().unwrap();
                let row_bytes = kv_dim * 2;
                for p in lo..pos {
                    let s = p % swa.ring_cap;
                    out.extend_from_slice(&rk[s * row_bytes..(s + 1) * row_bytes]);
                    out.extend_from_slice(&rv[s * row_bytes..(s + 1) * row_bytes]);
                }
            }
            for gkv in &eng.state.global_kv {
                assert!(gkv.kv_q4);
                let q_bytes = pos * kvh * 64;
                let s_bytes = pos * kvh * 16;
                let mut kc = vec![0u8; q_bytes];
                let mut vc = vec![0u8; q_bytes];
                let mut ks = vec![0u8; s_bytes];
                let mut vs = vec![0u8; s_bytes];
                unsafe {
                    eng.stream.dtoh_async(kc.as_mut_ptr(), gkv.k_cache.ptr(), q_bytes).unwrap();
                    eng.stream.dtoh_async(vc.as_mut_ptr(), gkv.v_cache.ptr(), q_bytes).unwrap();
                    eng.stream.dtoh_async(ks.as_mut_ptr(), gkv.k_scales_ptr(), s_bytes).unwrap();
                    eng.stream.dtoh_async(vs.as_mut_ptr(), gkv.v_scales_ptr(), s_bytes).unwrap();
                }
                eng.stream.synchronize().unwrap();
                out.extend_from_slice(&kc);
                out.extend_from_slice(&vc);
                out.extend_from_slice(&ks);
                out.extend_from_slice(&vs);
            }
            out
        }

        // 0. S3 cap check: explicit `max_drafts = 7` MUST NOT widen to M=32!
        let mut copy_prompt: Vec<i32> = (10..22).collect();
        copy_prompt.extend(std::iter::repeat(42).take(68));
        copy_prompt.extend(10..22);
        let serial_full = engine
            .generate_stream(&mk_req(&copy_prompt, 66, 0, 0.0), &mut |_| true)
            .expect("serial full");
        assert!(serial_full.generated_tokens.iter().all(|&t| t == 42));
        let serial_full_kv = dump_live_kv_bytes(&engine);

        let capped = engine
            .generate_stream(&mk_req(&copy_prompt, 66, 7, 0.0), &mut |_| true)
            .expect("capped max_drafts=7");
        assert_eq!(capped.generated_tokens, serial_full.generated_tokens);
        assert!(
            !engine.step_graphs.contains_key(&(MAX_VERIFY_ROWS, true, true)),
            "explicit max_drafts=7 must NOT widen to M=32"
        );

        // 1. Full 31/31 wide burst (rows=32 target graph + m=32 DFlash-2 tap ingest graph + exact KV bytes!)
        let burst_full = engine
            .generate_stream(&mk_req(&copy_prompt, 66, 31, 0.0), &mut |_| true)
            .expect("wide m32 full burst");
        assert_eq!(burst_full.generated_tokens, serial_full.generated_tokens);
        assert_eq!(
            dump_live_kv_bytes(&engine),
            serial_full_kv,
            "full M=32 wide burst live SWA+Global KV bytes must match serial exactly"
        );
        assert!(
            engine.step_graphs.contains_key(&(MAX_VERIFY_ROWS, true, true)),
            "expected wide M=32 greedy verify graph capture"
        );
        assert!(
            engine.drafter.as_ref().unwrap().has_ingest_graph_rows(MAX_VERIFY_ROWS),
            "expected M=32 DFlash-2 tap ingest graph capture"
        );
        // 1st token from prefill + 2 full 32-token rounds (31 accepted + 1 bonus each) + 1 serial tail = 66!
        assert!(
            burst_full.spec_stats.total_accepted >= 62 && burst_full.spec_stats.rounds <= 3,
            "expected full 31-token wide bursts, got {:?}",
            burst_full.spec_stats
        );

        // 2. Partial wide burst acceptance (19 accepted + 1 bonus = 20 rows -> eager 17..31 ingest + exact KV bytes)
        let mut partial_prompt: Vec<i32> = (10..22).collect();
        partial_prompt.push(42);
        partial_prompt.extend(std::iter::repeat(42).take(19));
        partial_prompt.push(99);
        partial_prompt.extend(std::iter::repeat(98).take(12));
        partial_prompt.extend(10..22);
        let serial_part = engine
            .generate_stream(&mk_req(&partial_prompt, 40, 0, 0.0), &mut |_| true)
            .expect("serial partial");
        let serial_part_kv = dump_live_kv_bytes(&engine);
        let burst_part = engine
            .generate_stream(&mk_req(&partial_prompt, 40, 31, 0.0), &mut |_| true)
            .expect("wide m32 partial burst");
        assert_eq!(
            burst_part.generated_tokens, serial_part.generated_tokens,
            "partial wide burst must match serial greedy exactly"
        );
        assert_eq!(
            dump_live_kv_bytes(&engine),
            serial_part_kv,
            "partial M=32 wide burst live KV bytes must match serial exactly"
        );
        assert!(burst_part.spec_stats.total_accepted >= 19);

        // 3. Disabled ngram control still matches serial greedy identically
        engine.use_ngram_lookup = false;
        let dflash_only = engine
            .generate_stream(&mk_req(&partial_prompt, 40, 31, 0.0), &mut |_| true)
            .expect("dflash only");
        assert_eq!(dflash_only.generated_tokens, serial_part.generated_tokens);

        // 4. Stochastic T=0.8 wide burst (captures M=32 non-argmax graph + lossless delta rejection)
        engine.use_ngram_lookup = true;
        let mut stoch_prompt: Vec<i32> = (10..22).collect();
        stoch_prompt.extend(std::iter::repeat(42).take(40));
        stoch_prompt.push(200);
        stoch_prompt.extend(10..22);
        stoch_prompt.push(43);
        stoch_prompt.extend(std::iter::repeat(42).take(40));
        stoch_prompt.extend(10..22);
        let stoch_burst = engine
            .generate_stream(&mk_req(&stoch_prompt, 40, 31, 0.8), &mut |_| true)
            .expect("stochastic m32 burst");
        assert_eq!(stoch_burst.generated_tokens.len(), 40);
        assert!(
            engine.step_graphs.contains_key(&(MAX_VERIFY_ROWS, true, false)),
            "expected wide M=32 non-argmax verify graph capture"
        );
        assert!(
            stoch_burst.generated_tokens.iter().all(|&t| t == 42 || t == 43),
            "stochastic rejection must sample only from supported target tokens"
        );

        // 5. Context-dependent synthetic model (all random FQ4 weights, post_norm=0.0):
        //    proves M=32 wide burst preserves bit-exact tokens AND live KV bytes when KV drives logits!
        let ctx_ckpt = base.join("SynthCtxM32-INT4");
        let ctx_asst = base.join("SynthCtxM32-INT4-assistant");
        std::fs::create_dir_all(&ctx_ckpt).unwrap();
        std::fs::create_dir_all(&ctx_asst).unwrap();
        let cvocab = 16usize;
        std::fs::write(
            ctx_ckpt.join("config.json"),
            format!(
                r#"{{
                  "architectures": ["MuseGlimmerForConditionalGeneration"],
                  "model_type": "muse_glimmer",
                  "quantization_config": {{"quant_method": "fractional_q4", "bits": 4, "group_size": 256}},
                  "text_config": {{
                    "model_type": "muse_glimmer_text",
                    "hidden_size": {h},
                    "intermediate_size": {ff},
                    "num_hidden_layers": {n_layers},
                    "num_attention_heads": {qh},
                    "num_key_value_heads": {kvh},
                    "head_dim": {hd},
                    "vocab_size": {cvocab},
                    "max_position_embeddings": 1024,
                    "sliding_window": {swin},
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.2,
                    "final_logit_softcapping": 20.0,
                    "bos_token_id": 0,
                    "eos_token_id": [15]
                  }}
                }}"#
            ),
        )
        .unwrap();
        let mut cseed = 0xfeed_babeu64;
        let mut ctlist: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        push_fq4_synth(&mut ctlist, "model.language_model.embed_tokens", cvocab, h, &mut cseed);
        push_fq4_synth(&mut ctlist, "lm_head", cvocab, h, &mut cseed);
        push_bf16_const(&mut ctlist, "model.language_model.norm.weight", vec![h], 1.0);
        for l in 0..n_layers {
            let lp = format!("model.language_model.layers.{l}");
            push_bf16_const(&mut ctlist, &format!("{lp}.input_layernorm.weight"), vec![h], 0.0);
            push_bf16_const(&mut ctlist, &format!("{lp}.post_attention_layernorm.weight"), vec![h], 0.0);
            push_bf16_const(&mut ctlist, &format!("{lp}.pre_feedforward_layernorm.weight"), vec![h], 0.0);
            push_bf16_const(&mut ctlist, &format!("{lp}.post_feedforward_layernorm.weight"), vec![h], 0.0);
            push_fq4_synth(&mut ctlist, &format!("{lp}.self_attn.q_proj"), q_dim, h, &mut cseed);
            push_fq4_synth(&mut ctlist, &format!("{lp}.self_attn.k_proj"), kv_dim, h, &mut cseed);
            push_fq4_synth(&mut ctlist, &format!("{lp}.self_attn.v_proj"), kv_dim, h, &mut cseed);
            push_fq4_synth(&mut ctlist, &format!("{lp}.self_attn.gate_proj"), q_dim, h, &mut cseed);
            push_fq4_synth(&mut ctlist, &format!("{lp}.self_attn.o_proj"), h, q_dim, &mut cseed);
            push_fq4_synth(&mut ctlist, &format!("{lp}.mlp.gate_proj"), ff, h, &mut cseed);
            push_fq4_synth(&mut ctlist, &format!("{lp}.mlp.up_proj"), ff, h, &mut cseed);
            push_fq4_synth(&mut ctlist, &format!("{lp}.mlp.down_proj"), h, ff, &mut cseed);
        }
        let crefs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ctlist
            .iter()
            .map(|(n, dt, sh, d)| (n.as_str(), *dt, sh.clone(), d.clone()))
            .collect();
        write_safetensors(&ctx_ckpt.join("model.safetensors"), &crefs);

        std::fs::write(
            ctx_asst.join("config.json"),
            format!(
                r#"{{
                  "architectures": ["DFlash2DraftModel"],
                  "model_type": "qwen3",
                  "hidden_size": {h},
                  "intermediate_size": {ff},
                  "num_hidden_layers": 2,
                  "num_attention_heads": {qh},
                  "num_key_value_heads": {kvh},
                  "head_dim": {hd},
                  "vocab_size": {cvocab},
                  "rms_norm_eps": 1e-5,
                  "rope_parameters": {{"rope_theta": 500000.0, "rope_type": "default"}},
                  "sliding_window": {swin},
                  "is_causal": false,
                  "layer_types": ["sliding_attention", "sliding_attention"],
                  "dflash_config": {{
                    "block_size": 8,
                    "mask_token_id": 14,
                    "target_layer_ids": [0, 2],
                    "conv_kernel_size": 2,
                    "conv_group_size": 16,
                    "selector_rank": 32,
                    "selector_top_k": 16
                  }},
                  "quantization_config": {{"quant_method": "fractional_q4", "bits": 4, "group_size": 256}}
                }}"#
            ),
        )
        .unwrap();
        let mut cdlist: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        push_fq4_synth(&mut cdlist, "fc", h, 2 * h, &mut cseed);
        push_bf16_const(&mut cdlist, "hidden_norm.weight", vec![h], 1.0);
        push_bf16_const(&mut cdlist, "norm.weight", vec![h], 1.0);
        push_bf16_const(&mut cdlist, "candidate_selector.hidden_projection.weight", vec![32, h], 0.01);
        push_bf16_const(&mut cdlist, "candidate_selector.predecessor_codebook", vec![cvocab, 32], 0.01);
        push_bf16_const(&mut cdlist, "candidate_selector.successor_codebook", vec![cvocab, 32], 0.01);
        for l in 0..2 {
            let lp = format!("layers.{l}");
            push_bf16_const(&mut cdlist, &format!("{lp}.input_layernorm.weight"), vec![h], 1.0);
            push_bf16_const(&mut cdlist, &format!("{lp}.post_attention_layernorm.weight"), vec![h], 1.0);
            push_bf16_const(&mut cdlist, &format!("{lp}.self_attn.q_norm.weight"), vec![hd], 1.0);
            push_bf16_const(&mut cdlist, &format!("{lp}.self_attn.k_norm.weight"), vec![hd], 1.0);
            push_bf16_const(&mut cdlist, &format!("{lp}.attention_conv.base_kernel"), vec![2, 2, h], 0.5);
            push_bf16_const(&mut cdlist, &format!("{lp}.attention_conv.kernel_projection.weight"), vec![dyn_dim, h], 0.01);
            push_bf16_const(&mut cdlist, &format!("{lp}.mlp_conv.base_kernel"), vec![2, 2, h], 0.5);
            push_bf16_const(&mut cdlist, &format!("{lp}.mlp_conv.kernel_projection.weight"), vec![dyn_dim, h], 0.01);
            push_fq4_synth(&mut cdlist, &format!("{lp}.self_attn.q_proj"), q_dim, h, &mut cseed);
            push_fq4_synth(&mut cdlist, &format!("{lp}.self_attn.k_proj"), kv_dim, h, &mut cseed);
            push_fq4_synth(&mut cdlist, &format!("{lp}.self_attn.v_proj"), kv_dim, h, &mut cseed);
            push_fq4_synth(&mut cdlist, &format!("{lp}.self_attn.o_proj"), h, q_dim, &mut cseed);
            push_fq4_synth(&mut cdlist, &format!("{lp}.mlp.gate_proj"), ff, h, &mut cseed);
            push_fq4_synth(&mut cdlist, &format!("{lp}.mlp.up_proj"), ff, h, &mut cseed);
            push_fq4_synth(&mut cdlist, &format!("{lp}.mlp.down_proj"), h, ff, &mut cseed);
        }
        let cdrefs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = cdlist
            .iter()
            .map(|(n, dt, sh, d)| (n.as_str(), *dt, sh.clone(), d.clone()))
            .collect();
        write_safetensors(&ctx_asst.join("model.safetensors"), &cdrefs);

        let copts = LoadOptions {
            max_ctx: 768,
            prefix_cache_slots: 2,
            ..LoadOptions::default()
        };
        let mut ceng = MuseGlimmerEngine::load(&ctx, &ctx_ckpt, &copts).expect("load ctx m32 synth");
        ceng.use_ngram_lookup = true;
        // Anchor every non-EOS token (0..15) with a 10-token prefix + 31 continuation tokens so
        // Round 1 enters M=32 wide verify regardless of which token the random model predicts first!
        let anchor: [i32; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut ctx_prompt = Vec::with_capacity(15 * 42 + 10);
        for t in 0..15i32 {
            ctx_prompt.extend_from_slice(&anchor);
            ctx_prompt.push(t);
            for k in 0..31i32 {
                ctx_prompt.push((t + k) % 14);
            }
        }
        ctx_prompt.extend_from_slice(&anchor);

        let ctx_serial = ceng
            .generate_stream(&mk_req(&ctx_prompt, 40, 0, 0.0), &mut |_| true)
            .expect("ctx serial");
        assert!(ctx_serial.generated_tokens.len() >= 32);
        let ctx_serial_kv = dump_live_kv_bytes(&ceng);

        let ctx_burst = ceng
            .generate_stream(&mk_req(&ctx_prompt, 40, 31, 0.0), &mut |_| true)
            .expect("ctx m32 wide burst");
        assert!(
            ceng.step_graphs.contains_key(&(MAX_VERIFY_ROWS, true, true)),
            "context-dependent random model must capture M=32 greedy verify graph"
        );
        assert_eq!(
            ctx_burst.generated_tokens, ctx_serial.generated_tokens,
            "context-dependent M=32 wide burst tokens must match serial bit-for-bit"
        );
        assert_eq!(
            dump_live_kv_bytes(&ceng),
            ctx_serial_kv,
            "context-dependent M=32 wide burst live SWA+Global KV bytes must match serial bit-for-bit"
        );
    }

    #[test]
    fn muse_glimmer_hybrid_lookup_agreed_t_gt_0_is_lossless() {
        use crate::ngram_index::LookupProposal;

        // 3-position binary target (vocab=3, token 2 pruned by top_p=0.9 / min_p=0.15 so filtering
        // is also exercised). Logits depend on the prefix so the full 8-state joint law is tested.
        let vocab = 3usize;
        let temp = 1.0f32;
        let top_p = 0.9f32;
        let min_p = 0.15f32;

        // Target logits per step given previous tokens: non-degenerate 2-token support plus a small
        // 3rd token (`-3.0`) that gets pruned by `min_p = 0.15`.
        let logits_step = |step: usize, prev0: usize, prev1: usize| -> [f32; 3] {
            match step {
                0 => [0.0, 0.0, -3.0],                      // exact 50/50 over {0, 1}
                1 => if prev0 == 0 { [0.2, 0.0, -3.0] } else { [-0.3, 0.1, -3.0] },
                _ => match (prev0, prev1) {
                    (0, 0) => [0.4, -0.1, -3.0],
                    (0, 1) => [-0.2, 0.3, -3.0],
                    (1, 0) => [0.1, 0.1, -3.0],
                    _ => [-0.4, 0.2, -3.0],
                },
            }
        };

        // Compute exact target joint probabilities over the 8 outcomes `(t0, t1, t2) in {0,1}^3`.
        let mut exact_joint = [0.0f64; 8];
        for t0 in 0..2 {
            let p0_v = build_target_probs(&logits_step(0, 0, 0), temp, top_p, min_p);
            let p0 = p0_v.iter().find(|&&(id, _)| id == t0).map_or(0.0, |&(_, p)| p);
            for t1 in 0..2 {
                let p1_v = build_target_probs(&logits_step(1, t0, 0), temp, top_p, min_p);
                let p1 = p1_v.iter().find(|&&(id, _)| id == t1).map_or(0.0, |&(_, p)| p);
                for t2 in 0..2 {
                    let p2_v = build_target_probs(&logits_step(2, t0, t1), temp, top_p, min_p);
                    let p2 = p2_v.iter().find(|&&(id, _)| id == t2).map_or(0.0, |&(_, p)| p);
                    exact_joint[(t0 << 2) | (t1 << 1) | t2] = p0 * p1 * p2;
                }
            }
        }
        assert!((exact_joint.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        let q_model: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 0.5), (1, 0.5)],
            vec![(0, 0.5), (1, 0.5)],
            vec![(0, 0.6), (1, 0.4)],
        ];
        let lookup_med = LookupProposal {
            tokens: vec![0, 0, 1],
            match_len: 4,
            from_cursor: false,
            cursor_locked: false,
        };
        let lookup_med6 = LookupProposal {
            tokens: vec![0, 0, 1],
            match_len: 6,
            from_cursor: false,
            cursor_locked: false,
        };
        let lookup_strong = LookupProposal {
            tokens: vec![0, 0, 1],
            match_len: 12,
            from_cursor: false,
            cursor_locked: false,
        };

        let n_trials = 240_000usize;
        for (label, prop_opt, n_model_drafts) in [
            ("ngram_off", None, 3usize),
            ("strong_match", Some(&lookup_strong), 3usize),
            ("medium_agreed_2tok", Some(&lookup_med), 3usize),
            ("medium_agreed_1tok", Some(&lookup_med6), 1usize),
        ] {
            let mut rng = splitmix64(0x1357_9bdf ^ (n_model_drafts as u64));
            let mut counts = [0usize; 8];
            let mut agreed_hits = 0usize;
            for _ in 0..n_trials {
                // Draw independent parallel model drafts from `q_model[..n_model_drafts]`.
                let mut m_drafts = Vec::with_capacity(n_model_drafts);
                let mut m_dists = Vec::with_capacity(n_model_drafts);
                for pos in 0..n_model_drafts {
                    m_drafts.push(sample_from_probs(&q_model[pos], &mut rng));
                    m_dists.push(q_model[pos].clone());
                }

                let decision = fuse_lookup_and_model_draft(prop_opt, &m_drafts, 3);
                let (drafts, draft_dists) = if decision.source != DraftSource::ModelOnly {
                    if decision.source == DraftSource::LookupAgreed {
                        agreed_hits += 1;
                    }
                    let dists = build_hybrid_draft_dists(&decision, &m_dists);
                    (decision.tokens, dists)
                } else {
                    (m_drafts, m_dists)
                };

                // Build exact target logits along the drafted prefix, then reject-sample round 1
                // and complete any remaining tokens out of 3 directly from the exact target.
                let mut flat = Vec::with_capacity((drafts.len() + 1) * vocab);
                flat.extend_from_slice(&logits_step(0, 0, 0));
                if !drafts.is_empty() {
                    flat.extend_from_slice(&logits_step(1, drafts[0] as usize, 0));
                }
                if drafts.len() >= 2 {
                    flat.extend_from_slice(&logits_step(2, drafts[0] as usize, drafts[1] as usize));
                }
                if drafts.len() >= 3 {
                    // Bonus row unused for the 3-token prefix when all 3 drafts accepted
                    flat.extend_from_slice(&[0.0, 0.0, -3.0]);
                }

                let (acc, bonus) = speculative_reject_sample_filtered(
                    &drafts, &draft_dists, &flat, vocab, temp, top_p, min_p, &mut rng,
                );
                let mut seq = Vec::with_capacity(3);
                for &t in &drafts[..acc.min(3)] {
                    seq.push(t as usize);
                }
                if seq.len() < 3 {
                    seq.push(bonus as usize);
                }
                while seq.len() < 3 {
                    let lg = match seq.len() {
                        1 => logits_step(1, seq[0], 0),
                        _ => logits_step(2, seq[0], seq[1]),
                    };
                    seq.push(sample_logits_filtered(&lg, temp, top_p, min_p, &mut rng) as usize);
                }
                assert!(seq[0] < 2 && seq[1] < 2 && seq[2] < 2);
                counts[(seq[0] << 2) | (seq[1] << 1) | seq[2]] += 1;
            }

            if label.starts_with("medium_agreed") {
                assert!(agreed_hits > n_trials / 8, "{label} did not trigger LookupAgreed");
            }
            let mut max_z = 0.0f64;
            for idx in 0..8 {
                let p = exact_joint[idx];
                let expected = p * n_trials as f64;
                let sigma = (n_trials as f64 * p * (1.0 - p)).sqrt();
                let z = (counts[idx] as f64 - expected).abs() / sigma;
                max_z = max_z.max(z);
            }
            assert!(
                max_z < 4.5,
                "S1 lossless sampling violated for {label}: max |z| = {max_z:.2} (counts={counts:?})"
            );
        }
    }
}
