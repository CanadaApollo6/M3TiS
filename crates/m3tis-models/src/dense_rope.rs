//! Clean-room Dense RoPE Transformer engine (`Qwen3`) with native Block-Exit Ark-GDN
//! frozen-backbone side-adapter support.
//!
//! Runs any standard Hugging Face `qwen3` checkpoint (`Qwen/Qwen3-0.6B`, `1.7B`, `4B`, etc.)
//! in two apples-to-apples modes sharing the exact same frozen BF16/Q4 backbone weights:
//! - **Dense KV mode** (`opts.ark_gdn_dir == None`): full contiguous BF16 GQA KV cache with
//!   4-warp Split-KV FlashDecoding and CUDA Driver Graph capture on decode.
//! - **Block-Exit Ark-GDN mode** (`opts.ark_gdn_dir == Some(dir)`): attaches the lightweight
//!   (~1%) `ark_gdn_adapter.safetensors` side-adapter with sinks + 64-token local ring +
//!   dynamically paged ~10% global KV pool + register-resident shared-state GDN + CUDA Driver
//!   Graph capture on decode.

use crate::akv::{apply_drop_ranges_to_slice, AkvCacheOps};
use crate::engine::{
    ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions, ModelArch,
};
use crate::glm53::{GenerateResult, LoadSummary, SpecDecodeStats};
use crate::weight_patch::{patch_device_bf16, patch_host_bf16, patch_q4_weight, read_bf16};
use crate::wsp_probe::WspProbe;
use m3tis_cache::PoolStats;
use m3tis_cuda::ark_gdn::{
    ArkGdnForceMode, ArkGdnLayerState, ArkGdnLayerWeights, ArkGdnOps, ArkGdnParams, ArkGdnScratch,
    ARK_GDN_DECODE_SPLITS,
};
use m3tis_cuda::linear::{LinearKernels, Q4Weight};
use m3tis_cuda::tiered_kv::{AkvRopeParams, KvHotDtype, TieredKvKernels};
use m3tis_cuda::{CuDevicePtr, CudaContext, CudaGraphExec, DeviceBuf, Stream};
use m3tis_format::ark_gdn::ArkGdnAdapter;
use m3tis_format::exl3_ref::f32_to_bf16;
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::safetensors::SafetensorsIndex;
use m3tis_format::weight_patch::{PatchOp, PatchTracker};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const ARGMAX_PARTS: usize = 128;

#[derive(Debug, Clone)]
pub struct DenseRopeConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub nh_q: usize,
    pub nh_kv: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub qk_norm: bool,
    pub eos_tokens: Vec<i32>,
}

impl DenseRopeConfig {
    pub fn from_ckpt_dir(ckpt_dir: &Path, index: &SafetensorsIndex) -> Result<Self, Box<dyn Error>> {
        let cfg_raw = fs::read(ckpt_dir.join("config.json"))?;
        let root = parse_json(&cfg_raw).map_err(|e| format!("invalid config.json: {e}"))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let hidden_size = tc
            .get_i64("hidden_size")
            .ok_or("config.json missing hidden_size")? as usize;
        let intermediate_size = tc
            .get_i64("intermediate_size")
            .ok_or("config.json missing intermediate_size")? as usize;
        let num_layers = tc
            .get_i64("num_hidden_layers")
            .ok_or("config.json missing num_hidden_layers")? as usize;
        let nh_q = tc
            .get_i64("num_attention_heads")
            .ok_or("config.json missing num_attention_heads")? as usize;
        let nh_kv = tc
            .get_i64("num_key_value_heads")
            .unwrap_or(nh_q as i64) as usize;
        let head_dim = tc
            .get_i64("head_dim")
            .unwrap_or((hidden_size / nh_q) as i64) as usize;
        if head_dim != 128 {
            return Err(format!(
                "DenseRopeEngine currently supports head_dim == 128 (got {head_dim})"
            )
            .into());
        }
        let vocab_size = tc
            .get_i64("vocab_size")
            .ok_or("config.json missing vocab_size")? as usize;
        let rms_norm_eps = tc.get_f64("rms_norm_eps").unwrap_or(1e-6) as f32;
        let rope_theta = tc
            .get_f64("rope_theta")
            .or_else(|| tc.get("rope_parameters").and_then(|rp| rp.get_f64("rope_theta")))
            .unwrap_or(1_000_000.0) as f32;
        let tie_word_embeddings = tc
            .get_bool("tie_word_embeddings")
            .or_else(|| root.get_bool("tie_word_embeddings"))
            .unwrap_or(true);
        let qk_norm = index
            .tensors
            .contains_key("model.layers.0.self_attn.q_norm.weight");

        let mut eos_tokens = Vec::new();
        for node in [root.get("eos_token_id"), tc.get("eos_token_id")] {
            match node {
                Some(JsonVal::Num(n)) => {
                    let id = *n as i32;
                    if !eos_tokens.contains(&id) {
                        eos_tokens.push(id);
                    }
                }
                Some(JsonVal::Arr(arr)) => {
                    for item in arr {
                        if let Some(id) = item.as_i64() {
                            let id = id as i32;
                            if !eos_tokens.contains(&id) {
                                eos_tokens.push(id);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        for default_eos in [151645i32, 151643i32] {
            if !eos_tokens.contains(&default_eos) {
                eos_tokens.push(default_eos);
            }
        }

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_layers,
            nh_q,
            nh_kv,
            head_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
            qk_norm,
            eos_tokens,
        })
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.nh_q * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.nh_kv * self.head_dim
    }

    #[inline]
    pub fn attn_scale(&self) -> f32 {
        (self.head_dim as f32).powf(-0.5)
    }
}

enum LinearWeight {
    Bf16 {
        buf: DeviceBuf,
        n: usize,
        k: usize,
    },
    Q4(Q4Weight),
}

impl LinearWeight {
    fn patch(
        &mut self, ctx: &Arc<CudaContext>, stream: &Stream, lin: &LinearKernels, ops: &[&PatchOp],
    ) -> Result<(), Box<dyn Error>> {
        match self {
            Self::Bf16 { buf, n, k } => patch_device_bf16(stream, buf, &[*n, *k], ops)?,
            Self::Q4(w) => {
                if let Some(buf) = patch_q4_weight(ctx, stream, lin, w, ops)? {
                    *self = Self::Bf16 { buf, n: w.n, k: w.k };
                }
            }
        }
        Ok(())
    }

    fn from_bf16_host(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        linear: &LinearKernels,
        data: &[u16],
        n: usize,
        k: usize,
        pack_q4: bool,
    ) -> Result<Self, Box<dyn Error>> {
        debug_assert_eq!(data.len(), n * k);
        let d_bf16 = ctx.alloc_device(data.len() * 2)?;
        unsafe {
            stream.htod_async(d_bf16.ptr(), data.as_ptr() as *const u8, data.len() * 2)?;
        }
        if pack_q4 && k % 64 == 0 {
            let q4 = linear.pack_bf16_to_q4(ctx, stream, d_bf16.ptr(), n, k)?;
            stream.synchronize()?;
            Ok(Self::Q4(q4))
        } else {
            stream.synchronize()?;
            Ok(Self::Bf16 { buf: d_bf16, n, k })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        linear: &LinearKernels,
        stream: &Stream,
        x: CuDevicePtr,
        x_stride: usize,
        out: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> m3tis_cuda::Result<()> {
        match self {
            Self::Bf16 { buf, n, k } => linear.linear_bf16(
                stream,
                x,
                x_stride,
                buf.ptr(),
                out,
                out_stride,
                rows,
                *n,
                *k,
                out_f32,
            ),
            Self::Q4(w) => {
                linear.linear_q4(stream, x, x_stride, w, out, out_stride, rows, out_f32)
            }
        }
    }

    fn vram_bytes(&self) -> usize {
        match self {
            Self::Bf16 { buf, .. } => buf.len(),
            Self::Q4(w) => w.vram_bytes(),
        }
    }
}

struct DenseRopeLayer {
    input_ln: DeviceBuf,
    qkv_proj: LinearWeight,
    q_norm: Option<DeviceBuf>,
    k_norm: Option<DeviceBuf>,
    o_proj: LinearWeight,
    post_attn_ln: DeviceBuf,
    gate_up_proj: LinearWeight,
    down_proj: LinearWeight,
    ark_gdn: Option<ArkGdnLayerWeights>,
}

impl DenseRopeLayer {
    fn backbone_vram_bytes(&self) -> usize {
        self.input_ln.len()
            + self.qkv_proj.vram_bytes()
            + self.q_norm.as_ref().map_or(0, DeviceBuf::len)
            + self.k_norm.as_ref().map_or(0, DeviceBuf::len)
            + self.o_proj.vram_bytes()
            + self.post_attn_ln.len()
            + self.gate_up_proj.vram_bytes()
            + self.down_proj.vram_bytes()
    }

    fn adapter_vram_bytes(&self) -> usize {
        self.ark_gdn.as_ref().map_or(0, ArkGdnLayerWeights::vram_bytes)
    }
}

enum LayerKvState {
    Dense {
        k_cache: DeviceBuf, // [max_ctx, nh_kv, head_dim] BF16
        v_cache: DeviceBuf, // [max_ctx, nh_kv, head_dim] BF16
    },
    ArkGdn(ArkGdnLayerState),
}

impl LayerKvState {
    fn vram_bytes(&self) -> usize {
        match self {
            Self::Dense { k_cache, v_cache } => k_cache.len() + v_cache.len(),
            Self::ArkGdn(s) => s.vram_bytes(),
        }
    }
}

/// Live KV / GDN memory breakdown for benchmarking and `forward-check` diagnostics.
#[derive(Debug, Clone, Copy)]
pub struct ArkGdnRuntimeStats {
    pub is_ark_gdn: bool,
    pub seq_len: usize,
    pub weights_mib: f64,
    pub state_allocated_mib: f64,
    pub global_kv_pool_mib: f64,
    pub gdn_state_mib: f64,
    pub dense_equiv_kv_mib: f64,
    pub vram_savings_x: f64,
    pub global_retained_tokens: usize,
    pub evicted_head_tokens: usize,
    pub global_retained_fraction: f64,
}

pub struct DenseRopeEngine {
    patch_sha256: Option<[u8; 32]>,
    wsp_probe_dir: Option<PathBuf>,
    ctx: Arc<CudaContext>,
    stream: Stream,
    linear: LinearKernels,
    ops: ArkGdnOps,
    tiered_kernels: TieredKvKernels,
    pub cfg: DenseRopeConfig,
    embed_host_bf16: Vec<u16>,
    layers: Vec<DenseRopeLayer>,
    final_norm: DeviceBuf,
    lm_head: LinearWeight,
    kv_states: Vec<LayerKvState>,
    ark_params: Option<ArkGdnParams>,
    ark_scratch: Option<ArkGdnScratch>,
    force_mode: ArkGdnForceMode,
    threshold_scale: f32,
    pub max_ctx: usize,
    max_chunk: usize,
    pos: usize,
    ark_pool_safe_steps: usize,
    live_tokens: Vec<i32>,
    live_raw_tokens: Vec<i32>,
    live_applied_ops: AkvCacheOps,
    /// Number of leading compacted KV slots whose keys retain original pre-compaction RoPE
    /// positions (`0` when `repos == true` or no `repos == false` compaction was applied).
    live_norepos_compacted_len: usize,
    live_last_logits: Option<Vec<f32>>,

    // Shared layer scratch buffers ([max_chunk, ...])
    d_x: DeviceBuf,
    d_norm: DeviceBuf,
    d_qkv: DeviceBuf,
    d_attn_out: DeviceBuf,
    d_proj_out: DeviceBuf,
    d_mlp_gu: DeviceBuf,
    d_mlp_act: DeviceBuf,
    d_logits: DeviceBuf,
    d_argmax_vals: DeviceBuf,
    d_argmax_idxs: DeviceBuf,
    d_argmax_out: DeviceBuf,
    d_ctrl_pos: DeviceBuf,
    // Dense-mode attention scratch
    d_dense_q: DeviceBuf,
    d_dense_op: DeviceBuf,
    d_dense_lp: DeviceBuf,

    // Captured CUDA Driver Graphs for decode (invalidated if paged pool grows!)
    decode_graph_greedy: Option<CudaGraphExec>,
    decode_graph_logits: Option<CudaGraphExec>,

    load_summary: LoadSummary,
    pack_dense_q4: bool,
    pack_head_q4: bool,
    adapter_label: Option<String>,
    empty_hits: Vec<u64>,
}

impl DenseRopeEngine {
    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        opts: &LoadOptions,
    ) -> Result<Self, Box<dyn Error>> {
        crate::engine::validate_lora_arch(crate::engine::ModelArch::Qwen3, opts)?;
        let t0 = Instant::now();
        ctx.bind_current()?;
        let stream = ctx.stream()?;
        let linear = LinearKernels::load(ctx)?;
        let ops = ArkGdnOps::load(ctx)?;
        let tiered_kernels = TieredKvKernels::load(ctx)?;
        let index = SafetensorsIndex::open_dir(ckpt_dir)?;
        let cfg = DenseRopeConfig::from_ckpt_dir(ckpt_dir, &index)?;

        let max_ctx = opts.max_ctx.max(128);
        let max_chunk = opts.max_chunk_rows.clamp(1, 256);

        // Optional Block-Exit Ark-GDN side-adapter
        let adapter = match opts.ark_gdn_dir.as_deref() {
            Some(dir) => {
                let ad = ArkGdnAdapter::open(dir)?;
                ad.validate_against_model(
                    cfg.num_layers,
                    cfg.hidden_size,
                    cfg.nh_q,
                    cfg.nh_kv,
                    cfg.head_dim,
                    cfg.qk_norm,
                )?;
                if ad.config.layer_sliding_windows.is_some() {
                    return Err(
                        "sliding-window hybrid adapters (Gemma 3) are not yet supported in DenseRopeEngine"
                            .into(),
                    );
                }
                crate::engine::validate_ark_gdn_kernel_limits(&ad.config)?;
                Some(ad)
            }
            None => None,
        };

        let ark_params = adapter.as_ref().map(|ad| {
            let ac = &ad.config;
            ArkGdnParams {
                hidden_size: cfg.hidden_size,
                nh_q: cfg.nh_q,
                nh_kv: cfg.nh_kv,
                head_dim: cfg.head_dim,
                sink_tokens: ac.sink_tokens,
                local_window: ac.local_window,
                block_span: ac.block_span,
                kv_block_size: ac.kv_block_size,
                r_q: ac.gdn_q_lora_rank,
                r_k: ac.gdn_k_lora_rank,
                r_v: ac.gdn_v_lora_rank,
                rope_theta: cfg.rope_theta,
                rope_linear_factor: ac.rope_linear_factor,
                rms_norm_eps: cfg.rms_norm_eps,
                attn_scale: ac.attn_scale.unwrap_or_else(|| cfg.attn_scale()),
                qk_norm: cfg.qk_norm,
                add_one_norm: false,
                router_sem_zscore: ac.router_sem_zscore,
                router_sem_scale: ac.router_sem_scale,
                router_hnov_scale: ac.router_hnov_scale,
                rotary_dim: ac.effective_rotary_dim(),
                attn_output_gate: ac.attn_output_gate,
                mrope_h: 0,
                mrope_w: 0,
                min_evict_pos: opts.ark_gdn_min_evict_pos,
                router_mlp_rank: ac.router_mlp_rank,
                router_prior_count: ac.router_prior_count,
                router_block_carry: ac.router_block_carry,
                allow_neg_eigval: ac.allow_neg_eigval,
            }
        });

        let patch = crate::weight_patch::load(opts.weight_patch_path.as_deref(), "qwen3")?;
        let tied_head = cfg.tie_word_embeddings || !index.tensors.contains_key("lm_head.weight");
        if tied_head {
            if let Some(p) = &patch {
                let first_head = p.ops.iter().position(|op| op.tensor == "lm_head.weight");
                let last_embed = p.ops.iter().rposition(|op| op.tensor == "embed_tokens.weight");
                if let (Some(h), Some(e)) = (first_head, last_embed) {
                    if h < e {
                        return Err(
                            "on a tied checkpoint, embed_tokens.weight ops must precede lm_head.weight ops"
                                .into(),
                        );
                    }
                }
            }
        }
        let mut tracker = patch.as_ref().map(PatchTracker::new);
        let mut embed_host_bf16 = read_bf16_vec(&index, "model.embed_tokens.weight")?;
        if embed_host_bf16.len() != cfg.vocab_size * cfg.hidden_size {
            return Err(format!(
                "embed_tokens size mismatch: got {}, expected {} * {}",
                embed_host_bf16.len(),
                cfg.vocab_size,
                cfg.hidden_size
            )
            .into());
        }

        // A tied head starts from the edited embeddings. Head-only edits stay on the GPU.
        if let Some(t) = &mut tracker {
            patch_host_bf16(&mut embed_host_bf16, &[cfg.vocab_size, cfg.hidden_size],
                &t.take("embed_tokens.weight"))?;
        }
        let lm_head_host = if cfg.tie_word_embeddings
            || !index.tensors.contains_key("lm_head.weight")
        {
            embed_host_bf16.as_slice()
        } else {
            &[]
        };
        let lm_head_owned;
        let lm_head_slice = if lm_head_host.is_empty() {
            lm_head_owned = read_bf16_vec(&index, "lm_head.weight")?;
            lm_head_owned.as_slice()
        } else {
            lm_head_host
        };
        let mut lm_head = LinearWeight::from_bf16_host(
            ctx,
            &stream,
            &linear,
            lm_head_slice,
            cfg.vocab_size,
            cfg.hidden_size,
            opts.pack_head_q4,
        )?;
        let mut final_norm = upload_bf16_tensor(ctx, &stream, &index, "model.norm.weight")?;
        if let Some(t) = &mut tracker {
            lm_head.patch(ctx, &stream, &linear, &t.take("lm_head.weight"))?;
            patch_device_bf16(&stream, &mut final_norm, &[cfg.hidden_size], &t.take("final_norm.weight"))?;
        }

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut kv_states = Vec::with_capacity(cfg.num_layers);
        let mut backbone_bytes = final_norm.len() + lm_head.vram_bytes();
        let mut adapter_bytes = 0usize;
        let mut state_bytes = 0usize;

        for l in 0..cfg.num_layers {
            let p = format!("model.layers.{l}");
            let input_ln = upload_bf16_tensor(ctx, &stream, &index, &format!("{p}.input_layernorm.weight"))?;
            let q_w = read_bf16_vec(&index, &format!("{p}.self_attn.q_proj.weight"))?;
            let k_w = read_bf16_vec(&index, &format!("{p}.self_attn.k_proj.weight"))?;
            let v_w = read_bf16_vec(&index, &format!("{p}.self_attn.v_proj.weight"))?;
            let mut qkv_cat = Vec::with_capacity(q_w.len() + k_w.len() + v_w.len());
            qkv_cat.extend_from_slice(&q_w);
            qkv_cat.extend_from_slice(&k_w);
            qkv_cat.extend_from_slice(&v_w);
            let qkv_n = cfg.q_dim() + 2 * cfg.kv_dim();
            let qkv_proj = LinearWeight::from_bf16_host(
                ctx,
                &stream,
                &linear,
                &qkv_cat,
                qkv_n,
                cfg.hidden_size,
                opts.pack_dense_q4,
            )?;

            let (q_norm, k_norm) = if cfg.qk_norm {
                (
                    Some(upload_bf16_tensor(
                        ctx,
                        &stream,
                        &index,
                        &format!("{p}.self_attn.q_norm.weight"),
                    )?),
                    Some(upload_bf16_tensor(
                        ctx,
                        &stream,
                        &index,
                        &format!("{p}.self_attn.k_norm.weight"),
                    )?),
                )
            } else {
                (None, None)
            };

            let o_w = read_bf16_vec(&index, &format!("{p}.self_attn.o_proj.weight"))?;
            let o_proj = LinearWeight::from_bf16_host(
                ctx,
                &stream,
                &linear,
                &o_w,
                cfg.hidden_size,
                cfg.q_dim(),
                opts.pack_dense_q4,
            )?;

            let post_attn_ln = upload_bf16_tensor(
                ctx,
                &stream,
                &index,
                &format!("{p}.post_attention_layernorm.weight"),
            )?;
            let gate_w = read_bf16_vec(&index, &format!("{p}.mlp.gate_proj.weight"))?;
            let up_w = read_bf16_vec(&index, &format!("{p}.mlp.up_proj.weight"))?;
            let mut gu_cat = Vec::with_capacity(gate_w.len() + up_w.len());
            gu_cat.extend_from_slice(&gate_w);
            gu_cat.extend_from_slice(&up_w);
            let gate_up_proj = LinearWeight::from_bf16_host(
                ctx,
                &stream,
                &linear,
                &gu_cat,
                2 * cfg.intermediate_size,
                cfg.hidden_size,
                opts.pack_dense_q4,
            )?;

            let down_w = read_bf16_vec(&index, &format!("{p}.mlp.down_proj.weight"))?;
            let down_proj = LinearWeight::from_bf16_host(
                ctx,
                &stream,
                &linear,
                &down_w,
                cfg.hidden_size,
                cfg.intermediate_size,
                opts.pack_dense_q4,
            )?;

            let ark_gdn = match adapter.as_ref() {
                Some(ad) if ad.config.is_layer_adapted(l) => {
                    let lt = ad.read_layer(l)?;
                    Some(ArkGdnLayerWeights::upload_v5(
                        ctx,
                        &stream,
                        &lt.q_rec_lora_a_bf16,
                        &lt.q_rec_lora_b_t_bf16,
                        &lt.k_rec_lora_a_bf16,
                        &lt.k_rec_lora_b_t_bf16,
                        &lt.v_rec_lora_a_bf16,
                        &lt.v_rec_lora_b_t_bf16,
                        lt.q_norm_rec_bf16.as_deref(),
                        lt.k_norm_rec_bf16.as_deref(),
                        &lt.a_proj_bf16,
                        &lt.a_log_f32,
                        &lt.dt_bias_f32,
                        &lt.b_proj_bf16,
                        &lt.b_proj_bias_f32,
                        &lt.gdn_scale_f32,
                        &lt.router_proj_bf16,
                        &lt.router_proj_bias_f32,
                        &lt.router_stat_weights_f32,
                        &lt.router_threshold_f32,
                        &lt.mass_proj_bf16,
                        &lt.mass_proj_bias_f32,
                        &lt.raw_mass_scale_f32,
                        lt.router_mlp_a_bf16.as_deref(),
                        lt.router_mlp_b_bf16.as_deref(),
                        lt.router_blk_prior_mean_f32.as_deref(),
                        lt.router_blk_prior_std_f32.as_deref(),
                    )?)
                }
                _ => None,
            };

            let mut layer = DenseRopeLayer {
                input_ln,
                qkv_proj,
                q_norm,
                k_norm,
                o_proj,
                post_attn_ln,
                gate_up_proj,
                down_proj,
                ark_gdn,
            };
            if let Some(t) = &mut tracker {
                let mut take = |key: &str| t.take(&format!("layers.{l}.{key}"));
                for (key, buf) in [("input_ln", &mut layer.input_ln), ("post_attn_ln", &mut layer.post_attn_ln)] {
                    patch_device_bf16(&stream, buf, &[cfg.hidden_size], &take(key))?;
                }
                for (key, norm) in [("q_norm", &mut layer.q_norm), ("k_norm", &mut layer.k_norm)] {
                    if let Some(buf) = norm {
                        patch_device_bf16(&stream, buf, &[cfg.head_dim], &take(key))?;
                    }
                }
                layer.qkv_proj.patch(ctx, &stream, &linear, &take("qkv_proj"))?;
                layer.o_proj.patch(ctx, &stream, &linear, &take("o_proj"))?;
                layer.gate_up_proj.patch(ctx, &stream, &linear, &take("gate_up_proj"))?;
                layer.down_proj.patch(ctx, &stream, &linear, &take("down_proj"))?;
            }
            backbone_bytes += layer.backbone_vram_bytes();
            adapter_bytes += layer.adapter_vram_bytes();
            let layer_is_adapted = layer.ark_gdn.is_some();
            layers.push(layer);

            let kv = match ark_params.as_ref() {
                Some(ap) if layer_is_adapted => {
                    // Start small (2 blocks/head = 64 global tokens/head); grows dynamically per prompt!
                    let init_blocks = ap.nh_kv * 4;
                    LayerKvState::ArkGdn(ArkGdnLayerState::new(
                        ctx,
                        &stream,
                        ap,
                        max_ctx,
                        init_blocks,
                    )?)
                }
                _ => {
                    let bytes = max_ctx * cfg.kv_dim() * 2;
                    LayerKvState::Dense {
                        k_cache: ctx.alloc_device(bytes)?,
                        v_cache: ctx.alloc_device(bytes)?,
                    }
                }
            };
            state_bytes += kv.vram_bytes();
            kv_states.push(kv);
        }

        if let Some(t) = tracker {
            t.finish()?;
        }
        let patch_sha256 = patch.map(|p| p.sha256);
        let ark_scratch = match ark_params.as_ref() {
            Some(ap) => Some(ArkGdnScratch::new(ctx, ap, max_chunk)?),
            None => None,
        };

        let qkv_stride = cfg.q_dim() + 2 * cfg.kv_dim();
        let d_x = ctx.alloc_device(max_chunk * cfg.hidden_size * 2)?;
        let d_norm = ctx.alloc_device(max_chunk * cfg.hidden_size * 2)?;
        let d_qkv = ctx.alloc_device(max_chunk * qkv_stride * 2)?;
        let d_attn_out = ctx.alloc_device(max_chunk * cfg.q_dim() * 2)?;
        let d_proj_out = ctx.alloc_device(max_chunk * cfg.hidden_size * 2)?;
        let d_mlp_gu = ctx.alloc_device(max_chunk * 2 * cfg.intermediate_size * 2)?;
        let d_mlp_act = ctx.alloc_device(max_chunk * cfg.intermediate_size * 2)?;
        let d_logits = ctx.alloc_device(cfg.vocab_size * 4)?;
        let d_argmax_vals = ctx.alloc_device(ARGMAX_PARTS * 4)?;
        let d_argmax_idxs = ctx.alloc_device(ARGMAX_PARTS * 4)?;
        let d_argmax_out = ctx.alloc_device(4)?;
        let d_ctrl_pos = ctx.alloc_device(4)?;
        let d_dense_q = ctx.alloc_device(max_chunk * cfg.q_dim() * 2)?;
        let d_dense_op = ctx.alloc_device(cfg.nh_q * ARK_GDN_DECODE_SPLITS * cfg.head_dim * 4)?;
        let d_dense_lp = ctx.alloc_device(cfg.nh_q * ARK_GDN_DECODE_SPLITS * 4)?;

        stream.synchronize()?;
        let load_secs = t0.elapsed().as_secs_f64();
        let mib = |b: usize| (b as f64) / (1024.0 * 1024.0);
        let load_summary = LoadSummary {
            load_secs,
            dense_vram_mib: mib(backbone_bytes + adapter_bytes),
            drafter_vram_mib: 0.0,
            state_vram_mib: mib(state_bytes),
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

        let adapter_label = opts.ark_gdn_dir.as_ref().map(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("ark_gdn")
                .to_string()
        });
        let quant_tag = if opts.pack_dense_q4 { "Q4" } else { "BF16" };
        let kept_readers = adapter
            .as_ref()
            .map_or(0, |ad| ad.config.keep_reader_layers.len());
        let mode_tag = match &adapter_label {
            Some(name) if kept_readers > 0 => format!(
                "Block-Exit Ark-GDN ({name}, adapter={:.1} MiB, readers={kept_readers}/{}, thr_scale={:.2})",
                mib(adapter_bytes),
                cfg.num_layers,
                opts.ark_gdn_threshold_scale
            ),
            Some(name) => format!(
                "Block-Exit Ark-GDN ({name}, adapter={:.1} MiB, thr_scale={:.2})",
                mib(adapter_bytes),
                opts.ark_gdn_threshold_scale
            ),
            None => format!("Dense KV (max_ctx={max_ctx})"),
        };
        eprintln!(
            "[qwen3] loaded {}L H={} Q/KV={}/{} ({quant_tag}) in {:.2}s | weights={:.1} MiB | state={:.1} MiB | {mode_tag}",
            cfg.num_layers,
            cfg.hidden_size,
            cfg.nh_q,
            cfg.nh_kv,
            load_secs,
            mib(backbone_bytes + adapter_bytes),
            mib(state_bytes),
        );

        Ok(Self {
            patch_sha256,
            wsp_probe_dir: None,
            ctx: Arc::clone(ctx),
            stream,
            linear,
            ops,
            tiered_kernels,
            cfg,
            embed_host_bf16,
            layers,
            final_norm,
            lm_head,
            kv_states,
            ark_params,
            ark_scratch,
            force_mode: ArkGdnForceMode::Learned,
            threshold_scale: opts.ark_gdn_threshold_scale,
            max_ctx,
            max_chunk,
            pos: 0,
            ark_pool_safe_steps: 0,
            live_tokens: Vec::new(),
            live_raw_tokens: Vec::new(),
            live_applied_ops: AkvCacheOps::default(),
            live_norepos_compacted_len: 0,
            live_last_logits: None,
            d_x,
            d_norm,
            d_qkv,
            d_attn_out,
            d_proj_out,
            d_mlp_gu,
            d_mlp_act,
            d_logits,
            d_argmax_vals,
            d_argmax_idxs,
            d_argmax_out,
            d_ctrl_pos,
            d_dense_q,
            d_dense_op,
            d_dense_lp,
            decode_graph_greedy: None,
            decode_graph_logits: None,
            load_summary,
            pack_dense_q4: opts.pack_dense_q4,
            pack_head_q4: opts.pack_head_q4,
            adapter_label,
            empty_hits: Vec::new(),
        })
    }

    pub fn is_ark_gdn(&self) -> bool {
        self.ark_params.is_some()
    }

    pub fn current_pos(&self) -> usize {
        self.pos
    }

    fn invalidate_live_prefix(&mut self) {
        self.live_tokens.clear();
        self.live_raw_tokens.clear();
        self.live_applied_ops = AkvCacheOps::default();
        self.live_norepos_compacted_len = 0;
        self.live_last_logits = None;
    }

    pub fn reset_state(&mut self) -> Result<(), Box<dyn Error>> {
        self.pos = 0;
        self.ark_pool_safe_steps = 0;
        self.invalidate_live_prefix();
        for kv in &self.kv_states {
            if let LayerKvState::ArkGdn(st) = kv {
                st.reset(&self.stream)?;
            }
        }
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn prepare_decode_headroom(&mut self, max_decode_steps: usize) -> Result<(), Box<dyn Error>> {
        self.ensure_ark_pool_headroom(max_decode_steps)
    }

    fn ensure_ark_pool_headroom(&mut self, extra_tokens_worst_case: usize) -> Result<(), Box<dyn Error>> {
        let Some(ap) = self.ark_params else {
            return Ok(());
        };
        let bs = ap.kv_block_size;
        let extra_blocks = ((extra_tokens_worst_case + bs - 1) / bs + 1) * ap.nh_kv;
        let mut any_reallocated = false;
        for kv in &mut self.kv_states {
            if let LayerKvState::ArkGdn(st) = kv {
                if st.ensure_pool_blocks(&self.ctx, &self.stream, extra_blocks)? {
                    any_reallocated = true;
                }
            }
        }
        if any_reallocated {
            // Pool device pointers changed -> recapture CUDA graphs on next decode step!
            self.decode_graph_greedy = None;
            self.decode_graph_logits = None;
        }
        self.ark_pool_safe_steps = extra_tokens_worst_case;
        Ok(())
    }

    fn upload_embeddings(&self, tokens: &[i32]) -> Result<(), Box<dyn Error>> {
        let h = self.cfg.hidden_size;
        let mut buf = Vec::with_capacity(tokens.len() * h);
        for &tok in tokens {
            let tid = (tok.max(0) as usize).min(self.cfg.vocab_size - 1);
            buf.extend_from_slice(&self.embed_host_bf16[tid * h..(tid + 1) * h]);
        }
        unsafe {
            self.stream
                .htod_async(self.d_x.ptr(), buf.as_ptr() as *const u8, buf.len() * 2)?;
        }
        Ok(())
    }

    fn run_layers_prefill_chunk(
        &self, rows: usize, pos0: usize, mut probe: Option<&mut WspProbe>,
    ) -> Result<(), Box<dyn Error>> {
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let qkv_stride = q_dim + 2 * kv_dim;

        let last_row = || read_bf16(&self.stream, self.d_x.at((rows - 1) * h * 2), h);
        if let Some(p) = &mut probe {
            p.state(last_row()?);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            self.ops.rmsnorm_bf16(
                &self.stream,
                self.d_x.ptr(),
                layer.input_ln.ptr(),
                self.d_norm.ptr(),
                rows,
                h,
                self.cfg.rms_norm_eps,
                false,
            )?;

            layer.qkv_proj.forward(
                &self.linear,
                &self.stream,
                self.d_norm.ptr(),
                h,
                self.d_qkv.ptr(),
                qkv_stride,
                rows,
                false,
            )?;

            let q_raw = self.d_qkv.ptr();
            let k_raw = self.d_qkv.at(q_dim * 2);
            let v_raw = self.d_qkv.at((q_dim + kv_dim) * 2);
            let qn_ptr = layer.q_norm.as_ref().map_or(0, DeviceBuf::ptr);
            let kn_ptr = layer.k_norm.as_ref().map_or(0, DeviceBuf::ptr);

            match (&self.kv_states[l], &layer.ark_gdn, &self.ark_params, &self.ark_scratch) {
                (LayerKvState::ArkGdn(st), Some(aw), Some(ap), Some(sc)) => {
                    self.ops.forward_ark_gdn_prefill_chunk_d128(
                        &self.linear,
                        &self.stream,
                        ap,
                        aw,
                        st,
                        sc,
                        self.d_norm.ptr(),
                        q_raw,
                        k_raw,
                        v_raw,
                        qkv_stride,
                        qkv_stride,
                        qn_ptr,
                        kn_ptr,
                        self.d_attn_out.ptr(),
                        rows,
                        pos0,
                        self.force_mode,
                        self.threshold_scale,
                    )?;
                }
                (LayerKvState::Dense { k_cache, v_cache }, _, _, _) => {
                    let rope_linear_factor =
                        self.ark_params.map_or(1.0, |ap| ap.rope_linear_factor);
                    let attn_scale = self
                        .ark_params
                        .map_or_else(|| self.cfg.attn_scale(), |ap| ap.attn_scale);
                    self.ops.qknorm_rope_d128(
                        &self.stream,
                        q_raw,
                        k_raw,
                        v_raw,
                        qn_ptr,
                        kn_ptr,
                        self.d_dense_q.ptr(),
                        0,
                        k_cache.ptr(),
                        v_cache.ptr(),
                        rows,
                        self.cfg.nh_q,
                        self.cfg.nh_kv,
                        qkv_stride,
                        qkv_stride,
                        pos0,
                        self.max_ctx,
                        self.cfg.rope_theta,
                        rope_linear_factor,
                        self.cfg.rms_norm_eps,
                        false,
                        0,
                    )?;
                    self.ops.dense_gqa_prefill_d128(
                        &self.stream,
                        self.d_dense_q.ptr(),
                        k_cache.ptr(),
                        v_cache.ptr(),
                        self.d_attn_out.ptr(),
                        rows,
                        self.cfg.nh_q,
                        self.cfg.nh_kv,
                        pos0,
                        attn_scale,
                    )?;
                }
                _ => unreachable!(),
            }

            layer.o_proj.forward(
                &self.linear,
                &self.stream,
                self.d_attn_out.ptr(),
                q_dim,
                self.d_proj_out.ptr(),
                h,
                rows,
                false,
            )?;
            self.ops
                .residual_add_bf16(&self.stream, self.d_x.ptr(), self.d_proj_out.ptr(), rows * h)?;

            if let Some(p) = &mut probe {
                p.mixer(last_row()?);
            }

            // MLP block: RMSNorm -> fused gate_up -> SwiGLU -> down -> residual
            self.ops.rmsnorm_bf16(
                &self.stream,
                self.d_x.ptr(),
                layer.post_attn_ln.ptr(),
                self.d_norm.ptr(),
                rows,
                h,
                self.cfg.rms_norm_eps,
                false,
            )?;
            layer.gate_up_proj.forward(
                &self.linear,
                &self.stream,
                self.d_norm.ptr(),
                h,
                self.d_mlp_gu.ptr(),
                2 * self.cfg.intermediate_size,
                rows,
                false,
            )?;
            self.linear.swiglu_split_bf16(
                &self.stream,
                self.d_mlp_gu.ptr(),
                self.d_mlp_act.ptr(),
                rows,
                self.cfg.intermediate_size,
                0.0,
            )?;
            layer.down_proj.forward(
                &self.linear,
                &self.stream,
                self.d_mlp_act.ptr(),
                self.cfg.intermediate_size,
                self.d_proj_out.ptr(),
                h,
                rows,
                false,
            )?;
            self.ops
                .residual_add_bf16(&self.stream, self.d_x.ptr(), self.d_proj_out.ptr(), rows * h)?;
            if let Some(p) = &mut probe {
                p.state(last_row()?);
            }
        }
        Ok(())
    }

    fn emit_decode_step_ops(&self, with_argmax: bool) -> Result<(), Box<dyn Error>> {
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let qkv_stride = q_dim + 2 * kv_dim;
        let ctrl = self.d_ctrl_pos.ptr();

        for (l, layer) in self.layers.iter().enumerate() {
            self.ops.rmsnorm_bf16(
                &self.stream,
                self.d_x.ptr(),
                layer.input_ln.ptr(),
                self.d_norm.ptr(),
                1,
                h,
                self.cfg.rms_norm_eps,
                false,
            )?;
            layer.qkv_proj.forward(
                &self.linear,
                &self.stream,
                self.d_norm.ptr(),
                h,
                self.d_qkv.ptr(),
                qkv_stride,
                1,
                false,
            )?;

            let q_raw = self.d_qkv.ptr();
            let k_raw = self.d_qkv.at(q_dim * 2);
            let v_raw = self.d_qkv.at((q_dim + kv_dim) * 2);
            let qn_ptr = layer.q_norm.as_ref().map_or(0, DeviceBuf::ptr);
            let kn_ptr = layer.k_norm.as_ref().map_or(0, DeviceBuf::ptr);

            match (&self.kv_states[l], &layer.ark_gdn, &self.ark_params, &self.ark_scratch) {
                (LayerKvState::ArkGdn(st), Some(aw), Some(ap), Some(sc)) => {
                    self.ops.forward_ark_gdn_decode_d128(
                        &self.linear,
                        &self.stream,
                        ap,
                        aw,
                        st,
                        sc,
                        self.d_norm.ptr(),
                        q_raw,
                        k_raw,
                        v_raw,
                        qkv_stride,
                        qkv_stride,
                        qn_ptr,
                        kn_ptr,
                        self.d_attn_out.ptr(),
                        0,
                        self.force_mode,
                        self.threshold_scale,
                        ctrl,
                    )?;
                }
                (LayerKvState::Dense { k_cache, v_cache }, _, _, _) => {
                    let rope_linear_factor =
                        self.ark_params.map_or(1.0, |ap| ap.rope_linear_factor);
                    let attn_scale = self
                        .ark_params
                        .map_or_else(|| self.cfg.attn_scale(), |ap| ap.attn_scale);
                    self.ops.qknorm_rope_d128(
                        &self.stream,
                        q_raw,
                        k_raw,
                        v_raw,
                        qn_ptr,
                        kn_ptr,
                        self.d_dense_q.ptr(),
                        0,
                        k_cache.ptr(),
                        v_cache.ptr(),
                        1,
                        self.cfg.nh_q,
                        self.cfg.nh_kv,
                        qkv_stride,
                        qkv_stride,
                        0,
                        self.max_ctx,
                        self.cfg.rope_theta,
                        rope_linear_factor,
                        self.cfg.rms_norm_eps,
                        false,
                        ctrl,
                    )?;
                    self.ops.dense_gqa_decode_d128(
                        &self.stream,
                        self.d_dense_q.ptr(),
                        k_cache.ptr(),
                        v_cache.ptr(),
                        self.d_dense_op.ptr(),
                        self.d_dense_lp.ptr(),
                        self.d_attn_out.ptr(),
                        self.cfg.nh_q,
                        self.cfg.nh_kv,
                        ARK_GDN_DECODE_SPLITS,
                        0,
                        attn_scale,
                        ctrl,
                    )?;
                }
                _ => unreachable!(),
            }

            layer.o_proj.forward(
                &self.linear,
                &self.stream,
                self.d_attn_out.ptr(),
                q_dim,
                self.d_proj_out.ptr(),
                h,
                1,
                false,
            )?;
            self.ops
                .residual_add_bf16(&self.stream, self.d_x.ptr(), self.d_proj_out.ptr(), h)?;

            self.ops.rmsnorm_bf16(
                &self.stream,
                self.d_x.ptr(),
                layer.post_attn_ln.ptr(),
                self.d_norm.ptr(),
                1,
                h,
                self.cfg.rms_norm_eps,
                false,
            )?;
            layer.gate_up_proj.forward(
                &self.linear,
                &self.stream,
                self.d_norm.ptr(),
                h,
                self.d_mlp_gu.ptr(),
                2 * self.cfg.intermediate_size,
                1,
                false,
            )?;
            self.linear.swiglu_split_bf16(
                &self.stream,
                self.d_mlp_gu.ptr(),
                self.d_mlp_act.ptr(),
                1,
                self.cfg.intermediate_size,
                0.0,
            )?;
            layer.down_proj.forward(
                &self.linear,
                &self.stream,
                self.d_mlp_act.ptr(),
                self.cfg.intermediate_size,
                self.d_proj_out.ptr(),
                h,
                1,
                false,
            )?;
            self.ops
                .residual_add_bf16(&self.stream, self.d_x.ptr(), self.d_proj_out.ptr(), h)?;
        }

        // Final RMSNorm + lm_head -> FP32 logits (+ optional GPU argmax)
        self.ops.rmsnorm_bf16(
            &self.stream,
            self.d_x.ptr(),
            self.final_norm.ptr(),
            self.d_norm.ptr(),
            1,
            h,
            self.cfg.rms_norm_eps,
            false,
        )?;
        self.lm_head.forward(
            &self.linear,
            &self.stream,
            self.d_norm.ptr(),
            h,
            self.d_logits.ptr(),
            self.cfg.vocab_size,
            1,
            true,
        )?;
        if with_argmax {
            self.ops.argmax_f32(
                &self.stream,
                self.d_logits.ptr(),
                self.d_argmax_vals.ptr(),
                self.d_argmax_idxs.ptr(),
                self.d_argmax_out.ptr(),
                self.cfg.vocab_size,
                ARGMAX_PARTS,
            )?;
        }
        Ok(())
    }

    fn ensure_decode_graph(&mut self, greedy: bool) -> Result<(), Box<dyn Error>> {
        let missing = if greedy {
            self.decode_graph_greedy.is_none()
        } else {
            self.decode_graph_logits.is_none()
        };
        if !missing {
            return Ok(());
        }
        self.stream.synchronize()?;
        self.stream.begin_capture()?;
        if let Err(e) = self.emit_decode_step_ops(greedy) {
            self.stream.abort_capture();
            return Err(e);
        }
        let exec = self.stream.end_capture_instantiate()?;
        if greedy {
            self.decode_graph_greedy = Some(exec);
        } else {
            self.decode_graph_logits = Some(exec);
        }
        Ok(())
    }

    fn apply_dense_kv_drop_and_repos(
        &mut self,
        seq_len: usize,
        delta_ranges: &[(usize, usize)],
        repos: bool,
    ) -> Result<usize, Box<dyn Error>> {
        if self.is_ark_gdn() {
            return Err("in-place dense KV compaction is unavailable in Ark-GDN mode".into());
        }
        let rope = if repos {
            AkvRopeParams::standard(self.cfg.head_dim, self.cfg.rope_theta as f64)
        } else {
            AkvRopeParams::none()
        };
        let mut surviving = seq_len;
        for kv in &self.kv_states {
            let LayerKvState::Dense { k_cache, v_cache } = kv else {
                unreachable!();
            };
            match self.tiered_kernels.akv_drop_and_repos_raw(
                &self.stream,
                KvHotDtype::Bf16,
                k_cache.ptr(),
                v_cache.ptr(),
                0,
                seq_len,
                self.cfg.nh_kv,
                self.cfg.head_dim,
                self.max_ctx,
                delta_ranges,
                rope,
            ) {
                Ok(new_len) => surviving = new_len,
                Err(e) => {
                    let _ = self.stream.synchronize();
                    self.pos = 0;
                    self.invalidate_live_prefix();
                    return Err(e.into());
                }
            }
        }
        Ok(surviving)
    }

    fn prefill_tail_and_logits(&mut self, tail: &[i32]) -> Result<Vec<f32>, Box<dyn Error>> {
        self.prefill_tail(tail, Some(self.pos + tail.len()))
    }

    fn prefill_tail(&mut self, tail: &[i32], final_prompt_len: Option<usize>) -> Result<Vec<f32>, Box<dyn Error>> {
        if tail.is_empty() {
            return Err("empty prefill tail".into());
        }
        if self.pos.saturating_add(tail.len()) > self.max_ctx {
            return Err(format!(
                "prefill end {} exceeds max_ctx {}",
                self.pos.saturating_add(tail.len()),
                self.max_ctx
            )
            .into());
        }
        let res = (|| -> Result<Vec<f32>, Box<dyn Error>> {
            let mut offset = 0usize;
            let mut last_chunk = 0usize;
            let mut probe = self.wsp_probe_dir.as_ref().filter(|_| final_prompt_len.is_some()).map(|dir| {
                WspProbe::new(dir, "qwen3", self.patch_sha256, self.cfg.num_layers, self.cfg.hidden_size, 0)
            });
            while offset < tail.len() {
                let chunk = (tail.len() - offset).min(self.max_chunk);
                let pos0 = self.pos;
                self.ensure_ark_pool_headroom(chunk)?;
                self.upload_embeddings(&tail[offset..offset + chunk])?;
                let capture = if offset + chunk == tail.len() { probe.as_mut() } else { None };
                self.run_layers_prefill_chunk(chunk, pos0, capture)?;
                offset += chunk;
                self.pos = pos0 + chunk;
                last_chunk = chunk;
            }
            self.ark_pool_safe_steps = 0;
            let h = self.cfg.hidden_size;
            let last_x = self.d_x.at((last_chunk - 1) * h * 2);
            self.ops.rmsnorm_bf16(
                &self.stream,
                last_x,
                self.final_norm.ptr(),
                self.d_norm.ptr(),
                1,
                h,
                self.cfg.rms_norm_eps,
                false,
            )?;
            self.lm_head.forward(
                &self.linear,
                &self.stream,
                self.d_norm.ptr(),
                h,
                self.d_logits.ptr(),
                self.cfg.vocab_size,
                1,
                true,
            )?;
            let mut logits = vec![0f32; self.cfg.vocab_size];
            unsafe {
                self.stream.dtoh_async(
                    logits.as_mut_ptr() as *mut u8,
                    self.d_logits.ptr(),
                    logits.len() * 4,
                )?;
            }
            self.stream.synchronize()?;
            if let (Some(probe), Some(len)) = (probe, final_prompt_len) {
                probe.finish(&self.stream, self.d_norm.ptr(), &logits, len)?;
            }
            Ok(logits)
        })();
        if res.is_err() {
            self.pos = 0;
            self.invalidate_live_prefix();
        }
        res
    }

    /// Prefill `tokens` from `pos = 0` (resetting state first) and return FP32 logits for the last token.
    pub fn prefill_and_logits(&mut self, tokens: &[i32]) -> Result<Vec<f32>, Box<dyn Error>> {
        if tokens.is_empty() {
            return Err("empty prompt tokens".into());
        }
        if tokens.len() > self.max_ctx {
            return Err(
                format!("prompt length {} exceeds max_ctx {}", tokens.len(), self.max_ctx).into(),
            );
        }
        self.reset_state()?;
        let logits = self.prefill_tail_and_logits(tokens)?;
        if !self.is_ark_gdn() && self.wsp_probe_dir.is_none() {
            self.live_tokens = tokens.to_vec();
            self.live_raw_tokens = tokens.to_vec();
            self.live_applied_ops = AkvCacheOps::default();
            self.live_norepos_compacted_len = 0;
            self.live_last_logits = Some(logits.clone());
        }
        Ok(logits)
    }

    fn prefill_with_cache_ops(
        &mut self,
        prompt: &[i32],
        ops: &AkvCacheOps,
    ) -> Result<(Vec<f32>, usize), Box<dyn Error>> {
        let eff_len = ops
            .validate_for_prompt(prompt.len())
            .map_err(Box::<dyn Error>::from)?;
        if eff_len > self.max_ctx {
            return Err(format!(
                "effective prompt length {eff_len} exceeds max_ctx {}",
                self.max_ctx
            )
            .into());
        }
        let effective_tokens = ops.apply_to_tokens(prompt);

        if !self.is_ark_gdn() {
            if self.wsp_probe_dir.is_none() && self.live_tokens.len() == self.pos {
                let raw_matched = common_prefix_len(&self.live_raw_tokens, prompt);
                if raw_matched >= ops.max_drop_end() {
                    if let Some(delta) = ops.incremental_delta_from(&self.live_applied_ops) {
                        if delta.is_empty() {
                            let matched_eff = ops.surviving_before(raw_matched);
                            if raw_matched == prompt.len()
                                && self.live_raw_tokens.len() == prompt.len()
                            {
                                if let Some(logits) = self.live_last_logits.clone() {
                                    return Ok((logits, matched_eff));
                                }
                            }
                            // With `repos == false`, replaying `effective_tokens[last]` when there
                            // is no post-prefix tail would overwrite a surviving pre-compaction key
                            // at the compacted slot index instead of its original RoPE position (S9).
                            let replay_overwrites_norepos = !ops.repos
                                && matched_eff >= effective_tokens.len()
                                && (ops.max_drop_end() == prompt.len()
                                    || effective_tokens.len() - 1
                                        < self.live_norepos_compacted_len);
                            if matched_eff > 0 && !replay_overwrites_norepos {
                                let reuse = matched_eff.min(effective_tokens.len() - 1);
                                self.pos = reuse;
                                self.live_tokens.truncate(reuse);
                                self.live_norepos_compacted_len =
                                    self.live_norepos_compacted_len.min(reuse);
                                self.live_last_logits = None;
                                let tail = &effective_tokens[reuse..];
                                let logits = self.prefill_tail_and_logits(tail)?;
                                self.live_tokens.extend_from_slice(tail);
                                self.live_raw_tokens = prompt.to_vec();
                                self.live_last_logits = Some(logits.clone());
                                return Ok((logits, reuse));
                            }
                        } else {
                            let matched_in_live =
                                self.live_applied_ops.surviving_before(raw_matched);
                            let delta_max_end = delta.last().map_or(0, |&(_, e)| e);
                            let delta_dropped: usize = delta.iter().map(|&(s, e)| e - s).sum();
                            let surviving_after_delta =
                                matched_in_live.saturating_sub(delta_dropped);
                            // With `repos == false`, Path B requires both a surviving post-drop
                            // tail (so terminal logits are computed without replaying slot
                            // `surviving - 1` at the wrong RoPE position) and an unmodified raw
                            // live cache (since a prior `repos == false` drop already encoded
                            // post-drop tokens at shifted positions, S9).
                            let norepos_incompatible = !ops.repos
                                && (surviving_after_delta >= effective_tokens.len()
                                    || !self.live_applied_ops.is_empty());
                            if matched_in_live >= delta_max_end
                                && matched_in_live > delta_dropped
                                && !norepos_incompatible
                            {
                                let surviving = self.apply_dense_kv_drop_and_repos(
                                    matched_in_live,
                                    &delta,
                                    ops.repos,
                                )?;
                                let compacted = apply_drop_ranges_to_slice(
                                    &self.live_tokens[..matched_in_live],
                                    &delta,
                                );
                                debug_assert_eq!(surviving, compacted.len());
                                debug_assert_eq!(
                                    compacted.as_slice(),
                                    &effective_tokens[..surviving]
                                );
                                let reuse = surviving.min(effective_tokens.len() - 1);
                                self.pos = reuse;
                                self.live_tokens = compacted[..reuse].to_vec();
                                self.live_applied_ops = ops.clone();
                                self.live_norepos_compacted_len =
                                    if ops.repos { 0 } else { surviving };
                                self.live_last_logits = None;
                                let tail = &effective_tokens[reuse..];
                                let logits = self.prefill_tail_and_logits(tail)?;
                                self.live_tokens.extend_from_slice(tail);
                                self.live_raw_tokens = prompt.to_vec();
                                self.live_last_logits = Some(logits.clone());
                                return Ok((logits, reuse));
                            }
                        }
                    }
                }
            }

            // Cold miss with `repos == false` and 2+ drop ranges: only surviving tokens sandwiched
            // between earlier drops and the final drop need raw prefill at original RoPE positions.
            let raw_prefill_end = ops.cold_norepos_raw_prefill_end();
            if raw_prefill_end > 0 {
                if raw_prefill_end > self.max_ctx {
                    return Err(format!(
                        "cold cache_ops with repos=false requires pre-final-drop raw prefix ({raw_prefill_end}) <= max_ctx ({})",
                        self.max_ctx
                    )
                    .into());
                }
                let prefix_drops = &ops.drop_ranges[..ops.drop_ranges.len() - 1];
                let prefix_dropped: usize = prefix_drops.iter().map(|&(s, e)| e - s).sum();
                if raw_prefill_end > prefix_dropped {
                    self.reset_state()?;
                    let final_raw = raw_prefill_end - prefix_dropped == eff_len;
                    let raw_logits = self.prefill_tail(&prompt[..raw_prefill_end], final_raw.then_some(eff_len))?;
                    let surviving =
                        self.apply_dense_kv_drop_and_repos(raw_prefill_end, prefix_drops, false)?;
                    if self.wsp_probe_dir.is_some() {
                        self.pos = surviving;
                        let logits = if final_raw {
                            raw_logits
                        } else {
                            self.prefill_tail_and_logits(&effective_tokens[surviving..])?
                        };
                        return Ok((logits, 0));
                    }
                    let compacted =
                        apply_drop_ranges_to_slice(&prompt[..raw_prefill_end], prefix_drops);
                    debug_assert_eq!(surviving, compacted.len());
                    debug_assert_eq!(compacted.as_slice(), &effective_tokens[..surviving]);
                    if surviving == effective_tokens.len() {
                        // Final drop consumed the prompt suffix: preserve all surviving KV rows
                        // at their original RoPE positions and return the exact raw-prefill logits
                        // without replaying the last surviving token at slot `surviving - 1` (S9).
                        self.pos = surviving;
                        self.live_tokens = compacted;
                        self.live_raw_tokens = prompt.to_vec();
                        self.live_applied_ops = ops.clone();
                        self.live_norepos_compacted_len = surviving;
                        self.live_last_logits = Some(raw_logits.clone());
                        return Ok((raw_logits, 0));
                    }
                    self.pos = surviving;
                    self.live_tokens = compacted;
                    self.live_applied_ops = ops.clone();
                    self.live_norepos_compacted_len = surviving;
                    self.live_last_logits = None;
                    let tail = &effective_tokens[surviving..];
                    let logits = self.prefill_tail_and_logits(tail)?;
                    self.live_tokens.extend_from_slice(tail);
                    self.live_raw_tokens = prompt.to_vec();
                    self.live_last_logits = Some(logits.clone());
                    return Ok((logits, 0));
                }
            }

            // Standard cold miss (`ops.is_empty()`, `ops.repos == true`, or single/prefix-only drop).
            self.reset_state()?;
            let logits = self.prefill_tail_and_logits(&effective_tokens)?;
            if self.wsp_probe_dir.is_some() {
                return Ok((logits, 0));
            }
            self.live_tokens = effective_tokens;
            self.live_raw_tokens = prompt.to_vec();
            self.live_applied_ops = ops.clone();
            self.live_norepos_compacted_len = 0;
            self.live_last_logits = Some(logits.clone());
            return Ok((logits, 0));
        }

        // Ark-GDN hybrid mode (no incremental dense KV compaction; always cold-prefill).
        self.reset_state()?;
        let logits = self.prefill_tail_and_logits(&effective_tokens)?;
        Ok((logits, 0))
    }

    /// Single-token autoregressive decode step via captured CUDA Driver Graph (returns greedy token ID).
    pub fn decode_step_greedy(&mut self, token: i32) -> Result<i32, Box<dyn Error>> {
        if self.pos >= self.max_ctx {
            return Err(format!("context limit {} reached", self.max_ctx).into());
        }
        if self.is_ark_gdn() && self.ark_pool_safe_steps == 0 {
            self.ensure_ark_pool_headroom(64)?;
        }
        let step_res = (|| -> Result<i32, Box<dyn Error>> {
            let pos_i32 = self.pos as i32;
            self.ensure_decode_graph(true)?;
            let h = self.cfg.hidden_size;
            let tid = (token.max(0) as usize).min(self.cfg.vocab_size - 1);
            let emb = &self.embed_host_bf16[tid * h..(tid + 1) * h];
            unsafe {
                self.stream
                    .htod_async(self.d_ctrl_pos.ptr(), &pos_i32 as *const i32 as *const u8, 4)?;
                self.stream
                    .htod_async(self.d_x.ptr(), emb.as_ptr() as *const u8, h * 2)?;
            }
            self.decode_graph_greedy
                .as_ref()
                .unwrap()
                .launch(&self.stream)?;
            let mut next_tok = 0i32;
            unsafe {
                self.stream.dtoh_async(
                    &mut next_tok as *mut i32 as *mut u8,
                    self.d_argmax_out.ptr(),
                    4,
                )?;
            }
            self.stream.synchronize()?;
            Ok(next_tok)
        })();
        match step_res {
            Ok(next_tok) => {
                self.pos += 1;
                self.ark_pool_safe_steps = self.ark_pool_safe_steps.saturating_sub(1);
                if !self.is_ark_gdn() && self.live_tokens.len() + 1 == self.pos {
                    self.live_tokens.push(token);
                    self.live_raw_tokens.push(token);
                    self.live_last_logits = None;
                }
                Ok(next_tok)
            }
            Err(e) => {
                self.pos = 0;
                self.invalidate_live_prefix();
                Err(e)
            }
        }
    }

    /// Single-token autoregressive decode step via captured CUDA Driver Graph (returns FP32 logits).
    pub fn decode_step_logits(&mut self, token: i32) -> Result<Vec<f32>, Box<dyn Error>> {
        if self.pos >= self.max_ctx {
            return Err(format!("context limit {} reached", self.max_ctx).into());
        }
        if self.is_ark_gdn() && self.ark_pool_safe_steps == 0 {
            self.ensure_ark_pool_headroom(64)?;
        }
        let step_res = (|| -> Result<Vec<f32>, Box<dyn Error>> {
            let pos_i32 = self.pos as i32;
            self.ensure_decode_graph(false)?;
            let h = self.cfg.hidden_size;
            let tid = (token.max(0) as usize).min(self.cfg.vocab_size - 1);
            let emb = &self.embed_host_bf16[tid * h..(tid + 1) * h];
            unsafe {
                self.stream
                    .htod_async(self.d_ctrl_pos.ptr(), &pos_i32 as *const i32 as *const u8, 4)?;
                self.stream
                    .htod_async(self.d_x.ptr(), emb.as_ptr() as *const u8, h * 2)?;
            }
            self.decode_graph_logits
                .as_ref()
                .unwrap()
                .launch(&self.stream)?;
            let mut logits = vec![0f32; self.cfg.vocab_size];
            unsafe {
                self.stream.dtoh_async(
                    logits.as_mut_ptr() as *mut u8,
                    self.d_logits.ptr(),
                    logits.len() * 4,
                )?;
            }
            self.stream.synchronize()?;
            Ok(logits)
        })();
        match step_res {
            Ok(logits) => {
                self.pos += 1;
                self.ark_pool_safe_steps = self.ark_pool_safe_steps.saturating_sub(1);
                if !self.is_ark_gdn() && self.live_tokens.len() + 1 == self.pos {
                    self.live_tokens.push(token);
                    self.live_raw_tokens.push(token);
                    self.live_last_logits = Some(logits.clone());
                }
                Ok(logits)
            }
            Err(e) => {
                self.pos = 0;
                self.invalidate_live_prefix();
                Err(e)
            }
        }
    }

    pub fn runtime_stats(&self) -> Result<ArkGdnRuntimeStats, Box<dyn Error>> {
        let seq_t = self.pos.max(1);
        let dense_bytes = self.cfg.num_layers * seq_t * self.cfg.kv_dim() * 2 * 2;
        let mut total_state = 0usize;
        let mut global_pool = 0usize;
        let mut gdn_state = 0usize;
        let mut global_tokens = 0usize;

        for kv in &self.kv_states {
            total_state += kv.vram_bytes();
            if let LayerKvState::ArkGdn(st) = kv {
                global_pool += st.global_kv_pool_bytes();
                gdn_state += st.gdn_state_bytes();
                for &len in &st.read_kv_lens(&self.stream)? {
                    global_tokens += len.max(0) as usize;
                }
            }
        }
        let adapted_layers = self
            .kv_states
            .iter()
            .filter(|kv| matches!(kv, LayerKvState::ArkGdn(_)))
            .count();
        let evicted_head_tokens = match self.ark_params {
            Some(ap) => {
                adapted_layers
                    * ap.nh_kv
                    * self
                        .pos
                        .saturating_sub(ap.sink_tokens + ap.local_window)
            }
            None => 0,
        };
        let weights_bytes: usize = self
            .layers
            .iter()
            .map(|l| l.backbone_vram_bytes() + l.adapter_vram_bytes())
            .sum::<usize>()
            + self.final_norm.len()
            + self.lm_head.vram_bytes();
        let mib = |b: usize| (b as f64) / (1024.0 * 1024.0);
        Ok(ArkGdnRuntimeStats {
            is_ark_gdn: self.is_ark_gdn(),
            seq_len: self.pos,
            weights_mib: mib(weights_bytes),
            state_allocated_mib: mib(total_state),
            global_kv_pool_mib: mib(global_pool),
            gdn_state_mib: mib(gdn_state),
            dense_equiv_kv_mib: mib(dense_bytes),
            vram_savings_x: (dense_bytes as f64) / (total_state.max(1) as f64),
            global_retained_tokens: global_tokens,
            evicted_head_tokens,
            global_retained_fraction: (global_tokens as f64)
                / (evicted_head_tokens.max(1) as f64),
        })
    }
}

impl InferenceEngine for DenseRopeEngine {
    fn set_wsp_probe(&mut self, out_dir: Option<PathBuf>) -> Result<(), Box<dyn Error>> {
        self.wsp_probe_dir = out_dir;
        Ok(())
    }

    fn arch(&self) -> ModelArch {
        ModelArch::Qwen3
    }

    fn chat_template(&self) -> ChatTemplateKind {
        ChatTemplateKind::ChatMl
    }

    fn load_summary(&self) -> &LoadSummary {
        &self.load_summary
    }

    fn decode_settings(&self) -> Option<String> {
        let q = if self.pack_dense_q4 { "Q4" } else { "BF16" };
        let hq = if self.pack_head_q4 { "Q4" } else { "BF16" };
        match &self.adapter_label {
            Some(ad) => Some(format!(
                "dense={q} head={hq} ark_gdn={ad} thr_scale={:.2}",
                self.threshold_scale
            )),
            None => Some(format!("dense={q} head={hq} kv=dense_bf16")),
        }
    }

    fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    fn has_drafter(&self) -> bool {
        false
    }

    fn pool_stats(&self) -> PoolStats {
        PoolStats::default()
    }

    fn expert_hits(&self) -> &[u64] {
        &self.empty_hits
    }

    fn health(&self) -> EngineHealth {
        EngineHealth {
            arch: self.arch().as_str(),
            pure_attention: self.ark_params.is_none(),
            drafter: false,
            vision: false,
            max_ctx: self.max_ctx,
            vram_slots: 0,
            ram_slots: 0,
            vram_am_pinned: 0,
            ram_am_pinned: 0,
            address_protected_layers: Vec::new(),
        }
    }

    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((151667, 151668))
    }

    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        self.generate_stream_inner(req, None, on_token)
    }

    fn generate_stream_with_cache_ops(
        &mut self,
        req: &GenerateRequest<'_>,
        cache_ops: Option<&AkvCacheOps>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        self.generate_stream_inner(req, cache_ops, on_token)
    }
}

impl DenseRopeEngine {
    fn generate_stream_inner(
        &mut self,
        req: &GenerateRequest<'_>,
        cache_ops: Option<&AkvCacheOps>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        if !req.vision_spans.is_empty() {
            return Err("DenseRopeEngine does not have a vision encoder".into());
        }
        let prompt = req.prompt_tokens;
        if prompt.is_empty() {
            return Err("empty prompt_tokens".into());
        }
        let owned_ops = cache_ops.cloned().unwrap_or_default();
        if !owned_ops.is_empty() && !self.health().pure_attention && !owned_ops.allow_hybrid_approx
        {
            return Err(
                "cache_ops is disabled by default when Ark-GDN side-adapter is active \
                 (pure_attention=false); set cache_ops.allow_hybrid_approx=true to opt into \
                 approximate token excision"
                    .into(),
            );
        }
        let effective_len = owned_ops
            .validate_for_prompt(prompt.len())
            .map_err(Box::<dyn Error>::from)?;
        if effective_len > self.max_ctx {
            return Err(format!(
                "prompt length {effective_len} exceeds max_ctx {}",
                self.max_ctx
            )
            .into());
        }

        let t_pf = Instant::now();
        let (first_logits, prefix_cached_tokens) =
            self.prefill_with_cache_ops(prompt, &owned_ops)?;
        let prefill_secs = t_pf.elapsed().as_secs_f64();

        if req.max_tokens == 0 {
            return Ok(GenerateResult {
                prompt_tokens: effective_len,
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

        let greedy = req.temperature <= 1e-5;
        let mut rng = if req.seed == 0 {
            0x9E37_79B9_7F4A_7C15u64
        } else {
            req.seed
        };

        let mut next_tok = sample_logits(&first_logits, req.temperature, req.top_p, &mut rng);
        let mut generated = Vec::with_capacity(req.max_tokens.min(4096));
        generated.push(next_tok);

        let mut finish_reason = "length";
        if self.cfg.eos_tokens.contains(&next_tok) {
            finish_reason = "stop";
            let _ = on_token(next_tok);
            return Ok(GenerateResult {
                prompt_tokens: effective_len,
                prefix_cached_tokens,
                prefix_from_disk: false,
                generated_tokens: generated,
                decode_steps: 0,
                prefill_secs,
                decode_secs: 0.0,
                spec_stats: SpecDecodeStats::default(),
                finish_reason,
            });
        }
        if !on_token(next_tok) {
            return Ok(GenerateResult {
                prompt_tokens: effective_len,
                prefix_cached_tokens,
                prefix_from_disk: false,
                generated_tokens: generated,
                decode_steps: 0,
                prefill_secs,
                decode_secs: 0.0,
                spec_stats: SpecDecodeStats::default(),
                finish_reason: "cancelled",
            });
        }

        // Pre-ensure Ark-GDN pool headroom before capturing/launching the decode graph!
        let remaining = req.max_tokens.saturating_sub(1);
        self.ensure_ark_pool_headroom(remaining.min(64))?;

        let t_dec = Instant::now();
        let mut decode_steps = 0usize;
        while generated.len() < req.max_tokens {
            if self.pos >= self.max_ctx {
                finish_reason = "length";
                break;
            }
            if decode_steps > 0 && decode_steps % 32 == 0 {
                let rem = (req.max_tokens - generated.len()).min(64);
                self.ensure_ark_pool_headroom(rem)?;
            }
            next_tok = if greedy {
                self.decode_step_greedy(next_tok)?
            } else {
                let logits = self.decode_step_logits(next_tok)?;
                sample_logits(&logits, req.temperature, req.top_p, &mut rng)
            };
            decode_steps += 1;
            generated.push(next_tok);
            if self.cfg.eos_tokens.contains(&next_tok) {
                finish_reason = "stop";
                let _ = on_token(next_tok);
                break;
            }
            if !on_token(next_tok) {
                finish_reason = "cancelled";
                break;
            }
        }
        let decode_secs = t_dec.elapsed().as_secs_f64();

        Ok(GenerateResult {
            prompt_tokens: effective_len,
            prefix_cached_tokens,
            prefix_from_disk: false,
            generated_tokens: generated,
            decode_steps,
            prefill_secs,
            decode_secs,
            spec_stats: SpecDecodeStats::default(),
            finish_reason,
        })
    }
}

#[inline]
fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn read_bf16_vec(index: &SafetensorsIndex, name: &str) -> Result<Vec<u16>, Box<dyn Error>> {
    let loc = index.get(name)?;
    let raw = index.read_vec(name)?;
    match loc.dtype.as_str() {
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()),
        other => Err(format!("unsupported dtype '{other}' for tensor {name}").into()),
    }
}

fn upload_bf16_tensor(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    index: &SafetensorsIndex,
    name: &str,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let host = read_bf16_vec(index, name)?;
    let buf = ctx.alloc_device(host.len() * 2)?;
    unsafe {
        stream.htod_async(buf.ptr(), host.as_ptr() as *const u8, host.len() * 2)?;
    }
    stream.synchronize()?;
    Ok(buf)
}

fn sample_logits(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> i32 {
    if temperature <= 1e-5 {
        let (best_id, _) = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
        return best_id as i32;
    }
    let inv_t = 1.0f32 / temperature;
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(256);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < 256 {
            top.push((i, v));
            if top.len() == 256 {
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            }
        } else if v > top[255].1 {
            top[255] = (i, v);
            let mut k = 255;
            while k > 0 && top[k].1 > top[k - 1].1 {
                top.swap(k, k - 1);
                k -= 1;
            }
        }
    }
    if top.is_empty() {
        return 0;
    }
    if top.len() < 256 {
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    }
    let max_l = top[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(top.len());
    let mut sum_p = 0.0f32;
    for &(id, l) in &top {
        let p = ((l - max_l) * inv_t).exp();
        sum_p += p;
        probs.push((id, p));
    }
    let cutoff = top_p.clamp(1e-4, 1.0) * sum_p;
    let mut kept = 0usize;
    let mut cum = 0.0f32;
    for &(_, p) in &probs {
        cum += p;
        kept += 1;
        if cum >= cutoff {
            break;
        }
    }
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let u = (((*rng >> 40) as f32) / ((1u32 << 24) as f32)) * cum;
    let mut acc = 0.0f32;
    for &(id, p) in &probs[..kept] {
        acc += p;
        if acc >= u {
            return id as i32;
        }
    }
    probs[kept - 1].0 as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm53::ForwardOpts;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SYNTH_SEQ: AtomicU64 = AtomicU64::new(1);

    fn write_synthetic_qwen3_ckpt(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        let cfg_json = r#"{
            "model_type": "qwen3",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
            "eos_token_id": [63]
        }"#;
        fs::write(dir.join("config.json"), cfg_json).unwrap();

        // Deterministic small BF16 weights with non-trivial variance so attention & RoPE deltas are clear.
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_bf16 = |scale: f32, bias: f32| -> u16 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            f32_to_bf16(u * scale + bias)
        };

        let mut tensors: Vec<(String, Vec<usize>, Vec<u16>)> = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, scale: f32, bias: f32| {
            let n: usize = shape.iter().product();
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                vals.push(next_bf16(scale, bias));
            }
            tensors.push((name, shape, vals));
        };

        add("model.embed_tokens.weight".into(), vec![64, 256], 0.25, 0.0);
        add("model.norm.weight".into(), vec![256], 0.05, 1.0);
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            add(format!("{p}.input_layernorm.weight"), vec![256], 0.05, 1.0);
            add(format!("{p}.self_attn.q_proj.weight"), vec![256, 256], 0.08, 0.0);
            add(format!("{p}.self_attn.k_proj.weight"), vec![256, 256], 0.08, 0.0);
            add(format!("{p}.self_attn.v_proj.weight"), vec![256, 256], 0.08, 0.0);
            add(format!("{p}.self_attn.q_norm.weight"), vec![128], 0.05, 1.0);
            add(format!("{p}.self_attn.k_norm.weight"), vec![128], 0.05, 1.0);
            add(format!("{p}.self_attn.o_proj.weight"), vec![256, 256], 0.06, 0.0);
            add(format!("{p}.post_attention_layernorm.weight"), vec![256], 0.05, 1.0);
            add(format!("{p}.mlp.gate_proj.weight"), vec![512, 256], 0.06, 0.0);
            add(format!("{p}.mlp.up_proj.weight"), vec![512, 256], 0.06, 0.0);
            add(format!("{p}.mlp.down_proj.weight"), vec![256, 512], 0.06, 0.0);
        }

        // Write standard safetensors binary: u64 LE header_len + JSON header + raw BF16 payload.
        let mut header_entries = Vec::with_capacity(tensors.len());
        let mut data_bytes = Vec::new();
        for (name, shape, vals) in &tensors {
            let start = data_bytes.len();
            for &v in vals {
                data_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let end = data_bytes.len();
            let shape_str: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                shape_str.join(",")
            ));
        }
        let header_json = format!("{{{}}}", header_entries.join(","));
        let mut f = fs::File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(header_json.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header_json.as_bytes()).unwrap();
        f.write_all(&data_bytes).unwrap();
    }

    #[test]
    fn gpu_wsp_dense_rope_tied_head_and_final_prompt_probe() {
        use crate::wsp_probe::tests::{TempDir, check};
        use m3tis_format::weight_patch::WeightPatch;

        let dir = TempDir::new("dense");
        let ckpt = dir.0.join("ckpt");
        let file = dir.0.join("patch.safetensors");
        let out = dir.0.join("out");
        write_synthetic_qwen3_ckpt(&ckpt);
        let ctx = CudaContext::new(0).unwrap();
        let mut opts = LoadOptions { max_ctx: 128, max_chunk_rows: 8, ..LoadOptions::default() };
        let prompt: Vec<_> = (1..20).collect();
        let mut base = DenseRopeEngine::load(&ctx, &ckpt, &opts).unwrap();
        let clean = base.prefill_and_logits(&prompt).unwrap();
        let embeddings = base.embed_host_bf16.clone();
        let clean_bytes = base.load_summary().dense_vram_mib;
        drop(base);

        let original = SafetensorsIndex::open_dir(&ckpt).unwrap();
        WeightPatch::write_safetensors(&ckpt.join("z-edit.safetensors"), "[]", None, None,
            &[("model.embed_tokens.weight", "F32", &[1], &1f32.to_le_bytes())]).unwrap();
        let colocated = SafetensorsIndex::open_dir(&ckpt).unwrap();
        assert_eq!(original.shards, colocated.shards);
        assert_eq!(original.raw_read_digest(), colocated.raw_read_digest());
        assert_eq!(original.shards_meta_digest().unwrap(), colocated.shards_meta_digest().unwrap());
        opts.weight_patch_path = Some(file.clone());
        let load = |ops: &str| {
            WeightPatch::write_safetensors(&file, ops, Some("qwen3"), None, &[]).unwrap();
            DenseRopeEngine::load(&ctx, &ckpt, &opts)
        };
        let mut noop = load("[]").unwrap();
        assert_eq!(noop.prefill_and_logits(&prompt).unwrap(), clean);
        assert!(load(r#"[{"op":"scale","tensor":"layers.0.bad"}]"#).err().unwrap().to_string().contains("layers.0.bad"));
        let mut head = load(r#"[{"op":"scale","factor":-1,"tensor":"lm_head.weight","keep_bf16":true}]"#).unwrap();
        assert_eq!(head.embed_host_bf16, embeddings);
        assert!(matches!(head.lm_head, LinearWeight::Bf16 { .. }));
        assert!(head.load_summary().dense_vram_mib > clean_bytes);
        let logits = head.prefill_and_logits(&prompt).unwrap();
        assert!(logits.iter().zip(&clean).any(|(x,y)| x*y < 0.));
        let hash = WeightPatch::load(&file).unwrap().sha256;
        head.set_wsp_probe(Some(out.clone())).unwrap();
        let req = GenerateRequest {
            prompt_tokens: &prompt, vision_spans: &[], max_tokens: 0, max_drafts: 0, conf_threshold: 0.0,
            temperature: 0.0, top_p: 1.0, min_p: 0.0, seed: 42, fwd_opts: ForwardOpts::default(),
        };
        let res = head.generate_stream(&req, &mut |_| panic!("decoded in probe-only mode")).unwrap();
        assert_eq!(res.prefix_cached_tokens, 0);
        assert_eq!(res.decode_steps, 0);
        assert!(head.live_tokens.is_empty());
        let embedding: Vec<_> = embeddings[19 * 256..20 * 256].iter()
            .map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let norm = read_bf16(&head.stream, head.d_norm.ptr(), 256).unwrap();
        let idx = check(&out, "qwen3", Some(hash), prompt.len(), 2, &embedding, &norm, &logits);
        assert_eq!(idx.tensors.len(), 5);
        let before = fs::read(out.join("probe.safetensors")).unwrap();
        head.decode_step_logits(12).unwrap();
        assert_eq!(fs::read(out.join("probe.safetensors")).unwrap(), before);
        head.set_wsp_probe(None).unwrap();

        for end in [14, prompt.len()] {
            let ops = AkvCacheOps::normalize(&[(1, 3), (12, end)], false, false).unwrap();
            head.set_wsp_probe(None).unwrap();
            head.reset_state().unwrap();
            let (expected, _) = head.prefill_with_cache_ops(&prompt, &ops).unwrap();
            head.set_wsp_probe(Some(out.clone())).unwrap();
            let (actual, cached) = head.prefill_with_cache_ops(&prompt, &ops).unwrap();
            assert_eq!(cached, 0);
            assert_eq!(actual, expected);
            let idx = SafetensorsIndex::open_file(&out.join("probe.safetensors")).unwrap();
            assert_eq!(crate::wsp_probe::tests::read(&idx, "final_logits", &[64]), expected);
            assert!(head.live_tokens.is_empty());
        }

        let mut tied = load(r#"[{"op":"scale","factor":0,"tensor":"embed_tokens.weight"}]"#).unwrap();
        assert!(tied.embed_host_bf16.iter().all(|b| b & 0x7fff == 0));
        // Restore only the input rows to distinguish a zero head from zero activations.
        tied.embed_host_bf16 = embeddings;
        assert!(tied.prefill_and_logits(&prompt).unwrap().iter().all(|&x| x == 0.));
    }

    #[test]
    fn gpu_dense_rope_akv_in_place_drop_repos_and_rolling_delta() {
        let dir = std::env::temp_dir().join(format!(
            "m3tis_dense_rope_akv_{}_{}",
            std::process::id(),
            SYNTH_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        write_synthetic_qwen3_ckpt(&dir);

        let ctx = CudaContext::new(0).expect("CUDA GPU required");
        let mut opts = LoadOptions::default();
        opts.max_ctx = 160;
        opts.max_chunk_rows = 32;
        opts.pack_dense_q4 = false;
        opts.pack_head_q4 = false;
        let mut eng = DenseRopeEngine::load(&ctx, &dir, &opts).unwrap();
        assert!(eng.health().pure_attention, "Dense KV Qwen3 must advertise pure_attention=true");

        fn mk_req<'a>(prompt: &'a [i32], max_tokens: usize) -> GenerateRequest<'a> {
            GenerateRequest {
                prompt_tokens: prompt,
                vision_spans: &[],
                max_tokens,
                max_drafts: 0,
                conf_threshold: 0.0,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 42,
                fwd_opts: ForwardOpts::default(),
            }
        }

        let prompt_base: Vec<i32> = (0..180).map(|i| ((i * 7 + 3) % 62) as i32).collect();

        // 1. Live prefix reuse (Path A, no AKV ops): chunk-aligned reuse (96 -> 115) is bit-exact
        //    against cold prefill_and_logits; non-chunk-aligned reuse (100 -> 115) matches within
        //    BF16 GEMM kernel-dispatch rounding (tc16 vs m8/scalar).
        let r0 = eng
            .generate_stream_with_cache_ops(&mk_req(&prompt_base[..96], 0), None, &mut |_| true)
            .unwrap();
        assert_eq!(r0.prefix_cached_tokens, 0);
        let (logits_aligned, cached_aligned) = eng
            .prefill_with_cache_ops(&prompt_base[..115], &AkvCacheOps::default())
            .unwrap();
        assert_eq!(cached_aligned, 96);
        let logits_cold = eng.prefill_and_logits(&prompt_base[..115]).unwrap();
        let max_diff_aligned = logits_aligned
            .iter()
            .zip(logits_cold.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_aligned == 0.0,
            "chunk-aligned live prefix reuse must be bit-exact vs cold prefill: {max_diff_aligned}"
        );

        let r1 = eng
            .generate_stream_with_cache_ops(&mk_req(&prompt_base[..100], 0), None, &mut |_| true)
            .unwrap();
        assert_eq!(r1.prefix_cached_tokens, 99);
        let (logits_reuse, cached_2) = eng
            .prefill_with_cache_ops(&prompt_base[..115], &AkvCacheOps::default())
            .unwrap();
        assert_eq!(cached_2, 100);
        let max_diff_reuse = logits_reuse
            .iter()
            .zip(logits_cold.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_reuse < 0.05,
            "non-aligned live prefix reuse logits diverged from cold prefill: {max_diff_reuse}"
        );

        // 2. Path B: in-place GPU akv_drop_and_repos_raw on live KV (drops [20, 60) -> 75 surviving reused).
        let ops1 = AkvCacheOps::normalize(&[(20, 60)], true, false).unwrap();
        let r3 = eng
            .generate_stream_with_cache_ops(&mk_req(&prompt_base[..130], 3), Some(&ops1), &mut |_| {
                true
            })
            .unwrap();
        assert_eq!(r3.prompt_tokens, 90);
        assert_eq!(r3.prefix_cached_tokens, 75);
        assert_eq!(r3.generated_tokens.len(), 3);

        // 3. Path A: same latched ops1 on Turn 4 gets 100% prefix hit on all 90 compacted prompt tokens!
        let r4 = eng
            .generate_stream_with_cache_ops(&mk_req(&prompt_base[..142], 0), Some(&ops1), &mut |_| {
                true
            })
            .unwrap();
        assert_eq!(r4.prompt_tokens, 102);
        assert_eq!(r4.prefix_cached_tokens, 90);

        // 4. Path B incremental monotonic delta: adds second drop [115, 130) on top of live [20, 60)!
        let ops2 = AkvCacheOps::normalize(&[(20, 60), (115, 130)], true, false).unwrap();
        let r5 = eng
            .generate_stream_with_cache_ops(&mk_req(&prompt_base[..155], 0), Some(&ops2), &mut |_| {
                true
            })
            .unwrap();
        assert_eq!(r5.prompt_tokens, 100);
        assert_eq!(r5.prefix_cached_tokens, 87);

        // 5. Raw prompt length 180 > max_ctx (160) succeeds because effective length is 125 <= 160!
        let r6 = eng
            .generate_stream_with_cache_ops(&mk_req(&prompt_base[..180], 2), Some(&ops2), &mut |_| {
                true
            })
            .unwrap();
        assert_eq!(r6.prompt_tokens, 125);
        assert_eq!(r6.prefix_cached_tokens, 100);
        assert_eq!(r6.generated_tokens.len(), 2);

        // 6. Verify repos=true vs repos=false produces distinct logits from the same live KV cache.
        let ops_repos = AkvCacheOps::normalize(&[(20, 52)], true, false).unwrap();
        let ops_norepos = AkvCacheOps::normalize(&[(20, 52)], false, false).unwrap();
        let _ = eng.prefill_and_logits(&prompt_base[..96]).unwrap();
        let (logits_repos, cached_r) = eng
            .prefill_with_cache_ops(&prompt_base[..104], &ops_repos)
            .unwrap();
        assert_eq!(cached_r, 64);
        let _ = eng.prefill_and_logits(&prompt_base[..96]).unwrap();
        let (logits_norepos, cached_nr) = eng
            .prefill_with_cache_ops(&prompt_base[..104], &ops_norepos)
            .unwrap();
        assert_eq!(cached_nr, 64);
        assert!(logits_repos.iter().all(|v| v.is_finite()));
        assert!(logits_norepos.iter().all(|v| v.is_finite()));
        let repos_diff = logits_repos
            .iter()
            .zip(logits_norepos.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            repos_diff > 1e-4,
            "repos=true RoPE rotation must visibly change attention logits vs repos=false (diff={repos_diff})"
        );

        // 7. S1 regression: two prompts differing ONLY inside dropped range [8, 72) must NEVER
        //    reuse each other's compacted KV cache or cached logits (neither Path A nor rolling Path B).
        let prompt_a: Vec<i32> = (0..104).map(|i| ((i * 5 + 1) % 62) as i32).collect();
        let mut prompt_b = prompt_a.clone();
        for tok in &mut prompt_b[8..72] {
            *tok = (*tok + 17) % 62;
        }
        let ops_s1 = AkvCacheOps::normalize(&[(8, 72)], true, false).unwrap();
        let _ = eng.prefill_and_logits(&prompt_a).unwrap();
        let (logits_a, cached_a) = eng.prefill_with_cache_ops(&prompt_a, &ops_s1).unwrap();
        assert_eq!(cached_a, 39);
        let (logits_b_after_a, cached_b) = eng.prefill_with_cache_ops(&prompt_b, &ops_s1).unwrap();
        assert_eq!(
            cached_b, 0,
            "different raw dropped history [8,72) must miss live cache instead of reusing prompt A"
        );
        let diff_ab = logits_a
            .iter()
            .zip(logits_b_after_a.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_ab > 1e-3, "prompt B must not return prompt A's warmed logits");
        // Rolling extension [8, 72) + [86, 89) after warming A must also miss for B.
        let ops_s1_roll = AkvCacheOps::normalize(&[(8, 72), (86, 89)], true, false).unwrap();
        let _ = eng.prefill_and_logits(&prompt_a).unwrap();
        let _ = eng.prefill_with_cache_ops(&prompt_a, &ops_s1).unwrap();
        let (_, cached_b_roll) = eng.prefill_with_cache_ops(&prompt_b, &ops_s1_roll).unwrap();
        assert_eq!(cached_b_roll, 0);

        // 8. S4 regression: cold repos=false deleting prefix [0, 170) on 180-tok prompt (> max_ctx=160)
        //    requires zero raw prefix prefill and succeeds cleanly.
        eng.reset_state().unwrap();
        let ops_s4 = AkvCacheOps::normalize(&[(0, 170)], false, false).unwrap();
        let r_s4 = eng
            .generate_stream_with_cache_ops(&mk_req(&prompt_base[..180], 1), Some(&ops_s4), &mut |_| {
                true
            })
            .unwrap();
        assert_eq!(r_s4.prompt_tokens, 10);
        assert_eq!(r_s4.prefix_cached_tokens, 0);

        // 9. S9 regression: trailing drop [80, 95) with earlier drop [8, 24) and repos=false must
        //    preserve raw token 79's key at original RoPE pos 79 (slot 63) across cold, Path A,
        //    and Path B, and match cold 99-token extension bit-for-bit.
        let read_layer0_k_slot = |engine: &DenseRopeEngine, slot: usize| -> Vec<u16> {
            let kv_dim = engine.cfg.kv_dim();
            let k_ptr = match &engine.kv_states[0] {
                LayerKvState::Dense { k_cache, .. } => k_cache.at(slot * kv_dim * 2),
                _ => panic!("expected dense KV layer"),
            };
            let mut host = vec![0u16; kv_dim];
            unsafe {
                engine
                    .stream
                    .dtoh_async(host.as_mut_ptr() as *mut u8, k_ptr, kv_dim * 2)
                    .unwrap();
            }
            engine.stream.synchronize().unwrap();
            host
        };

        let ops_s9 = AkvCacheOps::normalize(&[(8, 24), (80, 95)], false, false).unwrap();
        let ops_s9_prefix = AkvCacheOps::normalize(&[(8, 24)], false, false).unwrap();

        // Reference raw key at pos 79 and reference cold 99-token logits.
        let logits_raw80 = eng.prefill_and_logits(&prompt_base[..80]).unwrap();
        let ref_k79 = read_layer0_k_slot(&eng, 79);
        eng.reset_state().unwrap();
        let (logits_cold99, cached_cold99) = eng
            .prefill_with_cache_ops(&prompt_base[..99], &ops_s9)
            .unwrap();
        assert_eq!(cached_cold99, 0);
        assert_eq!(read_layer0_k_slot(&eng, 63), ref_k79);

        // 9a. Cold 95-token trailing drop: preserves exact key at slot 63 and raw80 terminal logits,
        //     then warm extension to 99 matches cold99 bit-for-bit.
        eng.reset_state().unwrap();
        let (logits_cold95, cached_cold95) = eng
            .prefill_with_cache_ops(&prompt_base[..95], &ops_s9)
            .unwrap();
        assert_eq!(cached_cold95, 0);
        assert_eq!(logits_cold95, logits_raw80);
        assert_eq!(read_layer0_k_slot(&eng, 63), ref_k79);
        // Exact repeat hits Path A cached terminal logits with 0 writes.
        let (logits_repeat95, cached_repeat95) = eng
            .prefill_with_cache_ops(&prompt_base[..95], &ops_s9)
            .unwrap();
        assert_eq!(cached_repeat95, 64);
        assert_eq!(logits_repeat95, logits_raw80);
        assert_eq!(read_layer0_k_slot(&eng, 63), ref_k79);
        // Extending 95 -> 99 via Path A matches cold99 bit-for-bit.
        let (logits_ext99_a, cached_ext99_a) = eng
            .prefill_with_cache_ops(&prompt_base[..99], &ops_s9)
            .unwrap();
        assert_eq!(cached_ext99_a, 64);
        assert_eq!(logits_ext99_a, logits_cold99);
        assert_eq!(read_layer0_k_slot(&eng, 63), ref_k79);

        // 9b. Path A lacking valid terminal logits (shrinking 99 -> 95) falls back to cold without
        //     rewriting slot 63 at RoPE pos 63, and subsequent 95 -> 99 extension is bit-exact.
        let (logits_shrink95, cached_shrink95) = eng
            .prefill_with_cache_ops(&prompt_base[..95], &ops_s9)
            .unwrap();
        assert_eq!(cached_shrink95, 0);
        assert_eq!(logits_shrink95, logits_raw80);
        assert_eq!(read_layer0_k_slot(&eng, 63), ref_k79);
        let (logits_ext99_shrink, cached_ext99_shrink) = eng
            .prefill_with_cache_ops(&prompt_base[..99], &ops_s9)
            .unwrap();
        assert_eq!(cached_ext99_shrink, 64);
        assert_eq!(logits_ext99_shrink, logits_cold99);

        // 9c. Path B from raw 95-token live cache (and from [(8, 24)] 95-token cache) with trailing
        //     drop on 95 tokens falls back cleanly to cold; slot 63 key and 99-tok extension match.
        let _ = eng.prefill_and_logits(&prompt_base[..95]).unwrap();
        let (logits_b95, cached_b95) = eng
            .prefill_with_cache_ops(&prompt_base[..95], &ops_s9)
            .unwrap();
        assert_eq!(cached_b95, 0);
        assert_eq!(logits_b95, logits_raw80);
        assert_eq!(read_layer0_k_slot(&eng, 63), ref_k79);

        let _ = eng.prefill_and_logits(&prompt_base[..80]).unwrap();
        let _ = eng
            .prefill_with_cache_ops(&prompt_base[..95], &ops_s9_prefix)
            .unwrap();
        let (logits_b95_roll, cached_b95_roll) = eng
            .prefill_with_cache_ops(&prompt_base[..95], &ops_s9)
            .unwrap();
        assert_eq!(cached_b95_roll, 0);
        assert_eq!(logits_b95_roll, logits_raw80);
        assert_eq!(read_layer0_k_slot(&eng, 63), ref_k79);
        let (logits_ext99_b, cached_ext99_b) = eng
            .prefill_with_cache_ops(&prompt_base[..99], &ops_s9)
            .unwrap();
        assert_eq!(cached_ext99_b, 64);
        assert_eq!(logits_ext99_b, logits_cold99);

        // 9d. Path B with post-drop tail (raw 95 -> 99 with ops_s9) compacts in-place (`cached == 64`),
        //     keeps slot 63 at original RoPE pos 79, and matches cold99 bit-for-bit.
        let _ = eng.prefill_and_logits(&prompt_base[..95]).unwrap();
        let (logits_b99, cached_b99) = eng
            .prefill_with_cache_ops(&prompt_base[..99], &ops_s9)
            .unwrap();
        assert_eq!(cached_b99, 64);
        assert_eq!(read_layer0_k_slot(&eng, 63), ref_k79);
        assert_eq!(logits_b99, logits_cold99);

        // 9e. Cold single-drop [(8, 24)] on 95 tokens (which encoded token 79 at pos 63) followed
        //     by simultaneously adding [(80, 95)] and extending to 99 tokens with repos=false must
        //     fall back to cold and match cold99 key, logits, and generated token bit-for-bit.
        eng.reset_state().unwrap();
        let r_cold99_gen = eng
            .generate_stream_with_cache_ops(&mk_req(&prompt_base[..99], 1), Some(&ops_s9), &mut |_| {
                true
            })
            .unwrap();
        eng.reset_state().unwrap();
        let _ = eng
            .generate_stream_with_cache_ops(
                &mk_req(&prompt_base[..95], 0),
                Some(&ops_s9_prefix),
                &mut |_| true,
            )
            .unwrap();
        let (logits_s9e, cached_s9e) = eng
            .prefill_with_cache_ops(&prompt_base[..99], &ops_s9)
            .unwrap();
        assert_eq!(cached_s9e, 0);
        assert_eq!(read_layer0_k_slot(&eng, 63), ref_k79);
        assert_eq!(logits_s9e, logits_cold99);
        eng.reset_state().unwrap();
        let _ = eng
            .generate_stream_with_cache_ops(
                &mk_req(&prompt_base[..95], 0),
                Some(&ops_s9_prefix),
                &mut |_| true,
            )
            .unwrap();
        let r_s9e_gen = eng
            .generate_stream_with_cache_ops(&mk_req(&prompt_base[..99], 1), Some(&ops_s9), &mut |_| {
                true
            })
            .unwrap();
        assert_eq!(r_s9e_gen.prefix_cached_tokens, 0);
        assert_eq!(r_s9e_gen.generated_tokens, r_cold99_gen.generated_tokens);

        // 9f. Extending an existing drop range [(8, 24)] -> [(8, 30)] with repos=false also falls
        //     back cleanly and matches cold bit-for-bit.
        let ops_s9_ext = AkvCacheOps::normalize(&[(8, 30)], false, false).unwrap();
        eng.reset_state().unwrap();
        let (logits_cold_ext, _) = eng
            .prefill_with_cache_ops(&prompt_base[..99], &ops_s9_ext)
            .unwrap();
        eng.reset_state().unwrap();
        let _ = eng
            .prefill_with_cache_ops(&prompt_base[..95], &ops_s9_prefix)
            .unwrap();
        let (logits_warm_ext, cached_warm_ext) = eng
            .prefill_with_cache_ops(&prompt_base[..99], &ops_s9_ext)
            .unwrap();
        assert_eq!(cached_warm_ext, 0);
        assert_eq!(logits_warm_ext, logits_cold_ext);

        let _ = fs::remove_dir_all(&dir);
    }

    fn write_synthetic_ark_gdn_adapter(
        dir: &Path,
        keep_reader_layers: &[usize],
        use_integral_state: bool,
        rope_linear_factor: f32,
        attn_scale: Option<f32>,
    ) {
        fs::create_dir_all(dir).unwrap();
        let readers_json: String = keep_reader_layers
            .iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let attn_scale_json = match attn_scale {
            Some(s) => format!(r#""attn_scale": {s},"#),
            None => String::new(),
        };
        let cfg = format!(
            r#"{{
                "adapter_type": "block_exit_ark_gdn",
                "m3tis_adapter_version": 2,
                "vocab_size": 64,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_heads": 2,
                "num_kv_heads": 2,
                "head_dim": 128,
                "qk_norm": true,
                "sink_tokens": 4,
                "local_window": 32,
                "block_span": 8,
                "kv_block_size": 16,
                "router_sem_mode": "zscore",
                "router_sem_scale": 0.6,
                "router_hnov_scale": 0.5,
                "gdn_q_lora_rank": 16,
                "gdn_k_lora_rank": 16,
                "gdn_v_lora_rank": 8,
                {attn_scale_json}
                "rope_linear_factor": {rope_linear_factor},
                "keep_reader_layers": [{readers_json}],
                "use_integral_state": {use_integral_state}
            }}"#
        );
        fs::write(dir.join("adapter_config.json"), cfg).unwrap();

        struct StBuilder {
            headers: Vec<String>,
            data: Vec<u8>,
            rng: u64,
        }
        impl StBuilder {
            fn next_f32(&mut self, scale: f32, bias: f32) -> f32 {
                self.rng = self
                    .rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((self.rng >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                u * scale + bias
            }
            fn add_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
                let n: usize = shape.iter().product();
                let start = self.data.len();
                for _ in 0..n {
                    let v = f32_to_bf16(self.next_f32(scale, bias));
                    self.data.extend_from_slice(&v.to_le_bytes());
                }
                let end = self.data.len();
                let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
                self.headers.push(format!(
                    "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                    shape_s.join(",")
                ));
            }
            fn add_f32(&mut self, name: String, shape: Vec<usize>, vals: Vec<f32>) {
                let start = self.data.len();
                for v in vals {
                    self.data.extend_from_slice(&v.to_le_bytes());
                }
                let end = self.data.len();
                let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
                self.headers.push(format!(
                    "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                    shape_s.join(",")
                ));
            }
        }
        let mut st = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
            rng: 0xfeed_face_cafe_beefu64,
        };

        for l in 0..2 {
            if keep_reader_layers.contains(&l) {
                continue;
            }
            let p = format!("layers.{l}.mixer");
            st.add_bf16(format!("{p}.q_rec_lora_a.weight"), vec![16, 256], 0.05, 0.0);
            st.add_bf16(format!("{p}.q_rec_lora_b.weight"), vec![256, 16], 0.05, 0.0);
            st.add_bf16(format!("{p}.k_rec_lora_a.weight"), vec![16, 256], 0.05, 0.0);
            st.add_bf16(format!("{p}.k_rec_lora_b.weight"), vec![256, 16], 0.05, 0.0);
            st.add_bf16(format!("{p}.v_rec_lora_a.weight"), vec![8, 256], 0.05, 0.0);
            st.add_bf16(format!("{p}.v_rec_lora_b.weight"), vec![256, 8], 0.05, 0.0);
            st.add_bf16(format!("{p}.q_norm_rec.weight"), vec![128], 0.02, 1.0);
            st.add_bf16(format!("{p}.k_norm_rec.weight"), vec![128], 0.02, 1.0);
            st.add_bf16(format!("{p}.a_proj.weight"), vec![2, 256], 0.05, 0.0);
            st.add_f32(format!("{p}.A_log"), vec![2], vec![0.5, 0.5]);
            st.add_f32(format!("{p}.dt_bias"), vec![2], vec![-2.0, -2.0]);
            st.add_bf16(format!("{p}.b_proj.weight"), vec![2, 256], 0.05, 0.0);
            st.add_f32(format!("{p}.b_proj.bias"), vec![2], vec![0.0, 0.0]);
            st.add_f32(format!("{p}.gdn_scale"), vec![1, 2, 1, 128], vec![1.0; 256]);
            st.add_bf16(format!("{p}.router_proj.weight"), vec![2, 256], 0.05, 0.0);
            st.add_f32(format!("{p}.router_proj.bias"), vec![2], vec![0.0, 0.0]);
            st.add_f32(format!("{p}.router_stat_weights"), vec![2, 3], vec![1.0, 0.5, 0.3, 1.0, 0.5, 0.3]);
            st.add_f32(format!("{p}.router_threshold"), vec![2], vec![0.5, 0.5]);
            st.add_bf16(format!("{p}.mass_proj.weight"), vec![2, 256], 0.05, 0.0);
            st.add_f32(format!("{p}.mass_proj.bias"), vec![2], vec![-0.5, -0.5]);
            st.add_f32(format!("{p}.raw_mass_scale"), vec![2], vec![0.54, 0.54]);
            if use_integral_state {
                st.add_f32(format!("{p}.integral_lambda_logit"), vec![2], vec![-6.93, -6.93]);
                st.add_bf16(format!("{p}.integral_gate_proj.weight"), vec![2, 256], 0.01, 0.0);
                st.add_f32(format!("{p}.integral_gate_proj.bias"), vec![2], vec![-4.0, -4.0]);
                st.add_f32(format!("{p}.integral_scale"), vec![1, 2, 1, 128], vec![1.0; 256]);
            }
        }

        let header_json = format!("{{{}}}", st.headers.join(","));
        let mut f = fs::File::create(dir.join("ark_gdn_adapter.safetensors")).unwrap();
        f.write_all(&(header_json.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header_json.as_bytes()).unwrap();
        f.write_all(&st.data).unwrap();
    }

    #[test]
    fn gpu_dense_rope_ark_gdn_keep_reader_layers() {
        let base = std::env::temp_dir().join(format!(
            "m3tis_dense_rope_reader_{}_{}",
            std::process::id(),
            SYNTH_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let ckpt_dir = base.join("ckpt");
        let ad_reader_dir = base.join("adapter_reader");
        let ad_int_dir = base.join("adapter_integral");
        let _ = fs::remove_dir_all(&base);
        write_synthetic_qwen3_ckpt(&ckpt_dir);
        write_synthetic_ark_gdn_adapter(&ad_reader_dir, &[1], false, 1.0, None);
        write_synthetic_ark_gdn_adapter(&ad_int_dir, &[1], true, 1.0, None);

        let ctx = CudaContext::new(0).expect("CUDA GPU required");

        // 1. Integral state adapter is cleanly rejected at load time by CUDA runtime limits.
        let mut bad_opts = LoadOptions::default();
        bad_opts.max_ctx = 128;
        bad_opts.max_chunk_rows = 32;
        bad_opts.pack_dense_q4 = false;
        bad_opts.pack_head_q4 = false;
        bad_opts.ark_gdn_dir = Some(ad_int_dir.clone());
        let err = match DenseRopeEngine::load(&ctx, &ckpt_dir, &bad_opts) {
            Ok(_) => panic!("use_integral_state=true must be rejected by M3TiS CUDA runtime"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("use_integral_state"), "{err}");

        // 2. Mixed Ark-GDN (layer 0) + kept full-softmax Reader (layer 1) loads and runs cleanly.
        let mut opts = LoadOptions::default();
        opts.max_ctx = 128;
        opts.max_chunk_rows = 32;
        opts.pack_dense_q4 = false;
        opts.pack_head_q4 = false;
        opts.ark_gdn_dir = Some(ad_reader_dir.clone());
        let mut eng = DenseRopeEngine::load(&ctx, &ckpt_dir, &opts).unwrap();
        assert!(eng.is_ark_gdn());
        assert!(!eng.health().pure_attention);
        assert!(eng.layers[0].ark_gdn.is_some());
        assert!(eng.layers[1].ark_gdn.is_none());
        assert!(matches!(eng.kv_states[0], LayerKvState::ArkGdn(_)));
        assert!(matches!(eng.kv_states[1], LayerKvState::Dense { .. }));

        // Prompt > S + W (4 + 32 = 36) so layer 0 exercises block eviction, GDN writes, and paging
        // while layer 1 runs exact dense full-softmax attention.
        let prompt: Vec<i32> = (0..64).map(|i| ((i * 5 + 1) % 62) as i32).collect();
        let logits1 = eng.prefill_and_logits(&prompt).unwrap();
        assert!(logits1.iter().all(|v| v.is_finite()));
        let mut gen1 = Vec::new();
        let mut tok = logits1
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        eng.prepare_decode_headroom(8).unwrap();
        for _ in 0..6 {
            tok = eng.decode_step_greedy(tok).unwrap();
            gen1.push(tok);
        }
        let stats = eng.runtime_stats().unwrap();
        assert!(stats.is_ark_gdn);
        assert_eq!(stats.seq_len, 70);
        // Only 1 adapted layer (layer 0) contributes evicted_head_tokens: 1 * nh_kv(2) * (70 - 36) = 68.
        assert_eq!(stats.evicted_head_tokens, 68);
        assert!(stats.gdn_state_mib > 0.0);
        assert!((0.0..=1.0).contains(&stats.global_retained_fraction));

        // Reset + replay produces exact identical logits and tokens (including CUDA graph decode path).
        let logits2 = eng.prefill_and_logits(&prompt).unwrap();
        assert_eq!(logits1, logits2);
        let mut gen2 = Vec::new();
        let mut tok2 = logits2
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        for _ in 0..6 {
            tok2 = eng.decode_step_greedy(tok2).unwrap();
            gen2.push(tok2);
        }
        assert_eq!(gen1, gen2);

        // 3. Within the pre-eviction window (len 32 <= S + W = 36), mixed Ark-GDN+Reader matches
        //    the pure-dense unadapted engine on the exact same checkpoint!
        let short_prompt = &prompt[..32];
        let logits_mixed_short = eng.prefill_and_logits(short_prompt).unwrap();
        let mut dense_opts = LoadOptions::default();
        dense_opts.max_ctx = 128;
        dense_opts.max_chunk_rows = 32;
        dense_opts.pack_dense_q4 = false;
        dense_opts.pack_head_q4 = false;
        let mut dense_eng = DenseRopeEngine::load(&ctx, &ckpt_dir, &dense_opts).unwrap();
        let logits_dense_short = dense_eng.prefill_and_logits(short_prompt).unwrap();
        let max_diff = logits_mixed_short
            .iter()
            .zip(logits_dense_short.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 0.05,
            "mixed Ark-GDN+Reader pre-eviction logits diverged from dense baseline: {max_diff}"
        );

        // And past S+W, WindowOnly differs from Learned (confirming Layer 0 GDN/global routing is active).
        eng.force_mode = ArkGdnForceMode::WindowOnly;
        eng.decode_graph_greedy = None;
        eng.decode_graph_logits = None;
        let logits_win = eng.prefill_and_logits(&prompt).unwrap();
        let win_diff = logits1
            .iter()
            .zip(logits_win.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            win_diff > 1e-4,
            "expected Learned vs WindowOnly logits to differ past S+W (diff={win_diff})"
        );

        // 4. Regression for S1: kept Readers honor adapter rope_linear_factor and attn_scale identically
        //    to all-adapted Ark-GDN layers on BOTH prefill and CUDA-graph decode before eviction!
        for (tag, rlf, asc) in [("rope2", 2.0f32, None), ("scale018", 1.0f32, Some(0.18f32))] {
            let ad_all = base.join(format!("adapter_all_{tag}"));
            let ad_mix = base.join(format!("adapter_mix_{tag}"));
            write_synthetic_ark_gdn_adapter(&ad_all, &[], false, rlf, asc);
            write_synthetic_ark_gdn_adapter(&ad_mix, &[1], false, rlf, asc);

            let mut o_all = LoadOptions::default();
            o_all.max_ctx = 128;
            o_all.max_chunk_rows = 32;
            o_all.pack_dense_q4 = false;
            o_all.pack_head_q4 = false;
            o_all.ark_gdn_dir = Some(ad_all);
            let mut e_all = DenseRopeEngine::load(&ctx, &ckpt_dir, &o_all).unwrap();

            let mut o_mix = o_all.clone();
            o_mix.ark_gdn_dir = Some(ad_mix);
            let mut e_mix = DenseRopeEngine::load(&ctx, &ckpt_dir, &o_mix).unwrap();

            // Pre-eviction prefix (len 24 < S+W = 36) + 3 CUDA-graph decode steps (pos 24..27 < 36)
            let pf_all = e_all.prefill_and_logits(&prompt[..24]).unwrap();
            let pf_mix = e_mix.prefill_and_logits(&prompt[..24]).unwrap();
            let pf_diff = pf_all
                .iter()
                .zip(pf_mix.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                pf_diff < 1e-4,
                "S1 prefill mismatch for {tag} (rope_linear_factor={rlf}, attn_scale={asc:?}): {pf_diff}"
            );

            e_all.prepare_decode_headroom(4).unwrap();
            e_mix.prepare_decode_headroom(4).unwrap();
            for &next_tok in &prompt[24..27] {
                let d_all = e_all.decode_step_logits(next_tok).unwrap();
                let d_mix = e_mix.decode_step_logits(next_tok).unwrap();
                let d_diff = d_all
                    .iter()
                    .zip(d_mix.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    d_diff < 1e-4,
                    "S1 graph-decode mismatch for {tag} (rope_linear_factor={rlf}, attn_scale={asc:?}): {d_diff}"
                );
            }
        }

        let _ = fs::remove_dir_all(&base);
    }
}
