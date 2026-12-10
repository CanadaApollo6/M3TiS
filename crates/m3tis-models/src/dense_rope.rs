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

use crate::engine::{
    ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions, ModelArch,
};
use crate::glm53::{GenerateResult, LoadSummary, SpecDecodeStats};
use m3tis_cache::PoolStats;
use m3tis_cuda::ark_gdn::{
    ArkGdnForceMode, ArkGdnLayerState, ArkGdnLayerWeights, ArkGdnOps, ArkGdnParams, ArkGdnScratch,
    ARK_GDN_DECODE_SPLITS,
};
use m3tis_cuda::linear::{LinearKernels, Q4Weight};
use m3tis_cuda::{CuDevicePtr, CudaContext, CudaGraphExec, DeviceBuf, Stream};
use m3tis_format::ark_gdn::ArkGdnAdapter;
use m3tis_format::exl3_ref::f32_to_bf16;
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::fs;
use std::path::Path;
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
    ctx: Arc<CudaContext>,
    stream: Stream,
    linear: LinearKernels,
    ops: ArkGdnOps,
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
        let t0 = Instant::now();
        ctx.bind_current()?;
        let stream = ctx.stream()?;
        let linear = LinearKernels::load(ctx)?;
        let ops = ArkGdnOps::load(ctx)?;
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
                if ad.config.sink_tokens + ad.config.local_window > 256 {
                    return Err(format!(
                        "ark_gdn sink_tokens ({}) + local_window ({}) exceeds kernel shared-memory limit of 256",
                        ad.config.sink_tokens, ad.config.local_window
                    )
                    .into());
                }
                if ad.config.local_window <= ad.config.block_span {
                    return Err(format!(
                        "ark_gdn local_window ({}) must be > block_span ({})",
                        ad.config.local_window, ad.config.block_span
                    )
                    .into());
                }
                if ad.config.gdn_q_lora_rank > 256
                    || ad.config.gdn_k_lora_rank > 256
                    || ad.config.gdn_v_lora_rank > 256
                {
                    return Err(format!(
                        "ark_gdn LoRA ranks ({}/{}/{}) exceed kernel shared-memory limit of 256",
                        ad.config.gdn_q_lora_rank,
                        ad.config.gdn_k_lora_rank,
                        ad.config.gdn_v_lora_rank
                    )
                    .into());
                }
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
            }
        });

        let embed_host_bf16 = read_bf16_vec(&index, "model.embed_tokens.weight")?;
        if embed_host_bf16.len() != cfg.vocab_size * cfg.hidden_size {
            return Err(format!(
                "embed_tokens size mismatch: got {}, expected {} * {}",
                embed_host_bf16.len(),
                cfg.vocab_size,
                cfg.hidden_size
            )
            .into());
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
        let lm_head = LinearWeight::from_bf16_host(
            ctx,
            &stream,
            &linear,
            lm_head_slice,
            cfg.vocab_size,
            cfg.hidden_size,
            opts.pack_head_q4,
        )?;
        let final_norm = upload_bf16_tensor(ctx, &stream, &index, "model.norm.weight")?;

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
                Some(ad) => {
                    let lt = ad.read_layer(l)?;
                    Some(ArkGdnLayerWeights::upload(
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
                    )?)
                }
                None => None,
            };

            let layer = DenseRopeLayer {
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
            backbone_bytes += layer.backbone_vram_bytes();
            adapter_bytes += layer.adapter_vram_bytes();
            layers.push(layer);

            let kv = match ark_params.as_ref() {
                Some(ap) => {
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
                None => {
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
        let mode_tag = match &adapter_label {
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
            ctx: Arc::clone(ctx),
            stream,
            linear,
            ops,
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

    pub fn reset_state(&mut self) -> Result<(), Box<dyn Error>> {
        self.pos = 0;
        self.ark_pool_safe_steps = 0;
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

    fn run_layers_prefill_chunk(&self, rows: usize, pos0: usize) -> Result<(), Box<dyn Error>> {
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let qkv_stride = q_dim + 2 * kv_dim;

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
                        1.0,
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
                        self.cfg.attn_scale(),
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
                        1.0,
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
                        self.cfg.attn_scale(),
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

    /// Prefill `tokens` from `pos = 0` (resetting state first) and return FP32 logits for the last token.
    pub fn prefill_and_logits(&mut self, tokens: &[i32]) -> Result<Vec<f32>, Box<dyn Error>> {
        if tokens.is_empty() {
            return Err("empty prompt tokens".into());
        }
        if tokens.len() > self.max_ctx {
            return Err(format!("prompt length {} exceeds max_ctx {}", tokens.len(), self.max_ctx).into());
        }
        self.reset_state()?;
        let mut cursor = 0usize;
        while cursor < tokens.len() {
            let chunk = (tokens.len() - cursor).min(self.max_chunk);
            self.ensure_ark_pool_headroom(chunk)?;
            self.upload_embeddings(&tokens[cursor..cursor + chunk])?;
            self.run_layers_prefill_chunk(chunk, cursor)?;
            cursor += chunk;
            self.pos = cursor;
        }
        self.ark_pool_safe_steps = 0;
        // Final RMSNorm + lm_head on the last row of the last chunk
        let last_chunk = ((tokens.len() - 1) % self.max_chunk) + 1;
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
        Ok(logits)
    }

    /// Single-token autoregressive decode step via captured CUDA Driver Graph (returns greedy token ID).
    pub fn decode_step_greedy(&mut self, token: i32) -> Result<i32, Box<dyn Error>> {
        if self.pos >= self.max_ctx {
            return Err(format!("context limit {} reached", self.max_ctx).into());
        }
        if self.is_ark_gdn() && self.ark_pool_safe_steps == 0 {
            self.ensure_ark_pool_headroom(64)?;
        }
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
        self.pos += 1;
        self.ark_pool_safe_steps = self.ark_pool_safe_steps.saturating_sub(1);
        Ok(next_tok)
    }

    /// Single-token autoregressive decode step via captured CUDA Driver Graph (returns FP32 logits).
    pub fn decode_step_logits(&mut self, token: i32) -> Result<Vec<f32>, Box<dyn Error>> {
        if self.pos >= self.max_ctx {
            return Err(format!("context limit {} reached", self.max_ctx).into());
        }
        if self.is_ark_gdn() && self.ark_pool_safe_steps == 0 {
            self.ensure_ark_pool_headroom(64)?;
        }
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
        self.pos += 1;
        self.ark_pool_safe_steps = self.ark_pool_safe_steps.saturating_sub(1);
        Ok(logits)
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
        let evicted_head_tokens = match self.ark_params {
            Some(ap) => {
                self.cfg.num_layers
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
            drafter: false,
            vision: false,
            max_ctx: self.max_ctx,
            vram_slots: 0,
            ram_slots: 0,
            vram_am_pinned: 0,
            ram_am_pinned: 0,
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
        if !req.vision_spans.is_empty() {
            return Err("DenseRopeEngine does not have a vision encoder".into());
        }
        let prompt = req.prompt_tokens;
        if prompt.is_empty() {
            return Err("empty prompt_tokens".into());
        }
        if prompt.len() > self.max_ctx {
            return Err(format!("prompt length {} exceeds max_ctx {}", prompt.len(), self.max_ctx).into());
        }

        let t_pf = Instant::now();
        let first_logits = self.prefill_and_logits(prompt)?;
        let prefill_secs = t_pf.elapsed().as_secs_f64();

        if req.max_tokens == 0 {
            return Ok(GenerateResult {
                prompt_tokens: prompt.len(),
                prefix_cached_tokens: 0,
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
                prompt_tokens: prompt.len(),
                prefix_cached_tokens: 0,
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
                prompt_tokens: prompt.len(),
                prefix_cached_tokens: 0,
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
            prompt_tokens: prompt.len(),
            prefix_cached_tokens: 0,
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
