//! Clean-room M3TiS Qwen3.5-MoE (`Ornith-1.5-35B-A3B`, `122B`, `397B`) engine on `sm_86`.
//!
//! Dynamically parameterized from `config.json` (`text_config`) — zero hardcoded model dimensions:
//! - Hybrid 3:1 GatedDeltaNet (`linear_attention`) + Gated GQA (`full_attention`, partial RoPE)
//! - EXL3 `mul1` (or `mcg`) routed MoE experts via `TieredExpertPool` + `Exl3ScaleBank`
//!   - 100% VRAM-resident fast path (zero CPU-GPU router syncs!) when all experts fit in VRAM (`35B`)
//!   - 2-tier/3-tier streaming decode + Expert-Major flat-tile prefill for larger models (`122B`, `397B`)
//! - On-GPU chunked EXL3->BF16->Q4 (`gs=64`) weight reconstruction for dense/attention/shared/`lm_head`
//! - Host-RAM `embed_tokens` supporting BF16, F16, grouped INT4 (`vllm-quantpack`), and INT8
//! - Exact multi-slot in-RAM prefix cache (system boundary + prompt + turn continuation)
//! - Zero-copy speculative verification hooks (`forward_verify` + `commit_verify`) for DFlash v1 / DFlash2

use crate::dflash_gen::DFlashGenDrafter;
use crate::engine::{ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, ModelArch, LoadOptions};
use crate::glm53::{ForwardOpts, GenerateResult, LoadSummary, SpecDecodeStats};
use m3tis_cache::scales::{Exl3ScaleBank, PF_SCALE_SLOTS};
use m3tis_cache::{PoolStats, TieredExpertPool};
use m3tis_cuda::exl3::{Codebook, Exl3ExpertsView, Exl3MoeKernels, Exl3MoeScratch, Exl3PrefillScratch, InputDType};
use m3tis_cuda::linear::{LinearKernels, Q4Weight};
use m3tis_cuda::qwen35_ops::Qwen35Ops;
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, PinnedHostBuf, RouterRemapKernels, Stream};
use m3tis_format::exl3_ref::{f16_to_f32, f32_to_bf16};
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::safetensors::SafetensorsIndex;
use m3tis_format::PackCatalog;
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone)]
pub struct Qwen35MoeConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub rope_theta: f32,
    pub rotary_dim: usize,
    pub layer_types: Vec<LayerKind>,
    pub stop_token_ids: Vec<i32>,
    pub prefix: String,
    pub codebook: Codebook,
}

impl Qwen35MoeConfig {
    pub fn from_checkpoint(ckpt_dir: &Path, st: &SafetensorsIndex) -> Result<Self, Box<dyn Error>> {
        let cfg_raw = fs::read(ckpt_dir.join("config.json"))?;
        let root = parse_json(&cfg_raw)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_u = |k: &str, def: usize| -> usize {
            tc.get_i64(k)
                .or_else(|| root.get_i64(k))
                .map(|v| v as usize)
                .unwrap_or(def)
        };
        let get_f = |k: &str, def: f32| -> f32 {
            tc.get_f64(k)
                .or_else(|| root.get_f64(k))
                .map(|v| v as f32)
                .unwrap_or(def)
        };

        let num_hidden_layers = get_u("num_hidden_layers", 40);
        let hidden_size = get_u("hidden_size", 2048);
        let num_experts = get_u("num_experts", 256);
        let num_experts_per_tok = get_u("num_experts_per_tok", 8);
        let moe_intermediate_size = get_u("moe_intermediate_size", 512);
        let shared_expert_intermediate_size =
            get_u("shared_expert_intermediate_size", moe_intermediate_size);
        let num_attention_heads = get_u("num_attention_heads", 16);
        let num_key_value_heads = get_u("num_key_value_heads", 2);
        let head_dim = get_u("head_dim", 256);
        let linear_num_key_heads = get_u("linear_num_key_heads", 16);
        let linear_num_value_heads = get_u("linear_num_value_heads", 32);
        let linear_key_head_dim = get_u("linear_key_head_dim", 128);
        let linear_value_head_dim = get_u("linear_value_head_dim", 128);
        let linear_conv_kernel_dim = get_u("linear_conv_kernel_dim", 4);
        let rms_norm_eps = get_f("rms_norm_eps", 1e-6);
        let vocab_size = get_u("vocab_size", 248_320);

        let rope_params = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = rope_params
            .and_then(|rp| rp.get_f64("rope_theta"))
            .map(|v| v as f32)
            .unwrap_or_else(|| get_f("rope_theta", 10_000_000.0));
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get_f64("partial_rotary_factor"))
            .map(|v| v as f32)
            .unwrap_or_else(|| get_f("partial_rotary_factor", 0.25));
        let rotary_dim = ((head_dim as f32) * partial_rotary_factor).round() as usize;

        let full_attn_interval = get_u("full_attention_interval", 4);
        let layer_types: Vec<LayerKind> = if let Some(arr) = tc.get("layer_types").and_then(JsonVal::as_arr) {
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("full_attention") => LayerKind::FullAttention,
                    _ => LayerKind::LinearAttention,
                })
                .collect()
        } else {
            (0..num_hidden_layers)
                .map(|l| {
                    if (l + 1) % full_attn_interval == 0 {
                        LayerKind::FullAttention
                    } else {
                        LayerKind::LinearAttention
                    }
                })
                .collect()
        };

        // Always include standard Qwen3.5 EOS tokens (<|endoftext|>=248044, <|im_end|>=248046)
        let mut stop_token_ids = vec![248_044i32, 248_046i32];
        for src in [tc.get("eos_token_id"), root.get("eos_token_id")] {
            match src {
                Some(JsonVal::Num(n)) => {
                    let id = *n as i32;
                    if !stop_token_ids.contains(&id) {
                        stop_token_ids.push(id);
                    }
                }
                Some(JsonVal::Arr(arr)) => {
                    for v in arr {
                        if let Some(id) = v.as_i64() {
                            let id = id as i32;
                            if !stop_token_ids.contains(&id) {
                                stop_token_ids.push(id);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let prefix = if st
            .tensors
            .contains_key("model.language_model.layers.0.input_layernorm.weight")
        {
            "model.language_model.".to_string()
        } else {
            "model.".to_string()
        };

        let codebook = if st
            .tensors
            .contains_key(&format!("{prefix}layers.0.mlp.experts.0.gate_proj.mul1"))
        {
            Codebook::Mul1
        } else {
            Codebook::Mcg
        };

        if head_dim != 256 || linear_key_head_dim != 128 || linear_value_head_dim != 128 || linear_conv_kernel_dim != 4
        {
            return Err(format!(
                "unsupported Qwen3.5 geometry: head_dim={head_dim} lk={linear_key_head_dim} lv={linear_value_head_dim} conv={linear_conv_kernel_dim}"
            )
            .into());
        }

        Ok(Self {
            num_hidden_layers,
            hidden_size,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            rms_norm_eps,
            vocab_size,
            rope_theta,
            rotary_dim,
            layer_types,
            stop_token_ids,
            prefix,
            codebook,
        })
    }

    #[inline]
    pub fn linear_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    #[inline]
    pub fn linear_val_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn linear_qkv_dim(&self) -> usize {
        2 * self.linear_key_dim() + self.linear_val_dim()
    }

    #[inline]
    pub fn is_stop(&self, tok: i32) -> bool {
        self.stop_token_ids.contains(&tok)
    }
}

/// Dense projection stored on GPU either in affine Q4 (`gs=64`, 4.5 bpw) or full BF16.
enum DenseWeight {
    Q4(Q4Weight),
    Bf16 { buf: DeviceBuf, n: usize, k: usize },
}

impl DenseWeight {
    fn vram_bytes(&self) -> usize {
        match self {
            DenseWeight::Q4(w) => w.vram_bytes(),
            DenseWeight::Bf16 { buf, .. } => buf.len(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        lin: &LinearKernels,
        stream: &Stream,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> Result<(), Box<dyn Error>> {
        match self {
            DenseWeight::Q4(w) => {
                lin.linear_q4(stream, x_ptr, x_stride, w, out_ptr, out_stride, rows, out_f32)?;
            }
            DenseWeight::Bf16 { buf, n, k } => {
                lin.linear_bf16(stream, x_ptr, x_stride, buf.ptr(), out_ptr, out_stride, rows, *n, *k, out_f32)?;
            }
        }
        Ok(())
    }
}

/// Host-RAM embedding table supporting BF16, grouped INT4 (`vllm-quantpack`), and per-row INT8.
enum EmbedTable {
    Bf16 {
        data: Vec<u16>,
        hidden: usize,
        vocab: usize,
    },
    Int4 {
        qweight: Vec<u8>,
        scales_f32: Vec<f32>,
        hidden: usize,
        vocab: usize,
        groups: usize,
        group_size: usize,
    },
    Int8 {
        qweight: Vec<i8>,
        scales_f32: Vec<f32>,
        hidden: usize,
        vocab: usize,
    },
}

impl EmbedTable {
    fn load(st: &SafetensorsIndex, prefix: &str, vocab: usize, hidden: usize) -> Result<Self, Box<dyn Error>> {
        let w_name = format!("{prefix}embed_tokens.weight");
        if let Ok(loc) = st.get(&w_name) {
            let raw = st.read_vec(&w_name)?;
            let data = bytes_to_bf16_vec(&raw, &loc.dtype)?;
            return Ok(EmbedTable::Bf16 { data, hidden, vocab });
        }

        let qw_name = format!("{prefix}embed_tokens.qweight");
        let sc_name = format!("{prefix}embed_tokens.scales");
        let qw_loc = st.get(&qw_name)?;
        let sc_loc = st.get(&sc_name)?;
        let qw_raw = st.read_vec(&qw_name)?;
        let sc_raw = st.read_vec(&sc_name)?;
        let scales_f32 = bytes_to_f32_vec(&sc_raw, &sc_loc.dtype)?;

        if qw_loc.dtype == "U8" {
            let groups = if sc_loc.shape.len() >= 2 { sc_loc.shape[1] } else { 1 };
            let group_size = hidden / groups.max(1);
            Ok(EmbedTable::Int4 {
                qweight: qw_raw,
                scales_f32,
                hidden,
                vocab,
                groups,
                group_size,
            })
        } else if qw_loc.dtype == "I8" {
            let qweight: Vec<i8> = qw_raw.into_iter().map(|b| b as i8).collect();
            Ok(EmbedTable::Int8 {
                qweight,
                scales_f32,
                hidden,
                vocab,
            })
        } else {
            Err(format!("unsupported embed_tokens.qweight dtype: {}", qw_loc.dtype).into())
        }
    }

    fn gather_f32(&self, tokens: &[i32], dst: &mut [f32]) {
        match self {
            EmbedTable::Bf16 { data, hidden, vocab } => {
                let h = *hidden;
                for (r, &tok) in tokens.iter().enumerate() {
                    let tid = (tok.max(0) as usize).min(vocab - 1);
                    let src = &data[tid * h..(tid + 1) * h];
                    let out = &mut dst[r * h..(r + 1) * h];
                    for i in 0..h {
                        out[i] = f32::from_bits((src[i] as u32) << 16);
                    }
                }
            }
            EmbedTable::Int4 {
                qweight,
                scales_f32,
                hidden,
                vocab,
                groups,
                group_size,
            } => {
                let h = *hidden;
                let half_h = h / 2;
                let gs = *group_size;
                let gcnt = *groups;
                for (r, &tok) in tokens.iter().enumerate() {
                    let tid = (tok.max(0) as usize).min(vocab - 1);
                    let qrow = &qweight[tid * half_h..(tid + 1) * half_h];
                    let srow = &scales_f32[tid * gcnt..(tid + 1) * gcnt];
                    let out = &mut dst[r * h..(r + 1) * h];
                    for g in 0..gcnt {
                        let s = srow[g];
                        let col0 = g * gs;
                        let b0 = col0 / 2;
                        let nb = gs / 2;
                        for j in 0..nb {
                            let byte = qrow[b0 + j];
                            let q0 = ((byte & 0x0F) as i32) - 8;
                            let q1 = ((byte >> 4) as i32) - 8;
                            out[col0 + 2 * j] = (q0 as f32) * s;
                            out[col0 + 2 * j + 1] = (q1 as f32) * s;
                        }
                    }
                }
            }
            EmbedTable::Int8 {
                qweight,
                scales_f32,
                hidden,
                vocab,
            } => {
                let h = *hidden;
                for (r, &tok) in tokens.iter().enumerate() {
                    let tid = (tok.max(0) as usize).min(vocab - 1);
                    let qrow = &qweight[tid * h..(tid + 1) * h];
                    let s = scales_f32[tid];
                    let out = &mut dst[r * h..(r + 1) * h];
                    for i in 0..h {
                        out[i] = (qrow[i] as f32) * s;
                    }
                }
            }
        }
    }

    fn gather_bf16(
        &self,
        tokens: &[i32],
        mask_id: i32,
        mask_override: Option<&[u16]>,
        dst: &mut [u16],
    ) {
        let h = match self {
            EmbedTable::Bf16 { hidden, .. }
            | EmbedTable::Int4 { hidden, .. }
            | EmbedTable::Int8 { hidden, .. } => *hidden,
        };
        let mut tmp = vec![0.0f32; h];
        for (r, &tok) in tokens.iter().enumerate() {
            let out = &mut dst[r * h..(r + 1) * h];
            if tok == mask_id {
                if let Some(ov) = mask_override {
                    out.copy_from_slice(ov);
                    continue;
                }
            }
            match self {
                EmbedTable::Bf16 { data, vocab, .. } => {
                    let tid = (tok.max(0) as usize).min(vocab - 1);
                    out.copy_from_slice(&data[tid * h..(tid + 1) * h]);
                }
                _ => {
                    self.gather_f32(&[tok], &mut tmp);
                    for i in 0..h {
                        out[i] = f32_to_bf16(tmp[i]);
                    }
                }
            }
        }
    }
}

struct LinearAttnWeights {
    lin_idx: usize,
    in_proj_qkv: DenseWeight,
    in_proj_z: DenseWeight,
    in_proj_a: DeviceBuf, // [nh_v, D] BF16
    in_proj_b: DeviceBuf, // [nh_v, D] BF16
    conv1d_w: DeviceBuf,  // [C, 4] BF16
    a_log: DeviceBuf,     // [nh_v] FP32
    dt_bias: DeviceBuf,   // [nh_v] FP32
    norm_w: DeviceBuf,    // [128] BF16
    out_proj: DenseWeight,
}

struct FullAttnWeights {
    full_idx: usize,
    q_proj: DenseWeight,
    k_proj: DenseWeight,
    v_proj: DenseWeight,
    o_proj: DenseWeight,
    q_norm_w: DeviceBuf, // [256] BF16
    k_norm_w: DeviceBuf, // [256] BF16
}

enum LayerAttn {
    Linear(LinearAttnWeights),
    Full(FullAttnWeights),
}

struct Qwen35Layer {
    input_layernorm: DeviceBuf,          // [D] BF16
    post_attention_layernorm: DeviceBuf, // [D] BF16
    attn: LayerAttn,
    gate_w: DeviceBuf,              // [E, D] BF16
    shared_gate_proj: DenseWeight,  // [shared_inter, D]
    shared_up_proj: DenseWeight,    // [shared_inter, D]
    shared_down_proj: DenseWeight,  // [D, shared_inter]
    shared_expert_gate_w: DeviceBuf,// [1, D] BF16
}

/// Reusable on-GPU EXL3 -> BF16 dequant workspace used only during checkpoint load.
struct DequantScratch {
    tmp_f32: DeviceBuf,
    out_bf16: DeviceBuf,
    chunk_n: usize,
}

fn bytes_to_f32_vec(raw: &[u8], dtype: &str) -> Result<Vec<f32>, Box<dyn Error>> {
    match dtype {
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(format!("unsupported float tensor dtype: {other}").into()),
    }
}

fn bytes_to_bf16_vec(raw: &[u8], dtype: &str) -> Result<Vec<u16>, Box<dyn Error>> {
    match dtype {
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect()),
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32_to_bf16(f32::from_le_bytes(c.try_into().unwrap())))
            .collect()),
        other => Err(format!("unsupported bf16-convertible dtype: {other}").into()),
    }
}

fn upload_bf16_tensor(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    name: &str,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let loc = st.get(name)?;
    let raw = st.read_vec(name)?;
    let bf16 = bytes_to_bf16_vec(&raw, &loc.dtype)?;
    let buf = ctx.alloc_device(bf16.len() * 2)?;
    unsafe {
        stream.htod_async(buf.ptr(), bf16.as_ptr() as *const u8, bf16.len() * 2)?;
    }
    stream.synchronize()?;
    Ok(buf)
}

fn upload_f32_tensor(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    name: &str,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let loc = st.get(name)?;
    let raw = st.read_vec(name)?;
    let f32v = bytes_to_f32_vec(&raw, &loc.dtype)?;
    let buf = ctx.alloc_device(f32v.len() * 4)?;
    unsafe {
        stream.htod_async(buf.ptr(), f32v.as_ptr() as *const u8, f32v.len() * 4)?;
    }
    stream.synchronize()?;
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn load_dense_weight(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    exl3: &Exl3MoeKernels,
    linear: &LinearKernels,
    deq: &DequantScratch,
    base_name: &str,
    expect_n: usize,
    expect_k: usize,
    pack_q4: bool,
) -> Result<DenseWeight, Box<dyn Error>> {
    let tr_name = format!("{base_name}.trellis");
    if let Ok(tr_loc) = st.get(&tr_name) {
        let suh_name = format!("{base_name}.suh");
        let svh_name = format!("{base_name}.svh");
        let mul1_name = format!("{base_name}.mul1");
        let cb = if st.tensors.contains_key(&mul1_name) {
            Codebook::Mul1
        } else {
            Codebook::Mcg
        };
        let kt = tr_loc.shape[0];
        let nt = tr_loc.shape[1];
        let k_dim = kt * 16;
        let n_dim = nt * 16;
        if k_dim != expect_k || n_dim != expect_n {
            return Err(format!(
                "EXL3 shape mismatch for {base_name}: got [{n_dim}, {k_dim}] expected [{expect_n}, {expect_k}]"
            )
            .into());
        }
        let k2 = tr_loc.shape[2] / 8; // shape[2] = 16 * bits -> k2 = 2 * bits

        let suh_raw = st.read_vec(&suh_name)?;
        let svh_raw = st.read_vec(&svh_name)?;
        let tr_raw = st.read_vec(&tr_name)?;
        let d_suh = ctx.alloc_device(suh_raw.len())?;
        let d_svh = ctx.alloc_device(svh_raw.len())?;
        let d_tr = ctx.alloc_device(tr_raw.len())?;
        unsafe {
            stream.htod_async(d_suh.ptr(), suh_raw.as_ptr(), suh_raw.len())?;
            stream.htod_async(d_svh.ptr(), svh_raw.as_ptr(), svh_raw.len())?;
            stream.htod_async(d_tr.ptr(), tr_raw.as_ptr(), tr_raw.len())?;
        }

        if pack_q4 {
            let qdata = ctx.alloc_device(n_dim * (k_dim / 8) * 4)?;
            let scales = ctx.alloc_device(n_dim * (k_dim / 64) * 4)?;
            let mut n0 = 0usize;
            while n0 < n_dim {
                let nc = (n_dim - n0).min(deq.chunk_n);
                exl3.dequant_to_bf16_chunk(
                    stream,
                    d_tr.ptr(),
                    d_suh.ptr(),
                    d_svh.ptr(),
                    deq.tmp_f32.ptr(),
                    deq.out_bf16.ptr(),
                    k_dim,
                    n_dim,
                    n0,
                    nc,
                    k2,
                    cb,
                )?;
                linear.pack_bf16_to_q4_into(
                    stream,
                    deq.out_bf16.ptr(),
                    qdata.at(n0 * (k_dim / 8) * 4),
                    scales.at(n0 * (k_dim / 64) * 4),
                    nc,
                    k_dim,
                )?;
                n0 += nc;
            }
            stream.synchronize()?;
            Ok(DenseWeight::Q4(Q4Weight {
                qdata,
                scales,
                n: n_dim,
                k: k_dim,
            }))
        } else {
            let buf = ctx.alloc_device(n_dim * k_dim * 2)?;
            let mut n0 = 0usize;
            while n0 < n_dim {
                let nc = (n_dim - n0).min(deq.chunk_n);
                exl3.dequant_to_bf16_chunk(
                    stream,
                    d_tr.ptr(),
                    d_suh.ptr(),
                    d_svh.ptr(),
                    deq.tmp_f32.ptr(),
                    buf.at(n0 * k_dim * 2),
                    k_dim,
                    n_dim,
                    n0,
                    nc,
                    k2,
                    cb,
                )?;
                n0 += nc;
            }
            stream.synchronize()?;
            Ok(DenseWeight::Bf16 {
                buf,
                n: n_dim,
                k: k_dim,
            })
        }
    } else {
        let w_name = format!("{base_name}.weight");
        let loc = st.get(&w_name)?;
        let n_dim = loc.shape[0];
        let k_dim = loc.shape[1];
        if k_dim != expect_k || n_dim != expect_n {
            return Err(format!(
                "Dense shape mismatch for {w_name}: got [{n_dim}, {k_dim}] expected [{expect_n}, {expect_k}]"
            )
            .into());
        }
        let raw = st.read_vec(&w_name)?;
        let bf16 = bytes_to_bf16_vec(&raw, &loc.dtype)?;
        let d_bf16 = ctx.alloc_device(bf16.len() * 2)?;
        unsafe {
            stream.htod_async(d_bf16.ptr(), bf16.as_ptr() as *const u8, bf16.len() * 2)?;
        }
        if pack_q4 && k_dim % 64 == 0 {
            let q4 = linear.pack_bf16_to_q4(ctx, stream, d_bf16.ptr(), n_dim, k_dim)?;
            stream.synchronize()?;
            Ok(DenseWeight::Q4(q4))
        } else {
            stream.synchronize()?;
            Ok(DenseWeight::Bf16 {
                buf: d_bf16,
                n: n_dim,
                k: k_dim,
            })
        }
    }
}

/// Snapshot of Qwen3.5-MoE recurrent + full-attention KV state at an exact prefix token boundary.
struct PrefixSnapshot {
    tokens: Vec<i32>,
    conv_states: Vec<Vec<u8>>, // [n_lin][3 * C * 2]
    gdn_states: Vec<Vec<u8>>,  // [n_lin][nh_v * 128 * 128 * 4]
    k_caches: Vec<Vec<u8>>,    // [n_full][pos * nh_kv * 256 * 2]
    v_caches: Vec<Vec<u8>>,    // [n_full][pos * nh_kv * 256 * 2]
    drafter_ctx: Vec<u16>,     // tail [saved_rows * D] BF16 fused ctx for instant drafter restore
    drafter_from_pos: usize,
    last_logits: Option<Vec<f32>>,
}

pub struct Qwen35MoeState {
    pub max_ctx: usize,
    pub max_chunk: usize,
    pub pos: usize,
    pub live_tokens: Vec<i32>,
    // Recurrent linear-attention state (per linear layer)
    conv_states: Vec<DeviceBuf>, // [3, C] BF16
    gdn_states: Vec<DeviceBuf>,  // [nh_v, 128, 128] FP32
    // Full-attention BF16 KV cache (per full layer)
    k_caches: Vec<DeviceBuf>, // [max_ctx, nh_kv, 256] BF16
    v_caches: Vec<DeviceBuf>, // [max_ctx, nh_kv, 256] BF16
    // Speculative verify replay buffers (per linear layer, up to VERIFY_MAX = 16 tokens)
    verify_qkv_raw: Vec<DeviceBuf>,  // [16, C] BF16
    verify_qkv_conv: Vec<DeviceBuf>, // [16, C] BF16
    verify_a: Vec<DeviceBuf>,        // [16, nh_v] FP32
    verify_b: Vec<DeviceBuf>,        // [16, nh_v] FP32
    // Activation scratch (sized for `max_chunk` rows)
    h_embed: PinnedHostBuf, // [max_chunk, D] f32
    x_f32: DeviceBuf,       // [max_chunk, D] f32
    normed: DeviceBuf,      // [max_chunk, D] bf16
    sub_out_f32: DeviceBuf, // [max_chunk, D] f32
    // Linear attention scratch
    qkv_raw: DeviceBuf,     // [max_chunk, C] bf16
    qkv_conv: DeviceBuf,    // [max_chunk, C] bf16
    z_bf16: DeviceBuf,      // [max_chunk, val_dim] bf16
    a_f32: DeviceBuf,       // [max_chunk, nh_v] f32
    b_f32: DeviceBuf,       // [max_chunk, nh_v] f32
    gdn_out_f32: DeviceBuf, // [max_chunk, val_dim] f32
    attn_out_bf16: DeviceBuf, // [max_chunk, max(val_dim, nh_q * 256)] bf16
    // Full attention scratch
    qg_raw: DeviceBuf,   // [max_chunk, nh_q * 512] bf16
    k_raw: DeviceBuf,    // [max_chunk, nh_kv * 256] bf16
    v_raw: DeviceBuf,    // [max_chunk, nh_kv * 256] bf16
    q_rot: DeviceBuf,    // [max_chunk, nh_q * 256] bf16
    part_m: DeviceBuf,   // [max_chunk * nh_q * 8] f32
    part_l: DeviceBuf,   // [max_chunk * nh_q * 8] f32
    part_o: DeviceBuf,   // [max_chunk * nh_q * 8 * 256] f32
    // MoE scratch
    router_logits: DeviceBuf,      // [max_chunk, E] f32
    d_picks: DeviceBuf,            // [max_chunk, top_k] i32
    d_mapped: DeviceBuf,           // [max_chunk, top_k] i32
    d_wts: DeviceBuf,              // [max_chunk, top_k] f32
    h_picks: PinnedHostBuf,        // [max_chunk, top_k] i32
    h_wts: PinnedHostBuf,          // [max_chunk, top_k] f32
    sh_gate: DeviceBuf,            // [max_chunk, shared_inter] bf16
    sh_up: DeviceBuf,              // [max_chunk, shared_inter] bf16
    sh_act: DeviceBuf,             // [max_chunk, shared_inter] bf16
    sh_out_f32: DeviceBuf,         // [max_chunk, D] f32
    sh_gate_logit: DeviceBuf,      // [max_chunk] f32
    routed_out_f32: DeviceBuf,     // [max_chunk, D] f32
    exl3_sc: Exl3MoeScratch,       // decode/verify (<= 16 rows)
    pf_sc: Exl3PrefillScratch,     // prefill (> 16 rows)
    // Logits scratch (sized for up to 16 verify rows)
    d_logits: DeviceBuf,     // [16, vocab] f32
    h_logits: PinnedHostBuf, // [16, vocab] f32
    // Optional DFlash / DFlash2 target tap buffer (`[max_chunk, n_taps * D]` bf16) + rolling ctx log
    taps_bf16: Option<DeviceBuf>,
    drafter_ctx_log: Vec<u16>,
    // Prefix snapshots (host RAM, keeps up to 4 exact prefix states)
    snapshots: Vec<PrefixSnapshot>,
    pub state_vram_bytes: usize,
}

const VERIFY_MAX_ROWS: usize = 16;

impl Qwen35MoeState {
    pub fn alloc(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        cfg: &Qwen35MoeConfig,
        max_ctx: usize,
        max_chunk: usize,
        drafter_taps: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let d = cfg.hidden_size;
        let c_dim = cfg.linear_qkv_dim();
        let val_dim = cfg.linear_val_dim();
        let nh_v = cfg.linear_num_value_heads;
        let nh_q = cfg.num_attention_heads;
        let nh_kv = cfg.num_key_value_heads;
        let top_k = cfg.num_experts_per_tok;
        let sh_i = cfg.shared_expert_intermediate_size;
        let mc = max_chunk.max(VERIFY_MAX_ROWS);

        let n_lin = cfg.layer_types.iter().filter(|&&t| t == LayerKind::LinearAttention).count();
        let n_full = cfg.layer_types.iter().filter(|&&t| t == LayerKind::FullAttention).count();

        let mut vram = 0usize;
        let mut alloc_d = |bytes: usize| -> Result<DeviceBuf, Box<dyn Error>> {
            let b = ctx.alloc_device(bytes.max(4))?;
            vram += b.len();
            Ok(b)
        };

        let mut conv_states = Vec::with_capacity(n_lin);
        let mut gdn_states = Vec::with_capacity(n_lin);
        let mut verify_qkv_raw = Vec::with_capacity(n_lin);
        let mut verify_qkv_conv = Vec::with_capacity(n_lin);
        let mut verify_a = Vec::with_capacity(n_lin);
        let mut verify_b = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            let cs = alloc_d(3 * c_dim * 2)?;
            let gs = alloc_d(nh_v * 128 * 128 * 4)?;
            stream.memset_d32_async(cs.ptr(), 0, cs.len() / 4)?;
            stream.memset_d32_async(gs.ptr(), 0, gs.len() / 4)?;
            conv_states.push(cs);
            gdn_states.push(gs);
            verify_qkv_raw.push(alloc_d(VERIFY_MAX_ROWS * c_dim * 2)?);
            verify_qkv_conv.push(alloc_d(VERIFY_MAX_ROWS * c_dim * 2)?);
            verify_a.push(alloc_d(VERIFY_MAX_ROWS * nh_v * 4)?);
            verify_b.push(alloc_d(VERIFY_MAX_ROWS * nh_v * 4)?);
        }

        let mut k_caches = Vec::with_capacity(n_full);
        let mut v_caches = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            k_caches.push(alloc_d(max_ctx * nh_kv * 256 * 2)?);
            v_caches.push(alloc_d(max_ctx * nh_kv * 256 * 2)?);
        }

        let h_embed = ctx.alloc_pinned(mc * d * 4)?;
        let x_f32 = alloc_d(mc * d * 4)?;
        let normed = alloc_d(mc * d * 2)?;
        let sub_out_f32 = alloc_d(mc * d * 4)?;

        let qkv_raw = alloc_d(mc * c_dim * 2)?;
        let qkv_conv = alloc_d(mc * c_dim * 2)?;
        let z_bf16 = alloc_d(mc * val_dim * 2)?;
        let a_f32 = alloc_d(mc * nh_v * 4)?;
        let b_f32 = alloc_d(mc * nh_v * 4)?;
        let gdn_out_f32 = alloc_d(mc * val_dim * 4)?;
        let attn_out_bf16 = alloc_d(mc * val_dim.max(nh_q * 256) * 2)?;

        let qg_raw = alloc_d(mc * nh_q * 512 * 2)?;
        let k_raw = alloc_d(mc * nh_kv * 256 * 2)?;
        let v_raw = alloc_d(mc * nh_kv * 256 * 2)?;
        let q_rot = alloc_d(mc * nh_q * 256 * 2)?;
        let split_rows = VERIFY_MAX_ROWS.min(mc);
        let max_splits = 32usize;
        let part_m = alloc_d(split_rows * nh_q * max_splits * 4)?;
        let part_l = alloc_d(split_rows * nh_q * max_splits * 4)?;
        let part_o = alloc_d(split_rows * nh_q * max_splits * 256 * 4)?;

        let router_logits = alloc_d(mc * cfg.num_experts * 4)?;
        let d_picks = alloc_d(mc * top_k * 4)?;
        let d_mapped = alloc_d(mc * top_k * 4)?;
        let d_wts = alloc_d(mc * top_k * 4)?;
        let h_picks = ctx.alloc_pinned(mc * top_k * 4)?;
        let h_wts = ctx.alloc_pinned(mc * top_k * 4)?;
        let sh_gate = alloc_d(mc * sh_i * 2)?;
        let sh_up = alloc_d(mc * sh_i * 2)?;
        let sh_act = alloc_d(mc * sh_i * 2)?;
        let sh_out_f32 = alloc_d(mc * d * 4)?;
        let sh_gate_logit = alloc_d(mc * 4)?;
        let routed_out_f32 = alloc_d(mc * d * 4)?;

        let exl3_sc = Exl3MoeScratch::alloc(ctx, VERIFY_MAX_ROWS, top_k, d, cfg.moe_intermediate_size, 4)?;
        stream.memset_d32_async(exl3_sc.slot_y.ptr(), 0, exl3_sc.slot_y.len() / 4)?;
        let max_pairs = mc * top_k;
        let max_tiles = max_pairs + cfg.num_experts;
        let pf_sc = Exl3PrefillScratch::alloc(ctx, max_pairs, max_tiles, d, cfg.moe_intermediate_size)?;
        let d_logits = alloc_d(VERIFY_MAX_ROWS * cfg.vocab_size * 4)?;
        let h_logits = ctx.alloc_pinned(VERIFY_MAX_ROWS * cfg.vocab_size * 4)?;
        let taps_bf16 = if drafter_taps > 0 {
            Some(alloc_d(mc * drafter_taps * d * 2)?)
        } else {
            None
        };
        drop(alloc_d);
        vram += pf_sc.vram_bytes + exl3_sc.z.len() + exl3_sc.slot_y.len() + exl3_sc.xg.len() + exl3_sc.xu.len() + exl3_sc.xd.len();
        stream.synchronize()?;

        Ok(Self {
            max_ctx,
            max_chunk: mc,
            pos: 0,
            live_tokens: Vec::new(),
            conv_states,
            gdn_states,
            k_caches,
            v_caches,
            verify_qkv_raw,
            verify_qkv_conv,
            verify_a,
            verify_b,
            h_embed,
            x_f32,
            normed,
            sub_out_f32,
            qkv_raw,
            qkv_conv,
            z_bf16,
            a_f32,
            b_f32,
            gdn_out_f32,
            attn_out_bf16,
            qg_raw,
            k_raw,
            v_raw,
            q_rot,
            part_m,
            part_l,
            part_o,
            router_logits,
            d_picks,
            d_mapped,
            d_wts,
            h_picks,
            h_wts,
            sh_gate,
            sh_up,
            sh_act,
            sh_out_f32,
            sh_gate_logit,
            routed_out_f32,
            exl3_sc,
            pf_sc,
            d_logits,
            h_logits,
            taps_bf16,
            drafter_ctx_log: Vec::new(),
            snapshots: Vec::new(),
            state_vram_bytes: vram,
        })
    }

    pub fn reset(&mut self, stream: &Stream) -> Result<(), Box<dyn Error>> {
        self.pos = 0;
        self.live_tokens.clear();
        self.drafter_ctx_log.clear();
        for cs in &self.conv_states {
            stream.memset_d32_async(cs.ptr(), 0, cs.len() / 4)?;
        }
        for gs in &self.gdn_states {
            stream.memset_d32_async(gs.ptr(), 0, gs.len() / 4)?;
        }
        Ok(())
    }

    fn save_snapshot(
        &mut self,
        stream: &Stream,
        cfg: &Qwen35MoeConfig,
        last_logits: Option<Vec<f32>>,
    ) -> Result<(), Box<dyn Error>> {
        if self.pos == 0 || self.live_tokens.len() != self.pos {
            return Ok(());
        }
        // Skip duplicate snapshot for exact same token prefix
        if self.snapshots.iter().any(|s| s.tokens == self.live_tokens) {
            return Ok(());
        }
        let kv_bytes = self.pos * cfg.num_key_value_heads * 256 * 2;
        let mut conv_states = Vec::with_capacity(self.conv_states.len());
        let mut gdn_states = Vec::with_capacity(self.gdn_states.len());
        for (cs, gs) in self.conv_states.iter().zip(self.gdn_states.iter()) {
            let mut cb = vec![0u8; cs.len()];
            let mut gb = vec![0u8; gs.len()];
            unsafe {
                stream.dtoh_async(cb.as_mut_ptr(), cs.ptr(), cs.len())?;
                stream.dtoh_async(gb.as_mut_ptr(), gs.ptr(), gs.len())?;
            }
            conv_states.push(cb);
            gdn_states.push(gb);
        }
        let mut k_caches = Vec::with_capacity(self.k_caches.len());
        let mut v_caches = Vec::with_capacity(self.v_caches.len());
        for (kc, vc) in self.k_caches.iter().zip(self.v_caches.iter()) {
            let mut kb = vec![0u8; kv_bytes];
            let mut vb = vec![0u8; kv_bytes];
            unsafe {
                stream.dtoh_async(kb.as_mut_ptr(), kc.ptr(), kv_bytes)?;
                stream.dtoh_async(vb.as_mut_ptr(), vc.ptr(), kv_bytes)?;
            }
            k_caches.push(kb);
            v_caches.push(vb);
        }
        stream.synchronize()?;

        if self.snapshots.len() >= 4 {
            // Keep snapshot[0] if it's a shorter system prompt prefix; evict oldest non-zero otherwise
            let evict_idx = if self.snapshots.len() > 1 && self.snapshots[0].tokens.len() < self.snapshots[1].tokens.len() {
                1
            } else {
                0
            };
            self.snapshots.remove(evict_idx);
        }
        // Save up to last 16384 rows of fused drafter ctx for instant full-context snapshot restore
        let d = cfg.hidden_size;
        let logged_rows = self.drafter_ctx_log.len() / d;
        let keep_rows = logged_rows.min(16_384);
        let drafter_ctx = if keep_rows > 0 {
            self.drafter_ctx_log[(logged_rows - keep_rows) * d..].to_vec()
        } else {
            Vec::new()
        };
        let drafter_from_pos = self.pos.saturating_sub(keep_rows);

        self.snapshots.push(PrefixSnapshot {
            tokens: self.live_tokens.clone(),
            conv_states,
            gdn_states,
            k_caches,
            v_caches,
            drafter_ctx,
            drafter_from_pos,
            last_logits,
        });
        Ok(())
    }

    fn restore_snapshot(
        &mut self,
        stream: &Stream,
        idx: usize,
    ) -> Result<(Option<Vec<f32>>, Vec<u16>, usize), Box<dyn Error>> {
        let snap = &self.snapshots[idx];
        for (i, cs) in self.conv_states.iter().enumerate() {
            unsafe {
                stream.htod_async(cs.ptr(), snap.conv_states[i].as_ptr(), snap.conv_states[i].len())?;
            }
        }
        for (i, gs) in self.gdn_states.iter().enumerate() {
            unsafe {
                stream.htod_async(gs.ptr(), snap.gdn_states[i].as_ptr(), snap.gdn_states[i].len())?;
            }
        }
        for (i, kc) in self.k_caches.iter().enumerate() {
            let kb = &snap.k_caches[i];
            if !kb.is_empty() {
                unsafe {
                    stream.htod_async(kc.ptr(), kb.as_ptr(), kb.len())?;
                }
            }
        }
        for (i, vc) in self.v_caches.iter().enumerate() {
            let vb = &snap.v_caches[i];
            if !vb.is_empty() {
                unsafe {
                    stream.htod_async(vc.ptr(), vb.as_ptr(), vb.len())?;
                }
            }
        }
        self.pos = snap.tokens.len();
        self.live_tokens = snap.tokens.clone();
        self.drafter_ctx_log = snap.drafter_ctx.clone();
        Ok((snap.last_logits.clone(), snap.drafter_ctx.clone(), snap.drafter_from_pos))
    }
}

pub struct Qwen35MoeModel {
    pub cfg: Qwen35MoeConfig,
    embed: EmbedTable,
    layers: Vec<Qwen35Layer>,
    final_norm: DeviceBuf,
    lm_head: DenseWeight,
    pub pool: TieredExpertPool,
    scales: Exl3ScaleBank,
    exl3_ptr_tables: [DeviceBuf; 3],
    pub all_experts_in_vram: bool,
    pub drafter: Option<DFlashGenDrafter>,
    linear: LinearKernels,
    exl3: Exl3MoeKernels,
    ops: Qwen35Ops,
    remap: RouterRemapKernels,
    compute_stream: Stream,
    pub load_summary: LoadSummary,
}

impl Qwen35MoeModel {
    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
    ) -> Result<(Self, Qwen35MoeState), Box<dyn Error>> {
        let t0 = Instant::now();
        let st = SafetensorsIndex::open_dir(ckpt_dir)?;
        let cfg = Qwen35MoeConfig::from_checkpoint(ckpt_dir, &st)?;
        let compute_stream = ctx.stream()?;
        let linear = LinearKernels::load(ctx)?;
        let exl3 = Exl3MoeKernels::load(ctx)?;
        let ops = Qwen35Ops::load(ctx)?;
        let remap = RouterRemapKernels::load(ctx)?;

        // Temporary on-GPU EXL3->BF16 dequant scratch (dropped before TieredExpertPool allocation)
        let k_max = cfg
            .hidden_size
            .max(cfg.linear_val_dim())
            .max(cfg.num_attention_heads * cfg.head_dim)
            .max(cfg.shared_expert_intermediate_size);
        let deq_chunk = 4096usize;
        let deq = DequantScratch {
            tmp_f32: ctx.alloc_device(k_max * deq_chunk * 4)?,
            out_bf16: ctx.alloc_device(deq_chunk * k_max * 2)?,
            chunk_n: deq_chunk,
        };

        let embed = EmbedTable::load(&st, &cfg.prefix, cfg.vocab_size, cfg.hidden_size)?;

        let mut dense_vram_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut lin_idx = 0usize;
        let mut full_idx = 0usize;
        let pfx = &cfg.prefix;
        let d = cfg.hidden_size;
        let c_dim = cfg.linear_qkv_dim();
        let val_dim = cfg.linear_val_dim();
        let nh_q = cfg.num_attention_heads;
        let nh_kv = cfg.num_key_value_heads;
        let sh_i = cfg.shared_expert_intermediate_size;

        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{pfx}layers.{l}");
            let input_layernorm = upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{lp}.input_layernorm.weight"))?;
            let post_attention_layernorm =
                upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{lp}.post_attention_layernorm.weight"))?;
            dense_vram_bytes += input_layernorm.len() + post_attention_layernorm.len();

            let attn = match cfg.layer_types[l] {
                LayerKind::LinearAttention => {
                    let in_proj_qkv = load_dense_weight(
                        ctx, &compute_stream, &st, &exl3, &linear, &deq,
                        &format!("{lp}.linear_attn.in_proj_qkv"), c_dim, d, opts.pack_dense_q4,
                    )?;
                    let in_proj_z = load_dense_weight(
                        ctx, &compute_stream, &st, &exl3, &linear, &deq,
                        &format!("{lp}.linear_attn.in_proj_z"), val_dim, d, opts.pack_dense_q4,
                    )?;
                    let in_proj_a = upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{lp}.linear_attn.in_proj_a.weight"))?;
                    let in_proj_b = upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{lp}.linear_attn.in_proj_b.weight"))?;
                    let conv1d_w = upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{lp}.linear_attn.conv1d.weight"))?;
                    let a_log = upload_f32_tensor(ctx, &compute_stream, &st, &format!("{lp}.linear_attn.A_log"))?;
                    let dt_bias = upload_f32_tensor(ctx, &compute_stream, &st, &format!("{lp}.linear_attn.dt_bias"))?;
                    let norm_w = upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{lp}.linear_attn.norm.weight"))?;
                    let out_proj = load_dense_weight(
                        ctx, &compute_stream, &st, &exl3, &linear, &deq,
                        &format!("{lp}.linear_attn.out_proj"), d, val_dim, opts.pack_dense_q4,
                    )?;
                    dense_vram_bytes += in_proj_qkv.vram_bytes()
                        + in_proj_z.vram_bytes()
                        + in_proj_a.len()
                        + in_proj_b.len()
                        + conv1d_w.len()
                        + a_log.len()
                        + dt_bias.len()
                        + norm_w.len()
                        + out_proj.vram_bytes();
                    let w = LinearAttnWeights {
                        lin_idx,
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_a,
                        in_proj_b,
                        conv1d_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    };
                    lin_idx += 1;
                    LayerAttn::Linear(w)
                }
                LayerKind::FullAttention => {
                    let q_proj = load_dense_weight(
                        ctx, &compute_stream, &st, &exl3, &linear, &deq,
                        &format!("{lp}.self_attn.q_proj"), nh_q * 2 * cfg.head_dim, d, opts.pack_dense_q4,
                    )?;
                    let k_proj = load_dense_weight(
                        ctx, &compute_stream, &st, &exl3, &linear, &deq,
                        &format!("{lp}.self_attn.k_proj"), nh_kv * cfg.head_dim, d, opts.pack_dense_q4,
                    )?;
                    let v_proj = load_dense_weight(
                        ctx, &compute_stream, &st, &exl3, &linear, &deq,
                        &format!("{lp}.self_attn.v_proj"), nh_kv * cfg.head_dim, d, opts.pack_dense_q4,
                    )?;
                    let o_proj = load_dense_weight(
                        ctx, &compute_stream, &st, &exl3, &linear, &deq,
                        &format!("{lp}.self_attn.o_proj"), d, nh_q * cfg.head_dim, opts.pack_dense_q4,
                    )?;
                    let q_norm_w = upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{lp}.self_attn.q_norm.weight"))?;
                    let k_norm_w = upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{lp}.self_attn.k_norm.weight"))?;
                    dense_vram_bytes += q_proj.vram_bytes()
                        + k_proj.vram_bytes()
                        + v_proj.vram_bytes()
                        + o_proj.vram_bytes()
                        + q_norm_w.len()
                        + k_norm_w.len();
                    let w = FullAttnWeights {
                        full_idx,
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        q_norm_w,
                        k_norm_w,
                    };
                    full_idx += 1;
                    LayerAttn::Full(w)
                }
            };

            let gate_w = upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{lp}.mlp.gate.weight"))?;
            let shared_gate_proj = load_dense_weight(
                ctx, &compute_stream, &st, &exl3, &linear, &deq,
                &format!("{lp}.mlp.shared_expert.gate_proj"), sh_i, d, opts.pack_dense_q4,
            )?;
            let shared_up_proj = load_dense_weight(
                ctx, &compute_stream, &st, &exl3, &linear, &deq,
                &format!("{lp}.mlp.shared_expert.up_proj"), sh_i, d, opts.pack_dense_q4,
            )?;
            let shared_down_proj = load_dense_weight(
                ctx, &compute_stream, &st, &exl3, &linear, &deq,
                &format!("{lp}.mlp.shared_expert.down_proj"), d, sh_i, opts.pack_dense_q4,
            )?;
            let shared_expert_gate_w =
                upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{lp}.mlp.shared_expert_gate.weight"))?;
            dense_vram_bytes += gate_w.len()
                + shared_gate_proj.vram_bytes()
                + shared_up_proj.vram_bytes()
                + shared_down_proj.vram_bytes()
                + shared_expert_gate_w.len();

            layers.push(Qwen35Layer {
                input_layernorm,
                post_attention_layernorm,
                attn,
                gate_w,
                shared_gate_proj,
                shared_up_proj,
                shared_down_proj,
                shared_expert_gate_w,
            });
        }

        let final_norm = upload_bf16_tensor(ctx, &compute_stream, &st, &format!("{pfx}norm.weight"))?;
        let lm_head = load_dense_weight(
            ctx, &compute_stream, &st, &exl3, &linear, &deq,
            "lm_head", cfg.vocab_size, d, opts.pack_head_q4,
        )?;
        dense_vram_bytes += final_norm.len() + lm_head.vram_bytes();
        drop(deq);

        let chunk_rows = opts.max_chunk_rows.clamp(16, 128);
        // Optional DFlash v1 (35B/397B) or DFlash2 (122B) speculative drafter
        let drafter = match &opts.drafter_dir {
            Some(dr_dir) => Some(DFlashGenDrafter::load(
                ctx,
                &compute_stream,
                &linear,
                dr_dir,
                opts.pack_drafter_q4,
                opts.max_ctx,
                chunk_rows,
            )?),
            None => None,
        };
        let drafter_vram_mib = drafter
            .as_ref()
            .map(|d| d.vram_bytes as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);
        let drafter_taps = drafter
            .as_ref()
            .map(|d| d.cfg.target_layer_ids.len())
            .unwrap_or(0);

        // Allocate sequence state & scratch BEFORE measuring remaining free VRAM for TieredExpertPool
        let state = Qwen35MoeState::alloc(ctx, &compute_stream, &cfg, opts.max_ctx, chunk_rows, drafter_taps)?;

        // Inspect pack catalog to size VRAM & RAM tiers cleanly
        let catalog = PackCatalog::open(pack_path)?;
        let total_experts = catalog.total_experts();
        if catalog.layers != cfg.num_hidden_layers || catalog.experts_per_layer != cfg.num_experts {
            return Err(format!(
                "pack catalog mismatch: pack={}x{} vs config={}x{}",
                catalog.layers, catalog.experts_per_layer, cfg.num_hidden_layers, cfg.num_experts
            )
            .into());
        }

        let (free_vram, _tot_vram) = ctx.mem_info()?;
        let scale_bytes_per_exp = (3 * d + 3 * cfg.moe_intermediate_size) * 2;
        let max_scale_vram = total_experts * scale_bytes_per_exp;
        let headroom = (0.75 * (1u64 << 30) as f64) as usize + max_scale_vram.min(256 << 20);
        let avail_vram_gib = free_vram.saturating_sub(headroom) as f64 / (1u64 << 30) as f64;
        let pack_gib = catalog.file_bytes as f64 / (1u64 << 30) as f64;
        let vram_gib = match opts.vram_gib {
            Some(v) => v.min(avail_vram_gib.max(0.5)),
            None => avail_vram_gib.min(pack_gib + 0.15).max(0.5),
        };
        let fits_all_vram = avail_vram_gib >= pack_gib + 0.12 && opts.vram_gib.is_none();
        // If 100% of experts fit in VRAM, keep pinned RAM bounce buffer tiny (0.5 GiB instead of 10+ GiB!)
        let ram_gib = if fits_all_vram { opts.ram_gib.min(0.6) } else { opts.ram_gib };

        let mut pool = TieredExpertPool::open(ctx, pack_path, vram_gib, ram_gib, opts.ram_policy, opts.sqpoll)?;
        let vram_slots = pool.vram_slots();
        let mut scales = Exl3ScaleBank::alloc(ctx, total_experts, vram_slots, d, cfg.moe_intermediate_size)?;
        for l in 0..cfg.num_hidden_layers {
            for e in 0..cfg.num_experts {
                let key = l * cfg.num_experts + e;
                scales.load_expert_from_safetensors(&st, pfx, l, e, key)?;
            }
        }
        drop(st);

        let (exl3_ptr_tables, _uniform_k2) = pool.build_exl3_slot_tables(ctx, &compute_stream, 6)?;
        compute_stream.synchronize()?;

        let (prewarm_loaded, prewarm_ram_loaded, prewarm_secs) =
            if opts.prewarm_vram || vram_slots >= total_experts {
                pool.prewarm_vram(
                    &compute_stream,
                    &mut scales,
                    true,
                    opts.prewarm_ram && vram_slots < total_experts,
                )?
            } else {
                (0, 0, 0.0)
            };

        let all_experts_in_vram =
            vram_slots >= total_experts && prewarm_loaded == total_experts;

        let (vram_hot_slots, vram_cold_slots) = pool.vram_hot_cold_slots();
        let (ram_hot_slots, ram_cold_slots) = pool.ram_hot_cold_slots();
        let load_summary = LoadSummary {
            load_secs: t0.elapsed().as_secs_f64(),
            dense_vram_mib: dense_vram_bytes as f64 / (1024.0 * 1024.0),
            drafter_vram_mib,
            state_vram_mib: state.state_vram_bytes as f64 / (1024.0 * 1024.0),
            expert_vram_mib: pool.expert_vram_bytes() as f64 / (1024.0 * 1024.0),
            vram_slots,
            vram_hot_slots,
            vram_cold_slots,
            ram_slots: ram_hot_slots + ram_cold_slots,
            ram_hot_slots,
            ram_cold_slots,
            direct_io: pool.is_direct(),
            fixed_io: pool.is_registered_bufs(),
            prewarm_loaded,
            prewarm_ram_loaded,
            prewarm_secs,
        };

        Ok((
            Self {
                cfg,
                embed,
                layers,
                final_norm,
                lm_head,
                pool,
                scales,
                exl3_ptr_tables,
                all_experts_in_vram,
                drafter,
                linear,
                exl3,
                ops,
                remap,
                compute_stream,
                load_summary,
            },
            state,
        ))
    }

    fn vram_view(&self) -> Exl3ExpertsView {
        Exl3ExpertsView {
            gt_ptrs: self.exl3_ptr_tables[0].ptr(),
            ut_ptrs: self.exl3_ptr_tables[1].ptr(),
            dt_ptrs: self.exl3_ptr_tables[2].ptr(),
            k2_g: self.pool.vram_k2_ptr(0),
            k2_u: self.pool.vram_k2_ptr(1),
            k2_d: self.pool.vram_k2_ptr(2),
            suh_g: self.scales.vram_ptr(0),
            suh_u: self.scales.vram_ptr(1),
            svh_g: self.scales.vram_ptr(2),
            svh_u: self.scales.vram_ptr(3),
            suh_d: self.scales.vram_ptr(4),
            svh_d: self.scales.vram_ptr(5),
            experts: self.pool.vram_slots(),
            dims: self.cfg.hidden_size,
            inter: self.cfg.moe_intermediate_size,
            swiglu_limit: 0.0,
            act_mode: 1,
            codebook: self.cfg.codebook,
        }
    }

    fn stage_view(&self) -> Exl3ExpertsView {
        Exl3ExpertsView {
            gt_ptrs: self.pool.pf_stage_ptr_table(0),
            ut_ptrs: self.pool.pf_stage_ptr_table(1),
            dt_ptrs: self.pool.pf_stage_ptr_table(2),
            k2_g: self.pool.pf_stage_k2_ptr(0),
            k2_u: self.pool.pf_stage_k2_ptr(1),
            k2_d: self.pool.pf_stage_k2_ptr(2),
            suh_g: self.scales.pf_vram_ptr(0),
            suh_u: self.scales.pf_vram_ptr(1),
            svh_g: self.scales.pf_vram_ptr(2),
            svh_u: self.scales.pf_vram_ptr(3),
            suh_d: self.scales.pf_vram_ptr(4),
            svh_d: self.scales.pf_vram_ptr(5),
            experts: PF_SCALE_SLOTS,
            dims: self.cfg.hidden_size,
            inter: self.cfg.moe_intermediate_size,
            swiglu_limit: 0.0,
            act_mode: 1,
            codebook: self.cfg.codebook,
        }
    }

    /// Execute routed MoE for one layer `l` on `m` tokens (`normed[m, D]` -> `routed_out_f32[m, D]`).
    fn run_layer_routed_moe(
        &mut self,
        st: &mut Qwen35MoeState,
        l: usize,
        m: usize,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden_size;
        let e_cnt = self.cfg.num_experts;
        let top_k = self.cfg.num_experts_per_tok;
        let vram_slots = self.pool.vram_slots();
        let layer_base = l * e_cnt;
        let layer_map_ptr = self.pool.dev_map_ptr() + (layer_base * 4) as u64;

        // 1. Router logits [m, E] + FP32 Softmax Top-K renormalize
        self.linear.linear_bf16(
            &self.compute_stream,
            st.normed.ptr(),
            d,
            self.layers[l].gate_w.ptr(),
            st.router_logits.ptr(),
            e_cnt,
            m,
            e_cnt,
            d,
            true,
        )?;
        self.ops.softmax_topk(
            &self.compute_stream,
            st.router_logits.ptr(),
            st.d_picks.ptr(),
            st.d_wts.ptr(),
            m,
            e_cnt,
            top_k,
        )?;

        // Fast Path A: 100% VRAM-resident small batch / decode (ZERO CPU-GPU sync!)
        if self.all_experts_in_vram && m <= VERIFY_MAX_ROWS {
            self.remap.remap_i32(
                &self.compute_stream,
                st.d_picks.ptr(),
                st.d_mapped.ptr(),
                layer_map_ptr,
                (m * top_k) as i32,
                e_cnt as i32,
                e_cnt as i32,
                vram_slots as i32,
            )?;
            let view = self.vram_view();
            self.exl3.run_moe_ext(
                &self.compute_stream,
                &view,
                &st.exl3_sc,
                st.normed.ptr(),
                d,
                InputDType::Bf16,
                st.d_mapped.ptr(),
                st.d_wts.ptr(),
                st.routed_out_f32.ptr(),
                m,
                top_k,
                true,
                m * top_k,
                false,
            )?;
            return Ok(());
        }

        // Copy router picks (and weights for prefill waves) to host
        let p_cnt = m * top_k;
        unsafe {
            self.compute_stream
                .dtoh_async(st.h_picks.as_mut_ptr(), st.d_picks.ptr(), p_cnt * 4)?;
            if m > VERIFY_MAX_ROWS {
                self.compute_stream
                    .dtoh_async(st.h_wts.as_mut_ptr(), st.d_wts.ptr(), p_cnt * 4)?;
            }
        }
        self.compute_stream.synchronize()?;

        if m <= VERIFY_MAX_ROWS {
            // Tiered streaming decode/verify path (122B / 397B)
            let picks = &st.h_picks.as_i32_mut()[..p_cnt];
            let mut active_keys: Vec<usize> = Vec::with_capacity(p_cnt);
            for &pe in picks {
                if pe >= 0 && (pe as usize) < e_cnt {
                    let key = layer_base + pe as usize;
                    if !active_keys.contains(&key) {
                        active_keys.push(key);
                    }
                }
            }
            self.pool.demand_with_scales(
                &self.compute_stream,
                layer_base,
                e_cnt,
                &active_keys,
                &mut self.scales,
            )?;
            self.remap.remap_i32(
                &self.compute_stream,
                st.d_picks.ptr(),
                st.d_mapped.ptr(),
                layer_map_ptr,
                p_cnt as i32,
                e_cnt as i32,
                e_cnt as i32,
                vram_slots as i32,
            )?;
            let view = self.vram_view();
            self.exl3.run_moe_ext(
                &self.compute_stream,
                &view,
                &st.exl3_sc,
                st.normed.ptr(),
                d,
                InputDType::Bf16,
                st.d_mapped.ptr(),
                st.d_wts.ptr(),
                st.routed_out_f32.ptr(),
                m,
                top_k,
                true,
                active_keys.len().max(1),
                false,
            )?;
            self.pool.mark_compute_done(&self.compute_stream)?;
            return Ok(());
        }

        // Expert-Major Flat-Tile Streaming Prefill Path (m > 16):
        // Zero Tier-1 VRAM eviction and full M=16 Ampere Tensor Core utilization!
        let picks = &st.h_picks.as_i32_mut()[..p_cnt];
        let wts = &st.h_wts.as_f32_mut()[..p_cnt];
        let mut by_exp: HashMap<usize, Vec<(i32, f32)>> = HashMap::new();
        for r in 0..m {
            for k in 0..top_k {
                let pe = picks[r * top_k + k];
                let w = wts[r * top_k + k];
                if pe >= 0 && (pe as usize) < e_cnt && w != 0.0 {
                    by_exp.entry(layer_base + pe as usize).or_default().push((r as i32, w));
                }
            }
        }
        self.compute_stream
            .memset_d32_async(st.routed_out_f32.ptr(), 0, m * d)?;

        let mut vram_exps: Vec<(usize, usize)> = Vec::new();
        let mut miss_exps: Vec<usize> = Vec::new();
        for &key in by_exp.keys() {
            if let Some(vslot) = self.pool.vram_cache.peek(key) {
                vram_exps.push((key, vslot));
            } else {
                miss_exps.push(key);
            }
        }
        miss_exps.sort_unstable();

        // Wave 0: All VRAM-resident experts in one flat-tile Tensor Core launch
        let mut wave_idx = 0usize;
        if !vram_exps.is_empty() {
            let mut p_row = Vec::new();
            let mut p_slot = Vec::new();
            let mut p_wt = Vec::new();
            let mut t_slot = Vec::new();
            let mut t_off = Vec::new();
            let mut t_cnt = Vec::new();
            let mut vram_keys = Vec::with_capacity(vram_exps.len());
            for &(key, vslot) in &vram_exps {
                vram_keys.push((key, vslot));
                let list = &by_exp[&key];
                let start = p_row.len();
                for &(r, w) in list {
                    p_row.push(r);
                    p_slot.push(vslot as i32);
                    p_wt.push(w);
                }
                let mut off = 0usize;
                while off < list.len() {
                    let c = (list.len() - off).min(16);
                    t_slot.push(vslot as i32);
                    t_off.push((start + off) as i32);
                    t_cnt.push(c as i32);
                    off += c;
                }
            }
            if !self.all_experts_in_vram {
                self.pool
                    .pf_sync_vram_scales(&self.compute_stream, &vram_keys, &mut self.scales)?;
            }
            self.pool.record_pf_vram_hits(vram_exps.len());
            let vram_view = self.vram_view();
            self.exl3.run_prefill_wave(
                &self.compute_stream,
                &vram_view,
                &mut st.pf_sc,
                wave_idx,
                st.normed.ptr(),
                d,
                st.routed_out_f32.ptr(),
                &p_row,
                &p_slot,
                &p_wt,
                &t_slot,
                &t_off,
                &t_cnt,
            )?;
            wave_idx += 1;
        }

        // Waves 1..K: Stream Tier-2 RAM hits (zero NVMe!) then NVMe misses via double-buffered 8-slot staging ring
        if !miss_exps.is_empty() {
            let mut ram_exps: Vec<usize> = Vec::new();
            let mut disk_exps: Vec<usize> = Vec::new();
            for key in miss_exps {
                if self.pool.ram_cache.peek(key).is_some() {
                    ram_exps.push(key);
                } else {
                    disk_exps.push(key);
                }
            }
            self.pool.pf_begin(&self.compute_stream)?;
            let stage_view = self.stage_view();
            let mut stage_idx = 0usize;
            for (from_ram, group) in [(true, &ram_exps), (false, &disk_exps)] {
                for chunk in group.chunks(8) {
                    let buf = stage_idx & 1;
                    if !from_ram {
                        self.pool.pf_submit_nvme_wave(buf, chunk)?;
                        self.pool.pf_reap_nvme_wave()?;
                    }
                    self.pool.pf_stage_htod_wave(
                        &self.compute_stream,
                        buf,
                        chunk,
                        from_ram,
                        &self.scales,
                    )?;
                    let slot_base = buf * 8;
                    let mut p_row = Vec::new();
                    let mut p_slot = Vec::new();
                    let mut p_wt = Vec::new();
                    let mut t_slot = Vec::new();
                    let mut t_off = Vec::new();
                    let mut t_cnt = Vec::new();
                    for (i, &key) in chunk.iter().enumerate() {
                        let sslot = slot_base + i;
                        let list = &by_exp[&key];
                        let start = p_row.len();
                        for &(r, w) in list {
                            p_row.push(r);
                            p_slot.push(sslot as i32);
                            p_wt.push(w);
                        }
                        let mut off = 0usize;
                        while off < list.len() {
                            let c = (list.len() - off).min(16);
                            t_slot.push(sslot as i32);
                            t_off.push((start + off) as i32);
                            t_cnt.push(c as i32);
                            off += c;
                        }
                    }
                    self.exl3.run_prefill_wave(
                        &self.compute_stream,
                        &stage_view,
                        &mut st.pf_sc,
                        wave_idx,
                        st.normed.ptr(),
                        d,
                        st.routed_out_f32.ptr(),
                        &p_row,
                        &p_slot,
                        &p_wt,
                        &t_slot,
                        &t_off,
                        &t_cnt,
                    )?;
                    self.pool.pf_mark_wave_compute_done(&self.compute_stream, buf)?;
                    wave_idx += 1;
                    stage_idx += 1;
                }
            }
            self.pool.pf_end()?;
        }
        Ok(())
    }

    /// Run a chunk of `m` tokens (`m <= st.max_chunk`) starting at `pos0`.
    /// When `commit_state == false` (speculative verify, `m <= 16`), live `conv_state` and `gdn_state`
    /// remain untouched and replay buffers are saved so `commit_verify` can advance by `accept_len`.
    fn forward_chunk(
        &mut self,
        st: &mut Qwen35MoeState,
        tokens: &[i32],
        pos0: usize,
        commit_state: bool,
        compute_logits_rows: usize, // 0 = skip lm_head, 1 = last token only, m = all m tokens
        capture_taps: bool,
    ) -> Result<(), Box<dyn Error>> {
        let m = tokens.len();
        assert!(m > 0 && m <= st.max_chunk);
        if !commit_state {
            assert!(m <= VERIFY_MAX_ROWS);
        }
        let d = self.cfg.hidden_size;
        let c_dim = self.cfg.linear_qkv_dim();
        let val_dim = self.cfg.linear_val_dim();
        let nh_k = self.cfg.linear_num_key_heads;
        let nh_v = self.cfg.linear_num_value_heads;
        let nh_q = self.cfg.num_attention_heads;
        let nh_kv = self.cfg.num_key_value_heads;
        let sh_i = self.cfg.shared_expert_intermediate_size;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

        // 1. Gather embeddings on host -> upload to GPU x_f32[m, D]
        self.embed.gather_f32(tokens, &mut st.h_embed.as_f32_mut()[..m * d]);
        unsafe {
            self.compute_stream
                .htod_async(st.x_f32.ptr(), st.h_embed.as_ptr(), m * d * 4)?;
        }

        // 2. All decoder layers
        for l in 0..self.layers.len() {
            // 2a. Input zero-centered RMSNorm
            self.ops.rmsnorm(
                &self.compute_stream,
                st.x_f32.ptr(),
                self.layers[l].input_layernorm.ptr(),
                st.normed.ptr(),
                m,
                d,
                eps,
                true,
            )?;

            // 2b. Attention / GatedDeltaNet mixer
            match &self.layers[l].attn {
                LayerAttn::Linear(la) => {
                    let li = la.lin_idx;
                    let qkv_raw_ptr = if commit_state {
                        st.qkv_raw.ptr()
                    } else {
                        st.verify_qkv_raw[li].ptr()
                    };
                    let qkv_conv_ptr = if commit_state {
                        st.qkv_conv.ptr()
                    } else {
                        st.verify_qkv_conv[li].ptr()
                    };
                    let a_ptr = if commit_state {
                        st.a_f32.ptr()
                    } else {
                        st.verify_a[li].ptr()
                    };
                    let b_ptr = if commit_state {
                        st.b_f32.ptr()
                    } else {
                        st.verify_b[li].ptr()
                    };

                    la.in_proj_qkv.forward(
                        &self.linear, &self.compute_stream, st.normed.ptr(), d, qkv_raw_ptr, c_dim, m, false,
                    )?;
                    la.in_proj_z.forward(
                        &self.linear, &self.compute_stream, st.normed.ptr(), d, st.z_bf16.ptr(), val_dim, m, false,
                    )?;
                    self.linear.linear_bf16(
                        &self.compute_stream, st.normed.ptr(), d, la.in_proj_a.ptr(), a_ptr, nh_v, m, nh_v, d, true,
                    )?;
                    self.linear.linear_bf16(
                        &self.compute_stream, st.normed.ptr(), d, la.in_proj_b.ptr(), b_ptr, nh_v, m, nh_v, d, true,
                    )?;
                    self.ops.conv1d_silu(
                        &self.compute_stream,
                        qkv_raw_ptr,
                        la.conv1d_w.ptr(),
                        st.conv_states[li].ptr(),
                        qkv_conv_ptr,
                        m,
                        c_dim,
                        commit_state,
                    )?;
                    let s_out_ptr = if commit_state { st.gdn_states[li].ptr() } else { 0 };
                    self.ops.gdn_step(
                        &self.compute_stream,
                        qkv_conv_ptr,
                        a_ptr,
                        b_ptr,
                        la.a_log.ptr(),
                        la.dt_bias.ptr(),
                        st.gdn_states[li].ptr(),
                        s_out_ptr,
                        st.gdn_out_f32.ptr(),
                        m,
                        nh_k,
                        nh_v,
                    )?;
                    self.ops.rmsnorm_gated(
                        &self.compute_stream,
                        st.gdn_out_f32.ptr(),
                        st.z_bf16.ptr(),
                        la.norm_w.ptr(),
                        st.attn_out_bf16.ptr(),
                        m * nh_v,
                        eps,
                    )?;
                    la.out_proj.forward(
                        &self.linear, &self.compute_stream, st.attn_out_bf16.ptr(), val_dim, st.sub_out_f32.ptr(), d, m, true,
                    )?;
                }
                LayerAttn::Full(fa) => {
                    let fi = fa.full_idx;
                    let qg_dim = nh_q * 512;
                    let kv_dim = nh_kv * 256;
                    fa.q_proj.forward(
                        &self.linear, &self.compute_stream, st.normed.ptr(), d, st.qg_raw.ptr(), qg_dim, m, false,
                    )?;
                    fa.k_proj.forward(
                        &self.linear, &self.compute_stream, st.normed.ptr(), d, st.k_raw.ptr(), kv_dim, m, false,
                    )?;
                    fa.v_proj.forward(
                        &self.linear, &self.compute_stream, st.normed.ptr(), d, st.v_raw.ptr(), kv_dim, m, false,
                    )?;
                    self.ops.qkv_prep_rope_kv(
                        &self.compute_stream,
                        st.qg_raw.ptr(),
                        st.k_raw.ptr(),
                        st.v_raw.ptr(),
                        fa.q_norm_w.ptr(),
                        fa.k_norm_w.ptr(),
                        st.q_rot.ptr(),
                        st.k_caches[fi].ptr(),
                        st.v_caches[fi].ptr(),
                        m,
                        nh_q,
                        nh_kv,
                        self.cfg.rotary_dim,
                        pos0,
                        st.max_ctx,
                        self.cfg.rope_theta,
                        eps,
                    )?;
                    let q_groups = (nh_q + 7) / 8;
                    let splits = if m <= VERIFY_MAX_ROWS && pos0 + m >= 128 {
                        (82 / (m * q_groups).max(1)).clamp(1, 32)
                    } else {
                        1
                    };
                    self.ops.gqa_attend_split_gated(
                        &self.compute_stream,
                        st.q_rot.ptr(),
                        st.qg_raw.ptr(),
                        st.k_caches[fi].ptr(),
                        st.v_caches[fi].ptr(),
                        st.part_m.ptr(),
                        st.part_l.ptr(),
                        st.part_o.ptr(),
                        st.attn_out_bf16.ptr(),
                        m,
                        nh_q,
                        nh_kv,
                        splits,
                        pos0,
                        st.max_ctx,
                        scale,
                    )?;
                    fa.o_proj.forward(
                        &self.linear, &self.compute_stream, st.attn_out_bf16.ptr(), nh_q * 256, st.sub_out_f32.ptr(), d, m, true,
                    )?;
                }
            }

            // 2c. Residual add + Post-attention zero-centered RMSNorm
            self.ops
                .residual_add_f32(&self.compute_stream, st.x_f32.ptr(), st.sub_out_f32.ptr(), m * d)?;
            self.ops.rmsnorm(
                &self.compute_stream,
                st.x_f32.ptr(),
                self.layers[l].post_attention_layernorm.ptr(),
                st.normed.ptr(),
                m,
                d,
                eps,
                true,
            )?;

            // 2d. Shared expert MLP + scalar gate
            {
                let layer = &self.layers[l];
                layer.shared_gate_proj.forward(
                    &self.linear, &self.compute_stream, st.normed.ptr(), d, st.sh_gate.ptr(), sh_i, m, false,
                )?;
                layer.shared_up_proj.forward(
                    &self.linear, &self.compute_stream, st.normed.ptr(), d, st.sh_up.ptr(), sh_i, m, false,
                )?;
                self.linear.swiglu_bf16(
                    &self.compute_stream,
                    st.sh_gate.ptr(),
                    st.sh_up.ptr(),
                    st.sh_act.ptr(),
                    m,
                    sh_i,
                    0.0,
                )?;
                layer.shared_down_proj.forward(
                    &self.linear, &self.compute_stream, st.sh_act.ptr(), sh_i, st.sh_out_f32.ptr(), d, m, true,
                )?;
                self.linear.linear_bf16(
                    &self.compute_stream,
                    st.normed.ptr(),
                    d,
                    layer.shared_expert_gate_w.ptr(),
                    st.sh_gate_logit.ptr(),
                    1,
                    m,
                    1,
                    d,
                    true,
                )?;
            }

            // 2e. Routed MoE experts (EXL3 mul1)
            self.run_layer_routed_moe(st, l, m)?;

            // 2f. Fused MoE residual add: x += routed + sigmoid(gate_logit) * shared
            self.ops.moe_residual_add(
                &self.compute_stream,
                st.x_f32.ptr(),
                st.routed_out_f32.ptr(),
                st.sh_out_f32.ptr(),
                st.sh_gate_logit.ptr(),
                m,
                d,
            )?;

            // 2g. Optional DFlash / DFlash2 target hidden-state tap capture
            if capture_taps {
                if let (Some(dr), Some(taps)) = (&self.drafter, &st.taps_bf16) {
                    if let Some(slot) = dr.cfg.tap_slot(l) {
                        self.ops.copy_tap_f32_to_bf16(
                            &self.compute_stream,
                            st.x_f32.ptr(),
                            taps.ptr(),
                            m,
                            d,
                            dr.cfg.target_layer_ids.len(),
                            slot,
                        )?;
                    }
                }
            }
        }

        // 3. Optional final norm + lm_head
        if compute_logits_rows > 0 {
            let (src_x, n_rows) = if compute_logits_rows == 1 {
                (st.x_f32.at((m - 1) * d * 4), 1usize)
            } else {
                (st.x_f32.ptr(), m)
            };
            self.ops.rmsnorm(
                &self.compute_stream,
                src_x,
                self.final_norm.ptr(),
                st.normed.ptr(),
                n_rows,
                d,
                eps,
                true,
            )?;
            self.lm_head.forward(
                &self.linear,
                &self.compute_stream,
                st.normed.ptr(),
                d,
                st.d_logits.ptr(),
                self.cfg.vocab_size,
                n_rows,
                true,
            )?;
            unsafe {
                self.compute_stream.dtoh_async(
                    st.h_logits.as_mut_ptr(),
                    st.d_logits.ptr(),
                    n_rows * self.cfg.vocab_size * 4,
                )?;
            }
        }
        Ok(())
    }

    /// Commit `accept_len` (`1..=B`) accepted speculative draft tokens into live `conv_state` & `gdn_state`.
    pub fn commit_verify(
        &mut self,
        st: &mut Qwen35MoeState,
        accepted_tokens: &[i32],
    ) -> Result<(), Box<dyn Error>> {
        let accept_len = accepted_tokens.len();
        if accept_len == 0 {
            return Ok(());
        }
        let c_dim = self.cfg.linear_qkv_dim();
        let nh_k = self.cfg.linear_num_key_heads;
        let nh_v = self.cfg.linear_num_value_heads;
        for layer in &self.layers {
            if let LayerAttn::Linear(la) = &layer.attn {
                let li = la.lin_idx;
                self.ops.conv1d_commit(
                    &self.compute_stream,
                    st.verify_qkv_raw[li].ptr(),
                    st.conv_states[li].ptr(),
                    accept_len,
                    c_dim,
                )?;
                self.ops.gdn_step(
                    &self.compute_stream,
                    st.verify_qkv_conv[li].ptr(),
                    st.verify_a[li].ptr(),
                    st.verify_b[li].ptr(),
                    la.a_log.ptr(),
                    la.dt_bias.ptr(),
                    st.gdn_states[li].ptr(),
                    st.gdn_states[li].ptr(),
                    0,
                    accept_len,
                    nh_k,
                    nh_v,
                )?;
            }
        }
        st.pos += accept_len;
        st.live_tokens.extend_from_slice(accepted_tokens);
        Ok(())
    }

    /// Prefill `prompt_tokens` leveraging exact prefix cache snapshots, returning `(first_logits, cached_tokens)`.
    pub fn prefill_cached(
        &mut self,
        st: &mut Qwen35MoeState,
        prompt_tokens: &[i32],
    ) -> Result<(Vec<f32>, usize), Box<dyn Error>> {
        if prompt_tokens.is_empty() {
            return Err("empty prompt_tokens".into());
        }
        if prompt_tokens.len() >= st.max_ctx {
            return Err(format!(
                "prompt length {} >= max_ctx {}",
                prompt_tokens.len(),
                st.max_ctx
            )
            .into());
        }

        // Check if current live state or any saved snapshot is an exact prefix of `prompt_tokens`
        let mut best_cached = 0usize;
        let mut best_snap: Option<usize> = None;
        let mut live_exact = false;

        if !st.live_tokens.is_empty()
            && st.live_tokens.len() <= prompt_tokens.len()
            && prompt_tokens.starts_with(&st.live_tokens)
        {
            best_cached = st.live_tokens.len();
            live_exact = true;
        }
        for (idx, snap) in st.snapshots.iter().enumerate() {
            if snap.tokens.len() > best_cached
                && snap.tokens.len() <= prompt_tokens.len()
                && prompt_tokens.starts_with(&snap.tokens)
            {
                best_cached = snap.tokens.len();
                best_snap = Some(idx);
                live_exact = false;
            }
        }

        let mut restored_logits = None;
        if let Some(si) = best_snap {
            let (rl, dr_ctx, dr_from) = st.restore_snapshot(&self.compute_stream, si)?;
            restored_logits = rl;
            if let Some(ref mut dr) = self.drafter {
                dr.reset(dr_from as i64);
                if !dr_ctx.is_empty() {
                    dr.ingest_saved_ctx_host(&self.compute_stream, &self.linear, &dr_ctx, dr_from)?;
                }
            }
        } else if !live_exact {
            st.reset(&self.compute_stream)?;
            if let Some(ref mut dr) = self.drafter {
                dr.reset(0);
            }
            best_cached = 0;
        }

        if best_cached == prompt_tokens.len() {
            if let Some(logits) = restored_logits {
                self.compute_stream.synchronize()?;
                return Ok((logits, best_cached));
            }
            st.reset(&self.compute_stream)?;
            if let Some(ref mut dr) = self.drafter {
                dr.reset(0);
            }
            best_cached = 0;
        }

        // Detect first `<|im_end|>\n` system-prompt boundary inside `prompt_tokens` so we can snapshot it
        // once and reuse it on EVERY future conversation with the same system prompt + tools!
        let mut sys_boundary: Option<usize> = None;
        if best_cached == 0 {
            if let Some(im_end_idx) = prompt_tokens.iter().position(|&t| t == 248_046) {
                let end = (im_end_idx + 1).min(prompt_tokens.len());
                if end >= 32 && end + 8 < prompt_tokens.len() {
                    sys_boundary = Some(end);
                }
            }
        }

        let has_dr = self.drafter.is_some();
        let mut off = best_cached;
        let vocab = self.cfg.vocab_size;
        while off < prompt_tokens.len() {
            let mut end = (off + st.max_chunk).min(prompt_tokens.len());
            let hit_sys_boundary = if let Some(sb) = sys_boundary {
                if off < sb && end >= sb {
                    end = sb;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            let is_last = end == prompt_tokens.len();
            let chunk_len = end - off;
            self.forward_chunk(
                st,
                &prompt_tokens[off..end],
                off,
                true,
                if is_last { 1 } else { 0 },
                has_dr,
            )?;
            if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                dr.ingest_taps(
                    &self.compute_stream,
                    &self.linear,
                    taps.ptr(),
                    chunk_len,
                    off,
                    Some(&mut st.drafter_ctx_log),
                )?;
            }
            st.pos = end;
            st.live_tokens.extend_from_slice(&prompt_tokens[off..end]);
            off = end;

            if hit_sys_boundary {
                self.compute_stream.synchronize()?;
                st.save_snapshot(&self.compute_stream, &self.cfg, None)?;
                sys_boundary = None;
            }
        }
        self.compute_stream.synchronize()?;
        let first_logits = st.h_logits.as_f32_mut()[..vocab].to_vec();
        // Save end-of-prompt snapshot for repeated queries / multi-turn tool continuation
        if prompt_tokens.len() >= 16 {
            st.save_snapshot(&self.compute_stream, &self.cfg, Some(first_logits.clone()))?;
        }
        Ok((first_logits, best_cached))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream(
        &mut self,
        st: &mut Qwen35MoeState,
        prompt_tokens: &[i32],
        max_tokens: usize,
        max_drafts: usize,
        conf_threshold: f64,
        temperature: f32,
        top_p: f32,
        seed: u64,
        _fwd_opts: ForwardOpts,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        let t_pf = Instant::now();
        let (first_logits, prefix_cached_tokens) = self.prefill_cached(st, prompt_tokens)?;
        let prefill_secs = t_pf.elapsed().as_secs_f64();

        let mut rng = if seed == 0 { 0x9E37_79B9_7F4A_7C15u64 } else { seed };
        let mut generated = Vec::with_capacity(max_tokens.min(4096));
        let mut finish_reason: &'static str = "length";

        let first_tok = sample_next_token(&first_logits, temperature, top_p, &mut rng);
        if self.cfg.is_stop(first_tok) {
            return Ok(GenerateResult {
                generated_tokens: generated,
                finish_reason: "stop",
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens,
                prefill_secs,
                decode_secs: 0.0,
                spec_stats: SpecDecodeStats::default(),
            });
        }
        generated.push(first_tok);
        if !on_token(first_tok) {
            return Ok(GenerateResult {
                generated_tokens: generated,
                finish_reason: "stop",
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens,
                prefill_secs,
                decode_secs: 0.0,
                spec_stats: SpecDecodeStats::default(),
            });
        }

        let t_dec = Instant::now();
        let mut cur_tok = first_tok;
        let vocab = self.cfg.vocab_size;
        let mut spec_stats = SpecDecodeStats::default();
        let use_dflash = self.drafter.is_some() && max_drafts > 0 && temperature <= 1e-5;

        if use_dflash {
            let block_size = self.drafter.as_ref().unwrap().cfg.block_size;
            let mask_id = self.drafter.as_ref().unwrap().cfg.mask_token_id;
            let d = self.cfg.hidden_size;

            while generated.len() < max_tokens && st.pos + 1 < st.max_ctx {
                let pos0 = st.pos;
                let max_room = (st.max_ctx - 1 - pos0).min(VERIFY_MAX_ROWS);
                let remain_gen = max_tokens - generated.len();
                let want_d = max_drafts
                    .min(block_size.saturating_sub(1))
                    .min(max_room.saturating_sub(1))
                    .min(remain_gen.saturating_sub(1));

                if want_d == 0 {
                    // Final single token
                    self.forward_chunk(st, &[cur_tok], pos0, true, 1, true)?;
                    if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                        dr.ingest_taps(
                            &self.compute_stream, &self.linear, taps.ptr(), 1, pos0,
                            Some(&mut st.drafter_ctx_log),
                        )?;
                    }
                    self.compute_stream.synchronize()?;
                    st.pos += 1;
                    st.live_tokens.push(cur_tok);
                    let next_tok = sample_next_token(&st.h_logits.as_f32_mut()[..vocab], 0.0, 1.0, &mut rng);
                    if self.cfg.is_stop(next_tok) {
                        finish_reason = "stop";
                    } else {
                        generated.push(next_tok);
                        let _ = on_token(next_tok);
                    }
                    break;
                }

                // 1. Propose `k` speculative tokens using DFlash v1 / DFlash2 drafter
                let t_dr = Instant::now();
                let drafts = {
                    let dr = self.drafter.as_mut().unwrap();
                    let embed = &self.embed;
                    let lm_head = &self.lm_head;
                    let lin = &self.linear;
                    let stream = &self.compute_stream;
                    dr.propose(
                        stream,
                        lin,
                        |toks, mask_ov, dst| embed.gather_bf16(toks, mask_id, mask_ov, dst),
                        |s, hn_ptr, logits_ptr, rows| {
                            lm_head.forward(lin, s, hn_ptr, d, logits_ptr, vocab, rows, true)
                        },
                        cur_tok,
                        pos0,
                        want_d,
                        conf_threshold,
                    )?
                };
                spec_stats.draft_secs += t_dr.elapsed().as_secs_f64();
                let k = drafts.len();
                let mut verify_toks = Vec::with_capacity(1 + k);
                verify_toks.push(cur_tok);
                verify_toks.extend_from_slice(&drafts);
                let m = verify_toks.len();

                // 2. Single parallel target verify pass (non-mutating on conv/GDN state!) + capture taps
                let t_ver = Instant::now();
                self.forward_chunk(st, &verify_toks, pos0, false, m, true)?;
                self.compute_stream.synchronize()?;
                spec_stats.verify_secs += t_ver.elapsed().as_secs_f64();

                // 3. Exact greedy verification loop
                let all_logits = &st.h_logits.as_f32_mut()[..m * vocab];
                let mut emitted = Vec::with_capacity(m);
                let mut accept_len = 0usize;
                let mut hit_stop_tok: Option<i32> = None;
                for i in 0..m {
                    let t_i = sample_next_token(&all_logits[i * vocab..(i + 1) * vocab], 0.0, 1.0, &mut rng);
                    accept_len = i + 1;
                    if self.cfg.is_stop(t_i) {
                        hit_stop_tok = Some(t_i);
                        break;
                    }
                    emitted.push(t_i);
                    if i >= k || t_i != drafts[i] {
                        break;
                    }
                }

                // 4. Commit ONLY accepted prefix `[0..accept_len)` to GDN/conv state + drafter KV rings
                let t_com = Instant::now();
                self.commit_verify(st, &verify_toks[..accept_len])?;
                if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                    dr.ingest_taps(
                        &self.compute_stream,
                        &self.linear,
                        taps.ptr(),
                        accept_len,
                        pos0,
                        Some(&mut st.drafter_ctx_log),
                    )?;
                }
                spec_stats.commit_secs += t_com.elapsed().as_secs_f64();

                spec_stats.rounds += 1;
                spec_stats.total_drafted += k;
                spec_stats.total_accepted += accept_len.saturating_sub(1);

                // 5. Stream emitted tokens
                let mut aborted = false;
                for &tok in &emitted {
                    if generated.len() >= max_tokens {
                        break;
                    }
                    generated.push(tok);
                    cur_tok = tok;
                    if !on_token(tok) {
                        finish_reason = "stop";
                        aborted = true;
                        break;
                    }
                }
                if aborted {
                    break;
                }
                if let Some(eos_tok) = hit_stop_tok {
                    if eos_tok == 248_046 && st.pos + 1 < st.max_ctx {
                        let p_eos = st.pos;
                        let _ = self.forward_chunk(st, &[eos_tok], p_eos, true, 0, true);
                        if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                            let _ = dr.ingest_taps(
                                &self.compute_stream, &self.linear, taps.ptr(), 1, p_eos,
                                Some(&mut st.drafter_ctx_log),
                            );
                        }
                        let _ = self.compute_stream.synchronize();
                        st.pos += 1;
                        st.live_tokens.push(eos_tok);
                    }
                    finish_reason = "stop";
                    break;
                }
            }
            self.compute_stream.synchronize()?;
        } else {
            let has_dr = self.drafter.is_some();
            while generated.len() < max_tokens && st.pos + 1 < st.max_ctx {
                let pos0 = st.pos;
                self.forward_chunk(st, &[cur_tok], pos0, true, 1, has_dr)?;
                if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                    dr.ingest_taps(
                        &self.compute_stream, &self.linear, taps.ptr(), 1, pos0,
                        Some(&mut st.drafter_ctx_log),
                    )?;
                }
                self.compute_stream.synchronize()?;
                st.pos += 1;
                st.live_tokens.push(cur_tok);

                let logits = &st.h_logits.as_f32_mut()[..vocab];
                let next_tok = sample_next_token(logits, temperature, top_p, &mut rng);
                if self.cfg.is_stop(next_tok) {
                    if next_tok == 248_046 && st.pos + 1 < st.max_ctx {
                        let p_eos = st.pos;
                        let _ = self.forward_chunk(st, &[next_tok], p_eos, true, 0, has_dr);
                        if let (Some(dr), Some(taps)) = (&mut self.drafter, &st.taps_bf16) {
                            let _ = dr.ingest_taps(
                                &self.compute_stream, &self.linear, taps.ptr(), 1, p_eos,
                                Some(&mut st.drafter_ctx_log),
                            );
                        }
                        let _ = self.compute_stream.synchronize();
                        st.pos += 1;
                        st.live_tokens.push(next_tok);
                    }
                    finish_reason = "stop";
                    break;
                }
                generated.push(next_tok);
                cur_tok = next_tok;
                if !on_token(next_tok) {
                    finish_reason = "stop";
                    break;
                }
            }
        }
        let decode_secs = t_dec.elapsed().as_secs_f64();

        Ok(GenerateResult {
            generated_tokens: generated,
            finish_reason,
            prompt_tokens: prompt_tokens.len(),
            prefix_cached_tokens,
            prefill_secs,
            decode_secs,
            spec_stats,
        })
    }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn sample_next_token(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> i32 {
    if temperature <= 1e-5 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as i32;
    }

    let inv_t = 1.0f32 / temperature;
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(256);
    let mut sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let s = (v - max_v) * inv_t;
        if s > -16.0 {
            let p = s.exp();
            cands.push((i, p));
            sum += p as f64;
        }
    }
    if cands.is_empty() || sum <= 0.0 {
        return 0;
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let cutoff = (top_p.clamp(0.01, 1.0) as f64) * sum;
    let mut kept = 0usize;
    let mut cum = 0.0f64;
    for &(_, p) in &cands {
        cum += p as f64;
        kept += 1;
        if cum >= cutoff {
            break;
        }
    }
    let u = ((xorshift64(rng) >> 11) as f64) / ((1u64 << 53) as f64) * cum;
    let mut acc = 0.0f64;
    for &(idx, p) in &cands[..kept] {
        acc += p as f64;
        if acc >= u {
            return idx as i32;
        }
    }
    cands[kept - 1].0 as i32
}

/// Unified [`InferenceEngine`] wrapper owning both `Qwen35MoeModel` and `Qwen35MoeState`.
pub struct Qwen35MoeEngine {
    pub model: Qwen35MoeModel,
    pub state: Qwen35MoeState,
}

impl Qwen35MoeEngine {
    pub fn load(
        ctx: &Arc<CudaContext>,
        ckpt_dir: &Path,
        pack_path: &Path,
        opts: &LoadOptions,
    ) -> Result<Self, Box<dyn Error>> {
        let (model, state) = Qwen35MoeModel::load(ctx, ckpt_dir, pack_path, opts)?;
        Ok(Self { model, state })
    }
}

impl InferenceEngine for Qwen35MoeEngine {
    fn arch(&self) -> ModelArch {
        ModelArch::Qwen35Moe
    }

    fn chat_template(&self) -> ChatTemplateKind {
        ChatTemplateKind::ChatMl
    }

    fn load_summary(&self) -> &LoadSummary {
        &self.model.load_summary
    }

    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }

    fn has_drafter(&self) -> bool {
        self.model.drafter.is_some()
    }

    fn pool_stats(&self) -> PoolStats {
        self.model.pool.stats
    }

    fn health(&self) -> EngineHealth {
        let ls = &self.model.load_summary;
        EngineHealth {
            arch: self.arch().as_str(),
            drafter: self.model.drafter.is_some(),
            max_ctx: self.state.max_ctx,
            vram_slots: ls.vram_slots,
            ram_slots: ls.ram_slots,
            vram_am_pinned: self.model.pool.vram_cache.protected_count(),
            ram_am_pinned: self.model.pool.ram_cache.protected_count(),
        }
    }

    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((248_068, 248_069))
    }

    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult, Box<dyn Error>> {
        self.model.generate_stream(
            &mut self.state,
            req.prompt_tokens,
            req.max_tokens,
            req.max_drafts,
            req.conf_threshold,
            req.temperature,
            req.top_p,
            req.seed,
            req.fwd_opts,
            on_token,
        )
    }
}
