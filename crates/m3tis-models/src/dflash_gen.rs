//! Clean-room runtime-parameterized DFlash v1 (`35B`, `397B`) and DFlash2 (`27B`, `122B`) speculative drafter
//! (algorithm after z-lab/dflash, MIT).
//!
//! Dynamically parameterized from `config.json`:
//! - Arbitrary `hidden_size` (`2048`/`3072`/`4096`/`5120`), `intermediate_size`, `num_hidden_layers` (`5`/`6`)
//! - Supports `Q_DIM != D` (e.g. `QH=32, HD=128 -> Q_DIM=4096` with `D=2048`/`3072`/`5120`!)
//! - Per-layer `sliding_attention` (`win=4096` or `2048`) and `full_attention` KV rings
//! - Auto-detects DFlash2 dynamic 2-tap grouped convs + host-RAM bigram candidate selector (`27B-DFlash2`, `122B-DFlash2`)
//! - Auto-loads optional `mask_embedding.safetensors` for exact mask-token embeddings
//! - Shares target's `embed_tokens` and `lm_head` (zero duplicate embedding/head VRAM!)

use crate::muse_glimmer::weights::{load_fq4_stacked, load_fq4_weight};
use crate::weight_cache::{
    compute_weight_fingerprint, is_cache_data_error, WeightCacheReader, WeightCacheStore,
    WeightCacheWriter,
};
use m3tis_cuda::dflash_gen::DFlashGenKernels;
use m3tis_cuda::linear::{LinearKernels, Q3Weight, Q4Weight};
use m3tis_cuda::muse_glimmer::{Fq4Weight, MuseGlimmerKernels};
use m3tis_cuda::{CuDevicePtr, CudaContext, CudaGraphExec, DeviceBuf, Event, PinnedHostBuf, Stream};
use m3tis_format::exl3_ref::{f16_to_f32, f32_to_bf16};
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::safetensors::{fast_digest_bytes, SafetensorsIndex};
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const TOPK: usize = 16;

#[derive(Debug, Clone)]
pub struct DFlashGenConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub target_layer_ids: Vec<usize>,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub final_logit_softcapping: Option<f32>,
    pub selector_softcap_after_correction: bool,
    pub layer_sliding_windows: Vec<usize>, // 0 = full attention
    pub layer_is_causal: Vec<bool>,        // per-layer block causality (z-lab/dflash semantics)
    pub is_dflash2: bool,
    pub config_digest: u64,
}

/// Returns true if `dir/config.json` describes a standalone DFlash v1 / DFlash2 draft model.
pub fn is_dflash_dir(dir: &Path) -> bool {
    let Ok(raw) = fs::read(dir.join("config.json")) else {
        return false;
    };
    let Ok(root) = parse_json(&raw) else {
        return false;
    };
    if root.get("dflash_config").is_some_and(|v| !matches!(v, JsonVal::Null)) {
        return true;
    }
    root.get("architectures")
        .and_then(JsonVal::as_arr)
        .is_some_and(|arr| {
            arr.iter().any(|v| {
                v.as_str()
                    .is_some_and(|s| s.contains("DFlash"))
            })
        })
}

impl DFlashGenConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, Box<dyn Error>> {
        let raw = fs::read(dir.join("config.json"))?;
        let config_digest = fast_digest_bytes(0xcbf2_9ce4_8422_2325, &raw);
        let root = parse_json(&raw)?;
        let dfc = root.get("dflash_config").unwrap_or(&root);

        let get_u = |obj: &JsonVal, k: &str, def: usize| -> usize {
            obj.get_i64(k).map(|v| v as usize).unwrap_or(def)
        };
        let get_f = |obj: &JsonVal, k: &str, def: f32| -> f32 {
            obj.get_f64(k).map(|v| v as f32).unwrap_or(def)
        };

        let num_layers = get_u(&root, "num_hidden_layers", 6);
        let hidden_size = get_u(&root, "hidden_size", 2048);
        let intermediate_size = get_u(&root, "intermediate_size", hidden_size * 3);
        let num_attention_heads = get_u(&root, "num_attention_heads", 32);
        let num_key_value_heads = get_u(&root, "num_key_value_heads", 8);
        let head_dim = get_u(&root, "head_dim", 128);
        let vocab_size = get_u(&root, "vocab_size", 248_320);
        let rms_norm_eps = get_f(&root, "rms_norm_eps", 1e-6);
        let rope_theta = root
            .get("rope_parameters")
            .and_then(|rp| rp.get_f64("rope_theta"))
            .map(|v| v as f32)
            .unwrap_or_else(|| get_f(&root, "rope_theta", 10_000_000.0));
        let block_size = get_u(dfc, "block_size", 16);
        let mask_token_id = dfc.get_i64("mask_token_id").unwrap_or(248_077) as i32;
        let conv_group_size = get_u(dfc, "conv_group_size", 16);
        let selector_rank = get_u(dfc, "selector_rank", 256);
        let final_logit_softcapping = dfc
            .get_f64("final_logit_softcapping")
            .or_else(|| root.get_f64("final_logit_softcapping"))
            .map(|v| v as f32)
            .filter(|&v| v > 0.0);
        let selector_softcap_after_correction = match dfc.get_str("selector_softcap_mode") {
            Some("after_correction") => true,
            Some("before_correction") | None => false,
            Some(other) => {
                return Err(format!("unsupported dflash selector_softcap_mode '{other}'").into());
            }
        };

        let target_layer_ids: Vec<usize> = dfc
            .get("target_layer_ids")
            .and_then(JsonVal::as_arr)
            .map(|arr| {
                arr.iter()
                    .filter_map(JsonVal::as_i64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();
        if target_layer_ids.is_empty() {
            return Err("dflash config.json missing dflash_config.target_layer_ids".into());
        }

        let sliding_win = get_u(&root, "sliding_window", 4096);
        let explicit_is_causal: Option<bool> = root.get("is_causal").and_then(|v| match v {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        });
        let layer_types: Vec<&str> = if let Some(arr) = root.get("layer_types").and_then(JsonVal::as_arr) {
            arr.iter()
                .map(|v| v.as_str().unwrap_or("full_attention"))
                .collect()
        } else {
            vec!["full_attention"; num_layers]
        };
        let layer_sliding_windows: Vec<usize> = layer_types
            .iter()
            .map(|&lt| if lt == "sliding_attention" { sliding_win } else { 0 })
            .collect();
        // Exact z-lab/dflash rule: if `is_causal` is absent, sliding_attention layers are causal and full_attention layers are bidirectional.
        let layer_is_causal: Vec<bool> = layer_types
            .iter()
            .map(|&lt| explicit_is_causal.unwrap_or(lt == "sliding_attention"))
            .collect();

        let is_dflash2 = root
            .get("architectures")
            .and_then(JsonVal::as_arr)
            .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("DFlash2DraftModel")));

        if head_dim != 128 {
            return Err(format!("unsupported drafter head_dim={head_dim} (expected 128)").into());
        }

        Ok(Self {
            num_layers,
            hidden_size,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            block_size,
            mask_token_id,
            target_layer_ids,
            conv_group_size,
            selector_rank,
            final_logit_softcapping,
            selector_softcap_after_correction,
            layer_sliding_windows,
            layer_is_causal,
            is_dflash2,
            config_digest,
        })
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn tap_slot(&self, target_layer: usize) -> Option<usize> {
        self.target_layer_ids.iter().position(|&id| id == target_layer)
    }
}

enum DfLinear {
    Q4(Q4Weight),
    Q3(Q3Weight),
    Fq4(Fq4Weight),
    Bf16 { buf: DeviceBuf, n: usize, k: usize },
}

impl DfLinear {
    fn vram_bytes(&self) -> usize {
        match self {
            DfLinear::Q4(q) => q.vram_bytes(),
            DfLinear::Q3(q) => q.vram_bytes(),
            DfLinear::Fq4(q) => q.vram_bytes(),
            DfLinear::Bf16 { buf, .. } => buf.len(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        lin: &LinearKernels,
        mg: Option<&MuseGlimmerKernels>,
        stream: &Stream,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> m3tis_cuda::Result<()> {
        match self {
            DfLinear::Q4(q) => {
                lin.linear_q4(stream, x_ptr, x_stride, q, out_ptr, out_stride, rows, out_f32)
            }
            DfLinear::Q3(q) => {
                lin.linear_q3(stream, x_ptr, x_stride, q, out_ptr, out_stride, rows, out_f32)
            }
            DfLinear::Fq4(q) => mg
                .expect("MuseGlimmerKernels must be loaded for DfLinear::Fq4")
                .fq4_linear_w4a16(
                    stream, x_ptr, x_stride, q, out_ptr, out_stride, rows, 0, q.n, out_f32, 1.0, 0.0,
                ),
            DfLinear::Bf16 { buf, n, k } => lin.linear_bf16(
                stream,
                x_ptr,
                x_stride,
                buf.ptr(),
                out_ptr,
                out_stride,
                rows,
                *n,
                *k,
                out_f32,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_row_slice(
        &self,
        lin: &LinearKernels,
        mg: Option<&MuseGlimmerKernels>,
        stream: &Stream,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        row_off: usize,
        n_slice: usize,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> m3tis_cuda::Result<()> {
        match self {
            DfLinear::Q4(q) => lin.linear_q4_row_slice(
                stream, x_ptr, x_stride, q, row_off, n_slice, out_ptr, out_stride, rows, out_f32,
            ),
            DfLinear::Q3(q) => lin.linear_q3_row_slice(
                stream, x_ptr, x_stride, q, row_off, n_slice, out_ptr, out_stride, rows, out_f32,
            ),
            DfLinear::Fq4(q) => mg
                .expect("MuseGlimmerKernels must be loaded for DfLinear::Fq4")
                .fq4_linear_w4a16(
                    stream, x_ptr, x_stride, q, out_ptr, out_stride, rows, row_off, n_slice, out_f32, 1.0, 0.0,
                ),
            DfLinear::Bf16 { buf, k, .. } => lin.linear_bf16(
                stream,
                x_ptr,
                x_stride,
                buf.at(row_off * *k * 2),
                out_ptr,
                out_stride,
                rows,
                n_slice,
                *k,
                out_f32,
            ),
        }
    }
}

struct DfConvWeights {
    a_base: DeviceBuf, // [2, 2, D] bf16
    m_base: DeviceBuf, // [2, 2, D] bf16
    a_proj: DfLinear,  // [4 * (D / group), D]
    m_proj: DfLinear,  // [4 * (D / group), D]
}

struct DfSelector {
    rank: usize,
    hproj: DeviceBuf,    // [rank, D] bf16
    pred_book: Vec<u16>, // [vocab, rank] bf16 (Host RAM)
    succ_book: Vec<u16>, // [vocab, rank] bf16 (Host RAM)
    g_dev: DeviceBuf,    // [block - 1, rank] f32
    h_g: PinnedHostBuf,  // [block - 1, rank] f32
}

struct DfLayer {
    in_norm: DeviceBuf,
    post_norm: DeviceBuf,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    conv: Option<DfConvWeights>,
    qkv_proj: DfLinear,     // stacked [q; k; v] [q_dim + 2*kv_dim, D]
    o_proj: DfLinear,
    gate_up_proj: DfLinear, // fused [gate; up] [2*FF, D]
    down_proj: DfLinear,
    ring_k: DeviceBuf, // [ring_cap, kv_dim] bf16
    ring_v: DeviceBuf, // [ring_cap, kv_dim] bf16
    ring_cap: usize,
    sliding_win: usize,
    is_causal: bool,
}

pub struct DFlashGenDrafter {
    pub cfg: DFlashGenConfig,
    kernels: DFlashGenKernels,
    mg_kernels: Option<MuseGlimmerKernels>,
    fc: DfLinear,
    hnorm: DeviceBuf,
    norm: DeviceBuf,
    layers: Vec<DfLayer>,
    selector: Option<DfSelector>,
    pub mask_embedding_bf16: Option<Vec<u16>>,
    pub from_pos: i64,
    valid_vocab_size: usize,
    max_ingest: usize,
    min_ring_cap: usize,
    graphs_enabled: bool,
    // Context ingest scratch
    c1: DeviceBuf,              // [max_ingest, D] bf16
    ctx: DeviceBuf,             // [max_ingest, D] bf16
    ckv: DeviceBuf,             // [max_ingest, 2 * kv_dim] bf16 (stacked [K; V])
    h_ctx_stage: PinnedHostBuf, // [max_ingest, D] bf16 (async pinned staging -> zero sync stalls!)
    pending_ctx_rows: usize,
    ingest_done: Event,
    ingest_done_pending: bool,
    d_ingest_ctrl: DeviceBuf,   // [4] i64: [pos0, 0, 0, 0]
    h_ingest_ctrl: PinnedHostBuf,
    ingest_graphs: HashMap<(usize, CuDevicePtr), CudaGraphExec>,
    // Block pass scratch (M = block_size)
    h_emb: PinnedHostBuf, // [M, D] bf16
    x: DeviceBuf,         // [M, D] bf16
    y: DeviceBuf,         // [M, D] bf16
    y2: DeviceBuf,        // [M, D] bf16
    dyn_w: Option<DeviceBuf>, // [M, 4 * groups] bf16 (DFlash2 only)
    qkv_buf: DeviceBuf,   // [M, q_dim + 2 * kv_dim] bf16 (stacked [Q; K; V])
    q: DeviceBuf,         // [M, q_dim] bf16 (post-RoPE contiguous Q)
    kb: DeviceBuf,        // [M, kv_dim] bf16 (post-RoPE contiguous K)
    att: DeviceBuf,       // [M, q_dim] bf16
    a_buf: DeviceBuf,     // [M, D] bf16
    mlp_gu: DeviceBuf,    // [M, 2 * FF] bf16
    mlp_act: DeviceBuf,   // [M, FF] bf16
    hn: DeviceBuf,        // [M, D] bf16
    logits: DeviceBuf,    // [M - 1, vocab] f32
    pm: DeviceBuf,        // [M, qh, 16] f32
    pl: DeviceBuf,        // [M, qh, 16] f32
    pacc: DeviceBuf,      // [M, qh, 16, 128] f32
    pv: DeviceBuf,        // [M - 1, 64, 16] f32
    pi: DeviceBuf,        // [M - 1, 64, 16] i32
    d_top_ids: DeviceBuf, // [M - 1, 16] i32
    d_top_vals: DeviceBuf,// [M - 1, 16] f32
    h_top_ids: PinnedHostBuf,  // [M - 1, 16] i32
    h_top_vals: PinnedHostBuf, // [M - 1, 16] f32
    d_propose_ctrl: DeviceBuf, // [4] i64: [pos, from_pos, 0, 0]
    h_propose_ctrl: PinnedHostBuf,
    propose_graphs: HashMap<(usize, u8), CudaGraphExec>,
    pub vram_bytes: usize,
    pub load_secs: f64,
    pub pack_mode: u8,
    pub content_digest: u64,
}

fn to_bf16_vec(raw: &[u8], dtype: &str) -> Result<Vec<u16>, Box<dyn Error>> {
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
        other => Err(format!("unsupported drafter dtype: {other}").into()),
    }
}

fn load_bf16_buf(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    name: &str,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let loc = st.get(name)?;
    let raw = st.read_vec(name)?;
    let bf16 = to_bf16_vec(&raw, &loc.dtype)?;
    let d = ctx.alloc_device(bf16.len() * 2)?;
    unsafe {
        stream.htod_async(d.ptr(), bf16.as_ptr() as *const u8, bf16.len() * 2)?;
    }
    stream.synchronize()?;
    Ok(d)
}

fn load_linear(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    lin: &LinearKernels,
    st: &SafetensorsIndex,
    name: &str,
    pack_q4: bool,
    pack_q3: bool,
) -> Result<DfLinear, Box<dyn Error>> {
    let loc = st.get(name)?;
    let n = loc.shape[0];
    let k = loc.shape[1];
    let raw = st.read_vec(name)?;
    let bf16 = to_bf16_vec(&raw, &loc.dtype)?;
    let d_bf16 = ctx.alloc_device(bf16.len() * 2)?;
    unsafe {
        stream.htod_async(d_bf16.ptr(), bf16.as_ptr() as *const u8, bf16.len() * 2)?;
    }
    if pack_q3 && k % 64 == 0 {
        let q3 = lin.pack_bf16_to_q3(ctx, stream, d_bf16.ptr(), n, k)?;
        stream.synchronize()?;
        Ok(DfLinear::Q3(q3))
    } else if pack_q4 && k % 64 == 0 {
        let q4 = lin.pack_bf16_to_q4(ctx, stream, d_bf16.ptr(), n, k)?;
        stream.synchronize()?;
        Ok(DfLinear::Q4(q4))
    } else {
        stream.synchronize()?;
        Ok(DfLinear::Bf16 { buf: d_bf16, n, k })
    }
}

fn load_fused_stacked(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    lin: &LinearKernels,
    st: &SafetensorsIndex,
    names: &[&str],
    pack_q4: bool,
    pack_q3: bool,
) -> Result<DfLinear, Box<dyn Error>> {
    let mut n = 0usize;
    let mut k = 0usize;
    let mut fused = Vec::new();
    for &name in names {
        let loc = st.get(name)?;
        n += loc.shape[0];
        if k == 0 {
            k = loc.shape[1];
        } else {
            assert_eq!(k, loc.shape[1], "stacked weight K mismatch for {name}");
        }
        let bf16 = to_bf16_vec(&st.read_vec(name)?, &loc.dtype)?;
        fused.extend_from_slice(&bf16);
    }
    let d_bf16 = ctx.alloc_device(fused.len() * 2)?;
    unsafe {
        stream.htod_async(d_bf16.ptr(), fused.as_ptr() as *const u8, fused.len() * 2)?;
    }
    if pack_q3 && k % 64 == 0 {
        let q3 = lin.pack_bf16_to_q3(ctx, stream, d_bf16.ptr(), n, k)?;
        stream.synchronize()?;
        Ok(DfLinear::Q3(q3))
    } else if pack_q4 && k % 64 == 0 {
        let q4 = lin.pack_bf16_to_q4(ctx, stream, d_bf16.ptr(), n, k)?;
        stream.synchronize()?;
        Ok(DfLinear::Q4(q4))
    } else {
        stream.synchronize()?;
        Ok(DfLinear::Bf16 { buf: d_bf16, n, k })
    }
}

fn write_df_linear(
    w: &mut WeightCacheWriter<'_>,
    stream: &Stream,
    key: &str,
    lin: &DfLinear,
) -> Result<(), Box<dyn Error>> {
    match lin {
        DfLinear::Q4(q) => w.write_q4(stream, key, q),
        DfLinear::Q3(q) => w.write_q3(stream, key, q),
        DfLinear::Fq4(_) => Err("fractional_q4 drafter weights are loaded directly without cache".into()),
        DfLinear::Bf16 { buf, .. } => w.write_raw_buf(stream, key, buf),
    }
}

fn read_df_linear(
    r: &mut WeightCacheReader,
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    key: &str,
    n: usize,
    k: usize,
    pack_q4: bool,
    pack_q3: bool,
) -> Result<DfLinear, Box<dyn Error>> {
    if pack_q3 && k % 64 == 0 {
        Ok(DfLinear::Q3(r.read_q3(ctx, stream, key, n, k)?))
    } else if pack_q4 && k % 64 == 0 {
        Ok(DfLinear::Q4(r.read_q4(ctx, stream, key, n, k)?))
    } else {
        let buf = r.read_raw_buf(ctx, stream, key, Some(n * k * 2))?;
        Ok(DfLinear::Bf16 { buf, n, k })
    }
}

#[allow(clippy::too_many_arguments)]
fn save_dflash_gen_to_cache(
    w: &mut WeightCacheWriter<'_>,
    stream: &Stream,
    fc: &DfLinear,
    hnorm: &DeviceBuf,
    norm: &DeviceBuf,
    layers: &[DfLayer],
    hproj: Option<&DeviceBuf>,
) -> Result<(), Box<dyn Error>> {
    write_df_linear(w, stream, "fc", fc)?;
    w.write_raw_buf(stream, "hnorm", hnorm)?;
    w.write_raw_buf(stream, "norm", norm)?;
    for (l, layer) in layers.iter().enumerate() {
        let lp = format!("l{l}");
        w.write_raw_buf(stream, &format!("{lp}.in_norm"), &layer.in_norm)?;
        w.write_raw_buf(stream, &format!("{lp}.post_norm"), &layer.post_norm)?;
        w.write_raw_buf(stream, &format!("{lp}.q_norm"), &layer.q_norm)?;
        w.write_raw_buf(stream, &format!("{lp}.k_norm"), &layer.k_norm)?;
        if let Some(ref c) = layer.conv {
            w.write_raw_buf(stream, &format!("{lp}.a_base"), &c.a_base)?;
            w.write_raw_buf(stream, &format!("{lp}.m_base"), &c.m_base)?;
            write_df_linear(w, stream, &format!("{lp}.a_proj"), &c.a_proj)?;
            write_df_linear(w, stream, &format!("{lp}.m_proj"), &c.m_proj)?;
        }
        write_df_linear(w, stream, &format!("{lp}.qkv_proj"), &layer.qkv_proj)?;
        write_df_linear(w, stream, &format!("{lp}.o_proj"), &layer.o_proj)?;
        write_df_linear(w, stream, &format!("{lp}.gate_up_proj"), &layer.gate_up_proj)?;
        write_df_linear(w, stream, &format!("{lp}.down_proj"), &layer.down_proj)?;
    }
    if let Some(hp) = hproj {
        w.write_raw_buf(stream, "selector.hproj", hp)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn try_load_dflash_gen_from_cache(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    cfg: &DFlashGenConfig,
    has_conv: bool,
    has_selector: bool,
    pack_q4: bool,
    pack_q3: bool,
    max_ctx: usize,
    r: &mut WeightCacheReader,
) -> Result<(DfLinear, DeviceBuf, DeviceBuf, Vec<DfLayer>, Option<DeviceBuf>, usize), Box<dyn Error>> {
    let d = cfg.hidden_size;
    let ff = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();

    let fc_loc = st.get("fc.weight")?;
    let fc = read_df_linear(r, ctx, stream, "fc", fc_loc.shape[0], fc_loc.shape[1], pack_q4, pack_q3)?;
    let hnorm = r.read_raw_buf(ctx, stream, "hnorm", Some(d * 2))?;
    let norm = r.read_raw_buf(ctx, stream, "norm", Some(d * 2))?;
    let mut vram = fc.vram_bytes() + hnorm.len() + norm.len();

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let lp = format!("l{l}");
        let sp = format!("layers.{l}");
        let in_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.in_norm"), Some(d * 2))?;
        let post_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.post_norm"), Some(d * 2))?;
        let q_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.q_norm"), Some(cfg.head_dim * 2))?;
        let k_norm = r.read_raw_buf(ctx, stream, &format!("{lp}.k_norm"), Some(cfg.head_dim * 2))?;

        let conv = if has_conv {
            let a_base = r.read_raw_buf(ctx, stream, &format!("{lp}.a_base"), Some(4 * d * 2))?;
            let m_base = r.read_raw_buf(ctx, stream, &format!("{lp}.m_base"), Some(4 * d * 2))?;
            let al = st.get(&format!("{sp}.attention_conv.kernel_projection.weight"))?;
            let ml = st.get(&format!("{sp}.mlp_conv.kernel_projection.weight"))?;
            let a_proj = read_df_linear(
                r, ctx, stream, &format!("{lp}.a_proj"), al.shape[0], al.shape[1], pack_q4, pack_q3,
            )?;
            let m_proj = read_df_linear(
                r, ctx, stream, &format!("{lp}.m_proj"), ml.shape[0], ml.shape[1], pack_q4, pack_q3,
            )?;
            vram += a_base.len() + m_base.len() + a_proj.vram_bytes() + m_proj.vram_bytes();
            Some(DfConvWeights {
                a_base,
                m_base,
                a_proj,
                m_proj,
            })
        } else {
            None
        };

        let qkv_proj = read_df_linear(
            r, ctx, stream, &format!("{lp}.qkv_proj"), q_dim + 2 * kv_dim, d, pack_q4, pack_q3,
        )?;
        let o_proj = read_df_linear(
            r, ctx, stream, &format!("{lp}.o_proj"), d, q_dim, pack_q4, pack_q3,
        )?;
        let gate_up_proj = read_df_linear(
            r, ctx, stream, &format!("{lp}.gate_up_proj"), 2 * ff, d, pack_q4, pack_q3,
        )?;
        let down_proj = read_df_linear(
            r, ctx, stream, &format!("{lp}.down_proj"), d, ff, pack_q4, pack_q3,
        )?;

        let sliding_win = cfg.layer_sliding_windows[l];
        let is_causal = cfg.layer_is_causal[l];
        let ring_cap = if sliding_win > 0 {
            sliding_win
        } else {
            max_ctx.min(16_384).max(4096)
        };
        let ring_k = ctx.alloc_device(ring_cap * kv_dim * 2)?;
        let ring_v = ctx.alloc_device(ring_cap * kv_dim * 2)?;
        vram += in_norm.len()
            + post_norm.len()
            + q_norm.len()
            + k_norm.len()
            + qkv_proj.vram_bytes()
            + o_proj.vram_bytes()
            + gate_up_proj.vram_bytes()
            + down_proj.vram_bytes()
            + ring_k.len()
            + ring_v.len();

        layers.push(DfLayer {
            in_norm,
            post_norm,
            q_norm,
            k_norm,
            conv,
            qkv_proj,
            o_proj,
            gate_up_proj,
            down_proj,
            ring_k,
            ring_v,
            ring_cap,
            sliding_win,
            is_causal,
        });
    }

    let hproj = if has_selector {
        let hp = r.read_raw_buf(ctx, stream, "selector.hproj", Some(cfg.selector_rank * d * 2))?;
        vram += hp.len();
        Some(hp)
    } else {
        None
    };

    Ok((fc, hnorm, norm, layers, hproj, vram))
}

impl DFlashGenDrafter {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        lin: &LinearKernels,
        drafter_dir: &Path,
        pack_q4: bool,
        pack_q3: bool,
        max_ctx: usize,
        max_ingest: usize,
        weight_cache_dir: Option<&Path>,
        weight_cache_max_gib: f64,
    ) -> Result<Self, Box<dyn Error>> {
        let t0 = Instant::now();
        let cfg = DFlashGenConfig::from_dir(drafter_dir)?;
        let kernels = DFlashGenKernels::load(ctx)?;
        let mut st = SafetensorsIndex::open_dir(drafter_dir)?;
        st.enable_content_digest();
        let is_fq4 = st.tensors.contains_key("fc.weight_packed");
        let mg_kernels = if is_fq4 {
            Some(MuseGlimmerKernels::load(ctx)?)
        } else {
            None
        };
        let pack_mode: u8 = if is_fq4 {
            3
        } else if pack_q3 {
            2
        } else if pack_q4 {
            1
        } else {
            0
        };

        let d = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let qh = cfg.num_attention_heads;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let block = cfg.block_size;
        let n_draft_max = block.saturating_sub(1).max(1);

        // Optional exact mask_embedding.safetensors (e.g. Ornith-1.5-122B-DFlash2)
        let st_meta_pre_mask = if weight_cache_dir.is_some() {
            st.shards_meta_digest().ok()
        } else {
            None
        };
        let mask_embedding_bf16 = {
            let mp = drafter_dir.join("mask_embedding.safetensors");
            if mp.exists() {
                // Deterministically select the tensor inside mask_embedding.safetensors
                let mut found = None;
                let mut mask_names: Vec<&String> = st
                    .tensors
                    .iter()
                    .filter(|(_, loc)| {
                        st.shards[loc.shard_idx].file_name().and_then(|s| s.to_str())
                            == Some("mask_embedding.safetensors")
                    })
                    .map(|(name, _)| name)
                    .collect();
                mask_names.sort();
                for name in mask_names {
                    let loc = &st.tensors[name];
                    let raw = st.read_vec(name)?;
                    let bf = to_bf16_vec(&raw, &loc.dtype)?;
                    if bf.len() == d {
                        found = Some(bf);
                        break;
                    }
                }
                found
            } else {
                None
            }
        };
        let raw_digest_after_mask = st.raw_read_digest();

        let has_conv = st.tensors.contains_key("layers.0.attention_conv.base_kernel");
        let has_selector = st.tensors.contains_key("candidate_selector.hidden_projection.weight");

        let mut wgt_st_meta: Option<u64> = None;
        let wgt_store: Option<WeightCacheStore> = if !is_fq4 {
            if let Some(wdir) = weight_cache_dir {
                match st.shards_meta_digest() {
                    Ok(st_meta) if st_meta_pre_mask == Some(st_meta) => {
                        wgt_st_meta = Some(st_meta);
                        let fp = compute_weight_fingerprint(&[
                            b"dflash_gen",
                            &cfg.config_digest.to_le_bytes(),
                            &st_meta.to_le_bytes(),
                            &raw_digest_after_mask.to_le_bytes(),
                            &[pack_mode, u8::from(has_conv), u8::from(has_selector)],
                        ]);
                        match WeightCacheStore::open(wdir, "dflash_gen", fp, weight_cache_max_gib) {
                            Ok(store) => store,
                            Err(e) => {
                                eprintln!("[weight-cache] warning: could not open {}: {e}", wdir.display());
                                None
                            }
                        }
                    }
                    Ok(_) => {
                        eprintln!("[weight-cache] warning: drafter shards changed during mask load; skipping cache");
                        None
                    }
                    Err(e) => {
                        eprintln!("[weight-cache] warning: drafter fingerprint failed ({e}); skipping cache");
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let cached = if let Some(ref store) = wgt_store {
            let t_wc = Instant::now();
            match store.open_reader(ctx) {
                Ok(Some(mut reader)) => {
                    let hdr = reader.header();
                    let flen = reader.file_len();
                    let (rdev, rino) = reader.file_identity();
                    let load_res = try_load_dflash_gen_from_cache(
                        ctx, stream, &st, &cfg, has_conv, has_selector, pack_q4, pack_q3, max_ctx, &mut reader,
                    )
                    .and_then(|res| {
                        reader.finish_verify(stream)?;
                        Ok(res)
                    });
                    match load_res {
                        Ok((fc, hnorm, norm, layers, hproj, vram)) => {
                            eprintln!(
                                "[weight-cache] HIT {} ({:.1} MiB in {:.2}s)",
                                store.filename(),
                                flen as f64 / (1024.0 * 1024.0),
                                t_wc.elapsed().as_secs_f64(),
                            );
                            st.set_raw_read_digest(hdr.source_content_digest);
                            Some((fc, hnorm, norm, layers, hproj, vram))
                        }
                        Err(e) => {
                            if is_cache_data_error(e.as_ref()) {
                                eprintln!(
                                    "[weight-cache] invalid drafter entry {} ({e}); rebuilding",
                                    store.filename()
                                );
                                store.invalidate_if_same(rdev, rino);
                            } else {
                                eprintln!(
                                    "[weight-cache] drafter warm load aborted by runtime error ({e}); falling back without deleting cache"
                                );
                            }
                            drop(reader);
                            st.set_raw_read_digest(raw_digest_after_mask);
                            None
                        }
                    }
                }
                Ok(None) => None,
                Err(e) => {
                    eprintln!("[weight-cache] warning: drafter read open failed ({e}); using cold load");
                    None
                }
            }
        } else {
            None
        };

        let (fc, hnorm, norm, layers, hproj_dev, mut vram) = if let Some(hit) = cached {
            hit
        } else {
            let mut vram = 0usize;
            let fc = if is_fq4 {
                DfLinear::Fq4(load_fq4_weight(ctx, stream, &st, "fc")?)
            } else {
                load_linear(ctx, stream, lin, &st, "fc.weight", pack_q4, pack_q3)?
            };
            let hnorm = load_bf16_buf(ctx, stream, &st, "hidden_norm.weight")?;
            let norm = load_bf16_buf(ctx, stream, &st, "norm.weight")?;
            vram += fc.vram_bytes() + hnorm.len() + norm.len();

            let mut layers = Vec::with_capacity(cfg.num_layers);
            for l in 0..cfg.num_layers {
                let lp = format!("layers.{l}");
                let in_norm = load_bf16_buf(ctx, stream, &st, &format!("{lp}.input_layernorm.weight"))?;
                let post_norm = load_bf16_buf(ctx, stream, &st, &format!("{lp}.post_attention_layernorm.weight"))?;
                let q_norm = load_bf16_buf(ctx, stream, &st, &format!("{lp}.self_attn.q_norm.weight"))?;
                let k_norm = load_bf16_buf(ctx, stream, &st, &format!("{lp}.self_attn.k_norm.weight"))?;

                let conv = if has_conv {
                    let a_base = load_bf16_buf(ctx, stream, &st, &format!("{lp}.attention_conv.base_kernel"))?;
                    let m_base = load_bf16_buf(ctx, stream, &st, &format!("{lp}.mlp_conv.base_kernel"))?;
                    // Native fractional_q4 drafters store conv kernel_projection unquantized in BF16.
                    let conv_q4 = pack_q4 && !is_fq4;
                    let conv_q3 = pack_q3 && !is_fq4;
                    let a_proj = load_linear(
                        ctx, stream, lin, &st, &format!("{lp}.attention_conv.kernel_projection.weight"), conv_q4, conv_q3,
                    )?;
                    let m_proj = load_linear(
                        ctx, stream, lin, &st, &format!("{lp}.mlp_conv.kernel_projection.weight"), conv_q4, conv_q3,
                    )?;
                    vram += a_base.len() + m_base.len() + a_proj.vram_bytes() + m_proj.vram_bytes();
                    Some(DfConvWeights {
                        a_base,
                        m_base,
                        a_proj,
                        m_proj,
                    })
                } else {
                    None
                };

                let qkv_proj = if is_fq4 {
                    let qp = format!("{lp}.self_attn.q_proj");
                    let kp = format!("{lp}.self_attn.k_proj");
                    let vp = format!("{lp}.self_attn.v_proj");
                    DfLinear::Fq4(load_fq4_stacked(ctx, stream, &st, &[&qp, &kp, &vp])?)
                } else {
                    load_fused_stacked(
                        ctx,
                        stream,
                        lin,
                        &st,
                        &[
                            &format!("{lp}.self_attn.q_proj.weight"),
                            &format!("{lp}.self_attn.k_proj.weight"),
                            &format!("{lp}.self_attn.v_proj.weight"),
                        ],
                        pack_q4,
                        pack_q3,
                    )?
                };
                let o_proj = if is_fq4 {
                    DfLinear::Fq4(load_fq4_weight(ctx, stream, &st, &format!("{lp}.self_attn.o_proj"))?)
                } else {
                    load_linear(ctx, stream, lin, &st, &format!("{lp}.self_attn.o_proj.weight"), pack_q4, pack_q3)?
                };
                let gate_up_proj = if is_fq4 {
                    let gp = format!("{lp}.mlp.gate_proj");
                    let up = format!("{lp}.mlp.up_proj");
                    DfLinear::Fq4(load_fq4_stacked(ctx, stream, &st, &[&gp, &up])?)
                } else {
                    load_fused_stacked(
                        ctx,
                        stream,
                        lin,
                        &st,
                        &[
                            &format!("{lp}.mlp.gate_proj.weight"),
                            &format!("{lp}.mlp.up_proj.weight"),
                        ],
                        pack_q4,
                        pack_q3,
                    )?
                };
                let down_proj = if is_fq4 {
                    DfLinear::Fq4(load_fq4_weight(ctx, stream, &st, &format!("{lp}.mlp.down_proj"))?)
                } else {
                    load_linear(ctx, stream, lin, &st, &format!("{lp}.mlp.down_proj.weight"), pack_q4, pack_q3)?
                };

                let sliding_win = cfg.layer_sliding_windows[l];
                let is_causal = cfg.layer_is_causal[l];
                let ring_cap = if sliding_win > 0 {
                    sliding_win
                } else {
                    max_ctx.min(16_384).max(4096)
                };
                let ring_k = ctx.alloc_device(ring_cap * kv_dim * 2)?;
                let ring_v = ctx.alloc_device(ring_cap * kv_dim * 2)?;
                vram += in_norm.len()
                    + post_norm.len()
                    + q_norm.len()
                    + k_norm.len()
                    + qkv_proj.vram_bytes()
                    + o_proj.vram_bytes()
                    + gate_up_proj.vram_bytes()
                    + down_proj.vram_bytes()
                    + ring_k.len()
                    + ring_v.len();

                layers.push(DfLayer {
                    in_norm,
                    post_norm,
                    q_norm,
                    k_norm,
                    conv,
                    qkv_proj,
                    o_proj,
                    gate_up_proj,
                    down_proj,
                    ring_k,
                    ring_v,
                    ring_cap,
                    sliding_win,
                    is_causal,
                });
            }

            let hproj_dev = if has_selector {
                let hp = load_bf16_buf(ctx, stream, &st, "candidate_selector.hidden_projection.weight")?;
                vram += hp.len();
                Some(hp)
            } else {
                None
            };
            let raw_after_gpu = st.raw_read_digest();

            if let Some(ref store) = wgt_store {
                if wgt_st_meta.is_none() || st.shards_meta_digest().ok() != wgt_st_meta {
                    eprintln!(
                        "[weight-cache] warning: drafter shards changed during cold load; skipping save of {}",
                        store.filename()
                    );
                } else {
                    let t_save = Instant::now();
                    match store.begin_writer(ctx).and_then(|mut w| {
                        save_dflash_gen_to_cache(&mut w, stream, &fc, &hnorm, &norm, &layers, hproj_dev.as_ref())
                            .and_then(|()| w.finish(raw_after_gpu, 0, 0))
                            .map_err(|e| std::io::Error::other(e.to_string()))
                    }) {
                        Ok((true, bytes)) => {
                            eprintln!(
                                "[weight-cache] saved {} ({:.1} MiB in {:.2}s)",
                                store.filename(),
                                bytes as f64 / (1024.0 * 1024.0),
                                t_save.elapsed().as_secs_f64(),
                            );
                        }
                        Ok((false, bytes)) => {
                            eprintln!(
                                "[weight-cache] skipped saving {} ({:.1} MiB exceeds {:.1} GiB cap)",
                                store.filename(),
                                bytes as f64 / (1024.0 * 1024.0),
                                weight_cache_max_gib,
                            );
                        }
                        Err(e) => {
                            eprintln!("[weight-cache] warning: failed saving {}: {e}", store.filename());
                        }
                    }
                }
            }
            (fc, hnorm, norm, layers, hproj_dev, vram)
        };

        let selector = if let Some(hproj) = hproj_dev {
            let ploc = st.get("candidate_selector.predecessor_codebook")?;
            let sloc = st.get("candidate_selector.successor_codebook")?;
            let pred_book = to_bf16_vec(&st.read_vec("candidate_selector.predecessor_codebook")?, &ploc.dtype)?;
            let succ_book = to_bf16_vec(&st.read_vec("candidate_selector.successor_codebook")?, &sloc.dtype)?;
            let rank = cfg.selector_rank;
            let g_dev = ctx.alloc_device(n_draft_max * rank * 4)?;
            let h_g = ctx.alloc_pinned(n_draft_max * rank * 4)?;
            vram += g_dev.len();
            Some(DfSelector {
                rank,
                hproj,
                pred_book,
                succ_book,
                g_dev,
                h_g,
            })
        } else {
            None
        };
        let combined_cid = st.content_digest();

        let mut alloc_d = |bytes: usize| -> Result<DeviceBuf, Box<dyn Error>> {
            let b = ctx.alloc_device(bytes.max(4))?;
            vram += b.len();
            Ok(b)
        };

        let min_ring_cap = layers.iter().map(|l| l.ring_cap).min().unwrap_or(0);
        let graphs_enabled = std::env::var_os("M3TIS_NO_GRAPH").is_none();

        let mi = max_ingest.max(block);
        let c1 = alloc_d(mi * d * 2)?;
        let ctx_buf = alloc_d(mi * d * 2)?;
        let ckv = alloc_d(mi * 2 * kv_dim * 2)?;
        let h_ctx_stage = ctx.alloc_pinned(mi * d * 2)?;
        let d_ingest_ctrl = alloc_d(4 * 8)?;
        let mut h_ingest_ctrl = ctx.alloc_pinned(4 * 8)?;
        h_ingest_ctrl.as_mut_slice().fill(0);
        stream.memset_d32_async(d_ingest_ctrl.ptr(), 0, 8)?;

        let h_emb = ctx.alloc_pinned(block * d * 2)?;
        let x = alloc_d(block * d * 2)?;
        let y = alloc_d(block * d * 2)?;
        let y2 = alloc_d(block * d * 2)?;
        let dyn_w = if has_conv {
            let groups = d / cfg.conv_group_size;
            Some(alloc_d(block * 4 * groups * 2)?)
        } else {
            None
        };
        let qkv_buf = alloc_d(block * (q_dim + 2 * kv_dim) * 2)?;
        let q = alloc_d(block * q_dim * 2)?;
        let kb = alloc_d(block * kv_dim * 2)?;
        let att = alloc_d(block * q_dim * 2)?;
        let a_buf = alloc_d(block * d * 2)?;
        let mlp_gu = alloc_d(block * 2 * ff * 2)?;
        let mlp_act = alloc_d(block * ff * 2)?;
        let hn = alloc_d(block * d * 2)?;
        let logits = alloc_d(n_draft_max * cfg.vocab_size * 4)?;
        let pm = alloc_d(block * qh * 16 * 4)?;
        let pl = alloc_d(block * qh * 16 * 4)?;
        let pacc = alloc_d(block * qh * 16 * 128 * 4)?;
        let pv = alloc_d(n_draft_max * 64 * TOPK * 4)?;
        let pi = alloc_d(n_draft_max * 64 * TOPK * 4)?;
        let d_top_ids = alloc_d(n_draft_max * TOPK * 4)?;
        let d_top_vals = alloc_d(n_draft_max * TOPK * 4)?;
        let h_top_ids = ctx.alloc_pinned(n_draft_max * TOPK * 4)?;
        let h_top_vals = ctx.alloc_pinned(n_draft_max * TOPK * 4)?;
        let d_propose_ctrl = alloc_d(4 * 8)?;
        let mut h_propose_ctrl = ctx.alloc_pinned(4 * 8)?;
        h_propose_ctrl.as_mut_slice().fill(0);
        stream.memset_d32_async(d_propose_ctrl.ptr(), 0, 8)?;

        let ingest_done = ctx.event()?;
        drop(alloc_d);
        stream.synchronize()?;

        let valid_vocab_size = cfg.vocab_size;
        Ok(Self {
            cfg,
            kernels,
            mg_kernels,
            fc,
            hnorm,
            norm,
            layers,
            selector,
            mask_embedding_bf16,
            from_pos: 0,
            valid_vocab_size,
            max_ingest: mi,
            min_ring_cap,
            graphs_enabled,
            c1,
            ctx: ctx_buf,
            ckv,
            h_ctx_stage,
            pending_ctx_rows: 0,
            ingest_done,
            ingest_done_pending: false,
            d_ingest_ctrl,
            h_ingest_ctrl,
            ingest_graphs: HashMap::new(),
            h_emb,
            x,
            y,
            y2,
            dyn_w,
            qkv_buf,
            q,
            kb,
            att,
            a_buf,
            mlp_gu,
            mlp_act,
            hn,
            logits,
            pm,
            pl,
            pacc,
            pv,
            pi,
            d_top_ids,
            d_top_vals,
            h_top_ids,
            h_top_vals,
            d_propose_ctrl,
            h_propose_ctrl,
            propose_graphs: HashMap::new(),
            vram_bytes: vram,
            load_secs: t0.elapsed().as_secs_f64(),
            pack_mode,
            content_digest: combined_cid,
        })
    }

    /// Maximum context history rows retained across all drafter attention layers.
    #[inline]
    pub fn max_ring_cap(&self) -> usize {
        self.layers.iter().map(|l| l.ring_cap).max().unwrap_or(0)
    }

    /// Minimum context ring capacity across all drafter attention layers.
    #[inline]
    pub fn min_ring_cap(&self) -> usize {
        self.min_ring_cap
    }

    #[cfg(test)]
    pub(crate) fn has_ingest_graph_rows(&self, m: usize) -> bool {
        self.ingest_graphs.keys().any(|&(rows, _)| rows == m)
    }

    pub fn set_valid_vocab_size(&mut self, valid_vocab: usize) {
        let clamped = valid_vocab.clamp(1, self.cfg.vocab_size);
        if clamped != self.valid_vocab_size {
            self.valid_vocab_size = clamped;
            self.propose_graphs.clear();
        }
    }

    pub fn reset(&mut self, from_pos: i64) {
        if self.ingest_done_pending {
            let _ = self.ingest_done.synchronize();
            self.ingest_done_pending = false;
        }
        self.from_pos = from_pos;
        self.pending_ctx_rows = 0;
    }

    /// Flush any pending async-staged `ctx` BF16 rows into `ctx_log` after waiting for DMA completion.
    pub fn flush_ctx_log(&mut self, ctx_log: &mut Vec<u16>) {
        if self.ingest_done_pending {
            let _ = self.ingest_done.synchronize();
            self.ingest_done_pending = false;
        }
        if self.pending_ctx_rows == 0 {
            return;
        }
        let n = self.pending_ctx_rows * self.cfg.hidden_size;
        let src = unsafe { std::slice::from_raw_parts(self.h_ctx_stage.as_ptr() as *const u16, n) };
        ctx_log.extend_from_slice(src);
        self.pending_ctx_rows = 0;
    }

    /// Ingest `rows` concatenated target taps `taps_bf16[rows, n_taps * D]` at positions `pos0..pos0+rows`.
    /// Optionally appends the fused `ctx[rows, D]` BF16 vectors to `ctx_log` for instant prefix-cache restore!
    pub fn ingest_taps(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        taps_bf16: CuDevicePtr,
        rows: usize,
        pos0: usize,
        ctx_log: Option<&mut Vec<u16>>,
    ) -> Result<(), Box<dyn Error>> {
        self.ingest_taps_inner(stream, lin, taps_bf16, rows, pos0, ctx_log, false)
    }

    /// Zero-sync decode variant of `ingest_taps`: uses CUDA Graph capture/replay (`rows <= 16 || rows == 32`)
    /// and stages `ctx` into pinned `h_ctx_stage` asynchronously (flushed after the next `propose` sync!).
    /// Callers must pass a stable device buffer address (`taps_bf16`) that outlives the request.
    pub fn ingest_taps_async(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        taps_bf16: CuDevicePtr,
        rows: usize,
        pos0: usize,
        ctx_log: Option<&mut Vec<u16>>,
    ) -> Result<(), Box<dyn Error>> {
        self.ingest_taps_inner(stream, lin, taps_bf16, rows, pos0, ctx_log, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_taps_inner(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        taps_bf16: CuDevicePtr,
        rows: usize,
        pos0: usize,
        mut ctx_log: Option<&mut Vec<u16>>,
        defer_ctx_copy: bool,
    ) -> Result<(), Box<dyn Error>> {
        if self.ingest_done_pending {
            self.ingest_done.synchronize()?;
            self.ingest_done_pending = false;
        }
        if let Some(ref mut log) = ctx_log {
            self.flush_ctx_log(log);
        }
        if rows == 0 {
            return Ok(());
        }
        let d = self.cfg.hidden_size;
        let concat_d = self.cfg.target_layer_ids.len() * d;
        if let Some(ref mut log) = ctx_log {
            log.reserve(rows * d);
        }
        let mut off = 0usize;
        while off < rows {
            let m = (rows - off).min(self.max_ingest);
            let src = taps_bf16 + (off * concat_d * 2) as u64;
            let cur_pos = pos0 + off;
            let can_graph =
                defer_ctx_copy && self.graphs_enabled && (m <= 16 || m == 32) && m <= self.min_ring_cap;
            if can_graph {
                unsafe {
                    *(self.h_ingest_ctrl.as_mut_ptr() as *mut i64) = cur_pos as i64;
                    stream.htod_async(self.d_ingest_ctrl.ptr(), self.h_ingest_ctrl.as_ptr(), 16)?;
                }
                let gkey = (m, src);
                if !self.ingest_graphs.contains_key(&gkey) {
                    let ctrl_ptr = self.d_ingest_ctrl.ptr();
                    stream.begin_capture()?;
                    let cap_res: Result<(), Box<dyn Error>> = (|| {
                        self.fc.apply(lin, self.mg_kernels.as_ref(), stream, src, concat_d, self.c1.ptr(), d, m, false)?;
                        self.kernels.rmsnorm(
                            stream,
                            self.c1.ptr(),
                            self.hnorm.ptr(),
                            self.ctx.ptr(),
                            m,
                            d,
                            self.cfg.rms_norm_eps,
                        )?;
                        self.ingest_ctx_chunk(stream, lin, self.ctx.ptr(), m, cur_pos, ctrl_ptr)?;
                        Ok(())
                    })();
                    if let Err(e) = cap_res {
                        stream.abort_capture();
                        return Err(e);
                    }
                    let exec = stream.end_capture_instantiate()?;
                    self.ingest_graphs.insert(gkey, exec);
                }
                self.ingest_graphs[&gkey].launch(stream)?;
            } else {
                self.fc.apply(lin, self.mg_kernels.as_ref(), stream, src, concat_d, self.c1.ptr(), d, m, false)?;
                self.kernels.rmsnorm(
                    stream,
                    self.c1.ptr(),
                    self.hnorm.ptr(),
                    self.ctx.ptr(),
                    m,
                    d,
                    self.cfg.rms_norm_eps,
                )?;
                self.ingest_ctx_chunk(stream, lin, self.ctx.ptr(), m, cur_pos, 0)?;
            }

            let is_last = off + m >= rows;
            if let Some(ref mut log) = ctx_log {
                unsafe {
                    stream.dtoh_async(self.h_ctx_stage.as_mut_ptr(), self.ctx.ptr(), m * d * 2)?;
                }
                self.pending_ctx_rows = m;
                if !defer_ctx_copy || !is_last {
                    stream.synchronize()?;
                    self.flush_ctx_log(log);
                } else {
                    self.ingest_done.record(stream)?;
                    self.ingest_done_pending = true;
                }
            } else if can_graph {
                if !defer_ctx_copy || !is_last {
                    stream.synchronize()?;
                } else {
                    self.ingest_done.record(stream)?;
                    self.ingest_done_pending = true;
                }
            }
            off += m;
        }
        Ok(())
    }

    /// Replay saved `ctx_bf16[rows, D]` from host RAM directly into all drafter KV rings (takes < 0.5 ms!).
    /// Synchronizes `stream` before returning (on both `Ok` and `Err`) so callers may drop `ctx_host` immediately.
    pub fn ingest_saved_ctx_host(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        ctx_host: &[u16],
        pos0: usize,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden_size;
        let rows = ctx_host.len() / d;
        let res = (|| -> Result<(), Box<dyn Error>> {
            let mut off = 0usize;
            while off < rows {
                let m = (rows - off).min(self.max_ingest);
                unsafe {
                    stream.htod_async(
                        self.ctx.ptr(),
                        ctx_host[off * d..(off + m) * d].as_ptr() as *const u8,
                        m * d * 2,
                    )?;
                }
                self.ingest_ctx_chunk(stream, lin, self.ctx.ptr(), m, pos0 + off, 0)?;
                off += m;
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        res?;
        sync_res?;
        Ok(())
    }

    fn ingest_ctx_chunk(
        &self,
        stream: &Stream,
        lin: &LinearKernels,
        ctx_ptr: CuDevicePtr,
        m: usize,
        pos0: usize,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let kvh = self.cfg.num_key_value_heads;
        for lw in &self.layers {
            lw.qkv_proj.apply_row_slice(
                lin,
                self.mg_kernels.as_ref(),
                stream,
                ctx_ptr,
                d,
                q_dim,
                2 * kv_dim,
                self.ckv.ptr(),
                2 * kv_dim,
                m,
                false,
            )?;
            self.kernels.ctx_kv_strided_ctrl(
                stream,
                self.ckv.ptr(),
                self.ckv.at(kv_dim * 2),
                lw.k_norm.ptr(),
                lw.ring_k.ptr(),
                lw.ring_v.ptr(),
                m,
                kvh,
                lw.ring_cap,
                pos0 as i64,
                self.cfg.rms_norm_eps,
                self.cfg.rope_theta,
                2 * kv_dim,
                ctrl_ptr,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_propose_body<H, P>(
        &self,
        stream: &Stream,
        lin: &LinearKernels,
        prepare_x: &mut Option<P>,
        apply_lm_head: &mut H,
        block: usize,
        n_draft: usize,
        pos: usize,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<(), Box<dyn Error>>
    where
        H: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
        P: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize, bool) -> Result<(), Box<dyn Error>>,
    {
        let d = self.cfg.hidden_size;
        let ff = self.cfg.intermediate_size;
        let qh = self.cfg.num_attention_heads;
        let kvh = self.cfg.num_key_value_heads;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let qkv_stride = q_dim + 2 * kv_dim;
        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

        if let Some(prep) = prepare_x.as_mut() {
            prep(stream, self.y.ptr(), self.x.ptr(), block, self.mask_embedding_bf16.is_some())?;
        }

        for lw in &self.layers {
            self.kernels.rmsnorm(stream, self.x.ptr(), lw.in_norm.ptr(), self.y.ptr(), block, d, eps)?;
            let attn_in = if let Some(ref conv) = lw.conv {
                let dyn_ptr = self.dyn_w.as_ref().unwrap().ptr();
                let dyn_dim = 4 * (d / self.cfg.conv_group_size);
                conv.a_proj.apply(lin, self.mg_kernels.as_ref(), stream, self.y.ptr(), d, dyn_ptr, dyn_dim, block, false)?;
                self.kernels.conv(
                    stream, self.y.ptr(), dyn_ptr, 0, conv.a_base.ptr(), self.y2.ptr(),
                    block, d, self.cfg.conv_group_size, block, false,
                )?;
                self.y2.ptr()
            } else {
                self.y.ptr()
            };

            lw.qkv_proj.apply(lin, self.mg_kernels.as_ref(), stream, attn_in, d, self.qkv_buf.ptr(), qkv_stride, block, false)?;
            self.kernels.block_qk_rope_strided_ctrl(
                stream,
                self.qkv_buf.ptr(),
                self.qkv_buf.at(q_dim * 2),
                lw.q_norm.ptr(),
                lw.k_norm.ptr(),
                block,
                qh,
                kvh,
                pos as i64,
                eps,
                theta,
                self.q.ptr(),
                self.kb.ptr(),
                qkv_stride,
                qkv_stride,
                ctrl_ptr,
            )?;
            self.kernels.attn_strided_ctrl(
                stream,
                self.q.ptr(),
                self.kb.ptr(),
                self.qkv_buf.at((q_dim + kv_dim) * 2),
                lw.ring_k.ptr(),
                lw.ring_v.ptr(),
                block,
                qh,
                kvh,
                lw.ring_cap,
                lw.sliding_win,
                lw.is_causal,
                pos as i64,
                self.from_pos,
                scale,
                self.pm.ptr(),
                self.pl.ptr(),
                self.pacc.ptr(),
                self.att.ptr(),
                qkv_stride,
                ctrl_ptr,
            )?;
            lw.o_proj.apply(lin, self.mg_kernels.as_ref(), stream, self.att.ptr(), q_dim, self.a_buf.ptr(), d, block, false)?;
            if let Some(ref conv) = lw.conv {
                let dyn_ptr = self.dyn_w.as_ref().unwrap().ptr();
                self.kernels.conv(
                    stream, self.a_buf.ptr(), dyn_ptr, 1, conv.a_base.at(2 * d * 2), self.x.ptr(),
                    block, d, self.cfg.conv_group_size, block, true,
                )?;
            } else {
                self.kernels.add_bf16(stream, self.x.ptr(), self.a_buf.ptr(), block * d)?;
            }

            // MLP sublayer
            self.kernels.rmsnorm(stream, self.x.ptr(), lw.post_norm.ptr(), self.y.ptr(), block, d, eps)?;
            let mlp_in = if let Some(ref conv) = lw.conv {
                let dyn_ptr = self.dyn_w.as_ref().unwrap().ptr();
                let dyn_dim = 4 * (d / self.cfg.conv_group_size);
                conv.m_proj.apply(lin, self.mg_kernels.as_ref(), stream, self.y.ptr(), d, dyn_ptr, dyn_dim, block, false)?;
                self.kernels.conv(
                    stream, self.y.ptr(), dyn_ptr, 0, conv.m_base.ptr(), self.y2.ptr(),
                    block, d, self.cfg.conv_group_size, block, false,
                )?;
                self.y2.ptr()
            } else {
                self.y.ptr()
            };
            lw.gate_up_proj.apply(lin, self.mg_kernels.as_ref(), stream, mlp_in, d, self.mlp_gu.ptr(), 2 * ff, block, false)?;
            lin.swiglu_split_bf16(stream, self.mlp_gu.ptr(), self.mlp_act.ptr(), block, ff, 0.0)?;
            lw.down_proj.apply(lin, self.mg_kernels.as_ref(), stream, self.mlp_act.ptr(), ff, self.a_buf.ptr(), d, block, false)?;
            if let Some(ref conv) = lw.conv {
                let dyn_ptr = self.dyn_w.as_ref().unwrap().ptr();
                self.kernels.conv(
                    stream, self.a_buf.ptr(), dyn_ptr, 1, conv.m_base.at(2 * d * 2), self.x.ptr(),
                    block, d, self.cfg.conv_group_size, block, true,
                )?;
            } else {
                self.kernels.add_bf16(stream, self.x.ptr(), self.a_buf.ptr(), block * d)?;
            }
        }

        // 3. Final norm on rows `1..=n_draft`, shared target `lm_head`, and top-16 extraction
        self.kernels
            .rmsnorm(stream, self.x.at(d * 2), self.norm.ptr(), self.hn.ptr(), n_draft, d, eps)?;
        apply_lm_head(stream, self.hn.ptr(), self.logits.ptr(), n_draft)?;
        self.kernels.top16_f32(
            stream,
            self.logits.ptr(),
            self.valid_vocab_size,
            n_draft,
            self.pv.ptr(),
            self.pi.ptr(),
            self.d_top_ids.ptr(),
            self.d_top_vals.ptr(),
        )?;

        if let Some(ref sel) = self.selector {
            lin.linear_bf16(
                stream,
                self.hn.ptr(),
                d,
                sel.hproj.ptr(),
                sel.g_dev.ptr(),
                sel.rank,
                n_draft,
                sel.rank,
                d,
                true,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_propose_gpu<G, H, P>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        mut gather_bf16: G,
        mut prepare_x: Option<P>,
        mut apply_lm_head: H,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
    ) -> Result<usize, Box<dyn Error>>
    where
        G: FnMut(&[i32], Option<&[u16]>, &mut [u16]),
        H: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
        P: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize, bool) -> Result<(), Box<dyn Error>>,
    {
        let block_cap = self.cfg.block_size;
        let n_draft = max_drafts.min(block_cap.saturating_sub(1)).max(1);
        let block = (n_draft + 1).min(block_cap);
        let d = self.cfg.hidden_size;
        let has_prep = prepare_x.is_some();

        // 1. Build block input embeddings `[anchor, mask, mask, ..., mask]` (full `block` rows for in-distribution attn!)
        let mut block_toks = vec![self.cfg.mask_token_id; block];
        block_toks[0] = anchor;
        let emb_slice = unsafe {
            std::slice::from_raw_parts_mut(self.h_emb.as_mut_ptr() as *mut u16, block * d)
        };
        gather_bf16(&block_toks, self.mask_embedding_bf16.as_deref(), emb_slice);
        let upload_dst = if has_prep { self.y.ptr() } else { self.x.ptr() };
        unsafe {
            stream.htod_async(upload_dst, self.h_emb.as_ptr(), block * d * 2)?;
        }

        // 2. Run optional GPU input transform + all block-diffusion layers + final norm + lm_head + top16 (1 CUDA Graph!)
        if self.graphs_enabled {
            unsafe {
                let p = self.h_propose_ctrl.as_mut_ptr() as *mut i64;
                *p = pos as i64;
                *p.add(1) = self.from_pos;
                stream.htod_async(self.d_propose_ctrl.ptr(), self.h_propose_ctrl.as_ptr(), 16)?;
            }
            let gkey = (n_draft, u8::from(has_prep));
            if !self.propose_graphs.contains_key(&gkey) {
                let ctrl_ptr = self.d_propose_ctrl.ptr();
                stream.begin_capture()?;
                if let Err(e) = self.launch_propose_body(
                    stream, lin, &mut prepare_x, &mut apply_lm_head, block, n_draft, pos, ctrl_ptr,
                ) {
                    stream.abort_capture();
                    return Err(e);
                }
                let exec = stream.end_capture_instantiate()?;
                self.propose_graphs.insert(gkey, exec);
            }
            self.propose_graphs[&gkey].launch(stream)?;
        } else {
            self.launch_propose_body(stream, lin, &mut prepare_x, &mut apply_lm_head, block, n_draft, pos, 0)?;
        }

        if let Some(ref mut sel) = self.selector {
            unsafe {
                stream.dtoh_async(sel.h_g.as_mut_ptr(), sel.g_dev.ptr(), n_draft * sel.rank * 4)?;
            }
        }
        unsafe {
            stream.dtoh_async(self.h_top_ids.as_mut_ptr(), self.d_top_ids.ptr(), n_draft * TOPK * 4)?;
            stream.dtoh_async(self.h_top_vals.as_mut_ptr(), self.d_top_vals.ptr(), n_draft * TOPK * 4)?;
        }
        stream.synchronize()?;
        Ok(n_draft)
    }

    /// Zero-CPU-gather GPU-embedded variant of `propose_sampled_with_probs`:
    /// `embed_x(stream, dst_x_bf16, block)` fills `[block, D]` directly on GPU inside the captured CUDA Graph!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_gpu_embed_sampled_with_probs<E, H>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        mut embed_x: E,
        mut apply_lm_head: H,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
        temperature: f32,
        top_p: f32,
        rng_state: Option<&mut u64>,
    ) -> Result<(Vec<i32>, Vec<Vec<(usize, f64)>>, Vec<f64>), Box<dyn Error>>
    where
        E: FnMut(&Stream, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
        H: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
    {
        let block_cap = self.cfg.block_size;
        let n_draft = max_drafts.min(block_cap.saturating_sub(1)).max(1);
        let block = (n_draft + 1).min(block_cap);
        let mut prep = |s: &Stream, _src_y: CuDevicePtr, dst_x: CuDevicePtr, b: usize, _hm: bool| {
            embed_x(s, dst_x, b)
        };
        if self.graphs_enabled {
            unsafe {
                let p = self.h_propose_ctrl.as_mut_ptr() as *mut i64;
                *p = pos as i64;
                *p.add(1) = self.from_pos;
                stream.htod_async(self.d_propose_ctrl.ptr(), self.h_propose_ctrl.as_ptr(), 16)?;
            }
            let gkey = (n_draft, 2u8);
            if !self.propose_graphs.contains_key(&gkey) {
                let ctrl_ptr = self.d_propose_ctrl.ptr();
                stream.begin_capture()?;
                if let Err(e) = self.launch_propose_body(
                    stream, lin, &mut Some(&mut prep), &mut apply_lm_head, block, n_draft, pos, ctrl_ptr,
                ) {
                    stream.abort_capture();
                    return Err(e);
                }
                let exec = stream.end_capture_instantiate()?;
                self.propose_graphs.insert(gkey, exec);
            }
            self.propose_graphs[&gkey].launch(stream)?;
        } else {
            self.launch_propose_body(stream, lin, &mut Some(&mut prep), &mut apply_lm_head, block, n_draft, pos, 0)?;
        }
        if let Some(ref mut sel) = self.selector {
            unsafe {
                stream.dtoh_async(sel.h_g.as_mut_ptr(), sel.g_dev.ptr(), n_draft * sel.rank * 4)?;
            }
        }
        unsafe {
            stream.dtoh_async(self.h_top_ids.as_mut_ptr(), self.d_top_ids.ptr(), n_draft * TOPK * 4)?;
            stream.dtoh_async(self.h_top_vals.as_mut_ptr(), self.d_top_vals.ptr(), n_draft * TOPK * 4)?;
        }
        stream.synchronize()?;
        Ok(self.select_draft_path(anchor, n_draft, conf_threshold, temperature, top_p, rng_state))
    }

    /// Propose up to `max_drafts` (`<= block_size - 1`) speculative draft tokens following `anchor` at `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose<G, H>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        gather_bf16: G,
        apply_lm_head: H,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
    ) -> Result<Vec<i32>, Box<dyn Error>>
    where
        G: FnMut(&[i32], Option<&[u16]>, &mut [u16]),
        H: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
    {
        Ok(self
            .propose_with_probs(
                stream,
                lin,
                gather_bf16,
                apply_lm_head,
                anchor,
                pos,
                max_drafts,
                conf_threshold,
            )?
            .0)
    }

    /// Same as `propose`, also returning per-slot marginal confidence `slot_probs[t]` for HybridSpec.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_with_probs<G, H>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        gather_bf16: G,
        apply_lm_head: H,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
    ) -> Result<(Vec<i32>, Vec<f64>), Box<dyn Error>>
    where
        G: FnMut(&[i32], Option<&[u16]>, &mut [u16]),
        H: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
    {
        type NoPrep = fn(&Stream, CuDevicePtr, CuDevicePtr, usize, bool) -> Result<(), Box<dyn Error>>;
        let n_draft = self.run_propose_gpu::<G, H, NoPrep>(
            stream, lin, gather_bf16, None, apply_lm_head, anchor, pos, max_drafts,
        )?;
        let (drafts, _, slot_probs) =
            self.select_draft_path(anchor, n_draft, conf_threshold, 0.0, 1.0, None);
        Ok((drafts, slot_probs))
    }

    /// Propose greedy (`rng_state = None`) or stochastic (`rng_state = Some(...)`) speculative draft tokens
    /// without an extra GPU input transform hook, returning `(draft_tokens, draft_top16_f64_dists, slot_probs)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_sampled_with_probs<G, H>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        gather_bf16: G,
        apply_lm_head: H,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
        temperature: f32,
        top_p: f32,
        rng_state: Option<&mut u64>,
    ) -> Result<(Vec<i32>, Vec<Vec<(usize, f64)>>, Vec<f64>), Box<dyn Error>>
    where
        G: FnMut(&[i32], Option<&[u16]>, &mut [u16]),
        H: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
    {
        type NoPrep = fn(&Stream, CuDevicePtr, CuDevicePtr, usize, bool) -> Result<(), Box<dyn Error>>;
        let n_draft = self.run_propose_gpu::<G, H, NoPrep>(
            stream, lin, gather_bf16, None, apply_lm_head, anchor, pos, max_drafts,
        )?;
        Ok(self.select_draft_path(anchor, n_draft, conf_threshold, temperature, top_p, rng_state))
    }

    /// Propose greedy (`rng_state = None`) or stochastic (`rng_state = Some(...)`) speculative draft tokens
    /// with an in-graph GPU input preparation hook (`prepare_x(stream, src_y, dst_x, block, has_mask_ov)`),
    /// e.g. Inkling-2's target `embed_norm` RMSNorm, returning `(draft_tokens, draft_top16_f32_dists, slot_probs)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_with_x_prep_and_probs<G, H, P>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        gather_bf16: G,
        prepare_x: P,
        apply_lm_head: H,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
        temperature: f32,
        top_p: f32,
        rng_state: Option<&mut u64>,
    ) -> Result<(Vec<i32>, Vec<Vec<(usize, f32)>>, Vec<f64>), Box<dyn Error>>
    where
        G: FnMut(&[i32], Option<&[u16]>, &mut [u16]),
        H: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
        P: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize, bool) -> Result<(), Box<dyn Error>>,
    {
        let n_draft = self.run_propose_gpu(
            stream, lin, gather_bf16, Some(prepare_x), apply_lm_head, anchor, pos, max_drafts,
        )?;
        let (drafts, dists_f64, slot_probs) =
            self.select_draft_path(anchor, n_draft, conf_threshold, temperature, top_p, rng_state);
        let dists_f32 = dists_f64
            .into_iter()
            .map(|d| d.into_iter().map(|(id, p)| (id, p as f32)).collect())
            .collect();
        Ok((drafts, dists_f32, slot_probs))
    }

    /// Propose up to `max_drafts` speculative tokens using DICE synchronized Gumbel-Max
    /// (arXiv:2611.27891). Returns `(drafts, slot_probs)` where `slot_probs[t]` is the DICE
    /// Eq. (3) path probability `r_t` at output position `pos + 1 + t`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_dice<G, H>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        gather_bf16: G,
        apply_lm_head: H,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
        dice_cfg: crate::dice::DiceConfig,
    ) -> Result<(Vec<i32>, Vec<f64>), Box<dyn Error>>
    where
        G: FnMut(&[i32], Option<&[u16]>, &mut [u16]),
        H: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
    {
        type NoPrep = fn(&Stream, CuDevicePtr, CuDevicePtr, usize, bool) -> Result<(), Box<dyn Error>>;
        let n_draft = self.run_propose_gpu::<G, H, NoPrep>(
            stream, lin, gather_bf16, None, apply_lm_head, anchor, pos, max_drafts,
        )?;
        Ok(self.select_draft_path_dice(anchor, pos, n_draft, conf_threshold, dice_cfg))
    }

    /// Same as `propose_dice` with an in-graph GPU input preparation hook (e.g. Inkling-2 `embed_norm`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_dice_with_x_prep<G, H, P>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        gather_bf16: G,
        prepare_x: P,
        apply_lm_head: H,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
        dice_cfg: crate::dice::DiceConfig,
    ) -> Result<(Vec<i32>, Vec<f64>), Box<dyn Error>>
    where
        G: FnMut(&[i32], Option<&[u16]>, &mut [u16]),
        H: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
        P: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize, bool) -> Result<(), Box<dyn Error>>,
    {
        let n_draft = self.run_propose_gpu(
            stream, lin, gather_bf16, Some(prepare_x), apply_lm_head, anchor, pos, max_drafts,
        )?;
        Ok(self.select_draft_path_dice(anchor, pos, n_draft, conf_threshold, dice_cfg))
    }

    /// Drop cached CUDA tap-ingest graphs (e.g. when the target engine retires its tap buffers).
    pub fn clear_ingest_graphs(&mut self) {
        self.ingest_graphs.clear();
    }

    #[cfg(test)]
    pub(crate) fn ingest_graph_count(&self) -> usize {
        self.ingest_graphs.len()
    }

    fn select_draft_path(
        &mut self,
        anchor: i32,
        n_draft: usize,
        conf_threshold: f64,
        temperature: f32,
        top_p: f32,
        mut rng_state: Option<&mut u64>,
    ) -> (Vec<i32>, Vec<Vec<(usize, f64)>>, Vec<f64>) {
        #[inline]
        fn softcap(v: f32, cap: Option<f32>) -> f32 {
            if !v.is_finite() {
                return v;
            }
            match cap {
                Some(c) if c > 0.0 => c * (v / c).tanh(),
                _ => v,
            }
        }

        let ids_slice = &self.h_top_ids.as_i32_mut()[..n_draft * TOPK];
        let vals_slice = &self.h_top_vals.as_f32_mut()[..n_draft * TOPK];
        let valid_vocab = self.valid_vocab_size;
        let cap = self.cfg.final_logit_softcapping;
        let after_corr = self.cfg.selector_softcap_after_correction;
        let stochastic = rng_state.is_some() && temperature > 1e-5;
        let mut drafts = Vec::with_capacity(n_draft);
        let mut dists = Vec::with_capacity(if stochastic { n_draft } else { 0 });
        let mut slot_probs = Vec::with_capacity(n_draft);

        if let Some(ref mut sel) = self.selector {
            let rank = sel.rank;
            let book_vocab = (sel.pred_book.len() / rank).max(1);
            let g_slice = &sel.h_g.as_f32_mut()[..n_draft * rank];
            let mut prev = (anchor.max(0) as usize).min(book_vocab - 1);
            let mut cum_prob = 1.0f64;
            let mut pg = vec![0.0f32; rank];
            let mut scores = [f32::NEG_INFINITY; TOPK];

            #[inline]
            fn bf(u: u16) -> f32 {
                f32::from_bits((u as u32) << 16)
            }

            for t in 0..n_draft {
                let g_row = &g_slice[t * rank..(t + 1) * rank];
                let p_row = &sel.pred_book[prev * rank..(prev + 1) * rank];
                for j in 0..rank {
                    pg[j] = bf(p_row[j]) * g_row[j];
                }
                let c_ids = &ids_slice[t * TOPK..(t + 1) * TOPK];
                let c_vals = &vals_slice[t * TOPK..(t + 1) * TOPK];
                let mut best = 0usize;
                for m in 0..TOPK {
                    if c_ids[m] < 0 || (c_ids[m] as usize) >= valid_vocab || !c_vals[m].is_finite() {
                        scores[m] = f32::NEG_INFINITY;
                        continue;
                    }
                    let cid = (c_ids[m] as usize).min(book_vocab - 1);
                    let s_row = &sel.succ_book[cid * rank..(cid + 1) * rank];
                    let mut dot = 0.0f32;
                    for j in 0..rank {
                        dot += pg[j] * bf(s_row[j]);
                    }
                    let unary = if after_corr { c_vals[m] } else { softcap(c_vals[m], cap) };
                    let raw = unary + dot;
                    scores[m] = if after_corr { softcap(raw, cap) } else { raw };
                    if scores[m] > scores[best] {
                        best = m;
                    }
                }
                let mut z = 0.0f64;
                for &sc in &scores {
                    if sc.is_finite() {
                        z += ((sc - scores[best]) as f64).exp();
                    }
                }
                let prob = 1.0 / z.max(1.0);
                if t > 0 && conf_threshold > 0.0 && cum_prob * prob < conf_threshold {
                    break;
                }
                cum_prob *= prob;
                let chosen = if stochastic {
                    let u = next_u01_f64(rng_state.as_deref_mut().unwrap());
                    let (picked, kept) = sample_candidates_top_p_f64(
                        c_ids,
                        &scores,
                        best,
                        valid_vocab,
                        temperature,
                        top_p,
                        u,
                    );
                    dists.push(kept);
                    picked
                } else {
                    c_ids[best]
                };
                drafts.push(chosen);
                // Record distribution-only top-1 confidence (independent of stochastic RNG draw).
                slot_probs.push(prob);
                prev = (chosen.max(0) as usize).min(book_vocab - 1);
            }
        } else {
            let mut cum_prob = 1.0f64;
            for t in 0..n_draft {
                let c_ids = &ids_slice[t * TOPK..(t + 1) * TOPK];
                let c_vals = &vals_slice[t * TOPK..(t + 1) * TOPK];
                let mut scores = [f32::NEG_INFINITY; TOPK];
                let mut best = 0usize;
                for m in 0..TOPK {
                    if c_ids[m] >= 0 && (c_ids[m] as usize) < valid_vocab && c_vals[m].is_finite() {
                        scores[m] = softcap(c_vals[m], cap);
                        if scores[m] > scores[best] {
                            best = m;
                        }
                    }
                }
                let max_v = scores[best];
                let mut z = 0.0f64;
                if max_v.is_finite() {
                    for &v in &scores {
                        if v.is_finite() {
                            z += ((v - max_v) as f64).exp();
                        }
                    }
                }
                let prob = 1.0 / z.max(1.0);
                if t > 0 && conf_threshold > 0.0 && cum_prob * prob < conf_threshold {
                    break;
                }
                cum_prob *= prob;
                let chosen = if stochastic {
                    let u = next_u01_f64(rng_state.as_deref_mut().unwrap());
                    let (picked, kept) = sample_candidates_top_p_f64(
                        c_ids,
                        &scores,
                        best,
                        valid_vocab,
                        temperature,
                        top_p,
                        u,
                    );
                    dists.push(kept);
                    picked
                } else {
                    c_ids[best]
                };
                drafts.push(chosen);
                // Record distribution-only top-1 confidence (independent of stochastic RNG draw).
                slot_probs.push(prob);
            }
        }
        (drafts, dists, slot_probs)
    }

    fn select_draft_path_dice(
        &mut self,
        anchor: i32,
        pos: usize,
        n_draft: usize,
        conf_threshold: f64,
        dice_cfg: crate::dice::DiceConfig,
    ) -> (Vec<i32>, Vec<f64>) {
        #[inline]
        fn softcap(v: f32, cap: Option<f32>) -> f32 {
            if !v.is_finite() {
                return v;
            }
            match cap {
                Some(c) if c > 0.0 => c * (v / c).tanh(),
                _ => v,
            }
        }

        let ids_slice = &self.h_top_ids.as_i32_mut()[..n_draft * TOPK];
        let vals_slice = &self.h_top_vals.as_f32_mut()[..n_draft * TOPK];
        let valid_vocab = self.valid_vocab_size;
        let cap = self.cfg.final_logit_softcapping;
        let after_corr = self.cfg.selector_softcap_after_correction;
        let mut drafts = Vec::with_capacity(n_draft);
        let mut slot_probs = Vec::with_capacity(n_draft);

        if let Some(ref mut sel) = self.selector {
            let rank = sel.rank;
            let book_vocab = (sel.pred_book.len() / rank).max(1);
            let g_slice = &sel.h_g.as_f32_mut()[..n_draft * rank];
            let mut prev = (anchor.max(0) as usize).min(book_vocab - 1);
            let mut cum_prob = 1.0f64;
            let mut pg = vec![0.0f32; rank];
            let mut scores = [f32::NEG_INFINITY; TOPK];

            #[inline]
            fn bf(u: u16) -> f32 {
                f32::from_bits((u as u32) << 16)
            }

            for t in 0..n_draft {
                let g_row = &g_slice[t * rank..(t + 1) * rank];
                let p_row = &sel.pred_book[prev * rank..(prev + 1) * rank];
                for j in 0..rank {
                    pg[j] = bf(p_row[j]) * g_row[j];
                }
                let c_ids = &ids_slice[t * TOPK..(t + 1) * TOPK];
                let c_vals = &vals_slice[t * TOPK..(t + 1) * TOPK];
                for m in 0..TOPK {
                    if c_ids[m] < 0 || (c_ids[m] as usize) >= valid_vocab || !c_vals[m].is_finite() {
                        scores[m] = f32::NEG_INFINITY;
                        continue;
                    }
                    let cid = (c_ids[m] as usize).min(book_vocab - 1);
                    let s_row = &sel.succ_book[cid * rank..(cid + 1) * rank];
                    let mut dot = 0.0f32;
                    for j in 0..rank {
                        dot += pg[j] * bf(s_row[j]);
                    }
                    let unary = if after_corr { c_vals[m] } else { softcap(c_vals[m], cap) };
                    let raw = unary + dot;
                    scores[m] = if after_corr { softcap(raw, cap) } else { raw };
                }
                let draw_pos = (pos + 1 + t) as u64;
                let (chosen, r1, _, _) =
                    crate::dice::dice_select_top2(c_ids, &scores, valid_vocab, dice_cfg, draw_pos);
                if t > 0 && conf_threshold > 0.0 && cum_prob * r1 < conf_threshold {
                    break;
                }
                cum_prob *= r1;
                drafts.push(chosen);
                slot_probs.push(r1);
                prev = (chosen.max(0) as usize).min(book_vocab - 1);
            }
        } else {
            let mut cum_prob = 1.0f64;
            for t in 0..n_draft {
                let c_ids = &ids_slice[t * TOPK..(t + 1) * TOPK];
                let c_vals = &vals_slice[t * TOPK..(t + 1) * TOPK];
                let mut scores = [f32::NEG_INFINITY; TOPK];
                for m in 0..TOPK {
                    if c_ids[m] >= 0 && (c_ids[m] as usize) < valid_vocab && c_vals[m].is_finite() {
                        scores[m] = softcap(c_vals[m], cap);
                    }
                }
                let draw_pos = (pos + 1 + t) as u64;
                let (chosen, r1, _, _) =
                    crate::dice::dice_select_top2(c_ids, &scores, valid_vocab, dice_cfg, draw_pos);
                if t > 0 && conf_threshold > 0.0 && cum_prob * r1 < conf_threshold {
                    break;
                }
                cum_prob *= r1;
                drafts.push(chosen);
                slot_probs.push(r1);
            }
        }
        (drafts, slot_probs)
    }
}

/// 53-bit uniform draw in `[0, 1)`.
#[inline]
fn next_u01_f64(rng: &mut u64) -> f64 {
    let mut x = *rng;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15u64;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng = x;
    ((x.wrapping_mul(0x2545_F491_4F6C_DD1Du64) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Normalize candidate scores in `f64` with `temperature` + `top_p`, and draw one token
/// using a 53-bit `u in [0, 1)` from those exact normalized `f64` weights.
fn sample_candidates_top_p_f64(
    c_ids: &[i32],
    scores: &[f32],
    best: usize,
    valid_vocab: usize,
    temperature: f32,
    top_p: f32,
    u: f64,
) -> (i32, Vec<(usize, f64)>) {
    let inv_t = 1.0f64 / (temperature as f64).max(1e-5);
    let max_v = scores[best] as f64;
    let mut pairs: Vec<(usize, f64)> = (0..c_ids.len())
        .filter(|&m| c_ids[m] >= 0 && (c_ids[m] as usize) < valid_vocab && scores[m].is_finite())
        .map(|m| (c_ids[m] as usize, (((scores[m] as f64) - max_v) * inv_t).exp()))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let sum: f64 = pairs.iter().map(|&(_, p)| p).sum();
    if pairs.is_empty() || sum <= 0.0 {
        let fallback = c_ids[best].max(0);
        return (fallback, vec![(fallback as usize, 1.0)]);
    }
    let inv_sum = 1.0f64 / sum;
    let top_p_f64 = (top_p as f64).clamp(0.0, 1.0);
    let mut cum = 0.0f64;
    let mut kept = Vec::with_capacity(pairs.len());
    for (id, p) in pairs {
        let pn = p * inv_sum;
        kept.push((id, pn));
        cum += pn;
        if cum >= top_p_f64 {
            break;
        }
    }
    let renorm = 1.0f64 / cum;
    for &mut (_, ref mut pn) in &mut kept {
        *pn *= renorm;
    }
    let total: f64 = kept.iter().map(|&(_, pn)| pn).sum();
    let target = u.clamp(0.0, 1.0) * total;
    let mut acc = 0.0f64;
    let mut picked = kept
        .last()
        .map_or(c_ids[best].max(0), |&(id, _)| id as i32);
    for &(id, pn) in &kept {
        acc += pn;
        if target < acc {
            picked = id as i32;
            break;
        }
    }
    (picked, kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_flash_next_dflash2_config() {
        let dir = std::env::temp_dir().join(format!("m3tis_dfg_flash_next_{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2560,
            "intermediate_size": 7680,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "is_causal": false,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
            "sliding_window": 2048,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "sliding_attention"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248077,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [5, 15, 25, 35, 45]
            }
        }"#).unwrap();
        let cfg = DFlashGenConfig::from_dir(&dir);
        fs::remove_dir_all(&dir).unwrap();
        let cfg = cfg.unwrap();

        assert!(cfg.is_dflash2);
        assert_eq!(cfg.hidden_size, 2560);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.q_dim(), 4096);
        assert_eq!(cfg.kv_dim(), 1024);
        assert_eq!(cfg.rope_theta, 10_000.0);
        assert_eq!(cfg.layer_is_causal, vec![false; 5]);
        assert_eq!(cfg.layer_sliding_windows, vec![2048; 5]);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.target_layer_ids, vec![5, 15, 25, 35, 45]);
    }

    #[test]
    fn parse_inkling2_dflash2_config_fixture() {
        let dir = std::env::temp_dir().join(format!("m3tis_dfg_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (mode, expect_after) in [("after_correction", true), ("before_correction", false)] {
            let cfg_json = format!(
                r#"{{
                    "architectures": ["DFlashDraftModel"],
                    "num_hidden_layers": 5,
                    "hidden_size": 2304,
                    "intermediate_size": 6912,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "vocab_size": 201024,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 10000000.0,
                    "sliding_window": 2048,
                    "layer_types": [
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention"
                    ],
                    "dflash_config": {{
                        "block_size": 8,
                        "mask_token_id": 200056,
                        "conv_group_size": 16,
                        "selector_rank": 256,
                        "final_logit_softcapping": 30.0,
                        "selector_softcap_mode": "{mode}",
                        "target_layer_ids": [5, 23, 41, 48]
                    }}
                }}"#
            );
            std::fs::write(dir.join("config.json"), cfg_json).unwrap();
            assert!(is_dflash_dir(&dir));
            let cfg = DFlashGenConfig::from_dir(&dir).expect("parse fixture config");
            assert_eq!(cfg.num_layers, 5);
            assert_eq!(cfg.hidden_size, 2304);
            assert_eq!(cfg.intermediate_size, 6912);
            assert_eq!(cfg.num_attention_heads, 32);
            assert_eq!(cfg.num_key_value_heads, 8);
            assert_eq!(cfg.head_dim, 128);
            assert_eq!(cfg.vocab_size, 201_024);
            assert_eq!(cfg.block_size, 8);
            assert_eq!(cfg.mask_token_id, 200_056);
            assert_eq!(cfg.conv_group_size, 16);
            assert_eq!(cfg.selector_rank, 256);
            assert_eq!(cfg.target_layer_ids, vec![5, 23, 41, 48]);
            assert_eq!(cfg.final_logit_softcapping, Some(30.0));
            assert_eq!(cfg.selector_softcap_after_correction, expect_after);
            assert_eq!(cfg.layer_sliding_windows, vec![2048; 5]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_inkling2_dflash2_config_if_present() {
        let dir = Path::new("/home/riels/models/Inkling-2-Mini-DFlash2");
        if !dir.join("config.json").is_file() {
            return;
        }
        assert!(is_dflash_dir(dir));
        let cfg = DFlashGenConfig::from_dir(dir).expect("parse Inkling-2-Mini-DFlash2 config");
        assert_eq!(cfg.num_layers, 5);
        assert_eq!(cfg.hidden_size, 2304);
        assert_eq!(cfg.intermediate_size, 6912);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.vocab_size, 201_024);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.mask_token_id, 200_056);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.target_layer_ids, vec![5, 23, 41, 48]);
        assert_eq!(cfg.final_logit_softcapping, Some(30.0));
        assert!(cfg.selector_softcap_after_correction);
        assert_eq!(cfg.layer_sliding_windows, vec![2048; 5]);
    }

    #[test]
    fn sample_candidates_top_p_f64_preserves_53bit_draw_boundary() {
        // Two equally weighted tokens: 53-bit draw `0.5000000037252903` rounds to `0.5f32`,
        // which used to pick token 10 instead of token 20. Exact f64 sampling must pick 20
        // and emit the exact same normalized f64 weights consumed by the verifier.
        let c_ids = [10i32, 20];
        let scores = [0.0f32, 0.0];
        let u_just_above_half = 0.5000000037252903f64;
        assert_eq!(u_just_above_half as f32, 0.5f32);
        let (picked, dist) =
            sample_candidates_top_p_f64(&c_ids, &scores, 0, 100, 1.0, 1.0, u_just_above_half);
        assert_eq!(picked, 20);
        assert_eq!(dist, vec![(10, 0.5f64), (20, 0.5f64)]);

        let (picked_half, _) = sample_candidates_top_p_f64(&c_ids, &scores, 0, 100, 1.0, 1.0, 0.5);
        assert_eq!(picked_half, 20);
        let (picked_below, _) = sample_candidates_top_p_f64(
            &c_ids,
            &scores,
            0,
            100,
            1.0,
            1.0,
            0.5 - (1.0 / ((1u64 << 53) as f64)),
        );
        assert_eq!(picked_below, 10);
    }

    #[test]
    fn gpu_ingest_taps_does_not_leak_graphs_on_temporary_addresses() {
        let dir = Path::new("/home/riels/models/Qwen4-35B-A3B-Dflash2");
        if !dir.join("config.json").is_file() {
            return;
        }
        let ctx = m3tis_cuda::CudaContext::new(0).expect("CUDA context");
        let stream = ctx.stream().expect("stream");
        let lin = LinearKernels::load(&ctx).expect("linear kernels");
        let mut dr = DFlashGenDrafter::load(
            &ctx,
            &stream,
            &lin,
            dir,
            true,
            false,
            64,
            16,
            None,
            0.0,
        )
        .expect("load drafter");
        let row_bytes = dr.cfg.target_layer_ids.len() * dr.cfg.hidden_size * 2;
        let mut bufs = Vec::with_capacity(8);
        for i in 0..8usize {
            let b = ctx.alloc_device(row_bytes).expect("temp taps");
            stream.memset_d32_async(b.ptr(), 0, row_bytes / 4).unwrap();
            dr.ingest_taps(&stream, &lin, b.ptr(), 1, i, None).unwrap();
            bufs.push(b);
        }
        stream.synchronize().unwrap();
        assert_eq!(
            dr.ingest_graph_count(),
            0,
            "synchronous ingest_taps must not cache CUDA graphs on temporary addresses"
        );
        // Stable decode buffer via ingest_taps_async captures once and reuses.
        let stable = ctx.alloc_device(row_bytes).expect("stable taps");
        stream.memset_d32_async(stable.ptr(), 0, row_bytes / 4).unwrap();
        dr.ingest_taps_async(&stream, &lin, stable.ptr(), 1, 8, None).unwrap();
        dr.ingest_taps_async(&stream, &lin, stable.ptr(), 1, 9, None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(dr.ingest_graph_count(), 1);
    }
}
