//! Clean-room runtime-parameterized DFlash v1 (`35B`, `397B`) and DFlash2 (`122B`) speculative drafter
//! (algorithm after z-lab/dflash, MIT).
//!
//! Dynamically parameterized from `config.json`:
//! - Arbitrary `hidden_size` (`2048`/`3072`/`4096`), `intermediate_size`, `num_hidden_layers` (`6`)
//! - Supports `Q_DIM != D` (e.g. `QH=32, HD=128 -> Q_DIM=4096` with `D=2048` on 35B or `D=3072` on 122B!)
//! - Per-layer `sliding_attention` (`win=4096` or `2048`) and `full_attention` KV rings
//! - Auto-detects DFlash2 dynamic 2-tap grouped convs + host-RAM bigram candidate selector (`122B-DFlash2`)
//! - Auto-loads optional `mask_embedding.safetensors` for exact mask-token embeddings
//! - Shares target's `embed_tokens` and `lm_head` (zero duplicate embedding/head VRAM!)

use m3tis_cuda::dflash_gen::DFlashGenKernels;
use m3tis_cuda::linear::{LinearKernels, Q4Weight};
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, PinnedHostBuf, Stream};
use m3tis_format::exl3_ref::{f16_to_f32, f32_to_bf16};
use m3tis_format::json::{parse_json, JsonVal};
use m3tis_format::safetensors::SafetensorsIndex;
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
    pub layer_sliding_windows: Vec<usize>, // 0 = full attention
    pub layer_is_causal: Vec<bool>,        // per-layer block causality (z-lab/dflash semantics)
    pub is_dflash2: bool,
}

impl DFlashGenConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, Box<dyn Error>> {
        let raw = fs::read(dir.join("config.json"))?;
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
            layer_sliding_windows,
            layer_is_causal,
            is_dflash2,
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
    Bf16 { buf: DeviceBuf, n: usize, k: usize },
}

impl DfLinear {
    fn vram_bytes(&self) -> usize {
        match self {
            DfLinear::Q4(q) => q.vram_bytes(),
            DfLinear::Bf16 { buf, .. } => buf.len(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        lin: &LinearKernels,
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
    q_proj: DfLinear,
    k_proj: DfLinear,
    v_proj: DfLinear,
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
    fc: DfLinear,
    hnorm: DeviceBuf,
    norm: DeviceBuf,
    layers: Vec<DfLayer>,
    selector: Option<DfSelector>,
    pub mask_embedding_bf16: Option<Vec<u16>>,
    pub from_pos: i64,
    max_ingest: usize,
    // Context ingest scratch
    c1: DeviceBuf,   // [max_ingest, D] bf16
    ctx: DeviceBuf,  // [max_ingest, D] bf16
    ck: DeviceBuf,   // [max_ingest, kv_dim] bf16
    cv: DeviceBuf,   // [max_ingest, kv_dim] bf16
    // Block pass scratch (M = block_size)
    h_emb: PinnedHostBuf, // [M, D] bf16
    x: DeviceBuf,         // [M, D] bf16
    y: DeviceBuf,         // [M, D] bf16
    y2: DeviceBuf,        // [M, D] bf16
    dyn_w: Option<DeviceBuf>, // [M, 4 * groups] bf16 (DFlash2 only)
    q: DeviceBuf,         // [M, q_dim] bf16
    kb: DeviceBuf,        // [M, kv_dim] bf16
    vb: DeviceBuf,        // [M, kv_dim] bf16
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
    pub vram_bytes: usize,
    pub load_secs: f64,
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
    if pack_q4 && k % 64 == 0 {
        let q4 = lin.pack_bf16_to_q4(ctx, stream, d_bf16.ptr(), n, k)?;
        stream.synchronize()?;
        Ok(DfLinear::Q4(q4))
    } else {
        stream.synchronize()?;
        Ok(DfLinear::Bf16 { buf: d_bf16, n, k })
    }
}

fn load_fused_gate_up(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    lin: &LinearKernels,
    st: &SafetensorsIndex,
    gate_name: &str,
    up_name: &str,
    pack_q4: bool,
) -> Result<DfLinear, Box<dyn Error>> {
    let gloc = st.get(gate_name)?;
    let uloc = st.get(up_name)?;
    let n = gloc.shape[0] + uloc.shape[0];
    let k = gloc.shape[1];
    let g_bf16 = to_bf16_vec(&st.read_vec(gate_name)?, &gloc.dtype)?;
    let u_bf16 = to_bf16_vec(&st.read_vec(up_name)?, &uloc.dtype)?;
    let mut fused = Vec::with_capacity(g_bf16.len() + u_bf16.len());
    fused.extend_from_slice(&g_bf16);
    fused.extend_from_slice(&u_bf16);
    let d_bf16 = ctx.alloc_device(fused.len() * 2)?;
    unsafe {
        stream.htod_async(d_bf16.ptr(), fused.as_ptr() as *const u8, fused.len() * 2)?;
    }
    if pack_q4 && k % 64 == 0 {
        let q4 = lin.pack_bf16_to_q4(ctx, stream, d_bf16.ptr(), n, k)?;
        stream.synchronize()?;
        Ok(DfLinear::Q4(q4))
    } else {
        stream.synchronize()?;
        Ok(DfLinear::Bf16 { buf: d_bf16, n, k })
    }
}

impl DFlashGenDrafter {
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        lin: &LinearKernels,
        drafter_dir: &Path,
        pack_q4: bool,
        max_ctx: usize,
        max_ingest: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let t0 = Instant::now();
        let cfg = DFlashGenConfig::from_dir(drafter_dir)?;
        let kernels = DFlashGenKernels::load(ctx)?;
        let st = SafetensorsIndex::open_dir(drafter_dir)?;

        let d = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let qh = cfg.num_attention_heads;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let block = cfg.block_size;
        let n_draft_max = block.saturating_sub(1).max(1);

        // Optional exact mask_embedding.safetensors (e.g. Ornith-1.5-122B-DFlash2)
        let mask_embedding_bf16 = {
            let mp = drafter_dir.join("mask_embedding.safetensors");
            if mp.exists() {
                // Find the single tensor inside mask_embedding.safetensors
                let mut found = None;
                for (name, loc) in &st.tensors {
                    if st.shards[loc.shard_idx].file_name().and_then(|s| s.to_str())
                        == Some("mask_embedding.safetensors")
                    {
                        let raw = st.read_vec(name)?;
                        let bf = to_bf16_vec(&raw, &loc.dtype)?;
                        if bf.len() == d {
                            found = Some(bf);
                            break;
                        }
                    }
                }
                found
            } else {
                None
            }
        };

        let mut vram = 0usize;
        let fc = load_linear(ctx, stream, lin, &st, "fc.weight", pack_q4)?;
        let hnorm = load_bf16_buf(ctx, stream, &st, "hidden_norm.weight")?;
        let norm = load_bf16_buf(ctx, stream, &st, "norm.weight")?;
        vram += fc.vram_bytes() + hnorm.len() + norm.len();

        let has_conv = st.tensors.contains_key("layers.0.attention_conv.base_kernel");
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
                let a_proj = load_linear(
                    ctx, stream, lin, &st, &format!("{lp}.attention_conv.kernel_projection.weight"), pack_q4,
                )?;
                let m_proj = load_linear(
                    ctx, stream, lin, &st, &format!("{lp}.mlp_conv.kernel_projection.weight"), pack_q4,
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

            let q_proj = load_linear(ctx, stream, lin, &st, &format!("{lp}.self_attn.q_proj.weight"), pack_q4)?;
            let k_proj = load_linear(ctx, stream, lin, &st, &format!("{lp}.self_attn.k_proj.weight"), pack_q4)?;
            let v_proj = load_linear(ctx, stream, lin, &st, &format!("{lp}.self_attn.v_proj.weight"), pack_q4)?;
            let o_proj = load_linear(ctx, stream, lin, &st, &format!("{lp}.self_attn.o_proj.weight"), pack_q4)?;
            let gate_up_proj = load_fused_gate_up(
                ctx,
                stream,
                lin,
                &st,
                &format!("{lp}.mlp.gate_proj.weight"),
                &format!("{lp}.mlp.up_proj.weight"),
                pack_q4,
            )?;
            let down_proj = load_linear(ctx, stream, lin, &st, &format!("{lp}.mlp.down_proj.weight"), pack_q4)?;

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
                + q_proj.vram_bytes()
                + k_proj.vram_bytes()
                + v_proj.vram_bytes()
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
                q_proj,
                k_proj,
                v_proj,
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

        let selector = if st.tensors.contains_key("candidate_selector.hidden_projection.weight") {
            let hproj = load_bf16_buf(ctx, stream, &st, "candidate_selector.hidden_projection.weight")?;
            let ploc = st.get("candidate_selector.predecessor_codebook")?;
            let sloc = st.get("candidate_selector.successor_codebook")?;
            let pred_book = to_bf16_vec(&st.read_vec("candidate_selector.predecessor_codebook")?, &ploc.dtype)?;
            let succ_book = to_bf16_vec(&st.read_vec("candidate_selector.successor_codebook")?, &sloc.dtype)?;
            let rank = cfg.selector_rank;
            let g_dev = ctx.alloc_device(n_draft_max * rank * 4)?;
            let h_g = ctx.alloc_pinned(n_draft_max * rank * 4)?;
            vram += hproj.len() + g_dev.len();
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

        let mut alloc_d = |bytes: usize| -> Result<DeviceBuf, Box<dyn Error>> {
            let b = ctx.alloc_device(bytes.max(4))?;
            vram += b.len();
            Ok(b)
        };

        let mi = max_ingest.max(block);
        let c1 = alloc_d(mi * d * 2)?;
        let ctx_buf = alloc_d(mi * d * 2)?;
        let ck = alloc_d(mi * kv_dim * 2)?;
        let cv = alloc_d(mi * kv_dim * 2)?;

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
        let q = alloc_d(block * q_dim * 2)?;
        let kb = alloc_d(block * kv_dim * 2)?;
        let vb = alloc_d(block * kv_dim * 2)?;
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

        drop(alloc_d);
        stream.synchronize()?;

        Ok(Self {
            cfg,
            kernels,
            fc,
            hnorm,
            norm,
            layers,
            selector,
            mask_embedding_bf16,
            from_pos: 0,
            max_ingest: mi,
            c1,
            ctx: ctx_buf,
            ck,
            cv,
            h_emb,
            x,
            y,
            y2,
            dyn_w,
            q,
            kb,
            vb,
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
            vram_bytes: vram,
            load_secs: t0.elapsed().as_secs_f64(),
        })
    }

    pub fn reset(&mut self, from_pos: i64) {
        self.from_pos = from_pos;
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
        mut ctx_log: Option<&mut Vec<u16>>,
    ) -> Result<(), Box<dyn Error>> {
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
            self.fc.apply(lin, stream, src, concat_d, self.c1.ptr(), d, m, false)?;
            self.kernels.rmsnorm(
                stream,
                self.c1.ptr(),
                self.hnorm.ptr(),
                self.ctx.ptr(),
                m,
                d,
                self.cfg.rms_norm_eps,
            )?;
            if let Some(ref mut log) = ctx_log {
                let start = log.len();
                log.resize(start + m * d, 0);
                unsafe {
                    stream.dtoh_async(log[start..].as_mut_ptr() as *mut u8, self.ctx.ptr(), m * d * 2)?;
                }
            }
            self.ingest_ctx_chunk(stream, lin, self.ctx.ptr(), m, pos0 + off)?;
            off += m;
        }
        Ok(())
    }

    /// Replay saved `ctx_bf16[rows, D]` from host RAM directly into all drafter KV rings (takes < 0.5 ms!).
    pub fn ingest_saved_ctx_host(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        ctx_host: &[u16],
        pos0: usize,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden_size;
        let rows = ctx_host.len() / d;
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
            self.ingest_ctx_chunk(stream, lin, self.ctx.ptr(), m, pos0 + off)?;
            off += m;
        }
        Ok(())
    }

    fn ingest_ctx_chunk(
        &self,
        stream: &Stream,
        lin: &LinearKernels,
        ctx_ptr: CuDevicePtr,
        m: usize,
        pos0: usize,
    ) -> Result<(), Box<dyn Error>> {
        let d = self.cfg.hidden_size;
        let kv_dim = self.cfg.kv_dim();
        let kvh = self.cfg.num_key_value_heads;
        for lw in &self.layers {
            lw.k_proj.apply(lin, stream, ctx_ptr, d, self.ck.ptr(), kv_dim, m, false)?;
            lw.v_proj.apply(lin, stream, ctx_ptr, d, self.cv.ptr(), kv_dim, m, false)?;
            self.kernels.ctx_kv(
                stream,
                self.ck.ptr(),
                self.cv.ptr(),
                lw.k_norm.ptr(),
                lw.ring_k.ptr(),
                lw.ring_v.ptr(),
                m,
                kvh,
                lw.ring_cap,
                pos0 as i64,
                self.cfg.rms_norm_eps,
                self.cfg.rope_theta,
            )?;
        }
        Ok(())
    }

    /// Propose up to `max_drafts` (`<= block_size - 1`) speculative draft tokens following `anchor` at `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose<G, H>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        mut gather_bf16: G,
        mut apply_lm_head: H,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
    ) -> Result<Vec<i32>, Box<dyn Error>>
    where
        G: FnMut(&[i32], Option<&[u16]>, &mut [u16]),
        H: FnMut(&Stream, CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
    {
        let block_cap = self.cfg.block_size;
        let n_draft = max_drafts.min(block_cap.saturating_sub(1)).max(1);
        let block = (n_draft + 1).min(block_cap);
        let d = self.cfg.hidden_size;
        let ff = self.cfg.intermediate_size;
        let qh = self.cfg.num_attention_heads;
        let kvh = self.cfg.num_key_value_heads;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

        // 1. Build block input embeddings `[anchor, mask, mask, ..., mask]` (full `block` rows for in-distribution attn!)
        let mut block_toks = vec![self.cfg.mask_token_id; block];
        block_toks[0] = anchor;
        let emb_slice = unsafe {
            std::slice::from_raw_parts_mut(self.h_emb.as_mut_ptr() as *mut u16, block * d)
        };
        gather_bf16(&block_toks, self.mask_embedding_bf16.as_deref(), emb_slice);
        unsafe {
            stream.htod_async(self.x.ptr(), self.h_emb.as_ptr(), block * d * 2)?;
        }

        // 2. Run all 6 Qwen3 block-diffusion layers (with optional DFlash2 2-tap dynamic convs!)
        for lw in &self.layers {
            self.kernels.rmsnorm(stream, self.x.ptr(), lw.in_norm.ptr(), self.y.ptr(), block, d, eps)?;
            let attn_in = if let Some(ref conv) = lw.conv {
                let dyn_ptr = self.dyn_w.as_ref().unwrap().ptr();
                let dyn_dim = 4 * (d / self.cfg.conv_group_size);
                conv.a_proj.apply(lin, stream, self.y.ptr(), d, dyn_ptr, dyn_dim, block, false)?;
                self.kernels.conv(
                    stream, self.y.ptr(), dyn_ptr, 0, conv.a_base.ptr(), self.y2.ptr(),
                    block, d, self.cfg.conv_group_size, block, false,
                )?;
                self.y2.ptr()
            } else {
                self.y.ptr()
            };

            lw.q_proj.apply(lin, stream, attn_in, d, self.q.ptr(), q_dim, block, false)?;
            lw.k_proj.apply(lin, stream, attn_in, d, self.kb.ptr(), kv_dim, block, false)?;
            lw.v_proj.apply(lin, stream, attn_in, d, self.vb.ptr(), kv_dim, block, false)?;
            self.kernels.block_qk_rope(
                stream,
                self.q.ptr(),
                self.kb.ptr(),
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
            )?;
            self.kernels.attn(
                stream,
                self.q.ptr(),
                self.kb.ptr(),
                self.vb.ptr(),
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
            )?;
            lw.o_proj.apply(lin, stream, self.att.ptr(), q_dim, self.a_buf.ptr(), d, block, false)?;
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
                conv.m_proj.apply(lin, stream, self.y.ptr(), d, dyn_ptr, dyn_dim, block, false)?;
                self.kernels.conv(
                    stream, self.y.ptr(), dyn_ptr, 0, conv.m_base.ptr(), self.y2.ptr(),
                    block, d, self.cfg.conv_group_size, block, false,
                )?;
                self.y2.ptr()
            } else {
                self.y.ptr()
            };
            lw.gate_up_proj.apply(lin, stream, mlp_in, d, self.mlp_gu.ptr(), 2 * ff, block, false)?;
            lin.swiglu_split_bf16(stream, self.mlp_gu.ptr(), self.mlp_act.ptr(), block, ff, 0.0)?;
            lw.down_proj.apply(lin, stream, self.mlp_act.ptr(), ff, self.a_buf.ptr(), d, block, false)?;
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
            self.cfg.vocab_size,
            n_draft,
            self.pv.ptr(),
            self.pi.ptr(),
            self.d_top_ids.ptr(),
            self.d_top_vals.ptr(),
        )?;

        if let Some(ref mut sel) = self.selector {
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
            unsafe {
                stream.dtoh_async(sel.h_g.as_mut_ptr(), sel.g_dev.ptr(), n_draft * sel.rank * 4)?;
            }
        }
        unsafe {
            stream.dtoh_async(self.h_top_ids.as_mut_ptr(), self.d_top_ids.ptr(), n_draft * TOPK * 4)?;
            stream.dtoh_async(self.h_top_vals.as_mut_ptr(), self.d_top_vals.ptr(), n_draft * TOPK * 4)?;
        }
        stream.synchronize()?;

        let ids_slice = &self.h_top_ids.as_i32_mut()[..n_draft * TOPK];
        let vals_slice = &self.h_top_vals.as_f32_mut()[..n_draft * TOPK];
        let mut drafts = Vec::with_capacity(n_draft);

        if let Some(ref mut sel) = self.selector {
            // DFlash2 sequential bigram codebook selector (~5 us on CPU!)
            let rank = sel.rank;
            let g_slice = &sel.h_g.as_f32_mut()[..n_draft * rank];
            let mut prev = (anchor.max(0) as usize).min(self.cfg.vocab_size - 1);
            let mut cum_prob = 1.0f64;
            let mut pg = vec![0.0f32; rank];
            let mut scores = [0.0f32; TOPK];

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
                    let cid = (c_ids[m].max(0) as usize).min(self.cfg.vocab_size - 1);
                    let s_row = &sel.succ_book[cid * rank..(cid + 1) * rank];
                    let mut dot = 0.0f32;
                    for j in 0..rank {
                        dot += pg[j] * bf(s_row[j]);
                    }
                    scores[m] = c_vals[m] + dot;
                    if scores[m] > scores[best] {
                        best = m;
                    }
                }
                let mut z = 0.0f64;
                for &sc in &scores {
                    z += ((sc - scores[best]) as f64).exp();
                }
                let prob = 1.0 / z;
                if t > 0 && conf_threshold > 0.0 && cum_prob * prob < conf_threshold {
                    break;
                }
                cum_prob *= prob;
                let chosen = c_ids[best];
                drafts.push(chosen);
                prev = (chosen.max(0) as usize).min(self.cfg.vocab_size - 1);
            }
        } else {
            // DFlash v1 parallel greedy argmax (with optional top-16 confidence truncation)
            let mut cum_prob = 1.0f64;
            for t in 0..n_draft {
                let c_ids = &ids_slice[t * TOPK..(t + 1) * TOPK];
                let c_vals = &vals_slice[t * TOPK..(t + 1) * TOPK];
                if conf_threshold > 0.0 {
                    let max_v = c_vals[0];
                    let mut z = 0.0f64;
                    for &v in c_vals {
                        z += ((v - max_v) as f64).exp();
                    }
                    let prob = 1.0 / z;
                    if t > 0 && cum_prob * prob < conf_threshold {
                        break;
                    }
                    cum_prob *= prob;
                }
                drafts.push(c_ids[0]);
            }
        }
        Ok(drafts)
    }
}
