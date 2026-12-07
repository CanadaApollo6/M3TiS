//! Clean-room Apache-2.0 Inkling-2-Mini DSpark + Markov RNN MTP Speculative Drafter (`mtp.safetensors`).
//!
//! Architecture (`mtp_config` in Inkling-2-Mini `config.json`):
//! - 3 dense transformer draft layers (`layers.0..2`), `hidden_size = 2304`, `nh_q = 24`, `nh_kv = 8`,
//!   `head_dim = 128`, `intermediate_size = 9216`, `rope_theta = 1e6`, `rms_norm_eps = 1e-6`.
//! - Local SWA layers `[0, 2]` (`sliding_window_size = 1024`, circular KV cap `2048`), global layer `[1]`.
//! - `block_size = 8` (`1` anchor token + `7` `mask_embed` tokens -> predicts `n_spec = 7` draft tokens).
//! - Target hidden-state taps `[5, 23, 41, 48]` mixed via `fuse_alpha = softmax(fuse_weight)` (`[4, 4]`)
//!   + per-layer `dflare_norm` for context K/V (rows `0..2`) and `f_rnn` (row `3`).
//! - Sequential recurrent Markov head (`markov_rank = 256`, `markov_w1` host-resident = `0 VRAM`,
//!   `fold_weight = lm_head @ hidden_out.weight` folded once on GPU at load time into Q4/BF16).

use std::error::Error;
use std::path::Path;
use std::sync::Arc;

use m3tis_cuda::inkling2_dspark::Inkling2DSparkKernels;
use m3tis_cuda::inkling2_ops::Inkling2OpsKernels;
use m3tis_cuda::linear::{LinearKernels, Q4Weight};
use m3tis_cuda::tiered_kv::{TieredKvConfig, TieredKvKernels, TieredKvLayer, TieredKvSnapshot};
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, PinnedHostBuf, Stream};
use m3tis_format::json::{JsonVal, parse_json};
use m3tis_format::safetensors::{fast_digest_bytes, SafetensorsIndex};

#[derive(Debug, Clone)]
pub struct Inkling2DSparkConfig {
    pub hidden: usize,
    pub num_layers: usize,
    pub nh_q: usize,
    pub nh_kv: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub is_local: Vec<bool>,
    pub sliding_window: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub target_layer_ids: Vec<usize>,
    pub unpadded_vocab_size: usize,
    pub final_logit_softcap: f32,
    pub config_digest: u64,
}

impl Inkling2DSparkConfig {
    pub fn from_config_json(
        ckpt_dir: &Path,
        unpadded_vocab_size: usize,
        final_logit_softcap: f32,
    ) -> Result<Option<Self>, Box<dyn Error>> {
        let raw = std::fs::read(ckpt_dir.join("config.json"))?;
        let config_digest = fast_digest_bytes(0xcbf2_9ce4_8422_2325, &raw);
        let root = parse_json(&raw).map_err(|e| format!("parse config.json: {e}"))?;
        let Some(mtp) = root.get("mtp_config") else {
            return Ok(None);
        };
        if matches!(mtp, JsonVal::Null) {
            return Ok(None);
        }
        let get_u = |k: &str, def: usize| -> usize {
            mtp.get(k)
                .and_then(|v| v.as_i64())
                .map(|v| v as usize)
                .unwrap_or(def)
        };
        let get_f = |k: &str, def: f32| -> f32 {
            mtp.get(k)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(def)
        };
        let num_layers = get_u("num_hidden_layers", 3);
        let mut is_local = vec![false; num_layers];
        if let Some(arr) = mtp.get("local_layer_ids").and_then(|v| v.as_arr()) {
            for item in arr {
                if let Some(i) = item.as_i64() {
                    if (i as usize) < num_layers {
                        is_local[i as usize] = true;
                    }
                }
            }
        } else {
            if num_layers >= 3 {
                is_local[0] = true;
                is_local[2] = true;
            }
        }
        let mut target_layer_ids = Vec::new();
        if let Some(arr) = mtp.get("target_layer_ids").and_then(|v| v.as_arr()) {
            for item in arr {
                if let Some(i) = item.as_i64() {
                    target_layer_ids.push(i as usize);
                }
            }
        }
        if target_layer_ids.is_empty() {
            target_layer_ids = vec![5, 23, 41, 48];
        }
        Ok(Some(Self {
            hidden: get_u("hidden_size", 2304),
            num_layers,
            nh_q: get_u("num_attention_heads", 24),
            nh_kv: get_u("num_key_value_heads", 8),
            head_dim: get_u("head_dim", 128),
            inter: get_u("intermediate_size", 9216),
            rms_eps: get_f("rms_norm_eps", 1e-6),
            rope_theta: get_f("rope_theta", 1_000_000.0),
            is_local,
            sliding_window: get_u("sliding_window_size", 1024),
            block_size: get_u("block_size", 8),
            markov_rank: get_u("markov_rank", 256),
            target_layer_ids,
            unpadded_vocab_size,
            final_logit_softcap,
            config_digest,
        }))
    }

    pub fn n_spec(&self) -> usize {
        self.block_size.saturating_sub(1)
    }
}

pub enum DraftLinear {
    Bf16 { buf: DeviceBuf, n: usize, k: usize },
    Q4(Q4Weight),
}

impl DraftLinear {
    fn from_bf16_gpu(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        lin: &LinearKernels,
        d_bf16: CuDevicePtr,
        n: usize,
        k: usize,
        pack_q4: bool,
    ) -> Result<Self, Box<dyn Error>> {
        if pack_q4 && k % 64 == 0 {
            let q4 = lin.pack_bf16_to_q4(ctx, stream, d_bf16, n, k)?;
            Ok(Self::Q4(q4))
        } else {
            let buf = ctx.alloc_device(n * k * 2)?;
            stream.dtod_async(buf.ptr(), d_bf16, n * k * 2)?;
            Ok(Self::Bf16 { buf, n, k })
        }
    }

    pub fn forward(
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
            Self::Bf16 { buf, n, k } => {
                lin.linear_bf16(stream, x_ptr, x_stride, buf.ptr(), out_ptr, out_stride, rows, *n, *k, out_f32)?;
            }
            Self::Q4(w) => {
                lin.linear_q4(stream, x_ptr, x_stride, w, out_ptr, out_stride, rows, out_f32)?;
            }
        }
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Bf16 { buf, .. } => buf.len(),
            Self::Q4(w) => w.qdata.len() + w.scales.len(),
        }
    }
}

struct DraftLayer {
    is_local: bool,
    dflare_norm: DeviceBuf,
    input_layernorm: DeviceBuf,
    post_attention_layernorm: DeviceBuf,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    k_norm_ctx: DeviceBuf,
    qkv_proj: DraftLinear,
    kv_proj_ctx: DraftLinear,
    o_proj: DraftLinear,
    gate_up_proj: DraftLinear,
    down_proj: DraftLinear,
    kv: TieredKvLayer,
}

impl DraftLayer {
    fn weights_vram_bytes(&self) -> usize {
        self.dflare_norm.len()
            + self.input_layernorm.len()
            + self.post_attention_layernorm.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.k_norm_ctx.len()
            + self.qkv_proj.vram_bytes()
            + self.kv_proj_ctx.vram_bytes()
            + self.o_proj.vram_bytes()
            + self.gate_up_proj.vram_bytes()
            + self.down_proj.vram_bytes()
    }

    fn kv_vram_bytes(&self) -> usize {
        self.kv.vram_bytes()
    }
}

pub struct DraftKvSnapshot {
    pub kv_layers: Vec<TieredKvSnapshot>,
    pub f_rnn: Vec<u8>,
}

pub struct Inkling2DSparkDrafter {
    pub cfg: Inkling2DSparkConfig,
    pub dspark: Inkling2DSparkKernels,
    pub tkv: TieredKvKernels,
    fuse_alpha: DeviceBuf, // [4, 4] F32
    _mask_embed: DeviceBuf, // [D] BF16 (prefilled into block_x[1..block_size])
    norm_w: DeviceBuf,     // [D] BF16
    layers: Vec<DraftLayer>,
    // Markov head
    markov_dflare_norm: DeviceBuf, // [D] BF16
    markov_w1_pinned: PinnedHostBuf, // [padded_vocab, markov_rank] BF16 in zero-copy pinned host RAM (`0 VRAM`)
    markov_w1_dev: CuDevicePtr,      // UVA GPU pointer into `markov_w1_pinned`
    markov_w1_vocab: usize,
    rnn_proj_state: DeviceBuf,     // [3*rank, 2*rank] BF16
    rnn_proj_ctx: DeviceBuf,       // [3*rank, 2*D] BF16
    rnn_bias_f32: DeviceBuf,       // [3*rank] F32
    fold_weight: DraftLinear,      // [unpadded_vocab, markov_rank] (Q4 = 27 MiB or BF16 = 98 MiB)
    fold_bias: DeviceBuf,          // [unpadded_vocab] BF16
    // Persistent recurrent context (`f_rnn [D]` BF16) + scratch buffers
    f_rnn: DeviceBuf,
    block_x: DeviceBuf,      // [block_size, D] BF16 (rows 1..7 prefilled with mask_embed)
    block_res: DeviceBuf,    // [block_size, D] BF16
    block_h: DeviceBuf,      // [block_size, D] BF16
    qkv_buf: DeviceBuf,      // [block_size, (nh_q + 2*nh_kv) * head_dim] BF16
    attn_out: DeviceBuf,     // [block_size, nh_q * head_dim] BF16
    o_buf: DeviceBuf,        // [block_size, D] BF16
    mlp_gu: DeviceBuf,       // [block_size, 2 * inter] BF16
    mlp_mid: DeviceBuf,      // [block_size, inter] BF16
    sk_m: DeviceBuf,         // [block_size, nh_q, 16] F32
    sk_l: DeviceBuf,         // [block_size, nh_q, 16] F32
    sk_o: DeviceBuf,         // [block_size, nh_q, 16, 128] F32
    // Context ingest scratch (sized for up to `max_ctx_rows` rows)
    max_ctx_rows: usize,
    ctx_mixed: DeviceBuf,    // [max_ctx_rows, D] BF16
    ctx_kv: DeviceBuf,       // [max_ctx_rows, 2 * nh_kv * head_dim] BF16
    // Markov sampling scratch
    base_logits: DeviceBuf,  // [n_spec, unpadded_vocab] BF16 (~2.8 MiB)
    markov_ctx_in: DeviceBuf, // [n_spec, 2 * D] BF16
    markov_ctx_f32: DeviceBuf, // [n_spec, 3 * rank] F32
    step_in: DeviceBuf,      // [2 * rank] BF16 (`[state, markov_w1[prev]]`)
    step_raw: DeviceBuf,     // [3 * rank] F32
    state_a: DeviceBuf,      // [rank] BF16
    state_b: DeviceBuf,      // [rank] BF16
    latent: DeviceBuf,       // [rank] BF16
    step_bias: DeviceBuf,    // [unpadded_vocab] BF16
    argmax_vals: DeviceBuf,  // [256] F32
    argmax_ids: DeviceBuf,   // [256] I32
    drafted_ids_dev: DeviceBuf, // [1 + n_spec] I32 (`[anchor, d0..d_{n_spec-1}]`)
    drafted_ids_pin: PinnedHostBuf, // [n_spec] I32
    anchor_emb_pin: PinnedHostBuf,  // [D] BF16
    step_logits_f32: DeviceBuf, // [unpadded_vocab] F32 (used when temperature > 0)
    // Reusable target taps buffer `[max_ctx_rows, 4, D]` BF16
    pub taps_buf: DeviceBuf,
    vram_bytes: usize,
    pub pack_mode: u8,
    pub content_digest: u64,
}

fn upload_raw(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    idx: &SafetensorsIndex,
    name: &str,
) -> Result<DeviceBuf, Box<dyn Error>> {
    let raw = idx.read_vec(name)?;
    let buf = ctx.alloc_device(raw.len())?;
    unsafe {
        stream.htod_async(buf.ptr(), raw.as_ptr(), raw.len())?;
    }
    Ok(buf)
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn read_bf16_vec(idx: &SafetensorsIndex, name: &str) -> Result<Vec<u16>, Box<dyn Error>> {
    let raw = idx.read_vec(name)?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

impl Inkling2DSparkDrafter {
    /// Load `mtp.safetensors` and stream-fold `markov_head.hidden_out` into `model.llm.unembed.weight` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        lin: &LinearKernels,
        ckpt_dir: &Path,
        cfg: Inkling2DSparkConfig,
        model_idx: &SafetensorsIndex,
        lm_head_name: &str,
        max_ctx: usize,
        max_ctx_rows: usize,
        pack_drafter_q4: bool,
        pack_head_q4: bool,
        tiered_kv: TieredKvConfig,
    ) -> Result<Self, Box<dyn Error>> {
        let mtp_path = ckpt_dir.join("mtp.safetensors");
        let mut idx = SafetensorsIndex::open_file(&mtp_path)?;
        idx.enable_content_digest();
        let pack_mode: u8 = ((pack_drafter_q4 as u8) << 1) | (pack_head_q4 as u8);
        let dspark = Inkling2DSparkKernels::load(ctx)?;
        let tkv = TieredKvKernels::load(ctx)?;

        let d = cfg.hidden;
        let q_dim = cfg.nh_q * cfg.head_dim;
        let kv_dim = cfg.nh_kv * cfg.head_dim;
        let rank = cfg.markov_rank;
        let vocab = cfg.unpadded_vocab_size;

        // One normalized tap mixture per draft layer, plus one for the Markov head.
        let fw_u16 = read_bf16_vec(&idx, "fuse_weight")?;
        let n_rows_fw = cfg.num_layers + 1;
        let n_taps = cfg.target_layer_ids.len();
        if fw_u16.len() != n_rows_fw * n_taps {
            return Err(format!("DSpark fuse_weight must have shape [{n_rows_fw}, {n_taps}]").into());
        }
        let mut alpha_host = vec![0.0f32; n_rows_fw * n_taps];
        for r in 0..n_rows_fw {
            let row = &fw_u16[r * n_taps..(r + 1) * n_taps];
            let max_v = row.iter().map(|&b| bf16_to_f32(b)).fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for c in 0..n_taps {
                let e = (bf16_to_f32(row[c]) - max_v).exp();
                alpha_host[r * n_taps + c] = e;
                sum += e;
            }
            for c in 0..n_taps {
                alpha_host[r * n_taps + c] /= sum;
            }
        }
        let fuse_alpha = ctx.alloc_device(alpha_host.len() * 4)?;
        unsafe {
            stream.htod_async(fuse_alpha.ptr(), alpha_host.as_ptr() as *const u8, alpha_host.len() * 4)?;
        }

        let mask_embed = upload_raw(ctx, stream, &idx, "mask_embed")?;
        let norm_w = upload_raw(ctx, stream, &idx, "norm.weight")?;

        // Reuse staging for stacked QKV, stacked gate/up, and unembed chunks.
        let max_layer_rows = (q_dim + 2 * kv_dim).max(2 * cfg.inter).max(4096);
        let max_layer_bytes = max_layer_rows * d * 2;
        let d_stage = ctx.alloc_device(max_layer_bytes)?;

        let load_stacked_linear = |names: &[String], out_rows: usize, in_cols: usize| -> Result<DraftLinear, Box<dyn Error>> {
            let mut cat = Vec::with_capacity(out_rows * in_cols * 2);
            for nm in names {
                let raw = idx.read_vec(nm)?;
                cat.extend_from_slice(&raw);
            }
            if cat.len() != out_rows * in_cols * 2 || cat.len() > d_stage.len() {
                return Err(format!("DSpark weights {names:?} do not fit [{out_rows}, {in_cols}]").into());
            }
            unsafe {
                stream.htod_async(d_stage.ptr(), cat.as_ptr(), cat.len())?;
            }
            DraftLinear::from_bf16_gpu(ctx, stream, lin, d_stage.ptr(), out_rows, in_cols, pack_drafter_q4)
        };

        // 2. Load the draft layers and allocate their KV caches
        let swa_kv_cap = (cfg.sliding_window + cfg.block_size).next_power_of_two().max(2048);
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let pfx = format!("layers.{i}");
            let is_local = cfg.is_local[i];

            let dflare_norm = upload_raw(ctx, stream, &idx, &format!("{pfx}.dflare_norm.weight"))?;
            let input_layernorm = upload_raw(ctx, stream, &idx, &format!("{pfx}.input_layernorm.weight"))?;
            let post_attention_layernorm = upload_raw(ctx, stream, &idx, &format!("{pfx}.post_attention_layernorm.weight"))?;
            let q_norm = upload_raw(ctx, stream, &idx, &format!("{pfx}.self_attn.q_norm.weight"))?;
            let k_norm = upload_raw(ctx, stream, &idx, &format!("{pfx}.self_attn.k_norm.weight"))?;
            let k_norm_ctx = upload_raw(ctx, stream, &idx, &format!("{pfx}.self_attn.k_norm_ctx.weight"))?;

            let qkv_proj = load_stacked_linear(
                &[
                    format!("{pfx}.self_attn.q_proj.weight"),
                    format!("{pfx}.self_attn.k_proj.weight"),
                    format!("{pfx}.self_attn.v_proj.weight"),
                ],
                q_dim + 2 * kv_dim,
                d,
            )?;
            let kv_proj_ctx = load_stacked_linear(
                &[
                    format!("{pfx}.self_attn.k_proj_ctx.weight"),
                    format!("{pfx}.self_attn.v_proj_ctx.weight"),
                ],
                2 * kv_dim,
                d,
            )?;
            let o_proj = load_stacked_linear(&[format!("{pfx}.self_attn.o_proj.weight")], d, q_dim)?;
            let gate_up_proj = load_stacked_linear(
                &[
                    format!("{pfx}.mlp.gate_proj.weight"),
                    format!("{pfx}.mlp.up_proj.weight"),
                ],
                2 * cfg.inter,
                d,
            )?;
            let down_proj = load_stacked_linear(&[format!("{pfx}.mlp.down_proj.weight")], d, cfg.inter)?;

            let kv = if is_local {
                TieredKvLayer::alloc(
                    ctx,
                    TieredKvConfig::bf16(),
                    swa_kv_cap,
                    cfg.nh_kv,
                    cfg.head_dim,
                    max_ctx_rows,
                )?
            } else {
                TieredKvLayer::alloc(
                    ctx,
                    tiered_kv,
                    max_ctx,
                    cfg.nh_kv,
                    cfg.head_dim,
                    max_ctx_rows.max(cfg.block_size),
                )?
            };

            layers.push(DraftLayer {
                is_local,
                dflare_norm,
                input_layernorm,
                post_attention_layernorm,
                q_norm,
                k_norm,
                k_norm_ctx,
                qkv_proj,
                kv_proj_ctx,
                o_proj,
                gate_up_proj,
                down_proj,
                kv,
            });
        }

        // 3. Load Markov head weights (`markov_w1` in zero-copy mapped pinned host RAM = 0 bytes VRAM!)
        let markov_dflare_norm = upload_raw(ctx, stream, &idx, "markov_head.dflare_norm.weight")?;
        let markov_w1_raw = idx.read_vec("markov_head.markov_w1.weight")?;
        let markov_w1_vocab = markov_w1_raw.len() / (rank * 2);
        let mut markov_w1_pinned = ctx.alloc_pinned(markov_w1_raw.len())?;
        markov_w1_pinned.as_mut_slice().copy_from_slice(&markov_w1_raw);
        let markov_w1_dev = markov_w1_pinned.device_ptr()?;
        drop(markov_w1_raw);

        // Split `rnn_proj.weight [3*rank, 2*rank + 2*D]` into state cols `[0..2*rank)` and ctx cols `[2*rank..)`
        let rnn_w_u16 = read_bf16_vec(&idx, "markov_head.rnn_proj.weight")?;
        let total_in = 2 * rank + 2 * d;
        assert_eq!(rnn_w_u16.len(), 3 * rank * total_in);
        let mut st_w = Vec::with_capacity(3 * rank * 2 * rank);
        let mut ctx_w = Vec::with_capacity(3 * rank * 2 * d);
        for r in 0..(3 * rank) {
            let row = &rnn_w_u16[r * total_in..(r + 1) * total_in];
            st_w.extend_from_slice(&row[..2 * rank]);
            ctx_w.extend_from_slice(&row[2 * rank..]);
        }
        let rnn_proj_state = ctx.alloc_device(st_w.len() * 2)?;
        let rnn_proj_ctx = ctx.alloc_device(ctx_w.len() * 2)?;
        unsafe {
            stream.htod_async(rnn_proj_state.ptr(), st_w.as_ptr() as *const u8, st_w.len() * 2)?;
            stream.htod_async(rnn_proj_ctx.ptr(), ctx_w.as_ptr() as *const u8, ctx_w.len() * 2)?;
        }

        let rnn_b_u16 = read_bf16_vec(&idx, "markov_head.rnn_proj.bias")?;
        let rnn_b_f32: Vec<f32> = rnn_b_u16.iter().map(|&b| bf16_to_f32(b)).collect();
        let rnn_bias_f32 = ctx.alloc_device(rnn_b_f32.len() * 4)?;
        unsafe {
            stream.htod_async(rnn_bias_f32.ptr(), rnn_b_f32.as_ptr() as *const u8, rnn_b_f32.len() * 4)?;
        }

        // 4. Fold `hidden_out` into `lm_head` on GPU:
        //    `fold_weight [vocab, rank] = lm_head [vocab, D] @ hidden_out.weight [D, rank]`
        //    `fold_bias   [vocab]       = lm_head [vocab, D] @ hidden_out.bias   [D]`
        let ho_w_u16 = read_bf16_vec(&idx, "markov_head.hidden_out.weight")?;
        assert_eq!(ho_w_u16.len(), d * rank);
        let mut ho_wt = vec![0u16; rank * d];
        for r in 0..d {
            for c in 0..rank {
                ho_wt[c * d + r] = ho_w_u16[r * rank + c];
            }
        }
        let d_ho_wt = ctx.alloc_device(ho_wt.len() * 2)?;
        let d_ho_b = upload_raw(ctx, stream, &idx, "markov_head.hidden_out.bias")?;
        unsafe {
            stream.htod_async(d_ho_wt.ptr(), ho_wt.as_ptr() as *const u8, ho_wt.len() * 2)?;
        }

        let d_fold_w_bf16 = ctx.alloc_device(vocab * rank * 2)?;
        let fold_bias = ctx.alloc_device(vocab * 2)?;
        let chunk_v = 4096usize;
        let mut h_head_chunk = vec![0u8; chunk_v * d * 2];
        for v0 in (0..vocab).step_by(chunk_v) {
            let cv = (vocab - v0).min(chunk_v);
            let src_off = v0 * d * 2;
            let src_len = cv * d * 2;
            model_idx.read_range(lm_head_name, src_off, &mut h_head_chunk[..src_len])?;
            unsafe {
                stream.htod_async(d_stage.ptr(), h_head_chunk.as_ptr(), src_len)?;
            }
            lin.linear_bf16(
                stream,
                d_stage.ptr(),
                d,
                d_ho_wt.ptr(),
                d_fold_w_bf16.at(v0 * rank * 2),
                rank,
                cv,
                rank,
                d,
                false,
            )?;
            lin.linear_bf16(
                stream,
                d_stage.ptr(),
                d,
                d_ho_b.ptr(),
                fold_bias.at(v0 * 2),
                1,
                cv,
                1,
                d,
                false,
            )?;
            stream.synchronize()?;
        }
        let fold_weight = DraftLinear::from_bf16_gpu(
            ctx,
            stream,
            lin,
            d_fold_w_bf16.ptr(),
            vocab,
            rank,
            pack_head_q4,
        )?;
        stream.synchronize()?;
        drop(d_fold_w_bf16);
        drop(d_ho_wt);
        drop(d_ho_b);
        drop(d_stage);
        idx.release_page_cache();

        // 5. Allocate reusable scratch buffers + prefill `block_x[1..block_size]` with `mask_embed`
        let bs = cfg.block_size;
        let n_spec = cfg.n_spec();
        let f_rnn = ctx.alloc_device(d * 2)?;
        let block_x = ctx.alloc_device(bs * d * 2)?;
        for s in 1..bs {
            stream.dtod_async(block_x.at(s * d * 2), mask_embed.ptr(), d * 2)?;
        }
        let block_res = ctx.alloc_device(bs * d * 2)?;
        let block_h = ctx.alloc_device(bs * d * 2)?;
        let qkv_buf = ctx.alloc_device(bs * (q_dim + 2 * kv_dim) * 2)?;
        let attn_out = ctx.alloc_device(bs * q_dim * 2)?;
        let o_buf = ctx.alloc_device(bs * d * 2)?;
        let mlp_gu = ctx.alloc_device(bs * 2 * cfg.inter * 2)?;
        let mlp_mid = ctx.alloc_device(bs * cfg.inter * 2)?;
        let sk_m = ctx.alloc_device(bs * cfg.nh_q * 16 * 4)?;
        let sk_l = ctx.alloc_device(bs * cfg.nh_q * 16 * 4)?;
        let sk_o = ctx.alloc_device(bs * cfg.nh_q * 16 * 128 * 4)?;

        let ctx_mixed = ctx.alloc_device(max_ctx_rows * d * 2)?;
        let ctx_kv = ctx.alloc_device(max_ctx_rows * 2 * kv_dim * 2)?;
        let taps_buf = ctx.alloc_device(max_ctx_rows * n_taps * d * 2)?;

        let base_logits = ctx.alloc_device(n_spec * vocab * 2)?;
        let markov_ctx_in = ctx.alloc_device(n_spec * 2 * d * 2)?;
        let markov_ctx_f32 = ctx.alloc_device(n_spec * 3 * rank * 4)?;
        let step_in = ctx.alloc_device(2 * rank * 2)?;
        let step_raw = ctx.alloc_device(3 * rank * 4)?;
        let state_a = ctx.alloc_device(rank * 2)?;
        let state_b = ctx.alloc_device(rank * 2)?;
        let latent = ctx.alloc_device(rank * 2)?;
        let step_bias = ctx.alloc_device(vocab * 2)?;
        let argmax_vals = ctx.alloc_device(256 * 4)?;
        let argmax_ids = ctx.alloc_device(256 * 4)?;
        let drafted_ids_dev = ctx.alloc_device((1 + n_spec) * 4)?;
        let drafted_ids_pin = ctx.alloc_pinned(n_spec * 4)?;
        let anchor_emb_pin = ctx.alloc_pinned(d * 2)?;
        let step_logits_f32 = ctx.alloc_device(vocab * 4)?;

        let mut vram_bytes = fuse_alpha.len()
            + mask_embed.len()
            + norm_w.len()
            + markov_dflare_norm.len()
            + rnn_proj_state.len()
            + rnn_proj_ctx.len()
            + rnn_bias_f32.len()
            + fold_weight.vram_bytes()
            + fold_bias.len()
            + f_rnn.len()
            + block_x.len()
            + block_res.len()
            + block_h.len()
            + qkv_buf.len()
            + attn_out.len()
            + o_buf.len()
            + mlp_gu.len()
            + mlp_mid.len()
            + sk_m.len()
            + sk_l.len()
            + sk_o.len()
            + ctx_mixed.len()
            + ctx_kv.len()
            + taps_buf.len()
            + base_logits.len()
            + markov_ctx_in.len()
            + markov_ctx_f32.len()
            + step_in.len()
            + step_raw.len()
            + state_a.len()
            + state_b.len()
            + latent.len()
            + step_bias.len()
            + argmax_vals.len()
            + argmax_ids.len()
            + drafted_ids_dev.len()
            + step_logits_f32.len();
        for l in &layers {
            vram_bytes += l.weights_vram_bytes() + l.kv_vram_bytes();
        }
        stream.synchronize()?;

        Ok(Self {
            cfg,
            dspark,
            tkv,
            fuse_alpha,
            _mask_embed: mask_embed,
            norm_w,
            layers,
            markov_dflare_norm,
            markov_w1_pinned,
            markov_w1_dev,
            markov_w1_vocab,
            rnn_proj_state,
            rnn_proj_ctx,
            rnn_bias_f32,
            fold_weight,
            fold_bias,
            f_rnn,
            block_x,
            block_res,
            block_h,
            qkv_buf,
            attn_out,
            o_buf,
            mlp_gu,
            mlp_mid,
            sk_m,
            sk_l,
            sk_o,
            max_ctx_rows,
            ctx_mixed,
            ctx_kv,
            base_logits,
            markov_ctx_in,
            markov_ctx_f32,
            step_in,
            step_raw,
            state_a,
            state_b,
            latent,
            step_bias,
            argmax_vals,
            argmax_ids,
            drafted_ids_dev,
            drafted_ids_pin,
            anchor_emb_pin,
            step_logits_f32,
            taps_buf,
            vram_bytes,
            pack_mode,
            content_digest: idx.content_digest(),
        })
    }

    pub fn kv_layout_tag(&self) -> String {
        let mut s = format!("nl={}", self.layers.len());
        for l in &self.layers {
            s.push_str(&format!(
                ":loc={},t={},f={},ns={},hw={},fb={},hc={}",
                l.is_local as u8,
                l.kv.is_tiered() as u8,
                l.kv.cfg.cold_fmt.as_str(),
                l.kv.cfg.n_sink,
                l.kv.cfg.hot_window,
                l.kv.cfg.flush_block,
                if l.is_local || l.kv.is_tiered() { l.kv.hot_cap } else { 0 },
            ));
        }
        s
    }

    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    pub fn kv_vram_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.kv_vram_bytes()).sum()
    }

    pub fn reset(&mut self, stream: &Stream) -> m3tis_cuda::Result<()> {
        for layer in &mut self.layers {
            layer.kv.reset();
        }
        stream.memset_d32_async(self.f_rnn.ptr(), 0, self.f_rnn.len() / 4)?;
        Ok(())
    }

    /// Project & store committed target hidden-state taps `[rows, 4, D]` at positions `pos0..pos0+rows-1`
    /// into all 3 draft layers' KV caches, and optionally update `f_rnn` from the last row (`rows - 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_context(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        rows: usize,
        pos0: usize,
        update_f_rnn: bool,
    ) -> Result<(), Box<dyn Error>> {
        if rows == 0 {
            return Ok(());
        }
        assert!(rows <= self.max_ctx_rows);
        let d = self.cfg.hidden;
        let kv_dim = self.cfg.nh_kv * self.cfg.head_dim;
        let n_taps = self.cfg.target_layer_ids.len();

        for (i, layer) in self.layers.iter_mut().enumerate() {
            self.dspark.mix_rmsnorm(
                stream,
                self.taps_buf.ptr(),
                self.fuse_alpha.at(i * n_taps * 4),
                layer.dflare_norm.ptr(),
                self.ctx_mixed.ptr(),
                rows,
                n_taps,
                d,
                self.cfg.rms_eps,
            )?;
            layer.kv_proj_ctx.forward(
                lin,
                stream,
                self.ctx_mixed.ptr(),
                d,
                self.ctx_kv.ptr(),
                2 * kv_dim,
                rows,
                false,
            )?;
            self.dspark.ctx_k_norm_rope_store(
                stream,
                self.ctx_kv.ptr(),
                layer.k_norm_ctx.ptr(),
                layer.kv.hot_k_ptr(),
                layer.kv.hot_v_ptr(),
                rows,
                self.cfg.nh_kv,
                pos0,
                layer.kv.hot_cap,
                self.cfg.rope_theta,
                self.cfg.rms_eps,
            )?;
            layer.kv.on_kv_written(&self.tkv, stream, pos0, rows)?;
            layer.kv.maybe_evict(&self.tkv, stream, pos0 + rows)?;
        }

        if update_f_rnn {
            let last_tap = self.taps_buf.at((rows - 1) * n_taps * d * 2);
            self.dspark.mix_rmsnorm(
                stream,
                last_tap,
                self.fuse_alpha.at(self.cfg.num_layers * n_taps * 4),
                self.markov_dflare_norm.ptr(),
                self.f_rnn.ptr(),
                1,
                n_taps,
                d,
                self.cfg.rms_eps,
            )?;
        }
        Ok(())
    }

    /// Run the 3-layer DSpark bidirectional block forward + `k_draft`-step sequential Markov RNN head
    /// (`1 <= k_draft <= 7`). In greedy mode (`stochastic_sampler` is `None`), all `k_draft` steps run
    /// back-to-back on GPU with ZERO intermediate host synchronizations using zero-copy mapped `markov_w1`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose<F, S>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        ops: &Inkling2OpsKernels,
        anchor_tok: i32,
        pos0: usize,
        k_draft: usize,
        embed_host: &[u16],
        embed_vocab: usize,
        embed_norm: CuDevicePtr,
        lm_head_bf16_fn: F,
        mut stochastic_sampler: Option<S>,
    ) -> Result<Vec<i32>, Box<dyn Error>>
    where
        F: Fn(CuDevicePtr, CuDevicePtr, usize) -> Result<(), Box<dyn Error>>,
        S: FnMut(&[f32]) -> i32,
    {
        let d = self.cfg.hidden;
        let bs = self.cfg.block_size;
        let n_spec = self.cfg.n_spec();
        let k_draft = k_draft.clamp(1, n_spec);
        let q_dim = self.cfg.nh_q * self.cfg.head_dim;
        let kv_dim = self.cfg.nh_kv * self.cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let rank = self.cfg.markov_rank;
        let vocab = self.cfg.unpadded_vocab_size;

        // 1. Anchor embedding at `block_x[0]` (`block_x[1..7]` already hold `mask_embed`!)
        let tid_u = (anchor_tok.max(0) as usize).min(embed_vocab - 1);
        let emb_slice = &embed_host[tid_u * d..(tid_u + 1) * d];
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_slice.as_ptr() as *const u8, d * 2)
        };
        self.anchor_emb_pin.as_mut_slice()[..d * 2].copy_from_slice(emb_bytes);
        unsafe {
            stream.htod_async(self.o_buf.ptr(), self.anchor_emb_pin.as_ptr(), d * 2)?;
        }
        ops.rmsnorm_bf16(
            stream,
            self.o_buf.ptr(),
            embed_norm,
            self.block_x.ptr(),
            1,
            d,
            self.cfg.rms_eps,
        )?;

        // 2. Run the 3 dense draft transformer layers over the 8-token block
        let attn_scale = (self.cfg.head_dim as f32).powf(-0.5);
        for (i, layer) in self.layers.iter().enumerate() {
            if i == 0 {
                stream.dtod_async(self.block_res.ptr(), self.block_x.ptr(), bs * d * 2)?;
                ops.rmsnorm_bf16(
                    stream,
                    self.block_x.ptr(),
                    layer.input_layernorm.ptr(),
                    self.block_h.ptr(),
                    bs,
                    d,
                    self.cfg.rms_eps,
                )?;
            } else {
                self.dspark.add_rmsnorm_bf16(
                    stream,
                    self.o_buf.ptr(),
                    self.block_res.ptr(),
                    layer.input_layernorm.ptr(),
                    self.block_h.ptr(),
                    bs,
                    d,
                    self.cfg.rms_eps,
                )?;
            }

            layer.qkv_proj.forward(
                lin,
                stream,
                self.block_h.ptr(),
                d,
                self.qkv_buf.ptr(),
                qkv_dim,
                bs,
                false,
            )?;
            self.dspark.qk_norm_rope(
                stream,
                self.qkv_buf.ptr(),
                layer.q_norm.ptr(),
                layer.k_norm.ptr(),
                bs,
                qkv_dim,
                self.cfg.nh_q,
                self.cfg.nh_kv,
                pos0,
                self.cfg.rope_theta,
                self.cfg.rms_eps,
            )?;
            self.dspark.block_kv_store(
                stream,
                self.qkv_buf.ptr(),
                layer.kv.hot_k_ptr(),
                layer.kv.hot_v_ptr(),
                bs,
                self.cfg.nh_q,
                self.cfg.nh_kv,
                pos0,
                layer.kv.hot_cap,
            )?;

            let window = if layer.is_local {
                self.cfg.sliding_window + bs
            } else {
                0
            };
            if !layer.is_local && layer.kv.cold_len() > 0 {
                let hot_start = layer.kv.hot_start();
                let hot_len = (pos0 + bs).saturating_sub(hot_start);
                let n_hot_splits = ((hot_len + 511) / 512).clamp(1, 4);
                let n_cold_splits = (16 - n_hot_splits).min(((layer.kv.cold_len() + 255) / 256).max(1));
                let total_splits = n_cold_splits + n_hot_splits;
                layer.kv.attend_cold_splitk(
                    &self.tkv,
                    stream,
                    self.qkv_buf.ptr(),
                    qkv_dim,
                    self.sk_m.ptr(),
                    self.sk_l.ptr(),
                    self.sk_o.ptr(),
                    bs,
                    self.cfg.nh_q,
                    n_cold_splits,
                    total_splits,
                    attn_scale,
                )?;
                self.dspark.block_attn_splitk_part(
                    stream,
                    self.qkv_buf.ptr(),
                    qkv_dim,
                    layer.kv.hot_k_ptr(),
                    layer.kv.hot_v_ptr(),
                    self.sk_m.ptr(),
                    self.sk_l.ptr(),
                    self.sk_o.ptr(),
                    bs,
                    self.cfg.nh_q,
                    self.cfg.nh_kv,
                    pos0,
                    layer.kv.hot_cap,
                    0,
                    n_hot_splits,
                    attn_scale,
                    hot_start,
                    n_cold_splits,
                    total_splits,
                )?;
                self.dspark.block_attn_splitk_reduce(
                    stream,
                    self.sk_m.ptr(),
                    self.sk_l.ptr(),
                    self.sk_o.ptr(),
                    self.attn_out.ptr(),
                    bs,
                    self.cfg.nh_q,
                    total_splits,
                )?;
            } else {
                let kv_len = if window > 0 {
                    (pos0 + bs).min(window)
                } else {
                    pos0 + bs
                };
                if kv_len > 512 {
                    let n_splits = ((kv_len + 255) / 256).clamp(2, 16);
                    self.dspark.block_attn_splitk(
                        stream,
                        self.qkv_buf.ptr(),
                        qkv_dim,
                        layer.kv.hot_k_ptr(),
                        layer.kv.hot_v_ptr(),
                        self.sk_m.ptr(),
                        self.sk_l.ptr(),
                        self.sk_o.ptr(),
                        self.attn_out.ptr(),
                        bs,
                        self.cfg.nh_q,
                        self.cfg.nh_kv,
                        pos0,
                        layer.kv.hot_cap,
                        window,
                        n_splits,
                        attn_scale,
                    )?;
                } else {
                    self.dspark.block_attn(
                        stream,
                        self.qkv_buf.ptr(),
                        qkv_dim,
                        layer.kv.hot_k_ptr(),
                        layer.kv.hot_v_ptr(),
                        self.attn_out.ptr(),
                        bs,
                        self.cfg.nh_q,
                        self.cfg.nh_kv,
                        pos0,
                        layer.kv.hot_cap,
                        window,
                        attn_scale,
                    )?;
                }
            }

            layer.o_proj.forward(
                lin,
                stream,
                self.attn_out.ptr(),
                q_dim,
                self.o_buf.ptr(),
                d,
                bs,
                false,
            )?;
            self.dspark.add_rmsnorm_bf16(
                stream,
                self.o_buf.ptr(),
                self.block_res.ptr(),
                layer.post_attention_layernorm.ptr(),
                self.block_h.ptr(),
                bs,
                d,
                self.cfg.rms_eps,
            )?;
            layer.gate_up_proj.forward(
                lin,
                stream,
                self.block_h.ptr(),
                d,
                self.mlp_gu.ptr(),
                2 * self.cfg.inter,
                bs,
                false,
            )?;
            self.dspark.silu_mul_bf16(stream, self.mlp_gu.ptr(), self.mlp_mid.ptr(), bs, self.cfg.inter)?;
            layer.down_proj.forward(
                lin,
                stream,
                self.mlp_mid.ptr(),
                self.cfg.inter,
                self.o_buf.ptr(),
                d,
                bs,
                false,
            )?;
        }

        // Final norm -> `block_h [8, D]` BF16
        self.dspark.add_rmsnorm_bf16(
            stream,
            self.o_buf.ptr(),
            self.block_res.ptr(),
            self.norm_w.ptr(),
            self.block_h.ptr(),
            bs,
            d,
            self.cfg.rms_eps,
        )?;

        // 3. Slice `hidden = block_h[1..1+k_draft]` -> base logits + Markov context (skip unused slots!)
        let sample_hidden = self.block_h.at(d * 2);
        lm_head_bf16_fn(sample_hidden, self.base_logits.ptr(), k_draft)?;

        self.dspark.concat_markov_ctx(
            stream,
            sample_hidden,
            self.f_rnn.ptr(),
            self.markov_ctx_in.ptr(),
            k_draft,
            d,
        )?;
        lin.linear_bf16(
            stream,
            self.markov_ctx_in.ptr(),
            2 * d,
            self.rnn_proj_ctx.ptr(),
            self.markov_ctx_f32.ptr(),
            3 * rank,
            k_draft,
            3 * rank,
            2 * d,
            true,
        )?;
        self.dspark.add_bias_f32(
            stream,
            self.markov_ctx_f32.ptr(),
            self.rnn_bias_f32.ptr(),
            k_draft,
            3 * rank,
        )?;

        // 4. Sequential `k_draft`-step Markov RNN recurrence
        stream.memset_d32_async(self.state_a.ptr(), 0, (rank * 2) / 4)?;
        if let Some(ref mut sampler) = stochastic_sampler {
            let mut prev_tok = anchor_tok;
            let mut drafted = Vec::with_capacity(k_draft);
            let mut h_logits_tmp = vec![0.0f32; vocab];
            let w1_bytes = self.markov_w1_pinned.as_slice();
            for s in 0..k_draft {
                let (st_in, st_out) = if (s & 1) == 0 {
                    (self.state_a.ptr(), self.state_b.ptr())
                } else {
                    (self.state_b.ptr(), self.state_a.ptr())
                };
                stream.dtod_async(self.step_in.ptr(), st_in, rank * 2)?;
                let w1_id = (prev_tok.max(0) as usize).min(self.markov_w1_vocab - 1);
                let row_off = w1_id * rank * 2;
                unsafe {
                    stream.htod_async(
                        self.step_in.at(rank * 2),
                        w1_bytes.as_ptr().add(row_off),
                        rank * 2,
                    )?;
                }
                lin.linear_bf16(
                    stream,
                    self.step_in.ptr(),
                    2 * rank,
                    self.rnn_proj_state.ptr(),
                    self.step_raw.ptr(),
                    3 * rank,
                    1,
                    3 * rank,
                    2 * rank,
                    true,
                )?;
                self.dspark.markov_gate(
                    stream,
                    self.step_raw.ptr(),
                    self.markov_ctx_f32.at(s * 3 * rank * 4),
                    st_in,
                    st_out,
                    self.latent.ptr(),
                    rank,
                )?;
                self.fold_weight.forward(
                    lin,
                    stream,
                    self.latent.ptr(),
                    rank,
                    self.step_bias.ptr(),
                    vocab,
                    1,
                    false,
                )?;
                self.dspark.add_softcap_argmax(
                    stream,
                    self.base_logits.at(s * vocab * 2),
                    self.step_bias.ptr(),
                    self.fold_bias.ptr(),
                    self.step_logits_f32.ptr(),
                    self.argmax_vals.ptr(),
                    self.argmax_ids.ptr(),
                    self.drafted_ids_dev.at((s + 1) * 4),
                    vocab,
                    self.cfg.final_logit_softcap,
                )?;
                unsafe {
                    stream.dtoh_async(
                        h_logits_tmp.as_mut_ptr() as *mut u8,
                        self.step_logits_f32.ptr(),
                        vocab * 4,
                    )?;
                }
                stream.synchronize()?;
                prev_tok = sampler(&h_logits_tmp);
                drafted.push(prev_tok);
            }
            Ok(drafted)
        } else {
            // Greedy zero-sync fast path: ALL `k_draft` steps execute back-to-back on GPU with
            // ZERO intermediate host syncs, followed by ONE `k_draft * 4`-byte pinned DtoH!
            stream.memset_d32_async(self.drafted_ids_dev.ptr(), anchor_tok as u32, 1)?;
            for s in 0..k_draft {
                let (st_in, st_out) = if (s & 1) == 0 {
                    (self.state_a.ptr(), self.state_b.ptr())
                } else {
                    (self.state_b.ptr(), self.state_a.ptr())
                };
                self.dspark.markov_step_in(
                    stream,
                    st_in,
                    self.drafted_ids_dev.at(s * 4),
                    self.markov_w1_dev,
                    self.step_in.ptr(),
                    rank,
                    self.markov_w1_vocab,
                )?;
                lin.linear_bf16(
                    stream,
                    self.step_in.ptr(),
                    2 * rank,
                    self.rnn_proj_state.ptr(),
                    self.step_raw.ptr(),
                    3 * rank,
                    1,
                    3 * rank,
                    2 * rank,
                    true,
                )?;
                self.dspark.markov_gate(
                    stream,
                    self.step_raw.ptr(),
                    self.markov_ctx_f32.at(s * 3 * rank * 4),
                    st_in,
                    st_out,
                    self.latent.ptr(),
                    rank,
                )?;
                self.fold_weight.forward(
                    lin,
                    stream,
                    self.latent.ptr(),
                    rank,
                    self.step_bias.ptr(),
                    vocab,
                    1,
                    false,
                )?;
                self.dspark.add_softcap_argmax(
                    stream,
                    self.base_logits.at(s * vocab * 2),
                    self.step_bias.ptr(),
                    self.fold_bias.ptr(),
                    0,
                    self.argmax_vals.ptr(),
                    self.argmax_ids.ptr(),
                    self.drafted_ids_dev.at((s + 1) * 4),
                    vocab,
                    self.cfg.final_logit_softcap,
                )?;
            }
            unsafe {
                stream.dtoh_async(
                    self.drafted_ids_pin.as_mut_ptr(),
                    self.drafted_ids_dev.at(4),
                    k_draft * 4,
                )?;
            }
            stream.synchronize()?;
            Ok(self.drafted_ids_pin.as_i32_mut()[..k_draft].to_vec())
        }
    }

    pub fn snapshot_kv(&self, stream: &Stream, cur_pos: usize) -> Result<DraftKvSnapshot, Box<dyn Error>> {
        let mut kv_layers = Vec::with_capacity(self.layers.len());
        let mut f_rnn = vec![0u8; self.f_rnn.len()];
        let copy_res: Result<(), Box<dyn Error>> = (|| {
            for layer in &self.layers {
                kv_layers.push(layer.kv.snapshot(stream, cur_pos)?);
            }
            unsafe {
                stream.dtoh_async(f_rnn.as_mut_ptr(), self.f_rnn.ptr(), f_rnn.len())?;
            }
            Ok(())
        })();
        if let Err(e) = copy_res {
            let _ = stream.synchronize();
            return Err(e);
        }
        Ok(DraftKvSnapshot { kv_layers, f_rnn })
    }

    pub fn validate_kv(&self, snap: &DraftKvSnapshot, expected_pos: usize) -> Result<(), String> {
        if snap.kv_layers.len() != self.layers.len() {
            return Err(format!(
                "DSpark snapshot kv_layers {} != expected {}",
                snap.kv_layers.len(),
                self.layers.len()
            ));
        }
        if snap.f_rnn.len() != self.f_rnn.len() {
            return Err(format!(
                "DSpark snapshot f_rnn bytes {} != expected {}",
                snap.f_rnn.len(),
                self.f_rnn.len()
            ));
        }
        for (i, layer) in self.layers.iter().enumerate() {
            layer
                .kv
                .validate_snapshot(&snap.kv_layers[i], expected_pos)
                .map_err(|e| format!("DSpark snapshot kv[{i}] invalid: {e}"))?;
        }
        Ok(())
    }

    pub fn restore_kv(
        &mut self,
        stream: &Stream,
        snap: &DraftKvSnapshot,
        expected_pos: usize,
    ) -> Result<(), Box<dyn Error>> {
        self.validate_kv(snap, expected_pos)?;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.kv.restore(stream, &snap.kv_layers[i], expected_pos)?;
        }
        unsafe {
            stream.htod_async(self.f_rnn.ptr(), snap.f_rnn.as_ptr(), snap.f_rnn.len())?;
        }
        Ok(())
    }
}
