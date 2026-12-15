//! Clean-room DFlash2 speculative drafter for GLM-5.3-Flash (`GLM-5.3-Flash-DFlash2`, Apache-2.0 weights,
//! algorithm after z-lab/dflash, MIT).
//!
//! Architecture:
//! - 5-layer Qwen3 block-diffusion drafter (`D=4096`, `QH=32`, `KVH=8`, `HD=128`, `FF=12288`, `WIN=2048`, `BLOCK=8`).
//! - Consumes 5 tapped 4-stream-mean target layers (`[5, 14, 24, 33, 42]` -> `fc [4096, 20480]` -> `hidden_norm`).
//! - Pre/post 2-tap dynamic causal grouped conv (`group_size=16`) wrapping attention and MLP.
//! - Shares target's Pinned-RAM `embed_tokens` and VRAM `lm_head` (0 duplicate embedding/head VRAM!).
//! - Keeps `predecessor_codebook` & `successor_codebook` (`[154880, 256]` BF16) in Host RAM (`0` VRAM).
//! - Packs drafter linears to Q4 (`gs=64`) on GPU -> only ~650 MiB total VRAM!

use crate::weight_cache::{
    compute_weight_fingerprint, is_cache_data_error, WeightCacheReader, WeightCacheStore,
    WeightCacheWriter,
};
use crate::StagingFence;
use m3tis_cuda::dflash2::DFlash2Kernels;
use m3tis_cuda::glm_ops::GlmOpsKernels;
use m3tis_cuda::linear::{LinearKernels, Q3Weight, Q4Weight};
use m3tis_cuda::{CuDevicePtr, CudaContext, CudaGraphExec, DeviceBuf, Event, PinnedHostBuf, Stream};
use m3tis_format::safetensors::SafetensorsIndex;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub const DF_BLOCK: usize = 8;
pub const DF_MASK_TOKEN: i32 = 154856;
pub const DF_WIN: usize = 2048;
pub const DF_LAYERS: usize = 5;
pub const DF_D: usize = 4096;
pub const DF_KVW: usize = 1024;
pub const DF_FF: usize = 12288;
pub const DF_RANK: usize = 256;
pub const DF_TOPK: usize = 16;
pub const DF_VOCAB: usize = 154880;
pub const DF_EPS: f32 = 1e-5;
pub const DF_THETA: f32 = 10000.0;
pub const DF_SCALE: f32 = 0.08838834764831845; // 1 / sqrt(128)
pub const DF_TAP_LAYERS: [usize; 5] = [5, 14, 24, 33, 42];

/// 2-Branch DFlash2 speculative draft tree (0 extra GPU draft ms — decoded from Pass #1's own
/// top-16 + predecessor/successor codebook selector on CPU in ~5 us!).
#[derive(Debug, Clone)]
pub struct DraftTree {
    /// Primary branch drafted tokens after `anchor`: `[d_0, d_1, ..., d_{k-1}]`.
    pub primary: Vec<i32>,
    /// Cumulative selector probability for each verify row `[1.0, p_0, p_0*p_1, ...]` (`len = 1 + primary.len()`).
    pub row_cum_probs: Vec<f32>,
    /// Index in `primary` (`0..primary.len()`) where `branch_b` diverges (meaning trunk = `[anchor, primary[..fork_pos]]`).
    pub fork_pos: usize,
    /// Alternative branch drafted tokens starting at `fork_pos`: `[alt_f, b_1, ...]`.
    /// Empty when primary confidence is high enough that no fork is needed (pure linear verify).
    pub branch_b: Vec<i32>,
    /// Expected additional accepted tokens contributed by `branch_b` (`0.0` when `branch_b` is empty).
    pub branch_b_ev_gain: f64,
}

#[inline]
pub fn tap_slot_for_layer(layer: usize) -> Option<i32> {
    match layer {
        5 => Some(0),
        14 => Some(1),
        24 => Some(2),
        33 => Some(3),
        42 => Some(4),
        _ => None,
    }
}

enum DfLinear {
    Q4(Q4Weight),
    Q3(Q3Weight),
    Bf16 { buf: DeviceBuf, n: usize, k: usize },
}

impl DfLinear {
    fn vram_bytes(&self) -> usize {
        match self {
            DfLinear::Q4(q) => q.vram_bytes(),
            DfLinear::Q3(q) => q.vram_bytes(),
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
            DfLinear::Q3(q) => {
                lin.linear_q3(stream, x_ptr, x_stride, q, out_ptr, out_stride, rows, out_f32)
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

struct DfLayer {
    in_norm: DeviceBuf,   // [4096] bf16
    post_norm: DeviceBuf, // [4096] bf16
    q_norm: DeviceBuf,    // [128] bf16
    k_norm: DeviceBuf,    // [128] bf16
    a_base: DeviceBuf,    // [2, 2, 4096] bf16
    m_base: DeviceBuf,    // [2, 2, 4096] bf16
    a_proj: DfLinear,     // [1024, 4096]
    m_proj: DfLinear,     // [1024, 4096]
    q_proj: DfLinear,     // [4096, 4096]
    k_proj: DfLinear,     // [1024, 4096]
    v_proj: DfLinear,     // [1024, 4096]
    o_proj: DfLinear,      // [4096, 4096]
    gate_up_proj: DfLinear,// fused [gate; up] = [24576, 4096] (1 launch instead of 2!)
    down_proj: DfLinear,   // [4096, 12288]
}

impl DfLayer {
    fn vram_bytes(&self) -> usize {
        self.in_norm.len()
            + self.post_norm.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.a_base.len()
            + self.m_base.len()
            + self.a_proj.vram_bytes()
            + self.m_proj.vram_bytes()
            + self.q_proj.vram_bytes()
            + self.k_proj.vram_bytes()
            + self.v_proj.vram_bytes()
            + self.o_proj.vram_bytes()
            + self.gate_up_proj.vram_bytes()
            + self.down_proj.vram_bytes()
    }
}

pub struct DFlash2Drafter {
    kernels: DFlash2Kernels,
    fc: DfLinear,        // [4096, 20480]
    hnorm: DeviceBuf,    // [4096] bf16
    norm: DeviceBuf,     // [4096] bf16
    hproj: DeviceBuf,    // [256, 4096] bf16 (exact!)
    layers: Vec<DfLayer>,
    // Host-resident selector codebooks (0 MiB VRAM!)
    pred_book: Vec<u16>, // [VOCAB, 256] bf16
    succ_book: Vec<u16>, // [VOCAB, 256] bf16
    // Single-stream sliding window KV ring: [5, 2048, 1024] bf16 each (40 MiB total)
    ring_k: DeviceBuf,
    ring_v: DeviceBuf,
    pub from_pos: i64,
    // Context ingest scratch (up to 16 rows per chunk)
    max_ingest: usize,
    c1: DeviceBuf,  // [max_ingest, 4096] bf16
    ctx: DeviceBuf, // [max_ingest, 4096] bf16
    ck: DeviceBuf,  // [max_ingest, 1024] bf16
    cv: DeviceBuf,  // [max_ingest, 1024] bf16
    // Block pass scratch (M = 8)
    h_emb: PinnedHostBuf, // [8, 4096] bf16
    x: DeviceBuf,         // [8, 4096] bf16
    y: DeviceBuf,         // [8, 4096] bf16
    y2: DeviceBuf,        // [8, 4096] bf16
    dyn_w: DeviceBuf,     // [8, 1024] bf16
    q: DeviceBuf,         // [8, 4096] bf16
    kb: DeviceBuf,        // [8, 1024] bf16
    vb: DeviceBuf,        // [8, 1024] bf16
    att: DeviceBuf,       // [8, 4096] bf16
    a_buf: DeviceBuf,     // [8, 4096] bf16
    mlp_gu: DeviceBuf,    // [8, 24576] bf16 (fused [gate | up])
    mlp_act: DeviceBuf,   // [8, 12288] bf16
    hn: DeviceBuf,        // [8, 4096] bf16
    g_dev: DeviceBuf,     // [7, 256] f32
    logits: DeviceBuf,    // [7, VOCAB] f32
    pm: DeviceBuf,        // [8, 32, 16] f32
    pl: DeviceBuf,        // [8, 32, 16] f32
    pacc: DeviceBuf,      // [8, 32, 16, 128] f32
    pv: DeviceBuf,        // [7, 64, 16] f32
    pi: DeviceBuf,        // [7, 64, 16] i32
    d_top_ids: DeviceBuf, // [7, 16] i32
    d_top_vals: DeviceBuf,// [7, 16] f32
    h_top_ids: PinnedHostBuf,  // [7, 16] i32
    h_top_vals: PinnedHostBuf, // [7, 16] f32
    h_g: PinnedHostBuf,        // [7, 256] f32
    // CUDA Driver Graph replay (collapses 17 ingest launches and 85 fixed-shape propose layer launches to 1 call each!)
    graphs_enabled: bool,
    h_ingest_ctrl: PinnedHostBuf, // [2] i64: [pos0, 0]
    d_ingest_ctrl: DeviceBuf,     // [2] i64
    ingest_ctrl_ev: Event,
    ingest_ctrl_fence: StagingFence,
    ingest_graphs: HashMap<(usize, CuDevicePtr), CudaGraphExec>,
    h_propose_ctrl: PinnedHostBuf, // [2] i64: [pos, from_pos]
    d_propose_ctrl: DeviceBuf,     // [2] i64
    propose_ctrl_ev: Event,
    propose_ctrl_fence: StagingFence,
    propose_layers_graph: Option<CudaGraphExec>,
    pub vram_bytes: usize,
    pub load_secs: f64,
    pub content_digest: u64,
    pub pack_mode: u8,
}

fn write_df2_linear(
    w: &mut WeightCacheWriter<'_>,
    stream: &Stream,
    key: &str,
    lin: &DfLinear,
) -> Result<(), Box<dyn Error>> {
    match lin {
        DfLinear::Q4(q) => w.write_q4(stream, key, q),
        DfLinear::Q3(q) => w.write_q3(stream, key, q),
        DfLinear::Bf16 { buf, .. } => w.write_raw_buf(stream, key, buf),
    }
}

fn read_df2_linear(
    r: &mut WeightCacheReader,
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    key: &str,
    n: usize,
    k: usize,
    pack_q4: bool,
    pack_q3: bool,
) -> Result<DfLinear, Box<dyn Error>> {
    if pack_q3 {
        Ok(DfLinear::Q3(r.read_q3(ctx, stream, key, n, k)?))
    } else if pack_q4 {
        Ok(DfLinear::Q4(r.read_q4(ctx, stream, key, n, k)?))
    } else {
        let buf = r.read_raw_buf(ctx, stream, key, Some(n * k * 2))?;
        Ok(DfLinear::Bf16 { buf, n, k })
    }
}

#[allow(clippy::too_many_arguments)]
fn save_dflash2_to_cache(
    w: &mut WeightCacheWriter<'_>,
    stream: &Stream,
    fc: &DfLinear,
    hnorm: &DeviceBuf,
    norm: &DeviceBuf,
    hproj: &DeviceBuf,
    layers: &[DfLayer],
) -> Result<(), Box<dyn Error>> {
    write_df2_linear(w, stream, "fc", fc)?;
    w.write_raw_buf(stream, "hnorm", hnorm)?;
    w.write_raw_buf(stream, "norm", norm)?;
    w.write_raw_buf(stream, "hproj", hproj)?;
    for (i, lw) in layers.iter().enumerate() {
        let p = format!("l{i}");
        w.write_raw_buf(stream, &format!("{p}.in_norm"), &lw.in_norm)?;
        w.write_raw_buf(stream, &format!("{p}.post_norm"), &lw.post_norm)?;
        w.write_raw_buf(stream, &format!("{p}.q_norm"), &lw.q_norm)?;
        w.write_raw_buf(stream, &format!("{p}.k_norm"), &lw.k_norm)?;
        w.write_raw_buf(stream, &format!("{p}.a_base"), &lw.a_base)?;
        w.write_raw_buf(stream, &format!("{p}.m_base"), &lw.m_base)?;
        write_df2_linear(w, stream, &format!("{p}.a_proj"), &lw.a_proj)?;
        write_df2_linear(w, stream, &format!("{p}.m_proj"), &lw.m_proj)?;
        write_df2_linear(w, stream, &format!("{p}.q_proj"), &lw.q_proj)?;
        write_df2_linear(w, stream, &format!("{p}.k_proj"), &lw.k_proj)?;
        write_df2_linear(w, stream, &format!("{p}.v_proj"), &lw.v_proj)?;
        write_df2_linear(w, stream, &format!("{p}.o_proj"), &lw.o_proj)?;
        write_df2_linear(w, stream, &format!("{p}.gate_up_proj"), &lw.gate_up_proj)?;
        write_df2_linear(w, stream, &format!("{p}.down_proj"), &lw.down_proj)?;
    }
    Ok(())
}

#[allow(clippy::type_complexity)]
fn try_load_dflash2_from_cache(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    pack_q4: bool,
    pack_q3: bool,
    r: &mut WeightCacheReader,
) -> Result<(DfLinear, DeviceBuf, DeviceBuf, DeviceBuf, Vec<DfLayer>, usize), Box<dyn Error>> {
    let fc = read_df2_linear(r, ctx, stream, "fc", DF_D, 5 * DF_D, pack_q4, pack_q3)?;
    let hnorm = r.read_raw_buf(ctx, stream, "hnorm", Some(DF_D * 2))?;
    let norm = r.read_raw_buf(ctx, stream, "norm", Some(DF_D * 2))?;
    let hproj = r.read_raw_buf(ctx, stream, "hproj", Some(DF_RANK * DF_D * 2))?;
    let mut w_vram = fc.vram_bytes() + hnorm.len() + norm.len() + hproj.len();
    let mut layers = Vec::with_capacity(DF_LAYERS);
    for i in 0..DF_LAYERS {
        let p = format!("l{i}");
        let lw = DfLayer {
            in_norm: r.read_raw_buf(ctx, stream, &format!("{p}.in_norm"), Some(DF_D * 2))?,
            post_norm: r.read_raw_buf(ctx, stream, &format!("{p}.post_norm"), Some(DF_D * 2))?,
            q_norm: r.read_raw_buf(ctx, stream, &format!("{p}.q_norm"), Some(128 * 2))?,
            k_norm: r.read_raw_buf(ctx, stream, &format!("{p}.k_norm"), Some(128 * 2))?,
            a_base: r.read_raw_buf(ctx, stream, &format!("{p}.a_base"), Some(4 * DF_D * 2))?,
            m_base: r.read_raw_buf(ctx, stream, &format!("{p}.m_base"), Some(4 * DF_D * 2))?,
            a_proj: read_df2_linear(r, ctx, stream, &format!("{p}.a_proj"), DF_KVW, DF_D, pack_q4, pack_q3)?,
            m_proj: read_df2_linear(r, ctx, stream, &format!("{p}.m_proj"), DF_KVW, DF_D, pack_q4, pack_q3)?,
            q_proj: read_df2_linear(r, ctx, stream, &format!("{p}.q_proj"), DF_D, DF_D, pack_q4, pack_q3)?,
            k_proj: read_df2_linear(r, ctx, stream, &format!("{p}.k_proj"), DF_KVW, DF_D, pack_q4, pack_q3)?,
            v_proj: read_df2_linear(r, ctx, stream, &format!("{p}.v_proj"), DF_KVW, DF_D, pack_q4, pack_q3)?,
            o_proj: read_df2_linear(r, ctx, stream, &format!("{p}.o_proj"), DF_D, DF_D, pack_q4, pack_q3)?,
            gate_up_proj: read_df2_linear(r, ctx, stream, &format!("{p}.gate_up_proj"), 2 * DF_FF, DF_D, pack_q4, pack_q3)?,
            down_proj: read_df2_linear(r, ctx, stream, &format!("{p}.down_proj"), DF_D, DF_FF, pack_q4, pack_q3)?,
        };
        w_vram += lw.vram_bytes();
        layers.push(lw);
    }
    Ok((fc, hnorm, norm, hproj, layers, w_vram))
}

impl DFlash2Drafter {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        lin: &LinearKernels,
        drafter_dir: &Path,
        pack_q4: bool,
        pack_q3: bool,
        max_ingest: usize,
        weight_cache_dir: Option<&Path>,
        weight_cache_max_gib: f64,
    ) -> Result<Self, Box<dyn Error>> {
        let t0 = Instant::now();
        let kernels = DFlash2Kernels::load(ctx)?;
        let mut st = SafetensorsIndex::open_dir(drafter_dir)?;
        st.enable_content_digest();
        let pack_mode = if pack_q3 {
            3
        } else if pack_q4 {
            4
        } else {
            16
        };

        let mut wgt_st_meta: Option<u64> = None;
        let wgt_store: Option<WeightCacheStore> = if let Some(wdir) = weight_cache_dir {
            match st.shards_meta_digest() {
                Ok(st_meta) => {
                    wgt_st_meta = Some(st_meta);
                    let fp = compute_weight_fingerprint(&[
                        b"dflash2",
                        &st_meta.to_le_bytes(),
                        &[pack_mode],
                    ]);
                    match WeightCacheStore::open(wdir, "dflash2", fp, weight_cache_max_gib) {
                        Ok(store) => store,
                        Err(e) => {
                            eprintln!("[weight-cache] warning: could not open {}: {e}", wdir.display());
                            None
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[weight-cache] warning: dflash2 fingerprint failed ({e}); skipping cache");
                    None
                }
            }
        } else {
            None
        };

        let raw_digest_start = st.raw_read_digest();
        let cached = if let Some(ref store) = wgt_store {
            let t_wc = Instant::now();
            match store.open_reader(ctx) {
                Ok(Some(mut reader)) => {
                    let hdr = reader.header();
                    let flen = reader.file_len();
                    let (rdev, rino) = reader.file_identity();
                    let load_res = try_load_dflash2_from_cache(ctx, stream, pack_q4, pack_q3, &mut reader)
                        .and_then(|res| {
                            reader.finish_verify(stream)?;
                            Ok(res)
                        });
                    match load_res {
                        Ok((fc, hnorm, norm, hproj, layers, w_vram)) => {
                            eprintln!(
                                "[weight-cache] HIT {} ({:.1} MiB in {:.2}s)",
                                store.filename(),
                                flen as f64 / (1024.0 * 1024.0),
                                t_wc.elapsed().as_secs_f64(),
                            );
                            st.set_raw_read_digest(hdr.source_content_digest);
                            Some((fc, hnorm, norm, hproj, layers, w_vram))
                        }
                        Err(e) => {
                            if is_cache_data_error(e.as_ref()) {
                                eprintln!(
                                    "[weight-cache] invalid dflash2 entry {} ({e}); rebuilding",
                                    store.filename()
                                );
                                store.invalidate_if_same(rdev, rino);
                            } else {
                                eprintln!(
                                    "[weight-cache] dflash2 warm load aborted by runtime error ({e}); falling back without deleting cache"
                                );
                            }
                            drop(reader);
                            st.set_raw_read_digest(raw_digest_start);
                            None
                        }
                    }
                }
                Ok(None) => None,
                Err(e) => {
                    eprintln!("[weight-cache] warning: dflash2 read open failed ({e}); using cold load");
                    None
                }
            }
        } else {
            None
        };

        let (fc, hnorm, norm, hproj, layers, w_vram) = if let Some(hit) = cached {
            hit
        } else {
            // Reusable staging buffer: largest linear is fused gate_up [24576, 4096] BF16 = 192 MiB
            let max_stage = (DF_D * (5 * DF_D)).max(2 * DF_FF * DF_D) * 2;
            let mut h_stage = vec![0u8; max_stage];
            let d_stage = ctx.alloc_device(max_stage)?;

            let load_raw = |name: &str, hb: &mut Vec<u8>| -> Result<DeviceBuf, Box<dyn Error>> {
                let loc = st.get(name)?;
                if hb.len() < loc.nbytes {
                    hb.resize(loc.nbytes, 0);
                }
                st.read_into(name, &mut hb[..loc.nbytes])?;
                let d = ctx.alloc_device(loc.nbytes)?;
                unsafe {
                    stream.htod_async(d.ptr(), hb.as_ptr(), loc.nbytes)?;
                }
                stream.synchronize()?;
                Ok(d)
            };

            let load_lin = |name: &str, n: usize, k: usize, as_q4: bool, as_q3: bool, hb: &mut Vec<u8>| -> Result<DfLinear, Box<dyn Error>> {
                let expected = n * k * 2;
                st.read_into(name, &mut hb[..expected])?;
                if !as_q4 && !as_q3 {
                    let d = ctx.alloc_device(expected)?;
                    unsafe {
                        stream.htod_async(d.ptr(), hb.as_ptr(), expected)?;
                    }
                    stream.synchronize()?;
                    return Ok(DfLinear::Bf16 { buf: d, n, k });
                }
                unsafe {
                    stream.htod_async(d_stage.ptr(), hb.as_ptr(), expected)?;
                }
                let out = if as_q3 {
                    DfLinear::Q3(lin.pack_bf16_to_q3(ctx, stream, d_stage.ptr(), n, k)?)
                } else {
                    DfLinear::Q4(lin.pack_bf16_to_q4(ctx, stream, d_stage.ptr(), n, k)?)
                };
                stream.synchronize()?;
                Ok(out)
            };

            let fc = load_lin("fc.weight", DF_D, 5 * DF_D, pack_q4, pack_q3, &mut h_stage)?;
            let hnorm = load_raw("hidden_norm.weight", &mut h_stage)?;
            let norm = load_raw("norm.weight", &mut h_stage)?;
            let hproj = load_raw("candidate_selector.hidden_projection.weight", &mut h_stage)?;

            let mut layers = Vec::with_capacity(DF_LAYERS);
            let mut w_vram = fc.vram_bytes() + hnorm.len() + norm.len() + hproj.len();
            for i in 0..DF_LAYERS {
                let half_gu = DF_FF * DF_D * 2;
                st.read_into(&format!("layers.{i}.mlp.gate_proj.weight"), &mut h_stage[..half_gu])?;
                st.read_into(&format!("layers.{i}.mlp.up_proj.weight"), &mut h_stage[half_gu..2 * half_gu])?;
                let gate_up_proj = if !pack_q4 && !pack_q3 {
                    let d = ctx.alloc_device(2 * half_gu)?;
                    unsafe {
                        stream.htod_async(d.ptr(), h_stage.as_ptr(), 2 * half_gu)?;
                    }
                    stream.synchronize()?;
                    DfLinear::Bf16 { buf: d, n: 2 * DF_FF, k: DF_D }
                } else {
                    unsafe {
                        stream.htod_async(d_stage.ptr(), h_stage.as_ptr(), 2 * half_gu)?;
                    }
                    let out = if pack_q3 {
                        DfLinear::Q3(lin.pack_bf16_to_q3(ctx, stream, d_stage.ptr(), 2 * DF_FF, DF_D)?)
                    } else {
                        DfLinear::Q4(lin.pack_bf16_to_q4(ctx, stream, d_stage.ptr(), 2 * DF_FF, DF_D)?)
                    };
                    stream.synchronize()?;
                    out
                };
                let lw = DfLayer {
                    in_norm: load_raw(&format!("layers.{i}.input_layernorm.weight"), &mut h_stage)?,
                    post_norm: load_raw(&format!("layers.{i}.post_attention_layernorm.weight"), &mut h_stage)?,
                    q_norm: load_raw(&format!("layers.{i}.self_attn.q_norm.weight"), &mut h_stage)?,
                    k_norm: load_raw(&format!("layers.{i}.self_attn.k_norm.weight"), &mut h_stage)?,
                    a_base: load_raw(&format!("layers.{i}.attention_conv.base_kernel"), &mut h_stage)?,
                    m_base: load_raw(&format!("layers.{i}.mlp_conv.base_kernel"), &mut h_stage)?,
                    a_proj: load_lin(
                        &format!("layers.{i}.attention_conv.kernel_projection.weight"),
                        DF_KVW,
                        DF_D,
                        pack_q4,
                        pack_q3,
                        &mut h_stage,
                    )?,
                    m_proj: load_lin(
                        &format!("layers.{i}.mlp_conv.kernel_projection.weight"),
                        DF_KVW,
                        DF_D,
                        pack_q4,
                        pack_q3,
                        &mut h_stage,
                    )?,
                    q_proj: load_lin(&format!("layers.{i}.self_attn.q_proj.weight"), DF_D, DF_D, pack_q4, pack_q3, &mut h_stage)?,
                    k_proj: load_lin(&format!("layers.{i}.self_attn.k_proj.weight"), DF_KVW, DF_D, pack_q4, pack_q3, &mut h_stage)?,
                    v_proj: load_lin(&format!("layers.{i}.self_attn.v_proj.weight"), DF_KVW, DF_D, pack_q4, pack_q3, &mut h_stage)?,
                    o_proj: load_lin(&format!("layers.{i}.self_attn.o_proj.weight"), DF_D, DF_D, pack_q4, pack_q3, &mut h_stage)?,
                    gate_up_proj,
                    down_proj: load_lin(&format!("layers.{i}.mlp.down_proj.weight"), DF_D, DF_FF, pack_q4, pack_q3, &mut h_stage)?,
                };
                w_vram += lw.vram_bytes();
                layers.push(lw);
            }
            drop(d_stage);
            drop(h_stage);

            let raw_after_gpu = st.raw_read_digest();
            if let Some(ref store) = wgt_store {
                if wgt_st_meta.is_none() || st.shards_meta_digest().ok() != wgt_st_meta {
                    eprintln!(
                        "[weight-cache] warning: dflash2 shards changed during cold load; skipping save of {}",
                        store.filename()
                    );
                } else {
                    let t_save = Instant::now();
                    match store.begin_writer(ctx).and_then(|mut w| {
                        save_dflash2_to_cache(&mut w, stream, &fc, &hnorm, &norm, &hproj, &layers)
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
            (fc, hnorm, norm, hproj, layers, w_vram)
        };

        // Load selector codebooks into normal Host RAM (0 MiB VRAM!)
        let load_u16_vec = |name: &str| -> Result<Vec<u16>, Box<dyn Error>> {
            let raw = st.read_vec(name)?;
            Ok(raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect())
        };
        let pred_book = load_u16_vec("candidate_selector.predecessor_codebook")?;
        let succ_book = load_u16_vec("candidate_selector.successor_codebook")?;
        let combined_cid = st.content_digest();

        // KV ring + scratch
        let ring_bytes = DF_LAYERS * DF_WIN * DF_KVW * 2;
        let ring_k = ctx.alloc_device(ring_bytes)?;
        let ring_v = ctx.alloc_device(ring_bytes)?;

        let c1 = ctx.alloc_device(max_ingest * DF_D * 2)?;
        let ctx_b = ctx.alloc_device(max_ingest * DF_D * 2)?;
        let ck = ctx.alloc_device(max_ingest * DF_KVW * 2)?;
        let cv = ctx.alloc_device(max_ingest * DF_KVW * 2)?;

        let h_emb = ctx.alloc_pinned(DF_BLOCK * DF_D * 2)?;
        let x = ctx.alloc_device(DF_BLOCK * DF_D * 2)?;
        let y = ctx.alloc_device(DF_BLOCK * DF_D * 2)?;
        let y2 = ctx.alloc_device(DF_BLOCK * DF_D * 2)?;
        let dyn_w = ctx.alloc_device(DF_BLOCK * DF_KVW * 2)?;
        let q = ctx.alloc_device(DF_BLOCK * DF_D * 2)?;
        let kb = ctx.alloc_device(DF_BLOCK * DF_KVW * 2)?;
        let vb = ctx.alloc_device(DF_BLOCK * DF_KVW * 2)?;
        let att = ctx.alloc_device(DF_BLOCK * DF_D * 2)?;
        let a_buf = ctx.alloc_device(DF_BLOCK * DF_D * 2)?;
        let mlp_gu = ctx.alloc_device(DF_BLOCK * 2 * DF_FF * 2)?;
        let mlp_act = ctx.alloc_device(DF_BLOCK * DF_FF * 2)?;
        let hn = ctx.alloc_device(DF_BLOCK * DF_D * 2)?;

        let n_draft = DF_BLOCK - 1;
        let g_dev = ctx.alloc_device(n_draft * DF_RANK * 4)?;
        let logits = ctx.alloc_device(n_draft * DF_VOCAB * 4)?;
        let pm = ctx.alloc_device(DF_BLOCK * 32 * 16 * 4)?;
        let pl = ctx.alloc_device(DF_BLOCK * 32 * 16 * 4)?;
        let pacc = ctx.alloc_device(DF_BLOCK * 32 * 16 * 128 * 4)?;
        let pv = ctx.alloc_device(n_draft * 64 * DF_TOPK * 4)?;
        let pi = ctx.alloc_device(n_draft * 64 * DF_TOPK * 4)?;
        let d_top_ids = ctx.alloc_device(n_draft * DF_TOPK * 4)?;
        let d_top_vals = ctx.alloc_device(n_draft * DF_TOPK * 4)?;
        let h_top_ids = ctx.alloc_pinned(n_draft * DF_TOPK * 4)?;
        let h_top_vals = ctx.alloc_pinned(n_draft * DF_TOPK * 4)?;
        let h_g = ctx.alloc_pinned(n_draft * DF_RANK * 4)?;
        let graphs_enabled = std::env::var_os("M3TIS_NO_GRAPH").is_none();
        let h_ingest_ctrl = ctx.alloc_pinned(16)?;
        let d_ingest_ctrl = ctx.alloc_device(16)?;
        let ingest_ctrl_ev = ctx.event()?;
        let h_propose_ctrl = ctx.alloc_pinned(16)?;
        let d_propose_ctrl = ctx.alloc_device(16)?;
        let propose_ctrl_ev = ctx.event()?;

        let vram_bytes = w_vram
            + ring_k.len()
            + ring_v.len()
            + c1.len()
            + ctx_b.len()
            + ck.len()
            + cv.len()
            + x.len()
            + y.len()
            + y2.len()
            + dyn_w.len()
            + q.len()
            + kb.len()
            + vb.len()
            + att.len()
            + a_buf.len()
            + mlp_gu.len()
            + mlp_act.len()
            + hn.len()
            + g_dev.len()
            + logits.len()
            + pm.len()
            + pl.len()
            + pacc.len()
            + pv.len()
            + pi.len()
            + d_top_ids.len()
            + d_top_vals.len()
            + d_ingest_ctrl.len()
            + d_propose_ctrl.len();

        let mut dr = Self {
            kernels,
            fc,
            hnorm,
            norm,
            hproj,
            layers,
            pred_book,
            succ_book,
            ring_k,
            ring_v,
            from_pos: 0,
            max_ingest,
            c1,
            ctx: ctx_b,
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
            g_dev,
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
            h_g,
            graphs_enabled,
            h_ingest_ctrl,
            d_ingest_ctrl,
            ingest_ctrl_ev,
            ingest_ctrl_fence: StagingFence::Idle,
            ingest_graphs: HashMap::new(),
            h_propose_ctrl,
            d_propose_ctrl,
            propose_ctrl_ev,
            propose_ctrl_fence: StagingFence::Idle,
            propose_layers_graph: None,
            vram_bytes,
            load_secs: t0.elapsed().as_secs_f64(),
            content_digest: combined_cid,
            pack_mode,
        };
        dr.reset(stream)?;
        Ok(dr)
    }

    pub fn reset(&mut self, stream: &Stream) -> m3tis_cuda::Result<()> {
        self.from_pos = 0;
        stream.memset_d32_async(self.ring_k.ptr(), 0, self.ring_k.len() / 4)?;
        stream.memset_d32_async(self.ring_v.ptr(), 0, self.ring_v.len() / 4)?;
        Ok(())
    }

    /// Snapshot the drafter's sliding-window KV rings into Host RAM for multi-turn Prefix KV Caching.
    pub fn snapshot_rings(&self, stream: &Stream) -> m3tis_cuda::Result<(Vec<u8>, Vec<u8>, i64)> {
        let mut rk = vec![0u8; self.ring_k.len()];
        let mut rv = vec![0u8; self.ring_v.len()];
        let copy_res: m3tis_cuda::Result<()> = (|| unsafe {
            stream.dtoh_async(rk.as_mut_ptr(), self.ring_k.ptr(), rk.len())?;
            stream.dtoh_async(rv.as_mut_ptr(), self.ring_v.ptr(), rv.len())?;
            Ok(())
        })();
        let sync_res = stream.synchronize();
        copy_res?;
        sync_res?;
        Ok((rk, rv, self.from_pos))
    }

    /// Validate drafter ring buffer lengths and `from_pos` before mutating GPU state.
    pub fn validate_rings(
        &self,
        rk: &[u8],
        rv: &[u8],
        from_pos: i64,
        pos: usize,
    ) -> Result<(), String> {
        if rk.len() != self.ring_k.len() {
            return Err(format!(
                "DFlash2 ring_k bytes {} != expected {}",
                rk.len(),
                self.ring_k.len()
            ));
        }
        if rv.len() != self.ring_v.len() {
            return Err(format!(
                "DFlash2 ring_v bytes {} != expected {}",
                rv.len(),
                self.ring_v.len()
            ));
        }
        if from_pos < 0 || (from_pos as usize) > pos {
            return Err(format!(
                "DFlash2 from_pos {from_pos} out of valid range 0..={pos}"
            ));
        }
        Ok(())
    }

    /// Restore the drafter's sliding-window KV rings from a Host RAM prefix snapshot.
    pub fn restore_rings(
        &mut self,
        stream: &Stream,
        rk: &[u8],
        rv: &[u8],
        from_pos: i64,
        pos: usize,
    ) -> m3tis_cuda::Result<()> {
        if let Err(msg) = self.validate_rings(rk, rv, from_pos, pos) {
            return Err(m3tis_cuda::CudaError {
                op: "DFlash2Drafter::restore_rings",
                code: 1,
                msg,
            });
        }
        self.from_pos = from_pos;
        unsafe {
            stream.htod_async(self.ring_k.ptr(), rk.as_ptr(), rk.len())?;
            stream.htod_async(self.ring_v.ptr(), rv.as_ptr(), rv.len())?;
        }
        Ok(())
    }

    /// Ingest `rows` target tap rows (`taps_ptr: [rows, 5 * 4096]` BF16) at positions `pos0 .. pos0 + rows`
    /// into all 5 drafter sliding-window KV rings.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        glm: &GlmOpsKernels,
        taps_ptr: CuDevicePtr,
        pos0: usize,
        rows: usize,
    ) -> m3tis_cuda::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let tap_row_bytes = 5 * DF_D * 2;
        let layer_ring_bytes = DF_WIN * DF_KVW * 2;
        let mut off = 0usize;
        while off < rows {
            let n = (rows - off).min(self.max_ingest);
            let src = taps_ptr + (off * tap_row_bytes) as u64;
            let cur_pos = (pos0 + off) as i64;
            let gkey = (n, src);
            let can_graph = self.graphs_enabled
                && n <= DF_WIN
                && (self.ingest_graphs.contains_key(&gkey) || self.ingest_graphs.len() < 64);
            if can_graph {
                self.ingest_ctrl_fence.wait_idle(&self.ingest_ctrl_ev)?;
                unsafe {
                    *(self.h_ingest_ctrl.as_mut_ptr() as *mut i64) = cur_pos;
                    stream.htod_async(self.d_ingest_ctrl.ptr(), self.h_ingest_ctrl.as_ptr(), 8)?;
                }
                self.ingest_ctrl_fence
                    .record_after_enqueue(stream, &self.ingest_ctrl_ev, Ok(()))?;
                if !self.ingest_graphs.contains_key(&gkey) {
                    let ctrl_ptr = self.d_ingest_ctrl.ptr();
                    stream.begin_capture()?;
                    let cap_res: m3tis_cuda::Result<()> = (|| {
                        self.fc.apply(lin, stream, src, 5 * DF_D, self.c1.ptr(), DF_D, n, false)?;
                        glm.rmsnorm_bf16(stream, self.c1.ptr(), DF_D, self.hnorm.ptr(), self.ctx.ptr(), DF_D, n, DF_D, DF_EPS)?;
                        for (li, lw) in self.layers.iter().enumerate() {
                            lw.k_proj.apply(lin, stream, self.ctx.ptr(), DF_D, self.ck.ptr(), DF_KVW, n, false)?;
                            lw.v_proj.apply(lin, stream, self.ctx.ptr(), DF_D, self.cv.ptr(), DF_KVW, n, false)?;
                            self.kernels.ctx_kv_ctrl(
                                stream,
                                self.ck.ptr(),
                                self.cv.ptr(),
                                lw.k_norm.ptr(),
                                self.ring_k.at(li * layer_ring_bytes),
                                self.ring_v.at(li * layer_ring_bytes),
                                cur_pos,
                                DF_EPS,
                                DF_THETA,
                                n,
                                ctrl_ptr,
                            )?;
                        }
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
                self.fc.apply(lin, stream, src, 5 * DF_D, self.c1.ptr(), DF_D, n, false)?;
                glm.rmsnorm_bf16(stream, self.c1.ptr(), DF_D, self.hnorm.ptr(), self.ctx.ptr(), DF_D, n, DF_D, DF_EPS)?;
                for (li, lw) in self.layers.iter().enumerate() {
                    lw.k_proj.apply(lin, stream, self.ctx.ptr(), DF_D, self.ck.ptr(), DF_KVW, n, false)?;
                    lw.v_proj.apply(lin, stream, self.ctx.ptr(), DF_D, self.cv.ptr(), DF_KVW, n, false)?;
                    self.kernels.ctx_kv(
                        stream,
                        self.ck.ptr(),
                        self.cv.ptr(),
                        lw.k_norm.ptr(),
                        self.ring_k.at(li * layer_ring_bytes),
                        self.ring_v.at(li * layer_ring_bytes),
                        cur_pos,
                        DF_EPS,
                        DF_THETA,
                        n,
                    )?;
                }
            }
            off += n;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_propose_layers(
        &self,
        stream: &Stream,
        lin: &LinearKernels,
        glm: &GlmOpsKernels,
        pos: usize,
        ctrl_ptr: CuDevicePtr,
    ) -> m3tis_cuda::Result<()> {
        let layer_ring_bytes = DF_WIN * DF_KVW * 2;
        for (li, lw) in self.layers.iter().enumerate() {
            // 1. Attention wrapped in dynamic 2-tap conv
            glm.rmsnorm_bf16(stream, self.x.ptr(), DF_D, lw.in_norm.ptr(), self.y.ptr(), DF_D, DF_BLOCK, DF_D, DF_EPS)?;
            lw.a_proj.apply(lin, stream, self.y.ptr(), DF_D, self.dyn_w.ptr(), DF_KVW, DF_BLOCK, false)?;
            self.kernels.conv(stream, self.y.ptr(), self.dyn_w.ptr(), 0, lw.a_base.ptr(), self.y2.ptr(), false, DF_BLOCK)?;
            lw.q_proj.apply(lin, stream, self.y2.ptr(), DF_D, self.q.ptr(), DF_D, DF_BLOCK, false)?;
            lw.k_proj.apply(lin, stream, self.y2.ptr(), DF_D, self.kb.ptr(), DF_KVW, DF_BLOCK, false)?;
            lw.v_proj.apply(lin, stream, self.y2.ptr(), DF_D, self.vb.ptr(), DF_KVW, DF_BLOCK, false)?;
            self.kernels.block_qk_rope_ctrl(
                stream,
                self.q.ptr(),
                self.kb.ptr(),
                lw.q_norm.ptr(),
                lw.k_norm.ptr(),
                pos as i64,
                DF_EPS,
                DF_THETA,
                self.q.ptr(),
                self.kb.ptr(),
                DF_BLOCK,
                ctrl_ptr,
            )?;
            self.kernels.attn_ctrl(
                stream,
                self.q.ptr(),
                self.kb.ptr(),
                self.vb.ptr(),
                self.ring_k.at(li * layer_ring_bytes),
                self.ring_v.at(li * layer_ring_bytes),
                pos as i64,
                self.from_pos,
                DF_SCALE,
                self.pm.ptr(),
                self.pl.ptr(),
                self.pacc.ptr(),
                self.att.ptr(),
                ctrl_ptr,
            )?;
            lw.o_proj.apply(lin, stream, self.att.ptr(), DF_D, self.a_buf.ptr(), DF_D, DF_BLOCK, false)?;
            self.kernels.conv(
                stream,
                self.a_buf.ptr(),
                self.dyn_w.ptr(),
                1,
                lw.a_base.at(2 * DF_D * 2),
                self.x.ptr(),
                true,
                DF_BLOCK,
            )?;

            // 2. MLP wrapped in dynamic 2-tap conv (Qwen3 drafter uses UNCLAMPED SwiGLU, limit = 0.0!)
            glm.rmsnorm_bf16(stream, self.x.ptr(), DF_D, lw.post_norm.ptr(), self.y.ptr(), DF_D, DF_BLOCK, DF_D, DF_EPS)?;
            lw.m_proj.apply(lin, stream, self.y.ptr(), DF_D, self.dyn_w.ptr(), DF_KVW, DF_BLOCK, false)?;
            self.kernels.conv(stream, self.y.ptr(), self.dyn_w.ptr(), 0, lw.m_base.ptr(), self.y2.ptr(), false, DF_BLOCK)?;
            lw.gate_up_proj.apply(lin, stream, self.y2.ptr(), DF_D, self.mlp_gu.ptr(), 2 * DF_FF, DF_BLOCK, false)?;
            lin.swiglu_split_bf16(stream, self.mlp_gu.ptr(), self.mlp_act.ptr(), DF_BLOCK, DF_FF, 0.0)?;
            lw.down_proj.apply(lin, stream, self.mlp_act.ptr(), DF_FF, self.a_buf.ptr(), DF_D, DF_BLOCK, false)?;
            self.kernels.conv(
                stream,
                self.a_buf.ptr(),
                self.dyn_w.ptr(),
                1,
                lw.m_base.at(2 * DF_D * 2),
                self.x.ptr(),
                true,
                DF_BLOCK,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_propose_head<F>(
        &self,
        stream: &Stream,
        lin: &LinearKernels,
        glm: &GlmOpsKernels,
        apply_lm_head: F,
        n_draft: usize,
    ) -> m3tis_cuda::Result<()>
    where
        F: FnOnce(&Stream, CuDevicePtr, CuDevicePtr, usize) -> m3tis_cuda::Result<()>,
    {
        // 3. Final norm + shared target lm_head + top-16 + selector hidden projection (only rows 1..=n_draft!)
        glm.rmsnorm_bf16(stream, self.x.ptr(), DF_D, self.norm.ptr(), self.hn.ptr(), DF_D, 1 + n_draft, DF_D, DF_EPS)?;
        let hn_drafts = self.hn.at(DF_D * 2); // rows 1..8
        apply_lm_head(stream, hn_drafts, self.logits.ptr(), n_draft)?;
        self.kernels.top16_f32(
            stream,
            self.logits.ptr(),
            DF_VOCAB,
            n_draft,
            self.pv.ptr(),
            self.pi.ptr(),
            self.d_top_ids.ptr(),
            self.d_top_vals.ptr(),
        )?;
        lin.linear_bf16(
            stream,
            hn_drafts,
            DF_D,
            self.hproj.ptr(),
            self.g_dev.ptr(),
            DF_RANK,
            n_draft,
            DF_RANK,
            DF_D,
            true,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_propose_gpu<F>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        glm: &GlmOpsKernels,
        embed_host: &[u8],
        apply_lm_head: F,
        anchor: i32,
        pos: usize,
        n_draft: usize,
    ) -> Result<(), Box<dyn Error>>
    where
        F: FnOnce(&Stream, CuDevicePtr, CuDevicePtr, usize) -> m3tis_cuda::Result<()>,
    {
        self.propose_ctrl_fence.wait_idle(&self.propose_ctrl_ev)?;
        let row_bytes = DF_D * 2;
        let emb_dst = self.h_emb.as_mut_slice();
        for t in 0..DF_BLOCK {
            let tok = if t == 0 { anchor } else { DF_MASK_TOKEN } as usize;
            let s_off = tok * row_bytes;
            let d_off = t * row_bytes;
            emb_dst[d_off..d_off + row_bytes].copy_from_slice(&embed_host[s_off..s_off + row_bytes]);
        }
        unsafe {
            stream.htod_async(self.x.ptr(), self.h_emb.as_ptr(), DF_BLOCK * row_bytes)?;
        }

        if self.graphs_enabled {
            let ctrl_res = unsafe {
                let p = self.h_propose_ctrl.as_mut_ptr() as *mut i64;
                *p = pos as i64;
                *p.add(1) = self.from_pos;
                stream.htod_async(self.d_propose_ctrl.ptr(), self.h_propose_ctrl.as_ptr(), 16)
            };
            self.propose_ctrl_fence
                .record_after_enqueue(stream, &self.propose_ctrl_ev, ctrl_res)?;
            if self.propose_layers_graph.is_none() {
                let ctrl_ptr = self.d_propose_ctrl.ptr();
                stream.begin_capture()?;
                if let Err(e) = self.launch_propose_layers(stream, lin, glm, pos, ctrl_ptr) {
                    stream.abort_capture();
                    return Err(e.into());
                }
                let exec = stream.end_capture_instantiate()?;
                self.propose_layers_graph = Some(exec);
            }
            self.propose_layers_graph.as_ref().unwrap().launch(stream)?;
        } else {
            self.propose_ctrl_fence
                .record_after_enqueue(stream, &self.propose_ctrl_ev, Ok(()))?;
            self.launch_propose_layers(stream, lin, glm, pos, 0)?;
        }
        // Always run final norm + per-call FnOnce lm_head + top16 + hproj outside capture
        self.launch_propose_head(stream, lin, glm, apply_lm_head, n_draft)?;

        unsafe {
            stream.dtoh_async(self.h_top_ids.as_mut_ptr(), self.d_top_ids.ptr(), n_draft * DF_TOPK * 4)?;
            stream.dtoh_async(self.h_top_vals.as_mut_ptr(), self.d_top_vals.ptr(), n_draft * DF_TOPK * 4)?;
            stream.dtoh_async(self.h_g.as_mut_ptr(), self.g_dev.ptr(), n_draft * DF_RANK * 4)?;
        }
        stream.synchronize()?;
        self.propose_ctrl_fence = StagingFence::Idle;
        Ok(())
    }

    /// Propose up to `max_drafts` (`1..=7`) candidate tokens starting after `anchor` at `pos`,
    /// stopping early if cumulative selector confidence drops below `conf_threshold` (`0.0` = always propose `max_drafts`).
    #[allow(clippy::too_many_arguments)]
    pub fn propose<F>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        glm: &GlmOpsKernels,
        embed_host: &[u8],
        apply_lm_head: F,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
    ) -> Result<(Vec<i32>, Vec<f32>), Box<dyn Error>>
    where
        F: FnOnce(&Stream, CuDevicePtr, CuDevicePtr, usize) -> m3tis_cuda::Result<()>,
    {
        let max_d = max_drafts.clamp(1, DF_BLOCK - 1);
        let n_draft = max_d;
        self.run_propose_gpu(stream, lin, glm, embed_host, apply_lm_head, anchor, pos, n_draft)?;

        // 4. Sequential codebook candidate selector on host (~5 us!)
        let ids_slice = &self.h_top_ids.as_i32_mut()[..n_draft * DF_TOPK];
        let vals_slice = &self.h_top_vals.as_f32_mut()[..n_draft * DF_TOPK];
        let g_slice = &self.h_g.as_f32_mut()[..n_draft * DF_RANK];

        #[inline]
        fn bf(u: u16) -> f32 {
            f32::from_bits((u as u32) << 16)
        }

        let mut drafts = Vec::with_capacity(max_d);
        let mut row_cum_probs = Vec::with_capacity(1 + max_d);
        row_cum_probs.push(1.0f32);
        let mut prev = anchor as usize;
        let mut cum_prob = 1.0f64;
        let mut pg = [0.0f32; DF_RANK];
        let mut scores = [0.0f32; DF_TOPK];

        for t in 0..max_d {
            let g_row = &g_slice[t * DF_RANK..(t + 1) * DF_RANK];
            let p_row = &self.pred_book[prev * DF_RANK..(prev + 1) * DF_RANK];
            for j in 0..DF_RANK {
                pg[j] = bf(p_row[j]) * g_row[j];
            }
            let c_ids = &ids_slice[t * DF_TOPK..(t + 1) * DF_TOPK];
            let c_vals = &vals_slice[t * DF_TOPK..(t + 1) * DF_TOPK];
            let mut best = 0usize;
            for m in 0..DF_TOPK {
                let cid = c_ids[m] as usize;
                let s_row = &self.succ_book[cid * DF_RANK..(cid + 1) * DF_RANK];
                let mut dot = 0.0f32;
                for j in 0..DF_RANK {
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
            let chosen = c_ids[best];
            // Always propose at least 1 draft; truncate tail when cumulative confidence drops below threshold!
            if t > 0 && conf_threshold > 0.0 && cum_prob * prob < conf_threshold {
                break;
            }
            cum_prob *= prob;
            drafts.push(chosen);
            row_cum_probs.push(cum_prob as f32);
            prev = chosen as usize;
        }
        Ok((drafts, row_cum_probs))
    }

    /// Milestone 8: Zero-Extra-GPU-Pass 2-Branch Speculative Tree Proposal (`0.005 ms` extra CPU selector!).
    /// Runs ONE standard in-distribution DFlash2 block pass, decodes the primary path `primary`, picks the
    /// highest expected-hit-probability uncertain fork `f = argmax_t (P(reach t) * p_2(t))`, and decodes a
    /// coherent alternative continuation `branch_b` directly from the SAME pass's `top-16` + bigram codebook!
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree<F>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        glm: &GlmOpsKernels,
        embed_host: &[u8],
        apply_lm_head: F,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
        max_verify_rows: usize,
    ) -> Result<DraftTree, Box<dyn Error>>
    where
        F: FnOnce(&Stream, CuDevicePtr, CuDevicePtr, usize) -> m3tis_cuda::Result<()>,
    {
        let max_d = max_drafts.clamp(1, DF_BLOCK - 1);
        let n_draft = max_d;
        self.run_propose_gpu(stream, lin, glm, embed_host, apply_lm_head, anchor, pos, n_draft)?;

        let ids_slice = &self.h_top_ids.as_i32_mut()[..n_draft * DF_TOPK];
        let vals_slice = &self.h_top_vals.as_f32_mut()[..n_draft * DF_TOPK];
        let g_slice = &self.h_g.as_f32_mut()[..n_draft * DF_RANK];

        #[inline]
        fn bf(u: u16) -> f32 {
            f32::from_bits((u as u32) << 16)
        }

        let mut pg = [0.0f32; DF_RANK];
        let mut scores = [0.0f32; DF_TOPK];
        let score_slot = |t: usize, prev: usize, pg: &mut [f32; DF_RANK], scores: &mut [f32; DF_TOPK]| -> (i32, f64, i32, f64) {
            let g_row = &g_slice[t * DF_RANK..(t + 1) * DF_RANK];
            let p_row = &self.pred_book[prev * DF_RANK..(prev + 1) * DF_RANK];
            for j in 0..DF_RANK {
                pg[j] = bf(p_row[j]) * g_row[j];
            }
            let c_ids = &ids_slice[t * DF_TOPK..(t + 1) * DF_TOPK];
            let c_vals = &vals_slice[t * DF_TOPK..(t + 1) * DF_TOPK];
            let mut best = 0usize;
            let mut second = 1usize;
            for m in 0..DF_TOPK {
                let cid = c_ids[m] as usize;
                let s_row = &self.succ_book[cid * DF_RANK..(cid + 1) * DF_RANK];
                let mut dot = 0.0f32;
                for j in 0..DF_RANK {
                    dot += pg[j] * bf(s_row[j]);
                }
                scores[m] = c_vals[m] + dot;
            }
            if scores[1] > scores[0] {
                best = 1;
                second = 0;
            }
            for m in 2..DF_TOPK {
                if scores[m] > scores[best] {
                    second = best;
                    best = m;
                } else if scores[m] > scores[second] {
                    second = m;
                }
            }
            let mut z = 0.0f64;
            for &sc in scores.iter() {
                z += ((sc - scores[best]) as f64).exp();
            }
            let p1 = 1.0 / z;
            let p2 = ((scores[second] - scores[best]) as f64).exp() / z;
            (c_ids[best], p1, c_ids[second], p2)
        };

        // 1. Decode Primary Branch (Branch A) + per-row cumulative probabilities
        let mut primary = Vec::with_capacity(max_d);
        let mut row_cum_probs = Vec::with_capacity(1 + max_d);
        row_cum_probs.push(1.0f32);
        let mut prev = anchor as usize;
        let mut cum_prob = 1.0f64;
        let mut best_fork: Option<(f64, usize, i32)> = None; // (expected_hit_prob, fork_pos, alt_tok)

        for t in 0..max_d {
            let (tok1, p1, tok2, p2) = score_slot(t, prev, &mut pg, &mut scores);
            if t > 0 && conf_threshold > 0.0 && cum_prob * p1 < conf_threshold {
                break;
            }
            let hit_prob = cum_prob * p2;
            if tok2 != tok1 && best_fork.map_or(true, |(bs, _, _)| hit_prob > bs) {
                best_fork = Some((hit_prob, t, tok2));
            }
            cum_prob *= p1;
            primary.push(tok1);
            row_cum_probs.push(cum_prob as f32);
            prev = tok1 as usize;
        }

        // 2. Decode Branch B ONLY on genuine high-EV 2-way ties (capped to <=3 rows so verify stays fast!)
        let mut fork_pos = primary.len();
        let mut branch_b = Vec::new();
        let mut branch_b_ev_gain = 0.0f64;
        let max_b_rows = max_verify_rows.saturating_sub(1 + primary.len()).min(3);
        if max_b_rows >= 1 {
            if let Some((hit_prob, fpos, alt_tok)) = best_fork {
                if hit_prob >= 0.18 {
                    fork_pos = fpos;
                    branch_b.push(alt_tok);
                    let mut prev_b = alt_tok as usize;
                    let mut cum_b = 1.0f64;
                    let mut ev_sum = 1.0f64;
                    for t in (fpos + 1)..max_d {
                        if branch_b.len() >= max_b_rows {
                            break;
                        }
                        let (tok1_b, p1_b, _, _) = score_slot(t, prev_b, &mut pg, &mut scores);
                        if conf_threshold > 0.0 && cum_b * p1_b < (conf_threshold * 0.65).max(0.35) {
                            break;
                        }
                        cum_b *= p1_b;
                        ev_sum += cum_b;
                        branch_b.push(tok1_b);
                        prev_b = tok1_b as usize;
                    }
                    branch_b_ev_gain = hit_prob * ev_sum;
                }
            }
        }

        Ok(DraftTree {
            primary,
            row_cum_probs,
            fork_pos,
            branch_b,
            branch_b_ev_gain,
        })
    }

    /// DICE synchronized Gumbel-Max linear proposal (`temperature > 0`, arXiv:2611.27891).
    /// Scores each slot `t` at `draw_pos = pos + 1 + t` using the exact shared Gumbel draw
    /// used by the target verifier, returning `(drafts, row_cum_probs)`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_dice<F>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        glm: &GlmOpsKernels,
        embed_host: &[u8],
        apply_lm_head: F,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
        dice_cfg: crate::dice::DiceConfig,
    ) -> Result<(Vec<i32>, Vec<f32>), Box<dyn Error>>
    where
        F: FnOnce(&Stream, CuDevicePtr, CuDevicePtr, usize) -> m3tis_cuda::Result<()>,
    {
        let max_d = max_drafts.clamp(1, DF_BLOCK - 1);
        let n_draft = max_d;
        self.run_propose_gpu(stream, lin, glm, embed_host, apply_lm_head, anchor, pos, n_draft)?;

        let ids_slice = &self.h_top_ids.as_i32_mut()[..n_draft * DF_TOPK];
        let vals_slice = &self.h_top_vals.as_f32_mut()[..n_draft * DF_TOPK];
        let g_slice = &self.h_g.as_f32_mut()[..n_draft * DF_RANK];

        #[inline]
        fn bf(u: u16) -> f32 {
            f32::from_bits((u as u32) << 16)
        }

        let mut drafts = Vec::with_capacity(max_d);
        let mut row_cum_probs = Vec::with_capacity(1 + max_d);
        row_cum_probs.push(1.0f32);
        let mut prev = (anchor.max(0) as usize).min(DF_VOCAB - 1);
        let mut cum_prob = 1.0f64;
        let mut pg = [0.0f32; DF_RANK];
        let mut scores = [f32::NEG_INFINITY; DF_TOPK];

        for t in 0..max_d {
            let g_row = &g_slice[t * DF_RANK..(t + 1) * DF_RANK];
            let p_row = &self.pred_book[prev * DF_RANK..(prev + 1) * DF_RANK];
            for j in 0..DF_RANK {
                pg[j] = bf(p_row[j]) * g_row[j];
            }
            let c_ids = &ids_slice[t * DF_TOPK..(t + 1) * DF_TOPK];
            let c_vals = &vals_slice[t * DF_TOPK..(t + 1) * DF_TOPK];
            for m in 0..DF_TOPK {
                if c_ids[m] < 0 || (c_ids[m] as usize) >= DF_VOCAB || !c_vals[m].is_finite() {
                    scores[m] = f32::NEG_INFINITY;
                    continue;
                }
                let cid = c_ids[m] as usize;
                let s_row = &self.succ_book[cid * DF_RANK..(cid + 1) * DF_RANK];
                let mut dot = 0.0f32;
                for j in 0..DF_RANK {
                    dot += pg[j] * bf(s_row[j]);
                }
                scores[m] = c_vals[m] + dot;
            }
            let draw_pos = (pos + 1 + t) as u64;
            let (chosen, r1, _, _) =
                crate::dice::dice_select_top2(c_ids, &scores, DF_VOCAB, dice_cfg, draw_pos);
            if t > 0 && conf_threshold > 0.0 && cum_prob * r1 < conf_threshold {
                break;
            }
            cum_prob *= r1;
            drafts.push(chosen);
            row_cum_probs.push(cum_prob as f32);
            prev = (chosen.max(0) as usize).min(DF_VOCAB - 1);
        }
        Ok((drafts, row_cum_probs))
    }

    /// DICE synchronized Gumbel-Max 2-branch speculative tree proposal (`temperature > 0`).
    /// Primary branch and Branch B both share the exact target Gumbel draw at `pos + 1 + t`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree_dice<F>(
        &mut self,
        stream: &Stream,
        lin: &LinearKernels,
        glm: &GlmOpsKernels,
        embed_host: &[u8],
        apply_lm_head: F,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        conf_threshold: f64,
        max_verify_rows: usize,
        dice_cfg: crate::dice::DiceConfig,
    ) -> Result<DraftTree, Box<dyn Error>>
    where
        F: FnOnce(&Stream, CuDevicePtr, CuDevicePtr, usize) -> m3tis_cuda::Result<()>,
    {
        let max_d = max_drafts.clamp(1, DF_BLOCK - 1);
        let n_draft = max_d;
        self.run_propose_gpu(stream, lin, glm, embed_host, apply_lm_head, anchor, pos, n_draft)?;

        let ids_slice = &self.h_top_ids.as_i32_mut()[..n_draft * DF_TOPK];
        let vals_slice = &self.h_top_vals.as_f32_mut()[..n_draft * DF_TOPK];
        let g_slice = &self.h_g.as_f32_mut()[..n_draft * DF_RANK];

        #[inline]
        fn bf(u: u16) -> f32 {
            f32::from_bits((u as u32) << 16)
        }

        let mut pg = [0.0f32; DF_RANK];
        let mut scores = [f32::NEG_INFINITY; DF_TOPK];
        let score_slot = |t: usize, prev: usize, pg: &mut [f32; DF_RANK], scores: &mut [f32; DF_TOPK]| -> (i32, f64, i32, f64) {
            let g_row = &g_slice[t * DF_RANK..(t + 1) * DF_RANK];
            let p_row = &self.pred_book[prev * DF_RANK..(prev + 1) * DF_RANK];
            for j in 0..DF_RANK {
                pg[j] = bf(p_row[j]) * g_row[j];
            }
            let c_ids = &ids_slice[t * DF_TOPK..(t + 1) * DF_TOPK];
            let c_vals = &vals_slice[t * DF_TOPK..(t + 1) * DF_TOPK];
            for m in 0..DF_TOPK {
                if c_ids[m] < 0 || (c_ids[m] as usize) >= DF_VOCAB || !c_vals[m].is_finite() {
                    scores[m] = f32::NEG_INFINITY;
                    continue;
                }
                let cid = c_ids[m] as usize;
                let s_row = &self.succ_book[cid * DF_RANK..(cid + 1) * DF_RANK];
                let mut dot = 0.0f32;
                for j in 0..DF_RANK {
                    dot += pg[j] * bf(s_row[j]);
                }
                scores[m] = c_vals[m] + dot;
            }
            let draw_pos = (pos + 1 + t) as u64;
            crate::dice::dice_select_top2(c_ids, scores, DF_VOCAB, dice_cfg, draw_pos)
        };

        let mut primary = Vec::with_capacity(max_d);
        let mut row_cum_probs = Vec::with_capacity(1 + max_d);
        row_cum_probs.push(1.0f32);
        let mut prev = (anchor.max(0) as usize).min(DF_VOCAB - 1);
        let mut cum_prob = 1.0f64;
        let mut best_fork: Option<(f64, usize, i32)> = None;

        for t in 0..max_d {
            let (tok1, r1, tok2, r2) = score_slot(t, prev, &mut pg, &mut scores);
            if t > 0 && conf_threshold > 0.0 && cum_prob * r1 < conf_threshold {
                break;
            }
            let hit_prob = cum_prob * r2;
            if tok2 != tok1 && best_fork.map_or(true, |(bs, _, _)| hit_prob > bs) {
                best_fork = Some((hit_prob, t, tok2));
            }
            cum_prob *= r1;
            primary.push(tok1);
            row_cum_probs.push(cum_prob as f32);
            prev = (tok1.max(0) as usize).min(DF_VOCAB - 1);
        }

        let mut fork_pos = primary.len();
        let mut branch_b = Vec::new();
        let mut branch_b_ev_gain = 0.0f64;
        let max_b_rows = max_verify_rows.saturating_sub(1 + primary.len()).min(3);
        if max_b_rows >= 1 {
            if let Some((hit_prob, fpos, alt_tok)) = best_fork {
                if hit_prob >= 0.18 {
                    fork_pos = fpos;
                    branch_b.push(alt_tok);
                    let mut prev_b = (alt_tok.max(0) as usize).min(DF_VOCAB - 1);
                    let mut cum_b = 1.0f64;
                    let mut ev_sum = 1.0f64;
                    for t in (fpos + 1)..max_d {
                        if branch_b.len() >= max_b_rows {
                            break;
                        }
                        let (tok1_b, r1_b, _, _) = score_slot(t, prev_b, &mut pg, &mut scores);
                        if conf_threshold > 0.0 && cum_b * r1_b < (conf_threshold * 0.65).max(0.35) {
                            break;
                        }
                        cum_b *= r1_b;
                        ev_sum += cum_b;
                        branch_b.push(tok1_b);
                        prev_b = (tok1_b.max(0) as usize).min(DF_VOCAB - 1);
                    }
                    branch_b_ev_gain = hit_prob * ev_sum;
                }
            }
        }

        Ok(DraftTree {
            primary,
            row_cum_probs,
            fork_pos,
            branch_b,
            branch_b_ev_gain,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(x: f32) -> u16 {
        let bits = x.to_bits();
        let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        (round >> 16) as u16
    }

    fn make_bf16_vec(len: usize, seed: &mut u64, scale: f32, bias: f32) -> Vec<u16> {
        (0..len)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = (((*seed >> 33) as i32) as f32 / (i32::MAX as f32)) * scale + bias;
                f32_to_bf16(v)
            })
            .collect()
    }

    fn upload_u16(ctx: &Arc<CudaContext>, stream: &Stream, data: &[u16]) -> DeviceBuf {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
        let buf = ctx.alloc_device(bytes.len()).unwrap();
        unsafe { stream.htod_async(buf.ptr(), bytes.as_ptr(), bytes.len()).unwrap() };
        stream.synchronize().unwrap();
        buf
    }

    fn make_q4_linear(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        lin: &LinearKernels,
        d_stage: &DeviceBuf,
        n: usize,
        k: usize,
        seed: &mut u64,
        scale: f32,
    ) -> DfLinear {
        let w = make_bf16_vec(n * k, seed, scale, 0.0);
        let bytes = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 2) };
        unsafe { stream.htod_async(d_stage.ptr(), bytes.as_ptr(), bytes.len()).unwrap() };
        let q4 = lin.pack_bf16_to_q4(ctx, stream, d_stage.ptr(), n, k).unwrap();
        stream.synchronize().unwrap();
        DfLinear::Q4(q4)
    }

    fn build_synthetic_drafter(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        lin: &LinearKernels,
        graphs_enabled: bool,
        max_ingest: usize,
    ) -> DFlash2Drafter {
        let mut seed = 0x51a7_d1a2_9933_u64;
        let kernels = DFlash2Kernels::load(ctx).unwrap();
        let max_stage = (DF_D * (5 * DF_D)).max(2 * DF_FF * DF_D) * 2;
        let d_stage = ctx.alloc_device(max_stage).unwrap();

        let fc = make_q4_linear(ctx, stream, lin, &d_stage, DF_D, 5 * DF_D, &mut seed, 0.02);
        let hnorm = upload_u16(ctx, stream, &make_bf16_vec(DF_D, &mut seed, 0.05, 1.0));
        let norm = upload_u16(ctx, stream, &make_bf16_vec(DF_D, &mut seed, 0.05, 1.0));
        let hproj = upload_u16(ctx, stream, &make_bf16_vec(DF_RANK * DF_D, &mut seed, 0.02, 0.0));

        let num_layers = 2usize;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(DfLayer {
                in_norm: upload_u16(ctx, stream, &make_bf16_vec(DF_D, &mut seed, 0.05, 1.0)),
                post_norm: upload_u16(ctx, stream, &make_bf16_vec(DF_D, &mut seed, 0.05, 1.0)),
                q_norm: upload_u16(ctx, stream, &make_bf16_vec(128, &mut seed, 0.05, 1.0)),
                k_norm: upload_u16(ctx, stream, &make_bf16_vec(128, &mut seed, 0.05, 1.0)),
                a_base: upload_u16(ctx, stream, &make_bf16_vec(4 * DF_D, &mut seed, 0.05, 0.5)),
                m_base: upload_u16(ctx, stream, &make_bf16_vec(4 * DF_D, &mut seed, 0.05, 0.5)),
                a_proj: make_q4_linear(ctx, stream, lin, &d_stage, DF_KVW, DF_D, &mut seed, 0.02),
                m_proj: make_q4_linear(ctx, stream, lin, &d_stage, DF_KVW, DF_D, &mut seed, 0.02),
                q_proj: make_q4_linear(ctx, stream, lin, &d_stage, DF_D, DF_D, &mut seed, 0.02),
                k_proj: make_q4_linear(ctx, stream, lin, &d_stage, DF_KVW, DF_D, &mut seed, 0.02),
                v_proj: make_q4_linear(ctx, stream, lin, &d_stage, DF_KVW, DF_D, &mut seed, 0.02),
                o_proj: make_q4_linear(ctx, stream, lin, &d_stage, DF_D, DF_D, &mut seed, 0.02),
                gate_up_proj: make_q4_linear(ctx, stream, lin, &d_stage, 2 * DF_FF, DF_D, &mut seed, 0.015),
                down_proj: make_q4_linear(ctx, stream, lin, &d_stage, DF_D, DF_FF, &mut seed, 0.015),
            });
        }
        drop(d_stage);

        let mut pred_book = vec![0u16; DF_VOCAB * DF_RANK];
        let mut succ_book = vec![0u16; DF_VOCAB * DF_RANK];
        let active_pred = make_bf16_vec(256 * DF_RANK, &mut seed, 0.08, 0.0);
        let active_succ = make_bf16_vec(256 * DF_RANK, &mut seed, 0.08, 0.0);
        pred_book[..active_pred.len()].copy_from_slice(&active_pred);
        succ_book[..active_succ.len()].copy_from_slice(&active_succ);

        let ring_bytes = num_layers * DF_WIN * DF_KVW * 2;
        let ring_k = ctx.alloc_device(ring_bytes).unwrap();
        let ring_v = ctx.alloc_device(ring_bytes).unwrap();
        let n_draft = DF_BLOCK - 1;

        let mut dr = DFlash2Drafter {
            kernels,
            fc,
            hnorm,
            norm,
            hproj,
            layers,
            pred_book,
            succ_book,
            ring_k,
            ring_v,
            from_pos: 0,
            max_ingest,
            c1: ctx.alloc_device(max_ingest * DF_D * 2).unwrap(),
            ctx: ctx.alloc_device(max_ingest * DF_D * 2).unwrap(),
            ck: ctx.alloc_device(max_ingest * DF_KVW * 2).unwrap(),
            cv: ctx.alloc_device(max_ingest * DF_KVW * 2).unwrap(),
            h_emb: ctx.alloc_pinned(DF_BLOCK * DF_D * 2).unwrap(),
            x: ctx.alloc_device(DF_BLOCK * DF_D * 2).unwrap(),
            y: ctx.alloc_device(DF_BLOCK * DF_D * 2).unwrap(),
            y2: ctx.alloc_device(DF_BLOCK * DF_D * 2).unwrap(),
            dyn_w: ctx.alloc_device(DF_BLOCK * DF_KVW * 2).unwrap(),
            q: ctx.alloc_device(DF_BLOCK * DF_D * 2).unwrap(),
            kb: ctx.alloc_device(DF_BLOCK * DF_KVW * 2).unwrap(),
            vb: ctx.alloc_device(DF_BLOCK * DF_KVW * 2).unwrap(),
            att: ctx.alloc_device(DF_BLOCK * DF_D * 2).unwrap(),
            a_buf: ctx.alloc_device(DF_BLOCK * DF_D * 2).unwrap(),
            mlp_gu: ctx.alloc_device(DF_BLOCK * 2 * DF_FF * 2).unwrap(),
            mlp_act: ctx.alloc_device(DF_BLOCK * DF_FF * 2).unwrap(),
            hn: ctx.alloc_device(DF_BLOCK * DF_D * 2).unwrap(),
            g_dev: ctx.alloc_device(n_draft * DF_RANK * 4).unwrap(),
            logits: ctx.alloc_device(n_draft * DF_VOCAB * 4).unwrap(),
            pm: ctx.alloc_device(DF_BLOCK * 32 * 16 * 4).unwrap(),
            pl: ctx.alloc_device(DF_BLOCK * 32 * 16 * 4).unwrap(),
            pacc: ctx.alloc_device(DF_BLOCK * 32 * 16 * 128 * 4).unwrap(),
            pv: ctx.alloc_device(n_draft * 64 * DF_TOPK * 4).unwrap(),
            pi: ctx.alloc_device(n_draft * 64 * DF_TOPK * 4).unwrap(),
            d_top_ids: ctx.alloc_device(n_draft * DF_TOPK * 4).unwrap(),
            d_top_vals: ctx.alloc_device(n_draft * DF_TOPK * 4).unwrap(),
            h_top_ids: ctx.alloc_pinned(n_draft * DF_TOPK * 4).unwrap(),
            h_top_vals: ctx.alloc_pinned(n_draft * DF_TOPK * 4).unwrap(),
            h_g: ctx.alloc_pinned(n_draft * DF_RANK * 4).unwrap(),
            graphs_enabled,
            h_ingest_ctrl: ctx.alloc_pinned(16).unwrap(),
            d_ingest_ctrl: ctx.alloc_device(16).unwrap(),
            ingest_ctrl_ev: ctx.event().unwrap(),
            ingest_ctrl_fence: StagingFence::Idle,
            ingest_graphs: HashMap::new(),
            h_propose_ctrl: ctx.alloc_pinned(16).unwrap(),
            d_propose_ctrl: ctx.alloc_device(16).unwrap(),
            propose_ctrl_ev: ctx.event().unwrap(),
            propose_ctrl_fence: StagingFence::Idle,
            propose_layers_graph: None,
            vram_bytes: 0,
            load_secs: 0.0,
            content_digest: 0,
            pack_mode: 4,
        };
        dr.reset(stream).unwrap();
        stream.synchronize().unwrap();
        dr
    }

    #[test]
    fn gpu_dflash2_production_ingest_propose_tree_graph_matches_eager() {
        let ctx = CudaContext::new(0).expect("CUDA device 0 required");
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).unwrap();
        let glm = GlmOpsKernels::load(&ctx).unwrap();

        let mut eager = build_synthetic_drafter(&ctx, &stream, &lin, false, 16);
        let mut graph = build_synthetic_drafter(&ctx, &stream, &lin, true, 16);

        // Synthetic tap batches: 12 rows (> DF_BLOCK, exercising prefill-size graph capture) and 5 rows
        let mut seed = 0x9988_7766_5544_u64;
        let taps_12 = upload_u16(&ctx, &stream, &make_bf16_vec(12 * 5 * DF_D, &mut seed, 0.25, 0.0));
        let taps_5 = upload_u16(&ctx, &stream, &make_bf16_vec(5 * 5 * DF_D, &mut seed, 0.25, 0.0));
        stream.synchronize().unwrap();

        // 1. Consecutive ingests WITHOUT manual sync between them (capture + cache hit on both n=12 and n=5)
        for dr in [&mut eager, &mut graph] {
            dr.ingest(&stream, &lin, &glm, taps_12.ptr(), 0, 12).unwrap();
            dr.ingest(&stream, &lin, &glm, taps_5.ptr(), 12, 5).unwrap();
            dr.ingest(&stream, &lin, &glm, taps_12.ptr(), 17, 12).unwrap();
            dr.ingest(&stream, &lin, &glm, taps_5.ptr(), 29, 5).unwrap();
        }
        assert_eq!(graph.ingest_graphs.len(), 2, "expected cached ingest graphs for n=12 and n=5");

        let (rk_e, rv_e, _) = eager.snapshot_rings(&stream).unwrap();
        let (rk_g, rv_g, _) = graph.snapshot_rings(&stream).unwrap();
        assert_eq!(rk_e, rk_g, "DFlash2 production ingest ring_k mismatch");
        assert_eq!(rv_e, rv_g, "DFlash2 production ingest ring_v mismatch");
        assert!(rk_g.iter().any(|&b| b != 0), "ring_k unexpectedly all zero");

        // Synthetic host embeddings covering anchors 0..8 and DF_MASK_TOKEN
        let row_bytes = DF_D * 2;
        let mut embed_host = vec![0u8; (DF_MASK_TOKEN as usize + 1) * row_bytes];
        for tok in [0usize, 1, 2, 3, DF_MASK_TOKEN as usize] {
            let row = make_bf16_vec(DF_D, &mut seed, 0.4, 0.0);
            let src = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const u8, row_bytes) };
            embed_host[tok * row_bytes..(tok + 1) * row_bytes].copy_from_slice(src);
        }

        // Three distinct active-256-column lm_heads: head1, head2 (proving FnOnce fresh callback works on cache hit!),
        // and head_tie (symmetric +-v rows guaranteeing a genuine high-EV 2-way tie -> non-empty branch_b!)
        let head1_w = upload_u16(&ctx, &stream, &make_bf16_vec(256 * DF_D, &mut seed, 0.08, 0.0));
        let head2_w = upload_u16(&ctx, &stream, &make_bf16_vec(256 * DF_D, &mut seed, 0.08, 0.0));
        let mut head_tie_h = make_bf16_vec(256 * DF_D, &mut seed, 0.005, 0.0);
        let dir_v = make_bf16_vec(DF_D, &mut seed, 0.5, 0.0);
        for j in 0..DF_D {
            let f = f32::from_bits((dir_v[j] as u32) << 16);
            head_tie_h[5 * DF_D + j] = f32_to_bf16(f);
            head_tie_h[7 * DF_D + j] = f32_to_bf16(f);
            head_tie_h[6 * DF_D + j] = f32_to_bf16(-f);
            head_tie_h[8 * DF_D + j] = f32_to_bf16(-f);
        }
        let head_tie_w = upload_u16(&ctx, &stream, &head_tie_h);
        stream.synchronize().unwrap();

        let neg_big_bits = (-1.0e9f32).to_bits();
        let make_head = |w_ptr: CuDevicePtr, tag: String| {
            let lin_ref = &lin;
            move |s: &Stream, hn: CuDevicePtr, logits: CuDevicePtr, n_draft: usize| -> m3tis_cuda::Result<()> {
                // Consume owned `tag` to prove `FnOnce` contract is preserved
                let _consumed = tag;
                s.memset_d32_async(logits, neg_big_bits, n_draft * DF_VOCAB)?;
                lin_ref.linear_bf16(s, hn, DF_D, w_ptr, logits, DF_VOCAB, n_draft, 256, DF_D, true)
            }
        };

        // 2a. First propose (captures single propose_layers_graph)
        let (d1_e, p1_e) = eager
            .propose(&stream, &lin, &glm, &embed_host, make_head(head1_w.ptr(), "e1".into()), 1, 34, 5, 0.0)
            .unwrap();
        let (d1_g, p1_g) = graph
            .propose(&stream, &lin, &glm, &embed_host, make_head(head1_w.ptr(), "g1".into()), 1, 34, 5, 0.0)
            .unwrap();
        assert!(graph.propose_layers_graph.is_some());
        assert_eq!(d1_e, d1_g, "propose call 1 drafts mismatch");
        assert_eq!(p1_e, p1_g, "propose call 1 probs mismatch");

        // 2b. Same-size replay with DIFFERENT anchor and advancing pos (cache hit!)
        let (d2_e, p2_e) = eager
            .propose(&stream, &lin, &glm, &embed_host, make_head(head1_w.ptr(), "e2".into()), 2, 37, 5, 0.0)
            .unwrap();
        let (d2_g, p2_g) = graph
            .propose(&stream, &lin, &glm, &embed_host, make_head(head1_w.ptr(), "g2".into()), 2, 37, 5, 0.0)
            .unwrap();
        assert_eq!(d2_e, d2_g, "propose replay (new anchor/pos) drafts mismatch");
        assert_eq!(p2_e, p2_g, "propose replay (new anchor/pos) probs mismatch");
        assert_ne!(d1_g, d2_g, "new anchor/pos produced identical drafts (stale capture?)");

        // 2c. Same-size replay with DIFFERENT FnOnce lm_head callback (proves per-call head is never stale!)
        let (d3_e, p3_e) = eager
            .propose(&stream, &lin, &glm, &embed_host, make_head(head2_w.ptr(), "e3".into()), 2, 37, 5, 0.0)
            .unwrap();
        let (d3_g, p3_g) = graph
            .propose(&stream, &lin, &glm, &embed_host, make_head(head2_w.ptr(), "g3".into()), 2, 37, 5, 0.0)
            .unwrap();
        assert_eq!(d3_e, d3_g, "propose replay (swapped head) drafts mismatch");
        assert_eq!(p3_e, p3_g, "propose replay (swapped head) probs mismatch");
        assert_ne!(d2_g, d3_g, "swapped lm_head produced identical drafts (head captured statically?)");

        // 2d. Replay with changed from_pos and different n_draft (still reuses the single propose_layers_graph!)
        eager.from_pos = 10;
        graph.from_pos = 10;
        let (d4_e, p4_e) = eager
            .propose(&stream, &lin, &glm, &embed_host, make_head(head1_w.ptr(), "e4".into()), 3, 41, 7, 0.0)
            .unwrap();
        let (d4_g, p4_g) = graph
            .propose(&stream, &lin, &glm, &embed_host, make_head(head1_w.ptr(), "g4".into()), 3, 41, 7, 0.0)
            .unwrap();
        assert_eq!(d4_e, d4_g, "propose replay (from_pos=10, n_draft=7) drafts mismatch");
        assert_eq!(p4_e, p4_g, "propose replay (from_pos=10, n_draft=7) probs mismatch");

        // 3. Production propose_tree replay (verifies non-empty branch_b matches eager bit-for-bit)
        let t_e = eager
            .propose_tree(&stream, &lin, &glm, &embed_host, make_head(head_tie_w.ptr(), "te".into()), 1, 42, 5, 0.0, 12)
            .unwrap();
        let t_g = graph
            .propose_tree(&stream, &lin, &glm, &embed_host, make_head(head_tie_w.ptr(), "tg".into()), 1, 42, 5, 0.0, 12)
            .unwrap();
        assert!(!t_g.branch_b.is_empty(), "expected synthetic tie head to emit non-empty branch_b");
        assert_eq!(t_e.primary, t_g.primary, "propose_tree primary mismatch");
        assert_eq!(t_e.row_cum_probs, t_g.row_cum_probs, "propose_tree row_cum_probs mismatch");
        assert_eq!(t_e.fork_pos, t_g.fork_pos, "propose_tree fork_pos mismatch");
        assert_eq!(t_e.branch_b, t_g.branch_b, "propose_tree branch_b mismatch");
    }
}
