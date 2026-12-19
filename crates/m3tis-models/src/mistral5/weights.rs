//! Dense weight loader and `M3TISWGT` cache integration for Mistral 5 (`NemoChonk`).
//!
//! Supports both `NemoChonk-Nano-95B` and `NemoChonk-Flash-422B` from a single schema:
//! - `DenseMode::Bf16` (loads unquantized BF16 trunk weights directly, matching the BF16+MXFP4
//!   reference preset; ignores optional Blackwell `qscale_weight` MXFP8 metadata, KL ~0.011 vs simulated MXFP8)
//! - `DenseMode::Q4` (4.5-bit affine `gs=64` via `LinearKernels::pack_bf16_to_q4`, ~3.55x VRAM reduction)
//! - Small precision-sensitive matrices (`gate`, `indexer.*`, `w_decay`/`w_beta`, DSA `wk`/`wv`) stay BF16.

use super::config::{BlockSpec, FfnKind, Mistral5Config, Mistral5MtpConfig, MixerKind};
use super::weight_cache;
use crate::engine::LoadOptions;
use crate::weight_cache::{is_cache_data_error, weight_cache_data_err};
use m3tis_cuda::linear::{LinearKernels, Q4Weight};
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, Stream};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Default BF16 biased exponent threshold for pruning dead Clamped-ReLU² neurons in Mistral 5
/// dense and shared FFNs (`112` -> `< 2^(112-127) = 2^-15`, squared output `~1e-10`).
pub const DEFAULT_PRUNE_DENSE_EXP: u8 = 112;

/// Select the BF16 biased-exponent threshold (`0` disables pruning, `1..=254` prunes rows whose
/// max element magnitude is strictly below `2^(exp - 127)`).
pub fn select_prune_dense_exp() -> u8 {
    match std::env::var("M3TIS_MISTRAL5_PRUNE_DENSE_EXP") {
        Ok(raw) => match raw.trim().parse::<u8>() {
            Ok(0) => 0,
            Ok(v) if v <= 254 => v,
            _ => {
                eprintln!(
                    "[mistral5] ignoring invalid M3TIS_MISTRAL5_PRUNE_DENSE_EXP='{raw}' (expected 0..=254); using {DEFAULT_PRUNE_DENSE_EXP}"
                );
                DEFAULT_PRUNE_DENSE_EXP
            }
        },
        Err(_) => DEFAULT_PRUNE_DENSE_EXP,
    }
}

/// Dense projection precision in VRAM. Stored in both weight-cache and prefix-cache fingerprints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DenseMode {
    Bf16 = 0,
    Q4 = 1,
}

impl DenseMode {
    pub fn select(opts: &LoadOptions) -> Self {
        match std::env::var("M3TIS_MISTRAL5_DENSE_MODE").as_deref() {
            Ok("bf16") | Ok("BF16") => return Self::Bf16,
            Ok("q4") | Ok("Q4") => return Self::Q4,
            _ => {}
        }
        if !opts.pack_dense_q4 {
            Self::Bf16
        } else {
            Self::Q4
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q4 => "q4",
        }
    }
}

pub enum DenseWeight {
    Bf16 { buf: DeviceBuf, n: usize, k: usize },
    Q4(Q4Weight),
}

impl DenseWeight {
    #[inline]
    pub fn n(&self) -> usize {
        match self {
            Self::Bf16 { n, .. } => *n,
            Self::Q4(w) => w.n,
        }
    }

    #[inline]
    pub fn k(&self) -> usize {
        match self {
            Self::Bf16 { k, .. } => *k,
            Self::Q4(w) => w.k,
        }
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Bf16 { buf, .. } => buf.len(),
            Self::Q4(w) => w.vram_bytes(),
        }
    }

    pub fn project(
        &self,
        stream: &Stream,
        linear: &LinearKernels,
        x: CuDevicePtr,
        x_stride: usize,
        out: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> Result<()> {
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
            )?,
            Self::Q4(w) => {
                linear.linear_q4(stream, x, x_stride, w, out, out_stride, rows, out_f32)?
            }
        }
        Ok(())
    }
}

pub enum HeadWeight {
    Bf16 { buf: DeviceBuf, vocab: usize, dim: usize },
    Q4(Q4Weight),
}

impl HeadWeight {
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Bf16 { buf, .. } => buf.len(),
            Self::Q4(w) => w.vram_bytes(),
        }
    }

    pub fn project(
        &self,
        stream: &Stream,
        linear: &LinearKernels,
        x: CuDevicePtr,
        out_f32: CuDevicePtr,
        rows: usize,
        dim: usize,
        vocab: usize,
    ) -> Result<()> {
        match self {
            Self::Bf16 { buf, .. } => {
                linear.linear_bf16(stream, x, dim, buf.ptr(), out_f32, vocab, rows, vocab, dim, true)?
            }
            Self::Q4(w) => linear.linear_q4(stream, x, dim, w, out_f32, vocab, rows, true)?,
        }
        Ok(())
    }
}

/// Host-RAM BF16 token embedding table (0 MiB VRAM).
pub struct HostEmbedTable {
    pub data: Vec<u16>,
    pub vocab: usize,
    pub dim: usize,
}

impl HostEmbedTable {
    pub fn load(st: &SafetensorsIndex, vocab: usize, dim: usize) -> Result<Self> {
        let name = if st.tensors.contains_key("tok_embeddings.weight") {
            "tok_embeddings.weight"
        } else if st.tensors.contains_key("mm_embeddings.tok_embeddings.weight") {
            "mm_embeddings.tok_embeddings.weight"
        } else {
            return Err("missing tok_embeddings.weight in Mistral 5 checkpoint".into());
        };
        let loc = st.get(name)?;
        if loc.shape != [vocab, dim] {
            return Err(format!(
                "invalid {name} shape {:?}, expected [{vocab}, {dim}]",
                loc.shape
            )
            .into());
        }
        let elems = vocab * dim;
        let data = match loc.dtype.as_str() {
            "BF16" => {
                let mut v = vec![0u16; elems];
                if cfg!(target_endian = "little") {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, elems * 2)
                    };
                    st.read_into(name, dst)?;
                } else {
                    let raw = st.read_vec(name)?;
                    for (dst, b) in v.iter_mut().zip(raw.chunks_exact(2)) {
                        *dst = u16::from_le_bytes([b[0], b[1]]);
                    }
                }
                v
            }
            "F32" => {
                let raw = st.read_vec(name)?;
                raw.chunks_exact(4)
                    .map(|b| f32_to_bf16(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                    .collect()
            }
            other => return Err(format!("unsupported dtype '{other}' for {name}").into()),
        };
        Ok(Self { data, vocab, dim })
    }

    pub fn gather_into(&self, tokens: &[i32], out: &mut Vec<u16>) -> Result<()> {
        out.clear();
        out.reserve(tokens.len() * self.dim);
        for &tok in tokens {
            let tid = usize::try_from(tok)
                .ok()
                .filter(|&id| id < self.vocab)
                .ok_or_else(|| format!("Mistral 5 token id {tok} out of range 0..{}", self.vocab))?;
            let off = tid * self.dim;
            out.extend_from_slice(&self.data[off..off + self.dim]);
        }
        Ok(())
    }
}

pub struct WideConnWeights {
    pub read_logit: DeviceBuf,      // [3] f32
    pub write_logit: DeviceBuf,     // [3] f32
    pub retention_logit: DeviceBuf, // [3] f32
}

pub struct GdpWeights {
    /// Stacked `[q_dim + k_dim + v_dim, dim]` (BF16 or Q4).
    pub wqkv: DenseWeight,
    /// Stacked `[q_dim + k_dim + v_dim, 4]` BF16 depthwise conv1d kernel.
    pub conv_w: DeviceBuf,
    /// `[n_v_heads * 64, dim]` (BF16 or Q4).
    pub wo_gate: DenseWeight,
    /// `[dim, n_v_heads * 64]` (BF16 or Q4).
    pub wo: DenseWeight,
    /// Stacked `[n_v_heads + n_v_heads * num_householder, dim]` BF16 (small, always BF16 -> f32 out).
    pub w_decay_beta: DeviceBuf,
    pub decay_beta_rows: usize,
    /// `[n_v_heads]` f32.
    pub a_log: DeviceBuf,
    /// `[n_v_heads]` f32.
    pub dt_bias: DeviceBuf,
    /// `[n_v_heads * 64]` BF16.
    pub o_norm: DeviceBuf,
}

pub struct DsaWeights {
    pub wq: DenseWeight,          // [n_heads * 256, dim]
    pub wk: DeviceBuf,            // [256, dim] BF16
    pub wv: DeviceBuf,            // [256, dim] BF16
    pub wo: DenseWeight,          // [dim, n_heads * 256]
    pub idx_q_norm_w: DeviceBuf,  // [dim] BF16
    pub idx_q_norm_b: DeviceBuf,  // [dim] BF16
    pub idx_wq_b: DeviceBuf,      // [dsa_n_heads * 128, dim] BF16
    pub idx_wk: DeviceBuf,        // [128, dim] BF16
    pub idx_weights_proj: DeviceBuf, // [dsa_n_heads, dim] BF16
    pub idx_k_norm_w: DeviceBuf,  // [128] BF16
    pub idx_k_norm_b: DeviceBuf,  // [128] BF16
}

pub enum MixerWeights {
    Gdp(Box<GdpWeights>),
    Dsa(Box<DsaWeights>),
}

pub struct DenseFfnWeights {
    pub w1: DenseWeight, // [hidden_dim, dim]
    pub w2: DenseWeight, // [dim, hidden_dim]
}

pub struct MoeWeights {
    pub shortcut_reader_logit: Option<DeviceBuf>, // [3] f32 (trunk only)
    pub shortcut_pre_norm: Option<DeviceBuf>,     // [dim] BF16 (trunk + Nano MTP; None on Flash MTP)
    pub gate: DeviceBuf,                          // [num_experts, dim] BF16
    pub router_biases: DeviceBuf,                 // [num_experts] f32
    pub down_proj: DenseWeight,                   // [expert_latent, dim]
    pub routed_norm: DeviceBuf,                   // [expert_latent] BF16
    pub up_proj: DenseWeight,                     // [dim, expert_latent]
    pub shared_w1: DenseWeight,                   // [expert_hidden * num_shared, dim]
    pub shared_w2: DenseWeight,                   // [dim, expert_hidden * num_shared]
    pub pack_layer: usize,
}

pub enum BlockFfnWeights {
    None,
    Dense {
        norm: DeviceBuf,
        conn: WideConnWeights,
        ffn: DenseFfnWeights,
    },
    Moe {
        norm: DeviceBuf,
        conn: WideConnWeights,
        moe: Box<MoeWeights>,
    },
}

pub struct BlockWeights {
    pub spec: BlockSpec,
    pub attn_norm: DeviceBuf,
    pub attn_conn: WideConnWeights,
    pub mixer: MixerWeights,
    pub ffn: BlockFfnWeights,
}

pub struct MtpLayerWeights {
    pub attn_norm: DeviceBuf,
    pub ffn_norm: DeviceBuf,
    pub dsa: DsaWeights,
    pub moe: Option<Box<MoeWeights>>,
    pub dense_ffn: Option<DenseFfnWeights>,
}

pub struct MtpWeights {
    pub norm_e: DeviceBuf,
    pub norm_h: DeviceBuf,
    pub mtp_linear: DenseWeight, // [dim, 2 * dim]
    pub layers: Vec<MtpLayerWeights>,
    pub final_norm: DeviceBuf,
    pub vram_bytes: usize,
}

pub struct Mistral5Weights {
    pub embed: HostEmbedTable,
    pub blocks: Vec<BlockWeights>,
    pub readout_logit: DeviceBuf, // [3] f32
    pub final_norm: DeviceBuf,    // [dim] BF16
    pub head: HeadWeight,
    pub mtp: Option<MtpWeights>,
    pub dense_mode: DenseMode,
    pub head_q4: bool,
    pub prune_dense_exp: u8,
    pub source_content_digest: u64,
    pub dense_vram_bytes: usize,
    pub mtp_vram_bytes: usize,
}

impl Mistral5Weights {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        linear: &LinearKernels,
        dir: &Path,
        params_raw: &[u8],
        cfg: &Mistral5Config,
        opts: &LoadOptions,
        load_mtp: bool,
        prune_dense_exp: u8,
    ) -> Result<Self> {
        let mut checkpoint = SafetensorsIndex::open_dir(dir)?;
        let track_content = opts.weight_cache_dir.is_some()
            || (opts.prefix_cache_slots != 0 && opts.prefix_cache_dir.is_some());
        if track_content {
            checkpoint.enable_content_digest();
        }
        let dense_mode = DenseMode::select(opts);
        let head_q4 = opts.pack_head_q4
            && std::env::var("M3TIS_MISTRAL5_BF16_HEAD").as_deref() != Ok("1")
            && cfg.dim % 64 == 0;
        let embed = HostEmbedTable::load(&checkpoint, cfg.vocab_size, cfg.dim)?;

        let store = match weight_cache::open(
            opts.weight_cache_dir.as_deref(),
            opts.weight_cache_max_gib,
            params_raw,
            &checkpoint,
            dense_mode,
            head_q4,
            load_mtp,
            prune_dense_exp,
        ) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[weight-cache] Mistral 5 cache unavailable: {err}");
                None
            }
        };

        let mut reader = match store
            .as_ref()
            .map(|s| s.open_reader(ctx))
            .transpose()
        {
            Ok(r) => r.flatten(),
            Err(err) => {
                eprintln!("[weight-cache] {err}");
                None
            }
        };

        let t0 = Instant::now();
        let mut cached = None;
        if let Some(reader) = &mut reader {
            let identity = reader.file_identity();
            let loaded_res = {
                let mut loader = SchemaLoader {
                    ctx,
                    stream,
                    linear,
                    st: &checkpoint,
                    source: weight_cache::Source::Cache(reader),
                    dense_mode,
                    prune_dense_exp,
                    resident_bytes: 0,
                    pruned_dense_removed: 0,
                    pruned_dense_total: 0,
                };
                loader
                    .load_all(cfg, head_q4, load_mtp)
                    .map(|res| (res, loader.pruned_dense_removed, loader.pruned_dense_total))
            };
            match loaded_res.and_then(|(res, removed, total)| {
                reader.finish_verify(stream)?;
                Ok((res, removed, total))
            }) {
                Ok((loaded, removed, total)) => {
                    eprintln!(
                        "[weight-cache] Mistral 5 hit in {:.2}s",
                        t0.elapsed().as_secs_f64()
                    );
                    if removed > 0 {
                        let pct = 100.0 * removed as f64 / total.max(1) as f64;
                        eprintln!(
                            "[mistral5] pruned dense/shared FFN dead neurons (exp<{prune_dense_exp}): -{removed}/{total} rows ({pct:.1}%)"
                        );
                    }
                    cached = Some((loaded, reader.header().source_content_digest));
                }
                Err(err) if is_cache_data_error(err.as_ref()) => {
                    if let Some(s) = &store {
                        s.invalidate_if_same(identity.0, identity.1);
                    }
                    eprintln!("[weight-cache] Mistral 5 rebuilding: {err}");
                }
                Err(err) => return Err(err),
            }
        }
        drop(reader);

        let ((blocks, readout_logit, final_norm, head, mtp, dense_vram_bytes, mtp_vram_bytes), digest) =
            match cached {
                Some(hit) => hit,
                None => {
                    let writer = store.as_ref().and_then(|s| match s.begin_writer(ctx) {
                        Ok(w) => Some(w),
                        Err(err) => {
                            eprintln!("[weight-cache] Mistral 5 could not open writer: {err}");
                            None
                        }
                    });
                    let mut loader = SchemaLoader {
                        ctx,
                        stream,
                        linear,
                        st: &checkpoint,
                        source: weight_cache::Source::Checkpoint(writer),
                        dense_mode,
                        prune_dense_exp,
                        resident_bytes: 0,
                        pruned_dense_removed: 0,
                        pruned_dense_total: 0,
                    };
                    let loaded = loader.load_all(cfg, head_q4, load_mtp)?;
                    if loader.pruned_dense_removed > 0 {
                        let pct = 100.0 * loader.pruned_dense_removed as f64
                            / loader.pruned_dense_total.max(1) as f64;
                        eprintln!(
                            "[mistral5] pruned dense/shared FFN dead neurons (exp<{prune_dense_exp}): -{}/{} rows ({pct:.1}%)",
                            loader.pruned_dense_removed, loader.pruned_dense_total
                        );
                    }
                    let digest = checkpoint.content_digest();
                    if let weight_cache::Source::Checkpoint(Some(writer)) = loader.source {
                        let flags = u32::from(head_q4) | ((dense_mode as u32) << 1);
                        match writer.finish(digest, 0, flags) {
                            Ok((true, n)) => eprintln!(
                                "[weight-cache] Mistral 5 wrote {n} bytes in {:.2}s",
                                t0.elapsed().as_secs_f64()
                            ),
                            Ok((false, _)) => {}
                            Err(err) => eprintln!("[weight-cache] Mistral 5 publish failed: {err}"),
                        }
                    }
                    (loaded, digest)
                }
            };

        Ok(Self {
            embed,
            blocks,
            readout_logit,
            final_norm,
            head,
            mtp,
            dense_mode,
            head_q4,
            prune_dense_exp,
            source_content_digest: digest,
            dense_vram_bytes,
            mtp_vram_bytes,
        })
    }
}

type LoadedTuple = (
    Vec<BlockWeights>,
    DeviceBuf,
    DeviceBuf,
    HeadWeight,
    Option<MtpWeights>,
    usize,
    usize,
);

struct SchemaLoader<'a, 'source, 'store> {
    ctx: &'a Arc<CudaContext>,
    stream: &'a Stream,
    linear: &'a LinearKernels,
    st: &'a SafetensorsIndex,
    source: weight_cache::Source<'source, 'store>,
    dense_mode: DenseMode,
    prune_dense_exp: u8,
    resident_bytes: usize,
    pruned_dense_removed: usize,
    pruned_dense_total: usize,
}

fn put_bytes(ctx: &Arc<CudaContext>, stream: &Stream, bytes: &[u8]) -> Result<DeviceBuf> {
    let buf = ctx.alloc_device(bytes.len())?;
    unsafe {
        stream.htod_async(buf.ptr(), bytes.as_ptr(), bytes.len())?;
    }
    stream.synchronize()?;
    Ok(buf)
}

fn put_f32(ctx: &Arc<CudaContext>, stream: &Stream, vals: &[f32]) -> Result<DeviceBuf> {
    let bytes = unsafe {
        std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals))
    };
    put_bytes(ctx, stream, bytes)
}

impl SchemaLoader<'_, '_, '_> {
    fn raw(
        &mut self,
        key: &str,
        bytes: usize,
        load: impl FnOnce() -> Result<DeviceBuf>,
    ) -> Result<DeviceBuf> {
        let buf = self.source.raw(self.ctx, self.stream, key, bytes, load)?;
        self.resident_bytes += buf.len();
        Ok(buf)
    }

    fn bf16(&mut self, name: &str, expected_shape: &[usize]) -> Result<DeviceBuf> {
        let (ctx, stream, st) = (self.ctx, self.stream, self.st);
        let elems: usize = expected_shape.iter().product();
        self.raw(name, elems * 2, || {
            let raw = read_bf16_bytes(st, name, expected_shape)?;
            put_bytes(ctx, stream, &raw)
        })
    }

    fn f32(&mut self, name: &str, expected_shape: &[usize]) -> Result<DeviceBuf> {
        let (ctx, stream, st) = (self.ctx, self.stream, self.st);
        let elems: usize = expected_shape.iter().product();
        self.raw(name, elems * 4, || {
            let vals = read_f32_values(st, name, expected_shape)?;
            put_f32(ctx, stream, &vals)
        })
    }

    fn dense(&mut self, name: &str, n: usize, k: usize) -> Result<DenseWeight> {
        let use_q4 = self.dense_mode == DenseMode::Q4 && k % 64 == 0;
        let st = self.st;
        if use_q4 {
            let key = format!("{name}.q4");
            let ctx = self.ctx;
            let stream = self.stream;
            let linear = self.linear;
            let w = self.source.q4(ctx, stream, &key, (n, k), || {
                let raw = read_bf16_bytes(st, name, &[n, k])?;
                let tmp = ctx.alloc_device(raw.len())?;
                unsafe {
                    stream.htod_async(tmp.ptr(), raw.as_ptr(), raw.len())?;
                }
                let packed = linear.pack_bf16_to_q4(ctx, stream, tmp.ptr(), n, k)?;
                stream.synchronize()?;
                Ok(packed)
            })?;
            self.resident_bytes += w.vram_bytes();
            Ok(DenseWeight::Q4(w))
        } else {
            let buf = self.bf16(name, &[n, k])?;
            Ok(DenseWeight::Bf16 { buf, n, k })
        }
    }

    fn dense_from_bf16(
        &mut self,
        name: &str,
        n: usize,
        k: usize,
        raw: &[u8],
    ) -> Result<DenseWeight> {
        debug_assert_eq!(raw.len(), n * k * 2);
        let use_q4 = self.dense_mode == DenseMode::Q4 && k % 64 == 0;
        if use_q4 {
            let key = format!("{name}.q4");
            let ctx = self.ctx;
            let stream = self.stream;
            let linear = self.linear;
            let w = self.source.q4(ctx, stream, &key, (n, k), || {
                let tmp = ctx.alloc_device(raw.len())?;
                unsafe {
                    stream.htod_async(tmp.ptr(), raw.as_ptr(), raw.len())?;
                }
                let packed = linear.pack_bf16_to_q4(ctx, stream, tmp.ptr(), n, k)?;
                stream.synchronize()?;
                Ok(packed)
            })?;
            self.resident_bytes += w.vram_bytes();
            Ok(DenseWeight::Q4(w))
        } else {
            let (ctx, stream) = (self.ctx, self.stream);
            let buf = self.raw(name, raw.len(), || put_bytes(ctx, stream, raw))?;
            Ok(DenseWeight::Bf16 { buf, n, k })
        }
    }

    /// Load a Clamped-ReLU² `(w1 [full_h, d], w2 [d, full_h])` dense or shared-expert FFN pair,
    /// optionally pruning dead rows of `w1` whose max magnitude exponent `< prune_dense_exp`,
    /// aligned up to a multiple of `64` for Q4 `gs=64` compatibility and cached in `M3TISWGT`.
    fn load_pruned_ffn_pair(
        &mut self,
        w1_key: &str,
        w2_key: &str,
        full_h: usize,
        d: usize,
    ) -> Result<(DenseWeight, DenseWeight)> {
        if self.prune_dense_exp == 0 || full_h <= 64 || full_h % 64 != 0 {
            let w1 = self.dense(w1_key, full_h, d)?;
            let w2 = self.dense(w2_key, d, full_h)?;
            return Ok((w1, w2));
        }
        let meta_key = format!("{w1_key}.kept_h");
        if let Some(cached_h) = self.source.read_host_u32(&meta_key)? {
            let kept_h = cached_h as usize;
            if kept_h < 64 || kept_h > full_h || kept_h % 64 != 0 {
                return Err(weight_cache_data_err(format!(
                    "M3TISWGT '{meta_key}' invalid kept_h={kept_h} (full_h={full_h})"
                )));
            }
            let w1 = self.dense(w1_key, kept_h, d)?;
            let w2 = self.dense(w2_key, d, kept_h)?;
            self.pruned_dense_removed += full_h - kept_h;
            self.pruned_dense_total += full_h;
            return Ok((w1, w2));
        }

        let w1_raw = read_bf16_bytes(self.st, w1_key, &[full_h, d])?;
        let w2_raw = read_bf16_bytes(self.st, w2_key, &[d, full_h])?;
        let keep = select_live_bf16_rows(&w1_raw, full_h, d, self.prune_dense_exp);
        let kept_h = keep.len();
        self.source.write_host_u32(&meta_key, kept_h as u32);
        self.pruned_dense_removed += full_h - kept_h;
        self.pruned_dense_total += full_h;
        if kept_h == full_h {
            let w1 = self.dense_from_bf16(w1_key, full_h, d, &w1_raw)?;
            let w2 = self.dense_from_bf16(w2_key, d, full_h, &w2_raw)?;
            Ok((w1, w2))
        } else {
            let w1_pruned = gather_bf16_rows(&w1_raw, d, &keep);
            let w2_pruned = gather_bf16_cols(&w2_raw, d, full_h, &keep);
            let w1 = self.dense_from_bf16(w1_key, kept_h, d, &w1_pruned)?;
            let w2 = self.dense_from_bf16(w2_key, d, kept_h, &w2_pruned)?;
            Ok((w1, w2))
        }
    }

    fn dense_stacked(
        &mut self,
        key: &str,
        parts: &[(&str, usize)],
        k: usize,
    ) -> Result<DenseWeight> {
        let total_n: usize = parts.iter().map(|(_, n)| *n).sum();
        let use_q4 = self.dense_mode == DenseMode::Q4 && k % 64 == 0;
        let st = self.st;
        let load_concat = || -> Result<Vec<u8>> {
            let mut out = Vec::with_capacity(total_n * k * 2);
            for &(name, n) in parts {
                out.extend_from_slice(&read_bf16_bytes(st, name, &[n, k])?);
            }
            Ok(out)
        };
        if use_q4 {
            let ckey = format!("{key}.q4");
            let ctx = self.ctx;
            let stream = self.stream;
            let linear = self.linear;
            let w = self.source.q4(ctx, stream, &ckey, (total_n, k), || {
                let raw = load_concat()?;
                let tmp = ctx.alloc_device(raw.len())?;
                unsafe {
                    stream.htod_async(tmp.ptr(), raw.as_ptr(), raw.len())?;
                }
                let packed = linear.pack_bf16_to_q4(ctx, stream, tmp.ptr(), total_n, k)?;
                stream.synchronize()?;
                Ok(packed)
            })?;
            self.resident_bytes += w.vram_bytes();
            Ok(DenseWeight::Q4(w))
        } else {
            let (ctx, stream) = (self.ctx, self.stream);
            let buf = self.raw(key, total_n * k * 2, || {
                let raw = load_concat()?;
                put_bytes(ctx, stream, &raw)
            })?;
            Ok(DenseWeight::Bf16 {
                buf,
                n: total_n,
                k,
            })
        }
    }

    fn bf16_stacked(&mut self, key: &str, parts: &[(&str, &[usize])]) -> Result<DeviceBuf> {
        let total_elems: usize = parts.iter().map(|(_, sh)| sh.iter().product::<usize>()).sum();
        let (ctx, stream, st) = (self.ctx, self.stream, self.st);
        self.raw(key, total_elems * 2, || {
            let mut out = Vec::with_capacity(total_elems * 2);
            for &(name, sh) in parts {
                out.extend_from_slice(&read_bf16_bytes(st, name, sh)?);
            }
            put_bytes(ctx, stream, &out)
        })
    }

    fn wide_conn(&mut self, prefix: &str, num_streams: usize) -> Result<WideConnWeights> {
        Ok(WideConnWeights {
            read_logit: self.f32(&format!("{prefix}.reader.read_logit"), &[num_streams])?,
            write_logit: self.f32(&format!("{prefix}.writer.write_logit"), &[num_streams])?,
            retention_logit: self.f32(
                &format!("{prefix}.writer.discount.retention_logit"),
                &[num_streams],
            )?,
        })
    }

    fn load_gdp(&mut self, prefix: &str, cfg: &Mistral5Config) -> Result<GdpWeights> {
        let d = cfg.dim;
        let q_dim = cfg.gdp_q_dim();
        let k_dim = cfg.gdp_k_dim();
        let v_dim = cfg.gdp_v_dim();
        let out_dim = cfg.gdp_out_dim();
        let nh = cfg.gdp_n_v_heads;
        let hh = cfg.gdp_num_householder;
        let kw = cfg.gdp_conv_kernel_size;

        let wq = format!("{prefix}.attention.wq.weight");
        let wk = format!("{prefix}.attention.wk.weight");
        let wv = format!("{prefix}.attention.wv.weight");
        let wqkv = self.dense_stacked(
            &format!("{prefix}.attention.wqkv"),
            &[(&wq, q_dim), (&wk, k_dim), (&wv, v_dim)],
            d,
        )?;

        let qc = format!("{prefix}.attention.q_conv1d.weight");
        let kc = format!("{prefix}.attention.k_conv1d.weight");
        let vc = format!("{prefix}.attention.v_conv1d.weight");
        let conv_w = self.bf16_stacked(
            &format!("{prefix}.attention.conv_w"),
            &[(&qc, &[q_dim, kw]), (&kc, &[k_dim, kw]), (&vc, &[v_dim, kw])],
        )?;

        let wo_gate = self.dense(&format!("{prefix}.attention.wo_gate.weight"), out_dim, d)?;
        let wo = self.dense(&format!("{prefix}.attention.wo.weight"), d, out_dim)?;

        let wd = format!("{prefix}.attention.w_decay.weight");
        let wb = format!("{prefix}.attention.w_beta.weight");
        let decay_beta_rows = nh + nh * hh;
        let w_decay_beta = self.bf16_stacked(
            &format!("{prefix}.attention.w_decay_beta"),
            &[(&wd, &[nh, d]), (&wb, &[nh * hh, d])],
        )?;

        let a_log = self.f32(&format!("{prefix}.attention.decay.A_log"), &[nh])?;
        let dt_bias = self.f32(&format!("{prefix}.attention.decay.dt_bias"), &[nh])?;
        let o_norm = self.bf16(&format!("{prefix}.attention.o_norm.weight"), &[out_dim])?;

        Ok(GdpWeights {
            wqkv,
            conv_w,
            wo_gate,
            wo,
            w_decay_beta,
            decay_beta_rows,
            a_log,
            dt_bias,
            o_norm,
        })
    }

    fn load_dsa(
        &mut self,
        prefix: &str,
        dim: usize,
        n_heads: usize,
        dsa_n_heads: usize,
        dsa_head_dim: usize,
    ) -> Result<DsaWeights> {
        Ok(DsaWeights {
            wq: self.dense(&format!("{prefix}.attention.wq.weight"), n_heads * 256, dim)?,
            wk: self.bf16(&format!("{prefix}.attention.wk.weight"), &[256, dim])?,
            wv: self.bf16(&format!("{prefix}.attention.wv.weight"), &[256, dim])?,
            wo: self.dense(&format!("{prefix}.attention.wo.weight"), dim, n_heads * 256)?,
            idx_q_norm_w: self.bf16(
                &format!("{prefix}.attention.indexer.q_input_norm.weight"),
                &[dim],
            )?,
            idx_q_norm_b: self.bf16(
                &format!("{prefix}.attention.indexer.q_input_norm.bias"),
                &[dim],
            )?,
            idx_wq_b: self.bf16(
                &format!("{prefix}.attention.indexer.wq_b.weight"),
                &[dsa_n_heads * dsa_head_dim, dim],
            )?,
            idx_wk: self.bf16(
                &format!("{prefix}.attention.indexer.wk.weight"),
                &[dsa_head_dim, dim],
            )?,
            idx_weights_proj: self.bf16(
                &format!("{prefix}.attention.indexer.weights_proj.weight"),
                &[dsa_n_heads, dim],
            )?,
            idx_k_norm_w: self.bf16(
                &format!("{prefix}.attention.indexer.k_norm.weight"),
                &[dsa_head_dim],
            )?,
            idx_k_norm_b: self.bf16(
                &format!("{prefix}.attention.indexer.k_norm.bias"),
                &[dsa_head_dim],
            )?,
        })
    }

    fn load_moe(
        &mut self,
        prefix: &str,
        cfg: &Mistral5Config,
        pack_layer: usize,
        wide_shortcut: bool,
        has_shortcut_norm: bool,
    ) -> Result<MoeWeights> {
        let d = cfg.dim;
        let lat = cfg.expert_latent_dim;
        let shared_h = cfg.expert_hidden_dim * cfg.num_shared_experts;
        let shortcut_reader_logit = if wide_shortcut {
            Some(self.f32(
                &format!("{prefix}.shortcut_moe_reader.read_logit"),
                &[cfg.num_residuals],
            )?)
        } else {
            None
        };
        let shortcut_pre_norm = if has_shortcut_norm {
            Some(self.bf16(&format!("{prefix}.shortcut_moe_pre_norm.weight"), &[d])?)
        } else {
            None
        };
        let (shared_w1, shared_w2) = self.load_pruned_ffn_pair(
            &format!("{prefix}.shared_experts.w1.weight"),
            &format!("{prefix}.shared_experts.w2.weight"),
            shared_h,
            d,
        )?;
        Ok(MoeWeights {
            shortcut_reader_logit,
            shortcut_pre_norm,
            gate: self.bf16(&format!("{prefix}.gate.weight"), &[cfg.num_experts, d])?,
            router_biases: self.f32(&format!("{prefix}.router_biases"), &[cfg.num_experts])?,
            down_proj: self.dense(&format!("{prefix}.routed_expert_down_proj.weight"), lat, d)?,
            routed_norm: self.bf16(&format!("{prefix}.routed_expert_norm.weight"), &[lat])?,
            up_proj: self.dense(&format!("{prefix}.routed_expert_up_proj.weight"), d, lat)?,
            shared_w1,
            shared_w2,
            pack_layer,
        })
    }

    fn load_all(
        &mut self,
        cfg: &Mistral5Config,
        head_q4: bool,
        load_mtp: bool,
    ) -> Result<LoadedTuple> {
        let d = cfg.dim;
        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for &spec in &cfg.blocks {
            let mp = format!("layers.{}", spec.mixer_slot);
            let attn_norm = self.bf16(&format!("{mp}.attention_norm.weight"), &[d])?;
            let attn_conn = self.wide_conn(&format!("{mp}.attention_connection"), cfg.num_residuals)?;
            let mixer = match spec.mixer {
                MixerKind::Gdp { .. } => MixerWeights::Gdp(Box::new(self.load_gdp(&mp, cfg)?)),
                MixerKind::Dsa { .. } => MixerWeights::Dsa(Box::new(self.load_dsa(
                    &mp,
                    d,
                    cfg.n_heads,
                    cfg.dsa_n_heads,
                    cfg.dsa_head_dim,
                )?)),
            };
            let ffn = match spec.ffn {
                FfnKind::None => BlockFfnWeights::None,
                FfnKind::Dense { ffn_slot } => {
                    let fp = format!("layers.{ffn_slot}");
                    let norm = self.bf16(&format!("{fp}.ffn_norm.weight"), &[d])?;
                    let conn = self.wide_conn(&format!("{fp}.ffn_connection"), cfg.num_residuals)?;
                    let w1_key = if self.st.tensors.contains_key(&format!("{fp}.ffn.ffn.w1.weight"))
                    {
                        format!("{fp}.ffn.ffn.w1.weight")
                    } else {
                        format!("{fp}.feed_forward.w1.weight")
                    };
                    let w2_key = if self.st.tensors.contains_key(&format!("{fp}.ffn.ffn.w2.weight"))
                    {
                        format!("{fp}.ffn.ffn.w2.weight")
                    } else {
                        format!("{fp}.feed_forward.w2.weight")
                    };
                    let (w1, w2) = self.load_pruned_ffn_pair(&w1_key, &w2_key, cfg.hidden_dim, d)?;
                    BlockFfnWeights::Dense {
                        norm,
                        conn,
                        ffn: DenseFfnWeights { w1, w2 },
                    }
                }
                FfnKind::Moe {
                    ffn_slot,
                    pack_layer,
                } => {
                    // Shortcut MoE weights live under `layers.{mixer_slot}.*` in consolidated Mistral 5 checkpoints,
                    // with fallback to `layers.{ffn_slot}.*` if ever split.
                    let moe_prefix = if self.st.tensors.contains_key(&format!("{mp}.gate.weight")) {
                        mp.clone()
                    } else {
                        format!("layers.{ffn_slot}")
                    };
                    let norm = self.bf16(&format!("{moe_prefix}.ffn_norm.weight"), &[d])?;
                    let conn =
                        self.wide_conn(&format!("{moe_prefix}.ffn_connection"), cfg.num_residuals)?;
                    let moe = self.load_moe(&moe_prefix, cfg, pack_layer, true, true)?;
                    BlockFfnWeights::Moe {
                        norm,
                        conn,
                        moe: Box::new(moe),
                    }
                }
            };
            blocks.push(BlockWeights {
                spec,
                attn_norm,
                attn_conn,
                mixer,
                ffn,
            });
        }

        let readout_logit = self.f32("wide_residual_readout.read_logit", &[cfg.num_residuals])?;
        let final_norm = self.bf16("norm.weight", &[d])?;
        let head = if head_q4 {
            let st = self.st;
            let ctx = self.ctx;
            let stream = self.stream;
            let linear = self.linear;
            let w = self.source.q4(
                ctx,
                stream,
                "output.weight.q4",
                (cfg.vocab_size, d),
                || {
                    let raw = read_bf16_bytes(st, "output.weight", &[cfg.vocab_size, d])?;
                    let qdata = ctx.alloc_device(cfg.vocab_size * (d / 8) * 4)?;
                    let scales = ctx.alloc_device(cfg.vocab_size * (d / 64) * 4)?;
                    let chunk_rows = 16_384.min(cfg.vocab_size);
                    let tmp = ctx.alloc_device(chunk_rows * d * 2)?;
                    let mut row = 0usize;
                    while row < cfg.vocab_size {
                        let n = chunk_rows.min(cfg.vocab_size - row);
                        let src_off = row * d * 2;
                        unsafe {
                            stream.htod_async(tmp.ptr(), raw[src_off..].as_ptr(), n * d * 2)?;
                        }
                        linear.pack_bf16_to_q4_into(
                            stream,
                            tmp.ptr(),
                            qdata.at(row * (d / 8) * 4),
                            scales.at(row * (d / 64) * 4),
                            n,
                            d,
                        )?;
                        row += n;
                    }
                    stream.synchronize()?;
                    Ok(Q4Weight {
                        qdata,
                        scales,
                        n: cfg.vocab_size,
                        k: d,
                    })
                },
            )?;
            self.resident_bytes += w.vram_bytes();
            HeadWeight::Q4(w)
        } else {
            let buf = self.bf16("output.weight", &[cfg.vocab_size, d])?;
            HeadWeight::Bf16 {
                buf,
                vocab: cfg.vocab_size,
                dim: d,
            }
        };

        let dense_vram_bytes = self.resident_bytes;
        let mtp = if load_mtp {
            if let Some(mc) = &cfg.mtp {
                Some(self.load_mtp(cfg, mc)?)
            } else {
                None
            }
        } else {
            None
        };
        let mtp_vram_bytes = self.resident_bytes.saturating_sub(dense_vram_bytes);

        Ok((
            blocks,
            readout_logit,
            final_norm,
            head,
            mtp,
            dense_vram_bytes,
            mtp_vram_bytes,
        ))
    }

    fn load_mtp(&mut self, cfg: &Mistral5Config, mc: &Mistral5MtpConfig) -> Result<MtpWeights> {
        let before = self.resident_bytes;
        let d = cfg.dim;
        let norm_e = self.bf16("mtp_norm_e.weight", &[d])?;
        let norm_h = self.bf16("mtp_norm_h.weight", &[d])?;
        let mtp_linear = self.dense("mtp_linear.weight", d, 2 * d)?;
        let mut layers = Vec::with_capacity(mc.n_layers);
        for i in 0..mc.n_layers {
            let p = format!("mtp_layers.{i}");
            let attn_norm = self.bf16(&format!("{p}.attention_norm.weight"), &[d])?;
            let ffn_norm = self.bf16(&format!("{p}.ffn_norm.weight"), &[d])?;
            let dsa = self.load_dsa(&p, d, cfg.n_heads, mc.dsa_n_heads, mc.dsa_head_dim)?;
            let (moe, dense_ffn) = if mc.is_moe {
                let m = self.load_moe(
                    &p,
                    cfg,
                    cfg.num_moe_layers + i,
                    false,
                    mc.shortcut_moe,
                )?;
                (Some(Box::new(m)), None)
            } else {
                let w1_key = if self.st.tensors.contains_key(&format!("{p}.ffn.ffn.w1.weight")) {
                    format!("{p}.ffn.ffn.w1.weight")
                } else {
                    format!("{p}.feed_forward.w1.weight")
                };
                let w2_key = if self.st.tensors.contains_key(&format!("{p}.ffn.ffn.w2.weight")) {
                    format!("{p}.ffn.ffn.w2.weight")
                } else {
                    format!("{p}.feed_forward.w2.weight")
                };
                let (w1, w2) = self.load_pruned_ffn_pair(&w1_key, &w2_key, cfg.hidden_dim, d)?;
                (None, Some(DenseFfnWeights { w1, w2 }))
            };
            layers.push(MtpLayerWeights {
                attn_norm,
                ffn_norm,
                dsa,
                moe,
                dense_ffn,
            });
        }
        let final_norm = self.bf16("mtp_norm.weight", &[d])?;
        let vram_bytes = self.resident_bytes.saturating_sub(before);
        Ok(MtpWeights {
            norm_e,
            norm_h,
            mtp_linear,
            layers,
            final_norm,
            vram_bytes,
        })
    }
}

#[inline]
pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

/// Select live BF16 rows of `w1` (`[full_h, d]`) whose max element magnitude has biased exponent
/// `>= prune_exp` (`(u16 & 0x7FFF) >= ((prune_exp as u16) << 7)`), padded up to a multiple of `64`
/// (`64..=full_h`) with the highest-magnitude dead rows, returned in ascending row order.
pub(crate) fn select_live_bf16_rows(
    w1_raw: &[u8],
    full_h: usize,
    d: usize,
    prune_exp: u8,
) -> Vec<usize> {
    debug_assert_eq!(w1_raw.len(), full_h * d * 2);
    let thresh_bits = u16::from(prune_exp) << 7;
    let row_bytes = d * 2;
    let mut keep = Vec::with_capacity(full_h);
    let mut dead: Vec<(u16, usize)> = Vec::new();
    for r in 0..full_h {
        let row = &w1_raw[r * row_bytes..(r + 1) * row_bytes];
        let mut max_mag = 0u16;
        for pair in row.chunks_exact(2) {
            let mag = u16::from_le_bytes([pair[0], pair[1]]) & 0x7FFF;
            if mag > max_mag {
                max_mag = mag;
            }
        }
        if max_mag >= thresh_bits {
            keep.push(r);
        } else {
            dead.push((max_mag, r));
        }
    }
    let target_h = keep.len().next_multiple_of(64).clamp(64, full_h);
    if target_h >= full_h {
        return (0..full_h).collect();
    }
    let pad = target_h - keep.len();
    if pad > 0 {
        dead.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        keep.extend(dead.iter().take(pad).map(|&(_, r)| r));
        keep.sort_unstable();
    }
    keep
}

fn gather_bf16_rows(w1_raw: &[u8], d: usize, keep: &[usize]) -> Vec<u8> {
    let row_bytes = d * 2;
    let mut out = Vec::with_capacity(keep.len() * row_bytes);
    for &r in keep {
        out.extend_from_slice(&w1_raw[r * row_bytes..(r + 1) * row_bytes]);
    }
    out
}

fn gather_bf16_cols(w2_raw: &[u8], d: usize, full_h: usize, keep: &[usize]) -> Vec<u8> {
    let kept_h = keep.len();
    let mut out = vec![0u8; d * kept_h * 2];
    for o in 0..d {
        let src_row = &w2_raw[o * full_h * 2..(o + 1) * full_h * 2];
        let dst_row = &mut out[o * kept_h * 2..(o + 1) * kept_h * 2];
        for (dst_c, &src_c) in keep.iter().enumerate() {
            dst_row[dst_c * 2] = src_row[src_c * 2];
            dst_row[dst_c * 2 + 1] = src_row[src_c * 2 + 1];
        }
    }
    out
}

fn read_bf16_bytes(st: &SafetensorsIndex, name: &str, expected: &[usize]) -> Result<Vec<u8>> {
    let loc = st
        .get(name)
        .map_err(|e| format!("missing Mistral 5 tensor {name}: {e}"))?;
    if loc.shape != expected {
        return Err(format!(
            "Mistral 5 tensor {name} shape {:?} != expected {expected:?}",
            loc.shape
        )
        .into());
    }
    match loc.dtype.as_str() {
        "BF16" => Ok(st.read_vec(name)?),
        "F32" => {
            let raw = st.read_vec(name)?;
            let mut out = Vec::with_capacity(raw.len() / 2);
            for b in raw.chunks_exact(4) {
                let bf = f32_to_bf16(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(format!("unsupported dtype '{other}' for Mistral 5 BF16 tensor {name}").into()),
    }
}

fn read_f32_values(st: &SafetensorsIndex, name: &str, expected: &[usize]) -> Result<Vec<f32>> {
    let loc = st
        .get(name)
        .map_err(|e| format!("missing Mistral 5 tensor {name}: {e}"))?;
    if loc.shape != expected {
        return Err(format!(
            "Mistral 5 tensor {name} shape {:?} != expected {expected:?}",
            loc.shape
        )
        .into());
    }
    match loc.dtype.as_str() {
        "F32" => {
            let raw = st.read_vec(name)?;
            Ok(raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        }
        "BF16" => {
            let raw = st.read_vec(name)?;
            Ok(raw
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect())
        }
        other => Err(format!("unsupported dtype '{other}' for Mistral 5 F32 tensor {name}").into()),
    }
}
