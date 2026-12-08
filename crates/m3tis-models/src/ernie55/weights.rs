use super::{Result, config::*, upload, weight_cache};
use crate::engine::LoadOptions;
use crate::prefix_disk::StreamingHasher;
use crate::qwen35_moe::EmbedTable;
use crate::weight_cache::is_cache_data_error;
use m3tis_cuda::ernie55_ops::{Bf16, Bytes, Ernie55Ops, F32};
use m3tis_cuda::linear::{LinearKernels, Q4Weight};
use m3tis_cuda::{CudaContext, DeviceBuf, Stream};
use m3tis_format::safetensors::SafetensorsIndex;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub(crate) struct Ernie55Weights {
    pub(crate) embed: EmbedTable,
    pub(crate) dense: DenseWeights,
    pub(super) dspark: Option<DsparkWeights>,
    pub(super) source_content_digest: u64,
    pub(super) has_flashindexer: bool,
    pub(super) dense_mode: DenseMode,
}

/// Format of the checkpoint's FP8 projections in VRAM. Cache fingerprints store these values.
#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum DenseMode {
    Q4 = 0,
    Bf16 = 1,
    /// The checkpoint's own E4M3 bytes and scales.
    Fp8 = 2,
}

impl DenseMode {
    pub(super) fn select(opts: &LoadOptions) -> Self {
        let on = |name| std::env::var(name).as_deref() == Ok("1");
        if !opts.pack_dense_q4 || on("M3TIS_ERNIE55_BF16_DENSE") {
            Self::Bf16
        } else if on("M3TIS_ERNIE55_Q4_DENSE") {
            Self::Q4
        } else {
            Self::Fp8
        }
    }
}

pub(crate) enum DenseWeight {
    Q4(Q4Weight),
    Bf16 {
        buf: DeviceBuf,
        n: usize,
        k: usize,
    },
    Fp8 {
        w: DeviceBuf,
        scale: DeviceBuf,
        n: usize,
        k: usize,
    },
}

impl DenseWeight {
    pub(crate) fn n(&self) -> usize {
        match self {
            Self::Q4(w) => w.n,
            Self::Bf16 { n, .. } | Self::Fp8 { n, .. } => *n,
        }
    }

    pub(crate) fn k(&self) -> usize {
        match self {
            Self::Q4(w) => w.k,
            Self::Bf16 { k, .. } | Self::Fp8 { k, .. } => *k,
        }
    }
}

pub(crate) struct DenseWeights {
    pub(crate) layers: Vec<Layer>,
    pub(crate) head_mix: Mix,
    pub(crate) head: Head,
    pub(crate) ranges: DeviceBuf,
    pub(crate) ts: DeviceBuf,
}

pub(crate) enum Head {
    Bf16(DeviceBuf),
    Q4(Q4Weight),
}

impl Head {
    pub(super) fn project(
        &self,
        stream: &Stream,
        linear: &LinearKernels,
        x: m3tis_cuda::CuDevicePtr,
        out: m3tis_cuda::CuDevicePtr,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        match self {
            Self::Bf16(w) => {
                linear.linear_bf16(stream, x, k, w.ptr(), out, VOCAB, rows, VOCAB, k, true)?
            }
            Self::Q4(w) => linear.linear_q4(stream, x, k, w, out, VOCAB, rows, true)?,
        }
        Ok(())
    }
}

pub(crate) struct Mix {
    pub(crate) projection: DeviceBuf,
    pub(crate) scale: DeviceBuf,
    pub(crate) bias: DeviceBuf,
    pub(crate) norm: DeviceBuf,
}

pub(crate) struct Layer {
    pub(crate) attn_mix: Mix,
    pub(crate) ffn_mix: Mix,
    pub(crate) attn: Attention,
    pub(crate) ffn: FeedForward,
}

pub(crate) struct AttnCommon {
    pub(crate) qa: DenseWeight,
    pub(crate) qan: DeviceBuf,
    pub(crate) kva: DenseWeight,
    pub(crate) kvan: DeviceBuf,
    pub(crate) qb: DenseWeight,
    pub(crate) vha: DeviceBuf,
    pub(crate) gate: DenseWeight,
    pub(crate) out: DenseWeight,
    pub(crate) sink: DeviceBuf,
}

pub(crate) enum Attention {
    Hca(Box<Hca>),
    Mla(Box<Mla>),
}

pub(super) struct GroupedAttention {
    pub(super) common: AttnCommon,
    pub(super) grouped: Vec<DenseWeight>,
}

pub(super) struct DsparkLayer {
    pub(super) attn_mix: Mix,
    pub(super) ffn_mix: Mix,
    pub(super) attn: GroupedAttention,
    pub(super) moe: Moe,
}

pub(super) struct DsparkWeights {
    pub(super) cfg: DsparkConfig,
    pub(super) feature: DenseWeight,
    pub(super) feature_norm: DeviceBuf,
    pub(super) layers: Vec<DsparkLayer>,
    pub(super) head_mix: Mix,
    pub(super) markov_w1: Vec<u16>,
    pub(super) markov_w2: Head,
    pub(super) confidence: Vec<f32>,
    pub(super) vram_bytes: usize,
}

pub(crate) struct Hca {
    pub(super) attn: GroupedAttention,
    pub(crate) comp_kv: DeviceBuf,
    pub(crate) comp_gate: DeviceBuf,
    pub(crate) comp_ape: DeviceBuf,
    pub(crate) comp_norm: DeviceBuf,
}

pub(crate) struct Mla {
    pub(crate) common: AttnCommon,
    pub(crate) uk: DeviceBuf,
    pub(crate) uv: DeviceBuf,
    pub(crate) idx_q: DenseWeight,
    pub(crate) idx_k: DeviceBuf,
    pub(crate) idx_w: DeviceBuf,
    pub(crate) idx_kn: DeviceBuf,
    pub(crate) idx_kb: DeviceBuf,
    pub(crate) flash: Option<FlashIndexer>,
}

pub(crate) struct FlashIndexer {
    pub(crate) gate: DeviceBuf,
    pub(crate) bias: DeviceBuf,
}

pub(crate) struct Mlp {
    pub(crate) gate: DenseWeight,
    pub(crate) up: DenseWeight,
    pub(crate) down: DenseWeight,
}

pub(crate) struct Moe {
    pub(crate) router: DeviceBuf,
    pub(crate) bias: DeviceBuf,
    pub(crate) scale: DeviceBuf,
    pub(crate) fc1: DenseWeight,
    pub(crate) fc2: DenseWeight,
    pub(crate) norm: DeviceBuf,
    pub(crate) shared: Mlp,
}

pub(crate) enum FeedForward {
    Dense(Mlp),
    Moe(Box<Moe>),
}

pub(super) struct WeightLoader<'a> {
    pub(super) ctx: &'a Arc<CudaContext>,
    pub(super) stream: &'a Stream,
    pub(super) ops: &'a Ernie55Ops,
    pub(super) linear: &'a LinearKernels,
}

impl WeightLoader<'_> {
    pub(super) fn load(
        &self,
        dir: &Path,
        raw_config: &[u8],
        cfg: &Ernie55Config,
        opts: &LoadOptions,
        draft_pack: bool,
    ) -> Result<Ernie55Weights> {
        let mut checkpoint = SafetensorsIndex::open_dir(dir)?;
        let dspark = draft_pack
            && !opts.disable_drafter
            && std::env::var("M3TIS_ERNIE55_NO_DSPARK").as_deref() != Ok("1")
            && checkpoint
                .get("model.mtp.feature_projection.weight")
                .is_ok();
        let mut flash =
            match SafetensorsIndex::open_file(&dir.join("flashindexer/flashindexer.safetensors")) {
                Ok(st) => Some(st),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
                Err(err) => return Err(err.into()),
            };
        let dense_mode = DenseMode::select(opts);
        let bf16_head =
            !opts.pack_head_q4 || std::env::var("M3TIS_ERNIE55_BF16_HEAD").as_deref() == Ok("1");
        let track_content = opts.weight_cache_dir.is_some()
            || (opts.prefix_cache_slots != 0 && opts.prefix_cache_dir.is_some());
        if track_content {
            checkpoint.enable_content_digest();
            if let Some(flash) = &mut flash {
                flash.enable_content_digest();
            }
        }
        let embed = EmbedTable::load(&checkpoint, "model.", VOCAB, D)?;
        let store = match weight_cache::open(
            opts.weight_cache_dir.as_deref(),
            opts.weight_cache_max_gib,
            raw_config,
            &checkpoint,
            flash.as_ref(),
            dense_mode,
            bf16_head,
            dspark,
        ) {
            Ok(store) => store,
            Err(err) => {
                eprintln!("[weight-cache] ERNIE-5.5 cache unavailable: {err}");
                None
            }
        };
        let mut reader = match store
            .as_ref()
            .map(|store| store.open_reader(self.ctx))
            .transpose()
        {
            Ok(reader) => reader.flatten(),
            Err(err) => {
                eprintln!("[weight-cache] {err}");
                None
            }
        };
        let t0 = Instant::now();
        let mut cached = None;
        if let Some(reader) = &mut reader {
            let identity = reader.file_identity();
            let mut schema = Schema {
                gpu: self,
                checkpoint: &checkpoint,
                flash: flash.as_ref(),
                source: weight_cache::Source::Cache(reader),
                dense_mode,
                resident_bytes: 0,
            };
            match schema
                .load(cfg, raw_config, bf16_head, dspark)
                .and_then(|weights| {
                    reader.finish_verify(self.stream)?;
                    Ok(weights)
                }) {
                Ok(dense) => {
                    eprintln!(
                        "[weight-cache] ERNIE-5.5 hit in {:.2}s",
                        t0.elapsed().as_secs_f64()
                    );
                    cached = Some((dense, reader.header().source_content_digest));
                }
                Err(err) if is_cache_data_error(err.as_ref()) => {
                    if let Some(store) = &store {
                        store.invalidate_if_same(identity.0, identity.1);
                    }
                    eprintln!("[weight-cache] ERNIE-5.5 rebuilding: {err}");
                }
                Err(err) => return Err(err),
            }
        }
        drop(reader);
        let ((dense, dspark), source_content_digest) = match cached {
            Some(dense) => dense,
            None => {
                let writer = store
                    .as_ref()
                    .and_then(|store| match store.begin_writer(self.ctx) {
                        Ok(writer) => Some(writer),
                        Err(err) => {
                            eprintln!("[weight-cache] ERNIE-5.5 could not open writer: {err}");
                            None
                        }
                    });
                let mut schema = Schema {
                    gpu: self,
                    checkpoint: &checkpoint,
                    flash: flash.as_ref(),
                    source: weight_cache::Source::Checkpoint(writer),
                    dense_mode,
                    resident_bytes: 0,
                };
                let weights = schema.load(cfg, raw_config, bf16_head, dspark)?;
                let mut source = StreamingHasher::new();
                source.update(&checkpoint.content_digest().to_le_bytes());
                if let Some(flash) = &flash {
                    source.update(&flash.content_digest().to_le_bytes());
                }
                let digest = source.finish();
                if let weight_cache::Source::Checkpoint(Some(writer)) = schema.source {
                    let flags = u32::from(bf16_head) | ((dense_mode as u32) << 1);
                    match writer.finish(digest, 0, flags) {
                        Ok((true, n)) => eprintln!(
                            "[weight-cache] ERNIE-5.5 wrote {n} bytes in {:.2}s",
                            t0.elapsed().as_secs_f64()
                        ),
                        Ok((false, _)) => {}
                        Err(err) => eprintln!("[weight-cache] ERNIE-5.5 could not publish: {err}"),
                    }
                }
                (weights, digest)
            }
        };
        Ok(Ernie55Weights {
            embed,
            dense,
            dspark,
            source_content_digest,
            has_flashindexer: flash.is_some(),
            dense_mode,
        })
    }

    fn put<T>(&self, values: &[T]) -> Result<DeviceBuf> {
        let buf = self.ctx.alloc_device(std::mem::size_of_val(values))?;
        upload(self.stream, &buf, values)?;
        Ok(buf)
    }

    fn bf16(&self, st: &SafetensorsIndex, name: &str, dims: &[usize]) -> Result<DeviceBuf> {
        Ok(self.put(&read(st, name, dims, "BF16", 2)?)?)
    }

    fn fp8(
        &self,
        st: &SafetensorsIndex,
        name: &str,
        scale_name: &str,
        (rows, cols): (usize, usize),
    ) -> Result<DeviceBuf> {
        let bf = self.ctx.alloc_device(rows * cols * 2)?;
        let raw = self.put(&read(st, name, &[rows, cols], "F8_E4M3", 1)?)?;
        let scales = self.put(&f32_values(
            st,
            scale_name,
            &[rows.div_ceil(128), cols.div_ceil(128)],
        )?)?;
        self.ops.dequant_fp8_block128_to_bf16(
            self.stream,
            Bytes::new(&raw)?,
            F32::new(&scales)?,
            Bf16::new(&bf)?,
            rows as u32,
            cols as u32,
            128,
            128,
        )?;
        self.stream.synchronize()?;
        Ok(bf)
    }

    fn pack(&self, w: &DeviceBuf, start: usize, n: usize, k: usize) -> Result<Q4Weight> {
        let packed =
            self.linear
                .pack_bf16_to_q4(self.ctx, self.stream, w.at(start * k * 2), n, k)?;
        self.stream.synchronize()?;
        Ok(packed)
    }
}

fn read(
    st: &SafetensorsIndex,
    name: &str,
    shape: &[usize],
    dtype: &str,
    size: usize,
) -> Result<Vec<u8>> {
    let loc = st.get(name)?;
    if loc.shape != shape
        || loc.dtype != dtype
        || loc.nbytes != shape.iter().product::<usize>() * size
    {
        return Err(format!(
            "invalid ERNIE-5.5 tensor {name}: expected {dtype} {shape:?}, found {} {:?}",
            loc.dtype, loc.shape
        )
        .into());
    }
    Ok(st.read_vec(name)?)
}

fn f32_values(st: &SafetensorsIndex, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let loc = st.get(name)?;
    if loc.dtype == "BF16" {
        Ok(read(st, name, shape, "BF16", 2)?
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect())
    } else {
        Ok(read(st, name, shape, "F32", 4)?
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
}

fn transpose<T: Copy>(v: &[T], rows: usize, cols: usize) -> Vec<T> {
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| v[r * cols + c]))
        .collect()
}

struct Schema<'a, 'source, 'store> {
    gpu: &'a WeightLoader<'a>,
    checkpoint: &'a SafetensorsIndex,
    flash: Option<&'a SafetensorsIndex>,
    source: weight_cache::Source<'source, 'store>,
    dense_mode: DenseMode,
    resident_bytes: usize,
}

impl Schema<'_, '_, '_> {
    fn raw(
        &mut self,
        key: &str,
        bytes: usize,
        load: impl FnOnce() -> Result<DeviceBuf>,
    ) -> Result<DeviceBuf> {
        let buf = self
            .source
            .raw(self.gpu.ctx, self.gpu.stream, key, bytes, load)?;
        self.resident_bytes += buf.len();
        Ok(buf)
    }

    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<DeviceBuf> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        self.raw(name, shape.iter().product::<usize>() * 2, || {
            gpu.bf16(st, name, shape)
        })
    }

    fn fp32(&mut self, name: &str, shape: &[usize]) -> Result<DeviceBuf> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        self.raw(name, shape.iter().product::<usize>() * 4, || {
            gpu.put(&f32_values(st, name, shape)?)
        })
    }

    fn q4(
        &mut self,
        key: &str,
        n: usize,
        k: usize,
        load: impl FnOnce() -> Result<Q4Weight>,
    ) -> Result<Q4Weight> {
        let weight = self
            .source
            .q4(self.gpu.ctx, self.gpu.stream, key, (n, k), load)?;
        self.resident_bytes += weight.vram_bytes();
        Ok(weight)
    }

    fn fp8(
        &mut self,
        key: &str,
        (n, k): (usize, usize),
        load_w: impl FnOnce() -> Result<DeviceBuf>,
        load_scale: impl FnOnce() -> Result<DeviceBuf>,
    ) -> Result<DenseWeight> {
        let scales = n.div_ceil(128) * k.div_ceil(128);
        Ok(DenseWeight::Fp8 {
            w: self.raw(&format!("{key}.fp8"), n * k, load_w)?,
            scale: self.raw(&format!("{key}.scale"), scales * 4, load_scale)?,
            n,
            k,
        })
    }

    fn linear(&mut self, name: &str, n: usize, k: usize) -> Result<DenseWeight> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        let weight = format!("{name}.weight");
        let scale = format!("{name}.weight_scale_inv");
        let bf16 = || gpu.fp8(st, &weight, &scale, (n, k));
        Ok(match self.dense_mode {
            DenseMode::Fp8 => self.fp8(
                name,
                (n, k),
                || gpu.put(&read(st, &weight, &[n, k], "F8_E4M3", 1)?),
                || {
                    gpu.put(&f32_values(
                        st,
                        &scale,
                        &[n.div_ceil(128), k.div_ceil(128)],
                    )?)
                },
            )?,
            DenseMode::Bf16 => DenseWeight::Bf16 {
                buf: self.raw(name, n * k * 2, bf16)?,
                n,
                k,
            },
            DenseMode::Q4 => DenseWeight::Q4(self.q4(name, n, k, || gpu.pack(&bf16()?, 0, n, k))?),
        })
    }

    fn mix(&mut self, name: &str, norm: &str) -> Result<Mix> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        let projection = format!("{name}.mapping_proj.weight");
        Ok(Mix {
            projection: self.raw(&projection, HC_STREAMS * D * HC_MIXES * 4, || {
                gpu.put(&transpose(
                    &f32_values(st, &projection, &[HC_STREAMS * D, HC_MIXES])?,
                    HC_STREAMS * D,
                    HC_MIXES,
                ))
            })?,
            scale: self.raw(&format!("{name}.alphas"), 3 * 4, || {
                let values = ["alpha_pre", "alpha_post", "alpha_res"]
                    .map(|suffix| f32_values(st, &format!("{name}.{suffix}"), &[1]).map(|v| v[0]));
                let [pre, post, res] = values;
                gpu.put(&[pre?, post?, res?])
            })?,
            bias: self.fp32(&format!("{name}.bias"), &[HC_MIXES])?,
            norm: self.bf16(norm, &[D])?,
        })
    }

    fn attention_common(&mut self, name: &str, is_hca: bool) -> Result<AttnCommon> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        let (qa, qan, kva, kvan, qb, kv_dim, q_dim, out_dim, sink) = if is_hca {
            (
                "linear_q_down_proj",
                "q_layernorm",
                "linear_kv_proj",
                "kv_layernorm",
                "linear_q_up_proj",
                KV_RANK,
                HEADS * KV_RANK,
                O_GROUPS * O_RANK,
                "attn_sink",
            )
        } else {
            (
                "q_a_proj",
                "q_a_layernorm",
                "kv_a_proj_with_mqa",
                "kv_a_layernorm",
                "q_b_proj",
                MLA_STRIDE,
                HEADS * (MLA_NOPE + ROPE),
                HEADS * MLA_V,
                "softmax_offset",
            )
        };
        let core = format!("{name}.core_attention");
        Ok(AttnCommon {
            qa: self.linear(&format!("{name}.{qa}"), Q_RANK, D)?,
            qan: self.bf16(&format!("{name}.{qan}.weight"), &[Q_RANK])?,
            kva: self.linear(&format!("{name}.{kva}"), kv_dim, D)?,
            kvan: self.bf16(&format!("{name}.{kvan}.weight"), &[KV_RANK])?,
            qb: self.linear(&format!("{name}.{qb}"), q_dim, Q_RANK)?,
            vha: self.raw(&format!("{name}.vha"), HEADS * HEADS * 4, || {
                const RANK: usize = 16;
                let u = f32_values(st, &format!("{name}.vha_postmix_U"), &[HEADS, RANK])?;
                let v = f32_values(st, &format!("{name}.vha_postmix_V"), &[HEADS, RANK])?;
                let mut m = Vec::with_capacity(HEADS * HEADS);
                for (i, v) in v.chunks_exact(RANK).enumerate() {
                    for (j, u) in u.chunks_exact(RANK).enumerate() {
                        m.push(
                            v.iter().zip(u).map(|(v, u)| v * u).sum::<f32>() + f32::from(i == j),
                        );
                    }
                }
                gpu.put(&m)
            })?,
            gate: self.linear(&format!("{name}.gate_proj"), out_dim, Q_RANK)?,
            out: self.linear(&format!("{name}.o_proj"), D, out_dim)?,
            sink: self.fp32(&format!("{core}.{sink}"), &[HEADS])?,
        })
    }

    fn grouped_attention(&mut self, name: &str) -> Result<GroupedAttention> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        let common = self.attention_common(name, true)?;
        let weight = format!("{name}.linear_o_group_proj");
        let scale = format!("{weight}_scale_inv");
        let shape = [O_GROUPS * O_RANK, D];
        // A warm cache load never opens the source matrix.
        let cold = matches!(self.source, weight_cache::Source::Checkpoint(_));
        let mut grouped = Vec::with_capacity(O_GROUPS);
        if let DenseMode::Fp8 = self.dense_mode {
            // Each group covers whole 128-row scale blocks.
            const SCALES: usize = O_RANK / 128 * (D / 128);
            let (w, scales) = if cold {
                (
                    read(st, &weight, &shape, "F8_E4M3", 1)?,
                    f32_values(st, &scale, &shape.map(|n| n / 128))?,
                )
            } else {
                Default::default()
            };
            for g in 0..O_GROUPS {
                grouped.push(self.fp8(
                    &format!("{weight}.{g}"),
                    (O_RANK, D),
                    || gpu.put(&w[g * O_RANK * D..][..O_RANK * D]),
                    || gpu.put(&scales[g * SCALES..][..SCALES]),
                )?);
            }
            return Ok(GroupedAttention { common, grouped });
        }
        let bf16 = cold
            .then(|| gpu.fp8(st, &weight, &scale, shape.into()))
            .transpose()?;
        let bf16 = || bf16.as_ref().ok_or("missing grouped ERNIE-5.5 weights");
        for g in 0..O_GROUPS {
            let key = format!("{weight}.{g}");
            grouped.push(if let DenseMode::Bf16 = self.dense_mode {
                let bytes = O_RANK * D * 2;
                let buf = self.raw(&key, bytes, || {
                    let slice = gpu.ctx.alloc_device(bytes)?;
                    gpu.stream
                        .dtod_async(slice.ptr(), bf16()?.at(g * bytes), bytes)?;
                    gpu.stream.synchronize()?;
                    Ok(slice)
                })?;
                DenseWeight::Bf16 {
                    buf,
                    n: O_RANK,
                    k: D,
                }
            } else {
                DenseWeight::Q4(
                    self.q4(&key, O_RANK, D, || gpu.pack(bf16()?, g * O_RANK, O_RANK, D))?,
                )
            });
        }
        Ok(GroupedAttention { common, grouped })
    }

    fn attention(&mut self, name: &str, is_hca: bool) -> Result<Attention> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        let core = format!("{name}.core_attention");
        if is_hca {
            let attn = self.grouped_attention(name)?;
            let comp = format!("{core}.compressor");
            return Ok(Attention::Hca(Box::new(Hca {
                attn,
                comp_kv: self.bf16(&format!("{comp}.linear_wkv.weight"), &[KV_RANK, D])?,
                comp_gate: self.bf16(&format!("{comp}.linear_wgate.weight"), &[KV_RANK, D])?,
                comp_ape: self.fp32(&format!("{comp}.ape"), &[C128, KV_RANK])?,
                comp_norm: self.bf16(&format!("{comp}.norm.weight"), &[KV_RANK])?,
            })));
        }
        let common = self.attention_common(name, false)?;
        let mut split = None;
        let split_weights = || -> Result<_> {
            let bf = gpu.fp8(
                st,
                &format!("{name}.kv_b_proj.weight"),
                &format!("{name}.kv_b_proj.weight_scale_inv"),
                (HEADS * (MLA_NOPE + MLA_V), KV_RANK),
            )?;
            let data: Vec<u16> =
                super::download(gpu.stream, &bf, HEADS * (MLA_NOPE + MLA_V) * KV_RANK)?;
            let mut uk = Vec::with_capacity(HEADS * KV_RANK * MLA_NOPE);
            let mut uv = Vec::with_capacity(HEADS * MLA_V * KV_RANK);
            for head in data.chunks_exact((MLA_NOPE + MLA_V) * KV_RANK) {
                let (k, v) = head.split_at(MLA_NOPE * KV_RANK);
                uk.extend(transpose(k, MLA_NOPE, KV_RANK));
                uv.extend_from_slice(v);
            }
            Ok((uk, uv))
        };
        let uk = self.raw(
            &format!("{name}.uk"),
            HEADS * KV_RANK * MLA_NOPE * 2,
            || {
                let (uk, uv) = split_weights()?;
                split = Some(uv);
                gpu.put(&uk)
            },
        )?;
        let uv = self.raw(&format!("{name}.uv"), HEADS * MLA_V * KV_RANK * 2, || {
            gpu.put(&split.take().ok_or("missing MLA value weights")?)
        })?;
        let idx = format!("{core}.indexer");
        let flash = if let Some(st) = self.flash {
            let gate = format!("{idx}.linear_gate.weight");
            let bias = format!("{idx}.flashindexer_bias");
            Some(FlashIndexer {
                gate: self.raw(&gate, HEADS * D * 2, || gpu.bf16(st, &gate, &[HEADS, D]))?,
                bias: self.raw(&bias, HEADS * 4, || {
                    gpu.put(&f32_values(st, &bias, &[HEADS])?)
                })?,
            })
        } else {
            None
        };
        Ok(Attention::Mla(Box::new(Mla {
            common,
            uk,
            uv,
            flash,
            idx_q: self.linear(&format!("{idx}.wq_b"), HEADS * IDX_DIM, Q_RANK)?,
            idx_k: self.bf16(&format!("{idx}.wk.weight"), &[IDX_DIM, D])?,
            idx_w: self.bf16(&format!("{idx}.weights_proj.weight"), &[HEADS, D])?,
            idx_kn: self.bf16(&format!("{idx}.k_norm.weight"), &[IDX_DIM])?,
            idx_kb: self.bf16(&format!("{idx}.k_norm.bias"), &[IDX_DIM])?,
        })))
    }

    fn mlp(&mut self, p: &str, width: usize, [gate, up, down]: [&str; 3]) -> Result<Mlp> {
        Ok(Mlp {
            gate: self.linear(&format!("{p}.{gate}"), width, D)?,
            up: self.linear(&format!("{p}.{up}"), width, D)?,
            down: self.linear(&format!("{p}.{down}"), D, width)?,
        })
    }

    fn moe(&mut self, m: &str) -> Result<Moe> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        Ok(Moe {
            router: self.raw(&format!("{m}.routers"), 2 * EXPERTS * D * 2, || {
                let mut pair = read(st, &format!("{m}.gate.weight"), &[EXPERTS, D], "BF16", 2)?;
                pair.extend(read(
                    st,
                    &format!("{m}.gate.weight_1"),
                    &[EXPERTS, D],
                    "BF16",
                    2,
                )?);
                gpu.put(&pair)
            })?,
            bias: self.fp32(&format!("{m}.e_score_correction_bias"), &[EXPERTS])?,
            scale: self.fp32(&format!("{m}.gate.routed_scaling_factor_param"), &[EXPERTS])?,
            fc1: self.linear(&format!("{m}.fc1_latent_proj"), LATENT, D)?,
            fc2: self.linear(&format!("{m}.fc2_latent_proj"), D, LATENT)?,
            norm: self.bf16(&format!("{m}.latent_norm.weight"), &[LATENT])?,
            shared: self.mlp(&format!("{m}.shared_experts"), LATENT, ["w1", "w3", "w2"])?,
        })
    }

    fn contract(&mut self, prefix: &str) -> Result<Mix> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        let name = format!("{prefix}.mhc_contract.hc_head_fn");
        Ok(Mix {
            projection: self.raw(&name, HC_STREAMS * D * HC_STREAMS * 4, || {
                gpu.put(&transpose(
                    &f32_values(st, &name, &[HC_STREAMS * D, HC_STREAMS])?,
                    HC_STREAMS * D,
                    HC_STREAMS,
                ))
            })?,
            scale: self.fp32(&format!("{prefix}.mhc_contract.hc_head_scale"), &[1])?,
            bias: self.fp32(
                &format!("{prefix}.mhc_contract.hc_head_base"),
                &[HC_STREAMS],
            )?,
            norm: self.bf16(&format!("{prefix}.norm.weight"), &[D])?,
        })
    }

    fn load(
        &mut self,
        cfg: &Ernie55Config,
        raw_config: &[u8],
        bf16_head: bool,
        dspark: bool,
    ) -> Result<(DenseWeights, Option<DsparkWeights>)> {
        let dense = self.dense(cfg, bf16_head)?;
        let draft = dspark
            .then(|| self.dspark(DsparkConfig::parse(raw_config)?, bf16_head))
            .transpose()?;
        Ok((dense, draft))
    }

    fn dspark(&mut self, cfg: DsparkConfig, bf16_head: bool) -> Result<DsparkWeights> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        let before = self.resident_bytes;
        let feature = self.linear("model.mtp.feature_projection", D, DRAFT_LAYERS * D)?;
        let feature_norm = self.bf16("model.mtp.feature_norm.weight", &[D])?;
        let mut layers = Vec::with_capacity(DRAFT_LAYERS);
        for i in 0..DRAFT_LAYERS {
            let p = format!("model.mtp.{i}");
            layers.push(DsparkLayer {
                attn_mix: self.mix(
                    &format!("{p}.self_attention_hyper_connection"),
                    &format!("{p}.input_layernorm.weight"),
                )?,
                ffn_mix: self.mix(
                    &format!("{p}.mlp_hyper_connection"),
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                attn: self.grouped_attention(&format!("{p}.self_attn"))?,
                moe: self.moe(&format!("{p}.block_sparse_moe"))?,
            });
        }
        let head_mix = self.contract("model.mtp")?;
        let markov_name = "model.mtp.markov_head.markov_w2.weight";
        let markov_w2 = if bf16_head {
            Head::Bf16(self.bf16(markov_name, &[VOCAB, MARKOV_RANK])?)
        } else {
            Head::Q4(self.q4(markov_name, VOCAB, MARKOV_RANK, || {
                let raw = gpu.bf16(st, markov_name, &[VOCAB, MARKOV_RANK])?;
                gpu.pack(&raw, 0, VOCAB, MARKOV_RANK)
            })?)
        };
        let raw = read(
            st,
            "model.mtp.markov_head.markov_w1.weight",
            &[MARKOV_RANK, VOCAB],
            "BF16",
            2,
        )?;
        let mut markov_w1 = vec![0u16; VOCAB * MARKOV_RANK];
        for (k, row) in raw.chunks_exact(VOCAB * 2).enumerate() {
            for (v, bits) in row.chunks_exact(2).enumerate() {
                markov_w1[v * MARKOV_RANK + k] = u16::from_le_bytes([bits[0], bits[1]]);
            }
        }
        let confidence = f32_values(
            st,
            "model.mtp.confidence_head.projection.weight",
            &[1, D + MARKOV_RANK],
        )?;

        Ok(DsparkWeights {
            cfg,
            feature,
            feature_norm,
            layers,
            head_mix,
            markov_w1,
            markov_w2,
            confidence,
            vram_bytes: self.resident_bytes - before,
        })
    }

    fn dense(&mut self, cfg: &Ernie55Config, bf16_head: bool) -> Result<DenseWeights> {
        let (gpu, st) = (self.gpu, self.checkpoint);
        let mut layers = Vec::with_capacity(LAYERS);
        for (i, ratio) in cfg.compress_ratios.iter().enumerate() {
            let p = format!("model.layers.{i}");
            let attn_mix = self.mix(
                &format!("{p}.self_attention_hyper_connection"),
                &format!("{p}.input_layernorm.weight"),
            )?;
            let ffn_mix = self.mix(
                &format!("{p}.mlp_hyper_connection"),
                &format!("{p}.post_attention_layernorm.weight"),
            )?;
            let attn = self.attention(&format!("{p}.self_attn"), *ratio > 0)?;
            let ffn = if i == 0 {
                FeedForward::Dense(self.mlp(
                    &format!("{p}.mlp"),
                    DENSE_FFN,
                    ["gate_proj", "up_proj", "down_proj"],
                )?)
            } else {
                FeedForward::Moe(Box::new(self.moe(&format!("{p}.block_sparse_moe"))?))
            };
            layers.push(Layer {
                attn_mix,
                ffn_mix,
                attn,
                ffn,
            });
        }
        let head = if bf16_head {
            Head::Bf16(self.bf16("lm_head.weight", &[VOCAB, D])?)
        } else {
            Head::Q4(self.q4("lm_head.weight", VOCAB, D, || {
                // Bound cold packing workspace and transfers for the 1.53 GiB head.
                let loc = st.get("lm_head.weight")?;
                if loc.dtype != "BF16" || loc.shape != [VOCAB, D] || loc.nbytes != VOCAB * D * 2 {
                    return Err("invalid ERNIE-5.5 head tensor".into());
                }
                let qdata = gpu.ctx.alloc_device(VOCAB * D / 2)?;
                let scales = gpu.ctx.alloc_device(VOCAB * D / 16)?;
                const CHUNK: usize = 4096;
                let mut raw = vec![0u8; CHUNK * D * 2];
                let temp = gpu.ctx.alloc_device(raw.len())?;
                for start in (0..VOCAB).step_by(CHUNK) {
                    let n = CHUNK.min(VOCAB - start);
                    let chunk = &mut raw[..n * D * 2];
                    st.read_range("lm_head.weight", start * D * 2, chunk)?;
                    upload(gpu.stream, &temp, chunk)?;
                    gpu.linear.pack_bf16_to_q4_into(
                        gpu.stream,
                        temp.ptr(),
                        qdata.at(start * D / 2),
                        scales.at(start * D / 16),
                        n,
                        D,
                    )?;
                }
                gpu.stream.synchronize()?;
                Ok(Q4Weight {
                    qdata,
                    scales,
                    n: VOCAB,
                    k: D,
                })
            })?)
        };
        let head_mix = self.contract("model")?;
        Ok(DenseWeights {
            layers,
            head_mix,
            head,
            ranges: self.fp32("model.lm_head.multimax_ranges", &[4])?,
            ts: self.fp32("model.lm_head.multimax_ts", &[4])?,
        })
    }
}
