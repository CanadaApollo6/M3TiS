use super::Result;
use super::{config::*, engram::*, *};
use crate::{
    nemotron_h::weights::{
        self as shared, HostEmbedTable, read_tensor_as_bf16, read_tensor_as_f32, upload_slice,
    },
    prefix_disk::StreamingHasher,
};
use m3tis_cuda::{
    deepseek_v4_ops::{Bf16, Bytes, Fp8Matrix, Fp8ScaleKind, grouped_wo_a_fp8_supported},
    exl3_dense::Exl3Weight,
    linear::Q4Weight,
};

pub(super) enum DenseWeight {
    Fp8 {
        w: DeviceBuf,
        scale: DeviceBuf,
        scale_is_f32: bool,
        n: usize,
        k: usize,
        block_n: usize,
        block_k: usize,
    },
    Bf16(DeviceBuf, usize, usize),
    Q4(Q4Weight),
    Exl3(Exl3Weight),
}
pub(super) type HeadWeight = DenseWeight;
pub(super) enum GroupedWoA {
    Bf16(DeviceBuf),
    /// UE8M0 scales only.
    Fp8(DenseWeight),
    Exl3Slices(Vec<Exl3Weight>),
}
pub(super) struct Mix {
    pub projection: DeviceBuf,
    pub scale: DeviceBuf,
    pub base: DeviceBuf,
}
pub(super) struct Compressor {
    pub kv: DenseWeight,
    pub gate: Option<DenseWeight>,
    pub norm: DeviceBuf,
    pub ape: Option<DeviceBuf>,
}
pub(super) enum IndexKeys {
    Latent(DenseWeight, DeviceBuf),
    Overlap(Compressor),
    Shared,
}
pub(super) struct Indexer {
    pub q: DenseWeight,
    pub weights: DenseWeight,
    pub keys: IndexKeys,
}
pub(super) struct Engram {
    pub layer: usize,
    pub wkv: DenseWeight,
    pub qk: DeviceBuf,
}
pub(super) struct Layer {
    pub attn: Mix,
    pub ffn: Mix,
    pub attn_norm: DeviceBuf,
    pub ffn_norm: DeviceBuf,
    pub qa: DenseWeight,
    pub qb: DenseWeight,
    pub qnorm: DeviceBuf,
    pub kv: DenseWeight,
    pub kvnorm: DeviceBuf,
    pub sink: DeviceBuf,
    pub oa: GroupedWoA,
    pub ob: DenseWeight,
    pub compressor: Option<Compressor>,
    pub indexer: Option<Indexer>,
    pub router: DenseWeight,
    pub bias: Option<DeviceBuf>,
    pub bias_vl: Option<DeviceBuf>,
    pub tid: Option<DeviceBuf>,
    pub shared: [DenseWeight; 3],
    pub engram: Option<Engram>,
    pub scales: Vec<[Option<(DeviceBuf, DeviceBuf)>; 3]>,
}
pub(super) struct Weights {
    pub embed: HostEmbedTable,
    pub layers: Vec<Layer>,
    pub hc: Option<Mix>,
    pub norm: DeviceBuf,
    pub head: HeadWeight,
    pub store: Option<EngramTableStore>,
    pub tables: Option<Arc<EngramHashTables>>,
    pub digest: u64,
}
#[derive(Clone, Copy, PartialEq)]
pub(super) enum DenseMode {
    Native,
    Q4,
    Bf16,
}
impl DenseMode {
    pub fn select(opts: &LoadOptions) -> Self {
        if !opts.pack_dense_q4 {
            Self::Bf16
        } else if std::env::var("M3TIS_DEEPSEEK_V4_Q4_DENSE").as_deref() == Ok("1") {
            Self::Q4
        } else {
            Self::Native
        }
    }
}
impl DenseWeight {
    pub fn matrix(&self) -> Result<Fp8Matrix<'_>> {
        let Self::Fp8 {
            w,
            scale,
            scale_is_f32,
            n,
            k,
            block_n,
            block_k,
        } = self
        else {
            return Err("expected FP8 matrix".into());
        };
        Ok(Fp8Matrix {
            data: Bytes::new(w)?,
            scales: if *scale_is_f32 {
                Fp8ScaleKind::F32(Tensor::new(scale)?)
            } else {
                Fp8ScaleKind::Ue8m0(Bytes::new(scale)?)
            },
            n: *n as u32,
            k: *k as u32,
            block_n: *block_n as u32,
            block_k: *block_k as u32,
        })
    }
}
pub(super) fn external(path: &Path) -> Result<SafetensorsIndex> {
    Ok(if path.is_file() {
        SafetensorsIndex::open_file(path)?
    } else {
        SafetensorsIndex::open_dir(path)?
    })
}
pub(super) fn table_present(st: &SafetensorsIndex) -> bool {
    st.tensors
        .keys()
        .any(|k| k.ends_with(".engram.embed.weight"))
}
fn shape(st: &SafetensorsIndex, name: &str, dims: &[usize]) -> Result<()> {
    let t = st.get(name)?;
    let bytes = match t.dtype.as_str() {
        "BF16" | "F16" | "I16" => 2,
        "F32" | "I32" => 4,
        "I64" => 8,
        _ => 1,
    };
    if t.shape != dims || t.nbytes != dims.iter().product::<usize>() * bytes {
        return Err(format!(
            "invalid {name}: {:?} {} bytes, expected {dims:?}",
            t.shape, t.nbytes
        )
        .into());
    }
    Ok(())
}
/// Shared header checks for managed-server preflight and GPU load. No tensor reads.
pub(super) fn validate_headers(
    c: &DeepseekV4Config,
    st: &SafetensorsIndex,
    source: &SafetensorsIndex,
    active: bool,
    cat: &PackCatalog,
    prefix: &str,
    vision: bool,
) -> Result<()> {
    let h = c.h;
    let float = |key: &str, dims: &[usize]| -> Result<()> {
        shape(st, key, dims)?;
        if !matches!(st.get(key)?.dtype.as_str(), "BF16" | "F16" | "F32") {
            return Err(format!("expected floating point weights for {key}").into());
        }
        Ok(())
    };
    let dense = |name: &str, n: usize, k: usize| -> Result<()> {
        if st.tensors.contains_key(&format!("{name}.trellis")) {
            if c.kind != ExpertKind::Exl3 {
                return Err(format!("unexpected EXL3 projection {name}").into());
            }
            shared::validate_exl3_mul1(st, name, k, n, Some(n))?;
            return Ok(());
        }
        let key = format!("{name}.weight");
        match st.get(&key)?.dtype.as_str() {
            "F8_E4M3" | "F8_E4M3FN" => {
                if name == "head" || name.ends_with(".gate") {
                    return Err(format!("invalid FP8 projection {name}").into());
                }
                shape(st, &key, &[n, k])?;
                fp8_scale(st, name, n, k, c.block)?;
                Ok(())
            }
            _ => float(&key, &[n, k]),
        }
    };
    let mix = |name: &str, rows: usize| {
        float(&format!("{name}_fn"), &[rows, h * 4])?;
        float(&format!("{name}_scale"), &[if rows == 4 { 1 } else { 3 }])?;
        float(&format!("{name}_base"), &[rows])
    };
    float("embed.weight", &[c.vocab, h])?;
    dense("head", c.vocab, h)?;
    float("norm.weight", &[h])?;
    if c.variant == Variant::V4 {
        mix("hc_head", 4)?;
    }
    if prefix == "mtp" {
        let ds = c.dspark.as_ref().unwrap();
        dense("mtp.0.main_proj", h, h * ds.target_layers.len())?;
        float("mtp.0.main_norm.weight", &[h])?;
        let last = ds.layers - 1;
        float(&format!("mtp.{last}.norm.weight"), &[h])?;
        for key in markov_keys(st, last) {
            float(&key, &[c.vocab, ds.markov_rank])?;
        }
        float(
            &format!("mtp.{last}.confidence_head.proj.weight"),
            &[1, h + ds.markov_rank],
        )?;
    }
    for l in 0..c.layers {
        let base = format!("{prefix}.{l}");
        for tag in ["attn", "ffn"] {
            mix(&format!("{base}.hc_{tag}"), 24)?;
            float(&format!("{base}.{tag}_norm.weight"), &[h])?;
        }
        let a = format!("{base}.attn");
        let f = format!("{base}.ffn");
        let gi = c.heads * 512 / c.groups;
        for (p, n, k) in [
            ("wq_a", c.q_rank, h),
            ("wq_b", c.heads * 512, c.q_rank),
            ("wkv", 512, h),
            ("wo_b", h, c.groups * c.o_rank),
        ] {
            dense(&format!("{a}.{p}"), n, k)?;
        }
        float(&format!("{a}.q_norm.weight"), &[c.q_rank])?;
        float(&format!("{a}.kv_norm.weight"), &[512])?;
        float(&format!("{a}.attn_sink"), &[c.heads])?;
        if st
            .tensors
            .contains_key(&format!("{a}.wo_a.slice.0.trellis"))
        {
            for g in 0..c.groups {
                dense(&format!("{a}.wo_a.slice.{g}"), c.o_rank, gi)?;
            }
        } else {
            dense(&format!("{a}.wo_a"), c.groups * c.o_rank, gi)?;
        }
        let r = c.ratios[l];
        let compressor = |name: &str, d: usize| -> Result<()> {
            let n = if r == 4 { d * 2 } else { d };
            dense(&format!("{name}.wkv"), n, h)?;
            if r > 1 {
                dense(&format!("{name}.wgate"), n, h)?;
            }
            if c.variant == Variant::V4 {
                float(&format!("{name}.ape"), &[r, n])?;
            }
            float(&format!("{name}.norm.weight"), &[d])
        };
        if r > 0 && c.kv_owner[l] == l {
            compressor(&format!("{a}.compressor"), 512)?;
        }
        if c.index_source[l] {
            let ix = format!("{a}.indexer");
            dense(&format!("{ix}.wq_b"), 128 * c.index_heads, c.q_rank)?;
            dense(&format!("{ix}.weights_proj"), c.index_heads, h)?;
            if r == 4 {
                compressor(&format!("{ix}.compressor"), 128)?;
            } else if c.kv_owner[l] == l {
                dense(&format!("{ix}.wk"), 128, 512)?;
                float(&format!("{ix}.k_norm.weight"), &[128])?;
            }
        }
        dense(&format!("{f}.gate"), c.experts, h)?;
        if l < c.hash_layers {
            let key = format!("{f}.gate.tid2eid");
            shape(st, &key, &[c.vocab, c.topk])?;
            if !matches!(st.get(&key)?.dtype.as_str(), "I32" | "I64") {
                return Err(format!("invalid {key}").into());
            }
        } else {
            float(&format!("{f}.gate.bias"), &[c.experts])?;
            let vl = format!("{f}.gate.bias_vl");
            if vision || st.tensors.contains_key(&vl) {
                float(&vl, &[c.experts])?;
            }
        }
        for (p, w) in [1, 3, 2].into_iter().enumerate() {
            let (n, k) = if p == 2 { (h, c.inter) } else { (c.inter, h) };
            dense(&format!("{f}.shared_experts.w{w}"), n, k)?;
            if c.kind == ExpertKind::Exl3 {
                for e in 0..c.experts {
                    let entry = &cat.entries[l * c.experts + e];
                    if entry.is_pruned() {
                        continue;
                    }
                    let name = format!("{f}.experts.{e}.w{w}");
                    if !st.tensors.contains_key(&format!("{name}.mul1"))
                        || st.tensors.contains_key(&format!("{name}.out_scales"))
                    {
                        return Err(format!("expected MUL1 {name}").into());
                    }
                    if st.tensors.contains_key(&format!("{name}.trellis"))
                        && shared::validate_exl3_mul1(st, &name, k, n, Some(n))?.2
                            != entry.components[p].k2 as i32
                    {
                        return Err(format!("pack width mismatch for {name}").into());
                    }
                    for (suffix, len) in [("suh", k), ("svh", n)] {
                        let key = format!("{name}.{suffix}");
                        shape(st, &key, &[len])?;
                        if st.get(&key)?.dtype != "F16" {
                            return Err(format!("expected F16 {key}").into());
                        }
                    }
                }
            }
        }
        if let Some(layout) = c.engram.as_ref().filter(|_| active)
            && let Some(idx) = layout.layer_hash_index(l)
        {
            let a = format!("{base}.engram");
            dense(
                &format!("{a}.wkv"),
                5 * h,
                layout.head_dim * layout.n_hash_cols(),
            )?;
            for tag in ["q", "k"] {
                float(&format!("{a}.{tag}_weight"), &[4, h])?;
            }
            for (name, dtype, width) in [
                ("weight", "F8_E4M3", layout.head_dim),
                ("scale", "F8_E8M0", layout.scale_dim()),
            ] {
                let key = format!("{a}.embed.{name}");
                shape(source, &key, &[layout.num_embeddings[idx], width])?;
                if source.get(&key)?.dtype != dtype {
                    return Err(format!("expected {dtype} {key}").into());
                }
            }
        }
    }
    Ok(())
}
fn fp8_scale(
    st: &SafetensorsIndex,
    name: &str,
    n: usize,
    k: usize,
    [bn, bk]: [usize; 2],
) -> Result<(String, bool)> {
    let sk = ["scale", "weight_scale", "weight_scale_inv"]
        .map(|s| format!("{name}.{s}"))
        .into_iter()
        .find(|s| st.tensors.contains_key(s))
        .ok_or_else(|| format!("missing {name} scales"))?;
    shape(st, &sk, &[n.div_ceil(bn), k.div_ceil(bk)])?;
    let f32_scale = match st.get(&sk)?.dtype.as_str() {
        "F32" => true,
        "U8" | "F8_E8M0" | "F8_E8M0FNU" => false,
        _ => return Err(format!("invalid {sk} dtype").into()),
    };
    Ok((sk, f32_scale))
}
struct Loader<'a> {
    ctx: &'a Arc<CudaContext>,
    s: &'a Stream,
    st: &'a SafetensorsIndex,
    c: &'a DeepseekV4Config,
    kernels: &'a Kernels,
    mode: DenseMode,
}
impl Loader<'_> {
    fn put<T: Copy>(&self, v: &[T]) -> Result<DeviceBuf> {
        upload_slice(self.ctx, self.s, v)
    }
    fn f(&self, name: &str, dims: &[usize]) -> Result<DeviceBuf> {
        shape(self.st, name, dims)?;
        self.put(&read_tensor_as_f32(self.st, name)?)
    }
    fn b(&self, name: &str, dims: &[usize]) -> Result<DeviceBuf> {
        shape(self.st, name, dims)?;
        self.put(&read_tensor_as_bf16(self.st, name)?)
    }
    fn mix(&self, name: &str, head: bool) -> Result<Mix> {
        let n = if head { 4 } else { 24 };
        Ok(Mix {
            projection: self.f(&format!("{name}_fn"), &[n, 4 * self.c.h])?,
            base: self.f(&format!("{name}_base"), &[n])?,
            scale: self.f(&format!("{name}_scale"), &[if head { 1 } else { 3 }])?,
        })
    }
    fn exl(&self, name: &str, n: usize, k: usize) -> Result<Exl3Weight> {
        match shared::load_exl3_dense(self.ctx, self.s, self.st, name, k, n, true)? {
            shared::DenseWeight::Exl3(w) => Ok(w),
            _ => unreachable!(),
        }
    }
    fn dense(&self, name: &str, n: usize, k: usize, mode: DenseMode) -> Result<DenseWeight> {
        if self.st.tensors.contains_key(&format!("{name}.trellis")) {
            return Ok(DenseWeight::Exl3(self.exl(name, n, k)?));
        }
        let key = format!("{name}.weight");
        let t = self.st.get(&key)?;
        shape(self.st, &key, &[n, k])?;
        let buf = if matches!(t.dtype.as_str(), "F8_E4M3" | "F8_E4M3FN") {
            let [bn, bk] = self.c.block;
            let (sk, scale_is_f32) = fp8_scale(self.st, name, n, k, [bn, bk])?;
            let w = DenseWeight::Fp8 {
                w: self.put(&self.st.read_vec(&key)?)?,
                scale: self.put(&self.st.read_vec(&sk)?)?,
                scale_is_f32,
                n,
                k,
                block_n: bn,
                block_k: bk,
            };
            if mode == DenseMode::Native {
                return Ok(w);
            }
            let out = self.ctx.alloc_device(n * k * 2)?;
            self.kernels
                .ops
                .dequant_fp8_to_bf16(self.s, w.matrix()?, Bf16::new(&out)?)?;
            self.s.synchronize()?;
            out
        } else {
            self.b(&key, &[n, k])?
        };
        if mode == DenseMode::Q4 && k % 64 == 0 {
            let q = self
                .kernels
                .linear
                .pack_bf16_to_q4(self.ctx, self.s, buf.ptr(), n, k)?;
            self.s.synchronize()?;
            Ok(DenseWeight::Q4(q))
        } else {
            Ok(DenseWeight::Bf16(buf, n, k))
        }
    }
    fn compressor(&self, name: &str, d: usize, r: usize) -> Result<Compressor> {
        let width = if r == 4 { d * 2 } else { d };
        let load = |p: &str| self.dense(&format!("{name}.{p}"), width, self.c.h, DenseMode::Bf16);
        Ok(Compressor {
            kv: load("wkv")?,
            gate: (r > 1).then(|| load("wgate")).transpose()?,
            norm: self.f(&format!("{name}.norm.weight"), &[d])?,
            ape: (self.c.variant == Variant::V4)
                .then(|| self.f(&format!("{name}.ape"), &[r, width]))
                .transpose()?,
        })
    }
    fn layer(&self, l: usize, cat: &PackCatalog, active: bool, prefix: &str) -> Result<Layer> {
        let c = self.c;
        let h = c.h;
        let r = c.ratios[l];
        let owned = c.kv_owner[l] == l;
        let base = format!("{prefix}.{l}");
        let a = format!("{base}.attn");
        let f = format!("{base}.ffn");
        let dense = |p: &str, n, k| self.dense(&format!("{a}.{p}"), n, k, self.mode);
        let gi = c.heads * 512 / c.groups;
        let oa = if self
            .st
            .tensors
            .contains_key(&format!("{a}.wo_a.slice.0.trellis"))
        {
            GroupedWoA::Exl3Slices(
                (0..c.groups)
                    .map(|i| self.exl(&format!("{a}.wo_a.slice.{i}"), c.o_rank, gi))
                    .collect::<Result<_>>()?,
            )
        } else {
            let (name, n) = (format!("{a}.wo_a"), c.groups * c.o_rank);
            let [bn, bk] = c.block;
            // The FP8 kernel computes the same bits as the BF16 one from half the VRAM.
            let native = self.kernels.ops.fast_dense
                && grouped_wo_a_fp8_supported(gi as u32, c.o_rank as u32, bn as u32, bk as u32)
                && !matches!(fp8_scale(self.st, &name, n, gi, c.block), Ok((_, true)));
            let mode = if native {
                DenseMode::Native
            } else {
                DenseMode::Bf16
            };
            match self.dense(&name, n, gi, mode)? {
                DenseWeight::Bf16(buf, ..) => GroupedWoA::Bf16(buf),
                w @ DenseWeight::Fp8 { .. } => GroupedWoA::Fp8(w),
                _ => return Err("expected grouped wo_a weight or slices".into()),
            }
        };
        let compressor = if owned && r > 0 {
            Some(self.compressor(&format!("{a}.compressor"), 512, r)?)
        } else {
            None
        };
        let indexer = if c.index_source[l] {
            let keys = if !owned {
                IndexKeys::Shared
            } else if r == 4 {
                IndexKeys::Overlap(self.compressor(&format!("{a}.indexer.compressor"), 128, r)?)
            } else {
                IndexKeys::Latent(
                    self.dense(&format!("{a}.indexer.wk"), 128, 512, DenseMode::Bf16)?,
                    self.b(&format!("{a}.indexer.k_norm.weight"), &[128])?,
                )
            };
            Some(Indexer {
                q: dense("indexer.wq_b", 128 * c.index_heads, c.q_rank)?,
                weights: self.dense(
                    &format!("{a}.indexer.weights_proj"),
                    c.index_heads,
                    h,
                    DenseMode::Bf16,
                )?,
                keys,
            })
        } else {
            None
        };
        let load_bias = |key: &str| -> Result<DeviceBuf> {
            shape(self.st, key, &[c.experts])?;
            let mut bias = read_tensor_as_f32(self.st, key)?;
            for (i, v) in bias.iter_mut().enumerate() {
                if cat.entries[l * c.experts + i].is_pruned() {
                    *v = f32::NEG_INFINITY
                }
            }
            self.put(&bias)
        };
        let vl = format!("{f}.gate.bias_vl");
        let bias_vl = self
            .st
            .tensors
            .contains_key(&vl)
            .then(|| load_bias(&vl))
            .transpose()?;
        let (tid, bias) = if l < c.hash_layers {
            let key = format!("{f}.gate.tid2eid");
            shape(self.st, &key, &[c.vocab, c.topk])?;
            let raw = self.st.read_vec(&key)?;
            let mut ids: Vec<i32> = match self.st.get(&key)?.dtype.as_str() {
                "I32" => raw
                    .chunks_exact(4)
                    .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
                "I64" => raw
                    .chunks_exact(8)
                    .map(|b| i32::try_from(i64::from_le_bytes(b.try_into().unwrap())))
                    .collect::<std::result::Result<_, _>>()?,
                _ => return Err("invalid tid2eid type".into()),
            };
            for row in ids.chunks_exact_mut(c.topk) {
                if row.iter().any(|&i| i as usize >= c.experts) {
                    return Err("tid2eid outside expert table".into());
                }
                // Hash routing bypasses the bias. Assign a distinct live expert for a removed route.
                for p in 0..row.len() {
                    if cat.entries[l * c.experts + row[p] as usize].is_pruned() {
                        row[p] = (0..c.experts)
                            .find(|&i| {
                                !cat.entries[l * c.experts + i].is_pruned()
                                    && !row.contains(&(i as i32))
                            })
                            .ok_or("no live hash route")? as i32;
                    }
                }
            }
            (Some(self.put(&ids)?), None)
        } else {
            (None, Some(load_bias(&format!("{f}.gate.bias"))?))
        };
        let mut scales = Vec::new();
        if c.kind == ExpertKind::Exl3 {
            for e in 0..c.experts {
                let entry = &cat.entries[l * c.experts + e];
                let mut parts = [None, None, None];
                if !entry.is_pruned() {
                    for (p, w) in [1, 3, 2].into_iter().enumerate() {
                        let path = format!("{f}.experts.{e}.w{w}");
                        let scale = |suffix: &str| {
                            self.put(&self.st.read_vec(&format!("{path}.{suffix}"))?)
                        };
                        parts[p] = Some((scale("suh")?, scale("svh")?));
                    }
                }
                scales.push(parts)
            }
        }
        let engram = if let Some(layout) = c.engram.as_ref().filter(|_| active)
            && let Some(layer) = layout.layer_hash_index(l)
        {
            let name = format!("{base}.engram");
            let q_name = format!("{name}.q_weight");
            let k_name = format!("{name}.k_weight");
            shape(self.st, &q_name, &[4, h])?;
            shape(self.st, &k_name, &[4, h])?;
            let q = read_tensor_as_f32(self.st, &q_name)?;
            let k = read_tensor_as_f32(self.st, &k_name)?;
            let qk: Vec<f32> = q.into_iter().zip(k).map(|(a, b)| a * b).collect();
            Some(Engram {
                layer,
                wkv: self.dense(
                    &format!("{name}.wkv"),
                    5 * h,
                    layout.n_hash_cols() * layout.head_dim,
                    self.mode,
                )?,
                qk: self.put(&qk)?,
            })
        } else {
            None
        };
        let sw = |w, n, k| self.dense(&format!("{f}.shared_experts.w{w}"), n, k, self.mode);
        Ok(Layer {
            attn: self.mix(&format!("{base}.hc_attn"), false)?,
            ffn: self.mix(&format!("{base}.hc_ffn"), false)?,
            attn_norm: self.f(&format!("{base}.attn_norm.weight"), &[h])?,
            ffn_norm: self.f(&format!("{base}.ffn_norm.weight"), &[h])?,
            qa: dense("wq_a", c.q_rank, h)?,
            qb: dense("wq_b", c.heads * 512, c.q_rank)?,
            qnorm: self.b(&format!("{a}.q_norm.weight"), &[c.q_rank])?,
            kv: dense("wkv", 512, h)?,
            kvnorm: self.f(&format!("{a}.kv_norm.weight"), &[512])?,
            sink: self.f(&format!("{a}.attn_sink"), &[c.heads])?,
            oa,
            ob: dense("wo_b", h, c.groups * c.o_rank)?,
            compressor,
            indexer,
            tid,
            bias,
            bias_vl,
            router: self.dense(&format!("{f}.gate"), c.experts, h, DenseMode::Bf16)?,
            shared: [sw(1, c.inter, h)?, sw(3, c.inter, h)?, sw(2, h, c.inter)?],
            scales,
            engram,
        })
    }
}
impl Weights {
    pub fn load(
        ctx: &Arc<CudaContext>,
        s: &Stream,
        dir: &Path,
        c: &DeepseekV4Config,
        cat: &PackCatalog,
        opts: &LoadOptions,
        kernels: &Kernels,
        vision: bool,
        st: &SafetensorsIndex,
    ) -> Result<Self> {
        let mut digest = StreamingHasher::new();
        digest.update(&st.shards_meta_digest()?.to_le_bytes());
        let mode = DenseMode::select(opts);
        let ext = opts.engram_dir.as_deref().map(external).transpose()?;
        let source = ext.as_ref().unwrap_or(st);
        let active = ext.is_some() || table_present(source);
        validate_headers(c, st, source, active, cat, "layers", vision)?;
        let mut store = None;
        let mut tables = None;
        if let Some(layout) = &c.engram {
            if active {
                let t = EngramHashTables::from_checkpoint(layout.clone(), dir, Some(c.vocab))
                    .map_err(|e| e.to_string())?;
                for v in &t.token_map {
                    digest.update(&v.to_le_bytes())
                }
                tables = Some(Arc::new(t));
                store = Some(
                    EngramTableStore::open_from_index(
                        source,
                        layout,
                        EngramStoreConfig::from_env(),
                    )
                    .map_err(|e| e.to_string())?,
                );
                digest.update(&source.shards_meta_digest()?.to_le_bytes());
            } else {
                eprintln!(
                    "[deepseek_v4] Engram tables absent, skipping Engram. Supply --engram-dir with the original embedding shards to enable it."
                )
            }
        } else if ext.is_some() {
            return Err("--engram-dir requires a checkpoint configured for Engram".into());
        }
        let ld = Loader {
            ctx,
            s,
            st,
            c,
            kernels,
            mode,
        };
        shape(st, "embed.weight", &[c.vocab, c.h])?;
        let embed = HostEmbedTable::load(st, "embed.weight", c.vocab, c.h)?;
        let layers = (0..c.layers)
            .map(|l| ld.layer(l, cat, store.is_some(), "layers"))
            .collect::<Result<_>>()?;
        let norm = ld.f("norm.weight", &[c.h])?;
        let hc = (c.variant == Variant::V4)
            .then(|| ld.mix("hc_head", true))
            .transpose()?;
        let head = ld.dense(
            "head",
            c.vocab,
            c.h,
            if opts.pack_head_q4 {
                DenseMode::Q4
            } else {
                DenseMode::Bf16
            },
        )?;
        digest.update(&[mode as u8, opts.pack_head_q4 as u8, store.is_some() as u8]);
        digest.update(&st.content_digest().to_le_bytes());
        Ok(Self {
            embed,
            layers,
            norm,
            hc,
            head,
            store,
            tables,
            digest: digest.finish(),
        })
    }
}

pub(super) const DSPARK_PACK_NAME: &str = "dspark_experts.m3tis";

fn markov_keys(st: &SafetensorsIndex, last: usize) -> [String; 2] {
    let base = format!("mtp.{last}.markov_head");
    let names = if st.tensors.contains_key(&format!("{base}.embed.weight")) {
        ["embed", "head"]
    } else {
        ["markov_w1", "markov_w2"]
    };
    names.map(|n| format!("{base}.{n}.weight"))
}

pub(super) fn draft_geometry(
    c: &DeepseekV4Config,
    opts: &LoadOptions,
    dir: &Path,
    st: &SafetensorsIndex,
) -> Result<Option<DeepseekV4Config>> {
    if c.dspark.is_none() {
        return Ok(None);
    };
    if opts.disable_drafter
        || !["mtp.0.main_proj.trellis", "mtp.0.main_proj.weight"]
            .iter()
            .any(|&n| st.tensors.contains_key(n))
    {
        return Ok(None);
    }
    let path = dir.join(DSPARK_PACK_NAME);
    if !path.try_exists()? {
        eprintln!(
            "[deepseek_v4] {DSPARK_PACK_NAME} missing, DSpark disabled. Run m3tis pack to build it."
        );
        return Ok(None);
    }
    let cat = PackCatalog::open(&path)?;
    let draft = validate_draft_headers(c, st, &cat)?;
    Ok(Some(draft))
}

pub(super) fn validate_draft_headers(
    c: &DeepseekV4Config,
    st: &SafetensorsIndex,
    cat: &PackCatalog,
) -> Result<DeepseekV4Config> {
    let draft = c.draft_config()?;
    draft.check_pack(cat)?;
    validate_headers(&draft, st, st, false, cat, "mtp", false)?;
    Ok(draft)
}

pub(super) struct DraftWeights {
    pub layers: Vec<Layer>,
    pub main: DenseWeight,
    pub main_norm: DeviceBuf,
    pub norm: DeviceBuf,
    pub markov: Vec<u16>,
    pub markov_head: DeviceBuf,
    pub confidence: Vec<f32>,
    pub digest: u64,
}
impl DraftWeights {
    pub fn load(
        ctx: &Arc<CudaContext>,
        s: &Stream,
        st: &SafetensorsIndex,
        c: &DeepseekV4Config,
        cat: &PackCatalog,
        opts: &LoadOptions,
        kernels: &Kernels,
    ) -> Result<Self> {
        let ld = Loader {
            ctx,
            s,
            st,
            c,
            kernels,
            mode: DenseMode::select(opts),
        };
        let ds = c.dspark.as_ref().unwrap();
        let last = ds.layers - 1;
        let [w1, w2] = markov_keys(st, last);
        let layers = (0..ds.layers)
            .map(|l| ld.layer(l, cat, false, "mtp"))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            main: ld.dense(
                "mtp.0.main_proj",
                c.h,
                c.h * ds.target_layers.len(),
                ld.mode,
            )?,
            main_norm: ld.b("mtp.0.main_norm.weight", &[c.h])?,
            norm: ld.b(&format!("mtp.{last}.norm.weight"), &[c.h])?,
            markov: read_tensor_as_bf16(st, &w1)?,
            markov_head: ld.b(&w2, &[c.vocab, ds.markov_rank])?,
            confidence: read_tensor_as_f32(st, &format!("mtp.{last}.confidence_head.proj.weight"))?,
            digest: st.content_digest(),
        })
    }
}
