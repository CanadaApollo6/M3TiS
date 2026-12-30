//! Weight loader for Nemotron-H (`EXL3 MUL1` and raw `BF16`/`F16`/`F32` -> `BF16`/`Q4`/`Q3`).
//!
//! Keeps `backbone.embeddings.weight` in host RAM (saves `672 MiB` VRAM on Cascade 3 30B).
//! EXL3 routed experts are packed into contiguous per-layer resident GPU slabs matching
//! `Exl3MoeKernels::run_moe_relu2_resident` with `logical_inter = Some(cfg.moe_intermediate_size)`.

use super::config::{BlockKind, NemotronHConfig};
use crate::engine::LoadOptions;
use crate::prefix_disk::StreamingHasher;
use m3tis_cuda::exl3::{Codebook, Exl3ExpertsView, InputDType};
use m3tis_cuda::exl3_dense::{Exl3DenseKernels, Exl3DenseScratch, Exl3Weight};
use m3tis_cuda::linear::{LinearKernels, Q3Weight, Q4Weight};
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, Stream};
use m3tis_format::exl3_ref::{f16_to_f32, f32_to_bf16};
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::sync::Arc;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const ALLOWED_GROUPED_K2: [i32; 10] = [2, 4, 5, 6, 7, 8, 10, 12, 14, 16];

/// Dense projection precision mode for non-EXL3 checkpoints (or test harnesses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DenseMode {
    Bf16 = 0,
    Q4 = 1,
    Q3 = 2,
    Exl3 = 3,
}

impl DenseMode {
    pub fn select(is_exl3: bool, opts: &LoadOptions) -> Self {
        if is_exl3 {
            Self::Exl3
        } else if opts.pack_dense_q3 {
            Self::Q3
        } else if opts.pack_dense_q4 {
            Self::Q4
        } else {
            Self::Bf16
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q4 => "q4",
            Self::Q3 => "q3",
            Self::Exl3 => "exl3",
        }
    }
}

pub enum DenseWeight {
    Exl3(Exl3Weight),
    Bf16 { buf: DeviceBuf, n: usize, k: usize },
    Q4(Q4Weight),
    Q3(Q3Weight),
}

impl DenseWeight {
    #[inline]
    pub fn n(&self) -> usize {
        match self {
            Self::Exl3(w) => w.n,
            Self::Bf16 { n, .. } => *n,
            Self::Q4(w) => w.n,
            Self::Q3(w) => w.n,
        }
    }

    #[inline]
    pub fn k(&self) -> usize {
        match self {
            Self::Exl3(w) => w.k,
            Self::Bf16 { k, .. } => *k,
            Self::Q4(w) => w.k,
            Self::Q3(w) => w.k,
        }
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Exl3(w) => w.vram_bytes(),
            Self::Bf16 { buf, .. } => buf.len(),
            Self::Q4(w) => w.vram_bytes(),
            Self::Q3(w) => w.vram_bytes(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &self,
        stream: &Stream,
        linear: &LinearKernels,
        exl3_dense: Option<&Exl3DenseKernels>,
        exl3_sc: Option<&Exl3DenseScratch>,
        x: CuDevicePtr,
        x_stride: usize,
        out: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> Result<()> {
        match self {
            Self::Exl3(w) => {
                let k = exl3_dense.ok_or("missing Exl3DenseKernels for EXL3 weight")?;
                let sc = exl3_sc.ok_or("missing Exl3DenseScratch for EXL3 weight")?;
                let out_dt = if out_f32 {
                    InputDType::F32
                } else {
                    InputDType::Bf16
                };
                k.linear_exl3_typed(
                    stream,
                    sc,
                    x,
                    x_stride,
                    InputDType::Bf16,
                    w,
                    out,
                    out_stride,
                    rows,
                    out_dt,
                )?;
            }
            Self::Bf16 { buf, n, k } => {
                linear.linear_bf16(stream, x, x_stride, buf.ptr(), out, out_stride, rows, *n, *k, out_f32)?;
            }
            Self::Q4(w) => {
                linear.linear_q4(stream, x, x_stride, w, out, out_stride, rows, out_f32)?;
            }
            Self::Q3(w) => {
                linear.linear_q3(stream, x, x_stride, w, out, out_stride, rows, out_f32)?;
            }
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
    pub fn load(st: &SafetensorsIndex, name: &str, vocab: usize, dim: usize) -> Result<Self> {
        let loc = st.get(name)?;
        if loc.shape != [vocab, dim] {
            return Err(format!(
                "invalid {name} shape {:?}, expected [{vocab}, {dim}]",
                loc.shape
            )
            .into());
        }
        let data = read_tensor_as_bf16(st, name)?;
        Ok(Self { data, vocab, dim })
    }

    pub fn gather_into(&self, tokens: &[i32], out: &mut Vec<u16>) -> Result<()> {
        out.clear();
        out.reserve(tokens.len() * self.dim);
        for &tok in tokens {
            let tid = usize::try_from(tok)
                .ok()
                .filter(|&id| id < self.vocab)
                .ok_or_else(|| format!("nemotron_h token id {tok} out of range 0..{}", self.vocab))?;
            let off = tid * self.dim;
            out.extend_from_slice(&self.data[off..off + self.dim]);
        }
        Ok(())
    }
}

pub struct MambaWeights {
    pub in_proj: DenseWeight,  // [in_proj_stride, H] (FP32 output)
    pub out_proj: DenseWeight, // [H, 4096]
    pub conv_w: DeviceBuf,     // [6144, 4] FP32
    pub conv_bias: DeviceBuf,  // [6144] FP32
    pub a_log: DeviceBuf,      // [64] FP32
    pub d: DeviceBuf,          // [64] FP32
    pub dt_bias: DeviceBuf,    // [64] FP32
    pub norm_w: DeviceBuf,     // [4096] FP32
    pub vram_bytes: usize,
}

pub struct AttnWeights {
    pub q_proj: DenseWeight, // [4096, H]
    pub k_proj: DenseWeight, // [256, H]
    pub v_proj: DenseWeight, // [256, H]
    pub o_proj: DenseWeight, // [H, 4096]
    pub vram_bytes: usize,
}

pub struct Exl3ResidentExperts {
    _up_trellis: DeviceBuf,
    _down_trellis: DeviceBuf,
    _suh_u: DeviceBuf,
    _svh_u: DeviceBuf,
    _suh_d: DeviceBuf,
    _svh_d: DeviceBuf,
    _ut_ptrs: DeviceBuf,
    _dt_ptrs: DeviceBuf,
    _k2_u: DeviceBuf,
    _k2_d: DeviceBuf,
    pub view: Exl3ExpertsView,
    pub logical_inter: usize,
    pub vram_bytes: usize,
}

pub enum RoutedExperts {
    Exl3Resident(Exl3ResidentExperts),
    Dense {
        up: Vec<DenseWeight>,
        down: Vec<DenseWeight>,
        logical_inter: usize,
        padded_inter: usize,
        vram_bytes: usize,
    },
}

impl RoutedExperts {
    #[inline]
    pub fn padded_inter(&self) -> usize {
        match self {
            Self::Exl3Resident(e) => e.view.inter,
            Self::Dense { padded_inter, .. } => *padded_inter,
        }
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Exl3Resident(e) => e.vram_bytes,
            Self::Dense { vram_bytes, .. } => *vram_bytes,
        }
    }
}

pub struct MoeWeights {
    /// `[E, H]` BF16 router weight (accepts F16/BF16/F32 on disk).
    pub gate_w: DeviceBuf,
    /// `[E]` FP32 e_score_correction_bias.
    pub gate_bias: DeviceBuf,
    pub routed: RoutedExperts,
    pub shared_up: Option<DenseWeight>,
    pub shared_down: Option<DenseWeight>,
    pub vram_bytes: usize,
}

pub struct MlpWeights {
    pub up_proj: DenseWeight,
    pub down_proj: DenseWeight,
    pub vram_bytes: usize,
}

pub enum MixerWeights {
    Mamba(MambaWeights),
    Moe(MoeWeights),
    Attention(AttnWeights),
    Mlp(MlpWeights),
}

pub struct LayerWeights {
    pub norm_w: DeviceBuf, // [H] BF16
    pub mixer: MixerWeights,
    pub vram_bytes: usize,
}

pub struct NemotronHWeights {
    pub embed: HostEmbedTable,
    pub layers: Vec<LayerWeights>,
    pub norm_f: DeviceBuf, // [H] BF16
    pub lm_head: DenseWeight,
    pub dense_mode: DenseMode,
    pub is_exl3: bool,
    pub all_experts_exl3: bool,
    pub max_in_proj_stride: usize,
    pub max_expert_inter: usize,
    pub max_shared_inter: usize,
    pub max_exl3_k: usize,
    pub source_content_digest: u64,
    pub vram_bytes: usize,
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub(crate) fn read_tensor_as_f32(st: &SafetensorsIndex, name: &str) -> Result<Vec<f32>> {
    let loc = st.get(name)?;
    let raw = st.read_vec(name)?;
    let out = match loc.dtype.as_str() {
        "F32" => raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        "BF16" => raw
            .chunks_exact(2)
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        "F16" => raw
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        other => return Err(format!("unsupported dtype '{other}' for tensor {name}").into()),
    };
    Ok(out)
}

pub(crate) fn read_tensor_as_bf16(st: &SafetensorsIndex, name: &str) -> Result<Vec<u16>> {
    let loc = st.get(name)?;
    let raw = st.read_vec(name)?;
    let out = match loc.dtype.as_str() {
        "BF16" => raw
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect(),
        "F32" => raw
            .chunks_exact(4)
            .map(|b| f32_to_bf16(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect(),
        "F16" => raw
            .chunks_exact(2)
            .map(|b| f32_to_bf16(f16_to_f32(u16::from_le_bytes([b[0], b[1]]))))
            .collect(),
        other => return Err(format!("unsupported dtype '{other}' for tensor {name}").into()),
    };
    Ok(out)
}

fn read_tensor_as_f16(st: &SafetensorsIndex, name: &str) -> Result<Vec<u16>> {
    let loc = st.get(name)?;
    if loc.dtype != "F16" {
        return Err(format!("expected F16 for {name}, got {}", loc.dtype).into());
    }
    let raw = st.read_vec(name)?;
    Ok(raw
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect())
}

pub(crate) fn upload_slice<T: Copy>(ctx: &Arc<CudaContext>, stream: &Stream, data: &[T]) -> Result<DeviceBuf> {
    let bytes = std::mem::size_of_val(data);
    let buf = ctx.alloc_device(bytes)?;
    if bytes > 0 {
        unsafe {
            stream.htod_async(buf.ptr(), data.as_ptr().cast(), bytes)?;
        }
        stream.synchronize()?;
    }
    Ok(buf)
}

fn upload_bytes(ctx: &Arc<CudaContext>, stream: &Stream, data: &[u8]) -> Result<DeviceBuf> {
    let buf = ctx.alloc_device(data.len())?;
    if !data.is_empty() {
        unsafe {
            stream.htod_async(buf.ptr(), data.as_ptr(), data.len())?;
        }
        stream.synchronize()?;
    }
    Ok(buf)
}

fn has_exl3_tensor(st: &SafetensorsIndex, base: &str) -> bool {
    st.tensors.contains_key(&format!("{base}.trellis"))
}

pub(crate) fn validate_exl3_mul1(
    st: &SafetensorsIndex,
    base: &str,
    expect_k: usize,
    expect_min_n: usize,
    expect_max_n: Option<usize>,
) -> Result<(usize, usize, i32)> {
    let mul1 = format!("{base}.mul1");
    if !st.tensors.contains_key(&mul1) {
        return Err(format!("EXL3 tensor {base} missing '.mul1' marker (only MUL1 codebook supported)").into());
    }
    let out_scales = format!("{base}.out_scales");
    if st.tensors.contains_key(&out_scales) {
        return Err(format!("EXL3 tensor {base} has unsupported '.out_scales'").into());
    }
    let tr = st.get(&format!("{base}.trellis"))?;
    let suh = st.get(&format!("{base}.suh"))?;
    let svh = st.get(&format!("{base}.svh"))?;
    if tr.shape.len() != 3 {
        return Err(format!("EXL3 trellis rank mismatch for {base}: {:?}", tr.shape).into());
    }
    let k = tr.shape[0].checked_mul(16).ok_or("EXL3 k overflow")?;
    let n = tr.shape[1].checked_mul(16).ok_or("EXL3 n overflow")?;
    if k == 0 || n == 0 || k % 128 != 0 || n % 128 != 0 {
        return Err(format!("EXL3 dims for {base} must be multiples of 128, got [{n}, {k}]").into());
    }
    if k != expect_k {
        return Err(format!("EXL3 K mismatch for {base}: got {k}, expected {expect_k}").into());
    }
    if n < expect_min_n || expect_max_n.is_some_and(|mx| n > mx) {
        return Err(format!(
            "EXL3 N mismatch for {base}: got {n}, expected >= {expect_min_n}"
        )
        .into());
    }
    if tr.shape[2] == 0 || tr.shape[2] % 8 != 0 {
        return Err(format!("EXL3 invalid trellis pack dim {} for {base}", tr.shape[2]).into());
    }
    let k2 = i32::try_from(tr.shape[2] / 8)?;
    if !(2..=16).contains(&k2) {
        return Err(format!("EXL3 unsupported k2={k2} for {base}").into());
    }
    let exp_tr = tr.shape[0] * tr.shape[1] * 16 * (k2 as usize);
    if tr.nbytes != exp_tr {
        return Err(format!(
            "EXL3 trellis bytes mismatch for {base}: got {}, expected {exp_tr}",
            tr.nbytes
        )
        .into());
    }
    if suh.dtype != "F16" || suh.shape != [k] || suh.nbytes != k * 2 {
        return Err(format!("EXL3 suh mismatch for {base}: {} {:?}", suh.dtype, suh.shape).into());
    }
    if svh.dtype != "F16" || svh.shape != [n] || svh.nbytes != n * 2 {
        return Err(format!("EXL3 svh mismatch for {base}: {} {:?}", svh.dtype, svh.shape).into());
    }
    Ok((n, k, k2))
}

pub(crate) fn load_exl3_dense(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    base: &str,
    expect_k: usize,
    expect_min_n: usize,
    exact_n: bool,
) -> Result<DenseWeight> {
    let (n, k, k2) = validate_exl3_mul1(
        st,
        base,
        expect_k,
        expect_min_n,
        exact_n.then_some(expect_min_n),
    )?;
    let tr_raw = st.read_vec(&format!("{base}.trellis"))?;
    let suh_raw = st.read_vec(&format!("{base}.suh"))?;
    let svh_raw = st.read_vec(&format!("{base}.svh"))?;
    let trellis = upload_bytes(ctx, stream, &tr_raw)?;
    let suh = upload_bytes(ctx, stream, &suh_raw)?;
    let svh = upload_bytes(ctx, stream, &svh_raw)?;
    Ok(DenseWeight::Exl3(Exl3Weight {
        trellis,
        suh,
        svh,
        n,
        k,
        k2,
        cb: Codebook::Mul1,
    }))
}

fn load_dense_weight(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    linear: &LinearKernels,
    st: &SafetensorsIndex,
    base: &str,
    mode: DenseMode,
    expect_k: usize,
    expect_min_n: usize,
    exact_n: bool,
) -> Result<DenseWeight> {
    if has_exl3_tensor(st, base) {
        return load_exl3_dense(ctx, stream, st, base, expect_k, expect_min_n, exact_n);
    }
    let w_name = format!("{base}.weight");
    let loc = st.get(&w_name)?;
    if loc.shape.len() != 2 || loc.shape[1] != expect_k {
        return Err(format!(
            "weight {w_name} shape mismatch: got {:?}, expected [N, {expect_k}]",
            loc.shape
        )
        .into());
    }
    let n = loc.shape[0];
    if n < expect_min_n || (exact_n && n != expect_min_n) {
        return Err(format!(
            "weight {w_name} out dim mismatch: got {n}, expected {} {expect_min_n}",
            if exact_n { "==" } else { ">=" }
        )
        .into());
    }
    let bf16 = read_tensor_as_bf16(st, &w_name)?;
    let dw = upload_slice(ctx, stream, &bf16)?;
    let w = match mode {
        DenseMode::Q4 if expect_k % 64 == 0 && n % 4 == 0 => {
            DenseWeight::Q4(linear.pack_bf16_to_q4(ctx, stream, dw.ptr(), n, expect_k)?)
        }
        DenseMode::Q3 if expect_k % 64 == 0 && n % 4 == 0 => {
            DenseWeight::Q3(linear.pack_bf16_to_q3(ctx, stream, dw.ptr(), n, expect_k)?)
        }
        _ => DenseWeight::Bf16 {
            buf: dw,
            n,
            k: expect_k,
        },
    };
    stream.synchronize()?;
    Ok(w)
}

fn load_exl3_resident_experts(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    st: &SafetensorsIndex,
    prefix: &str,
    cfg: &NemotronHConfig,
) -> Result<Exl3ResidentExperts> {
    let e_cnt = cfg.n_routed_experts;
    let h = cfg.hidden_size;
    let logical_inter = cfg.moe_intermediate_size;

    let mut padded_inter = 0usize;
    let mut k2_u_vec = Vec::with_capacity(e_cnt);
    let mut k2_d_vec = Vec::with_capacity(e_cnt);
    let mut up_sizes = Vec::with_capacity(e_cnt);
    let mut down_sizes = Vec::with_capacity(e_cnt);
    let mut up_slab_bytes = 0usize;
    let mut down_slab_bytes = 0usize;

    for e in 0..e_cnt {
        let up_base = format!("{prefix}.experts.{e}.up_proj");
        let dn_base = format!("{prefix}.experts.{e}.down_proj");
        let (n_u, _k_u, k2_u) = validate_exl3_mul1(st, &up_base, h, logical_inter, None)?;
        if !ALLOWED_GROUPED_K2.contains(&k2_u) {
            return Err(format!("EXL3 expert {up_base} k2={k2_u} not compiled in exl3_moe.cu").into());
        }
        if e == 0 {
            padded_inter = n_u;
        } else if n_u != padded_inter {
            return Err(format!(
                "inconsistent padded expert inter at {up_base}: {n_u} != {padded_inter}"
            )
            .into());
        }
        let (n_d, k_d, k2_d) = validate_exl3_mul1(st, &dn_base, padded_inter, h, Some(h))?;
        if n_d != h || k_d != padded_inter {
            return Err(format!("EXL3 expert {dn_base} shape mismatch").into());
        }
        if !ALLOWED_GROUPED_K2.contains(&k2_d) {
            return Err(format!("EXL3 expert {dn_base} k2={k2_d} not compiled in exl3_moe.cu").into());
        }
        let u_bytes = st.get(&format!("{up_base}.trellis"))?.nbytes;
        let d_bytes = st.get(&format!("{dn_base}.trellis"))?.nbytes;
        up_slab_bytes = up_slab_bytes
            .checked_add(u_bytes.next_multiple_of(256))
            .ok_or("up slab overflow")?;
        down_slab_bytes = down_slab_bytes
            .checked_add(d_bytes.next_multiple_of(256))
            .ok_or("down slab overflow")?;
        up_sizes.push(u_bytes);
        down_sizes.push(d_bytes);
        k2_u_vec.push(k2_u);
        k2_d_vec.push(k2_d);
    }

    let up_trellis = ctx.alloc_device(up_slab_bytes)?;
    let down_trellis = ctx.alloc_device(down_slab_bytes)?;
    let suh_u_buf = ctx.alloc_device(e_cnt * h * 2)?;
    let svh_u_buf = ctx.alloc_device(e_cnt * padded_inter * 2)?;
    let suh_d_buf = ctx.alloc_device(e_cnt * padded_inter * 2)?;
    let svh_d_buf = ctx.alloc_device(e_cnt * h * 2)?;

    let mut ut_ptrs = Vec::with_capacity(e_cnt);
    let mut dt_ptrs = Vec::with_capacity(e_cnt);
    let mut u_off = 0usize;
    let mut d_off = 0usize;
    let mut stage = Vec::<u8>::new();

    for e in 0..e_cnt {
        let up_base = format!("{prefix}.experts.{e}.up_proj");
        let dn_base = format!("{prefix}.experts.{e}.down_proj");

        let u_len = up_sizes[e];
        stage.resize(u_len, 0);
        st.read_into(&format!("{up_base}.trellis"), &mut stage)?;
        unsafe { stream.htod_async(up_trellis.at(u_off), stage.as_ptr(), u_len)?; }
        stream.synchronize()?;
        ut_ptrs.push(up_trellis.at(u_off));
        u_off += u_len.next_multiple_of(256);

        let d_len = down_sizes[e];
        stage.resize(d_len, 0);
        st.read_into(&format!("{dn_base}.trellis"), &mut stage)?;
        unsafe { stream.htod_async(down_trellis.at(d_off), stage.as_ptr(), d_len)?; }
        stream.synchronize()?;
        dt_ptrs.push(down_trellis.at(d_off));
        d_off += d_len.next_multiple_of(256);

        let upload_meta = |name: &str, dst: CuDevicePtr, expect_len: usize| -> Result<()> {
            let vals = read_tensor_as_f16(st, name)?;
            if vals.len() != expect_len {
                return Err(format!("EXL3 meta {name} len {} != {expect_len}", vals.len()).into());
            }
            unsafe { stream.htod_async(dst, vals.as_ptr().cast(), vals.len() * 2)?; }
            stream.synchronize()?;
            Ok(())
        };
        upload_meta(&format!("{up_base}.suh"), suh_u_buf.at(e * h * 2), h)?;
        upload_meta(&format!("{up_base}.svh"), svh_u_buf.at(e * padded_inter * 2), padded_inter)?;
        upload_meta(&format!("{dn_base}.suh"), suh_d_buf.at(e * padded_inter * 2), padded_inter)?;
        upload_meta(&format!("{dn_base}.svh"), svh_d_buf.at(e * h * 2), h)?;
    }

    let ut_ptrs_buf = upload_slice(ctx, stream, &ut_ptrs)?;
    let dt_ptrs_buf = upload_slice(ctx, stream, &dt_ptrs)?;
    let k2_u_buf = upload_slice(ctx, stream, &k2_u_vec)?;
    let k2_d_buf = upload_slice(ctx, stream, &k2_d_vec)?;

    let vram_bytes = up_trellis.len()
        + down_trellis.len()
        + suh_u_buf.len()
        + svh_u_buf.len()
        + suh_d_buf.len()
        + svh_d_buf.len()
        + ut_ptrs_buf.len()
        + dt_ptrs_buf.len()
        + k2_u_buf.len()
        + k2_d_buf.len();

    let view = Exl3ExpertsView {
        gt_ptrs: 0,
        ut_ptrs: ut_ptrs_buf.ptr(),
        dt_ptrs: dt_ptrs_buf.ptr(),
        k2_g: 0,
        k2_u: k2_u_buf.ptr(),
        k2_d: k2_d_buf.ptr(),
        suh_g: 0,
        suh_u: suh_u_buf.ptr(),
        svh_g: 0,
        svh_u: svh_u_buf.ptr(),
        suh_d: suh_d_buf.ptr(),
        svh_d: svh_d_buf.ptr(),
        experts: e_cnt,
        dims: h,
        inter: padded_inter,
        inters: None,
        swiglu_limit: 0.0,
        up_limit: 0.0,
        act_mode: 0,
        codebook: Codebook::Mul1,
    };

    Ok(Exl3ResidentExperts {
        _up_trellis: up_trellis,
        _down_trellis: down_trellis,
        _suh_u: suh_u_buf,
        _svh_u: svh_u_buf,
        _suh_d: suh_d_buf,
        _svh_d: svh_d_buf,
        _ut_ptrs: ut_ptrs_buf,
        _dt_ptrs: dt_ptrs_buf,
        _k2_u: k2_u_buf,
        _k2_d: k2_d_buf,
        view,
        logical_inter,
        vram_bytes,
    })
}

/// Fingerprint combining every loaded tensor's content digest (via `SafetensorsIndex::enable_content_digest`),
/// every shard's filesystem identity `(dev, ino, len, mtime, ctime)` + header digest (`shards_meta_digest`),
/// and deterministic tensor metadata.
fn compute_source_digest(st: &SafetensorsIndex) -> Result<u64> {
    let mut keys: Vec<&str> = st.tensors.keys().map(String::as_str).collect();
    keys.sort_unstable();
    let mut h = StreamingHasher::new();
    h.update(b"nemotron_h_st_v2");
    h.update(&st.content_digest().to_le_bytes());
    h.update(&st.shards_meta_digest()?.to_le_bytes());
    for k in keys {
        let loc = &st.tensors[k];
        h.update(&(k.len() as u64).to_le_bytes());
        h.update(k.as_bytes());
        h.update(loc.dtype.as_bytes());
        h.update(&(loc.nbytes as u64).to_le_bytes());
        for &d in &loc.shape {
            h.update(&(d as u64).to_le_bytes());
        }
    }
    Ok(h.finish())
}

pub fn checkpoint_has_exl3(st: &SafetensorsIndex) -> bool {
    st.tensors.keys().any(|k| k.ends_with(".trellis"))
}

pub fn validate_cpu_headers(cfg: &NemotronHConfig, st: &SafetensorsIndex) -> Result<()> {
    let emb = st.get("backbone.embeddings.weight")?;
    if emb.shape != [cfg.vocab_size, cfg.hidden_size] {
        return Err(format!(
            "backbone.embeddings.weight shape {:?} != [{}, {}]",
            emb.shape, cfg.vocab_size, cfg.hidden_size
        )
        .into());
    }
    let norm_f = st.get("backbone.norm_f.weight")?;
    if norm_f.shape != [cfg.hidden_size] {
        return Err(format!(
            "backbone.norm_f.weight shape {:?} != [{}]",
            norm_f.shape, cfg.hidden_size
        )
        .into());
    }
    if has_exl3_tensor(st, "lm_head") {
        validate_exl3_mul1(st, "lm_head", cfg.hidden_size, cfg.vocab_size, Some(cfg.vocab_size))?;
    } else if !cfg.tie_word_embeddings {
        let lh = st.get("lm_head.weight")?;
        if lh.shape != [cfg.vocab_size, cfg.hidden_size] {
            return Err(format!(
                "lm_head.weight shape {:?} != [{}, {}]",
                lh.shape, cfg.vocab_size, cfg.hidden_size
            )
            .into());
        }
    }

    let h = cfg.hidden_size;
    for (li, &kind) in cfg.layers.iter().enumerate() {
        let lp = format!("backbone.layers.{li}");
        let nw = st.get(&format!("{lp}.norm.weight"))?;
        if nw.shape != [h] {
            return Err(format!("{lp}.norm.weight shape {:?} != [{h}]", nw.shape).into());
        }
        let mp = format!("{lp}.mixer");
        match kind {
            BlockKind::Mamba { .. } => {
                if has_exl3_tensor(st, &format!("{mp}.in_proj")) {
                    validate_exl3_mul1(st, &format!("{mp}.in_proj"), h, cfg.mamba_proj_dim(), None)?;
                    validate_exl3_mul1(
                        st,
                        &format!("{mp}.out_proj"),
                        cfg.mamba_inner(),
                        h,
                        Some(h),
                    )?;
                } else {
                    let ip = st.get(&format!("{mp}.in_proj.weight"))?;
                    if ip.shape.len() != 2 || ip.shape[1] != h || ip.shape[0] < cfg.mamba_proj_dim() {
                        return Err(format!("{mp}.in_proj.weight shape {:?} invalid", ip.shape).into());
                    }
                    let op = st.get(&format!("{mp}.out_proj.weight"))?;
                    if op.shape != [h, cfg.mamba_inner()] {
                        return Err(format!("{mp}.out_proj.weight shape {:?} invalid", op.shape).into());
                    }
                }
                let cw = st.get(&format!("{mp}.conv1d.weight"))?;
                if cw.shape != [cfg.mamba_conv_dim(), 1, cfg.conv_kernel] {
                    return Err(format!("{mp}.conv1d.weight shape {:?} invalid", cw.shape).into());
                }
                if cfg.use_conv_bias {
                    let cb = st.get(&format!("{mp}.conv1d.bias"))?;
                    if cb.shape != [cfg.mamba_conv_dim()] {
                        return Err(format!("{mp}.conv1d.bias shape {:?} invalid", cb.shape).into());
                    }
                }
                for vec_name in ["A_log", "D", "dt_bias"] {
                    let v = st.get(&format!("{mp}.{vec_name}"))?;
                    if v.shape != [cfg.mamba_num_heads] {
                        return Err(format!("{mp}.{vec_name} shape {:?} invalid", v.shape).into());
                    }
                }
                let mn = st.get(&format!("{mp}.norm.weight"))?;
                if mn.shape != [cfg.mamba_inner()] {
                    return Err(format!("{mp}.norm.weight shape {:?} invalid", mn.shape).into());
                }
            }
            BlockKind::Attention { .. } => {
                for (name, exp_n, exp_k) in [
                    ("q_proj", cfg.attn_q_dim(), h),
                    ("k_proj", cfg.attn_kv_dim(), h),
                    ("v_proj", cfg.attn_kv_dim(), h),
                    ("o_proj", h, cfg.attn_q_dim()),
                ] {
                    let base = format!("{mp}.{name}");
                    if has_exl3_tensor(st, &base) {
                        validate_exl3_mul1(st, &base, exp_k, exp_n, Some(exp_n))?;
                    } else {
                        let w = st.get(&format!("{base}.weight"))?;
                        if w.shape != [exp_n, exp_k] {
                            return Err(format!("{base}.weight shape {:?} != [{exp_n}, {exp_k}]", w.shape).into());
                        }
                    }
                }
            }
            BlockKind::Moe => {
                let gw = st.get(&format!("{mp}.gate.weight"))?;
                if gw.shape != [cfg.n_routed_experts, h] {
                    return Err(format!("{mp}.gate.weight shape {:?} invalid", gw.shape).into());
                }
                let gb = st.get(&format!("{mp}.gate.e_score_correction_bias"))?;
                if gb.shape != [cfg.n_routed_experts] {
                    return Err(format!("{mp}.gate.e_score_correction_bias shape {:?} invalid", gb.shape).into());
                }
                let e0_up = format!("{mp}.experts.0.up_proj");
                if has_exl3_tensor(st, &e0_up) {
                    let (padded_inter, _, k2_u) =
                        validate_exl3_mul1(st, &e0_up, h, cfg.moe_intermediate_size, None)?;
                    if !ALLOWED_GROUPED_K2.contains(&k2_u) {
                        return Err(format!("EXL3 {e0_up} unsupported k2={k2_u}").into());
                    }
                    let (_, _, k2_d) = validate_exl3_mul1(
                        st,
                        &format!("{mp}.experts.0.down_proj"),
                        padded_inter,
                        h,
                        Some(h),
                    )?;
                    if !ALLOWED_GROUPED_K2.contains(&k2_d) {
                        return Err(format!("EXL3 {mp}.experts.0.down_proj unsupported k2={k2_d}").into());
                    }
                } else {
                    let u = st.get(&format!("{e0_up}.weight"))?;
                    if u.shape.len() != 2 || u.shape[1] != h || u.shape[0] < cfg.moe_intermediate_size {
                        return Err(format!("{e0_up}.weight shape {:?} invalid", u.shape).into());
                    }
                    let d = st.get(&format!("{mp}.experts.0.down_proj.weight"))?;
                    if d.shape != [h, u.shape[0]] {
                        return Err(format!("{mp}.experts.0.down_proj.weight shape {:?} invalid", d.shape).into());
                    }
                }
                if cfg.n_shared_experts == 1 {
                    let su = format!("{mp}.shared_experts.up_proj");
                    let sd = format!("{mp}.shared_experts.down_proj");
                    if has_exl3_tensor(st, &su) {
                        let (sn, _, _) = validate_exl3_mul1(
                            st,
                            &su,
                            h,
                            cfg.moe_shared_expert_intermediate_size,
                            None,
                        )?;
                        validate_exl3_mul1(st, &sd, sn, h, Some(h))?;
                    } else {
                        let sw = st.get(&format!("{su}.weight"))?;
                        if sw.shape.len() != 2
                            || sw.shape[1] != h
                            || sw.shape[0] < cfg.moe_shared_expert_intermediate_size
                        {
                            return Err(format!("{su}.weight shape {:?} invalid", sw.shape).into());
                        }
                        let dw = st.get(&format!("{sd}.weight"))?;
                        if dw.shape != [h, sw.shape[0]] {
                            return Err(format!("{sd}.weight shape {:?} invalid", dw.shape).into());
                        }
                    }
                }
            }
            BlockKind::Mlp => {
                let up = format!("{mp}.up_proj");
                let dn = format!("{mp}.down_proj");
                if has_exl3_tensor(st, &up) {
                    let (n, _, _) = validate_exl3_mul1(st, &up, h, cfg.intermediate_size, None)?;
                    validate_exl3_mul1(st, &dn, n, h, Some(h))?;
                } else {
                    let uw = st.get(&format!("{up}.weight"))?;
                    if uw.shape.len() != 2 || uw.shape[1] != h || uw.shape[0] < cfg.intermediate_size {
                        return Err(format!("{up}.weight shape {:?} invalid", uw.shape).into());
                    }
                    let dw = st.get(&format!("{dn}.weight"))?;
                    if dw.shape != [h, uw.shape[0]] {
                        return Err(format!("{dn}.weight shape {:?} invalid", dw.shape).into());
                    }
                }
            }
        }
    }
    Ok(())
}

impl NemotronHWeights {
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        linear: &LinearKernels,
        cfg: &NemotronHConfig,
        st: &mut SafetensorsIndex,
        mode: DenseMode,
    ) -> Result<Self> {
        st.enable_content_digest();
        validate_cpu_headers(cfg, st)?;
        let is_exl3 = checkpoint_has_exl3(st);
        let h = cfg.hidden_size;

        let embed = HostEmbedTable::load(st, "backbone.embeddings.weight", cfg.vocab_size, h)?;
        let mut vram_bytes = 0usize;
        let mut max_in_proj_stride = cfg.mamba_proj_dim();
        let mut max_expert_inter = cfg.moe_intermediate_size;
        let mut max_shared_inter = cfg.moe_shared_expert_intermediate_size.max(cfg.intermediate_size);
        let mut max_exl3_k = h;
        let mut all_experts_exl3 = true;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (li, &kind) in cfg.layers.iter().enumerate() {
            let lp = format!("backbone.layers.{li}");
            let norm_v = read_tensor_as_bf16(st, &format!("{lp}.norm.weight"))?;
            let norm_w = upload_slice(ctx, stream, &norm_v)?;
            let mut lbytes = norm_w.len();
            let mp = format!("{lp}.mixer");

            let mixer = match kind {
                BlockKind::Mamba { .. } => {
                    let in_proj = load_dense_weight(
                        ctx,
                        stream,
                        linear,
                        st,
                        &format!("{mp}.in_proj"),
                        mode,
                        h,
                        cfg.mamba_proj_dim(),
                        false,
                    )?;
                    let out_proj = load_dense_weight(
                        ctx,
                        stream,
                        linear,
                        st,
                        &format!("{mp}.out_proj"),
                        mode,
                        cfg.mamba_inner(),
                        h,
                        true,
                    )?;
                    max_in_proj_stride = max_in_proj_stride.max(in_proj.n());
                    if matches!(out_proj, DenseWeight::Exl3(_)) {
                        max_exl3_k = max_exl3_k.max(out_proj.k());
                    }
                    let cw_v = read_tensor_as_f32(st, &format!("{mp}.conv1d.weight"))?;
                    let cb_v = if cfg.use_conv_bias {
                        read_tensor_as_f32(st, &format!("{mp}.conv1d.bias"))?
                    } else {
                        vec![0.0f32; cfg.mamba_conv_dim()]
                    };
                    let a_log_v = read_tensor_as_f32(st, &format!("{mp}.A_log"))?;
                    let d_v = read_tensor_as_f32(st, &format!("{mp}.D"))?;
                    let dt_bias_v = read_tensor_as_f32(st, &format!("{mp}.dt_bias"))?;
                    let mn_v = read_tensor_as_f32(st, &format!("{mp}.norm.weight"))?;

                    let conv_w = upload_slice(ctx, stream, &cw_v)?;
                    let conv_bias = upload_slice(ctx, stream, &cb_v)?;
                    let a_log = upload_slice(ctx, stream, &a_log_v)?;
                    let d = upload_slice(ctx, stream, &d_v)?;
                    let dt_bias = upload_slice(ctx, stream, &dt_bias_v)?;
                    let norm_mw = upload_slice(ctx, stream, &mn_v)?;
                    let bytes = in_proj.vram_bytes()
                        + out_proj.vram_bytes()
                        + conv_w.len()
                        + conv_bias.len()
                        + a_log.len()
                        + d.len()
                        + dt_bias.len()
                        + norm_mw.len();
                    lbytes += bytes;
                    MixerWeights::Mamba(MambaWeights {
                        in_proj,
                        out_proj,
                        conv_w,
                        conv_bias,
                        a_log,
                        d,
                        dt_bias,
                        norm_w: norm_mw,
                        vram_bytes: bytes,
                    })
                }
                BlockKind::Attention { .. } => {
                    let q_proj = load_dense_weight(
                        ctx,
                        stream,
                        linear,
                        st,
                        &format!("{mp}.q_proj"),
                        mode,
                        h,
                        cfg.attn_q_dim(),
                        true,
                    )?;
                    let k_proj = load_dense_weight(
                        ctx,
                        stream,
                        linear,
                        st,
                        &format!("{mp}.k_proj"),
                        mode,
                        h,
                        cfg.attn_kv_dim(),
                        true,
                    )?;
                    let v_proj = load_dense_weight(
                        ctx,
                        stream,
                        linear,
                        st,
                        &format!("{mp}.v_proj"),
                        mode,
                        h,
                        cfg.attn_kv_dim(),
                        true,
                    )?;
                    let o_proj = load_dense_weight(
                        ctx,
                        stream,
                        linear,
                        st,
                        &format!("{mp}.o_proj"),
                        mode,
                        cfg.attn_q_dim(),
                        h,
                        true,
                    )?;
                    if matches!(o_proj, DenseWeight::Exl3(_)) {
                        max_exl3_k = max_exl3_k.max(o_proj.k());
                    }
                    let bytes = q_proj.vram_bytes()
                        + k_proj.vram_bytes()
                        + v_proj.vram_bytes()
                        + o_proj.vram_bytes();
                    lbytes += bytes;
                    MixerWeights::Attention(AttnWeights {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        vram_bytes: bytes,
                    })
                }
                BlockKind::Moe => {
                    // Accept F16, BF16, or F32 router gate weights cleanly -> BF16 on GPU.
                    let gw_v = read_tensor_as_bf16(st, &format!("{mp}.gate.weight"))?;
                    let gate_w = upload_slice(ctx, stream, &gw_v)?;
                    let gb_v =
                        read_tensor_as_f32(st, &format!("{mp}.gate.e_score_correction_bias"))?;
                    let gate_bias = upload_slice(ctx, stream, &gb_v)?;

                    let routed = if has_exl3_tensor(st, &format!("{mp}.experts.0.up_proj")) {
                        let ex = load_exl3_resident_experts(ctx, stream, st, &mp, cfg)?;
                        max_expert_inter = max_expert_inter.max(ex.view.inter);
                        RoutedExperts::Exl3Resident(ex)
                    } else {
                        all_experts_exl3 = false;
                        let mut up = Vec::with_capacity(cfg.n_routed_experts);
                        let mut down = Vec::with_capacity(cfg.n_routed_experts);
                        let mut padded_inter = 0usize;
                        let mut rbytes = 0usize;
                        for e in 0..cfg.n_routed_experts {
                            let uw = load_dense_weight(
                                ctx,
                                stream,
                                linear,
                                st,
                                &format!("{mp}.experts.{e}.up_proj"),
                                mode,
                                h,
                                cfg.moe_intermediate_size,
                                false,
                            )?;
                            if e == 0 {
                                padded_inter = uw.n();
                            } else if uw.n() != padded_inter {
                                return Err(format!("inconsistent expert inter at layer {li} expert {e}").into());
                            }
                            let dw = load_dense_weight(
                                ctx,
                                stream,
                                linear,
                                st,
                                &format!("{mp}.experts.{e}.down_proj"),
                                mode,
                                padded_inter,
                                h,
                                true,
                            )?;
                            rbytes += uw.vram_bytes() + dw.vram_bytes();
                            up.push(uw);
                            down.push(dw);
                        }
                        max_expert_inter = max_expert_inter.max(padded_inter);
                        RoutedExperts::Dense {
                            up,
                            down,
                            logical_inter: cfg.moe_intermediate_size,
                            padded_inter,
                            vram_bytes: rbytes,
                        }
                    };

                    let (shared_up, shared_down) = if cfg.n_shared_experts == 1 {
                        let su = load_dense_weight(
                            ctx,
                            stream,
                            linear,
                            st,
                            &format!("{mp}.shared_experts.up_proj"),
                            mode,
                            h,
                            cfg.moe_shared_expert_intermediate_size,
                            false,
                        )?;
                        let sd = load_dense_weight(
                            ctx,
                            stream,
                            linear,
                            st,
                            &format!("{mp}.shared_experts.down_proj"),
                            mode,
                            su.n(),
                            h,
                            true,
                        )?;
                        max_shared_inter = max_shared_inter.max(su.n());
                        if matches!(sd, DenseWeight::Exl3(_)) {
                            max_exl3_k = max_exl3_k.max(sd.k());
                        }
                        (Some(su), Some(sd))
                    } else {
                        (None, None)
                    };

                    let bytes = gate_w.len()
                        + gate_bias.len()
                        + routed.vram_bytes()
                        + shared_up.as_ref().map_or(0, DenseWeight::vram_bytes)
                        + shared_down.as_ref().map_or(0, DenseWeight::vram_bytes);
                    lbytes += bytes;
                    MixerWeights::Moe(MoeWeights {
                        gate_w,
                        gate_bias,
                        routed,
                        shared_up,
                        shared_down,
                        vram_bytes: bytes,
                    })
                }
                BlockKind::Mlp => {
                    let up_proj = load_dense_weight(
                        ctx,
                        stream,
                        linear,
                        st,
                        &format!("{mp}.up_proj"),
                        mode,
                        h,
                        cfg.intermediate_size,
                        false,
                    )?;
                    let down_proj = load_dense_weight(
                        ctx,
                        stream,
                        linear,
                        st,
                        &format!("{mp}.down_proj"),
                        mode,
                        up_proj.n(),
                        h,
                        true,
                    )?;
                    max_shared_inter = max_shared_inter.max(up_proj.n());
                    if matches!(down_proj, DenseWeight::Exl3(_)) {
                        max_exl3_k = max_exl3_k.max(down_proj.k());
                    }
                    let bytes = up_proj.vram_bytes() + down_proj.vram_bytes();
                    lbytes += bytes;
                    MixerWeights::Mlp(MlpWeights {
                        up_proj,
                        down_proj,
                        vram_bytes: bytes,
                    })
                }
            };
            vram_bytes += lbytes;
            layers.push(LayerWeights {
                norm_w,
                mixer,
                vram_bytes: lbytes,
            });
        }

        let norm_f_v = read_tensor_as_bf16(st, "backbone.norm_f.weight")?;
        let norm_f = upload_slice(ctx, stream, &norm_f_v)?;
        let lm_head = if has_exl3_tensor(st, "lm_head") || !cfg.tie_word_embeddings {
            load_dense_weight(
                ctx,
                stream,
                linear,
                st,
                "lm_head",
                mode,
                h,
                cfg.vocab_size,
                true,
            )?
        } else {
            let buf = upload_slice(ctx, stream, &embed.data)?;
            DenseWeight::Bf16 {
                buf,
                n: cfg.vocab_size,
                k: h,
            }
        };
        vram_bytes += norm_f.len() + lm_head.vram_bytes();

        let source_content_digest = compute_source_digest(st)?;
        Ok(Self {
            embed,
            layers,
            norm_f,
            lm_head,
            dense_mode: mode,
            is_exl3,
            all_experts_exl3,
            max_in_proj_stride,
            max_expert_inter,
            max_shared_inter,
            max_exl3_k,
            source_content_digest,
            vram_bytes,
        })
    }

    pub fn has_any_exl3_dense(&self) -> bool {
        if matches!(self.lm_head, DenseWeight::Exl3(_)) {
            return true;
        }
        self.layers.iter().any(|l| match &l.mixer {
            MixerWeights::Mamba(m) => {
                matches!(m.in_proj, DenseWeight::Exl3(_))
                    || matches!(m.out_proj, DenseWeight::Exl3(_))
            }
            MixerWeights::Attention(a) => {
                matches!(a.q_proj, DenseWeight::Exl3(_))
                    || matches!(a.k_proj, DenseWeight::Exl3(_))
                    || matches!(a.v_proj, DenseWeight::Exl3(_))
                    || matches!(a.o_proj, DenseWeight::Exl3(_))
            }
            MixerWeights::Moe(m) => {
                m.shared_up
                    .as_ref()
                    .is_some_and(|w| matches!(w, DenseWeight::Exl3(_)))
                    || m.shared_down
                        .as_ref()
                        .is_some_and(|w| matches!(w, DenseWeight::Exl3(_)))
            }
            MixerWeights::Mlp(m) => {
                matches!(m.up_proj, DenseWeight::Exl3(_))
                    || matches!(m.down_proj, DenseWeight::Exl3(_))
            }
        })
    }

    pub fn has_any_exl3_moe(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(&l.mixer, MixerWeights::Moe(m) if matches!(m.routed, RoutedExperts::Exl3Resident(_))))
    }
}
