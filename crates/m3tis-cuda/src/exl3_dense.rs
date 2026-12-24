//! Clean-room Rust host wrappers for M3TiS `sm_86` Direct `cp.async` EXL3 Dense kernels (`exl3_dense.cu`).
//!
//! Executes `Y[rows, N] = X[rows, K] @ W_exl3^T` directly on native EXL3 trellis weights in VRAM
//! (MCG & MUL1 codebooks, `1b..8b`, `K % 128 == 0`, `N % 128 == 0`), avoiding cold EXL3->BF16->Q4
//! startup repacking, preserving full trellis fidelity, and saving 11% VRAM/HBM at 4.00 bpw vs Q4.

use crate::exl3::{Codebook, InputDType};
use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, DeviceBuf, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const EXL3_DENSE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/exl3_dense.cubin"));

/// Two planes of the widest singleton output (12,288 / 128 segments each).
const FUSED_COUNTERS: usize = 2 * 96;
/// `FUSED_X` in exl3_dense.cu: the largest chunk-aligned K range one split may rotate.
const FUSED_X: usize = 1536;

/// Fused singleton launches are bit-identical to rot_in + m1 + reduce_svh;
/// `M3TIS_DENSE_FUSED=0` restores the three-launch path for comparison.
fn fused_singleton() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_DENSE_FUSED").map_or(true, |v| v != "0"))
}

/// Inputs one split of a fused singleton launch rotates (whole 128-wide chunks).
fn fused_range(k: usize, sk: usize) -> usize {
    let per = k / sk;
    (0..sk).map(|s| (s * per + per).div_ceil(128) * 128 - s * per / 128 * 128).max().unwrap_or(0)
}

/// The fused singleton kernels read the input with 16-byte vector loads.
fn fused_input(x: CuDevicePtr) -> bool {
    x % 16 == 0
}

/// `M1F_MAX_PROJ` in exl3_dense.cu.
pub const M1F_MAX_PROJ: usize = 4;

/// `M1fProj` in exl3_dense.cu.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct M1fProj {
    trellis: CuDevicePtr,
    suh: CuDevicePtr,
    svh: CuDevicePtr,
    partial: CuDevicePtr,
    out: CuDevicePtr,
    counters: CuDevicePtr,
    n: i32,
    sk: i32,
    out_dtype: i32,
    blocks: i32,
}

/// `M1fMulti` in exl3_dense.cu, passed by value.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct M1fMulti {
    p: [M1fProj; M1F_MAX_PROJ],
    count: i32,
    small: M1fSmall,
}

/// `M1fSmall` in exl3_dense.cu.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct M1fSmall {
    first: CuDevicePtr,
    second: CuDevicePtr,
    out_first: CuDevicePtr,
    out_second: CuDevicePtr,
    channels: i32,
    blocks: i32,
}

/// FP16 dot products of a 2,560-wide F32 input with pre-permuted weights (`q4_small_projections`
/// layout, one warp per output) that [`Exl3DenseKernels::linear_multi`] can run in its launch.
pub struct SmallProjections {
    pub weights: [CuDevicePtr; 2],
    pub outputs: [CuDevicePtr; 2],
    pub channels: usize,
}

/// Native EXL3 dense linear weight resident on GPU (`[N, K]`, `K % 128 == 0`, `N % 128 == 0`).
pub struct Exl3Weight {
    pub trellis: DeviceBuf, // [K/16, N/16, 4*k2] u32
    pub suh: DeviceBuf,     // [K] fp16
    pub svh: DeviceBuf,     // [N] fp16
    pub n: usize,
    pub k: usize,
    pub k2: i32, // twice the bitrate, 2..=16
    pub cb: Codebook,
}

impl Exl3Weight {
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.trellis.len() + self.suh.len() + self.svh.len()
    }
}

/// Reusable GPU scratch for [`Exl3DenseKernels::linear_exl3`] (~10 MiB total VRAM).
pub struct Exl3DenseScratch {
    pub x_hat: DeviceBuf,  // [max_rows, max_k] fp16
    pub z_part: DeviceBuf, // [max_z_elems] fp32 (split-K partials for decode & prefill sk > 1)
    /// Segment arrival counters for the fused singleton kernels, zero between launches.
    pub counters: DeviceBuf, // [FUSED_COUNTERS] u32
    pub max_rows: usize,
    pub max_k: usize,
    pub max_z_elems: usize,
}

impl Exl3DenseScratch {
    /// Allocate scratch sized for `max_rows` (e.g. `64`), `max_k` (e.g. `17408`), and split-K
    /// partial buffer `16 * 32 * 8192` floats (16.0 MiB, covers `m <= 64` up to `N <= 16384` at
    /// `sk = 4` and `N <= 32768` at `sk = 2` for packed 64-row One-Pass SoloSpec & wide prefill).
    pub fn alloc(ctx: &Arc<CudaContext>, max_rows: usize, max_k: usize) -> Result<Self> {
        let max_rows = max_rows.max(8);
        let max_k = max_k.max(128);
        let max_z_elems = 16 * 32 * 8_192;
        let counters = ctx.alloc_device(FUSED_COUNTERS * 4)?;
        let stream = ctx.stream()?;
        stream.memset_d32_async(counters.ptr(), 0, FUSED_COUNTERS)?;
        stream.synchronize()?;
        Ok(Self {
            x_hat: ctx.alloc_device(max_rows * max_k * 2)?,
            z_part: ctx.alloc_device(max_z_elems * 4)?,
            counters,
            max_rows,
            max_k,
            max_z_elems,
        })
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.x_hat.len() + self.z_part.len()
    }
}

pub struct Exl3DenseKernels {
    _module: CudaModule,
    rot_in: CudaFunction,
    reduce_svh: CudaFunction,
    // Indexed by [codebook][k2 - 2].
    m8: [Vec<CudaFunction>; 2],
    m1_k12_mul1: CudaFunction,
    m1_k14_mul1: CudaFunction,
    m1f_k12_mul1: CudaFunction,
    m1f_k14_mul1: CudaFunction,
    multi_m1f: CudaFunction,
    multi_m1f_k14: CudaFunction,
    pair_m1f: CudaFunction,
    pair_m1f_k14: CudaFunction,
    pair_rotate: CudaFunction,
    pair_mul1: CudaFunction,
    pair_mul1_k14: CudaFunction,
    pair_reduce: CudaFunction,
    pf: [Vec<CudaFunction>; 2],
    pf64: [Vec<CudaFunction>; 2],
}

impl Exl3DenseKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(EXL3_DENSE_CUBIN)?;
        let rot_in = module.function("m3tis_exl3_dense_rot_in")?;
        let reduce_svh = module.function("m3tis_exl3_dense_reduce_svh")?;

        let load_set = |prefix: &str, cb_id: u32| -> Result<Vec<CudaFunction>> {
            (2..=16)
                .map(|k2| module.function(&format!("{prefix}_k{k2}_cb{cb_id}")))
                .collect()
        };

        let m8 = [
            load_set("m3tis_exl3_dense_m8", 1)?,
            load_set("m3tis_exl3_dense_m8", 2)?,
        ];
        let pf = [
            load_set("m3tis_exl3_dense_pf", 1)?,
            load_set("m3tis_exl3_dense_pf", 2)?,
        ];
        let pf64 = [
            load_set("m3tis_exl3_dense_pf64", 1)?,
            load_set("m3tis_exl3_dense_pf64", 2)?,
        ];
        let m1_k12_mul1 = module.function("m3tis_exl3_dense_m1_k12_cb2")?;
        let m1_k14_mul1 = module.function("m3tis_exl3_dense_m1_k14_cb2")?;
        Ok(Self {
            m1f_k12_mul1: module.function("m3tis_exl3_dense_m1f_k12_cb2")?,
            m1f_k14_mul1: module.function("m3tis_exl3_dense_m1f_k14_cb2")?,
            multi_m1f: module.function("m3tis_exl3_multi_m1f")?,
            multi_m1f_k14: module.function("m3tis_exl3_multi_m1f_k14")?,
            pair_m1f: module.function("m3tis_exl3_pair_m1f")?,
            pair_m1f_k14: module.function("m3tis_exl3_pair_m1f_k14")?,
            pair_rotate: module.function("m3tis_exl3_pair_rotate")?,
            pair_mul1: module.function("m3tis_exl3_pair_mul1")?,
            pair_mul1_k14: module.function("m3tis_exl3_pair_mul1_k14")?,
            pair_reduce: module.function("m3tis_exl3_pair_reduce")?,
            _module: module,
            m1_k12_mul1,
            m1_k14_mul1,
            rot_in,
            reduce_svh,
            m8,
            pf,
            pf64,
        })
    }

    /// Deterministic split-K factor for `rows <= 8`, depending ONLY on `(n, k)` (never `rows`)
    /// so `rows = 1` serial and `rows = 2..=8` speculative verify are bit-exact identical.
    #[inline]
    pub fn choose_split_k(n: usize, k: usize, max_z_elems: usize) -> usize {
        let n_blocks = n / 128;
        if n_blocks >= 128 {
            return 1;
        }
        let k_groups = k / 64; // K % 128 == 0 -> k_groups >= 2 and even
        for &cand in &[8usize, 4, 2] {
            if k_groups % cand == 0
                && n_blocks * cand <= 256
                && cand.saturating_mul(8).saturating_mul(n) <= max_z_elems
            {
                return cand;
            }
        }
        1
    }

    /// Deterministic split-K factor for `rows > 8` (`M_TILE = 32` or `64`) to saturate GPU SMs
    /// when `(N / 128) * ceil(rows / m_tile)` is small.
    #[inline]
    pub fn choose_pf_split_k(n: usize, k: usize, rows: usize, max_z_elems: usize) -> usize {
        Self::choose_pf_split_k_tiled(n, k, rows, if rows > 32 { 64 } else { 32 }, max_z_elems)
    }

    #[inline]
    fn choose_pf_split_k_tiled(
        n: usize,
        k: usize,
        rows: usize,
        m_tile: usize,
        max_z_elems: usize,
    ) -> usize {
        let n_blocks = n / 128;
        let m_tiles = rows.div_ceil(m_tile);
        let base_ctas = n_blocks.saturating_mul(m_tiles);
        if base_ctas >= 164 {
            return 1;
        }
        let n_kt = k / 16; // K % 128 == 0 -> multiple of 8
        for &cand in &[8usize, 4, 2] {
            if n_kt % cand == 0
                && n_kt / cand >= 8
                && base_ctas.saturating_mul(cand) <= 328
                && cand.saturating_mul(rows).saturating_mul(n) <= max_z_elems
            {
                return cand;
            }
        }
        1
    }

    /// Use the narrower singleton kernel only for measured split-K Qwen4 shapes.
    fn singleton(w: &Exl3Weight, scratch: &Exl3DenseScratch) -> bool {
        Self::choose_split_k(w.n, w.k, scratch.max_z_elems) > 1
            && w.cb == Codebook::Mul1
            && matches!(w.k2, 12 | 14)
            && matches!(
                (w.k, w.n),
                (2560, 512 | 640 | 6144 | 10240 | 12288)
                    | (640 | 6144, 2560)
                    | (2048, 512 | 640 | 4096 | 8192)
                    | (512 | 4096, 2048)
            )
    }

    /// Whether [`Self::linear_multi`] can put `w` in its fused launch (input alignment aside):
    /// the [`Self::singleton`] shapes plus Ornith / Qwen3.5-122B (K = 3072, 8192 and 1024),
    /// which keep the 128-column kernels when they do not fuse.
    pub fn fuses(w: &Exl3Weight, scratch: &Exl3DenseScratch) -> bool {
        let sk = Self::choose_split_k(w.n, w.k, scratch.max_z_elems);
        let ornith = sk > 1
            && w.cb == Codebook::Mul1
            && matches!(w.k2, 12 | 14)
            && matches!((w.k, w.n), (3072, 512 | 1024 | 8192 | 12288) | (1024 | 8192, 3072));
        fused_singleton()
            && (ornith || Self::singleton(w, scratch))
            && fused_range(w.k, sk) <= FUSED_X
            && w.n / 128 <= FUSED_COUNTERS
    }

    /// [`Self::fuses`] for a launch of one projection. Ornith's 8,192-wide `z` only gains from
    /// sharing a launch: alone it takes 32.5 us fused against 30.6 us in three launches.
    fn fuses_alone(w: &Exl3Weight, scratch: &Exl3DenseScratch) -> bool {
        (w.k, w.n) != (3072, 8192) && Self::fuses(w, scratch)
    }

    #[inline]
    fn kernel_idx(k2: i32, cb: Codebook) -> (usize, usize) {
        assert!(
            (2..=16).contains(&k2),
            "unsupported EXL3 k2={k2} (expected 2..=16)"
        );
        let cb_idx = match cb {
            Codebook::Mcg => 0,
            Codebook::Mul1 => 1,
        };
        let b_idx = (k2 - 2) as usize;
        (cb_idx, b_idx)
    }

    /// Compute `Y[rows, N] = X[rows, K] @ W_exl3[N, K]^T` directly on GPU into BF16 or FP32 output.
    /// Supports arbitrary `rows` (chunking automatically when `rows > scratch.max_rows`) and arbitrary
    /// `x_stride` / `out_stride` (enabling zero-copy multi-projection writes into stacked outputs).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_exl3(
        &self,
        stream: &Stream,
        scratch: &Exl3DenseScratch,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        w: &Exl3Weight,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> Result<()> {
        let output = if out_f32 { InputDType::F32 } else { InputDType::Bf16 };
        self.linear_exl3_typed(
            stream, scratch, x_ptr, x_stride, InputDType::Bf16, w, out_ptr, out_stride, rows, output,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_exl3_typed(
        &self,
        stream: &Stream,
        scratch: &Exl3DenseScratch,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        dtype: InputDType,
        w: &Exl3Weight,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        output: InputDType,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(
            w.n > 0 && w.n % 128 == 0 && w.k > 0 && w.k % 128 == 0,
            "EXL3 dense requires N%128==0 and K%128==0 (got N={}, K={})",
            w.n,
            w.k
        );
        assert!(
            w.k <= scratch.max_k,
            "EXL3 dense K={} exceeds scratch max_k={}",
            w.k,
            scratch.max_k
        );

        let out_elem_bytes: usize = if output == InputDType::F32 { 4 } else { 2 };
        let mut r_off = 0usize;
        while r_off < rows {
            let chunk = (rows - r_off).min(scratch.max_rows);
            let x_bytes = if dtype == InputDType::F32 { 4 } else { 2 };
            let x_sub = x_ptr + (r_off * x_stride * x_bytes) as u64;
            let out_sub = out_ptr + (r_off * out_stride * out_elem_bytes) as u64;
            self.linear_exl3_chunk(
                stream, scratch, x_sub, x_stride, dtype, w, out_sub, out_stride, chunk, output,
            )?;
            r_off += chunk;
        }
        Ok(())
    }

    /// Two contiguous projections of an FP32 input, as used by shared gate/up and
    /// attention K/V. Other checkpoints and shapes keep their ordinary dense path.
    pub fn linear_pair(
        &self, stream: &Stream, scratch: &Exl3DenseScratch, mut input: CuDevicePtr,
        weights: [&Exl3Weight; 2], mut outputs: [CuDevicePtr; 2], rows: usize, output: InputDType,
    ) -> Result<()> {
        let [a, b] = weights;
        let splits = Self::choose_split_k(a.n, a.k, scratch.max_z_elems);
        let pair_shape = matches!((a.k, a.n), (2560, 512 | 640) | (2048, 512));
        if rows == 0 || !pair_shape || a.n != b.n || a.k != b.k || a.k2 != b.k2
            || !matches!(a.k2, 12 | 14) || a.cb != Codebook::Mul1 || b.cb != Codebook::Mul1
            || splits <= 1 || rows > scratch.max_rows
            || 2 * rows * a.k * 2 > scratch.x_hat.len()
            || (rows <= 8 && 2 * rows * a.n * splits > scratch.max_z_elems)
        {
            for (weight, dst) in weights.into_iter().zip(outputs) {
                self.linear_exl3_typed(stream, scratch, input, weight.k, InputDType::F32,
                    weight, dst, weight.n, rows, output)?;
            }
            return Ok(());
        }
        let mut rotated = scratch.x_hat.ptr();
        let mut partial = scratch.z_part.ptr();
        let mut su = [a.suh.ptr(), b.suh.ptr()];
        let mut sv = [a.svh.ptr(), b.svh.ptr()];
        let mut tr = [a.trellis.ptr(), b.trellis.ptr()];
        let (mut row_count, mut n, mut k) = (rows as i32, a.n as i32, a.k as i32);
        let mut split_count = splits as i32;
        let mut source_type = InputDType::F32 as i32;
        let mut dest_type = output as i32;
        let mut rotate_args = [(&raw mut input).cast(), (&raw mut su[0]).cast(), (&raw mut su[1]).cast(),
            (&raw mut rotated).cast(), (&raw mut row_count).cast(), (&raw mut k).cast(), (&raw mut source_type).cast()];
        let mut mul_args = [(&raw mut rotated).cast(), (&raw mut tr[0]).cast(), (&raw mut tr[1]).cast(),
            (&raw mut sv[0]).cast(), (&raw mut sv[1]).cast(), (&raw mut partial).cast(),
            (&raw mut outputs[0]).cast(), (&raw mut outputs[1]).cast(), (&raw mut row_count).cast(),
            (&raw mut n).cast(), (&raw mut k).cast(), (&raw mut split_count).cast(), (&raw mut dest_type).cast()];
        let mut reduce_args = [(&raw mut partial).cast(), (&raw mut sv[0]).cast(), (&raw mut sv[1]).cast(),
            (&raw mut outputs[0]).cast(), (&raw mut outputs[1]).cast(), (&raw mut row_count).cast(),
            (&raw mut n).cast(), (&raw mut split_count).cast(), (&raw mut dest_type).cast()];
        if rows == 1 && fused_singleton() && fused_input(input) && fused_range(a.k, splits) <= FUSED_X
            && 2 * a.n / 128 <= FUSED_COUNTERS {
            let mut counters = scratch.counters.ptr();
            let mut args = [(&raw mut input).cast(), (&raw mut source_type).cast(), (&raw mut su[0]).cast(),
                (&raw mut su[1]).cast(), (&raw mut tr[0]).cast(), (&raw mut tr[1]).cast(),
                (&raw mut sv[0]).cast(), (&raw mut sv[1]).cast(), (&raw mut partial).cast(),
                (&raw mut outputs[0]).cast(), (&raw mut outputs[1]).cast(), (&raw mut counters).cast(),
                (&raw mut n).cast(), (&raw mut k).cast(), (&raw mut split_count).cast(), (&raw mut dest_type).cast()];
            let kernel = if a.k2 == 14 { &self.pair_m1f_k14 } else { &self.pair_m1f };
            return unsafe {
                kernel.launch(((a.n / 32) as u32, splits as u32, 2), (128, 1, 1), 0, stream, &mut args)
            };
        }
        let cols = if rows == 1 { 32 } else { 128 };
        let groups = if rows <= 8 { splits } else { rows.div_ceil(32) };
        let pair_mul = if a.k2 == 14 { &self.pair_mul1_k14 } else { &self.pair_mul1 };
        unsafe {
            self.pair_rotate.launch(((a.k / 128) as u32, rows as u32, 2), (32, 1, 1), 0, stream, &mut rotate_args)?;
            pair_mul.launch(((a.n / cols) as u32, groups as u32, 2), (128, 1, 1), 0, stream, &mut mul_args)?;
            if rows <= 8 {
                self.pair_reduce.launch(((a.n / 128) as u32, rows as u32, 2), (32, 1, 1), 0, stream, &mut reduce_args)?;
            }
        }
        Ok(())
    }

    /// Singleton projections of one input in one launch (GDN qkv + z, attention q + k + v),
    /// bit-identical to one [`Self::linear_exl3_typed`] per weight, which it falls back to when
    /// a weight, the input or the scratch does not fit the fused singleton kernel.
    /// `small` (F32 input of width 2,048 or 2,560) joins the launch when it fits; returns whether
    /// it ran, so the caller runs it separately otherwise.
    pub fn linear_multi(
        &self, stream: &Stream, scratch: &Exl3DenseScratch, mut x: CuDevicePtr, dtype: InputDType,
        weights: &[&Exl3Weight], outputs: &[CuDevicePtr], output: InputDType,
        small: Option<&SmallProjections>,
    ) -> Result<bool> {
        assert_eq!(weights.len(), outputs.len());
        let mut multi = M1fMulti { count: weights.len() as i32, ..Default::default() };
        let (mut partials, mut counters, mut blocks) = (0usize, 0usize, 0usize);
        let mut fits = fused_input(x) && !weights.is_empty() && weights.len() <= M1F_MAX_PROJ
            && (weights.len() > 1 || Self::fuses_alone(weights[0], scratch));
        for (i, (w, &out)) in weights.iter().zip(outputs).enumerate() {
            if !fits {
                break;
            }
            let sk = Self::choose_split_k(w.n, w.k, scratch.max_z_elems);
            fits = w.k == weights[0].k && w.k2 == weights[0].k2 && Self::fuses(w, scratch);
            multi.p[i] = M1fProj {
                trellis: w.trellis.ptr(),
                suh: w.suh.ptr(),
                svh: w.svh.ptr(),
                partial: scratch.z_part.ptr() + (partials * 4) as u64,
                out,
                counters: scratch.counters.ptr() + (counters * 4) as u64,
                n: w.n as i32,
                sk: sk as i32,
                out_dtype: output as i32,
                blocks: (w.n / 32 * sk) as i32,
            };
            partials += sk * w.n;
            counters += w.n / 128;
            blocks += w.n / 32 * sk;
        }
        if !fits || partials > scratch.max_z_elems || counters > FUSED_COUNTERS {
            for (w, &out) in weights.iter().zip(outputs) {
                self.linear_exl3_typed(stream, scratch, x, w.k, dtype, w, out, w.n, 1, output)?;
            }
            return Ok(false);
        }
        let folded = match small {
            Some(s) if dtype == InputDType::F32 && matches!(weights[0].k, 2048 | 2560) => {
                let outputs = s.channels * if s.weights[1] == 0 { 1 } else { 2 };
                multi.small = M1fSmall {
                    first: s.weights[0],
                    second: s.weights[1],
                    out_first: s.outputs[0],
                    out_second: s.outputs[1],
                    channels: s.channels as i32,
                    blocks: outputs.div_ceil(4) as i32,
                };
                blocks += outputs.div_ceil(4);
                true
            }
            _ => false,
        };
        let (mut x_dtype, mut k) = (dtype as i32, weights[0].k as i32);
        let mut args = [(&raw mut x).cast(), (&raw mut x_dtype).cast(), (&raw mut k).cast(), (&raw mut multi).cast()];
        let kernel = if weights[0].k2 == 14 { &self.multi_m1f_k14 } else { &self.multi_m1f };
        unsafe { kernel.launch((blocks as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)? };
        Ok(folded)
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_exl3_chunk(
        &self,
        stream: &Stream,
        scratch: &Exl3DenseScratch,
        mut x_ptr: CuDevicePtr,
        x_stride: usize,
        dtype: InputDType,
        w: &Exl3Weight,
        mut out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        output: InputDType,
    ) -> Result<()> {
        if rows == 1 && fused_input(x_ptr) && Self::fuses_alone(w, scratch) {
            let sk = Self::choose_split_k(w.n, w.k, scratch.max_z_elems);
            let (mut x_dtype, mut suh, mut tr) = (dtype as i32, w.suh.ptr(), w.trellis.ptr());
            let (mut svh, mut z, mut counters) = (w.svh.ptr(), scratch.z_part.ptr(), scratch.counters.ptr());
            let (mut n, mut k, mut sk_i, mut out_dtype) = (w.n as i32, w.k as i32, sk as i32, output as i32);
            let mut args = [(&raw mut x_ptr).cast(), (&raw mut x_dtype).cast(), (&raw mut suh).cast(),
                (&raw mut tr).cast(), (&raw mut svh).cast(), (&raw mut z).cast(), (&raw mut out_ptr).cast(),
                (&raw mut counters).cast(), (&raw mut n).cast(), (&raw mut k).cast(), (&raw mut sk_i).cast(),
                (&raw mut out_dtype).cast()];
            let kernel = if w.k2 == 14 { &self.m1f_k14_mul1 } else { &self.m1f_k12_mul1 };
            return unsafe {
                kernel.launch(((w.n / 32) as u32, sk as u32, 1), (128, 1, 1), 0, stream, &mut args)
            };
        }
        let mut xs_i = x_stride as i32;
        let mut suh_ptr = w.suh.ptr();
        let mut xhat_ptr = scratch.x_hat.ptr();
        let mut r_i = rows as i32;
        let mut k_i = w.k as i32;
        let mut dtype_i = dtype as i32;
        let mut rot_args: [*mut c_void; 7] = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut xs_i as *mut _ as *mut c_void,
            &mut suh_ptr as *mut _ as *mut c_void,
            &mut xhat_ptr as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut dtype_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rot_in.launch(
                ((w.k / 128) as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
                &mut rot_args,
            )?;
        }

        let (cb_idx, b_idx) = Self::kernel_idx(w.k2, w.cb);
        let mut tr_ptr = w.trellis.ptr();
        let mut svh_ptr = w.svh.ptr();
        let mut os_i = out_stride as i32;
        let mut n_i = w.n as i32;
        let mut out_dtype_i: i32 = output as i32;

        if rows <= 8 {
            let sk = Self::choose_split_k(w.n, w.k, scratch.max_z_elems);
            let mut z_ptr = scratch.z_part.ptr();
            let mut sk_i = sk as i32;
            let mut m8_args: [*mut c_void; 11] = [
                &mut xhat_ptr as *mut _ as *mut c_void,
                &mut tr_ptr as *mut _ as *mut c_void,
                &mut svh_ptr as *mut _ as *mut c_void,
                &mut z_ptr as *mut _ as *mut c_void,
                &mut out_ptr as *mut _ as *mut c_void,
                &mut os_i as *mut _ as *mut c_void,
                &mut r_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut sk_i as *mut _ as *mut c_void,
                &mut out_dtype_i as *mut _ as *mut c_void,
            ];
            let singleton = rows == 1 && Self::singleton(w, scratch);
            let (kernel, cols) = if singleton {
                (if w.k2 == 14 { &self.m1_k14_mul1 } else { &self.m1_k12_mul1 }, 32)
            } else {
                (&self.m8[cb_idx][b_idx], 128)
            };
            unsafe {
                kernel.launch(
                    ((w.n / cols) as u32, sk as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut m8_args,
                )?;
            }
            if sk > 1 {
                let mut red_args: [*mut c_void; 8] = [
                    &mut z_ptr as *mut _ as *mut c_void,
                    &mut svh_ptr as *mut _ as *mut c_void,
                    &mut out_ptr as *mut _ as *mut c_void,
                    &mut os_i as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut sk_i as *mut _ as *mut c_void,
                    &mut out_dtype_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.reduce_svh.launch(
                        ((w.n / 128) as u32, rows as u32, 1),
                        (32, 1, 1),
                        0,
                        stream,
                        &mut red_args,
                    )?;
                }
            }
        } else {
            let use_pf64 = rows > 32;
            let m_tile = if use_pf64 { 64 } else { 32 };
            let sk = Self::choose_pf_split_k_tiled(w.n, w.k, rows, m_tile, scratch.max_z_elems);
            let mut z_ptr = scratch.z_part.ptr();
            let mut sk_i = sk as i32;
            let mut pf_args: [*mut c_void; 11] = [
                &mut xhat_ptr as *mut _ as *mut c_void,
                &mut tr_ptr as *mut _ as *mut c_void,
                &mut svh_ptr as *mut _ as *mut c_void,
                &mut z_ptr as *mut _ as *mut c_void,
                &mut out_ptr as *mut _ as *mut c_void,
                &mut os_i as *mut _ as *mut c_void,
                &mut r_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut sk_i as *mut _ as *mut c_void,
                &mut out_dtype_i as *mut _ as *mut c_void,
            ];
            let kernel = if use_pf64 {
                &self.pf64[cb_idx][b_idx]
            } else {
                &self.pf[cb_idx][b_idx]
            };
            unsafe {
                kernel.launch(
                    ((w.n / 128) as u32, rows.div_ceil(m_tile) as u32, sk as u32),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut pf_args,
                )?;
            }
            if sk > 1 {
                let mut red_args: [*mut c_void; 8] = [
                    &mut z_ptr as *mut _ as *mut c_void,
                    &mut svh_ptr as *mut _ as *mut c_void,
                    &mut out_ptr as *mut _ as *mut c_void,
                    &mut os_i as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut sk_i as *mut _ as *mut c_void,
                    &mut out_dtype_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.reduce_svh.launch(
                        ((w.n / 128) as u32, rows as u32, 1),
                        (32, 1, 1),
                        0,
                        stream,
                        &mut red_args,
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::Exl3MoeKernels;
    use crate::linear::LinearKernels;
    use m3tis_format::exl3_ref::f32_to_bf16;
    use std::time::Instant;

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let frac = bits & 0x007f_ffff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
        }
    }

    fn next_rng(s: &mut u64) -> u64 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *s = x;
        x
    }

    fn make_synthetic_exl3_weight(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        n: usize,
        k: usize,
        k2: i32,
        cb: Codebook,
        seed: u64,
    ) -> Exl3Weight {
        let mut rng = seed;
        let tw = 4 * (k2 as usize);
        let n_u32 = (k / 16) * (n / 16) * tw;
        let mut tr_h = vec![0u32; n_u32];
        for v in &mut tr_h {
            *v = next_rng(&mut rng) as u32;
        }
        let mut suh_h = vec![0u16; k];
        for v in &mut suh_h {
            let f = (((next_rng(&mut rng) % 2001) as f32) / 1000.0 - 1.0) * 0.25;
            *v = f32_to_f16(f);
        }
        let mut svh_h = vec![0u16; n];
        for v in &mut svh_h {
            let f = (((next_rng(&mut rng) % 2001) as f32) / 1000.0 - 1.0) * 0.25;
            *v = f32_to_f16(f);
        }
        let trellis = ctx.alloc_device(n_u32 * 4).unwrap();
        let suh = ctx.alloc_device(k * 2).unwrap();
        let svh = ctx.alloc_device(n * 2).unwrap();
        unsafe {
            stream.htod_async(trellis.ptr(), tr_h.as_ptr() as *const u8, trellis.len()).unwrap();
            stream.htod_async(suh.ptr(), suh_h.as_ptr() as *const u8, suh.len()).unwrap();
            stream.htod_async(svh.ptr(), svh_h.as_ptr() as *const u8, svh.len()).unwrap();
        }
        stream.synchronize().unwrap();
        Exl3Weight {
            trellis,
            suh,
            svh,
            n,
            k,
            k2,
            cb,
        }
    }

    fn cosine_and_max_diff(a: &[f32], b: &[f32]) -> (f64, f32) {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_d = 0.0f32;
        assert_eq!(a.len(), b.len(), "parity vector length mismatch");
        assert!(!a.is_empty(), "parity vector must not be empty");
        for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(x.is_finite() && y.is_finite(), "non-finite parity value at idx={idx}: ref={x} out={y}");
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            let d = (x - y).abs();
            if d > max_d {
                max_d = d;
            }
        }
        assert!(na > 0.0 && nb > 0.0, "zero-norm vector in parity check (na={na}, nb={nb})");
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos.is_finite(), "non-finite cosine similarity");
        (cos, max_d)
    }

    #[test]
    fn gpu_exl3_dense_matches_dequant_all_bitwidths_bit_exact_m1_m8_and_graph() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let exl3_dense = Exl3DenseKernels::load(&ctx).unwrap();
        let exl3_moe = Exl3MoeKernels::load(&ctx).unwrap();
        let lin = LinearKernels::load(&ctx).unwrap();

        // Test all 15 half-bit widths x both MCG and MUL1 across sk>1 (N=512, K=512) and rows={1, 5, 8, 9, 37}.
        let n_small = 512usize;
        let k_small = 512usize;
        let max_rows = 37usize;
        let x_stride = k_small + 32; // test non-contiguous row stride
        let out_stride = n_small + 64;
        let scratch = Exl3DenseScratch::alloc(&ctx, 64, 5120).unwrap();

        let mut rng = 0x5EED_1234_ABCD_EF01u64;
        let mut x_bf16 = vec![0u16; max_rows * x_stride];
        for r in 0..max_rows {
            for c in 0..k_small {
                let f = (((next_rng(&mut rng) % 2001) as f32) / 1000.0 - 1.0) * 0.5;
                x_bf16[r * x_stride + c] = f32_to_bf16(f);
            }
        }
        let d_x = ctx.alloc_device(x_bf16.len() * 2).unwrap();
        unsafe {
            stream.htod_async(d_x.ptr(), x_bf16.as_ptr() as *const u8, d_x.len()).unwrap();
        }
        let d_tmp_f32 = ctx.alloc_device(k_small * n_small * 4).unwrap();
        let d_w_bf16 = ctx.alloc_device(n_small * k_small * 2).unwrap();
        let d_ref_f32 = ctx.alloc_device(max_rows * out_stride * 4).unwrap();
        let d_out_f32 = ctx.alloc_device(max_rows * out_stride * 4).unwrap();
        let d_out_bf16 = ctx.alloc_device(max_rows * out_stride * 2).unwrap();
        let d_m1_f32 = ctx.alloc_device(out_stride * 4).unwrap();

        for cb in [Codebook::Mcg, Codebook::Mul1] {
            for k2 in 2..=16 {
                let w = make_synthetic_exl3_weight(
                    &ctx,
                    &stream,
                    n_small,
                    k_small,
                    k2,
                    cb,
                    0x1000 + (cb as u64) * 100 + k2 as u64,
                );
                exl3_moe
                    .dequant_to_bf16_chunk(
                        &stream,
                        w.trellis.ptr(),
                        w.suh.ptr(),
                        w.svh.ptr(),
                        d_tmp_f32.ptr(),
                        d_w_bf16.ptr(),
                        k_small,
                        n_small,
                        0,
                        n_small,
                        k2 as usize,
                        cb,
                    )
                    .unwrap();
                lin.linear_bf16(
                    &stream,
                    d_x.ptr(),
                    x_stride,
                    d_w_bf16.ptr(),
                    d_ref_f32.ptr(),
                    out_stride,
                    max_rows,
                    n_small,
                    k_small,
                    true,
                )
                .unwrap();
                let mut h_ref = vec![0f32; max_rows * out_stride];
                unsafe {
                    stream.dtoh_async(h_ref.as_mut_ptr() as *mut u8, d_ref_f32.ptr(), d_ref_f32.len()).unwrap();
                }
                stream.synchronize().unwrap();

                let mut serial_rows = Vec::with_capacity(8);
                for r in 0..8usize {
                    exl3_dense
                        .linear_exl3(
                            &stream,
                            &scratch,
                            d_x.at(r * x_stride * 2),
                            x_stride,
                            &w,
                            d_m1_f32.ptr(),
                            out_stride,
                            1,
                            true,
                        )
                        .unwrap();
                    let mut h_m1 = vec![0f32; out_stride];
                    unsafe {
                        stream.dtoh_async(h_m1.as_mut_ptr() as *mut u8, d_m1_f32.ptr(), out_stride * 4).unwrap();
                    }
                    stream.synchronize().unwrap();
                    serial_rows.push(h_m1[..n_small].to_vec());
                }

                for &rows in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 37] {
                    exl3_dense
                        .linear_exl3(
                            &stream,
                            &scratch,
                            d_x.ptr(),
                            x_stride,
                            &w,
                            d_out_f32.ptr(),
                            out_stride,
                            rows,
                            true,
                        )
                        .unwrap();
                    let mut h_out = vec![0f32; rows * out_stride];
                    unsafe {
                        stream
                            .dtoh_async(h_out.as_mut_ptr() as *mut u8, d_out_f32.ptr(), rows * out_stride * 4)
                            .unwrap();
                    }
                    stream.synchronize().unwrap();

                    let mut ref_flat = Vec::with_capacity(rows * n_small);
                    let mut out_flat = Vec::with_capacity(rows * n_small);
                    for r in 0..rows {
                        ref_flat.extend_from_slice(&h_ref[r * out_stride..r * out_stride + n_small]);
                        out_flat.extend_from_slice(&h_out[r * out_stride..r * out_stride + n_small]);
                    }
                    let (cos, max_d) = cosine_and_max_diff(&ref_flat, &out_flat);
                    assert!(
                        cos > 0.9999 && max_d < 0.05,
                        "EXL3 dense parity failed cb={cb:?} k2={k2} rows={rows}: cos={cos:.6} max_d={max_d:.6}"
                    );
                    if rows <= 8 {
                        for r in 0..rows {
                            for c in 0..n_small {
                                assert_eq!(
                                    serial_rows[r][c].to_bits(),
                                    h_out[r * out_stride + c].to_bits(),
                                    "m=1 vs m={rows} bit-exact mismatch cb={cb:?} k2={k2} row={r} col={c}: m1={} batch={}",
                                    serial_rows[r][c],
                                    h_out[r * out_stride + c]
                                );
                            }
                        }
                    }
                }

                // Verify BF16 output path on rows=8 and rows=37.
                for &rows in &[8usize, 37] {
                    exl3_dense
                        .linear_exl3(
                            &stream,
                            &scratch,
                            d_x.ptr(),
                            x_stride,
                            &w,
                            d_out_bf16.ptr(),
                            out_stride,
                            rows,
                            false,
                        )
                        .unwrap();
                    let mut h_b = vec![0u16; rows * out_stride];
                    unsafe {
                        stream
                            .dtoh_async(h_b.as_mut_ptr() as *mut u8, d_out_bf16.ptr(), rows * out_stride * 2)
                            .unwrap();
                    }
                    stream.synchronize().unwrap();
                    let mut ref_flat = Vec::with_capacity(rows * n_small);
                    let mut out_flat = Vec::with_capacity(rows * n_small);
                    for r in 0..rows {
                        ref_flat.extend_from_slice(&h_ref[r * out_stride..r * out_stride + n_small]);
                        for c in 0..n_small {
                            out_flat.push(bf16_to_f32(h_b[r * out_stride + c]));
                        }
                    }
                    let (cos, max_d) = cosine_and_max_diff(&ref_flat, &out_flat);
                    assert!(
                        cos > 0.9998 && max_d < 0.15,
                        "EXL3 dense BF16 out failed cb={cb:?} k2={k2} rows={rows}: cos={cos:.6} max_d={max_d:.6}"
                    );
                }
            }
        }

        // Also test sk == 1 fused epilogue path (N = 16384, K = 256) + CUDA Graph capture & replay!
        let n_big = 16_384usize;
        let k_big = 256usize;
        assert_eq!(Exl3DenseKernels::choose_split_k(n_big, k_big, scratch.max_z_elems), 1);
        let w_big = make_synthetic_exl3_weight(&ctx, &stream, n_big, k_big, 8, Codebook::Mul1, 0xCAFE);
        let d_out_big_eager = ctx.alloc_device(8 * n_big * 4).unwrap();
        let d_out_big_graph = ctx.alloc_device(8 * n_big * 4).unwrap();
        let d_tmp_big = ctx.alloc_device(k_big * 2048 * 4).unwrap();
        let d_w_big = ctx.alloc_device(2048 * k_big * 2).unwrap();
        let d_ref_big = ctx.alloc_device(8 * 2048 * 4).unwrap();

        exl3_dense
            .linear_exl3(
                &stream,
                &scratch,
                d_x.ptr(),
                x_stride,
                &w_big,
                d_out_big_eager.ptr(),
                n_big,
                8,
                true,
            )
            .unwrap();
        stream.synchronize().unwrap();

        // Check first 2048 cols against EXL3 dequant + BF16 GEMM.
        exl3_moe
            .dequant_to_bf16_chunk(
                &stream,
                w_big.trellis.ptr(),
                w_big.suh.ptr(),
                w_big.svh.ptr(),
                d_tmp_big.ptr(),
                d_w_big.ptr(),
                k_big,
                n_big,
                0,
                2048,
                8,
                Codebook::Mul1,
            )
            .unwrap();
        lin.linear_bf16(
            &stream,
            d_x.ptr(),
            x_stride,
            d_w_big.ptr(),
            d_ref_big.ptr(),
            2048,
            8,
            2048,
            k_big,
            true,
        )
        .unwrap();
        let mut h_eager = vec![0f32; 8 * n_big];
        let mut h_ref_b = vec![0f32; 8 * 2048];
        unsafe {
            stream.dtoh_async(h_eager.as_mut_ptr() as *mut u8, d_out_big_eager.ptr(), d_out_big_eager.len()).unwrap();
            stream.dtoh_async(h_ref_b.as_mut_ptr() as *mut u8, d_ref_big.ptr(), d_ref_big.len()).unwrap();
        }
        stream.synchronize().unwrap();
        let mut eager_slice = Vec::with_capacity(8 * 2048);
        for r in 0..8 {
            eager_slice.extend_from_slice(&h_eager[r * n_big..r * n_big + 2048]);
        }
        let (cos_big, max_d_big) = cosine_and_max_diff(&h_ref_b, &eager_slice);
        assert!(
            cos_big > 0.9999 && max_d_big < 0.05,
            "sk=1 fused epilogue parity failed: cos={cos_big:.6} max_d={max_d_big:.6}"
        );

        // Capture & replay inside CUDA Driver Graph -> bit-exact match vs eager.
        stream.begin_capture().unwrap();
        exl3_dense
            .linear_exl3(
                &stream,
                &scratch,
                d_x.ptr(),
                x_stride,
                &w_big,
                d_out_big_graph.ptr(),
                n_big,
                8,
                true,
            )
            .unwrap();
        let gexec = stream.end_capture_instantiate().unwrap();
        gexec.launch(&stream).unwrap();
        let mut h_graph = vec![0f32; 8 * n_big];
        unsafe {
            stream.dtoh_async(h_graph.as_mut_ptr() as *mut u8, d_out_big_graph.ptr(), d_out_big_graph.len()).unwrap();
        }
        stream.synchronize().unwrap();
        for i in 0..h_eager.len() {
            assert_eq!(h_eager[i].to_bits(), h_graph[i].to_bits(), "graph vs eager mismatch at {i}");
        }
    }

    #[test]
    fn gpu_exl3_fused_k14_d2048_matches_unfused_bitwise() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let dense = Exl3DenseKernels::load(&ctx).unwrap();
        let op = crate::qwen4_exp_ops::Qwen4ExpOps::load_for_dim(&ctx, 2048).unwrap();
        let scratch = Exl3DenseScratch::alloc(&ctx, 16, 4096).unwrap();

        let mut seed = 0x51a7_35b0_2048_0001u64;
        let x: Vec<f32> = (0..2048)
            .map(|_| ((next_rng(&mut seed) % 2049) as f32 / 1024.0) - 1.0)
            .collect();
        let d_x = ctx.alloc_device(2048 * 4).unwrap();
        unsafe { stream.htod_async(d_x.ptr(), x.as_ptr().cast(), 2048 * 4).unwrap(); }

        let w_qkv = make_synthetic_exl3_weight(&ctx, &stream, 8192, 2048, 14, Codebook::Mul1, 101);
        let w_z = make_synthetic_exl3_weight(&ctx, &stream, 4096, 2048, 14, Codebook::Mul1, 102);
        let w_g = make_synthetic_exl3_weight(&ctx, &stream, 512, 2048, 14, Codebook::Mul1, 103);
        let w_u = make_synthetic_exl3_weight(&ctx, &stream, 512, 2048, 14, Codebook::Mul1, 104);

        // Pre-permuted small projection weights (32 x 2048 FP16) for GDN a/b.
        let mut h_a = vec![0u16; 32 * 2048];
        let mut h_b = vec![0u16; 32 * 2048];
        for v in h_a.iter_mut().chain(h_b.iter_mut()) {
            let f = ((next_rng(&mut seed) % 513) as f32 / 256.0) - 1.0;
            *v = f32_to_f16(f);
        }
        let d_wa = ctx.alloc_device(32 * 2048 * 2).unwrap();
        let d_wb = ctx.alloc_device(32 * 2048 * 2).unwrap();
        unsafe {
            stream.htod_async(d_wa.ptr(), h_a.as_ptr().cast(), d_wa.len()).unwrap();
            stream.htod_async(d_wb.ptr(), h_b.as_ptr().cast(), d_wb.len()).unwrap();
        }
        op.pack_projection(&stream, &d_wa).unwrap();
        op.pack_projection(&stream, &d_wb).unwrap();

        let d_qkv_m = ctx.alloc_device(8192 * 2).unwrap();
        let d_z_m = ctx.alloc_device(4096 * 2).unwrap();
        let d_oa_m = ctx.alloc_device(32 * 4).unwrap();
        let d_ob_m = ctx.alloc_device(32 * 4).unwrap();
        let small = SmallProjections {
            weights: [d_wa.ptr(), d_wb.ptr()],
            outputs: [d_oa_m.ptr(), d_ob_m.ptr()],
            channels: 32,
        };
        let folded = dense
            .linear_multi(
                &stream,
                &scratch,
                d_x.ptr(),
                InputDType::F32,
                &[&w_qkv, &w_z],
                &[d_qkv_m.ptr(), d_z_m.ptr()],
                InputDType::Bf16,
                Some(&small),
            )
            .unwrap();
        assert!(folded, "k2=14 K=2048 linear_multi must fold SmallProjections");

        let d_qkv_s = ctx.alloc_device(8192 * 2).unwrap();
        let d_z_s = ctx.alloc_device(4096 * 2).unwrap();
        let d_oa_s = ctx.alloc_device(32 * 4).unwrap();
        let d_ob_s = ctx.alloc_device(32 * 4).unwrap();
        dense.linear_exl3_typed(&stream, &scratch, d_x.ptr(), 2048, InputDType::F32, &w_qkv, d_qkv_s.ptr(), 8192, 1, InputDType::Bf16).unwrap();
        dense.linear_exl3_typed(&stream, &scratch, d_x.ptr(), 2048, InputDType::F32, &w_z, d_z_s.ptr(), 4096, 1, InputDType::Bf16).unwrap();
        op.small_projections(&stream, d_x.ptr(), [d_wa.ptr(), d_wb.ptr()], [d_oa_s.ptr(), d_ob_s.ptr()], 32, 1).unwrap();

        // Also test linear_pair on (K=2048, N=512, k2=14).
        let d_g_p = ctx.alloc_device(512 * 2).unwrap();
        let d_u_p = ctx.alloc_device(512 * 2).unwrap();
        let d_g_s = ctx.alloc_device(512 * 2).unwrap();
        let d_u_s = ctx.alloc_device(512 * 2).unwrap();
        dense.linear_pair(&stream, &scratch, d_x.ptr(), [&w_g, &w_u], [d_g_p.ptr(), d_u_p.ptr()], 1, InputDType::Bf16).unwrap();
        dense.linear_exl3_typed(&stream, &scratch, d_x.ptr(), 2048, InputDType::F32, &w_g, d_g_s.ptr(), 512, 1, InputDType::Bf16).unwrap();
        dense.linear_exl3_typed(&stream, &scratch, d_x.ptr(), 2048, InputDType::F32, &w_u, d_u_s.ptr(), 512, 1, InputDType::Bf16).unwrap();

        let read_bytes = |buf: &DeviceBuf| -> Vec<u8> {
            let mut v = vec![0u8; buf.len()];
            unsafe { stream.dtoh_async(v.as_mut_ptr(), buf.ptr(), buf.len()).unwrap(); }
            stream.synchronize().unwrap();
            v
        };
        assert_eq!(read_bytes(&d_qkv_m), read_bytes(&d_qkv_s), "multi vs single qkv k2=14");
        assert_eq!(read_bytes(&d_z_m), read_bytes(&d_z_s), "multi vs single z k2=14");
        assert_eq!(read_bytes(&d_oa_m), read_bytes(&d_oa_s), "folded vs separate small_proj a K=2048");
        assert_eq!(read_bytes(&d_ob_m), read_bytes(&d_ob_s), "folded vs separate small_proj b K=2048");
        assert_eq!(read_bytes(&d_g_p), read_bytes(&d_g_s), "pair vs single gate k2=14");
        assert_eq!(read_bytes(&d_u_p), read_bytes(&d_u_s), "pair vs single up k2=14");
    }

    /// Every fused shape and input/output type against the three-launch path, which an input off
    /// the 16-byte grid takes: singles, shared launches, and both again from a CUDA graph.
    #[test]
    fn gpu_exl3_fused_shapes_match_unfused_bitwise_and_graph() {
        use crate::nemotron_h_ops::test_device::{read, upload};
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let dense = Exl3DenseKernels::load(&ctx).unwrap();
        let scratch = Exl3DenseScratch::alloc(&ctx, 16, 8192).unwrap();
        let mut seed = 0x9e37_79b9_1536_0001u64;
        let x: Vec<f32> = (0..8192)
            .map(|_| ((next_rng(&mut seed) % 2049) as f32 / 1024.0) - 1.0)
            .collect();
        // Off-grid copies start 8 bytes into their buffer.
        let off_grid = |bytes: Vec<u8>| -> [DeviceBuf; 2] {
            [upload(&ctx, &stream, &bytes), upload(&ctx, &stream, &[vec![0; 8], bytes].concat())]
        };
        let inputs = [
            (InputDType::F32, off_grid(x.iter().flat_map(|v| v.to_le_bytes()).collect())),
            (InputDType::Bf16, off_grid(x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect())),
            (InputDType::F16, off_grid(x.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect())),
        ];
        const SPAN: usize = 12_288 * 4;
        let outs: Vec<DeviceBuf> = (0..4).map(|_| ctx.alloc_device(3 * SPAN).unwrap()).collect();

        let shapes: [(usize, &[usize]); 15] = [
            (2560, &[12_288, 6144]), (2560, &[10_240, 512, 512]), (2560, &[640, 640]),
            (640, &[2560]), (6144, &[2560]),
            (2048, &[8192, 4096]), (2048, &[512, 512, 640]), (512, &[2048]), (4096, &[2048]),
            (3072, &[12_288, 8192]), (3072, &[12_288, 512, 512]), (3072, &[1024, 1024]), (3072, &[8192]),
            (1024, &[3072]), (8192, &[3072]),
        ];
        // The other widths have no fused kernel and must keep their ordinary path.
        let narrow: &[(usize, &[usize])] = &[(3072, &[512, 512]), (1024, &[3072])];
        let mut checked = 0;
        for k2 in 2..=16 {
            let fusible = matches!(k2, 12 | 14);
            for &(k, widths) in if fusible { &shapes[..] } else { narrow } {
                let weights: Vec<Exl3Weight> = widths.iter().enumerate()
                    .map(|(i, &n)| make_synthetic_exl3_weight(&ctx, &stream, n, k, k2, Codebook::Mul1, 31 + i as u64))
                    .collect();
                let refs: Vec<&Exl3Weight> = weights.iter().collect();
                assert!(refs.iter().all(|w| Exl3DenseKernels::fuses(w, &scratch) == (fusible && fused_singleton())),
                    "K={k} N={widths:?} k2={k2}");
                for (dtype, [aligned, shifted]) in &inputs {
                    for output in [InputDType::Bf16, InputDType::F32] {
                        for out in &outs {
                            stream.memset_d32_async(out.ptr(), u32::MAX, out.len() / 4).unwrap();
                        }
                        let singles = |x: CuDevicePtr, out: &DeviceBuf| {
                            for (i, w) in refs.iter().enumerate() {
                                dense.linear_exl3_typed(&stream, &scratch, x, k, *dtype, w, out.at(i * SPAN), w.n, 1, output)
                                    .unwrap();
                            }
                        };
                        let multi = |out: &DeviceBuf| {
                            let ptrs: Vec<CuDevicePtr> = (0..refs.len()).map(|i| out.at(i * SPAN)).collect();
                            dense.linear_multi(&stream, &scratch, aligned.ptr(), *dtype, &refs, &ptrs, output, None).unwrap();
                        };
                        singles(shifted.at(8), &outs[0]);
                        singles(aligned.ptr(), &outs[1]);
                        multi(&outs[2]);
                        stream.begin_capture().unwrap();
                        multi(&outs[3]);
                        let graph = stream.end_capture_instantiate().unwrap();
                        graph.launch(&stream).unwrap();
                        let want: Vec<u32> = read(&stream, &outs[0]);
                        for (what, out) in [("single", &outs[1]), ("multi", &outs[2]), ("graph", &outs[3])] {
                            let got: Vec<u32> = read(&stream, out);
                            let diffs = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                            assert_eq!(diffs, 0, "{what} K={k} N={widths:?} k2={k2} in={} out={}", *dtype as i32, output as i32);
                            checked += widths.len();
                        }
                    }
                }
            }
        }
        println!("fused dense: {checked} projections, 0 bit diffs");
    }

    #[test]
    #[ignore = "generate real expert fixtures with tools/exl3_expert_reference.py"]
    fn gpu_exl3_qwen_expert_gemv_matches_cpu() {
        use m3tis_format::exl3_ref::{Exl3Codebook, reference_exl3_matvec_cb};

        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/exl3-reference");
        let (k, n) = (2560, 640);
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let dense = Exl3DenseKernels::load(&ctx).unwrap();
        let scratch = Exl3DenseScratch::alloc(&ctx, 1, k).unwrap();
        let upload = |bytes: &[u8]| {
            let buf = ctx.alloc_device(bytes.len()).unwrap();
            unsafe {
                stream
                    .htod_async(buf.ptr(), bytes.as_ptr(), bytes.len())
                    .unwrap()
            };
            stream.synchronize().unwrap();
            buf
        };
        let mut seed = 42;
        let x: Vec<_> = (0..k)
            .map(|_| f32_to_bf16((next_rng(&mut seed) % 2049) as f32 / 1024.0 - 1.0))
            .collect();
        let x_f32: Vec<_> = x.iter().copied().map(bf16_to_f32).collect();
        let d_x = upload(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let out = ctx.alloc_device(n * 4).unwrap();
        for (layer, k2) in [(4, 5), (0, 6)] {
            let read = |suffix| std::fs::read(dir.join(format!("layer{layer}.{suffix}"))).unwrap();
            let trellis = read("trellis");
            let suh = read("suh");
            let svh = read("svh");
            assert_eq!(
                (trellis.len(), suh.len(), svh.len()),
                (k * n * k2 / 16, k * 2, n * 2)
            );
            let halves = |bytes: &[u8]| -> Vec<_> {
                bytes
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect()
            };
            let reference = reference_exl3_matvec_cb(
                &x_f32,
                &trellis,
                k2,
                &halves(&suh),
                &halves(&svh),
                k,
                n,
                Exl3Codebook::Mul1,
            );
            let w = Exl3Weight {
                trellis: upload(&trellis),
                suh: upload(&suh),
                svh: upload(&svh),
                k,
                n,
                k2: k2 as i32,
                cb: Codebook::Mul1,
            };
            dense
                .linear_exl3(&stream, &scratch, d_x.ptr(), k, &w, out.ptr(), n, 1, true)
                .unwrap();
            let mut got = vec![0f32; n];
            unsafe {
                stream
                    .dtoh_async(got.as_mut_ptr().cast(), out.ptr(), out.len())
                    .unwrap()
            };
            stream.synchronize().unwrap();
            let (cos, max_abs) = cosine_and_max_diff(&reference, &got);
            let error_sq: f64 = got
                .iter()
                .zip(&reference)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum();
            let norm_sq: f64 = reference.iter().map(|&r| f64::from(r).powi(2)).sum();
            let rel_l2 = (error_sq / norm_sq).sqrt();
            println!("layer={layer} k2={k2} cos={cos:.8} max_abs={max_abs:.6} rel_L2={rel_l2:.6}");
            assert!(cos > 0.99995 && rel_l2 < 0.005);
        }
    }

    #[test]
    fn gpu_exl3_dense_pf64_parity_and_graph() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let exl3_dense = Exl3DenseKernels::load(&ctx).unwrap();
        let exl3_moe = Exl3MoeKernels::load(&ctx).unwrap();
        let lin = LinearKernels::load(&ctx).unwrap();

        let scratch = Exl3DenseScratch::alloc(&ctx, 128, 5120).unwrap();
        let mut rng = 0xBEEF_CAFE_2026_1217u64;
        for &(n, k, k2, cb) in &[
            (512usize, 512usize, 8i32, Codebook::Mul1),      // sk > 1
            (512usize, 512usize, 12i32, Codebook::Mcg),      // sk > 1
            (17_408usize, 256usize, 8i32, Codebook::Mul1),   // sk == 1 fused epilogue (large N)
        ] {
            let w = make_synthetic_exl3_weight(&ctx, &stream, n, k, k2, cb, rng);
            rng = next_rng(&mut rng);
            let max_rows = 96usize;
            let x_stride = k + 16;
            let out_stride = n + 32;
            let mut x_bf16 = vec![0u16; max_rows * x_stride];
            for r in 0..max_rows {
                for c in 0..k {
                    let f = (((next_rng(&mut rng) % 2001) as f32) / 1000.0 - 1.0) * 0.5;
                    x_bf16[r * x_stride + c] = f32_to_bf16(f);
                }
            }
            let d_x = ctx.alloc_device(x_bf16.len() * 2).unwrap();
            unsafe {
                stream.htod_async(d_x.ptr(), x_bf16.as_ptr() as *const u8, d_x.len()).unwrap();
            }
            let check_n = n.min(2048);
            let d_tmp = ctx.alloc_device(k * check_n * 4).unwrap();
            let d_w_bf16 = ctx.alloc_device(check_n * k * 2).unwrap();
            exl3_moe
                .dequant_to_bf16_chunk(
                    &stream,
                    w.trellis.ptr(),
                    w.suh.ptr(),
                    w.svh.ptr(),
                    d_tmp.ptr(),
                    d_w_bf16.ptr(),
                    k,
                    n,
                    0,
                    check_n,
                    k2 as usize,
                    cb,
                )
                .unwrap();
            let d_ref = ctx.alloc_device(max_rows * check_n * 4).unwrap();
            let d_out = ctx.alloc_device(max_rows * out_stride * 4).unwrap();
            let d_out_graph = ctx.alloc_device(max_rows * out_stride * 4).unwrap();

            for &rows in &[33usize, 48, 64, 96] {
                lin.linear_bf16(
                    &stream,
                    d_x.ptr(),
                    x_stride,
                    d_w_bf16.ptr(),
                    d_ref.ptr(),
                    check_n,
                    rows,
                    check_n,
                    k,
                    true,
                )
                .unwrap();
                exl3_dense
                    .linear_exl3(&stream, &scratch, d_x.ptr(), x_stride, &w, d_out.ptr(), out_stride, rows, true)
                    .unwrap();

                // Verify CUDA Graph capture & replay on rows == 64 is bitwise identical.
                if rows == 64 {
                    stream.begin_capture().unwrap();
                    exl3_dense
                        .linear_exl3(&stream, &scratch, d_x.ptr(), x_stride, &w, d_out_graph.ptr(), out_stride, rows, true)
                        .unwrap();
                    let exec = stream.end_capture_instantiate().unwrap();
                    exec.launch(&stream).unwrap();
                }

                let mut h_ref = vec![0.0f32; rows * check_n];
                let mut h_out = vec![0.0f32; rows * out_stride];
                let mut h_g = vec![0.0f32; rows * out_stride];
                unsafe {
                    stream.dtoh_async(h_ref.as_mut_ptr().cast(), d_ref.ptr(), h_ref.len() * 4).unwrap();
                    stream.dtoh_async(h_out.as_mut_ptr().cast(), d_out.ptr(), h_out.len() * 4).unwrap();
                    if rows == 64 {
                        stream.dtoh_async(h_g.as_mut_ptr().cast(), d_out_graph.ptr(), h_g.len() * 4).unwrap();
                    }
                }
                stream.synchronize().unwrap();

                let mut out_flat = Vec::with_capacity(rows * check_n);
                for r in 0..rows {
                    out_flat.extend_from_slice(&h_out[r * out_stride..r * out_stride + check_n]);
                    if rows == 64 {
                        assert_eq!(
                            &h_out[r * out_stride..r * out_stride + check_n],
                            &h_g[r * out_stride..r * out_stride + check_n],
                            "pf64 CUDA Graph mismatch at row {r} (n={n}, k={k}, k2={k2}, cb={cb:?})"
                        );
                    }
                }
                let (cos, max_d) = cosine_and_max_diff(&h_ref, &out_flat);
                assert!(
                    cos > 0.9999 && max_d < 0.08,
                    "pf64 parity failed n={n} k={k} k2={k2} cb={cb:?} rows={rows}: cos={cos:.6} max_d={max_d:.6}"
                );
            }
        }
    }

    #[test]
    #[ignore = "GPU microbenchmark comparing EXL3 dense vs Q4 dense on Qwen3.8-27B shapes"]
    fn gpu_exl3_dense_bandwidth_vs_q4_bench() {
        bench_dense_shapes(&[
            ("gate_proj 4b", 17_408usize, 5_120usize, 8i32),
            ("down_proj 4b", 5_120, 17_408, 8),
            ("in_proj_qkv 4b", 10_240, 5_120, 8),
            ("lm_head 6b", 248_320, 5_120, 12),
        ]);
    }

    #[test]
    #[ignore = "Qwen3.8-Flash-Next expert projection microbenchmark"]
    fn gpu_exl3_expert_width_bench() {
        bench_dense_shapes(&[
            ("gate_proj 3b", 640, 2560, 6),
            ("gate_proj 2.5b", 640, 2560, 5),
        ]);
    }

    /// One-row fused launches of the Qwen4 shapes (K = 2560, 6144, 640) and the Ornith shapes
    /// (K = 3072, 8192, 1024). Prints the median and best of 15 runs of 400 launches. Set
    /// `M3TIS_DENSE_FUSED=0` for the three-launch path.
    #[test]
    #[ignore = "GPU microbenchmark of the fused singleton launches"]
    fn gpu_exl3_fused_singleton_bench() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let dense = Exl3DenseKernels::load(&ctx).unwrap();
        let scratch = Exl3DenseScratch::alloc(&ctx, 16, 8192).unwrap();
        let x = ctx.alloc_device(8192 * 4).unwrap();
        stream.memset_d32_async(x.ptr(), 0x3f00_0000, 8192).unwrap();
        let out = ctx.alloc_device(4 * 12_288 * 4).unwrap();
        // (label, K, widths): one width is a single projection, more are one `linear_multi`.
        let shapes: [(&str, usize, &[usize]); 15] = [
            ("qwen4 qkv", 2560, &[12_288]),
            ("qwen4 qkv+z", 2560, &[12_288, 6144]),
            ("qwen4 z", 2560, &[6144]),
            ("qwen4 q", 2560, &[10_240]),
            ("qwen4 k/v", 2560, &[512]),
            ("qwen4 gate/up", 2560, &[640]),
            ("qwen4 down", 640, &[2560]),
            ("qwen4 out", 6144, &[2560]),
            ("ornith qkv+z", 3072, &[12_288, 8192]),
            ("ornith z", 3072, &[8192]),
            ("ornith qkv", 3072, &[12_288]),
            ("ornith k+v", 3072, &[512, 512]),
            ("ornith gate+up", 3072, &[1024, 1024]),
            ("ornith down", 1024, &[3072]),
            ("ornith out", 8192, &[3072]),
        ];
        for k2 in [12, 14] {
            for (label, k, widths) in shapes {
                let weights: Vec<Exl3Weight> = widths.iter().enumerate()
                    .map(|(i, &n)| make_synthetic_exl3_weight(&ctx, &stream, n, k, k2, Codebook::Mul1, 7 + i as u64))
                    .collect();
                let refs: Vec<&Exl3Weight> = weights.iter().collect();
                let outs: Vec<CuDevicePtr> = (0..widths.len()).map(|i| out.at(i * 12_288 * 4)).collect();
                let run = |n: usize| {
                    for _ in 0..n {
                        dense.linear_multi(&stream, &scratch, x.ptr(), InputDType::Bf16, &refs, &outs,
                            InputDType::Bf16, None).unwrap();
                    }
                    stream.synchronize().unwrap();
                };
                run(400);
                let mut us: Vec<f64> = (0..15).map(|_| {
                    let t = Instant::now();
                    run(400);
                    t.elapsed().as_secs_f64() * 1e6 / 400.0
                }).collect();
                us.sort_by(f64::total_cmp);
                println!("fused k2={k2} {label:15} K={k:5} N={widths:?}: median {:.2} us, best {:.2} us", us[7], us[0]);
            }
        }
    }

    fn bench_dense_shapes(shapes: &[(&str, usize, usize, i32)]) {
        let max_k = shapes.iter().map(|s| s.2).max().unwrap();
        let max_n = shapes.iter().map(|s| s.1).max().unwrap();
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let exl3_dense = Exl3DenseKernels::load(&ctx).unwrap();
        let lin = LinearKernels::load(&ctx).unwrap();
        let scratch = Exl3DenseScratch::alloc(&ctx, 64, max_k).unwrap();

        let d_x = ctx.alloc_device(64 * max_k * 2).unwrap();
        let d_out = ctx.alloc_device(64 * max_n * 2).unwrap();
        let q4_elems = shapes.iter().map(|s| s.1 * s.2).max().unwrap().min(17_408 * 5_120);
        let d_bf16 = ctx.alloc_device(q4_elems * 2).unwrap();
        // Two BF16 ones per word. Both projections read initialized inputs in every run.
        stream.memset_d32_async(d_x.ptr(), 0x3f80_3f80, d_x.len() / 4).unwrap();
        stream.memset_d32_async(d_bf16.ptr(), 0x3f80_3f80, d_bf16.len() / 4).unwrap();

        for &(label, n, k, k2) in shapes {
            let w_exl3 = make_synthetic_exl3_weight(&ctx, &stream, n, k, k2, Codebook::Mul1, 42);
            let q4_opt = if n * k * 2 <= d_bf16.len() {
                Some(lin.pack_bf16_to_q4(&ctx, &stream, d_bf16.ptr(), n, k).unwrap())
            } else {
                None
            };
            stream.synchronize().unwrap();

            for &rows in &[1usize, 8, 32, 64] {
                let iters = if n > 50_000 { 20 } else { 100 };
                for _ in 0..10 {
                    exl3_dense
                        .linear_exl3(&stream, &scratch, d_x.ptr(), k, &w_exl3, d_out.ptr(), n, rows, false)
                        .unwrap();
                }
                stream.synchronize().unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    exl3_dense
                        .linear_exl3(&stream, &scratch, d_x.ptr(), k, &w_exl3, d_out.ptr(), n, rows, false)
                        .unwrap();
                }
                stream.synchronize().unwrap();
                let us_exl3 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let gbps_exl3 = (w_exl3.vram_bytes() as f64) / (us_exl3 * 1e3);

                if let Some(ref w_q4) = q4_opt {
                    for _ in 0..10 {
                        lin.linear_q4(&stream, d_x.ptr(), k, w_q4, d_out.ptr(), n, rows, false).unwrap();
                    }
                    stream.synchronize().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        lin.linear_q4(&stream, d_x.ptr(), k, w_q4, d_out.ptr(), n, rows, false).unwrap();
                    }
                    stream.synchronize().unwrap();
                    let us_q4 = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    let gbps_q4 = (w_q4.vram_bytes() as f64) / (us_q4 * 1e3);
                    println!(
                        "{label:15} rows={rows:2} | EXL3: {us_exl3:6.1} us ({gbps_exl3:5.1} GB/s) | Q4: {us_q4:6.1} us ({gbps_q4:5.1} GB/s) | speedup={:.2}x",
                        us_q4 / us_exl3
                    );
                } else {
                    println!(
                        "{label:15} rows={rows:2} | EXL3: {us_exl3:6.1} us ({gbps_exl3:5.1} GB/s)"
                    );
                }
            }
        }
    }
}
