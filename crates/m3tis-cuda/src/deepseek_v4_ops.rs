//! DeepSeek V4 / V4.1. All views are contiguous, BF16 is raw u16. Keep the module and
//! allocations live through stream completion and graph replay. Positions are device i32
//! arrays for a contiguous single-sequence append. Counts are capacities unless stated.
//! For dense and expert projections, apply activation QAT separately when required
//! (32 for V4.1 and MXFP8, 128 for V4 Flash). Use [crate::exl3] and [crate::exl3_dense]
//! for EXL3 packs. The BF16 activation and i32 slot views use the same storage layout.
//! Route weights belong before down projection. REAP measures the supplied mid activations,
//! so calibration can also use unweighted mid and apply weights after projection.

use crate::{
    CuDevicePtr, CudaContext, CudaError, CudaFunction, CudaModule, DeviceBuf, Result, Stream,
};
use std::{ffi::c_void, marker::PhantomData, mem::size_of, sync::Arc};

fn invalid(message: &'static str) -> CudaError {
    CudaError {
        op: "DeepseekV4Ops",
        code: 1,
        msg: message.into(),
    }
}

fn ensure(ok: bool, message: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(invalid(message)) }
}

fn elements(shape: &[u32]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &d| {
        ensure(d > 0 && d <= i32::MAX as u32, "invalid tensor dimension")?;
        acc.checked_mul(d as usize)
            .ok_or(invalid("tensor size overflow"))
    })
}

#[derive(Clone, Copy)]
pub struct Tensor<'a, T> {
    ptr: CuDevicePtr,
    len: usize,
    ctx: &'a CudaContext,
    element: PhantomData<T>,
}

pub type Bf16<'a> = Tensor<'a, u16>;
pub type F32<'a> = Tensor<'a, f32>;
pub type I32<'a> = Tensor<'a, i32>;
pub type Bytes<'a> = Tensor<'a, u8>;

impl<'a, T: Copy> Tensor<'a, T> {
    pub fn new(buf: &'a DeviceBuf) -> Result<Self> {
        ensure(
            size_of::<T>() != 0 && buf.len() % size_of::<T>() == 0,
            "partial device element",
        )?;
        unsafe { Self::from_raw(&buf.ctx, buf.ptr(), buf.len() / size_of::<T>()) }
    }

    /// Borrow externally owned storage, e.g. a TieredExpertPool component slab.
    ///
    /// # Safety
    /// The allocation must cover all elements in the given context and outlive all launches
    /// and graph replays using this view. Concurrent users must order accesses on their streams.
    pub unsafe fn from_raw(ctx: &'a CudaContext, ptr: CuDevicePtr, len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or(invalid("device span overflow"))?;
        ensure(
            size_of::<T>() > 0
                && ptr != 0
                && ptr % std::mem::align_of::<T>() as u64 == 0
                && ptr.checked_add(bytes as u64).is_some(),
            "invalid device span",
        )?;
        Ok(Self {
            ptr,
            len,
            ctx,
            element: PhantomData,
        })
    }

    pub fn slice(self, start: usize, len: usize) -> Result<Self> {
        ensure(
            start <= self.len && len <= self.len - start,
            "slice exceeds allocation",
        )?;
        Ok(Self {
            ptr: self.ptr + (start * size_of::<T>()) as u64,
            len,
            ..self
        })
    }
    fn rows(self, width: usize) -> Result<u32> {
        ensure(width > 0 && self.len % width == 0, "incomplete tensor row")?;
        dim(self.len / width)
    }
    fn span(self, count: usize, write: bool) -> Result<Arg<'a>> {
        ensure(count <= self.len, "device view is too short")?;
        Ok(Arg::Buffer(
            self.ctx,
            self.ptr,
            self.ptr + (count * size_of::<T>()) as u64,
            write,
        ))
    }
    fn read<const N: usize>(self, shape: [u32; N]) -> Result<Arg<'a>> {
        self.span(elements(&shape)?, false)
    }
    fn write<const N: usize>(self, shape: [u32; N]) -> Result<Arg<'a>> {
        self.span(elements(&shape)?, true)
    }
}
fn dim(n: usize) -> Result<u32> {
    ensure(n > 0 && n <= i32::MAX as usize, "invalid dimension")?;
    Ok(n as u32)
}
#[derive(Clone, Copy)]
enum Arg<'a> {
    Buffer(&'a CudaContext, u64, u64, bool),
    Null,
    Dim(u32),
    Float(f32),
    Stride(u64),
}
impl From<u32> for Arg<'_> {
    fn from(v: u32) -> Self {
        Self::Dim(v)
    }
}
impl From<f32> for Arg<'_> {
    fn from(v: f32) -> Self {
        Self::Float(v)
    }
}
impl Arg<'_> {
    fn bits(self) -> u64 {
        match self {
            Self::Buffer(_, p, ..) | Self::Stride(p) => p,
            Self::Null => 0,
            Self::Dim(v) => v.into(),
            Self::Float(v) => v.to_bits().into(),
        }
    }
}

struct Launch<'a, const N: usize> {
    func: &'a CudaFunction,
    stream: &'a Stream,
    grid: (u32, u32, u32),
    threads: u32,
    values: [u64; N],
}

impl<const N: usize> Launch<'_, N> {
    fn enqueue(mut self) -> Result<()> {
        let mut params = self
            .values
            .each_mut()
            .map(|v| (v as *mut u64).cast::<c_void>());
        unsafe {
            self.func
                .launch(self.grid, (self.threads, 1, 1), 0, self.stream, &mut params)
        }
    }
}
fn validate(s: &Stream, args: &[Arg<'_>]) -> Result<()> {
    for (i, arg) in args.iter().enumerate() {
        match *arg {
            Arg::Dim(d) => ensure(d <= i32::MAX as u32, "dimension exceeds CUDA int")?,
            Arg::Buffer(ctx, lo, hi, write) => {
                ensure(ctx.ctx == s.ctx.ctx, "buffer belongs to another context")?;
                for other in &args[..i] {
                    if let Arg::Buffer(_, start, end, other_write) = *other {
                        ensure(
                            !(write || other_write) || lo >= end || start >= hi,
                            "overlapping kernel buffers",
                        )?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}
fn prepare<'a, const N: usize>(
    func: &'a CudaFunction,
    s: &'a Stream,
    grid: (u32, u32, u32),
    threads: u32,
    args: [Arg<'_>; N],
) -> Result<Launch<'a, N>> {
    ensure(
        grid.0 > 0
            && grid.0 <= i32::MAX as u32
            && (1..=65535).contains(&grid.1)
            && (1..=65535).contains(&grid.2),
        "invalid CUDA grid",
    )?;
    ensure(
        func.ctx.ctx == s.ctx.ctx,
        "stream belongs to another context",
    )?;
    validate(s, &args)?;
    // The little-endian CUDA driver copies the low 4 or 8 bytes according to the cubin ABI.
    Ok(Launch {
        func,
        stream: s,
        grid,
        threads,
        values: args.map(Arg::bits).map(u64::to_le),
    })
}

/// Sorted physical slot IDs and prefix offsets produced by the on-device expert grouper.
/// Set groups to the allocated group count, routes to the allocated sorted row count.
#[derive(Clone, Copy)]
pub struct ExpertGroups<'a> {
    pub slots: I32<'a>,
    pub offsets: I32<'a>,
    pub active: I32<'a>,
    pub groups: u32,
    pub routes: u32,
}

macro_rules! kernels {
    ($($field:ident),+ $(,)?) => {
        pub struct DeepseekV4Ops {
            /// Use the bit-identical dense kernels with batched loads where the shape allows.
            pub fast_dense: bool,
            $( $field: CudaFunction, )+
            _module: CudaModule,
        }
        impl DeepseekV4Ops {
            pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
                let module = ctx.load_module(include_bytes!(concat!(env!("OUT_DIR"), "/deepseek_v4_ops.cubin")))?;
                Ok(Self {
                    fast_dense: true,
                    $( $field: module.function(concat!("ds4_", stringify!($field)))?, )+
                    _module: module,
                })
            }
        }
    }
}

macro_rules! prepare {
    ($func:expr, $stream:expr, $grid:expr, $threads:expr, $($arg:expr),* $(,)?) => {
        prepare(&$func, $stream, $grid, $threads, [$(($arg).into()),*])
    }
}
macro_rules! call {
    ($($args:tt)*) => { prepare!($($args)*)?.enqueue() }
}

kernels! {
    dequant_fp8_to_bf16, linear_fp8, linear_fp8_x4, linear_scalar,
    grouped_wo_a_bf16, grouped_wo_a_bf16_x4, grouped_wo_a_fp8_x8, grouped_scalar,
    mhc_mixes, sinkhorn, hc_head_norm, mhc_pre_norm, mhc_post, stream_mean_bf16, quant, prep, snapshot, win_kv_insert,
    compress_pool, compress_state, direct_norm, compress_store_kv, idx_score, select,
    sparse_attend, engram_gate_add, router_sqrtsoftplus, swiglu_clamped_bf16, map_expert_slots,
    dspark_kv_prep, dspark_attend, stream_mean_tap, bf16_swiglu_split, aligner_unfold_bf16,
    mxfp4_moe_gate_up_swiglu, mxfp4_moe_down_reduce, mxfp4_moe_pf_gate_up_swiglu, mxfp4_moe_pf_down,
    mxfp8_moe_gate_up_swiglu, mxfp8_moe_down_reduce, mxfp8_moe_pf_gate_up_swiglu, mxfp8_moe_pf_down,
}

#[derive(Clone, Copy)]
pub enum Fp8ScaleKind<'a> {
    Ue8m0(Bytes<'a>),
    F32(F32<'a>),
}
#[derive(Clone, Copy)]
pub struct Fp8Matrix<'a> {
    pub data: Bytes<'a>,
    pub scales: Fp8ScaleKind<'a>,
    pub n: u32,
    pub k: u32,
    pub block_n: u32,
    pub block_k: u32,
}
impl<'a> Fp8Matrix<'a> {
    fn args(self) -> Result<(Arg<'a>, Arg<'a>, u32)> {
        ensure(
            matches!(
                (self.block_n, self.block_k),
                (1, 32) | (32, 32) | (128, 128)
            ),
            "unsupported FP8 block",
        )?;
        let w = self.data.read([self.n, self.k])?;
        let shape = [self.n.div_ceil(self.block_n), self.k.div_ceil(self.block_k)];
        Ok(match self.scales {
            Fp8ScaleKind::Ue8m0(s) => (w, s.read(shape)?, 0),
            Fp8ScaleKind::F32(s) => (w, s.read(shape)?, 1),
        })
    }

    /// Whether [DeepseekV4Ops::linear_fp8] can use its batched-load kernel.
    pub fn batches_loads(&self, x: Bf16) -> bool {
        matches!(self.scales, Fp8ScaleKind::Ue8m0(_))
            && (self.block_n, self.block_k) == (1, 32)
            && self.k % 1024 == 0
            && self.n % 16 == 0
            && x.ptr % 16 == 0
            && self.data.ptr % 8 == 0
    }
}

/// Whether [DeepseekV4Ops::grouped_wo_a_fp8] accepts this shape.
pub fn grouped_wo_a_fp8_supported(
    group_in: u32,
    group_out: u32,
    block_n: u32,
    block_k: u32,
) -> bool {
    matches!((block_n, block_k), (1, 32) | (32, 32))
        && group_in > 0
        && group_in % 256 == 0
        && group_out % 16 == 0
}

#[derive(Clone, Copy)]
pub enum Fp4ScaleKind {
    E4M3,
    E8M0,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
    V41Kv,
    V4Kv,
    V4Idx,
    V41Idx,
}
#[derive(Clone, Copy)]
pub struct Compression<'a> {
    pub kv: F32<'a>,
    pub score: F32<'a>,
    pub ape: Option<F32<'a>>,
    pub kv_state: F32<'a>,
    pub score_state: F32<'a>,
    pub ratio: u32,
}
impl<'a> Compression<'a> {
    /// The kv, score, ape, pos and two state arguments shared by both kernels, and the row width.
    fn args(self, pos: I32<'a>, rows: u32, d: u32) -> Result<([Arg<'a>; 6], u32)> {
        let r = self.ratio;
        ensure(
            matches!((r, d), (2, 512) | (4, 512 | 128) | (128, 512))
                && self.ape.is_some() == (r != 2),
            "invalid compressor geometry",
        )?;
        let halves = if r == 4 { 2 } else { 1 };
        let w = halves * d;
        let args = [
            self.kv.read([rows, w])?,
            self.score.read([rows, w])?,
            optional(self.ape, [r, w])?,
            pos.read([rows])?,
            self.kv_state.write([halves * r, w])?,
            self.score_state.write([halves * r, w])?,
        ];
        Ok((args, w))
    }
}
#[derive(Clone, Copy)]
pub enum Window<'a> {
    /// The updated ring, for a single decode row.
    Ring(Bf16<'a>),
    /// Absolute rows starting at position zero.
    Linear(Bf16<'a>),
    /// Snapshot of the prior ring and the current chunk in linear order.
    Chunk { history: Bf16<'a>, linear: Bf16<'a> },
}
#[derive(Clone, Copy)]
pub struct Compressed<'a> {
    pub cache: Bf16<'a>,
    pub ratio: u32,
    /// Indices, row stride, and offset added by idx_topk. None attends all reachable rows.
    pub indices: Option<(I32<'a>, u32, u32)>,
}
#[derive(Clone, Copy)]
pub enum Routing<'a> {
    Score {
        bias: Option<F32<'a>>,
        vision: Option<(F32<'a>, Bytes<'a>)>,
    },
    Hash {
        tid2eid: I32<'a>,
        token_ids: I32<'a>,
    },
}

fn check_eps(eps: f32) -> Result<()> {
    ensure(eps.is_finite() && eps > 0., "expected positive epsilon")
}
fn ratio_ok(r: u32) -> Result<()> {
    ensure(
        matches!(r, 1 | 2 | 4 | 128),
        "unsupported compression ratio",
    )
}
fn feature_dim(d: u32) -> Result<()> {
    ensure(
        (1..=i32::MAX as u32 / 4 - 1024).contains(&d),
        "invalid hidden size",
    )
}
fn optional<'a, T: Copy, const N: usize>(
    v: Option<Tensor<'a, T>>,
    shape: [u32; N],
) -> Result<Arg<'a>> {
    v.map(|a| a.read(shape))
        .transpose()
        .map(|a| a.unwrap_or(Arg::Null))
}

#[allow(clippy::too_many_arguments)]
impl DeepseekV4Ops {
    pub fn dequant_fp8_to_bf16(&self, s: &Stream, m: Fp8Matrix, y: Bf16) -> Result<()> {
        let (w, sc, f) = m.args()?;
        let grid = dim(elements(&[m.n, m.k])?.div_ceil(2048))?;
        call!(
            self.dequant_fp8_to_bf16,
            s,
            (grid, 1, 1),
            256,
            w,
            sc,
            y.write([m.n, m.k])?,
            m.n,
            m.k,
            m.block_n,
            m.block_k,
            f
        )
    }
    pub fn linear_fp8(&self, s: &Stream, x: Bf16, m: Fp8Matrix, y: Bf16, rows: u32) -> Result<()> {
        ensure((1..=8).contains(&rows), "FP8 decode supports 1..8 rows")?;
        let (w, sc, f) = m.args()?;
        if self.fast_dense && m.batches_loads(x) {
            return call!(
                self.linear_fp8_x4,
                s,
                (m.n / 16, 1, 1),
                256,
                x.read([rows, m.k])?,
                w,
                sc,
                y.write([rows, m.n])?,
                rows,
                m.n,
                m.k
            );
        }
        let (func, grid, threads) = if m.k % 32 == 0 && x.ptr % 16 == 0 && m.data.ptr % 8 == 0 {
            (&self.linear_fp8, (m.n.div_ceil(16), 1, 1), 256)
        } else {
            (&self.linear_scalar, (m.n.div_ceil(4), rows, 1), 128)
        };
        call!(
            func,
            s,
            grid,
            threads,
            x.read([rows, m.k])?,
            w,
            sc,
            y.write([rows, m.n])?,
            rows,
            m.n,
            m.k,
            m.block_n,
            m.block_k,
            f
        )
    }
    pub fn grouped_wo_a_bf16(
        &self,
        s: &Stream,
        x: Bf16,
        w: Bf16,
        out: Bf16,
        rows: u32,
        groups: u32,
        group_in: u32,
        group_out: u32,
    ) -> Result<()> {
        let (func, grid) = if group_in % 32 == 0 && (x.ptr | w.ptr) % 16 == 0 {
            let batched = self.fast_dense && group_in % 128 == 0 && group_out % 16 == 0;
            (
                if batched {
                    &self.grouped_wo_a_bf16_x4
                } else {
                    &self.grouped_wo_a_bf16
                },
                (rows.div_ceil(8), group_out.div_ceil(16), groups),
            )
        } else {
            (&self.grouped_scalar, (rows, group_out, groups))
        };
        call!(
            func,
            s,
            grid,
            32,
            x.read([rows, groups, group_in])?,
            w.read([groups, group_out, group_in])?,
            out.write([rows, groups, group_out])?,
            rows,
            groups,
            group_out,
            group_in
        )
    }
    /// [Self::grouped_wo_a_bf16] on FP8 weights with UE8M0 scales. Bit-identical to
    /// dequantizing them with [Self::dequant_fp8_to_bf16] first.
    pub fn grouped_wo_a_fp8(
        &self,
        s: &Stream,
        x: Bf16,
        m: Fp8Matrix,
        out: Bf16,
        rows: u32,
        groups: u32,
    ) -> Result<()> {
        ensure(
            groups > 0 && m.n % groups == 0,
            "FP8 output projection does not divide into groups",
        )?;
        let group_out = m.n / groups;
        ensure(
            grouped_wo_a_fp8_supported(m.k, group_out, m.block_n, m.block_k)
                && matches!(m.scales, Fp8ScaleKind::Ue8m0(_))
                && x.ptr % 16 == 0
                && m.data.ptr % 8 == 0,
            "unsupported FP8 output projection",
        )?;
        let (w, sc, _) = m.args()?;
        call!(
            self.grouped_wo_a_fp8_x8,
            s,
            (rows.div_ceil(8), group_out / 16, groups),
            32,
            x.read([rows, groups, m.k])?,
            w,
            sc,
            out.write([rows, groups, group_out])?,
            rows,
            groups,
            group_out,
            m.k,
            m.block_n.trailing_zeros()
        )
    }
    pub fn mhc_mixes(
        &self,
        s: &Stream,
        res: Bf16,
        projection: F32,
        scale: F32,
        base: F32,
        pre: F32,
        post: F32,
        comb: F32,
        rows: u32,
        d: u32,
        eps: f32,
        hc_eps: f32,
        iters: u32,
    ) -> Result<()> {
        check_eps(eps)?;
        check_eps(hc_eps)?;
        feature_dim(d)?;
        ensure(iters > 0, "missing Sinkhorn iteration")?;
        let comb = comb.write([rows, 16])?;
        let project = prepare!(
            self.mhc_mixes,
            s,
            (rows, 24, 1),
            256,
            res.read([rows, 4, d])?,
            projection.read([24, 4, d])?,
            scale.read([3])?,
            base.read([24])?,
            pre.write([rows, 4])?,
            post.write([rows, 4])?,
            comb,
            d,
            eps,
            hc_eps
        )?;
        let normalize = prepare!(self.sinkhorn, s, (rows, 1, 1), 32, comb, hc_eps, iters)?;
        project.enqueue()?;
        normalize.enqueue()
    }
    pub fn mhc_pre_norm(
        &self,
        s: &Stream,
        res: Bf16,
        pre: F32,
        norm: Option<F32>,
        out: Bf16,
        rows: u32,
        d: u32,
        eps: f32,
    ) -> Result<()> {
        feature_dim(d)?;
        if norm.is_some() {
            check_eps(eps)?;
        }
        call!(
            self.mhc_pre_norm,
            s,
            (rows, 1, 1),
            256,
            res.read([rows, 4, d])?,
            pre.read([rows, 4])?,
            optional(norm, [d])?,
            out.write([rows, d])?,
            d,
            eps
        )
    }
    pub fn hc_head_norm(
        &self,
        s: &Stream,
        res: Bf16,
        projection: F32,
        scale: F32,
        base: F32,
        norm: F32,
        out: Bf16,
        rows: u32,
        d: u32,
        eps: f32,
        hc_eps: f32,
    ) -> Result<()> {
        feature_dim(d)?;
        check_eps(eps)?;
        check_eps(hc_eps)?;
        call!(
            self.hc_head_norm,
            s,
            (rows, 1, 1),
            256,
            res.read([rows, 4, d])?,
            projection.read([4, 4, d])?,
            scale.read([1])?,
            base.read([4])?,
            norm.read([d])?,
            out.write([rows, d])?,
            d,
            eps,
            hc_eps
        )
    }
    pub fn mhc_post(
        &self,
        s: &Stream,
        res: Bf16,
        x: Bf16,
        post: F32,
        comb: F32,
        out: Bf16,
        rows: u32,
        d: u32,
    ) -> Result<()> {
        feature_dim(d)?;
        call!(
            self.mhc_post,
            s,
            (rows, d.div_ceil(256), 1),
            256,
            res.read([rows, 4, d])?,
            x.read([rows, d])?,
            post.read([rows, 4])?,
            comb.read([rows, 16])?,
            out.write([rows, 4, d])?,
            d
        )
    }
    pub fn stream_mean_bf16(
        &self,
        s: &Stream,
        res: Bf16,
        out: Bf16,
        rows: u32,
        d: u32,
    ) -> Result<()> {
        feature_dim(d)?;
        call!(
            self.stream_mean_bf16,
            s,
            (rows, d.div_ceil(256), 1),
            256,
            res.read([rows, 4, d])?,
            out.write([rows, d])?,
            d
        )
    }
    /// Store the mean of four streams in one target layer's slot in [rows, n_taps, d].
    pub fn stream_mean_tap(
        &self,
        s: &Stream,
        h: Bf16,
        taps: Bf16,
        rows: u32,
        d: u32,
        n_taps: u32,
        slot: u32,
    ) -> Result<()> {
        feature_dim(d)?;
        ensure(slot < n_taps, "invalid target layer slot")?;
        call!(
            self.stream_mean_tap,
            s,
            (rows, d.div_ceil(256), 1),
            256,
            h.read([rows, 4, d])?,
            taps.write([rows, n_taps, d])?,
            d,
            n_taps,
            slot
        )
    }
    pub fn act_quant_fp8_inplace(
        &self,
        s: &Stream,
        x: Bf16,
        rows: u32,
        stride: u32,
        active: u32,
        block: u32,
    ) -> Result<()> {
        ensure(
            matches!(block, 32 | 64 | 128) && active <= stride && active % block == 0,
            "invalid FP8 QAT layout",
        )?;
        call!(
            self.quant,
            s,
            (rows, active.div_ceil(256), 1),
            256,
            x.write([rows, stride])?,
            stride,
            active,
            block,
            0u32
        )
    }
    pub fn fp4_quant_inplace(
        &self,
        s: &Stream,
        x: Bf16,
        rows: u32,
        d: u32,
        kind: Fp4ScaleKind,
    ) -> Result<()> {
        let block = match kind {
            Fp4ScaleKind::E4M3 => 16u32,
            Fp4ScaleKind::E8M0 => 32,
        };
        ensure(d % block == 0, "incomplete FP4 block")?;
        call!(
            self.quant,
            s,
            (rows, d.div_ceil(256), 1),
            256,
            x.write([rows, d])?,
            d,
            d,
            block,
            1u32
        )
    }
    pub fn q_prep(
        &self,
        s: &Stream,
        q: Bf16,
        pos: I32,
        cs: F32,
        rows: u32,
        heads: u32,
        norm_eps: Option<f32>,
    ) -> Result<()> {
        if let Some(eps) = norm_eps {
            check_eps(eps)?;
        }
        let cap = cs.rows(64)?;
        call!(
            self.prep,
            s,
            (rows, heads, 1),
            512,
            q.write([rows, heads, 512])?,
            pos.read([rows])?,
            cs.read([cap, 64])?,
            cap,
            norm_eps.unwrap_or_default(),
            norm_eps.is_some() as u32,
            0u32,
            0u32,
            0u32
        )
    }
    pub fn inv_rope_o(
        &self,
        s: &Stream,
        o: Bf16,
        pos: I32,
        cs: F32,
        rows: u32,
        heads: u32,
        qat: bool,
    ) -> Result<()> {
        let cap = cs.rows(64)?;
        call!(
            self.prep,
            s,
            (rows, heads, 1),
            512,
            o.write([rows, heads, 512])?,
            pos.read([rows])?,
            cs.read([cap, 64])?,
            cap,
            0f32,
            0u32,
            1u32,
            qat as u32,
            0u32
        )
    }
    pub fn idx_prep_q(
        &self,
        s: &Stream,
        q: Bf16,
        pos: I32,
        cs: F32,
        rows: u32,
        heads: u32,
        hadamard: bool,
    ) -> Result<()> {
        let cap = cs.rows(64)?;
        call!(
            self.prep,
            s,
            (rows, heads, 1),
            128,
            q.write([rows, heads, 128])?,
            pos.read([rows])?,
            cs.read([cap, 64])?,
            cap,
            0f32,
            0u32,
            0u32,
            1u32,
            hadamard as u32
        )
    }

    /// Pass history for a non-initial multi-token append. Both optional outputs are
    /// caller allocated. The snapshot survives ring wrap for Window::Chunk.
    /// Omit both outputs to seed only the ring, including prompts longer than the window.
    pub fn win_kv_insert(
        &self,
        s: &Stream,
        kv: Bf16,
        norm: F32,
        pos: I32,
        cs: F32,
        ring: Bf16,
        linear: Option<Bf16>,
        history: Option<Bf16>,
        rows: u32,
        eps: f32,
        v41: bool,
    ) -> Result<()> {
        check_eps(eps)?;
        let cap = cs.rows(64)?;
        let window = ring.rows(512)?;
        let a = kv.read([rows, 512])?;
        let b = norm.read([512])?;
        let c = pos.read([rows])?;
        let d = cs.read([cap, 64])?;
        let dest = ring.write([window, 512])?;
        // Consecutive positions in the last window map to distinct ring slots.
        // Preserve validation of the full inputs even when skipping overwritten rows.
        let (a, c, rows) = if linear.is_none() && history.is_none() && rows > window {
            validate(s, &[a, b, c, d, dest])?;
            let start = (rows - window) as usize;
            (
                kv.slice(start * 512, window as usize * 512)?
                    .read([window, 512])?,
                pos.slice(start, window as usize)?.read([window])?,
                window,
            )
        } else {
            (a, c, rows)
        };
        let lin = linear
            .map(|v| v.write([rows, 512]))
            .transpose()?
            .unwrap_or(Arg::Null);
        let insert = prepare!(
            self.win_kv_insert,
            s,
            (rows, 1, 1),
            512,
            a,
            b,
            c,
            d,
            dest,
            lin,
            cap,
            window,
            eps,
            v41 as u32
        )?;
        if let Some(old) = history {
            ensure(linear.is_some(), "chunk history requires linear KV")?;
            let snapshot = old.write([window, 512])?;
            validate(s, &[a, b, c, d, dest, lin, snapshot])?;
            call!(
                self.snapshot,
                s,
                (window, 1, 1),
                512,
                ring.read([window, 512])?,
                snapshot
            )?;
        }
        insert.enqueue()
    }
    /// In-place V4.1 RMSNorm, rotary tail and block-32 FP8 QAT for private draft KV.
    pub fn dspark_kv_prep(
        &self,
        s: &Stream,
        kv: Bf16,
        norm: F32,
        pos: I32,
        cs: F32,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        check_eps(eps)?;
        let cap = cs.rows(64)?;
        call!(
            self.dspark_kv_prep,
            s,
            (rows, 1, 1),
            512,
            kv.write([rows, 512])?,
            norm.read([512])?,
            pos.read([rows])?,
            cs.read([cap, 64])?,
            cap,
            eps
        )
    }

    /// Ratio 1 has a BF16 projection and no pooling or state.
    pub fn compress_direct(
        &self,
        s: &Stream,
        kv: Bf16,
        norm: F32,
        out: Bf16,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        check_eps(eps)?;
        call!(
            self.direct_norm,
            s,
            (rows, 1, 1),
            512,
            kv.read([rows, 512])?,
            norm.read([512])?,
            out.write([rows, 512])?,
            eps
        )
    }
    /// Output capacity is ceil(rows/ratio). Valid rows are the groups completed
    /// during this append. The store kernels derive the same count from pos[0].
    pub fn compress_pool(
        &self,
        s: &Stream,
        p: Compression,
        pos: I32,
        norm: F32,
        out: Bf16,
        rows: u32,
        d: u32,
        eps: f32,
    ) -> Result<()> {
        check_eps(eps)?;
        let r = p.ratio;
        let (rows_and_state, w) = p.args(pos, rows, d)?;
        let [a, b, ape, pos, state, scores] = rows_and_state;
        let count = rows.div_ceil(r);
        let pool = prepare!(
            self.compress_pool,
            s,
            (count, 1, 1),
            d,
            a,
            b,
            ape,
            pos,
            state,
            scores,
            norm.read([d])?,
            out.write([count, d])?,
            rows,
            r,
            eps
        )?;
        let save = self.prepare_state(s, rows_and_state, rows, r, w)?;
        pool.enqueue()?;
        save.enqueue()
    }
    /// The state update of [`Self::compress_pool`] alone. It rebuilds the groups after a rollback
    /// from the projected rows that stay, without storing their latents again.
    pub fn compress_state(
        &self,
        s: &Stream,
        p: Compression,
        pos: I32,
        rows: u32,
        d: u32,
    ) -> Result<()> {
        let (args, w) = p.args(pos, rows, d)?;
        self.prepare_state(s, args, rows, p.ratio, w)?.enqueue()
    }
    fn prepare_state<'a>(
        &'a self,
        s: &'a Stream,
        [a, b, ape, pos, state, scores]: [Arg<'_>; 6],
        rows: u32,
        r: u32,
        w: u32,
    ) -> Result<Launch<'a, 9>> {
        prepare!(
            self.compress_state,
            s,
            (r, w.div_ceil(256), 1),
            256,
            a,
            b,
            ape,
            pos,
            state,
            scores,
            rows,
            r,
            w
        )
    }
    pub fn compress_store_kv(
        &self,
        s: &Stream,
        x: Bf16,
        pos: I32,
        cs: F32,
        cache: Bf16,
        rows: u32,
        ratio: u32,
        mode: CacheMode,
    ) -> Result<()> {
        ratio_ok(ratio)?;
        let d = if matches!(mode, CacheMode::V41Kv | CacheMode::V4Kv) {
            512
        } else {
            128
        };
        let v41 = matches!(mode, CacheMode::V41Kv | CacheMode::V41Idx);
        let cap = cs.rows(64)?;
        let capacity = cache.rows(d as usize)?;
        let count = rows.div_ceil(ratio);
        call!(
            self.compress_store_kv,
            s,
            (count, 1, 1),
            d,
            x.read([count, d])?,
            pos.read([rows])?,
            cs.read([cap, 64])?,
            cache.write([capacity, d])?,
            rows,
            ratio,
            cap,
            capacity,
            v41 as u32
        )
    }
    /// Input keys have already passed through k_norm.
    pub fn idx_prep_k(
        &self,
        s: &Stream,
        x: Bf16,
        pos: I32,
        cs: F32,
        cache: Bf16,
        rows: u32,
        ratio: u32,
        hadamard: bool,
    ) -> Result<()> {
        self.compress_store_kv(
            s,
            x,
            pos,
            cs,
            cache,
            rows,
            ratio,
            if hadamard {
                CacheMode::V4Idx
            } else {
                CacheMode::V41Idx
            },
        )
    }
    pub fn idx_score(
        &self,
        s: &Stream,
        q: Bf16,
        keys: Bf16,
        weights: Bf16,
        pos: I32,
        mask: Option<Bytes>,
        scores: F32,
        rows: u32,
        heads: u32,
        width: u32,
        ratio: u32,
    ) -> Result<()> {
        ratio_ok(ratio)?;
        ensure(
            matches!(heads, 32 | 64) && (q.ptr | keys.ptr) % 16 == 0,
            "expected aligned 32 or 64 head indexer",
        )?;
        call!(
            self.idx_score,
            s,
            (rows.div_ceil(4), width.div_ceil(64), 1),
            128,
            q.read([rows, heads, 128])?,
            keys.read([width, 128])?,
            weights.read([rows, heads])?,
            pos.read([rows])?,
            optional(mask, [rows, width])?,
            scores.write([rows, width])?,
            heads,
            width,
            ratio,
            rows
        )
    }
    /// Only valid where no layer consumes the dense scores for CED.
    pub fn idx_dosa(
        &self, dosa: &crate::dosa_plus::DosaPlusOps, s: &Stream, q: Bf16, keys: Bf16,
        weights: Bf16, pos: I32, scores: F32, idx: I32, rows: u32, heads: u32,
        width: u32, ratio: u32, topk: u32,
    ) -> Result<()> {
        ratio_ok(ratio)?;
        validate(s, &[
            q.read([rows, heads, 128])?, keys.read([width, 128])?, weights.read([rows, heads])?,
            pos.read([rows])?, scores.write([rows, width])?, idx.write([rows, topk])?,
        ])?;
        dosa.run(s, crate::dosa_plus::Launch {
            kind: crate::dosa_plus::Kind::DeepSeek,
            q: q.ptr, keys: keys.ptr, w: weights.ptr, pos: pos.ptr, scores: scores.ptr,
            out: idx.ptr, rows, heads, width, topk, stride: topk, ratio, qscale: 1., wscale: 1.,
            ..Default::default()
        })
    }

    pub fn select_candidate_blocks(
        &self,
        s: &Stream,
        scores: F32,
        pos: I32,
        mask: Bytes,
        rows: u32,
        width: u32,
        ratio: u32,
        topk_blocks: u32,
    ) -> Result<()> {
        ratio_ok(ratio)?;
        ensure(
            topk_blocks > 0 && width <= i32::MAX as u32 - 256,
            "invalid candidate count",
        )?;
        call!(
            self.select,
            s,
            (rows, 1, 1),
            256,
            scores.read([rows, width])?,
            pos.read([rows])?,
            mask.write([rows, width])?,
            Arg::Null,
            width,
            ratio,
            topk_blocks.min(width.div_ceil(8)),
            0u32
        )
    }
    pub fn idx_topk(
        &self,
        s: &Stream,
        scores: F32,
        pos: I32,
        idx: I32,
        rows: u32,
        width: u32,
        ratio: u32,
        topk: u32,
        offset: u32,
    ) -> Result<()> {
        ratio_ok(ratio)?;
        ensure(
            width <= i32::MAX as u32 - 256 && offset <= i32::MAX as u32 - width,
            "index overflow",
        )?;
        call!(
            self.select,
            s,
            (rows, 1, 1),
            256,
            scores.read([rows, width])?,
            pos.read([rows])?,
            Arg::Null,
            idx.write([rows, topk])?,
            width,
            ratio,
            topk,
            offset
        )
    }
    pub fn sparse_attend(
        &self,
        s: &Stream,
        q: Bf16,
        win: Window,
        window: u32,
        compressed: Option<Compressed>,
        sink: F32,
        pos: I32,
        out: Bf16,
        rows: u32,
        heads: u32,
    ) -> Result<()> {
        let (ring, linear, linear_rows) = match win {
            Window::Ring(b) => {
                ensure(rows == 1, "multi-row ring needs a history snapshot")?;
                (b.read([window, 512])?, Arg::Null, 0)
            }
            Window::Linear(b) => {
                let n = b.rows(512)?;
                (Arg::Null, b.read([n, 512])?, n)
            }
            Window::Chunk { history, linear } => (
                history.read([window, 512])?,
                linear.read([rows, 512])?,
                rows,
            ),
        };
        let (cache, cap, ratio, idx, k, offset) = if let Some(c) = compressed {
            ratio_ok(c.ratio)?;
            let cap = c.cache.rows(512)?;
            let (idx, k, off) = match c.indices {
                Some((v, k, off)) => (v.read([rows, k])?, k, off),
                None => (Arg::Null, 0, 0),
            };
            (c.cache.read([cap, 512])?, cap, c.ratio, idx, k, off)
        } else {
            (Arg::Null, 0, 1, Arg::Null, 0, 0)
        };
        ensure(
            window > 0 && u64::from(window) + u64::from(k.max(cap)) + 8 <= i32::MAX as u64,
            "invalid attention length",
        )?;
        call!(
            self.sparse_attend,
            s,
            (rows, heads, 1),
            256,
            q.read([rows, heads, 512])?,
            ring,
            linear,
            cache,
            idx,
            sink.read([heads])?,
            pos.read([rows])?,
            out.write([rows, heads, 512])?,
            window,
            cap,
            ratio,
            k,
            offset,
            linear_rows
        )
    }
    /// Each draft query sees ring slots 0..valid_ring and all block_size draft rows.
    /// Include the just-inserted main token in valid_ring.
    /// `valid_ring` is baked in at graph capture; run eagerly or recapture until the ring is full.
    pub fn dspark_attend(
        &self,
        s: &Stream,
        q: Bf16,
        ring: Bf16,
        draft_kv: Bf16,
        sink: F32,
        out: Bf16,
        window: u32,
        valid_ring: u32,
        block_size: u32,
        heads: u32,
    ) -> Result<()> {
        ensure((1..=1024).contains(&heads), "invalid DSpark head count")?;
        ensure(
            valid_ring <= window
                && u64::from(valid_ring) + u64::from(block_size) + 8 <= i32::MAX as u64,
            "invalid DSpark attention length",
        )?;
        call!(
            self.dspark_attend,
            s,
            (block_size, heads, 1),
            256,
            q.read([block_size, heads, 512])?,
            ring.read([window, 512])?,
            draft_kv.read([block_size, 512])?,
            sink.read([heads])?,
            out.write([block_size, heads, 512])?,
            valid_ring
        )
    }
    pub fn engram_dequant_rows(
        &self,
        s: &Stream,
        w: Bytes,
        scales: Bytes,
        out: Bf16,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let n = dim(elements(&[rows, cols])?)?;
        self.dequant_fp8_to_bf16(
            s,
            Fp8Matrix {
                data: w,
                scales: Fp8ScaleKind::Ue8m0(scales),
                n,
                k: 256,
                block_n: 1,
                block_k: 32,
            },
            out,
        )
    }
    pub fn engram_gate_add(
        &self,
        s: &Stream,
        h: Bf16,
        kv: Bf16,
        qk_w: F32,
        mask: Option<Bytes>,
        rows: u32,
        d: u32,
        eps: f32,
    ) -> Result<()> {
        check_eps(eps)?;
        feature_dim(d)?;
        call!(
            self.engram_gate_add,
            s,
            (rows, 4, 1),
            256,
            h.write([rows, 4, d])?,
            kv.read([rows, 5, d])?,
            qk_w.read([4, d])?,
            optional(mask, [rows])?,
            d,
            eps
        )
    }
    pub fn router_sqrtsoftplus(
        &self,
        s: &Stream,
        logits: F32,
        mode: Routing,
        ids: I32,
        weights: F32,
        rows: u32,
        experts: u32,
        topk: u32,
        gate_temp: f32,
        route_scale: f32,
        norm_topk_prob: bool,
        norm_eps: f32,
    ) -> Result<()> {
        ensure(
            (1..=512).contains(&experts) && (1..=experts.min(32)).contains(&topk),
            "invalid router geometry",
        )?;
        ensure(
            gate_temp > 0.
                && gate_temp.is_finite()
                && route_scale.is_finite()
                && norm_eps.is_finite()
                && norm_eps >= 0.,
            "invalid router scaling",
        )?;
        let (bias, vl, image, table, tokens, vocab) = match mode {
            Routing::Score { bias, vision } => {
                let (vl, image) = if let Some((v, i)) = vision {
                    (v.read([experts])?, i.read([rows])?)
                } else {
                    (Arg::Null, Arg::Null)
                };
                (
                    optional(bias, [experts])?,
                    vl,
                    image,
                    Arg::Null,
                    Arg::Null,
                    0,
                )
            }
            Routing::Hash { tid2eid, token_ids } => {
                let n = tid2eid.rows(topk as usize)?;
                (
                    Arg::Null,
                    Arg::Null,
                    Arg::Null,
                    tid2eid.read([n, topk])?,
                    token_ids.read([rows])?,
                    n,
                )
            }
        };
        call!(
            self.router_sqrtsoftplus,
            s,
            (rows, 1, 1),
            experts.next_multiple_of(32),
            logits.read([rows, experts])?,
            bias,
            vl,
            image,
            table,
            tokens,
            ids.write([rows, topk])?,
            weights.write([rows, topk])?,
            experts,
            topk,
            vocab,
            gate_temp,
            route_scale,
            norm_eps,
            norm_topk_prob as u32
        )
    }
    pub fn swiglu_clamped_bf16(
        &self,
        s: &Stream,
        gate: Bf16,
        up: Bf16,
        weights: Option<F32>,
        out: Bf16,
        routes: u32,
        d: u32,
        limit: f32,
    ) -> Result<()> {
        ensure(limit.is_finite(), "invalid clamp")?;
        call!(
            self.swiglu_clamped_bf16,
            s,
            (routes, d.div_ceil(256), 1),
            256,
            gate.read([routes, d])?,
            up.read([routes, d])?,
            optional(weights, [routes])?,
            out.write([routes, d])?,
            d,
            limit
        )
    }
    /// ViT projection rows contain the gate half followed by the up half.
    pub fn swiglu_split_bf16(
        &self,
        s: &Stream,
        gate_up: Bf16,
        out: Bf16,
        rows: u32,
        inter: u32,
    ) -> Result<()> {
        call!(
            self.bf16_swiglu_split,
            s,
            (rows, inter.div_ceil(256).min(65535), 1),
            256,
            gate_up.read([rows, 2, inter])?,
            out.write([rows, inter])?,
            inter
        )
    }
    /// Pad the image grid on the bottom and right, then unfold into [tile, channel, dy, dx].
    pub fn aligner_unfold_bf16(
        &self,
        s: &Stream,
        x: Bf16,
        out: Bf16,
        n_h: u32,
        n_w: u32,
        d: u32,
        r: u32,
    ) -> Result<()> {
        let width = dim(elements(&[d, r, r])?)?;
        let tiles_w = n_w.div_ceil(r);
        let tiles = dim(elements(&[n_h.div_ceil(r), tiles_w])?)?;
        call!(
            self.aligner_unfold_bf16,
            s,
            (tiles, width.div_ceil(256).min(65535), 1),
            256,
            x.read([n_h, n_w, d])?,
            out.write([tiles, width])?,
            n_h,
            n_w,
            d,
            r,
            tiles_w,
            width
        )
    }
    pub fn map_expert_slots(
        &self,
        s: &Stream,
        ids: I32,
        map: I32,
        slots: I32,
        routes: u32,
        experts: u32,
    ) -> Result<()> {
        self.map_expert_slots_with_inters(s, ids, map, slots, None, routes, experts)
    }
    /// Gather both physical slots and compact widths in a single graph-safe launch.
    pub fn map_expert_slots_with_inters(
        &self,
        s: &Stream,
        ids: I32,
        map: I32,
        slots: I32,
        widths: Option<(I32, I32)>,
        routes: u32,
        experts: u32,
    ) -> Result<()> {
        let (layer_inters, inters) = if let Some((table, out)) = widths {
            (table.read([experts])?, out.write([routes])?)
        } else {
            (Arg::Null, Arg::Null)
        };
        call!(
            self.map_expert_slots,
            s,
            (routes.div_ceil(256), 1, 1),
            256,
            ids.read([routes])?,
            map.read([experts])?,
            slots.write([routes])?,
            layer_inters,
            inters,
            routes,
            experts
        )
    }
    pub fn decode_ordered_f32(ord: u32) -> f32 {
        if ord == 0 {
            0.
        } else {
            f32::from_bits(if ord >> 31 != 0 {
                ord & 0x7fff_ffff
            } else {
                !ord
            })
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExpertKind {
    Mxfp4,
    Mxfp8,
}

#[derive(Clone, Copy)]
pub struct ExpertMatrix<'a> {
    slab: Bytes<'a>,
    kind: ExpertKind,
    n: u32,
    k: u32,
    stride: usize,
    slots: u32,
    hot: u32,
    cold_stride: usize,
    inters: Option<I32<'a>>,
}
impl<'a> ExpertMatrix<'a> {
    /// Each slot contains the packed matrix followed by one UE8M0 byte per 32 columns.
    pub fn new(slab: Bytes<'a>, kind: ExpertKind, n: u32, k: u32, stride: usize) -> Result<Self> {
        Self::build(slab, kind, n, k, stride, None, None)
    }

    /// `n` and `k` describe the fixed activation layout. Each route (or sorted group)
    /// supplies the packed gate row count / down column count, or zero to skip.
    /// A split slab has `hot_slots` regular slots followed by slots of `cold_stride` bytes.
    pub fn ragged(
        slab: Bytes<'a>,
        kind: ExpertKind,
        n: u32,
        k: u32,
        stride: usize,
        inters: I32<'a>,
        split: Option<(usize, usize)>,
    ) -> Result<Self> {
        Self::build(slab, kind, n, k, stride, Some(inters), split)
    }

    fn build(
        slab: Bytes<'a>,
        kind: ExpertKind,
        n: u32,
        k: u32,
        stride: usize,
        inters: Option<I32<'a>>,
        split: Option<(usize, usize)>,
    ) -> Result<Self> {
        let (bytes, align) = match kind {
            ExpertKind::Mxfp4 => (17, 4),
            ExpertKind::Mxfp8 => (33, 8),
        };
        ensure(
            n % 16 == 0
                && k % 32 == 0
                && k <= i32::MAX as u32 - 256
                && slab.ptr % align == 0
                && stride > 0
                && stride % align as usize == 0,
            "invalid expert alignment or shape",
        )?;
        let size = elements(&[n, k / 32])?
            .checked_mul(bytes)
            .ok_or(invalid("expert size overflow"))?;
        let (slots, hot, cold_stride) = if let Some((hot, cold)) = split {
            ensure(
                hot <= slab.len / stride && cold > 0 && cold % align as usize == 0,
                "invalid cold expert layout",
            )?;
            let rest = slab.len - hot * stride;
            ensure(rest % cold == 0, "partial cold expert slot")?;
            (dim(hot + rest / cold)?, hot as u32, cold)
        } else if inters.is_some() {
            ensure(slab.len % stride == 0, "partial compact expert slot")?;
            let slots = dim(slab.len / stride)?;
            (slots, slots, 0)
        } else {
            ensure(stride >= size && slab.len >= size, "expert slot too short")?;
            let slots = dim(1 + (slab.len - size) / stride)?;
            (slots, slots, 0)
        };
        Ok(Self {
            slab,
            kind,
            n,
            k,
            stride,
            slots,
            hot,
            cold_stride,
            inters,
        })
    }
    fn read(self, kind: ExpertKind, x: Bf16) -> Result<Arg<'a>> {
        ensure(
            self.kind == kind && x.ptr % 16 == 0,
            "expert format or activation alignment mismatch",
        )?;
        self.slab.span(self.slab.len, false)
    }
    fn matches(self, up: Self) -> Result<()> {
        ensure(
            (self.kind, self.n, self.k, self.slots, self.hot)
                == (up.kind, up.n, up.k, up.slots, up.hot)
                && self.inters.map(|v| v.ptr) == up.inters.map(|v| v.ptr),
            "gate and up layouts differ",
        )
    }
}
impl ExpertGroups<'_> {
    fn grid(self, n: u32) -> Result<(u32, u32, u32)> {
        ensure(
            self.groups <= 65535 && self.routes <= i32::MAX as u32 - 256,
            "invalid expert counts",
        )?;
        Ok((n / 16, self.groups, self.routes.div_ceil(8).min(32)))
    }
}
macro_rules! expert_ops {
    ($kind:expr,$gate:ident,$down:ident,$pg:ident,$pd:ident,$reap:ident) => {
        #[allow(clippy::too_many_arguments)]
        impl DeepseekV4Ops {
            /// Weight the clamped activation before rounding to BF16. Pass None for calibration.
            pub fn $gate(
                &self,
                s: &Stream,
                x: Bf16,
                w: ExpertMatrix,
                up: ExpertMatrix,
                slots: I32,
                weights: Option<F32>,
                mid: Bf16,
                rows: u32,
                topk: u32,
                limit: f32,
            ) -> Result<()> {
                w.matches(up)?;
                ensure(limit.is_finite(), "invalid clamp")?;
                let routes = dim(elements(&[rows, topk])?)?;
                call!(
                    self.$gate,
                    s,
                    (w.n / 4, routes, 1),
                    128,
                    x.read([rows, w.k])?,
                    w.read($kind, x)?,
                    up.read($kind, x)?,
                    slots.read([routes])?,
                    optional(w.inters, [routes])?,
                    optional(weights, [routes])?,
                    mid.write([routes, w.n])?,
                    w.n,
                    w.k,
                    topk,
                    w.slots,
                    w.hot,
                    Arg::Stride(w.stride as u64),
                    Arg::Stride(w.cold_stride as u64),
                    Arg::Stride(up.stride as u64),
                    Arg::Stride(up.cold_stride as u64),
                    limit
                )
            }
            /// Use None for weights if they were applied in the gate.
            pub fn $down(
                &self,
                s: &Stream,
                mid: Bf16,
                w: ExpertMatrix,
                slots: I32,
                weights: Option<F32>,
                out: Bf16,
                rows: u32,
                topk: u32,
            ) -> Result<()> {
                let routes = dim(elements(&[rows, topk])?)?;
                call!(
                    self.$down,
                    s,
                    (w.n / 4, rows, 1),
                    128,
                    mid.read([routes, w.k])?,
                    w.read($kind, mid)?,
                    slots.read([routes])?,
                    optional(w.inters, [routes])?,
                    optional(weights, [routes])?,
                    out.write([rows, w.n])?,
                    w.n,
                    w.k,
                    topk,
                    w.slots,
                    w.hot,
                    Arg::Stride(w.stride as u64),
                    Arg::Stride(w.cold_stride as u64)
                )
            }
            pub fn $pg(
                &self,
                s: &Stream,
                x: Bf16,
                w: ExpertMatrix,
                up: ExpertMatrix,
                g: ExpertGroups,
                tokens: I32,
                weights: Option<F32>,
                mid: Bf16,
                rows: u32,
                limit: f32,
            ) -> Result<()> {
                w.matches(up)?;
                ensure(limit.is_finite(), "invalid clamp")?;
                let grid = g.grid(w.n)?;
                call!(
                    self.$pg,
                    s,
                    grid,
                    32,
                    x.read([rows, w.k])?,
                    w.read($kind, x)?,
                    up.read($kind, x)?,
                    g.slots.read([g.groups])?,
                    optional(w.inters, [g.groups])?,
                    g.offsets.read([g.groups + 1])?,
                    g.active.read([1])?,
                    tokens.read([g.routes])?,
                    optional(weights, [g.routes])?,
                    mid.write([g.routes, w.n])?,
                    rows,
                    g.routes,
                    w.n,
                    w.k,
                    w.slots,
                    w.hot,
                    Arg::Stride(w.stride as u64),
                    Arg::Stride(w.cold_stride as u64),
                    Arg::Stride(up.stride as u64),
                    Arg::Stride(up.cold_stride as u64),
                    limit
                )
            }
            pub fn $pd(
                &self,
                s: &Stream,
                mid: Bf16,
                w: ExpertMatrix,
                g: ExpertGroups,
                weights: Option<F32>,
                out: Bf16,
            ) -> Result<()> {
                self.prefill_down(s, &self.$pd, $kind, mid, w, g, weights, out, None)
            }
            /// Zero both arrays before launch. Statistics precede the optional down weight
            /// and BF16 cast. Decode max with decode_ordered_f32.
            pub fn $reap(
                &self,
                s: &Stream,
                mid: Bf16,
                w: ExpertMatrix,
                g: ExpertGroups,
                weights: Option<F32>,
                out: Bf16,
                sq: F32,
                max_ord: I32,
            ) -> Result<()> {
                self.prefill_down(
                    s,
                    &self.$pd,
                    $kind,
                    mid,
                    w,
                    g,
                    weights,
                    out,
                    Some((sq, max_ord)),
                )
            }
        }
    };
}
expert_ops!(
    ExpertKind::Mxfp4,
    mxfp4_moe_gate_up_swiglu,
    mxfp4_moe_down_reduce,
    mxfp4_moe_pf_gate_up_swiglu,
    mxfp4_moe_pf_down,
    mxfp4_moe_pf_down_reap
);
expert_ops!(
    ExpertKind::Mxfp8,
    mxfp8_moe_gate_up_swiglu,
    mxfp8_moe_down_reduce,
    mxfp8_moe_pf_gate_up_swiglu,
    mxfp8_moe_pf_down,
    mxfp8_moe_pf_down_reap
);

impl DeepseekV4Ops {
    #[allow(clippy::too_many_arguments)]
    fn prefill_down(
        &self,
        s: &Stream,
        func: &CudaFunction,
        kind: ExpertKind,
        mid: Bf16,
        w: ExpertMatrix,
        g: ExpertGroups,
        weights: Option<F32>,
        out: Bf16,
        reap: Option<(F32, I32)>,
    ) -> Result<()> {
        let grid = g.grid(w.n)?;
        let (sq, mx) = if let Some((sq, mx)) = reap {
            (sq.write([g.routes])?, mx.write([g.routes])?)
        } else {
            (Arg::Null, Arg::Null)
        };
        call!(
            func,
            s,
            grid,
            32,
            mid.read([g.routes, w.k])?,
            w.read(kind, mid)?,
            g.slots.read([g.groups])?,
            optional(w.inters, [g.groups])?,
            g.offsets.read([g.groups + 1])?,
            g.active.read([1])?,
            optional(weights, [g.routes])?,
            out.write([g.routes, w.n])?,
            sq,
            mx,
            g.routes,
            w.n,
            w.k,
            w.slots,
            w.hot,
            Arg::Stride(w.stride as u64),
            Arg::Stride(w.cold_stride as u64)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{Scalar, read, upload};

    struct Device<T>(DeviceBuf, PhantomData<T>);
    impl<T: Scalar> Device<T> {
        fn v(&self) -> Tensor<'_, T> {
            Tensor::new(&self.0).unwrap()
        }
    }
    struct Gpu {
        ctx: Arc<CudaContext>,
        s: Stream,
        op: DeepseekV4Ops,
    }
    impl Gpu {
        fn new() -> Self {
            let ctx = CudaContext::new(0).unwrap();
            let s = ctx.stream().unwrap();
            let op = DeepseekV4Ops::load(&ctx).unwrap();
            Self { ctx, s, op }
        }
        fn put<T: Scalar>(&self, v: &[T]) -> Device<T> {
            Device(upload(&self.ctx, &self.s, v), PhantomData)
        }
        fn zeros<T: Scalar>(&self, n: usize) -> Device<T> {
            self.put(&vec![T::default(); n])
        }
        fn get<T: Scalar>(&self, d: &Device<T>) -> Vec<T> {
            read(&self.s, &d.0)
        }
        fn bf(&self, x: &[f64]) -> Device<u16> {
            self.put(&x.iter().map(|v| bits(*v)).collect::<Vec<_>>())
        }
        fn f(&self, x: &[f64]) -> Device<f32> {
            self.put(&x.iter().map(|v| *v as f32).collect::<Vec<_>>())
        }
        fn check_b(&self, label: &str, buf: &Device<u16>, expected: &[f64], abs: f64, rel: f64) {
            let got = self.get(buf).into_iter().map(decode).collect::<Vec<_>>();
            compare(label, &got, expected, abs, rel)
        }
        fn check_f(&self, label: &str, buf: &Device<f32>, expected: &[f64], abs: f64, rel: f64) {
            let got = self.get(buf).into_iter().map(f64::from).collect::<Vec<_>>();
            compare(label, &got, expected, abs, rel)
        }
    }
    fn compare(label: &str, got: &[f64], want: &[f64], abs: f64, rel: f64) {
        assert_eq!(got.len(), want.len());
        let mut maximum = 0.0f64;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            if g == w {
                continue;
            }
            let error = (g - w).abs();
            assert!(
                error.is_finite() && error <= abs + rel * w.abs(),
                "{label}[{i}] GPU {g}, FP64 {w}, error {error}"
            );
            maximum = maximum.max(error);
        }
        eprintln!("{label} max_abs={maximum:.9e}");
    }
    fn bits(x: f64) -> u16 {
        let b = (x as f32).to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }
    fn decode(x: u16) -> f64 {
        f32::from_bits(u32::from(x) << 16) as f64
    }
    fn bf(x: f64) -> f64 {
        decode(bits(x))
    }
    fn fixture(n: usize, seed: usize, scale: f64) -> Vec<f64> {
        let mut state = seed as u32;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                bf(((state >> 8) as f64 / 8388608.0 - 1.) * scale)
            })
            .collect()
    }
    fn sigmoid(x: f64) -> f64 {
        1. / (1. + (-x).exp())
    }
    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
    fn rms(x: &[f64]) -> f64 {
        dot(x, x) / x.len() as f64
    }
    fn table(n: usize) -> Vec<f64> {
        (0..n * 64)
            .map(|i| {
                let angle = (i / 64) as f64 * ((i % 32) + 1) as f64 / 157.;
                f64::from(if i % 64 < 32 {
                    angle.cos()
                } else {
                    angle.sin()
                } as f32)
            })
            .collect()
    }
    fn rotate_tail(x: &mut [f64], cs: &[f64], inverse: bool) {
        let start = x.len() - 64;
        for (i, pair) in x[start..].chunks_exact_mut(2).enumerate() {
            let (c, s) = (cs[i], cs[32 + i] * if inverse { -1. } else { 1. });
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * c - b * s;
            pair[1] = b * c + a * s;
        }
    }

    fn fp8_value(v: u8) -> f64 {
        let exp = i32::from((v >> 3) & 15);
        let mant = f64::from(v & 7);
        let a = if v & 127 == 127 {
            0.
        } else if exp == 0 {
            mant / 512.
        } else {
            (1. + mant / 8.) * 2f64.powi(exp - 7)
        };
        if v >= 128 { -a } else { a }
    }

    #[test]
    fn fp8_layouts_mma_fallback_and_grouped_wo() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        for (bn, bk, k, rows) in [
            (1usize, 32usize, 320usize, 8usize),
            (32, 32, 96, 1),
            (128, 128, 160, 4),
            (32, 32, 71, 3),
        ] {
            let n = 135;
            let raw = (0..n * k).map(|i| (i * 37 + 5) as u8).collect::<Vec<_>>();
            let sc = (0..n.div_ceil(bn) * k.div_ceil(bk))
                .map(|i| 123 + (i * 7 % 6) as u8)
                .collect::<Vec<_>>();
            let sf = sc
                .iter()
                .map(|&b| 2f64.powi(b as i32 - 127) * 0.875)
                .collect::<Vec<_>>();
            let x = fixture(rows * k, 71, 0.25);
            let (dx, dw, db, df) = (gpu.bf(&x), gpu.put(&raw), gpu.put(&sc), gpu.f(&sf));
            let (out, deq) = (gpu.zeros(rows * n), gpu.zeros(n * k));
            for f in [true, false] {
                let mat = Fp8Matrix {
                    data: dw.v(),
                    scales: if f {
                        Fp8ScaleKind::F32(df.v())
                    } else {
                        Fp8ScaleKind::Ue8m0(db.v())
                    },
                    n: n as _,
                    k: k as _,
                    block_n: bn as _,
                    block_k: bk as _,
                };
                op.dequant_fp8_to_bf16(s, mat, deq.v()).unwrap();
                op.linear_fp8(s, dx.v(), mat, out.v(), rows as _).unwrap();
                let w = raw
                    .iter()
                    .enumerate()
                    .map(|(i, &b)| {
                        let j = i / k / bn * k.div_ceil(bk) + i % k / bk;
                        fp8_value(b)
                            * if f {
                                sf[j]
                            } else {
                                2f64.powi(sc[j] as i32 - 127)
                            }
                    })
                    .collect::<Vec<_>>();
                gpu.check_b(
                    "dequant",
                    &deq,
                    &w.iter().map(|&a| bf(a)).collect::<Vec<_>>(),
                    0.,
                    0.,
                );
                let mut y = vec![];
                for a in x.chunks(k) {
                    for b in w.chunks(k) {
                        y.push(bf(dot(a, b)));
                    }
                }
                gpu.check_b("linear", &out, &y, 0.0002, 0.008);
                assert!(op.linear_fp8(s, dx.v(), mat, out.v(), 9).is_err());
                assert!(
                    op.linear_fp8(s, dx.v(), mat, out.v().slice(0, n - 1).unwrap(), 1)
                        .is_err()
                );
            }
        }
        for (r, k) in [(11, 64), (1, 4096), (2, 33)] {
            let (groups, n) = (8, 19);
            let x = fixture(r * groups * k, 88, 0.125);
            let w = fixture(groups * n * k, 36, 0.25);
            let (a, b, out) = (gpu.bf(&x), gpu.bf(&w), gpu.zeros(r * groups * n));
            op.grouped_wo_a_bf16(
                s,
                a.v(),
                b.v(),
                out.v(),
                r as _,
                groups as _,
                k as _,
                n as _,
            )
            .unwrap();
            let mut y = vec![];
            for (i, v) in x.chunks(k).enumerate() {
                for j in 0..n {
                    y.push(bf(dot(v, &w[((i % groups) * n + j) * k..])));
                }
            }
            gpu.check_b("wo_a", &out, &y, 0.00001, 0.008);
        }
    }
    const FP4: [f64; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    fn nearest(x: f64, vals: &[f64]) -> f64 {
        let i = vals
            .iter()
            .enumerate()
            .min_by(|(i, a), (j, b)| {
                (*a - x.abs())
                    .abs()
                    .total_cmp(&(*b - x.abs()).abs())
                    .then((i % 2).cmp(&(j % 2)))
            })
            .unwrap()
            .0;
        vals[i].copysign(x)
    }
    fn quant(x: &mut [f64], block: usize, fp4: bool) {
        let fp8 = (0..127).map(fp8_value).collect::<Vec<_>>();
        for a in x.chunks_mut(block) {
            let max = a.iter().map(|v| v.abs()).fold(0., f64::max);
            let scale = if !fp4 {
                2f64.powf((max.max(1e-4) / 448.).log2().ceil())
            } else if block == 16 {
                nearest(max.max(6. / 512.) / 6., &fp8)
            } else {
                2f64.powf((max.max(6. * 2f64.powi(-126)) / 6.).log2().ceil())
            };
            for v in a {
                *v = bf(nearest(*v / scale, if fp4 { &FP4 } else { &fp8 }) * scale);
            }
        }
    }
    fn norm(x: &mut [f64], w: Option<&[f64]>, eps: f64) {
        let inv = 1. / (rms(x) + eps).sqrt();
        for (i, v) in x.iter_mut().enumerate() {
            *v = bf(*v * inv * w.map_or(1., |w| w[i]));
        }
    }
    fn rope(x: &mut [f64], cs: &[f64], inverse: bool) {
        rotate_tail(x, cs, inverse);
        for v in x {
            *v = bf(*v);
        }
    }
    fn hadamard(x: &mut [f64]) {
        let a = x.to_vec();
        for (i, v) in x.iter_mut().enumerate() {
            *v = bf(a
                .iter()
                .enumerate()
                .map(|(j, &z)| if (i & j).count_ones() % 2 == 0 { z } else { -z })
                .sum::<f64>()
                / 128f64.sqrt());
        }
    }
    #[test]
    fn qat_rounding_and_rope() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        for (block, fp4, active) in [
            (32, false, 512),
            (64, false, 448),
            (128, false, 512),
            (16, true, 512),
            (32, true, 512),
        ] {
            let mut x = fixture(1024, 551, 4.);
            x[..16].copy_from_slice(&[
                6., 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., -0.25, -0.75, -1.25, -1.75, -2.5, -3.5,
                -5., 0.,
            ]);
            x[64..128].fill(0.);
            x[128..192].fill(2f64.powi(-125));
            let a = gpu.bf(&x);
            if fp4 {
                op.fp4_quant_inplace(
                    s,
                    a.v(),
                    2,
                    512,
                    if block == 16 {
                        Fp4ScaleKind::E4M3
                    } else {
                        Fp4ScaleKind::E8M0
                    },
                )
                .unwrap();
            } else {
                op.act_quant_fp8_inplace(s, a.v(), 2, 512, active, block)
                    .unwrap();
            }
            for row in x.chunks_mut(512) {
                quant(&mut row[..active as usize], block as _, fp4);
            }
            gpu.check_b("qat", &a, &x, 0., 0.);
        }
        let cs = table(16);
        let dc = gpu.f(&cs);
        let p = gpu.put(&[3i32, 4]);
        for v41 in [true, false] {
            let mut x = fixture(512 * 6, 85, 0.5);
            let q = gpu.bf(&x);
            op.q_prep(s, q.v(), p.v(), dc.v(), 2, 3, (!v41).then_some(1e-6))
                .unwrap();
            for (i, a) in x.chunks_mut(512).enumerate() {
                if !v41 {
                    norm(a, None, 1e-6);
                }
                rope(a, &cs[(3 + i / 3) * 64..], false);
            }
            gpu.check_b("q", &q, &x, 0., 0.);
            op.inv_rope_o(s, q.v(), p.v(), dc.v(), 2, 3, v41).unwrap();
            for (i, a) in x.chunks_mut(512).enumerate() {
                rope(a, &cs[(3 + i / 3) * 64..], true);
                if v41 {
                    quant(a, 32, false);
                }
            }
            gpu.check_b("inv", &q, &x, 0., 0.);
            let mut idx = fixture(6 * 128, 42, 1.);
            let a = gpu.bf(&idx);
            op.idx_prep_q(s, a.v(), p.v(), dc.v(), 2, 3, !v41).unwrap();
            for (i, v) in idx.chunks_mut(128).enumerate() {
                rope(v, &cs[(3 + i / 3) * 64..], false);
                if !v41 {
                    hadamard(v);
                }
                quant(v, 32, true);
            }
            gpu.check_b("idx_q", &a, &idx, 0., 0.);
        }
    }

    #[test]
    fn compressor_chunk_invariance() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        for (ratio, d, len) in [
            (2usize, 512usize, 85usize),
            (4, 512, 85),
            (4, 128, 85),
            (128, 512, 277),
        ] {
            let coff = if ratio == 4 { 2 } else { 1 };
            let w = coff * d;
            let kv = fixture(len * w, 31, 1.);
            let scores = fixture(len * w, 24, 2.);
            let ape = if ratio == 2 {
                vec![0.; ratio * w]
            } else {
                fixture(ratio * w, 39, 1.)
            };
            let norm_w = fixture(d, 92, 1.);
            let cs = table(len);
            let (keys, logits, a, n, p, c) = (
                gpu.f(&kv),
                gpu.f(&scores),
                gpu.f(&ape),
                gpu.f(&norm_w),
                gpu.put(&(0..len as i32).collect::<Vec<_>>()),
                gpu.f(&cs),
            );
            let count = len / ratio;
            let run = |chunk: usize| {
                let state = gpu.zeros(coff * ratio * w);
                let gate = gpu.put(&vec![f32::NEG_INFINITY; coff * ratio * w]);
                let latent = gpu.zeros((count + 1) * d);
                let cache = gpu.zeros(count * d);
                for t in (0..len).step_by(chunk) {
                    let rows = chunk.min(len - t);
                    let cfg = Compression {
                        kv: keys.v().slice(t * w, rows * w).unwrap(),
                        score: logits.v().slice(t * w, rows * w).unwrap(),
                        ape: (ratio != 2).then_some(a.v()),
                        kv_state: state.v(),
                        score_state: gate.v(),
                        ratio: ratio as _,
                    };
                    let pos = p.v().slice(t, rows).unwrap();
                    let y = latent
                        .v()
                        .slice(t / ratio * d, rows.div_ceil(ratio) * d)
                        .unwrap();
                    op.compress_pool(s, cfg, pos, n.v(), y, rows as _, d as _, 1e-6)
                        .unwrap();
                    let mode = if d == 128 {
                        CacheMode::V4Idx
                    } else if ratio == 2 {
                        CacheMode::V41Kv
                    } else {
                        CacheMode::V4Kv
                    };
                    op.compress_store_kv(s, y, pos, c.v(), cache.v(), rows as _, ratio as _, mode)
                        .unwrap();
                }
                (
                    gpu.get(&state),
                    gpu.get(&gate),
                    gpu.get(&latent),
                    gpu.get(&cache),
                )
            };
            let one = run(len);
            for chunk in [37, 1] {
                let split = run(chunk);
                assert!(split == one, "ratio {ratio}, d {d}, chunk {chunk}");
            }
            let mut expected = vec![];
            for group in 0..count {
                let first = group * ratio;
                let mut pooled = vec![0.; d];
                for (i, v) in pooled.iter_mut().enumerate() {
                    let mut den = 0.;
                    for t in (if ratio == 4 {
                        first.saturating_sub(4)
                    } else {
                        first
                    })..first + ratio
                    {
                        let j = i + if ratio == 4 && t >= first { d } else { 0 };
                        let e = (scores[t * w + j] + ape[(t % ratio) * w + j]).exp();
                        den += e;
                        *v += kv[t * w + j] * e;
                    }
                    *v = bf(*v / den);
                }
                norm(&mut pooled, Some(&norm_w), 1e-6);
                expected.extend(pooled);
            }
            let got = one.2[..count * d]
                .iter()
                .copied()
                .map(decode)
                .collect::<Vec<_>>();
            compare("pooled", &got, &expected, 0.00001, 0.01);
            // Isolate the cache transform from any pool rounding at BF16 boundaries.
            let mut stored = got;
            for (i, v) in stored.chunks_mut(d).enumerate() {
                rope(v, &cs[i * ratio * 64..], false);
                if d == 128 {
                    hadamard(v);
                    quant(v, 32, true);
                } else if ratio == 2 {
                    quant(v, 16, true);
                } else {
                    quant(&mut v[..448], 64, false);
                }
            }
            compare(
                "cache",
                &one.3.into_iter().map(decode).collect::<Vec<_>>(),
                &stored,
                0.,
                0.,
            );
            for slot in 0..coff * ratio {
                let j = slot % ratio;
                let t = if ratio == 4 && slot < ratio {
                    (count - 1) * ratio + j
                } else {
                    (len - 1 - j) / ratio * ratio + j
                };
                for col in 0..w {
                    assert_eq!(one.0[slot * w + col], kv[t * w + col] as f32);
                    assert_eq!(
                        one.1[slot * w + col],
                        (scores[t * w + col] + ape[j * w + col]) as f32
                    );
                }
            }
        }
    }
    #[test]
    fn indexer_scores_candidates_and_sorted_selection() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let width = 2048 * 8 + 13;
        let mut src = vec![1f32; width];
        src[8] = 2.;
        src[width - 1] = -99.;
        let scores = gpu.put(&src);
        let pos = gpu.put(&[width as i32 - 1]);
        let mask = gpu.zeros(width);
        op.select_candidate_blocks(s, scores.v(), pos.v(), mask.v(), 1, width as _, 1, 2048)
            .unwrap();
        let keep = gpu.get(&mask);
        for (i, &v) in keep.iter().enumerate() {
            assert_eq!(v, u8::from(i / 8 < 2047 || i / 8 == 2049));
        }
        let cs = table(16);
        let c = gpu.f(&cs);
        let p = gpu.put(&[3i32, 4]);
        let mut x = fixture(1024, 4, 1.);
        let input = gpu.bf(&x);
        let norm_w = vec![1.; 512];
        let n = gpu.f(&norm_w);
        let y = gpu.zeros(1024);
        op.compress_direct(s, input.v(), n.v(), y.v(), 2, 1e-20)
            .unwrap();
        for a in x.chunks_mut(512) {
            norm(a, None, 1e-20);
        }
        gpu.check_b("direct", &y, &x, 0., 0.);
        let k = gpu.zeros(5 * 128);
        let mut ref_k = vec![0.; 5 * 128];
        for (r, v) in ref_k[3 * 128..].chunks_mut(128).enumerate() {
            v.copy_from_slice(&x[r * 128..(r + 1) * 128]);
            rope(v, &cs[(r + 3) * 64..], false);
            quant(v, 32, true);
        }
        op.idx_prep_k(s, y.v(), p.v(), c.v(), k.v(), 2, 1, false)
            .unwrap();
        gpu.check_b("idx_k", &k, &ref_k, 0., 0.);
        for heads in [32usize, 64] {
            let width = 75usize;
            let pos = [0i32, 18, 149];
            let p = gpu.put(&pos);
            let q = fixture(3 * heads * 128, 55, 0.5);
            let k = fixture(width * 128, 31, 0.5);
            let w = fixture(3 * heads, 22, 1.);
            let (dq, dk, dw) = (gpu.bf(&q), gpu.bf(&k), gpu.bf(&w));
            let scores = gpu.zeros(3 * width);
            let idx = gpu.zeros(3 * 13);
            let m = gpu.zeros(3 * width);
            let candidates = gpu.put(&(0..3 * width).map(|i| -(i as f32)).collect::<Vec<_>>());
            op.select_candidate_blocks(s, candidates.v(), p.v(), m.v(), 3, width as _, 2, 3)
                .unwrap();
            let mask = gpu.get(&m);
            let mut want = vec![];
            let mut top = vec![];
            for r in 0..3 {
                let len = (pos[r] as usize + 1) / 2;
                let mut valid = vec![];
                for j in 0..width {
                    let live =
                        len > 0 && (j / 8 < 2 || j / 8 == (len - 1) / 8) && j / 8 < len.div_ceil(8);
                    assert_eq!(mask[r * width + j] != 0, live);
                    if j >= len || !live {
                        want.push(f64::NEG_INFINITY);
                        continue;
                    }
                    let score = (0..heads)
                        .map(|h| {
                            dot(&q[(r * heads + h) * 128..], &k[j * 128..(j + 1) * 128]).max(0.)
                                * w[r * heads + h]
                        })
                        .sum::<f64>()
                        / ((heads * 128) as f64).sqrt();
                    want.push(score);
                    valid.push((score, j as i32));
                }
                valid.sort_by(|a, b| b.0.total_cmp(&a.0));
                valid.truncate(13);
                valid.sort_by_key(|a| a.1);
                top.extend(valid.iter().map(|a| a.1 + 128));
                top.resize((r + 1) * 13, -1);
            }
            op.idx_score(
                s,
                dq.v(),
                dk.v(),
                dw.v(),
                p.v(),
                Some(m.v()),
                scores.v(),
                3,
                heads as _,
                width as _,
                2,
            )
            .unwrap();
            gpu.check_f("index", &scores, &want, 2e-6, 1e-5);
            op.idx_topk(s, scores.v(), p.v(), idx.v(), 3, width as _, 2, 13, 128)
                .unwrap();
            assert_eq!(gpu.get(&idx), top);
        }
        let ties = gpu.put(&[f32::NAN, 2., -0., 0., 3., 2., f32::NEG_INFINITY]);
        let out = gpu.zeros(4);
        op.idx_topk(s, ties.v(), pos.v(), out.v(), 1, 7, 1, 4, 0)
            .unwrap();
        assert_eq!(gpu.get(&out), [1, 2, 4, 5]);
    }

    #[test]
    fn hyperconnections_sinkhorn_and_pipelined_pre() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        for (d, eps) in [(5120usize, 1e-20f64), (4096, 1e-6)] {
            let mut res = fixture(8 * d, 6, 0.3);
            for v in &mut res[..4 * d] {
                *v = bf(*v * eps.sqrt());
            }
            let proj = fixture(24 * 4 * d, 46, 0.0078125);
            let scale = [0.5, 0.25, 0.75];
            let base = fixture(24, 26, 0.25);
            let norm_w = fixture(d, 9, 1.);
            let (dr, df, ds, db, dn) = (
                gpu.bf(&res),
                gpu.f(&proj),
                gpu.f(&scale),
                gpu.f(&base),
                gpu.f(&norm_w),
            );
            let (pre, post, comb, y, z, head, mean) = (
                gpu.zeros(8),
                gpu.zeros(8),
                gpu.zeros(32),
                gpu.zeros(2 * d),
                gpu.zeros(8 * d),
                gpu.zeros(2 * d),
                gpu.zeros(2 * d),
            );
            op.mhc_mixes(
                s,
                dr.v(),
                df.v(),
                ds.v(),
                db.v(),
                pre.v(),
                post.v(),
                comb.v(),
                2,
                d as _,
                eps as _,
                1e-6,
                20,
            )
            .unwrap();
            let mut pre_ref = vec![];
            let mut post_ref = vec![];
            let mut comb_ref = vec![];
            for row in res.chunks(4 * d) {
                let inv = 1. / (rms(row) + eps).sqrt();
                let m = proj
                    .chunks(4 * d)
                    .enumerate()
                    .map(|(i, w)| dot(row, w) * inv * scale[(i / 4).min(2)] + base[i])
                    .collect::<Vec<_>>();
                pre_ref.extend(m[..4].iter().map(|&a| sigmoid(a) + 1e-6));
                post_ref.extend(m[4..8].iter().map(|&a| 2. * sigmoid(a)));
                let mut c = m[8..].iter().map(|v| v.exp()).collect::<Vec<_>>();
                for it in 0..20 {
                    for a in c.chunks_mut(4) {
                        let sum = a.iter().sum::<f64>() + if it == 0 { 0. } else { 1e-6 };
                        for v in a {
                            *v = *v / sum + if it == 0 { 1e-6 } else { 0. };
                        }
                    }
                    for j in 0..4 {
                        let sum = c[j..].iter().step_by(4).sum::<f64>() + 1e-6;
                        for v in c[j..].iter_mut().step_by(4) {
                            *v /= sum;
                        }
                    }
                }
                comb_ref.extend(c);
            }
            gpu.check_f("pre", &pre, &pre_ref, 1e-6, 1e-6);
            gpu.check_f("post", &post, &post_ref, 1e-6, 1e-6);
            gpu.check_f("comb", &comb, &comb_ref, 1e-6, 1e-6);
            let prev = fixture(8, 77, 0.5);
            let dp = gpu.f(&prev);
            op.mhc_pre_norm(s, dr.v(), dp.v(), Some(dn.v()), y.v(), 2, d as _, eps as _)
                .unwrap();
            op.hc_head_norm(
                s,
                dr.v(),
                df.v(),
                ds.v(),
                db.v(),
                dn.v(),
                head.v(),
                2,
                d as _,
                eps as _,
                1e-6,
            )
            .unwrap();
            op.stream_mean_bf16(s, dr.v(), mean.v(), 2, d as _).unwrap();
            op.mhc_post(s, dr.v(), y.v(), post.v(), comb.v(), z.v(), 2, d as _)
                .unwrap();
            let collapse = |weights: &[f64], normalize: bool| {
                let mut v = vec![];
                for (r, row) in res.chunks(4 * d).enumerate() {
                    let mut h = (0..d)
                        .map(|i| bf((0..4).map(|j| row[j * d + i] * weights[r * 4 + j]).sum()))
                        .collect::<Vec<_>>();
                    if normalize {
                        norm(&mut h, Some(&norm_w), eps);
                    }
                    v.extend(h);
                }
                v
            };
            gpu.check_b("collapse", &y, &collapse(&prev, true), 1e-6, 0.009);
            gpu.check_b("head", &head, &collapse(&pre_ref, true), 0.00001, 0.01);
            gpu.check_b("mean", &mean, &collapse(&[0.25; 8], false), 1e-16, 0.008);
            let yr = gpu.get(&y);
            let want = (0..8 * d)
                .map(|i| {
                    let r = i / (4 * d);
                    let j = i / d % 4;
                    bf(post_ref[r * 4 + j] * decode(yr[r * d + i % d])
                        + (0..4)
                            .map(|a| comb_ref[r * 16 + a * 4 + j] * res[(r * 4 + a) * d + i % d])
                            .sum::<f64>())
                })
                .collect::<Vec<_>>();
            gpu.check_b("mhc_post", &z, &want, 1e-6, 0.009);
        }
    }

    #[test]
    fn engram_embedding_gate_and_mask() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let raw = (0..1536).map(|i| (i * 39 + 13) as u8).collect::<Vec<_>>();
        let scales = (0..48)
            .map(|i| [0, 1, 123, 127, 128, 255][i % 6])
            .collect::<Vec<u8>>();
        let (a, b, y) = (gpu.put(&raw), gpu.put(&scales), gpu.zeros(raw.len()));
        op.engram_dequant_rows(s, a.v(), b.v(), y.v(), 2, 3)
            .unwrap();
        let expected = raw
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let sc = scales[i / 32];
                if sc == 255 {
                    0.
                } else {
                    bf(fp8_value(x) * 2f64.powi(sc as i32 - 127))
                }
            })
            .collect::<Vec<_>>();
        gpu.check_b("engram dequant", &y, &expected, 0., 0.);
        let d = 5120;
        let mut h = fixture(8 * d, 17, 0.125);
        let kv = fixture(10 * d, 55, 0.25);
        let w = fixture(4 * d, 29, 1.);
        h[..d].fill(0.);
        let (dh, dk, dw, mask) = (gpu.bf(&h), gpu.bf(&kv), gpu.f(&w), gpu.put(&[1u8, 0]));
        op.engram_gate_add(s, dh.v(), dk.v(), dw.v(), Some(mask.v()), 2, d as _, 1e-20)
            .unwrap();
        for j in 0..4 {
            let a = &mut h[j * d..(j + 1) * d];
            let b = &kv[j * d..(j + 1) * d];
            let z = (0..d).map(|i| a[i] * b[i] * w[j * d + i]).sum::<f64>()
                / ((rms(a) + 1e-20) * (rms(b) + 1e-20) * d as f64).sqrt();
            let gate = sigmoid(z.abs().max(1e-6).sqrt().copysign(z));
            for i in 0..d {
                a[i] = bf(a[i] + gate * kv[4 * d + i]);
            }
        }
        gpu.check_b("engram gate", &dh, &h, 1e-7, 0.008);
        assert_eq!(
            gpu.get(&dh)[4 * d..],
            h[4 * d..].iter().map(|&v| bits(v)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn dspark_ring_only_prefill_last_row_wins() {
        let gpu = Gpu::new();
        let x = fixture(256 * 512, 15, 0.25);
        let w = fixture(512, 52, 1.);
        let cs = table(256);
        let (kv, weight, table) = (gpu.bf(&x), gpu.f(&w), gpu.f(&cs));
        let pos = gpu.put(&(0..256i32).collect::<Vec<_>>());
        for (rows, window) in [(1, 8), (3, 8), (8, 8), (23, 8), (256, 128)] {
            let mut expected = vec![7.; window * 512];
            let ring = gpu.bf(&expected);
            gpu.op
                .win_kv_insert(
                    &gpu.s,
                    kv.v(),
                    weight.v(),
                    pos.v(),
                    table.v(),
                    ring.v(),
                    None,
                    None,
                    rows,
                    1e-6,
                    true,
                )
                .unwrap();
            for (p, row) in x.chunks_exact(512).take(rows as usize).enumerate() {
                let i = p % window * 512;
                let dst = &mut expected[i..i + 512];
                dst.copy_from_slice(row);
                norm(dst, Some(&w), 1e-6);
                rope(dst, &cs[p * 64..], false);
                quant(dst, 32, false);
            }
            gpu.check_b("DSpark prefill", &ring, &expected, 0., 0.);
        }
    }

    #[test]
    fn dspark_private_kv_matches_v41_and_fp64() {
        let gpu = Gpu::new();
        let mut x = fixture(5 * 512, 912, 1.5);
        x[..512].fill(0.);
        x[512..544].fill(2f64.powi(-24));
        let w = fixture(512, 52, 1.25);
        let cs = table(8);
        let pos = gpu.put(&[3i32, 4, 5, 6, 7]);
        let (kv, weight, table) = (gpu.bf(&x), gpu.f(&w), gpu.f(&cs));
        let (ring, linear) = (gpu.zeros(512), gpu.zeros(x.len()));
        let eps = 1e-4;
        gpu.op
            .win_kv_insert(
                &gpu.s,
                kv.v(),
                weight.v(),
                pos.v(),
                table.v(),
                ring.v(),
                Some(linear.v()),
                None,
                5,
                eps,
                true,
            )
            .unwrap();
        gpu.op
            .dspark_kv_prep(&gpu.s, kv.v(), weight.v(), pos.v(), table.v(), 5, eps)
            .unwrap();
        assert_eq!(gpu.get(&kv), gpu.get(&linear));
        for (r, row) in x.chunks_exact_mut(512).enumerate() {
            norm(row, Some(&w), f64::from(eps));
            rope(row, &cs[(r + 3) * 64..], false);
            quant(row, 32, false);
        }
        gpu.check_b("DSpark private KV", &kv, &x, 0., 0.);

        let invalid = gpu.put(&[-1i32, 8]);
        gpu.op
            .dspark_kv_prep(&gpu.s, kv.v(), weight.v(), invalid.v(), table.v(), 2, eps)
            .unwrap();
        assert_eq!(gpu.get(&kv), gpu.get(&linear));
    }

    #[test]
    fn dspark_all_queries_see_all_drafts() {
        let gpu = Gpu::new();
        let (window, heads) = (128usize, 3usize);
        let ring = fixture(window * 512, 33, 0.5);
        let sink = [-2., 1., 6.];
        let (dring, dsink) = (gpu.bf(&ring), gpu.f(&sink));
        for (block, valid) in [(5, 0), (5, 1), (5, 3), (5, window), (1, 0)] {
            let q = fixture(block * heads * 512, 61, 0.75);
            let draft = fixture(block * 512, 411, 1.);
            let (dq, dd, out) = (gpu.bf(&q), gpu.bf(&draft), gpu.zeros(q.len()));
            gpu.op
                .dspark_attend(
                    &gpu.s,
                    dq.v(),
                    dring.v(),
                    dd.v(),
                    dsink.v(),
                    out.v(),
                    window as _,
                    valid as _,
                    block as _,
                    heads as _,
                )
                .unwrap();

            // Give each sparse attention query the same end position in a dense snapshot.
            let keys = [&ring[..valid * 512], &draft].concat();
            let dense = gpu.bf(&keys);
            let end = gpu.put(&vec![(valid + block - 1) as i32; block]);
            let other = gpu.zeros(q.len());
            gpu.op
                .sparse_attend(
                    &gpu.s,
                    dq.v(),
                    Window::Linear(dense.v()),
                    (valid + block) as _,
                    None,
                    dsink.v(),
                    end.v(),
                    other.v(),
                    block as _,
                    heads as _,
                )
                .unwrap();
            assert_eq!(gpu.get(&out), gpu.get(&other));

            let mut expected = Vec::with_capacity(q.len());
            for (i, query) in q.chunks_exact(512).enumerate() {
                let mut total = sink[i % heads].exp();
                let mut y = [0.; 512];
                for key in keys.chunks_exact(512) {
                    let weight = (dot(query, key) / 512f64.sqrt()).exp();
                    total += weight;
                    for (v, k) in y.iter_mut().zip(key) {
                        *v += weight * k;
                    }
                }
                expected.extend(y.map(|v| bf(v / total)));
            }
            gpu.check_b(
                &format!("DSpark block={block} valid={valid}"),
                &out,
                &expected,
                1e-7,
                0.009,
            );
        }
    }

    #[test]
    fn dspark_head_limit_with_full_sized_buffers() {
        let gpu = Gpu::new();
        let q = gpu.zeros(1025 * 512);
        let out = gpu.zeros(1025 * 512);
        let sink = gpu.zeros(1025);
        let kv = gpu.bf(&[1.; 512]);
        let attend = |heads| {
            gpu.op.dspark_attend(
                &gpu.s,
                q.v(),
                kv.v(),
                kv.v(),
                sink.v(),
                out.v(),
                1,
                0,
                1,
                heads,
            )
        };
        assert!(attend(1025).is_err());
        attend(1024).unwrap();
        // One unit value with the same logit as the zero-valued sink.
        let y = gpu.get(&out);
        assert!(y[..1024 * 512].iter().all(|&v| v == bits(0.5)));
        assert!(y[1024 * 512..].iter().all(|&v| v == 0));
    }

    #[test]
    fn dspark_strided_mean_preserves_other_taps() {
        let gpu = Gpu::new();
        let (rows, d, n) = (5usize, 259usize, 3usize);
        let mut expected = vec![9.; rows * n * d];
        let taps = gpu.bf(&expected);
        for slot in [2, 0, 1] {
            let h = fixture(rows * 4 * d, 37 + slot, 2.);
            let input = gpu.bf(&h);
            gpu.op
                .stream_mean_tap(
                    &gpu.s,
                    input.v(),
                    taps.v(),
                    rows as _,
                    d as _,
                    n as _,
                    slot as _,
                )
                .unwrap();
            for (r, row) in h.chunks_exact(4 * d).enumerate() {
                for c in 0..d {
                    let sum = row.chunks_exact(d).map(|s| s[c]).sum::<f64>();
                    expected[(r * n + slot) * d + c] = bf(sum * 0.25);
                }
            }
            gpu.check_b("DSpark tap", &taps, &expected, 0., 0.);
        }
    }

    #[test]
    fn vision_split_swiglu_unclamped() {
        let gpu = Gpu::new();
        for inter in [1, 9, 2816] {
            let mut x = fixture(3 * 2 * inter, 412, 4.);
            let extreme = [-100., -80., -20., -1., 0., 1., 20., 80., 100.];
            if inter >= extreme.len() {
                x[..extreme.len()].copy_from_slice(&extreme);
                x[inter..inter + extreme.len()].fill(32.);
            }
            let (input, out) = (gpu.bf(&x), gpu.zeros(3 * inter));
            gpu.op
                .swiglu_split_bf16(&gpu.s, input.v(), out.v(), 3, inter as _)
                .unwrap();
            let mut expected = Vec::with_capacity(3 * inter);
            for row in x.chunks_exact(2 * inter) {
                let (gate, up) = row.split_at(inter);
                expected.extend(
                    gate.iter()
                        .zip(up)
                        .map(|(&g, &u)| bf(bf(g * sigmoid(g)) * u)),
                );
            }
            gpu.check_b("ViT split SwiGLU", &out, &expected, 0., 0.);
        }
    }

    #[test]
    fn vision_unfold_channel_major_with_padding() {
        let gpu = Gpu::new();
        for (nh, nw, d, r) in [
            (6, 9, 35, 3),
            (7, 11, 7, 3),
            (10, 10, 4, 3),
            (1, 2, 1, 3),
            (2, 3, 5, 1),
        ] {
            let x = fixture(nh * nw * d, 71, 1.);
            let mut expected = Vec::new();
            for y0 in (0..nh).step_by(r) {
                for x0 in (0..nw).step_by(r) {
                    for c in 0..d {
                        for y in y0..y0 + r {
                            for col in x0..x0 + r {
                                expected.push(if y < nh && col < nw {
                                    x[(y * nw + col) * d + c]
                                } else {
                                    0.
                                });
                            }
                        }
                    }
                }
            }
            let (input, out) = (gpu.bf(&x), gpu.bf(&vec![-7.; expected.len()]));
            gpu.op
                .aligner_unfold_bf16(&gpu.s, input.v(), out.v(), nh as _, nw as _, d as _, r as _)
                .unwrap();
            gpu.check_b("aligner unfold", &out, &expected, 0., 0.);
        }
    }

    #[test]
    fn dspark_and_vision_reject_invalid_views_before_launch() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let x = gpu.zeros::<u16>(2048);
        let y = gpu.zeros::<u16>(2048);
        let pos = gpu.zeros::<i32>(1);
        let f = gpu.zeros::<f32>(512);
        let (x, y, f) = (x.v(), y.v(), f.v());
        assert!(op.dspark_kv_prep(s, x, f, pos.v(), f, 1, 0.).is_err());
        assert!(
            op.dspark_kv_prep(s, x, f, pos.v(), f.slice(0, 63).unwrap(), 1, 1e-6)
                .is_err()
        );
        let attend =
            |valid, block, heads| op.dspark_attend(s, x, x, x, f, y, 4, valid, block, heads);
        for (valid, block, heads) in [(5, 1, 1), (0, 0, 1), (0, 1, 0), (1, u32::MAX, 1)] {
            assert!(attend(valid, block, heads).is_err());
        }
        assert!(op.dspark_attend(s, x, x, x, f, x, 4, 1, 1, 1).is_err());
        assert!(op.stream_mean_tap(s, x, y, 1, 512, 0, 0).is_err());
        assert!(op.stream_mean_tap(s, x, y, 1, 512, 3, 3).is_err());
        assert!(op.stream_mean_tap(s, x, y, 1, 0, 3, 0).is_err());
        assert!(op.stream_mean_tap(s, x, y, 1, 512, 5, 0).is_err());
        assert!(op.swiglu_split_bf16(s, x, y, 1, 1025).is_err());
        assert!(op.swiglu_split_bf16(s, x, x, 1, 1).is_err());
        let unfold = |nh, nw, d, r| op.aligner_unfold_bf16(s, x, y, nh, nw, d, r);
        assert!(unfold(2, 3, 4, 0).is_err());
        assert!(unfold(2, 3, 0, 3).is_err());
        assert!(unfold(1, 1, 1, 65536).is_err());
        let big = i32::MAX as u32;
        assert!(unfold(big, big, 1, 1).is_err());
        assert!(unfold(1, 1, big, big).is_err());
        // 7*11*17 fits the input, but the padded 9*12*17 needs 1836 outputs.
        assert!(
            op.aligner_unfold_bf16(s, x, y.slice(0, 1835).unwrap(), 7, 11, 17, 3)
                .is_err()
        );
        assert!(
            op.aligner_unfold_bf16(s, x.slice(0, 1308).unwrap(), y, 7, 11, 17, 3)
                .is_err()
        );
    }

    #[test]
    fn window_snapshot_sparse_and_hca() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let (prefix, rows, win, heads) = (131usize, 5usize, 128usize, 3usize);
        let len = prefix + rows;
        let x = fixture(len * 512, 15, 0.25);
        let q = fixture(rows * heads * 512, 9, 0.0625);
        let comp = fixture(68 * 512, 59, 0.5);
        let norm_w = fixture(512, 52, 1.);
        let cs = table(len);
        let sink = [-2., 1., 6.];
        let (dx, dq, dc, dn, ds, dt) = (
            gpu.bf(&x),
            gpu.bf(&q),
            gpu.bf(&comp),
            gpu.f(&norm_w),
            gpu.f(&sink),
            gpu.f(&cs),
        );
        let pos = gpu.put(&(0..len as i32).collect::<Vec<_>>());
        let idx = gpu.put(&[
            -1i32, -1, -1, 128, 131, 195, 128, 130, 199, 127, -1, 130, 128, 130, 195,
        ]);
        let p = pos.v().slice(prefix, rows).unwrap();
        for v41 in [true, false] {
            let ring = gpu.zeros(win * 512);
            let history = gpu.zeros(win * 512);
            let lin = gpu.zeros(len * 512);
            let out = gpu.zeros(q.len());
            let alt = gpu.zeros(q.len());
            let last = gpu.zeros(heads * 512);
            for (t, count) in [(0, prefix), (prefix, rows)] {
                op.win_kv_insert(
                    s,
                    dx.v().slice(t * 512, count * 512).unwrap(),
                    dn.v(),
                    pos.v().slice(t, count).unwrap(),
                    dt.v(),
                    ring.v(),
                    Some(lin.v().slice(t * 512, count * 512).unwrap()),
                    (t > 0).then_some(history.v()),
                    count as _,
                    1e-6,
                    v41,
                )
                .unwrap();
            }
            let mut kv = x.clone();
            for (r, a) in kv.chunks_mut(512).enumerate() {
                norm(a, Some(&norm_w), 1e-6);
                rope(a, &cs[r * 64..], false);
                if v41 {
                    quant(a, 32, false);
                } else {
                    quant(&mut a[..448], 64, false);
                }
            }
            gpu.check_b("window", &lin, &kv, 0., 0.);
            let linear = gpu.get(&lin);
            let ring_rows = gpu.get(&ring);
            let old = gpu.get(&history);
            for end in [prefix, len] {
                for i in end - win..end {
                    let a = if end == prefix { &old } else { &ring_rows };
                    assert_eq!(
                        &a[i % win * 512..(i % win + 1) * 512],
                        &linear[i * 512..(i + 1) * 512]
                    );
                }
            }
            let ratio = if v41 { 2 } else { 128 };
            let cache = Some(Compressed {
                cache: dc.v(),
                ratio,
                indices: v41.then_some((idx.v(), 3, 128)),
            });
            op.sparse_attend(
                s,
                dq.v(),
                Window::Linear(lin.v()),
                win as _,
                cache,
                ds.v(),
                p,
                out.v(),
                rows as _,
                heads as _,
            )
            .unwrap();
            op.sparse_attend(
                s,
                dq.v(),
                Window::Chunk {
                    history: history.v(),
                    linear: lin.v().slice(prefix * 512, rows * 512).unwrap(),
                },
                win as _,
                cache,
                ds.v(),
                p,
                alt.v(),
                rows as _,
                heads as _,
            )
            .unwrap();
            assert_eq!(gpu.get(&out), gpu.get(&alt));
            let indices = gpu.get(&idx);
            let mut expected = vec![];
            for t in 0..rows {
                let end = prefix + t + 1;
                let mut keys = kv[(end - win) * 512..end * 512]
                    .chunks(512)
                    .collect::<Vec<_>>();
                for j in if v41 {
                    indices[3 * t..3 * t + 3].iter().map(|i| i - 128).collect()
                } else {
                    vec![0]
                } {
                    if j >= 0 && (j as usize) < end / ratio as usize {
                        keys.push(&comp[j as usize * 512..(j as usize + 1) * 512]);
                    }
                }
                for h in 0..heads {
                    let query = &q[(t * heads + h) * 512..(t * heads + h + 1) * 512];
                    let mut y = [0.; 512];
                    let mut total = sink[h].exp();
                    for key in &keys {
                        let w = (dot(query, key) / 512f64.sqrt()).exp();
                        total += w;
                        for i in 0..512 {
                            y[i] += w * key[i];
                        }
                    }
                    expected.extend(y.map(|v| bf(v / total)));
                }
            }
            gpu.check_b("attention", &out, &expected, 1e-7, 0.009);
            let cache = Some(Compressed {
                cache: dc.v(),
                ratio,
                indices: v41.then_some((idx.v().slice(12, 3).unwrap(), 3, 128)),
            });
            op.sparse_attend(
                s,
                dq.v().slice((rows - 1) * heads * 512, heads * 512).unwrap(),
                Window::Ring(ring.v()),
                win as _,
                cache,
                ds.v(),
                p.slice(rows - 1, 1).unwrap(),
                last.v(),
                1,
                heads as _,
            )
            .unwrap();
            assert_eq!(gpu.get(&last), gpu.get(&out)[(rows - 1) * heads * 512..]);
        }
    }

    #[test]
    fn router_hash_vision_pruning_and_swiglu() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let x = [
            -3f32,
            2.,
            3.,
            8.,
            f32::NAN,
            4000.,
            4.,
            -1.,
            0.,
            1.,
            2.,
            3.,
            f32::NAN,
            4000.,
            4.,
            -1.,
        ];
        let logits = gpu.put(&x);
        let bias = gpu.put(&[0f32, 4., 0., -1., 6., f32::NEG_INFINITY, 2., 0.]);
        let vl = gpu.put(&[3f32, 4., 0., -1., 0., f32::NEG_INFINITY, -2., 0.]);
        let mask = gpu.put(&[0u8, 1]);
        let tid = gpu.put(&[1i32, 0]);
        let table = gpu.put(&[5i32, 0, 6, 2, 3, 0]);
        let ids = gpu.zeros(6);
        let weights = gpu.zeros(6);
        for hash in [false, true] {
            let mode = if hash {
                Routing::Hash {
                    tid2eid: table.v(),
                    token_ids: tid.v(),
                }
            } else {
                Routing::Score {
                    bias: Some(bias.v()),
                    vision: Some((vl.v(), mask.v())),
                }
            };
            op.router_sqrtsoftplus(
                s,
                logits.v(),
                mode,
                ids.v(),
                weights.v(),
                2,
                8,
                3,
                2.,
                1.25,
                true,
                1e-20,
            )
            .unwrap();
            let want = if hash {
                [2, 3, 0, 5, 0, 6]
            } else {
                [1, 6, 2, 1, 0, 2]
            };
            assert_eq!(gpu.get(&ids), want);
            let mut w = vec![];
            for (r, indices) in want.chunks(3).enumerate() {
                let scores = indices
                    .iter()
                    .map(|&i| {
                        let a = x[r * 8 + i as usize] as f64 / 2.;
                        (a.max(0.) + (-a.abs()).exp().ln_1p()).sqrt()
                    })
                    .collect::<Vec<_>>();
                let sum = scores.iter().sum::<f64>();
                w.extend(scores.iter().map(|a| a / sum * 1.25));
            }
            gpu.check_f("router", &weights, &w, 1e-7, 1e-6);
        }
        let pruned = gpu.put(&[f32::NEG_INFINITY; 8]);
        op.router_sqrtsoftplus(
            s,
            logits.v(),
            Routing::Score {
                bias: Some(pruned.v()),
                vision: None,
            },
            ids.v(),
            weights.v(),
            2,
            8,
            3,
            1.,
            1.,
            true,
            0.,
        )
        .unwrap();
        assert_eq!(gpu.get(&ids), [-1; 6]);
        assert_eq!(gpu.get(&weights), [0.; 6]);
        let bad = gpu.put(&[1i32, 0, 3, -2, 4, 8]);
        let map = gpu.put(&[11i32, 22, 33, 44]);
        op.map_expert_slots(s, bad.v(), map.v(), ids.v(), 6, 4)
            .unwrap();
        assert_eq!(gpu.get(&ids), [22, 11, 44, -1, -1, -1]);
        let g = fixture(514, 45, 12.);
        let u = fixture(514, 12, 12.);
        let (dg, du, dw, y) = (
            gpu.bf(&g),
            gpu.bf(&u),
            gpu.f(&[0.125, 0.75]),
            gpu.zeros(514),
        );
        for limit in [0., 3.] {
            op.swiglu_clamped_bf16(s, dg.v(), du.v(), Some(dw.v()), y.v(), 2, 257, limit)
                .unwrap();
            let want = (0..514)
                .map(|i| {
                    let a = if limit > 0. { g[i].min(3.) } else { g[i] };
                    let b = if limit > 0. {
                        u[i].clamp(-3., 3.)
                    } else {
                        u[i]
                    };
                    bf(a * sigmoid(a) * b * [0.125, 0.75][i / 257])
                })
                .collect::<Vec<_>>();
            gpu.check_b("swiglu", &y, &want, 1e-7, 0.008);
        }
    }

    fn expert_fixture(
        kind: ExpertKind,
        n: usize,
        k: usize,
        seed: usize,
    ) -> (Vec<u8>, usize, Vec<f64>) {
        let fp4 = kind == ExpertKind::Mxfp4;
        let packed = if fp4 { n * k / 2 } else { n * k };
        let stride = packed + n * k / 32 + 32;
        let mut bytes = vec![0u8; 2 * stride];
        let mut vals = vec![];
        let mut state = seed as u32;
        for slot in 0..2 {
            let offset = slot * stride;
            for i in 0..n * k / 32 {
                bytes[offset + packed + i] = 123 + ((i + slot) % 3) as u8;
            }
            for i in 0..n * k {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let code = (state >> 24) as u8;
                let raw = if fp4 {
                    bytes[offset + i / 2] |= (code & 15) << (4 * (i % 2));
                    FP4[(code & 7) as usize] * if code & 8 != 0 { -1. } else { 1. }
                } else {
                    let v = code & 128 | ((code & 63) + 16);
                    bytes[offset + i] = v;
                    fp8_value(v)
                };
                vals.push(raw * 2f64.powi(bytes[offset + packed + i / 32] as i32 - 127));
            }
        }
        (bytes, stride, vals)
    }
    #[test]
    fn native_mx_decode_prefill_and_reap() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let (rows, d, h) = (11usize, 96usize, 64usize);
        let routes = rows * 2;
        let x = fixture(rows * d, 202, 0.5);
        let tokens = (0..routes).map(|i| (i % rows) as i32).collect::<Vec<_>>();
        let weights = (0..routes)
            .map(|i| if i % 2 == 0 { 0.25 } else { 0.75 })
            .collect::<Vec<_>>();
        let slots = (0..routes)
            .map(|i| {
                if i == routes - 1 {
                    -1i32
                } else {
                    (i % 2) as i32
                }
            })
            .collect::<Vec<_>>();
        let sorted = (0..routes)
            .map(|i| (i % rows) * 2 + i / rows)
            .collect::<Vec<_>>();
        let sw = sorted.iter().map(|&i| weights[i]).collect::<Vec<_>>();
        let (dx, dt, dw, ds, dsw) = (
            gpu.bf(&x),
            gpu.put(&tokens),
            gpu.f(&weights),
            gpu.put(&slots),
            gpu.f(&sw),
        );
        let (gs, offs, active) = (
            gpu.put(&[0i32, 1, -1]),
            gpu.put(&[0i32, 11, 21, 22]),
            gpu.put(&[3i32]),
        );
        let groups = ExpertGroups {
            slots: gs.v(),
            offsets: offs.v(),
            active: active.v(),
            groups: 3,
            routes: routes as _,
        };
        for kind in [ExpertKind::Mxfp4, ExpertKind::Mxfp8] {
            let (g, b1, gate) = expert_fixture(kind, h, d, 12);
            let (u, b2, up) = expert_fixture(kind, h, d, 31);
            let (down, b3, proj) = expert_fixture(kind, d, h, 89);
            let (a, b, c) = (gpu.put(&g), gpu.put(&u), gpu.put(&down));
            let mg = ExpertMatrix::new(a.v(), kind, h as _, d as _, b1).unwrap();
            let mu = ExpertMatrix::new(b.v(), kind, h as _, d as _, b2).unwrap();
            let md = ExpertMatrix::new(c.v(), kind, d as _, h as _, b3).unwrap();
            let (mid, y, pmid, plain, reap, sq, mx) = (
                gpu.zeros(routes * h),
                gpu.zeros(rows * d),
                gpu.zeros(routes * h),
                gpu.zeros(routes * d),
                gpu.zeros(routes * d),
                gpu.zeros(routes),
                gpu.zeros(routes),
            );
            let dg = match kind {
                ExpertKind::Mxfp4 => DeepseekV4Ops::mxfp4_moe_gate_up_swiglu,
                ExpertKind::Mxfp8 => DeepseekV4Ops::mxfp8_moe_gate_up_swiglu,
            };
            let dd = match kind {
                ExpertKind::Mxfp4 => DeepseekV4Ops::mxfp4_moe_down_reduce,
                ExpertKind::Mxfp8 => DeepseekV4Ops::mxfp8_moe_down_reduce,
            };
            let pg = match kind {
                ExpertKind::Mxfp4 => DeepseekV4Ops::mxfp4_moe_pf_gate_up_swiglu,
                ExpertKind::Mxfp8 => DeepseekV4Ops::mxfp8_moe_pf_gate_up_swiglu,
            };
            let pd = match kind {
                ExpertKind::Mxfp4 => DeepseekV4Ops::mxfp4_moe_pf_down,
                ExpertKind::Mxfp8 => DeepseekV4Ops::mxfp8_moe_pf_down,
            };
            let pr = match kind {
                ExpertKind::Mxfp4 => DeepseekV4Ops::mxfp4_moe_pf_down_reap,
                ExpertKind::Mxfp8 => DeepseekV4Ops::mxfp8_moe_pf_down_reap,
            };
            for preweight in [true, false] {
                s.memset_d32_async(sq.0.ptr(), 0, routes).unwrap();
                s.memset_d32_async(mx.0.ptr(), 0, routes).unwrap();
                let weight = preweight.then_some(dw.v());
                let after = (!preweight).then_some(dw.v());
                s.begin_capture().unwrap();
                dg(
                    op,
                    s,
                    dx.v(),
                    mg,
                    mu,
                    ds.v(),
                    weight,
                    mid.v(),
                    rows as _,
                    2,
                    1.25,
                )
                .unwrap();
                dd(op, s, mid.v(), md, ds.v(), after, y.v(), rows as _, 2).unwrap();
                let graph = s.end_capture_instantiate().unwrap();
                graph.launch(s).unwrap();
                let weight = preweight.then_some(dsw.v());
                let after = (!preweight).then_some(dsw.v());
                pg(
                    op,
                    s,
                    dx.v(),
                    mg,
                    mu,
                    groups,
                    dt.v(),
                    weight,
                    pmid.v(),
                    rows as _,
                    1.25,
                )
                .unwrap();
                pd(op, s, pmid.v(), md, groups, after, plain.v()).unwrap();
                pr(op, s, pmid.v(), md, groups, after, reap.v(), sq.v(), mx.v()).unwrap();
                let mut m = vec![0.; routes * h];
                let mut output = vec![0.; rows * d];
                let mut pf = vec![0.; routes * d];
                let mut norm = vec![0.; routes];
                let mut max = vec![f64::NEG_INFINITY; routes];
                for (r, &route) in sorted.iter().enumerate() {
                    let slot = slots[route];
                    if slot < 0 {
                        max[r] = 0.;
                        continue;
                    }
                    let token = route / 2;
                    let xi = &x[token * d..(token + 1) * d];
                    for i in 0..h {
                        let off = (slot as usize * h + i) * d;
                        let g = bf(dot(xi, &gate[off..])).min(1.25);
                        let u = bf(dot(xi, &up[off..])).clamp(-1.25, 1.25);
                        m[route * h + i] =
                            bf(g * sigmoid(g) * u * if preweight { weights[route] } else { 1. });
                    }
                    for j in 0..d {
                        let off = (slot as usize * d + j) * h;
                        let v = dot(&m[route * h..(route + 1) * h], &proj[off..]);
                        norm[r] += v * v;
                        max[r] = max[r].max(v);
                        let val = v * if preweight { 1. } else { weights[route] };
                        pf[r * d + j] = bf(val);
                        output[token * d + j] += val;
                    }
                }
                gpu.check_b("mx gate", &mid, &m, 1e-6, 0.009);
                let sorted_mid = sorted
                    .iter()
                    .flat_map(|&r| m[r * h..(r + 1) * h].iter().copied())
                    .collect::<Vec<_>>();
                gpu.check_b("mx grouped gate", &pmid, &sorted_mid, 1e-6, 0.009);
                gpu.check_b(
                    "mx reduce",
                    &y,
                    &output.into_iter().map(bf).collect::<Vec<_>>(),
                    1e-6,
                    0.009,
                );
                gpu.check_b("mx grouped down", &plain, &pf, 1e-6, 0.009);
                assert_eq!(gpu.get(&plain), gpu.get(&reap));
                gpu.check_f("reap norm", &sq, &norm, 1e-5, 1e-5);
                let decoded = gpu
                    .get(&mx)
                    .iter()
                    .map(|&x| DeepseekV4Ops::decode_ordered_f32(x as u32) as f64)
                    .collect::<Vec<_>>();
                compare("reap max", &decoded, &max, 1e-6, 1e-5);
            }
        }
    }

    #[test]
    fn ragged_mx_decode_grouped_reap_fp64() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let (rows, d, h) = (9usize, 64usize, 256usize);
        // Expert IDs, physical slots and route indices are distinct. The zero-width
        // expert intentionally points at a valid nonzero matrix.
        let widths = [32, 96, 160, 256, 0];
        let map = [3, 2, 1, 0, 0];
        let order = [1, 4, 3, 0, 2];
        let topk = order.len();
        let routes = rows * topk;
        let ids = order.repeat(rows);
        let slots = gpu.zeros(routes);
        let inters = gpu.zeros(routes);
        let (did, dmap, table) = (gpu.put(&ids), gpu.put(&map), gpu.put(&widths));
        op.map_expert_slots_with_inters(
            s,
            did.v(),
            dmap.v(),
            slots.v(),
            Some((table.v(), inters.v())),
            routes as _,
            topk as _,
        )
        .unwrap();
        assert_eq!(gpu.get(&slots), order.map(|i| map[i as usize]).repeat(rows));
        assert_eq!(
            gpu.get(&inters),
            order.map(|i| widths[i as usize]).repeat(rows)
        );
        let x = (0..rows * d)
            .map(|i| ((i * 11 + i / d * 3) % 13 + 1) as f64 / 16.)
            .collect::<Vec<_>>();
        let dx = gpu.bf(&x);
        let sorted = (0..routes)
            .map(|r| r % rows * topk + r / rows)
            .collect::<Vec<_>>();
        let tokens = gpu.put(
            &sorted
                .iter()
                .map(|&i| (i / topk) as i32)
                .collect::<Vec<_>>(),
        );
        let gs = gpu.put(&order.map(|i| map[i as usize]));
        let gi = gpu.put(&order.map(|i| widths[i as usize]));
        let offsets = gpu.put(&(0..=topk).map(|i| (i * rows) as i32).collect::<Vec<_>>());
        let active = gpu.put(&[topk as i32]);
        let groups = ExpertGroups {
            slots: gs.v(),
            offsets: offsets.v(),
            active: active.v(),
            groups: topk as _,
            routes: routes as _,
        };
        let weights = (0..routes)
            .map(|i| (1 + i % 4) as f64 / 8.)
            .collect::<Vec<_>>();
        let dw = gpu.f(&weights);
        let sw = gpu.f(&sorted.iter().map(|&i| weights[i]).collect::<Vec<_>>());
        for kind in [ExpertKind::Mxfp4, ExpertKind::Mxfp8] {
            let fp4 = kind == ExpertKind::Mxfp4;
            let size = |width| width * d / 32 * if fp4 { 17 } else { 33 };
            let (hot, cold) = (size(256), size(96));
            let mut slabs = [(); 3].map(|_| vec![0xffu8; 2 * hot + 2 * cold]);
            let mut m = vec![0.; routes * h];
            let mut out = vec![0.; rows * d];
            let mut pf = vec![0.; routes * d];
            let mut sq = vec![0.; routes];
            let mut mx = vec![0f64; routes];
            for (group, &id) in order.iter().enumerate() {
                let width = widths[id as usize] as usize;
                if width == 0 {
                    continue;
                }
                let slot = map[id as usize] as usize;
                let start = slot.min(2) * hot + slot.saturating_sub(2) * cold;
                // One dyadic coefficient per 32 columns keeps the reference sums exact.
                let [gate, up, down] = [0, 1, 2].map(|p| {
                    let (n, k) = if p == 2 { (d, width) } else { (width, d) };
                    let raw = &mut slabs[p][start..start + size(width)];
                    raw.fill(0);
                    let mut mat = vec![0.; n * k];
                    for b in 0..n * k / 32 {
                        let col = b * 32 + (b * 7 + p * 13 + slot) % 32;
                        let exponent = 124 + ((b + p + slot) % 3) as u8;
                        raw[n * k / if fp4 { 2 } else { 1 } + b] = exponent;
                        if fp4 {
                            raw[col / 2] = 2 << (4 * (col % 2));
                        } else {
                            raw[col] = 0x38;
                        }
                        mat[col] = 2f64.powi(exponent as i32 - 127);
                    }
                    mat
                });
                for row in 0..rows {
                    let route = row * topk + group;
                    let r = group * rows + row;
                    let xi = &x[row * d..(row + 1) * d];
                    let mi = &mut m[route * h..route * h + width];
                    for j in 0..width {
                        let g = bf(dot(xi, &gate[j * d..]));
                        mi[j] = bf(g * sigmoid(g) * bf(dot(xi, &up[j * d..])));
                    }
                    for j in 0..d {
                        let v = dot(mi, &down[j * width..]);
                        sq[r] += v * v;
                        mx[r] = mx[r].max(v);
                        pf[r * d + j] = bf(v * weights[route]);
                        out[row * d + j] += v * weights[route];
                    }
                }
            }
            let buffers = slabs.map(|v| gpu.put(&v));
            let [decode_mats, group_mats] = [inters.v(), gi.v()].map(|widths| {
                std::array::from_fn(|p| {
                    let (n, k) = if p == 2 { (d, h) } else { (h, d) };
                    ExpertMatrix::ragged(
                        buffers[p].v(),
                        kind,
                        n as _,
                        k as _,
                        hot,
                        widths,
                        Some((2, cold)),
                    )
                    .unwrap()
                })
            });
            let [g, u, w] = decode_mats;
            let [pg, pu, pw] = group_mats;
            let gate = if fp4 {
                DeepseekV4Ops::mxfp4_moe_gate_up_swiglu
            } else {
                DeepseekV4Ops::mxfp8_moe_gate_up_swiglu
            };
            let down = if fp4 {
                DeepseekV4Ops::mxfp4_moe_down_reduce
            } else {
                DeepseekV4Ops::mxfp8_moe_down_reduce
            };
            let pf_gate = if fp4 {
                DeepseekV4Ops::mxfp4_moe_pf_gate_up_swiglu
            } else {
                DeepseekV4Ops::mxfp8_moe_pf_gate_up_swiglu
            };
            let pf_down = if fp4 {
                DeepseekV4Ops::mxfp4_moe_pf_down_reap
            } else {
                DeepseekV4Ops::mxfp8_moe_pf_down_reap
            };
            let mid = gpu.put(&vec![0x7fc0u16; routes * h]);
            let pmid = gpu.put(&vec![0x7fc0u16; routes * h]);
            let (y, py, norm, max) = (
                gpu.zeros(rows * d),
                gpu.zeros(routes * d),
                gpu.zeros(routes),
                gpu.zeros(routes),
            );
            gate(
                op,
                s,
                dx.v(),
                g,
                u,
                slots.v(),
                None,
                mid.v(),
                rows as _,
                topk as _,
                1.25,
            )
            .unwrap();
            down(
                op,
                s,
                mid.v(),
                w,
                slots.v(),
                Some(dw.v()),
                y.v(),
                rows as _,
                topk as _,
            )
            .unwrap();
            pf_gate(
                op,
                s,
                dx.v(),
                pg,
                pu,
                groups,
                tokens.v(),
                None,
                pmid.v(),
                rows as _,
                1.25,
            )
            .unwrap();
            pf_down(
                op,
                s,
                pmid.v(),
                pw,
                groups,
                Some(sw.v()),
                py.v(),
                norm.v(),
                max.v(),
            )
            .unwrap();
            let sorted_mid = sorted
                .iter()
                .flat_map(|&r| m[r * h..(r + 1) * h].iter().copied())
                .collect::<Vec<_>>();
            gpu.check_b("gate and zero tail", &mid, &m, 0., 0.);
            gpu.check_b("grouped gate and zero tail", &pmid, &sorted_mid, 0., 0.);
            gpu.check_b(
                "down",
                &y,
                &out.into_iter().map(bf).collect::<Vec<_>>(),
                0.,
                0.,
            );
            gpu.check_b("grouped down", &py, &pf, 0., 0.);
            gpu.check_f("unweighted squared norm", &norm, &sq, 0., 1e-6);
            for (ord, want) in gpu.get(&max).into_iter().zip(mx) {
                assert_eq!(DeepseekV4Ops::decode_ordered_f32(ord as u32) as f64, want);
            }
        }
    }

    #[test]
    fn decode_graph_replays_dynamic_position_and_compressed_count() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let cs = table(8);
        let table = gpu.f(&cs);
        let pos = gpu.zeros(1);
        let x = fixture(512, 9, 1.);
        let kv = gpu.bf(&x);
        let f = gpu.f(&x);
        let scores = gpu.zeros(512);
        let (state, gate, latent, cache, ring) = (
            gpu.zeros(1024),
            gpu.zeros(1024),
            gpu.zeros(512),
            gpu.zeros(4 * 512),
            gpu.zeros(128 * 512),
        );
        let n = gpu.f(&vec![1.; 512]);
        let q = gpu.zeros(64 * 512);
        let y = gpu.zeros(64 * 512);
        let sink = gpu.zeros(64);
        let ix = gpu.zeros(4);
        let logits = gpu.put(&[4f32, 1., 3., 2.]);
        let config = Compression {
            kv: f.v(),
            score: scores.v(),
            ape: None,
            kv_state: state.v(),
            score_state: gate.v(),
            ratio: 2,
        };
        let mem = Compressed {
            cache: cache.v(),
            ratio: 2,
            indices: Some((ix.v(), 4, 128)),
        };
        let raw = gpu.put(&vec![0x38u8; 512 * 32]);
        let sc = gpu.put(&vec![127u8; 16]);
        let proj = gpu.zeros(32);
        let matrix = Fp8Matrix {
            data: raw.v(),
            scales: Fp8ScaleKind::Ue8m0(sc.v()),
            n: 32,
            k: 512,
            block_n: 32,
            block_k: 32,
        };
        s.begin_capture().unwrap();
        op.linear_fp8(s, kv.v(), matrix, proj.v(), 1).unwrap();
        op.q_prep(s, q.v(), pos.v(), table.v(), 1, 64, None)
            .unwrap();
        op.win_kv_insert(
            s,
            kv.v(),
            n.v(),
            pos.v(),
            table.v(),
            ring.v(),
            None,
            None,
            1,
            1e-20,
            true,
        )
        .unwrap();
        op.compress_pool(s, config, pos.v(), n.v(), latent.v(), 1, 512, 1e-20)
            .unwrap();
        op.compress_store_kv(
            s,
            latent.v(),
            pos.v(),
            table.v(),
            cache.v(),
            1,
            2,
            CacheMode::V41Kv,
        )
        .unwrap();
        op.idx_topk(s, logits.v(), pos.v(), ix.v(), 1, 4, 2, 4, 128)
            .unwrap();
        op.sparse_attend(
            s,
            q.v(),
            Window::Ring(ring.v()),
            128,
            Some(mem),
            sink.v(),
            pos.v(),
            y.v(),
            1,
            64,
        )
        .unwrap();
        let graph = s.end_capture_instantiate().unwrap();
        let mut sum = vec![0.; 512];
        for t in 0..8usize {
            s.memset_d32_async(pos.0.ptr(), t as u32, 1).unwrap();
            graph.launch(s).unwrap();
            let count = (t + 1) / 2;
            assert_eq!(
                gpu.get(&ix),
                (0..4)
                    .map(|j| if j < count { 128 + j as i32 } else { -1 })
                    .collect::<Vec<_>>()
            );
            let mut k = x.clone();
            norm(&mut k, None, 1e-20);
            rope(&mut k, &cs[t * 64..], false);
            let mut pooled = x.clone();
            norm(&mut pooled, None, 1e-20);
            rope(&mut pooled, &cs[(t / 2 * 2) * 64..], false);
            quant(&mut k, 32, false);
            quant(&mut pooled, 16, true);
            for i in 0..512 {
                sum[i] += k[i] + if t % 2 == 1 { pooled[i] } else { 0. };
            }
            let expected = sum
                .iter()
                .map(|&a| bf(a / (t + 2 + count) as f64))
                .collect::<Vec<_>>()
                .repeat(64);
            gpu.check_b("graph attention", &y, &expected, 1e-7, 0.009);
        }
        gpu.check_b("graph projection", &proj, &[bf(x.iter().sum()); 32], 0., 0.);
    }
    #[test]
    fn invalid_views_and_parameters_are_rejected_before_enqueue() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let x = gpu.zeros::<u16>(512);
        let pos = gpu.zeros::<i32>(1);
        let norm = gpu.zeros::<f32>(512);
        assert!(x.v().slice(500, 13).is_err());
        assert!(op.act_quant_fp8_inplace(s, x.v(), 1, 512, 513, 32).is_err());
        assert!(op.act_quant_fp8_inplace(s, x.v(), 1, 512, 32, 64).is_err());
        assert!(
            op.q_prep(s, x.v(), pos.v(), norm.v(), 1, 1, Some(f32::NAN))
                .is_err()
        );
        assert!(
            op.compress_direct(s, x.v(), norm.v(), x.v(), 1, 1e-20)
                .is_err()
        );
        assert!(
            op.win_kv_insert(
                s,
                x.v(),
                norm.v(),
                pos.v(),
                norm.v(),
                x.v(),
                None,
                None,
                1,
                1e-6,
                true
            )
            .is_err()
        );
        let bytes = gpu.zeros::<u8>(2048);
        assert!(ExpertMatrix::new(bytes.v(), ExpertKind::Mxfp8, 32, 64, 2112).is_err());
        assert!(
            ExpertMatrix::new(
                bytes.v().slice(1, 2047).unwrap(),
                ExpertKind::Mxfp4,
                32,
                64,
                1088
            )
            .is_err()
        );
        assert!(
            op.idx_topk(s, norm.v(), pos.v(), pos.v(), 1, 512, 2, 1, u32::MAX)
                .is_err()
        );
    }

    fn random_bytes(n: usize, seed: u32, base: u8, span: u32) -> Vec<u8> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                base.wrapping_add(((state >> 16) % span) as u8)
            })
            .collect()
    }
    fn bit_diffs(a: &[u16], b: &[u16]) -> usize {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).filter(|(x, y)| x != y).count()
    }

    #[test]
    fn batched_fp8_linear_is_bit_identical_to_the_plain_kernel() {
        let mut gpu = Gpu::new();
        // INTELLECT-4 projections, then DeepSeek V4.1 widths that also satisfy the shape guard.
        for (label, k, n, batched) in [
            ("qa", 4096usize, 1024usize, true),
            ("qb", 1024, 32768, true),
            ("kv", 4096, 512, true),
            ("wo_b", 8192, 4096, true),
            ("gate/up", 4096, 2048, true),
            ("down", 2048, 4096, true),
            ("v4.1 qa", 5120, 1280, true),
            ("v4.1 kv", 5120, 512, true),
            ("v4.1 wo_b", 8192, 5120, true),
            ("v4.1 gate/up", 5120, 2304, true),
            ("v4.1 qb", 1280, 40960, false),
            ("v4.1 down", 2304, 5120, false),
            ("ragged n", 1024, 1000, false),
        ] {
            let w = gpu.put(&random_bytes(n * k, 7, 0, 256));
            let sc = gpu.put(&random_bytes(n * k / 32, 11, 108, 16));
            let x = gpu.bf(&fixture(8 * k, 13, 2.));
            let mat = Fp8Matrix {
                data: w.v(),
                scales: Fp8ScaleKind::Ue8m0(sc.v()),
                n: n as _,
                k: k as _,
                block_n: 1,
                block_k: 32,
            };
            assert_eq!(mat.batches_loads(x.v()), batched, "{label}");
            for rows in 1..=8 {
                let mut run = |fast| {
                    gpu.op.fast_dense = fast;
                    let y = gpu.zeros::<u16>(8 * n);
                    gpu.op.linear_fp8(&gpu.s, x.v(), mat, y.v(), rows).unwrap();
                    gpu.get(&y)
                };
                let (plain, fast) = (run(false), run(true));
                assert!(
                    plain[..rows as usize * n]
                        .iter()
                        .filter(|&&v| v != 0)
                        .count()
                        > n / 2
                );
                assert!(plain[rows as usize * n..].iter().all(|&v| v == 0));
                let diffs = bit_diffs(&plain, &fast);
                if rows == 1 || rows == 8 {
                    eprintln!(
                        "{label} {k}->{n} rows={rows} batched={batched}: {diffs} bit diffs of {}",
                        rows as usize * n
                    );
                }
                assert_eq!(diffs, 0, "{label} rows={rows}");
            }
        }
    }

    #[test]
    fn batched_fp8_linear_leaves_other_layouts_to_the_plain_kernel() {
        let gpu = Gpu::new();
        let (n, k) = (128u32, 1024u32);
        let w = gpu.zeros::<u8>((n * k) as usize + 8);
        let (sc, sf) = (gpu.zeros::<u8>(4096), gpu.zeros::<f32>(4096));
        let x = gpu.zeros::<u16>(k as usize + 8);
        let mat = Fp8Matrix {
            data: w.v(),
            scales: Fp8ScaleKind::Ue8m0(sc.v()),
            n,
            k,
            block_n: 1,
            block_k: 32,
        };
        assert!(mat.batches_loads(x.v()));
        assert!(!mat.batches_loads(x.v().slice(4, k as usize).unwrap()));
        for other in [
            Fp8Matrix {
                scales: Fp8ScaleKind::F32(sf.v()),
                ..mat
            },
            Fp8Matrix { block_n: 32, ..mat },
            Fp8Matrix {
                block_n: 128,
                block_k: 128,
                ..mat
            },
            Fp8Matrix { k: 992, ..mat },
            Fp8Matrix { k: 512, ..mat },
            Fp8Matrix { n: 120, ..mat },
            Fp8Matrix {
                data: w.v().slice(4, (n * k) as usize).unwrap(),
                ..mat
            },
        ] {
            assert!(!other.batches_loads(x.v()));
        }
    }

    #[test]
    fn batched_wo_a_is_bit_identical_to_the_plain_kernel() {
        let mut gpu = Gpu::new();
        // block_n = 1 is the INTELLECT-4 MXFP8 layout, 32 the DeepSeek V4.1 one.
        for (groups, n, k, block_n, max_rows) in [
            (8usize, 1024usize, 4096usize, 1usize, 9usize),
            (8, 1024, 4096, 32, 9),
            (2, 256, 256, 32, 17),
            (3, 48, 768, 1, 17),
        ] {
            let w = gpu.put(&random_bytes(groups * n * k, 17, 0, 256));
            let sc = gpu.put(&random_bytes(
                (groups * n).div_ceil(block_n) * k / 32,
                19,
                108,
                16,
            ));
            let x = gpu.bf(&fixture(max_rows * groups * k, 23, 2.));
            let mat = Fp8Matrix {
                data: w.v(),
                scales: Fp8ScaleKind::Ue8m0(sc.v()),
                n: (groups * n) as _,
                k: k as _,
                block_n: block_n as _,
                block_k: 32,
            };
            let deq = gpu.zeros::<u16>(groups * n * k);
            gpu.op.dequant_fp8_to_bf16(&gpu.s, mat, deq.v()).unwrap();
            for rows in [1, 2, 8, max_rows] {
                let mut run = |fast: Option<bool>| {
                    gpu.op.fast_dense = fast.unwrap_or(true);
                    let y = gpu.zeros::<u16>(max_rows * groups * n);
                    let (r, g) = (rows as u32, groups as u32);
                    match fast {
                        Some(_) => gpu.op.grouped_wo_a_bf16(
                            &gpu.s,
                            x.v(),
                            deq.v(),
                            y.v(),
                            r,
                            g,
                            k as _,
                            n as _,
                        ),
                        None => gpu.op.grouped_wo_a_fp8(&gpu.s, x.v(), mat, y.v(), r, g),
                    }
                    .unwrap();
                    gpu.get(&y)
                };
                let (plain, bf16, fp8) = (run(Some(false)), run(Some(true)), run(None));
                let used = rows * groups * n;
                assert!(plain[..used].iter().filter(|&&v| v != 0).count() > used / 2);
                assert!(plain[used..].iter().all(|&v| v == 0));
                let (a, b) = (bit_diffs(&plain, &bf16), bit_diffs(&plain, &fp8));
                eprintln!(
                    "wo_a {groups}x({k}->{n}) block_n={block_n} rows={rows}: BF16 x4 {a}, FP8 x8 {b} bit diffs of {used}"
                );
                assert_eq!((a, b), (0, 0));
            }
        }
    }

    #[test]
    fn wo_a_fp8_decodes_every_weight_and_scale_like_the_bf16_dequant() {
        // One-hot inputs read back all 256 weight codes under all 256 scale codes.
        let gpu = Gpu::new();
        let (n, k) = (256usize, 256usize);
        let raw = (0..n * k).map(|i| (i % k) as u8).collect::<Vec<_>>();
        let scales = (0..n * k / 32).map(|i| (i / 8) as u8).collect::<Vec<_>>();
        let (w, sc) = (gpu.put(&raw), gpu.put(&scales));
        let mut eye = vec![0.; k * k];
        for i in 0..k {
            eye[i * k + i] = 1.;
        }
        let x = gpu.bf(&eye);
        let mat = Fp8Matrix {
            data: w.v(),
            scales: Fp8ScaleKind::Ue8m0(sc.v()),
            n: n as _,
            k: k as _,
            block_n: 1,
            block_k: 32,
        };
        let deq = gpu.zeros::<u16>(n * k);
        let (a, b) = (gpu.zeros::<u16>(n * k), gpu.zeros::<u16>(n * k));
        gpu.op.dequant_fp8_to_bf16(&gpu.s, mat, deq.v()).unwrap();
        gpu.op
            .grouped_wo_a_bf16(&gpu.s, x.v(), deq.v(), a.v(), k as _, 1, k as _, n as _)
            .unwrap();
        gpu.op
            .grouped_wo_a_fp8(&gpu.s, x.v(), mat, b.v(), k as _, 1)
            .unwrap();
        let (a, b) = (gpu.get(&a), gpu.get(&b));
        assert_eq!(bit_diffs(&a, &b), 0);
        // 0x38 is 1.0 and scale 127 is 1.0, so the probe really reads weights.
        assert_eq!(a[0x38 * n + 127], bits(1.));

        for bad in [
            Fp8Matrix {
                block_n: 128,
                block_k: 128,
                ..mat
            },
            Fp8Matrix { k: 128, ..mat },
            Fp8Matrix { n: 248, ..mat },
        ] {
            assert!(
                gpu.op
                    .grouped_wo_a_fp8(&gpu.s, x.v(), bad, gpu.zeros(n * k).v(), 1, 1)
                    .is_err()
            );
        }
        assert!(
            gpu.op
                .grouped_wo_a_fp8(&gpu.s, x.v(), mat, gpu.zeros(n * k).v(), 1, 3)
                .is_err()
        );
    }

    #[test]
    fn production_grouped_projection_and_router_shapes() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        // Piecewise-constant weights give an analytic FP64 dot product even at full size.
        let (groups, k, n) = (8usize, 4096usize, 1024usize);
        let mut weights = vec![0u16; groups * n * k];
        for (j, row) in weights.chunks_mut(k).enumerate() {
            row.fill(bits((j % 17) as f64 / 32. - 0.25));
        }
        let w = gpu.put(&weights);
        for rows in [1, 9] {
            let x = (0..rows * groups)
                .map(|i| bf((i + 1) as f64 / 128.))
                .collect::<Vec<_>>();
            let input = gpu.bf(&x
                .iter()
                .flat_map(|&v| std::iter::repeat_n(v, k))
                .collect::<Vec<_>>());
            let y = gpu.zeros(rows * groups * n);
            op.grouped_wo_a_bf16(
                s,
                input.v(),
                w.v(),
                y.v(),
                rows as _,
                groups as _,
                k as _,
                n as _,
            )
            .unwrap();
            let expected = (0..rows * groups * n)
                .map(|i| bf(x[i / n] * decode(weights[(i % (groups * n)) * k]) * k as f64))
                .collect::<Vec<_>>();
            gpu.check_b("full wo_a", &y, &expected, 0., 0.);
        }
        for e in [128usize, 256, 384] {
            let logits = gpu.put(&vec![0f32; e]);
            let mut bias = (0..e).map(|i| i as f32).collect::<Vec<_>>();
            bias[e - 1] = f32::NEG_INFINITY;
            bias[e - 2] = f32::NAN;
            let b = gpu.put(&bias);
            let ids = gpu.zeros(6);
            let w = gpu.zeros(6);
            op.router_sqrtsoftplus(
                s,
                logits.v(),
                Routing::Score {
                    bias: Some(b.v()),
                    vision: None,
                },
                ids.v(),
                w.v(),
                1,
                e as _,
                6,
                1.,
                1.5,
                true,
                1e-20,
            )
            .unwrap();
            assert_eq!(
                gpu.get(&ids),
                (0..6).map(|i| e as i32 - 3 - i).collect::<Vec<_>>()
            );
            gpu.check_f("six routes", &w, &[0.25; 6], 1e-7, 0.);
        }
        let width = 16401;
        let logits = gpu.put(
            &(0..width)
                .map(|i| ((i * 131) % 277) as f32)
                .collect::<Vec<_>>(),
        );
        let pos = gpu.put(&[width - 1]);
        let idx = gpu.zeros(512);
        op.idx_topk(s, logits.v(), pos.v(), idx.v(), 1, width as _, 1, 512, 128)
            .unwrap();
        let mut want = (0..width).collect::<Vec<_>>();
        want.sort_by_key(|&j| (-(j * 131 % 277), j));
        want.truncate(512);
        want.sort_unstable();
        assert_eq!(
            gpu.get(&idx),
            want.iter().map(|i| i + 128).collect::<Vec<_>>()
        );
    }
}
