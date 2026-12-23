//! ERNIE-5.5 Ampere operations. BF16 views contain raw IEEE bfloat16 bits.
//! All strides and tensor lengths are in elements except the expert slot byte stride.
//! Launches are asynchronous. Keep allocations and this module alive through graph replay.
//! Position arrays describe one contiguous sequence. Use linear SWA storage for long prefill.

use crate::{
    CuDevicePtr, CudaContext, CudaError, CudaFunction, CudaModule, DeviceBuf, Result, Stream,
};
use std::{ffi::c_void, marker::PhantomData, mem::size_of, sync::Arc};

fn invalid(message: &'static str) -> CudaError {
    CudaError {
        op: "Ernie55Ops",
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

/// A logical cache whose first rows may be held in shared read-only storage.
#[derive(Clone, Copy)]
pub struct KvCache<'a> {
    prefix: Option<Bf16<'a>>,
    suffix: Bf16<'a>,
}

impl<'a> From<Bf16<'a>> for KvCache<'a> {
    fn from(suffix: Bf16<'a>) -> Self {
        Self {
            prefix: None,
            suffix,
        }
    }
}

impl<'a> KvCache<'a> {
    pub fn split(prefix: Bf16<'a>, suffix: Bf16<'a>) -> Self {
        Self {
            prefix: Some(prefix),
            suffix,
        }
    }

    fn shape(self, width: usize) -> Result<(u32, u32, u32)> {
        let prefix = self.prefix.map(|v| v.rows(width)).transpose()?.unwrap_or(0);
        let suffix = self.suffix.rows(width)?;
        Ok((prefix, suffix, dim(prefix as usize + suffix as usize)?))
    }

    fn read_prefix(self, prefix: u32, width: u32) -> Result<Arg<'a>> {
        Ok(self
            .prefix
            .map(|v| v.read([prefix, width]))
            .transpose()?
            .unwrap_or(Arg::Null))
    }
}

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
fn partial_args<'a>(
    buffers: Option<(F32<'a>, F32<'a>)>,
    write: bool,
) -> Result<(Arg<'a>, Arg<'a>)> {
    match buffers {
        Some((kv, score)) => Ok((kv.span(128 * 512, write)?, score.span(128 * 512, write)?)),
        None => Ok((Arg::Null, Arg::Null)),
    }
}

fn dim(n: usize) -> Result<u32> {
    ensure(n > 0 && n <= i32::MAX as usize, "invalid dimension")?;
    Ok(n as u32)
}
fn rope_span(t: u32, stride: u32) -> Result<usize> {
    ensure(
        stride == 64 || stride == 256,
        "RoPE query stride must be 64 or 256",
    )?;
    Ok(elements(&[t, 64, stride])? - (stride - 64) as usize)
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

#[derive(Clone, Copy)]
pub struct ExpertMatrix<'a> {
    slab: Bytes<'a>,
    rows: u32,
    cols: u32,
    stride: usize,
    cold_stride: usize,
    hot_slots: u32,
    slots: u32,
}
impl<'a> ExpertMatrix<'a> {
    /// One component slab, with packed nibble rows followed by UE8M0 rows in each slot.
    pub fn new(slab: Bytes<'a>, rows: u32, cols: u32, stride_bytes: usize) -> Result<Self> {
        let packed = elements(&[rows, cols / 32])?
            .checked_mul(17)
            .ok_or(invalid("expert size overflow"))?;
        ensure(
            rows % 16 == 0
                && cols % 32 == 0
                && cols <= i32::MAX as u32
                && stride_bytes >= packed
                && stride_bytes % 4 == 0
                && slab.ptr % 4 == 0,
            "invalid MXFP4 matrix or slot stride",
        )?;
        ensure(slab.len >= packed, "empty expert slab")?;
        let slots = dim(1 + (slab.len - packed) / stride_bytes)?;
        Ok(Self {
            slab,
            rows,
            cols,
            stride: stride_bytes,
            cold_stride: 0,
            hot_slots: slots,
            slots,
        })
    }
    /// Fixed activation pitch with variable-width MXFP4 payloads in two contiguous slot tiers.
    pub fn ragged(
        slab: Bytes<'a>,
        latent: u32,
        hot_slots: usize,
        cold_slots: usize,
        stride: usize,
        cold_stride: usize,
    ) -> Result<Self> {
        let bytes = hot_slots
            .checked_mul(stride)
            .and_then(|hot| hot.checked_add(cold_slots.checked_mul(cold_stride)?))
            .ok_or(invalid("expert slab size overflow"))?;
        let minimum = latent as usize * 17;
        ensure(
            latent > 0
                && latent % 32 == 0
                && latent <= i32::MAX as u32
                && stride >= minimum
                && stride % 4 == 0
                && (cold_slots == 0 || (cold_stride >= minimum && cold_stride % 4 == 0))
                && slab.ptr % 4 == 0
                && bytes <= slab.len
                && bytes > 0,
            "invalid ragged MXFP4 slab",
        )?;
        Ok(Self {
            slab,
            rows: latent,
            cols: latent,
            stride,
            cold_stride,
            hot_slots: u32::try_from(hot_slots).map_err(|_| invalid("too many hot slots"))?,
            slots: dim(hot_slots + cold_slots)?,
        })
    }
    fn matches(self, other: Self) -> Result<()> {
        // Hot strides are pack header bounds. Cold strides come from the matching
        // aligned gate/up spans of live entries.
        let layout = |m: Self| (m.rows, m.cols, m.cold_stride, m.hot_slots, m.slots);
        ensure(
            layout(self) == layout(other),
            "gate and up slabs must have identical layouts",
        )
    }
    fn read(self) -> Result<Arg<'a>> {
        self.slab.span(self.slab.len, false)
    }
}

/// Sorted physical slot IDs and prefix offsets produced by the on-device expert grouper.
/// Set groups to the allocated group count, routes to the allocated sorted row count.
#[derive(Clone, Copy)]
pub struct ExpertGroups<'a> {
    pub slots: I32<'a>,
    pub inters: I32<'a>,
    pub offsets: I32<'a>,
    pub active: I32<'a>,
    pub groups: u32,
    pub routes: u32,
}

macro_rules! kernels {
    ($($field:ident => $symbol:literal),+ $(,)?) => {
        pub struct Ernie55Ops {
            $( $field: CudaFunction, )+
            _module: CudaModule,
        }
        impl Ernie55Ops {
            pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
                let module = ctx.load_module(include_bytes!(concat!(env!("OUT_DIR"), "/ernie55_ops.cubin")))?;
                Ok(Self {
                    $( $field: module.function(concat!("m3tis_", $symbol))?, )+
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
    mxfp4_moe_gate_up_situ => "mxfp4_moe_gate_up_situ",
    mxfp4_moe_gate_up_situ_batched => "mxfp4_moe_gate_up_situ_batched",
    mxfp4_moe_down_reduce => "mxfp4_moe_down_reduce",
    mxfp4_moe_down_reduce_batched => "mxfp4_moe_down_reduce_batched",
    mxfp4_moe_pf_gate_up_situ => "mxfp4_moe_pf_gate_up_situ",
    mxfp4_moe_pf_down => "mxfp4_moe_pf_down",
    mxfp4_moe_pf_down_reap => "mxfp4_moe_pf_down_reap",
    dequant_fp8_block128_to_bf16 => "dequant_fp8_block128_to_bf16",
    linear_fp8_block128 => "linear_fp8_block128",
    linear_fp8_scalar => "linear_fp8_scalar",
    situ_mul_bf16 => "ernie55_situ_mul_bf16",
    sigmoid_mul_bf16 => "ernie55_sigmoid_mul_bf16",
    mhc_pre => "ernie55_mhc_pre",
    mhc_post => "ernie55_mhc_post",
    hc_head => "ernie55_hc_head",
    stream_mean_bf16 => "ernie55_stream_mean_bf16",
    hca_qnorm_rope_kv_insert => "ernie55_hca_qnorm_rope_kv_insert",
    hca_compress_save_and_flush => "ernie55_hca_compress_save_and_flush",
    hca_save_partial => "ernie55_hca_save_partial",
    hca_attend => "ernie55_hca_attend",
    vha_postmix_inv_rope => "ernie55_vha_postmix_inv_rope",
    dsa_rope_store => "ernie55_dsa_rope_store",
    indexer_prep => "ernie55_indexer_prep",
    flashindexer_select => "ernie55_flashindexer_select",
    indexer_score => "ernie55_indexer_score",
    indexer_score_topk => "ernie55_indexer_score_topk",
    mla_attend_sink => "ernie55_mla_attend_sink",
    split_router => "ernie55_split_router",
    map_expert_slots => "ernie55_map_expert_slots",
    multimax_f32 => "ernie55_multimax_f32",
    grouped_o_proj => "ernie55_grouped_o_proj",
}

#[allow(clippy::too_many_arguments)]
impl Ernie55Ops {
    pub fn map_expert_slots(
        &self,
        s: &Stream,
        ids: I32,
        map: I32,
        layer_inters: I32,
        slots: I32,
        inters: I32,
        routes: u32,
        experts: u32,
    ) -> Result<()> {
        call!(
            self.map_expert_slots,
            s,
            (routes.div_ceil(128), 1, 1),
            128,
            ids.read([routes])?,
            map.read([experts])?,
            layer_inters.read([experts])?,
            slots.write([routes])?,
            inters.write([routes])?,
            routes,
            experts
        )
    }

    pub fn mxfp4_moe_gate_up_situ(
        &self,
        s: &Stream,
        x: Bf16,
        gate: ExpertMatrix,
        up: ExpertMatrix,
        slots: I32,
        inters: I32,
        mid: Bf16,
        topk: u32,
    ) -> Result<()> {
        let t = 1;
        gate.matches(up)?;
        let routes = dim(elements(&[t, topk])?)?;
        ensure(x.ptr % 16 == 0, "MXFP4 inputs need 16-byte alignment")?;
        call!(
            self.mxfp4_moe_gate_up_situ,
            s,
            (gate.rows / 4, routes, 1),
            128,
            x.read([t, gate.cols])?,
            gate.read()?,
            up.read()?,
            slots.read([routes])?,
            inters.read([routes])?,
            mid.write([routes, gate.rows])?,
            gate.rows,
            gate.cols,
            topk,
            gate.slots,
            gate.hot_slots,
            Arg::Stride(gate.stride as u64),
            Arg::Stride(gate.cold_stride as u64),
            Arg::Stride(up.stride as u64)
        )
    }

    pub fn mxfp4_moe_down_reduce(
        &self,
        s: &Stream,
        mid: Bf16,
        down: ExpertMatrix,
        slots: I32,
        inters: I32,
        weights: F32,
        out: Bf16,
        topk: u32,
    ) -> Result<()> {
        let t = 1;
        let routes = dim(elements(&[t, topk])?)?;
        ensure(mid.ptr % 16 == 0, "MXFP4 inputs need 16-byte alignment")?;
        call!(
            self.mxfp4_moe_down_reduce,
            s,
            (down.rows / 4, t, 1),
            128,
            mid.read([routes, down.cols])?,
            down.read()?,
            slots.read([routes])?,
            inters.read([routes])?,
            weights.read([routes])?,
            out.write([t, down.rows])?,
            down.rows,
            down.cols,
            topk,
            down.slots,
            down.hot_slots,
            Arg::Stride(down.stride as u64),
            Arg::Stride(down.cold_stride as u64)
        )
    }

    pub fn mxfp4_moe_gate_up_situ_batched(
        &self,
        s: &Stream,
        x: Bf16,
        gate: ExpertMatrix,
        up: ExpertMatrix,
        slots: I32,
        inters: I32,
        mid: Bf16,
        t: u32,
        topk: u32,
    ) -> Result<()> {
        ensure(
            (1..=8).contains(&t),
            "decode batch must contain 1..8 tokens",
        )?;
        gate.matches(up)?;
        let routes = dim(elements(&[t, topk])?)?;
        ensure(x.ptr % 16 == 0, "MXFP4 inputs need 16-byte alignment")?;
        call!(
            self.mxfp4_moe_gate_up_situ_batched,
            s,
            (gate.rows / 4, routes, 1),
            128,
            x.read([t, gate.cols])?,
            gate.read()?,
            up.read()?,
            slots.read([routes])?,
            inters.read([routes])?,
            mid.write([routes, gate.rows])?,
            gate.rows,
            gate.cols,
            topk,
            gate.slots,
            gate.hot_slots,
            Arg::Stride(gate.stride as u64),
            Arg::Stride(gate.cold_stride as u64),
            Arg::Stride(up.stride as u64)
        )
    }

    pub fn mxfp4_moe_down_reduce_batched(
        &self,
        s: &Stream,
        mid: Bf16,
        down: ExpertMatrix,
        slots: I32,
        inters: I32,
        weights: F32,
        out: Bf16,
        t: u32,
        topk: u32,
    ) -> Result<()> {
        ensure(
            (1..=8).contains(&t),
            "decode batch must contain 1..8 tokens",
        )?;
        let routes = dim(elements(&[t, topk])?)?;
        ensure(mid.ptr % 16 == 0, "MXFP4 inputs need 16-byte alignment")?;
        call!(
            self.mxfp4_moe_down_reduce_batched,
            s,
            (down.rows / 4, t, 1),
            128,
            mid.read([routes, down.cols])?,
            down.read()?,
            slots.read([routes])?,
            inters.read([routes])?,
            weights.read([routes])?,
            out.write([t, down.rows])?,
            down.rows,
            down.cols,
            topk,
            down.slots,
            down.hot_slots,
            Arg::Stride(down.stride as u64),
            Arg::Stride(down.cold_stride as u64)
        )
    }

    pub fn mxfp4_moe_pf_gate_up_situ(
        &self,
        s: &Stream,
        x: Bf16,
        gate: ExpertMatrix,
        up: ExpertMatrix,
        g: ExpertGroups,
        tokens: I32,
        mid: Bf16,
        t: u32,
    ) -> Result<()> {
        gate.matches(up)?;
        ensure(g.groups <= 65535, "too many expert groups")?;
        ensure(x.ptr % 16 == 0, "MXFP4 inputs need 16-byte alignment")?;
        call!(
            self.mxfp4_moe_pf_gate_up_situ,
            s,
            (gate.rows / 16, g.groups, g.routes.div_ceil(16).min(32)),
            32,
            x.read([t, gate.cols])?,
            gate.read()?,
            up.read()?,
            g.slots.read([g.groups])?,
            g.inters.read([g.groups])?,
            g.offsets.read([g.groups + 1])?,
            g.active.read([1])?,
            tokens.read([g.routes])?,
            mid.write([g.routes, gate.rows])?,
            t,
            g.routes,
            gate.rows,
            gate.cols,
            gate.slots,
            gate.hot_slots,
            Arg::Stride(gate.stride as u64),
            Arg::Stride(gate.cold_stride as u64),
            Arg::Stride(up.stride as u64)
        )
    }

    /// Writes weighted sorted rows for Nvfp4MoeKernels::reduce_sorted_slots_bf16.
    pub fn mxfp4_moe_pf_down(
        &self,
        s: &Stream,
        mid: Bf16,
        down: ExpertMatrix,
        g: ExpertGroups,
        weights: F32,
        out: Bf16,
    ) -> Result<()> {
        ensure(g.groups <= 65535, "too many expert groups")?;
        ensure(mid.ptr % 16 == 0, "MXFP4 inputs need 16-byte alignment")?;
        call!(
            self.mxfp4_moe_pf_down,
            s,
            (down.rows / 16, g.groups, g.routes.div_ceil(16).min(32)),
            32,
            mid.read([g.routes, down.cols])?,
            down.read()?,
            g.slots.read([g.groups])?,
            g.inters.read([g.groups])?,
            g.offsets.read([g.groups + 1])?,
            g.active.read([1])?,
            weights.read([g.routes])?,
            out.write([g.routes, down.rows])?,
            g.routes,
            down.rows,
            down.cols,
            down.slots,
            down.hot_slots,
            Arg::Stride(down.stride as u64),
            Arg::Stride(down.cold_stride as u64)
        )
    }

    /// REAP calibration sibling of [`Self::mxfp4_moe_pf_down`]: writes identical weighted `out`
    /// while accumulating exact unweighted FP32 `||f_e(t)||_2^2` into `reap_sq` and order-preserving
    /// IEEE-754 `max_d f_e(t)_d` into `reap_max_ord` BEFORE multiplying by `weights` or casting to BF16.
    /// Callers must zero `reap_sq` and `reap_max_ord` before launching.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_moe_pf_down_reap(
        &self,
        s: &Stream,
        mid: Bf16,
        down: ExpertMatrix,
        g: ExpertGroups,
        weights: F32,
        out: Bf16,
        reap_sq: F32,
        reap_max_ord: I32,
    ) -> Result<()> {
        ensure(g.groups <= 65535, "too many expert groups")?;
        ensure(mid.ptr % 16 == 0, "MXFP4 inputs need 16-byte alignment")?;
        call!(
            self.mxfp4_moe_pf_down_reap,
            s,
            (down.rows / 16, g.groups, g.routes.div_ceil(16).min(32)),
            32,
            mid.read([g.routes, down.cols])?,
            down.read()?,
            g.slots.read([g.groups])?,
            g.inters.read([g.groups])?,
            g.offsets.read([g.groups + 1])?,
            g.active.read([1])?,
            weights.read([g.routes])?,
            out.write([g.routes, down.rows])?,
            reap_sq.write([g.routes])?,
            reap_max_ord.write([g.routes])?,
            g.routes,
            down.rows,
            down.cols,
            down.slots,
            down.hot_slots,
            Arg::Stride(down.stride as u64),
            Arg::Stride(down.cold_stride as u64)
        )
    }

    /// Decode an order-preserving IEEE-754 `atomicMax` bit pattern produced by
    /// [`Self::mxfp4_moe_pf_down_reap`] back into `f32`.
    #[inline]
    pub fn decode_ordered_f32(ord: u32) -> f32 {
        if ord == 0 {
            0.0
        } else {
            let bits = if (ord & 0x8000_0000) != 0 {
                ord & 0x7FFF_FFFF
            } else {
                !ord
            };
            f32::from_bits(bits)
        }
    }

    pub fn dequant_fp8_block128_to_bf16(
        &self,
        s: &Stream,
        w: Bytes,
        scale: F32,
        out: Bf16,
        rows: u32,
        cols: u32,
        block_n: u32,
        block_k: u32,
    ) -> Result<()> {
        ensure(block_n > 0 && block_k > 0, "empty scale block")?;
        call!(
            self.dequant_fp8_block128_to_bf16,
            s,
            (dim(elements(&[rows, cols])?.div_ceil(16 * 256))?, 1, 1),
            256,
            w.read([rows, cols])?,
            scale.read([rows.div_ceil(block_n), cols.div_ceil(block_k)])?,
            out.write([rows, cols])?,
            rows,
            cols,
            block_n,
            block_k
        )
    }

    /// Project one to eight rows with FP8 weights, without dequantizing them to memory.
    /// Aligned 128-column scale blocks use tensor cores. Other layouts take a slow scalar path.
    pub fn linear_fp8_block128(
        &self,
        s: &Stream,
        x: Bf16,
        w: Bytes,
        scale: F32,
        out: Bf16,
        rows: u32,
        n: u32,
        k: u32,
        x_stride: u32,
        out_stride: u32,
        block_n: u32,
        block_k: u32,
    ) -> Result<()> {
        ensure(
            (1..=8).contains(&rows) && x_stride >= k && out_stride >= n,
            "FP8 decode needs 1 to 8 non-overlapping rows",
        )?;
        ensure(block_n > 0 && block_k > 0, "empty scale block")?;
        let strided = |stride, width| Ok(elements(&[rows, stride])? - (stride - width) as usize);
        let tensor_cores = block_k == 128
            && k % 128 == 0
            && block_n % 16 == 0
            && x_stride % 8 == 0
            && (x.ptr | w.ptr) % 16 == 0;
        let (func, outputs, threads) = if tensor_cores {
            (&self.linear_fp8_block128, 16, 256)
        } else {
            (&self.linear_fp8_scalar, 4, 128)
        };
        call!(
            *func,
            s,
            (n.div_ceil(outputs), 1, 1),
            threads,
            x.span(strided(x_stride, k)?, false)?,
            w.read([n, k])?,
            scale.read([n.div_ceil(block_n), k.div_ceil(block_k)])?,
            out.span(strided(out_stride, n)?, true)?,
            rows,
            n,
            k,
            x_stride,
            out_stride,
            block_n,
            block_k
        )
    }

    pub fn situ_mul_bf16(
        &self,
        s: &Stream,
        gate: Bf16,
        up: Bf16,
        out: Bf16,
        n: u32,
        beta: f32,
        linear_beta: f32,
    ) -> Result<()> {
        ensure(beta > 0. && linear_beta > 0., "SiTU caps must be positive")?;
        call!(
            self.situ_mul_bf16,
            s,
            (n.div_ceil(256), 1, 1),
            256,
            gate.read([n])?,
            up.read([n])?,
            out.write([n])?,
            n,
            beta,
            linear_beta
        )
    }

    pub fn sigmoid_mul_bf16(
        &self,
        s: &Stream,
        x: Bf16,
        gate: Bf16,
        out: Bf16,
        n: u32,
    ) -> Result<()> {
        call!(
            self.sigmoid_mul_bf16,
            s,
            (n.div_ceil(256), 1, 1),
            256,
            x.read([n])?,
            gate.read([n])?,
            out.write([n])?,
            n
        )
    }

    pub fn mhc_pre(
        &self,
        s: &Stream,
        res: Bf16,
        projection: F32,
        scale: F32,
        bias: F32,
        norm: Bf16,
        post: F32,
        comb: F32,
        out: Bf16,
        t: u32,
        d: u32,
        rms_eps: f32,
        hc_eps: f32,
        norm_eps: f32,
        iters: u32,
    ) -> Result<()> {
        ensure(
            iters > 0 && d <= i32::MAX as u32 / 4,
            "invalid mHC shape or iteration count",
        )?;
        call!(
            self.mhc_pre,
            s,
            (t, 1, 1),
            256,
            res.read([t, 4, d])?,
            projection.read([24, 4, d])?,
            scale.read([3])?,
            bias.read([24])?,
            norm.read([d])?,
            post.write([t, 4])?,
            comb.write([t, 16])?,
            out.write([t, d])?,
            d,
            rms_eps,
            hc_eps,
            norm_eps,
            iters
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
        t: u32,
        d: u32,
    ) -> Result<()> {
        call!(
            self.mhc_post,
            s,
            (t, d.div_ceil(256), 1),
            256,
            res.read([t, 4, d])?,
            x.read([t, d])?,
            post.read([t, 4])?,
            comb.read([t, 16])?,
            out.write([t, 4, d])?,
            d
        )
    }

    pub fn hc_head(
        &self,
        s: &Stream,
        res: Bf16,
        projection: F32,
        scale: F32,
        bias: F32,
        norm: Option<Bf16>,
        out: Bf16,
        t: u32,
        d: u32,
        rms_eps: f32,
        hc_eps: f32,
        norm_eps: f32,
    ) -> Result<()> {
        ensure(d <= i32::MAX as u32 / 4, "invalid mHC width")?;
        call!(
            self.hc_head,
            s,
            (t, 1, 1),
            256,
            res.read([t, 4, d])?,
            projection.read([4, 4, d])?,
            scale.read([1])?,
            bias.read([4])?,
            norm.map(|v| v.read([d])).transpose()?.unwrap_or(Arg::Null),
            out.write([t, d])?,
            d,
            rms_eps,
            hc_eps,
            norm_eps
        )
    }

    pub fn stream_mean_bf16(&self, s: &Stream, res: Bf16, out: Bf16, t: u32, d: u32) -> Result<()> {
        call!(
            self.stream_mean_bf16,
            s,
            (t, d.div_ceil(256), 1),
            256,
            res.read([t, 4, d])?,
            out.write([t, d])?,
            d
        )
    }

    pub fn hca_qnorm_rope_kv_insert(
        &self,
        s: &Stream,
        q: Option<Bf16>,
        kv: Bf16,
        pos: I32,
        cs: F32,
        cache: Bf16,
        t: u32,
        ring: u32,
        eps: f32,
    ) -> Result<()> {
        let cap = cache.rows(512)?;
        let max_pos = cs.rows(64)?;
        ensure(
            ring == 0 || (t <= ring && ring <= cap),
            "ring cannot hold this insert",
        )?;
        call!(
            self.hca_qnorm_rope_kv_insert,
            s,
            (t, if q.is_some() { 65 } else { 1 }, 1),
            256,
            q.map(|v| v.write([t, 64, 512]))
                .transpose()?
                .unwrap_or(Arg::Null),
            kv.read([t, 512])?,
            pos.read([t])?,
            cs.read([max_pos, 64])?,
            cache.write([cap, 512])?,
            ring,
            cap,
            max_pos,
            eps
        )
    }

    /// Flush every completed block against the old partial cache, then publish the last 128 writes.
    pub fn hca_compress_save_and_flush(
        &self,
        s: &Stream,
        kv: F32,
        score: F32,
        ape: F32,
        pos: I32,
        partial_kv: F32,
        partial_score: F32,
        norm: Bf16,
        cs: F32,
        cache: Bf16,
        t: u32,
        eps: f32,
    ) -> Result<()> {
        self.hca_compress(
            s,
            kv,
            score,
            ape,
            pos,
            partial_kv,
            partial_score,
            None,
            norm,
            cs,
            cache,
            t,
            eps,
        )
    }

    /// Append a contiguous decode tile against position-selected banks at fixed addresses.
    pub fn hca_compress_two_banks(
        &self,
        s: &Stream,
        kv: F32,
        score: F32,
        ape: F32,
        pos: I32,
        partial: [(F32, F32); 2],
        norm: Bf16,
        cs: F32,
        cache: Bf16,
        t: u32,
        eps: f32,
    ) -> Result<()> {
        ensure(t <= 128, "two-bank HCA append exceeds one block")?;
        let [(even_kv, even_score), odd] = partial;
        self.hca_compress(
            s,
            kv,
            score,
            ape,
            pos,
            even_kv,
            even_score,
            Some(odd),
            norm,
            cs,
            cache,
            t,
            eps,
        )
    }

    fn hca_compress(
        &self,
        s: &Stream,
        kv: F32,
        score: F32,
        ape: F32,
        pos: I32,
        partial_kv: F32,
        partial_score: F32,
        odd: Option<(F32, F32)>,
        norm: Bf16,
        cs: F32,
        cache: Bf16,
        t: u32,
        eps: f32,
    ) -> Result<()> {
        let (odd_kv, odd_score) = partial_args(odd, false)?;
        let (odd_kv_write, odd_score_write) = partial_args(odd, true)?;
        let blocks = cache.rows(512)?;
        let max_pos = cs.rows(64)?;
        call!(
            self.hca_compress_save_and_flush,
            s,
            (t, 1, 1),
            512,
            kv.read([t, 512])?,
            score.read([t, 512])?,
            ape.read([128, 512])?,
            pos.read([t])?,
            partial_kv.write([128, 512])?,
            partial_score.write([128, 512])?,
            norm.read([512])?,
            cs.read([max_pos, 64])?,
            cache.write([blocks, 512])?,
            blocks,
            max_pos,
            eps,
            odd_kv,
            odd_score
        )?;
        self.hca_save_partial_impl(
            s,
            kv,
            score,
            ape,
            pos,
            partial_kv,
            partial_score,
            t,
            odd_kv_write,
            odd_score_write,
        )
    }
    pub fn hca_save_partial(
        &self,
        s: &Stream,
        kv: F32,
        score: F32,
        ape: F32,
        pos: I32,
        partial_kv: F32,
        partial_score: F32,
        t: u32,
    ) -> Result<()> {
        self.hca_save_partial_impl(
            s,
            kv,
            score,
            ape,
            pos,
            partial_kv,
            partial_score,
            t,
            Arg::Null,
            Arg::Null,
        )
    }

    fn hca_save_partial_impl(
        &self,
        s: &Stream,
        kv: F32,
        score: F32,
        ape: F32,
        pos: I32,
        partial_kv: F32,
        partial_score: F32,
        t: u32,
        odd_kv: Arg<'_>,
        odd_score: Arg<'_>,
    ) -> Result<()> {
        call!(
            self.hca_save_partial,
            s,
            (t.min(128), 1, 1),
            512,
            kv.read([t, 512])?,
            score.read([t, 512])?,
            ape.read([128, 512])?,
            pos.read([t])?,
            partial_kv.write([128, 512])?,
            partial_score.write([128, 512])?,
            t,
            odd_kv,
            odd_score
        )
    }

    /// Pass a device prefix length for DSpark block attention. None selects causal windows.
    pub fn hca_attend(
        &self,
        s: &Stream,
        q: Bf16,
        swa: Bf16,
        comp: Option<Bf16>,
        sink: F32,
        pos: I32,
        prefix: Option<I32>,
        out: Bf16,
        t: u32,
        ring: u32,
        window: u32,
    ) -> Result<()> {
        let cap = swa.rows(512)?;
        let blocks = comp.map(|v| v.rows(512)).transpose()?.unwrap_or(0);
        ensure(t > 0 && window > 0, "empty attention shape")?;
        let needed = u64::from(window) + u64::from(t) - u64::from(prefix.is_none());
        ensure(
            ring == 0 || (ring <= cap && u64::from(ring) >= needed),
            "SWA ring too small for all query windows",
        )?;
        call!(
            self.hca_attend,
            s,
            (t, 64, 1),
            256,
            q.read([t, 64, 512])?,
            swa.read([cap, 512])?,
            comp.map(|v| v.read([blocks, 512]))
                .transpose()?
                .unwrap_or(Arg::Null),
            sink.read([64])?,
            pos.read([t])?,
            prefix
                .map(|v| v.read([1]))
                .transpose()?
                .unwrap_or(Arg::Null),
            out.write([t, 64, 512])?,
            t,
            ring,
            window,
            cap,
            blocks
        )
    }

    pub fn vha_postmix_inv_rope(
        &self,
        s: &Stream,
        o: Bf16,
        m: F32,
        pos: I32,
        cs: Option<F32>,
        out: Bf16,
        t: u32,
        d: u32,
    ) -> Result<()> {
        ensure(d >= 64 && d % 2 == 0, "invalid VHA head width")?;
        let max_pos = cs.map(|v| v.rows(64)).transpose()?.unwrap_or(0);
        call!(
            self.vha_postmix_inv_rope,
            s,
            (t, 64, 1),
            128,
            o.read([t, 64, d])?,
            m.read([64, 64])?,
            pos.read([t])?,
            cs.map(|v| v.read([max_pos, 64]))
                .transpose()?
                .unwrap_or(Arg::Null),
            out.write([t, 64, d])?,
            d,
            max_pos
        )
    }

    /// qpe starts at the first rotary element. Use stride 256 for a view at offset 192.
    pub fn dsa_rope_store<'a>(
        &self,
        s: &Stream,
        qpe: Bf16,
        kpe: Bf16,
        kv: Bf16,
        pos: I32,
        cs: F32,
        cache: impl Into<KvCache<'a>>,
        t: u32,
        stride: u32,
    ) -> Result<()> {
        let cache = cache.into();
        let (prefix_rows, suffix_rows, cap) = cache.shape(576)?;
        let max_pos = cs.rows(64)?;
        call!(
            self.dsa_rope_store,
            s,
            (t, 65, 1),
            32,
            qpe.span(rope_span(t, stride)?, true)?,
            kpe.read([t, 64])?,
            kv.read([t, 512])?,
            pos.read([t])?,
            cs.read([max_pos, 64])?,
            cache.suffix.write([suffix_rows, 576])?,
            cap,
            max_pos,
            stride,
            prefix_rows
        )
    }

    pub fn indexer_prep<'a>(
        &self,
        s: &Stream,
        q: Bf16,
        k: Bf16,
        w: Bf16,
        b: Bf16,
        pos: I32,
        cs: F32,
        cache: impl Into<KvCache<'a>>,
        t: u32,
    ) -> Result<()> {
        let cache = cache.into();
        let (prefix_rows, suffix_rows, cap) = cache.shape(128)?;
        let max_pos = cs.rows(64)?;
        call!(
            self.indexer_prep,
            s,
            (t, 65, 1),
            128,
            q.write([t, 64, 128])?,
            k.read([t, 128])?,
            w.read([128])?,
            b.read([128])?,
            pos.read([t])?,
            cs.read([max_pos, 64])?,
            cache.suffix.write([suffix_rows, 128])?,
            cap,
            max_pos,
            prefix_rows
        )
    }

    pub fn flashindexer_select(
        &self,
        s: &Stream,
        hidden: Bf16,
        gate: Bf16,
        bias: F32,
        weights: F32,
        ids: I32,
        selected: F32,
        t: u32,
        d: u32,
    ) -> Result<()> {
        call!(
            self.flashindexer_select,
            s,
            (t, 1, 1),
            256,
            hidden.read([t, d])?,
            gate.read([64, d])?,
            bias.read([64])?,
            weights.read([t, 64])?,
            ids.write([t, 8])?,
            selected.write([t, 8])?,
            d
        )
    }

    pub fn indexer_score<'a>(
        &self,
        s: &Stream,
        q: Bf16,
        cache: impl Into<KvCache<'a>>,
        weights: F32,
        heads: Option<I32>,
        pos: I32,
        scores: F32,
        t: u32,
        topk: u32,
        window: u32,
    ) -> Result<()> {
        let cache = cache.into();
        let (prefix_rows, suffix_rows, cap) = cache.shape(128)?;
        let h = if heads.is_some() { 8 } else { 64 };
        call!(
            self.indexer_score,
            s,
            (t.div_ceil(4), cap.div_ceil(64).min(65535), cap.div_ceil(64 * 65535)),
            128,
            q.read([t, 64, 128])?,
            cache.suffix.read([suffix_rows, 128])?,
            weights.read([t, h])?,
            heads
                .map(|v| v.read([t, 8]))
                .transpose()?
                .unwrap_or(Arg::Null),
            pos.read([t])?,
            scores.write([t, cap])?,
            cap,
            topk,
            window,
            cache.read_prefix(prefix_rows, 128)?,
            prefix_rows,
            t
        )
    }

    /// Score full-head queries with DoSA++ and append the native SWA tail.
    pub fn indexer_dosa(
        &self, dosa: &crate::dosa_plus::DosaPlusOps, s: &Stream, q: Bf16, cache: KvCache,
        weights: F32, pos: I32, scores: F32, indices: I32, lens: I32,
        rows: u32, topk: u32, window: u32,
    ) -> Result<()> {
        let (split, suffix, width) = cache.shape(128)?;
        let stride = topk.checked_add(window).ok_or(invalid("index stride overflow"))?;
        validate(s, &[
            q.read([rows, 64, 128])?, cache.suffix.read([suffix, 128])?,
            cache.read_prefix(split, 128)?, weights.read([rows, 64])?, pos.read([rows])?,
            scores.write([rows, width])?, indices.write([rows, stride])?, lens.write([rows])?,
        ])?;
        dosa.run(s, crate::dosa_plus::Launch {
            q: q.ptr, keys: cache.suffix.ptr, prefix: cache.prefix.map_or(0, |p| p.ptr),
            w: weights.ptr, pos: pos.ptr, scores: scores.ptr, out: indices.ptr, lens: lens.ptr,
            rows, heads: 64, width, topk, stride, ratio: 1, split, qscale: 1., wscale: 1.,
            ..Default::default()
        })
    }

    /// Score history, select up to 2048 positions, then append SWA. Scratch is [t, cache rows].
    pub fn indexer_score_topk<'a>(
        &self,
        s: &Stream,
        q: Bf16,
        cache: impl Into<KvCache<'a>>,
        weights: F32,
        heads: Option<I32>,
        pos: I32,
        scratch: F32,
        indices: I32,
        lens: I32,
        t: u32,
        topk: u32,
        window: u32,
    ) -> Result<()> {
        ensure(
            (1..=2048).contains(&topk) && window > 0 && window <= i32::MAX as u32 - topk,
            "invalid indexer selection width",
        )?;
        let cache = cache.into();
        let (_, _, cap) = cache.shape(128)?;
        let select = prepare!(
            self.indexer_score_topk,
            s,
            (t, 1, 1),
            256,
            scratch.read([t, cap])?,
            pos.read([t])?,
            indices.write([t, topk + window])?,
            lens.write([t])?,
            cap,
            topk,
            window
        )?;
        self.indexer_score(s, q, cache, weights, heads, pos, scratch, t, topk, window)?;
        select.enqueue()
    }
    pub fn mla_attend_sink<'a>(
        &self,
        s: &Stream,
        q: Bf16,
        qpe: Bf16,
        cache: impl Into<KvCache<'a>>,
        sink: F32,
        pos: I32,
        selection: Option<(I32, I32, u32)>,
        out: Bf16,
        t: u32,
        pe_stride: u32,
    ) -> Result<()> {
        let cache = cache.into();
        let (prefix_rows, suffix_rows, cap) = cache.shape(576)?;
        let (indices, lens, width) = match selection {
            Some((idx, len, width)) => (idx.read([t, width])?, len.read([t])?, width),
            None => (Arg::Null, Arg::Null, 0),
        };
        call!(
            self.mla_attend_sink,
            s,
            (t, 64, 1),
            256,
            q.read([t, 64, 512])?,
            qpe.span(rope_span(t, pe_stride)?, false)?,
            cache.suffix.read([suffix_rows, 576])?,
            sink.read([64])?,
            pos.read([t])?,
            indices,
            lens,
            out.write([t, 64, 512])?,
            t,
            width,
            cap,
            pe_stride,
            cache.read_prefix(prefix_rows, 576)?,
            prefix_rows
        )
    }

    pub fn split_router(
        &self,
        s: &Stream,
        logits: F32,
        bias: F32,
        scale: F32,
        ids: I32,
        weights: F32,
        t: u32,
        e: u32,
        topk: u32,
    ) -> Result<()> {
        self.split_router_with_ranks(s, logits, bias, scale, ids, weights, None, t, e, topk)
    }

    /// Optionally returns each selected route's score rank while preserving the slot order.
    pub fn split_router_with_ranks(
        &self,
        s: &Stream,
        logits: F32,
        bias: F32,
        scale: F32,
        ids: I32,
        weights: F32,
        ranks: Option<I32>,
        t: u32,
        e: u32,
        topk: u32,
    ) -> Result<()> {
        ensure(
            e <= 512 && topk > 0 && topk <= e,
            "invalid router expert count or top-k",
        )?;
        call!(
            self.split_router,
            s,
            (t, 1, 1),
            128,
            logits.read([t, 2, e])?,
            bias.read([e])?,
            scale.read([e])?,
            ids.write([t, topk])?,
            weights.write([t, topk])?,
            ranks
                .map(|r| r.write([t, topk]))
                .transpose()?
                .unwrap_or(Arg::Null),
            e,
            topk
        )
    }

    pub fn multimax_f32(
        &self,
        s: &Stream,
        x: F32,
        ranges: F32,
        ts: F32,
        t: u32,
        v: u32,
    ) -> Result<()> {
        let n = dim(elements(&[t, v])?)?;
        call!(
            self.multimax_f32,
            s,
            (n.div_ceil(256), 1, 1),
            256,
            x.write([t, v])?,
            ranges.read([4])?,
            ts.read([4])?,
            n
        )
    }

    pub fn grouped_o_proj(
        &self,
        s: &Stream,
        x: Bf16,
        w: Bf16,
        out: Bf16,
        t: u32,
        groups: u32,
        width: u32,
        rank: u32,
    ) -> Result<()> {
        call!(
            self.grouped_o_proj,
            s,
            (t, rank.div_ceil(4), groups),
            128,
            x.read([t, groups, width])?,
            w.read([groups, rank, width])?,
            out.write([t, groups, rank])?,
            groups,
            width,
            rank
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
        op: Ernie55Ops,
    }
    impl Gpu {
        fn new() -> Self {
            let ctx = CudaContext::new(0).unwrap();
            let s = ctx.stream().unwrap();
            let op = Ernie55Ops::load(&ctx).unwrap();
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
                error <= abs + rel * w.abs(),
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
    fn situ(g: f64, u: f64) -> f64 {
        4. * (g / 4.).tanh() * sigmoid(g) * 25. * (u / 25.).tanh()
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

    #[test]
    fn ernie55_activation_dequant_multimax_and_grouped_projection() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let n = 273;
        let x = fixture(n, 3, 34.);
        let u = fixture(n, 101, 76.);
        let (dx, du, y) = (gpu.bf(&x), gpu.bf(&u), gpu.zeros(n));
        op.situ_mul_bf16(s, dx.v(), du.v(), y.v(), n as u32, 4., 25.)
            .unwrap();
        gpu.check_b(
            "situ",
            &y,
            &x.iter()
                .zip(&u)
                .map(|(&a, &b)| situ(a, b))
                .collect::<Vec<_>>(),
            1e-7,
            0.004,
        );
        op.sigmoid_mul_bf16(s, dx.v(), du.v(), y.v(), n as u32)
            .unwrap();
        gpu.check_b(
            "sigmoid_mul",
            &y,
            &x.iter()
                .zip(&u)
                .map(|(&a, &b)| bf(a * bf(sigmoid(b))))
                .collect::<Vec<_>>(),
            1e-36,
            0.,
        );
        // The second shape is vectorized.
        for (rows, cols) in [(129usize, 259usize), (130, 272)] {
            let w: Vec<u8> = (0..rows * cols).map(|i| i as u8).collect();
            let scales = vec![0.25, 0.5, 1., 2., 3., 4.];
            let fp8 = gpu.put(&w);
            let inv = gpu.f(&scales);
            let dst = gpu.zeros(w.len());
            op.dequant_fp8_block128_to_bf16(
                s,
                fp8.v(),
                inv.v(),
                dst.v(),
                rows as u32,
                cols as u32,
                128,
                128,
            )
            .unwrap();
            let vals = w
                .iter()
                .enumerate()
                .map(|(i, &v)| bf(fp8_value(v) * scales[(i / cols / 128) * 3 + (i % cols / 128)]))
                .collect::<Vec<_>>();
            gpu.check_b("fp8", &dst, &vals, 0., 0.);
        }
        let mut z = fixture(48, 17, 12.);
        z[4] = f64::NEG_INFINITY;
        z[39] = f64::NEG_INFINITY;
        let (r, ts) = ([-2., 1., -4., 3.], [0.125, -0.5, 0.25, -0.03125]);
        let (logits, dr, dt) = (gpu.f(&z), gpu.f(&r), gpu.f(&ts));
        op.multimax_f32(s, logits.v(), dr.v(), dt.v(), 3, 16)
            .unwrap();
        for v in &mut z {
            if v.is_finite() {
                *v += ts[0] * (r[0] - *v).max(0.)
                    + ts[1] * (*v - r[1]).max(0.)
                    + ts[2] * (r[2] - *v).max(0.).powi(2)
                    + ts[3] * (*v - r[3]).max(0.).powi(2)
            }
        }
        gpu.check_f("multimax", &logits, &z, 1e-5, 1e-7);
        let (t, g, k, n) = (9, 3, 35, 17);
        let a = fixture(t * g * k, 4, 1.);
        let w = fixture(g * n * k, 5, 0.2);
        let (da, dw, dy) = (gpu.bf(&a), gpu.bf(&w), gpu.zeros(t * g * n));
        op.grouped_o_proj(s, da.v(), dw.v(), dy.v(), t as _, g as _, k as _, n as _)
            .unwrap();
        let want = (0..t * g * n)
            .map(|i| {
                dot(
                    &a[i / n * k..][..k],
                    &w[((i / n % g) * n + i % n) * k..][..k],
                )
            })
            .collect::<Vec<_>>();
        gpu.check_b("wo_a", &dy, &want, 1e-6, 0.004);
    }

    struct Slab {
        n: usize,
        k: usize,
        stride: usize,
        bytes: Vec<u8>,
    }
    impl Slab {
        fn new(n: usize, k: usize, slots: usize, seed: usize) -> Self {
            let stride = n * (k / 2 + k / 32) + 16;
            let mut bytes = vec![0xcc; stride * slots];
            let mut rand = seed as u32;
            for slot in bytes.chunks_exact_mut(stride) {
                for byte in &mut slot[..n * k / 2] {
                    rand = rand.wrapping_mul(1664525).wrapping_add(1013904223);
                    *byte = (rand >> 24) as u8;
                }
                for (i, byte) in slot[n * k / 2..n * k / 2 + n * k / 32]
                    .iter_mut()
                    .enumerate()
                {
                    *byte = if i % 73 == 0 {
                        0
                    } else {
                        119 + ((i + seed) % 4) as u8
                    };
                }
            }
            Self {
                n,
                k,
                stride,
                bytes,
            }
        }
        fn project(&self, slot: usize, x: &[f64]) -> Vec<f64> {
            let data = &self.bytes[self.stride * slot..];
            const MAG: [f64; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
            (0..self.n)
                .map(|r| {
                    (0..self.k / 32)
                        .map(|group| {
                            let exp = data[self.n * self.k / 2 + r * self.k / 32 + group];
                            let base = group * 32;
                            let sum = (base..base + 32)
                                .map(|i| {
                                    let nib = (data[(r * self.k + i) / 2] >> (4 * (i % 2))) & 15;
                                    x[i] * MAG[usize::from(nib & 7)]
                                        * if nib >= 8 { -1. } else { 1. }
                                })
                                .sum::<f64>();
                            if exp == 0 {
                                0.
                            } else {
                                sum * 2f64.powi(i32::from(exp) - 127)
                            }
                        })
                        .sum()
                })
                .collect()
        }
        fn matrix<'a>(&self, d: &'a Device<u8>) -> ExpertMatrix<'a> {
            ExpertMatrix::new(d.v(), self.n as _, self.k as _, self.stride).unwrap()
        }
    }
    fn check_moe_down(gpu: &Gpu, out: &Device<u16>, oracle: &[f64], staged: &[f64], label: &str) {
        // Check the down projection on its exact BF16 input and the complete two-kernel path.
        let actual: Vec<_> = gpu.get(out).into_iter().map(decode).collect();
        compare(label, &actual, staged, 5e-6, 0.004);
        compare(&format!("{label}_end_to_end"), &actual, oracle, 5e-6, 0.004);
    }
    fn check_moe(t: usize, k: usize, n: usize, topk: usize) {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let capacity = if k == 2048 { 1 } else { 3 };
        let g = Slab::new(n, k, capacity, 13);
        let u = Slab::new(n, k, capacity, 19);
        let down = Slab::new(k, n, capacity, 31);
        let (dg, du, dd) = (gpu.put(&g.bytes), gpu.put(&u.bytes), gpu.put(&down.bytes));
        let (mg, mu, md) = (g.matrix(&dg), u.matrix(&du), down.matrix(&dd));
        let x = fixture(t * k, 3, 2.);
        let slots = (0..t * topk)
            .map(|i| {
                if topk > 1 && i % 7 == 1 {
                    -1
                } else {
                    ((i * 2 + i / topk) % capacity) as i32
                }
            })
            .collect::<Vec<_>>();
        let weights = fixture(t * topk, 21, 0.75);
        let (xx, slot, weight) = (gpu.bf(&x), gpu.put(&slots), gpu.f(&weights));
        let (mid, out) = (gpu.zeros(slots.len() * n), gpu.zeros(t * k));
        let inters = gpu.put(&vec![n as i32; slots.len()]);
        let mut mids = vec![0.; slots.len() * n];
        let mut ends = vec![0.; slots.len() * k];
        for (route, &sl) in slots.iter().enumerate() {
            if sl < 0 {
                continue;
            }
            let input = &x[route / topk * k..][..k];
            let gate = g.project(sl as usize, input);
            let up = u.project(sl as usize, input);
            let m = &mut mids[route * n..][..n];
            for i in 0..n {
                m[i] = situ(gate[i], up[i]);
            }
            let rounded = m.iter().copied().map(bf).collect::<Vec<_>>();
            let y = down.project(sl as usize, &rounded);
            for i in 0..k {
                ends[route * k + i] = y[i] * weights[route];
            }
        }
        let project_mid = |route: usize, data: &[u16]| -> Vec<f64> {
            let sl = slots[route];
            if sl < 0 {
                return vec![0.; k];
            }
            let mid: Vec<_> = data.iter().copied().map(decode).collect();
            down.project(sl as usize, &mid)
                .into_iter()
                .map(|v| v * weights[route])
                .collect()
        };
        if t <= 8 {
            if t == 1 {
                op.mxfp4_moe_gate_up_situ(
                    s,
                    xx.v(),
                    mg,
                    mu,
                    slot.v(),
                    inters.v(),
                    mid.v(),
                    topk as _,
                )
                .unwrap();
                op.mxfp4_moe_down_reduce(
                    s,
                    mid.v(),
                    md,
                    slot.v(),
                    inters.v(),
                    weight.v(),
                    out.v(),
                    topk as _,
                )
                .unwrap();
            } else {
                op.mxfp4_moe_gate_up_situ_batched(
                    s,
                    xx.v(),
                    mg,
                    mu,
                    slot.v(),
                    inters.v(),
                    mid.v(),
                    t as _,
                    topk as _,
                )
                .unwrap();
                op.mxfp4_moe_down_reduce_batched(
                    s,
                    mid.v(),
                    md,
                    slot.v(),
                    inters.v(),
                    weight.v(),
                    out.v(),
                    t as _,
                    topk as _,
                )
                .unwrap();
            }
            gpu.check_b("mx_decode_mid", &mid, &mids, 1e-6, 0.00395);
            let sums = (0..t * k)
                .map(|i| {
                    (0..topk)
                        .map(|j| ends[(i / k * topk + j) * k + i % k])
                        .sum()
                })
                .collect::<Vec<_>>();
            let mut staged = vec![0.; t * k];
            for (i, row) in gpu.get(&mid).chunks_exact(n).enumerate() {
                for (j, v) in project_mid(i, row).into_iter().enumerate() {
                    staged[(i / topk) * k + j] += v;
                }
            }
            check_moe_down(&gpu, &out, &sums, &staged, "mx_decode_down");
        } else {
            let mut order = (0..slots.len()).collect::<Vec<_>>();
            order.sort_by_key(|&i| slots[i]);
            let mut ids = Vec::new();
            let mut offsets = Vec::new();
            for (j, &i) in order.iter().enumerate() {
                if ids.last() != Some(&slots[i]) {
                    ids.push(slots[i]);
                    offsets.push(j as i32);
                }
            }
            offsets.push(order.len() as i32);
            let groups = ids.len() as u32;
            ids.push(-1);
            offsets.push(order.len() as i32);
            let (ids, off, active) = (gpu.put(&ids), gpu.put(&offsets), gpu.put(&[groups as i32]));
            let gr = ExpertGroups {
                slots: ids.v(),
                inters: inters.v(),
                offsets: off.v(),
                active: active.v(),
                groups: groups + 1,
                routes: order.len() as _,
            };
            let tok = gpu.put(&order.iter().map(|i| (i / topk) as i32).collect::<Vec<_>>());
            let rw = gpu.f(&order.iter().map(|&i| weights[i]).collect::<Vec<_>>());
            let sorted = gpu.zeros(order.len() * k);
            op.mxfp4_moe_pf_gate_up_situ(s, xx.v(), mg, mu, gr, tok.v(), mid.v(), t as _)
                .unwrap();
            op.mxfp4_moe_pf_down(s, mid.v(), md, gr, rw.v(), sorted.v())
                .unwrap();
            let m = order
                .iter()
                .flat_map(|i| mids[i * n..][..n].iter().copied())
                .collect::<Vec<_>>();
            gpu.check_b("mx_prefill_mid", &mid, &m, 2e-6, 0.00395);
            let y = order
                .iter()
                .flat_map(|i| ends[i * k..][..k].iter().copied())
                .collect::<Vec<_>>();
            let staged = gpu
                .get(&mid)
                .chunks_exact(n)
                .zip(&order)
                .flat_map(|(row, &i)| project_mid(i, row))
                .collect::<Vec<_>>();
            check_moe_down(&gpu, &sorted, &y, &staged, "mx_prefill_down");

            let grouper = crate::nvfp4_moe::Nvfp4MoeKernels::load(&gpu.ctx).unwrap();
            let positions = gpu.zeros::<i32>(order.len());
            s.begin_capture().unwrap();
            grouper
                .group_small_batch(
                    s,
                    slot.0.ptr(),
                    weight.0.ptr(),
                    ids.0.ptr(),
                    off.0.ptr(),
                    active.0.ptr(),
                    tok.0.ptr(),
                    rw.0.ptr(),
                    positions.0.ptr(),
                    t,
                    topk,
                    capacity,
                )
                .unwrap();
            op.mxfp4_moe_pf_gate_up_situ(s, xx.v(), mg, mu, gr, tok.v(), mid.v(), t as _)
                .unwrap();
            op.mxfp4_moe_pf_down(s, mid.v(), md, gr, rw.v(), sorted.v())
                .unwrap();
            grouper
                .reduce_sorted_slots_bf16(
                    s,
                    sorted.0.ptr(),
                    positions.0.ptr(),
                    out.0.ptr(),
                    t,
                    topk,
                    k,
                )
                .unwrap();
            let graph = s.end_capture_instantiate().unwrap();
            graph.launch(s).unwrap();
            let combined = (0..t * k)
                .map(|i| {
                    (0..topk)
                        .map(|j| bf(ends[(i / k * topk + j) * k + i % k]))
                        .sum()
                })
                .collect::<Vec<_>>();
            gpu.check_b("mx_prefill_group_and_reduce", &out, &combined, 5e-6, 0.004);
        }
    }
    #[test]
    fn ernie55_mxfp4_single_production_latent() {
        check_moe(1, 2048, 2048, 1)
    }
    #[test]
    fn ernie55_mxfp4_decode_misses() {
        check_moe(1, 96, 64, 4);
        check_moe(8, 96, 64, 10)
    }
    #[test]
    fn ernie55_mxfp4_grouped_prefill_tensor_cores() {
        check_moe(37, 96, 64, 4)
    }

    #[test]
    fn ernie55_mxfp4_ragged_decode_prefill_resident_graph() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        const LAT: usize = 2048;
        const ROW: usize = LAT / 2 + LAT / 32;
        let (hot, cold) = (160 * ROW, 96 * ROW);
        // One hot and two cold slots. Poison padding so a full-width scale base or
        // a hot stride in the cold tier cannot produce the expected values.
        let slab = |code, stride| {
            let mut data = vec![0xffu8; stride + 2 * cold];
            for (start, h) in [(0, 160), (stride, 96), (stride + cold, 32)] {
                data[start..start + h * LAT / 2].fill(code);
                data[start + h * LAT / 2..start + h * ROW].fill(127);
            }
            gpu.put(&data)
        };
        let g = slab(0x22, hot);
        let u = slab(0x33, hot + 4096);
        let d = slab(0x99, hot);
        let gate = ExpertMatrix::ragged(g.v(), LAT as _, 1, 2, hot, cold).unwrap();
        let up = ExpertMatrix::ragged(u.v(), LAT as _, 1, 2, hot + 4096, cold).unwrap();
        let down = ExpertMatrix::ragged(d.v(), LAT as _, 1, 2, hot, cold).unwrap();
        let widths = [96i32, 160, 32, 0];
        let map = gpu.put(&[1i32, 0, 2, 0]);
        let table = gpu.put(&widths);
        let ids = gpu.put(&[0i32, 1, 2, 3, 3, 2, 1, 0]);
        let slots = gpu.zeros::<i32>(8);
        let inters = gpu.zeros::<i32>(8);
        let mut tokens = vec![0.; LAT * 2];
        tokens[0] = 1.;
        tokens[LAT] = -0.5;
        let x = gpu.bf(&tokens);
        let mid = gpu.put(&vec![0x7fc0u16; 8 * LAT]);
        let out = gpu.zeros::<u16>(2 * LAT);
        let weights = [0.5, 0.25, 0.125, 1., 1., 0.125, 0.25, 0.5];
        let rw = gpu.f(&weights);
        let activations = [bf(situ(1., 1.5)), bf(situ(-0.5, -0.75))];
        let project = |t: usize, h: i32| -0.5 * h as f64 * activations[t];
        let run_decode = |rows| {
            op.map_expert_slots(
                s,
                ids.v(),
                map.v(),
                table.v(),
                slots.v(),
                inters.v(),
                rows * 4,
                4,
            )
            .unwrap();
            if rows == 1 {
                op.mxfp4_moe_gate_up_situ(s, x.v(), gate, up, slots.v(), inters.v(), mid.v(), 4)
                    .unwrap();
                op.mxfp4_moe_down_reduce(
                    s,
                    mid.v(),
                    down,
                    slots.v(),
                    inters.v(),
                    rw.v(),
                    out.v(),
                    4,
                )
                .unwrap();
            } else {
                op.mxfp4_moe_gate_up_situ_batched(
                    s,
                    x.v(),
                    gate,
                    up,
                    slots.v(),
                    inters.v(),
                    mid.v(),
                    rows,
                    4,
                )
                .unwrap();
                op.mxfp4_moe_down_reduce_batched(
                    s,
                    mid.v(),
                    down,
                    slots.v(),
                    inters.v(),
                    rw.v(),
                    out.v(),
                    rows,
                    4,
                )
                .unwrap();
            }
        };
        let check = |rows: usize| {
            let tags = gpu.get(&ids);
            let widths_out = gpu.get(&inters);
            let mids = gpu.get(&mid);
            let output = gpu.get(&out);
            for t in 0..rows {
                let mut sum = 0.;
                for r in t * 4..t * 4 + 4 {
                    let h = widths[tags[r] as usize];
                    assert_eq!(widths_out[r], h);
                    let row = &mids[r * LAT..][..LAT];
                    assert!(row[..h as usize].iter().all(|&v| v == bits(activations[t])));
                    assert!(row[h as usize..].iter().all(|&v| v == 0));
                    sum += weights[r] * project(t, h);
                }
                assert!(output[t * LAT..][..LAT].iter().all(|&v| v == bits(sum)));
            }
        };
        run_decode(1);
        check(1);
        s.begin_capture().unwrap();
        run_decode(2);
        let graph = s.end_capture_instantiate().unwrap();
        graph.launch(s).unwrap();
        check(2);
        let changed = gpu.put(&[1i32, 2, 3, 0, 0, 1, 2, 3]);
        s.dtod_async(ids.0.ptr(), changed.0.ptr(), 8 * 4).unwrap();
        graph.launch(s).unwrap();
        check(2);

        let offsets = gpu.put(&[0i32, 2, 4, 6, 8]);
        let active = gpu.put(&[4i32]);
        let groups = ExpertGroups {
            slots: map.v(),
            inters: table.v(),
            offsets: offsets.v(),
            active: active.v(),
            groups: 4,
            routes: 8,
        };
        let tok = gpu.put(&[0i32, 1, 0, 1, 0, 1, 0, 1]);
        let plain = gpu.zeros::<u16>(8 * LAT);
        let reap = gpu.zeros::<u16>(8 * LAT);
        let sq = gpu.zeros::<f32>(8);
        let ord = gpu.zeros::<i32>(8);
        s.memset_d32_async(mid.0.ptr(), 0x7fc07fc0, 8 * LAT / 2)
            .unwrap();
        op.mxfp4_moe_pf_gate_up_situ(s, x.v(), gate, up, groups, tok.v(), mid.v(), 2)
            .unwrap();
        op.mxfp4_moe_pf_down(s, mid.v(), down, groups, rw.v(), plain.v())
            .unwrap();
        op.mxfp4_moe_pf_down_reap(s, mid.v(), down, groups, rw.v(), reap.v(), sq.v(), ord.v())
            .unwrap();
        let actual = gpu.get(&plain);
        assert_eq!(actual, gpu.get(&reap));
        let sq = gpu.get(&sq);
        let ord = gpu.get(&ord);
        for (r, row) in actual.chunks_exact(LAT).enumerate() {
            let y = project(r % 2, widths[r / 2]);
            assert!(row.iter().all(|&v| decode(v) == bf(y * weights[r])));
            assert_eq!(Ernie55Ops::decode_ordered_f32(ord[r] as u32), y as f32);
            let expected = LAT as f64 * y * y;
            assert!((sq[r] as f64 - expected).abs() <= expected * 1e-5);
        }
    }

    #[test]
    fn ernie55_four_stream_mhc() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let (t, d) = (9usize, 97usize);
        let x = fixture(t * 4 * d, 13, 0.12);
        let proj = fixture(24 * 4 * d, 17, 0.35);
        let scale = [0.75, 1.125, 0.5];
        let bias = fixture(24, 23, 0.5);
        let norm = fixture(d, 27, 0.8);
        let (xx, ff, sc, bb, nw) = (
            gpu.bf(&x),
            gpu.f(&proj),
            gpu.f(&scale),
            gpu.f(&bias),
            gpu.bf(&norm),
        );
        let (post, comb, input) = (gpu.zeros(t * 4), gpu.zeros(t * 16), gpu.zeros(t * d));
        let (eps, hc, ne) = (0.5f32, 0.0001f32, 0.00001f32);
        op.mhc_pre(
            s,
            xx.v(),
            ff.v(),
            sc.v(),
            bb.v(),
            nw.v(),
            post.v(),
            comb.v(),
            input.v(),
            t as _,
            d as _,
            eps,
            hc,
            ne,
            20,
        )
        .unwrap();
        let (mut p, mut c, mut y, mut raw_head, mut norm_head, mut means) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        for row in x.chunks_exact(4 * d) {
            let raw: Vec<_> = proj.chunks_exact(4 * d).map(|f| dot(f, row)).collect();
            let mixed: Vec<_> = raw
                .iter()
                .enumerate()
                .map(|(j, v)| {
                    v / (rms(row).sqrt() + f64::from(eps))
                        * scale[if j < 4 {
                            0
                        } else if j < 8 {
                            1
                        } else {
                            2
                        }]
                        + bias[j]
                })
                .collect();
            let pre: Vec<_> = mixed[..4]
                .iter()
                .map(|&v| sigmoid(v) + f64::from(hc))
                .collect();
            p.extend(mixed[4..8].iter().map(|&v| 2. * sigmoid(v)));
            let mut matrix = mixed[8..].to_vec();
            for r in matrix.chunks_exact_mut(4) {
                let sum = r.iter().map(|v| v.exp()).sum::<f64>();
                r.iter_mut()
                    .for_each(|v| *v = v.exp() / sum + f64::from(hc));
            }
            for it in 0..20 {
                if it > 0 {
                    for r in matrix.chunks_exact_mut(4) {
                        let sum = r.iter().sum::<f64>() + f64::from(hc);
                        r.iter_mut().for_each(|v| *v /= sum);
                    }
                }
                for j in 0..4 {
                    let sum = matrix[j..].iter().step_by(4).sum::<f64>() + f64::from(hc);
                    matrix[j..].iter_mut().step_by(4).for_each(|v| *v /= sum);
                }
            }
            c.extend(matrix);
            let collapse = |weights: &[f64]| {
                (0..d)
                    .map(|i| bf((0..4).map(|j| row[j * d + i] * weights[j]).sum()))
                    .collect::<Vec<_>>()
            };
            let normalize = |v: &[f64]| {
                v.iter()
                    .zip(&norm)
                    .map(|(a, w)| a * w / (rms(v) + f64::from(ne)).sqrt())
                    .collect::<Vec<_>>()
            };
            y.extend(normalize(&collapse(&pre)));
            let hp = (0..4)
                .map(|j| {
                    sigmoid(raw[j] / (rms(row) + f64::from(eps)).sqrt() * scale[0] + bias[j])
                        + f64::from(hc)
                })
                .collect::<Vec<_>>();
            let head = collapse(&hp);
            norm_head.extend(normalize(&head));
            raw_head.extend(head);
            means.extend((0..d).map(|i| (0..4).map(|j| row[j * d + i]).sum::<f64>() / 4.));
        }
        gpu.check_f("mhc_pre_post", &post, &p, 2e-6, 0.);
        gpu.check_f("mhc_pre_comb", &comb, &c, 2e-6, 0.);
        gpu.check_b("mhc_pre_input", &input, &y, 1e-6, 0.004);
        let layer = fixture(t * d, 33, 0.9);
        let lx = gpu.bf(&layer);
        let res = gpu.zeros(t * 4 * d);
        op.mhc_post(
            s,
            xx.v(),
            lx.v(),
            post.v(),
            comb.v(),
            res.v(),
            t as _,
            d as _,
        )
        .unwrap();
        let want = (0..t * 4 * d)
            .map(|i| {
                let (t, j, k) = (i / (4 * d), i / d % 4, i % d);
                (0..4)
                    .map(|h| c[t * 16 + h * 4 + j] * x[(t * 4 + h) * d + k])
                    .sum::<f64>()
                    + p[t * 4 + j] * layer[t * d + k]
            })
            .collect::<Vec<_>>();
        gpu.check_b("mhc_post", &res, &want, 1e-6, 0.004);
        for (w, expected, label) in [
            (None, &raw_head, "hc_head"),
            (Some(nw.v()), &norm_head, "hc_head_norm"),
        ] {
            op.hc_head(
                s,
                xx.v(),
                ff.v(),
                sc.v(),
                bb.v(),
                w,
                input.v(),
                t as _,
                d as _,
                eps,
                hc,
                ne,
            )
            .unwrap();
            gpu.check_b(label, &input, expected, 1e-6, 0.004);
        }
        op.stream_mean_bf16(s, xx.v(), input.v(), t as _, d as _)
            .unwrap();
        gpu.check_b("stream_mean", &input, &means, 0., 0.004);
    }

    #[test]
    fn ernie55_multimax_upstream_fp32_rounding() {
        let gpu = Gpu::new();
        let mut x = (0..4096)
            .map(|i| ((i as f32 + 0.3125) * 0.317).cos() * 31.0)
            .collect::<Vec<_>>();
        x[0] = f32::NEG_INFINITY;
        x[1] = f32::NAN;
        x[2] = f32::from_bits(1);
        let ranges = [15.625f32, 15.9375, 8.75, 0.3671875];
        let r = gpu.put(&ranges);
        for coeff in [
            [0.25f32, 0.279296875, 0.0625, -0.030151367],
            [-0.13378906, 0.279296875, -0.09765625, -0.030151367],
        ] {
            let output = gpu.put(&x);
            let ts = gpu.put(&coeff);
            gpu.op
                .multimax_f32(&gpu.s, output.v(), r.v(), ts.v(), 16, 256)
                .unwrap();
            for (&v, got) in x.iter().zip(gpu.get(&output)) {
                if v.is_nan() {
                    assert!(got.is_nan());
                    continue;
                }
                let a = (ranges[0] - v).max(0.);
                let b = (v - ranges[1]).max(0.);
                let c = (ranges[2] - v).max(0.);
                let d = (v - ranges[3]).max(0.);
                let expected = if v == f32::NEG_INFINITY {
                    v
                } else {
                    v + coeff[0] * a + coeff[1] * b + coeff[2] * (c * c) + coeff[3] * (d * d)
                };
                assert_eq!(got.to_bits(), expected.to_bits(), "FP32 multimax at {v}");
            }
        }
    }

    #[test]
    fn ernie55_c128_streaming_multiblock() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let t = 269usize;
        let kv = fixture(t * 512, 11, 1.2);
        let sc = fixture(t * 512, 13, 4.);
        let ape = fixture(128 * 512, 17, 3.);
        let norm = fixture(512, 19, 1.5);
        let cs = table(t);
        let (k, score, a, p, w, rot) = (
            gpu.f(&kv),
            gpu.f(&sc),
            gpu.f(&ape),
            gpu.put(&(0..t as i32).collect::<Vec<_>>()),
            gpu.bf(&norm),
            gpu.f(&cs),
        );
        let (pk, ps, cache) = (
            gpu.zeros(128 * 512),
            gpu.zeros(128 * 512),
            gpu.zeros(2 * 512),
        );
        // A graph with fixed 258 query slots crosses two boundaries from an existing partial block.
        for (start, n) in [(0usize, 11usize), (11, 258)] {
            s.begin_capture().unwrap();
            op.hca_compress_save_and_flush(
                s,
                k.v().slice(start * 512, n * 512).unwrap(),
                score.v().slice(start * 512, n * 512).unwrap(),
                a.v(),
                p.v().slice(start, n).unwrap(),
                pk.v(),
                ps.v(),
                w.v(),
                rot.v(),
                cache.v(),
                n as _,
                1e-5,
            )
            .unwrap();
            let graph = s.end_capture_instantiate().unwrap();
            graph.launch(s).unwrap();
            s.synchronize().unwrap();
        }
        let mut expected = vec![];
        for block in 0..2 {
            let mut v = vec![0.; 512];
            for (d, y) in v.iter_mut().enumerate() {
                let exp = (0..128)
                    .map(|j| (sc[(block * 128 + j) * 512 + d] + ape[j * 512 + d]).exp())
                    .collect::<Vec<_>>();
                *y = (0..128)
                    .map(|j| exp[j] * kv[(block * 128 + j) * 512 + d])
                    .sum::<f64>()
                    / exp.iter().sum::<f64>();
            }
            let inv = (rms(&v) + 1e-5).sqrt().recip();
            for i in 0..512 {
                v[i] *= inv * norm[i];
            }
            rotate_tail(&mut v, &cs[block * 128 * 64..], false);
            expected.extend(v);
        }
        gpu.check_b("c128_flush", &cache, &expected, 3e-6, 0.004);
        let mut ek = vec![0.; 128 * 512];
        let mut es = ek.clone();
        for i in 0..t * 512 {
            let j = i % (128 * 512);
            ek[j] = kv[i];
            es[j] = sc[i] + ape[j];
        }
        gpu.check_f("partial_kv", &pk, &ek, 0., 0.);
        gpu.check_f("partial_score", &ps, &es, 1e-6, 0.);
    }

    fn attention_oracle(
        query: &[f64],
        pe: &[f64],
        keys: &[&[f64]],
        sink: f64,
        scale: f64,
    ) -> Vec<f64> {
        let scores = keys
            .iter()
            .map(|k| (dot(query, &k[..512]) + dot(pe, &k[512..])) * scale)
            .collect::<Vec<_>>();
        let max = scores.iter().copied().fold(sink, f64::max);
        let exp = scores.iter().map(|v| (v - max).exp()).collect::<Vec<_>>();
        let total = exp.iter().sum::<f64>() + (sink - max).exp();
        (0..512)
            .map(|d| keys.iter().zip(&exp).map(|(k, p)| k[d] * p).sum::<f64>() / total)
            .collect()
    }

    #[test]
    fn ernie55_hca_insert_attention_and_dspark() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let (prefix, t, window) = (124usize, 9usize, 6usize);
        let ctx = prefix + t;
        let kv = fixture(ctx * 512, 31, 0.7);
        let cs = table(ctx);
        let q = fixture(t * 64 * 512, 33, 0.09);
        let pos = gpu.put(&(0..ctx as i32).collect::<Vec<_>>());
        let (k, rot, query, cache) = (gpu.bf(&kv), gpu.f(&cs), gpu.bf(&q), gpu.zeros(ctx * 512));
        let positions = pos.v().slice(prefix, t).unwrap();
        op.hca_qnorm_rope_kv_insert(
            s,
            None,
            k.v(),
            pos.v(),
            rot.v(),
            cache.v(),
            prefix as _,
            0,
            1e-4,
        )
        .unwrap();
        op.hca_qnorm_rope_kv_insert(
            s,
            Some(query.v()),
            k.v().slice(prefix * 512, t * 512).unwrap(),
            positions,
            rot.v(),
            cache.v(),
            t as _,
            0,
            1e-4,
        )
        .unwrap();
        let mut rotated = kv.clone();
        for (i, v) in rotated.chunks_exact_mut(512).enumerate() {
            rotate_tail(v, &cs[i * 64..], false);
        }
        gpu.check_b("hca_rotated_kv", &cache, &rotated, 1e-7, 0.004);
        rotated.iter_mut().for_each(|v| *v = bf(*v));
        let mut normalized = q.clone();
        for (i, v) in normalized.chunks_exact_mut(512).enumerate() {
            let inv = (rms(v) + 1e-4).sqrt().recip();
            v.iter_mut().for_each(|a| *a *= inv);
            rotate_tail(v, &cs[(prefix + i / 64) * 64..], false);
        }
        gpu.check_b("hca_qnorm_rope", &query, &normalized, 1e-6, 0.004);
        normalized.iter_mut().for_each(|v| *v = bf(*v));
        let comp = fixture(512, 37, 0.8);
        let sink = fixture(64, 39, 1.7);
        let (compressed, sinks, pfx, out) = (
            gpu.bf(&comp),
            gpu.f(&sink),
            gpu.put(&[prefix as i32]),
            gpu.zeros(t * 64 * 512),
        );
        // Insert the exact live suffix into a non-power-of-two ring, wrapping its physical end.
        let ring = window + t;
        let ring_cache = gpu.zeros(ring * 512);
        op.hca_qnorm_rope_kv_insert(
            s,
            None,
            k.v().slice((ctx - ring) * 512, ring * 512).unwrap(),
            pos.v().slice(ctx - ring, ring).unwrap(),
            rot.v(),
            ring_cache.v(),
            ring as _,
            ring as _,
            1e-4,
        )
        .unwrap();
        for (dspark, ring_mode) in [(false, false), (false, true), (true, true)] {
            op.hca_attend(
                s,
                query.v(),
                if ring_mode { ring_cache.v() } else { cache.v() },
                if dspark { None } else { Some(compressed.v()) },
                sinks.v(),
                positions,
                dspark.then(|| pfx.v()),
                out.v(),
                t as _,
                if ring_mode { ring as _ } else { 0 },
                window as _,
            )
            .unwrap();
            let mut want = Vec::new();
            for token in 0..t {
                let end = if dspark { ctx } else { prefix + token + 1 };
                let start = if dspark {
                    prefix - window
                } else {
                    end - window
                };
                let mut keys = Vec::new();
                if !dspark && end >= 128 {
                    keys.push(comp.as_slice());
                }
                keys.extend((start..end).map(|j| &rotated[j * 512..][..512]));
                for h in 0..64 {
                    want.extend(attention_oracle(
                        &normalized[(token * 64 + h) * 512..][..512],
                        &[],
                        &keys,
                        sink[h],
                        512f64.sqrt().recip(),
                    ));
                }
            }
            gpu.check_b(
                if dspark { "dspark_block" } else { "hca_joint" },
                &out,
                &want,
                3e-6,
                0.0041,
            );
        }
    }

    #[test]
    fn ernie55_vha_and_inverse_rope() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let t = 2usize;
        let cs = table(8);
        let mat = fixture(64 * 64, 41, 0.04);
        let positions = [7i32, 3];
        let (m, rot, p) = (gpu.f(&mat), gpu.f(&cs), gpu.put(&positions));
        for d in [256, 512] {
            let x = fixture(t * 64 * d, 43, 1.);
            let (xx, y) = (gpu.bf(&x), gpu.zeros(t * 64 * d));
            op.vha_postmix_inv_rope(
                s,
                xx.v(),
                m.v(),
                p.v(),
                (d == 512).then(|| rot.v()),
                y.v(),
                t as _,
                d as _,
            )
            .unwrap();
            let mut want = vec![0.; t * 64 * d];
            for (row, v) in want.chunks_exact_mut(d).enumerate() {
                for (i, a) in v.iter_mut().enumerate() {
                    *a = (0..64)
                        .map(|g| mat[row % 64 * 64 + g] * x[(row / 64 * 64 + g) * d + i])
                        .sum();
                }
                if d == 512 {
                    rotate_tail(v, &cs[positions[row / 64] as usize * 64..], true);
                }
            }
            gpu.check_b("vha", &y, &want, 1e-6, 0.004);
        }
    }

    #[test]
    fn ernie55_mla_strided_cache_and_sink() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let (t, d) = (9usize, 256usize);
        let cs = table(t);
        let pos = (0..t as i32).collect::<Vec<_>>();
        let src = fixture(t * 64 * d, 51, 0.5);
        let kpe = fixture(t * 64, 53, 0.7);
        let kv = fixture(t * 512, 55, 0.8);
        let (q, k, v, p, rot, cache) = (
            gpu.bf(&src),
            gpu.bf(&kpe),
            gpu.bf(&kv),
            gpu.put(&pos),
            gpu.f(&cs),
            gpu.zeros(t * 576),
        );
        let view = q.v().slice(192, src.len() - 192).unwrap();
        op.dsa_rope_store(
            s,
            view,
            k.v(),
            v.v(),
            p.v(),
            rot.v(),
            cache.v(),
            t as _,
            d as _,
        )
        .unwrap();
        let mut qrot = src.clone();
        for (i, row) in qrot.chunks_exact_mut(d).enumerate() {
            rotate_tail(row, &cs[i / 64 * 64..], false);
        }
        gpu.check_b("mla_qpe", &q, &qrot, 1e-7, 0.004);
        qrot.iter_mut().for_each(|v| *v = bf(*v));
        let mut cached = Vec::new();
        for i in 0..t {
            let mut row = kv[i * 512..][..512].to_vec();
            row.extend(&kpe[i * 64..][..64]);
            rotate_tail(&mut row, &cs[i * 64..], false);
            cached.extend(row);
        }
        gpu.check_b("mla_store", &cache, &cached, 1e-7, 0.004);
        cached.iter_mut().for_each(|v| *v = bf(*v));
        let abs = fixture(t * 64 * 512, 57, 0.6);
        let sinks = fixture(64, 59, 2.);
        let (qa, sink, out) = (gpu.bf(&abs), gpu.f(&sinks), gpu.zeros(t * 64 * 512));
        let ix = (0..t).flat_map(|i| [i as i32, 0, -1]).collect::<Vec<_>>();
        let lens = (0..t)
            .map(|i| if i == 0 { 1i32 } else { 2 })
            .collect::<Vec<_>>();
        let (idx, len) = (gpu.put(&ix), gpu.put(&lens));
        for sparse in [false, true] {
            op.mla_attend_sink(
                s,
                qa.v(),
                view,
                cache.v(),
                sink.v(),
                p.v(),
                sparse.then(|| (idx.v(), len.v(), 3)),
                out.v(),
                t as _,
                256,
            )
            .unwrap();
            let mut want = Vec::new();
            for i in 0..t {
                let ids: Vec<_> = if sparse {
                    ix[i * 3..][..lens[i] as usize]
                        .iter()
                        .map(|&v| v as usize)
                        .collect()
                } else {
                    (0..=i).collect()
                };
                let keys = ids
                    .iter()
                    .map(|j| &cached[j * 576..][..576])
                    .collect::<Vec<_>>();
                for h in 0..64 {
                    let row = i * 64 + h;
                    want.extend(attention_oracle(
                        &abs[row * 512..][..512],
                        &qrot[row * d + 192..][..64],
                        &keys,
                        sinks[h],
                        1. / 16.,
                    ));
                }
            }
            gpu.check_b("mla_sink", &out, &want, 2e-6, 0.0041);
        }
    }

    fn indexer_transform(row: &[f64], cs: &[f64]) -> Vec<f64> {
        let mut rotated = row.to_vec();
        for j in 0..32 {
            rotated[j] = bf(row[j] * cs[j] - row[j + 32] * cs[j + 32]);
            rotated[j + 32] = bf(row[j] * cs[j + 32] + row[j + 32] * cs[j]);
        }
        // Direct Sylvester matrix multiplication, independent of the GPU butterflies.
        (0..128usize)
            .map(|r| {
                rotated
                    .iter()
                    .enumerate()
                    .map(|(c, x)| {
                        if (r & c).count_ones() % 2 == 0 {
                            *x
                        } else {
                            -x
                        }
                    })
                    .sum::<f64>()
                    / 128f64.sqrt()
            })
            .collect()
    }
    #[test]
    fn ernie55_indexer_neox_layernorm_hadamard() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let (t, cap) = (3usize, 11usize);
        let pos = [7i32, 1, 9];
        let cs = table(cap);
        let q = fixture(t * 64 * 128, 63, 1.);
        let k = fixture(t * 128, 65, 0.8);
        let w = fixture(128, 67, 1.5);
        let b = fixture(128, 69, 0.3);
        let (qq, kk, ww, bb, p, rot, cache) = (
            gpu.bf(&q),
            gpu.bf(&k),
            gpu.bf(&w),
            gpu.bf(&b),
            gpu.put(&pos),
            gpu.f(&cs),
            gpu.zeros(cap * 128),
        );
        op.indexer_prep(
            s,
            qq.v(),
            kk.v(),
            ww.v(),
            bb.v(),
            p.v(),
            rot.v(),
            cache.v(),
            t as _,
        )
        .unwrap();
        let mut want = Vec::new();
        for (r, v) in q.chunks_exact(128).enumerate() {
            want.extend(indexer_transform(v, &cs[pos[r / 64] as usize * 64..]));
        }
        gpu.check_b("index_q", &qq, &want, 1e-6, 0.004);
        let mut stored = vec![0.; cap * 128];
        for (t, v) in k.chunks_exact(128).enumerate() {
            let mean = v.iter().sum::<f64>() / 128.;
            let std = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 128. + 1e-6).sqrt();
            let normalized = (0..128)
                .map(|d| bf((v[d] - mean) / std * w[d] + b[d]))
                .collect::<Vec<_>>();
            let pos = pos[t] as usize;
            stored[pos * 128..][..128]
                .copy_from_slice(&indexer_transform(&normalized, &cs[pos * 64..]));
        }
        gpu.check_b("index_k", &cache, &stored, 1e-6, 0.004);
    }

    #[test]
    fn ernie55_flashindexer_history_topk_and_window() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let (t, cap, d) = (3usize, 2195usize, 4096usize);
        let mut x = vec![0.; t * d];
        for i in 0..t {
            x[i * d + 7] = 1.;
            x[(i + 1) * d - 1] = i as f64 + 1.;
        }
        let w = (0..64 * d)
            .map(|i| ((i / d * 31 + i % d * 3) % 17) as f64 - 8.)
            .collect::<Vec<_>>();
        let bias = (0..64).map(|i| (i % 19) as f64 - 7.).collect::<Vec<_>>();
        let weights = (0..t * 64)
            .map(|i| ((i * 31) % 11) as f64 - 4.)
            .collect::<Vec<_>>();
        let (xx, gw, gb, rw) = (gpu.bf(&x), gpu.bf(&w), gpu.f(&bias), gpu.f(&weights));
        let (heads, sel) = (gpu.zeros(t * 8), gpu.zeros(t * 8));
        op.flashindexer_select(
            s,
            xx.v(),
            gw.v(),
            gb.v(),
            rw.v(),
            heads.v(),
            sel.v(),
            t as _,
            d as _,
        )
        .unwrap();
        let mut head_ids = Vec::new();
        let mut chosen_weights = Vec::new();
        for token in 0..t {
            let gates = (0..64)
                .map(|h| dot(&x[token * d..][..d], &w[h * d..][..d]))
                .collect::<Vec<_>>();
            let mut order = (0..64).collect::<Vec<_>>();
            order.sort_by(|&a, &b| {
                (gates[b] + bias[b])
                    .total_cmp(&(gates[a] + bias[a]))
                    .then(a.cmp(&b))
            });
            for &h in &order[..8] {
                head_ids.push(h as i32);
                chosen_weights.push(gates[h] * weights[token * 64 + h]);
            }
        }
        assert_eq!(gpu.get(&heads), head_ids);
        gpu.check_f("flash_weights", &sel, &chosen_weights, 0., 0.);
        let mut q = vec![0.; t * 64 * 128];
        for row in 0..t * 64 {
            q[row * 128 + row % 64] = ((row * 7) % 9) as f64 - 4.;
            q[row * 128 + 64 + row % 64] = ((row * 3) % 13) as f64 - 6.;
        }
        let cache = (0..cap * 128)
            .map(|i| {
                let (r, c) = (i / 128, i % 128);
                ((r * 37 + c * 13 + r / 17 * c) % 31) as f64 - 15.
            })
            .collect::<Vec<_>>();
        let positions = [9i32, 2175, 2194];
        let (qq, kk, p) = (gpu.bf(&q), gpu.bf(&cache), gpu.put(&positions));
        for (gate, topk) in [(true, 7usize), (true, 2048), (false, 2048)] {
            let window = 128usize;
            let width = topk + window;
            let (scores, idx, len) = (gpu.zeros(t * cap), gpu.zeros(t * width), gpu.zeros(t));
            op.indexer_score_topk(
                s,
                qq.v(),
                kk.v(),
                if gate { sel.v() } else { rw.v() },
                gate.then(|| heads.v()),
                p.v(),
                scores.v(),
                idx.v(),
                len.v(),
                t as _,
                topk as _,
                window as _,
            )
            .unwrap();
            let mut oracle_scores = vec![0.; t * cap];
            let mut want = vec![-1; t * width];
            let mut lengths = vec![];
            for (token, &pos) in positions.iter().enumerate() {
                let end = pos as usize + 1;
                let hist = end.saturating_sub(window);
                let mut order = (0..hist).collect::<Vec<_>>();
                if hist > topk {
                    for (j, score) in oracle_scores[token * cap..][..hist].iter_mut().enumerate() {
                        let key = &cache[j * 128..][..128];
                        for i in 0..if gate { 8 } else { 64 } {
                            let h = if gate {
                                head_ids[token * 8 + i] as usize
                            } else {
                                i
                            };
                            let weight = if gate {
                                chosen_weights[token * 8 + i]
                            } else {
                                weights[token * 64 + i]
                            };
                            *score +=
                                weight * dot(key, &q[(token * 64 + h) * 128..][..128]).max(0.);
                        }
                        *score /= 128f64.sqrt() * 8.;
                    }
                    let scores = &oracle_scores[token * cap..];
                    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                    order.truncate(topk);
                }
                order.extend(hist..end);
                lengths.push(order.len() as i32);
                for (i, id) in order.into_iter().enumerate() {
                    want[token * width + i] = id as i32;
                }
            }
            gpu.check_f("index_scores", &scores, &oracle_scores, 1e-5, 1e-7);
            assert_eq!(gpu.get(&len), lengths);
            assert_eq!(gpu.get(&idx), want);
        }
    }

    #[test]
    fn ernie55_split_prefix_cache_matches_contiguous() {
        let gpu = Gpu::new();
        let (op, s) = (&gpu.op, &gpu.s);
        let (rows, prefix, capacity) = (3, 23, 42);
        let positions = gpu.put(&[31, 35, 40]);
        let rope = gpu.f(&table(capacity));
        let q = gpu.bf(&fixture(rows * 64 * 512, 19, 0.3));
        let q_pe = fixture(rows * 64 * 64, 27, 0.4);
        let q_pe_linear = gpu.bf(&q_pe);
        let q_pe_split = gpu.bf(&q_pe);
        let k_pe = gpu.bf(&fixture(rows * 64, 29, 0.5));
        let kv = gpu.bf(&fixture(rows * 512, 37, 0.7));
        let k = gpu.bf(&fixture(rows * 128, 43, 0.5));
        let q_index = fixture(rows * 64 * 128, 53, 0.6);
        let q_index_linear = gpu.bf(&q_index);
        let q_index_split = gpu.bf(&q_index);
        let index_norm = gpu.bf(&fixture(128, 57, 0.2));
        let index_bias = gpu.bf(&fixture(128, 61, 0.2));
        let index_weights = gpu.f(&fixture(rows * 64, 67, 0.3));
        let sink = gpu.f(&fixture(64, 71, 0.3));

        let mla = fixture(capacity * 576, 73, 0.65);
        let mla_linear = gpu.bf(&mla);
        let mla_prefix = gpu.bf(&mla[..prefix * 576]);
        let mla_suffix = gpu.bf(&mla[prefix * 576..]);
        let index = fixture(capacity * 128, 79, 0.45);
        let index_linear = gpu.bf(&index);
        let index_prefix = gpu.bf(&index[..prefix * 128]);
        let index_suffix = gpu.bf(&index[prefix * 128..]);
        let (topk, window) = (16, 7);
        let width = topk + window;

        let run = |mla: KvCache, index: KvCache, q_pe: Bf16, q_index: Bf16| {
            op.dsa_rope_store(
                s,
                q_pe,
                k_pe.v(),
                kv.v(),
                positions.v(),
                rope.v(),
                mla,
                rows as u32,
                64,
            )
            .unwrap();
            op.indexer_prep(
                s,
                q_index,
                k.v(),
                index_norm.v(),
                index_bias.v(),
                positions.v(),
                rope.v(),
                index,
                rows as u32,
            )
            .unwrap();
            let scores = gpu.zeros(rows * capacity);
            let ids = gpu.zeros(rows * width);
            let lens = gpu.zeros(rows);
            op.indexer_score_topk(
                s,
                q_index,
                index,
                index_weights.v(),
                None,
                positions.v(),
                scores.v(),
                ids.v(),
                lens.v(),
                rows as u32,
                topk as u32,
                window as u32,
            )
            .unwrap();
            let selected = gpu.zeros(rows * 64 * 512);
            let dense = gpu.zeros(rows * 64 * 512);
            for (out, selection) in [
                (&selected, Some((ids.v(), lens.v(), width as u32))),
                (&dense, None),
            ] {
                op.mla_attend_sink(
                    s,
                    q.v(),
                    q_pe,
                    mla,
                    sink.v(),
                    positions.v(),
                    selection,
                    out.v(),
                    rows as u32,
                    64,
                )
                .unwrap();
            }
            (
                gpu.get(&scores)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                gpu.get(&ids),
                gpu.get(&lens),
                gpu.get(&selected),
                gpu.get(&dense),
            )
        };

        let reference = run(
            mla_linear.v().into(),
            index_linear.v().into(),
            q_pe_linear.v(),
            q_index_linear.v(),
        );
        assert!(reference.1.iter().any(|&id| id < prefix as i32));
        assert!(reference.1.iter().any(|&id| id >= prefix as i32));
        let split = run(
            KvCache::split(mla_prefix.v(), mla_suffix.v()),
            KvCache::split(index_prefix.v(), index_suffix.v()),
            q_pe_split.v(),
            q_index_split.v(),
        );
        assert_eq!(split, reference);
        assert_eq!(
            gpu.get(&mla_linear),
            [gpu.get(&mla_prefix), gpu.get(&mla_suffix)].concat()
        );
        assert_eq!(
            gpu.get(&index_linear),
            [gpu.get(&index_prefix), gpu.get(&index_suffix)].concat()
        );
        assert_eq!(
            gpu.get(&mla_prefix),
            mla[..prefix * 576]
                .iter()
                .copied()
                .map(bits)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            gpu.get(&index_prefix),
            index[..prefix * 128]
                .iter()
                .copied()
                .map(bits)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn ernie55_split_router_selection_and_per_expert_scale() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let (t, e, k) = (9usize, 512usize, 10usize);
        let mut logits = fixture(t * 2 * e, 71, 3.);
        logits[..2 * e].fill(0.);
        let mut bias = fixture(e, 73, 0.7);
        bias[..17].fill(1.);
        let scale = fixture(e, 75, 1.5);
        let (l, b, sc, ids, weights) = (
            gpu.f(&logits),
            gpu.f(&bias),
            gpu.f(&scale),
            gpu.zeros(t * k),
            gpu.zeros(t * k),
        );
        let ranks = gpu.zeros(t * k);
        op.split_router_with_ranks(
            s,
            l.v(),
            b.v(),
            sc.v(),
            ids.v(),
            weights.v(),
            Some(ranks.v()),
            t as _,
            e as _,
            k as _,
        )
        .unwrap();
        let mut want = vec![];
        let mut probs = vec![];
        let mut want_ranks = vec![];
        for row in logits.chunks_exact(2 * e) {
            let scores = (0..e)
                .map(|j| sigmoid(row[j]) + sigmoid(row[j + e]))
                .collect::<Vec<_>>();
            let mut order = (0..e).collect::<Vec<_>>();
            let key = |i: usize| scores[i] + bias[i];
            order.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
            order.truncate(k);
            let ranked = order.clone();
            let cutoff = key(order[k - 1]);
            order.sort_by_key(|&i| (key(i) == cutoff, i));
            let sum = order.iter().map(|&i| scores[i]).sum::<f64>();
            for i in order {
                want.push(i as i32);
                want_ranks.push(ranked.iter().position(|&id| id == i).unwrap() as i32);
                probs.push(scores[i] / sum * scale[i]);
            }
        }
        assert_eq!(gpu.get(&ids), want);
        assert_eq!(gpu.get(&ranks), want_ranks);
        gpu.check_f("router_weights", &weights, &probs, 1e-7, 1e-7);
    }

    #[test]
    fn ernie55_existing_glm_projections_with_model_dimensions() {
        let gpu = Gpu::new();
        let glm = crate::glm_ops::GlmOpsKernels::load(&gpu.ctx).unwrap();
        // wk is transposed on load to [heads, latent, nope]. wv is [heads, value, latent].
        for (absorb, cols, rows) in [(true, 192usize, 512usize), (false, 512, 256)] {
            let x = fixture(64 * cols, 91, 1.);
            let mut weights = vec![0u16; 64 * rows * cols];
            let mut expected = Vec::new();
            for (i, v) in weights.chunks_exact_mut(cols).enumerate() {
                let a = (i * 37 + 11) % cols;
                let b = (a + cols / 2) % cols;
                v[a] = bits(0.75);
                v[b] = bits(-1.125);
                let head = &x[(i / rows) * cols..][..cols];
                expected.push(head[a] * 0.75 - head[b] * 1.125);
            }
            let (q, w, out) = (gpu.bf(&x), gpu.put(&weights), gpu.zeros(64 * rows));
            if absorb {
                glm.mla_absorb_q(&gpu.s, q.0.ptr(), w.0.ptr(), out.0.ptr(), 1, 64, cols, rows)
                    .unwrap();
            } else {
                glm.mla_expand_v(&gpu.s, q.0.ptr(), w.0.ptr(), out.0.ptr(), 1, 64, rows, cols)
                    .unwrap();
            }
            gpu.check_b(
                if absorb { "glm_absorb" } else { "glm_expand" },
                &out,
                &expected,
                0.,
                0.004,
            );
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
    fn ernie55_linear_fp8_block128_decode_and_strided() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        const UNTOUCHED: u16 = 0x7fc1;
        // (label, n, k, x offset, x stride, out offset, out stride)
        let cases = [
            (
                "fp8_kv_a", 576usize, 4096usize, 0usize, 4096usize, 0usize, 576usize,
            ),
            (
                "fp8_grouped",
                1024,
                4096,
                7 * 4096,
                8 * 4096,
                7 * 1024,
                8 * 1024,
            ),
            ("fp8_feature", 260, 3 * 4096, 0, 3 * 4096, 0, 4096),
            ("fp8_q_up", 2048, 1024, 0, 1024, 0, 2048),
            ("fp8_k_tail", 133, 1000, 0, 1003, 0, 140),
            ("fp8_unaligned_x", 133, 1024, 1, 1024, 3, 140),
        ];
        for (seed, (label, n, k, x0, xs, y0, ys)) in cases.into_iter().enumerate() {
            let blocks = k.div_ceil(128);
            // Every byte encoding appears, including both NaNs.
            let w: Vec<u8> = (0..n * k).map(|i| (i * 167 + i / k * 31) as u8).collect();
            let scales: Vec<f32> = (0..n.div_ceil(128) * blocks)
                .map(|i| 0.001 + 0.0007 * (i as f32 * 1.37).sin())
                .collect();
            let x = fixture(x0 + 8 * xs, 211 + seed, 1.);
            let want: Vec<Vec<f64>> = (0..8)
                .map(|r| {
                    let row = &x[x0 + r * xs..][..k];
                    (0..n)
                        .map(|i| {
                            row.iter()
                                .zip(&w[i * k..][..k])
                                .enumerate()
                                .map(|(j, (x, &w))| {
                                    x * fp8_value(w) * f64::from(scales[i / 128 * blocks + j / 128])
                                })
                                .sum()
                        })
                        .collect()
                })
                .collect();
            let (dx, dw, dscale) = (gpu.bf(&x), gpu.put(&w), gpu.put(&scales));
            let launch = |rows: usize, out: &Device<u16>| {
                op.linear_fp8_block128(
                    s,
                    dx.v().slice(x0, x.len() - x0).unwrap(),
                    dw.v(),
                    dscale.v(),
                    out.v().slice(y0, rows * ys - (ys - n)).unwrap(),
                    rows as _,
                    n as _,
                    k as _,
                    xs as _,
                    ys as _,
                    128,
                    128,
                )
            };
            let mut full = Vec::new();
            for rows in [8, 4, 1] {
                let out = gpu.put(&vec![UNTOUCHED; y0 + 8 * ys]);
                s.begin_capture().unwrap();
                launch(rows, &out).unwrap();
                s.end_capture_instantiate().unwrap().launch(s).unwrap();
                let got = gpu.get(&out);
                let mut gaps = got.clone();
                for (r, want) in want[..rows].iter().enumerate() {
                    let start = y0 + r * ys;
                    let row: Vec<_> = got[start..][..n].iter().map(|&v| decode(v)).collect();
                    compare(&format!("{label}_{rows}x{r}"), &row, want, 1e-5, 0.004);
                    gaps[start..][..n].fill(UNTOUCHED);
                    if rows < 8 {
                        assert_eq!(got[start..][..n], full[start..][..n], "{label} rows={rows}");
                    }
                }
                assert!(gaps.iter().all(|&v| v == UNTOUCHED), "{label} rows={rows}");
                if rows == 8 {
                    full = got;
                }
            }
            assert!(launch(9, &gpu.zeros(y0 + 9 * ys)).is_err());
        }
    }

    #[test]
    #[ignore = "prints FP8, BF16 and Q4 decode projection timings"]
    fn ernie55_linear_fp8_block128_timing() {
        let gpu = Gpu::new();
        let linear = crate::linear::LinearKernels::load(&gpu.ctx).unwrap();
        let s = &gpu.s;
        for (n, k) in [
            (32768usize, 1024usize),
            (8192, 1024),
            (4096, 16384),
            (4096, 8192),
            (4096, 2048),
            (2048, 4096),
            (1024, 4096),
            (512, 4096),
        ] {
            let w = gpu.put(&vec![0x35u8; n * k]);
            let scale = gpu.put(&vec![0.001f32; n.div_ceil(128) * k.div_ceil(128)]);
            let bf = gpu.zeros::<u16>(n * k);
            let x = gpu.put(&vec![0x3c00u16; 64 * k]);
            let y = gpu.zeros::<u16>(64 * n);
            let time = |run: &dyn Fn()| {
                const REPS: u32 = 200;
                run();
                s.synchronize().unwrap();
                let t = std::time::Instant::now();
                (0..REPS).for_each(|_| run());
                s.synchronize().unwrap();
                t.elapsed().as_secs_f64() * 1e6 / f64::from(REPS)
            };
            let (ni, ki) = (n as u32, k as u32);
            let dequant = time(&|| {
                gpu.op
                    .dequant_fp8_block128_to_bf16(s, w.v(), scale.v(), bf.v(), ni, ki, 128, 128)
                    .unwrap()
            });
            let q4 = linear
                .pack_bf16_to_q4(&gpu.ctx, s, bf.0.ptr(), n, k)
                .unwrap();
            let gemm = |rows| {
                time(&|| {
                    linear
                        .linear_bf16(s, x.0.ptr(), k, bf.0.ptr(), y.0.ptr(), n, rows, n, k, false)
                        .unwrap()
                })
            };
            let mut line = format!("[{n:5},{k:5}] dequant {dequant:6.1} us |");
            for rows in [1, 2, 4, 8] {
                let us = time(&|| {
                    gpu.op
                        .linear_fp8_block128(
                            s,
                            x.v(),
                            w.v(),
                            scale.v(),
                            y.v(),
                            rows,
                            ni,
                            ki,
                            ki,
                            ni,
                            128,
                            128,
                        )
                        .unwrap()
                });
                let q4 = time(&|| {
                    linear
                        .linear_q4(s, x.0.ptr(), k, &q4, y.0.ptr(), n, rows as usize, false)
                        .unwrap()
                });
                line += &format!(
                    " r{rows}: fp8 {us:6.1} ({:4.0} GB/s) bf16 {:6.1} q4 {q4:6.1} |",
                    (n * k) as f64 / us / 1e3,
                    gemm(rows as usize),
                );
            }
            eprintln!("{line} r64: bf16 {:6.1}", gemm(64));
        }
    }

    #[test]
    fn ernie55_fp8_tall_vocab_and_nan_encodings() {
        let gpu = Gpu::new();
        let rows = 65539usize;
        let mut x = (0..rows).map(|_| 0x38u8).collect::<Vec<_>>();
        x[65535] = 0x7f;
        x[65536] = 0xff;
        x[65537] = 0x01;
        x[65538] = 0x7e;
        let (w, sc, out) = (
            gpu.put(&x),
            gpu.put(&vec![1f32; rows.div_ceil(128)]),
            gpu.zeros(rows),
        );
        gpu.op
            .dequant_fp8_block128_to_bf16(&gpu.s, w.v(), sc.v(), out.v(), rows as _, 1, 128, 128)
            .unwrap();
        let got = gpu.get(&out);
        assert!(got[..65535].iter().all(|&v| v == bits(1.)));
        assert_eq!(
            got[65535..],
            [bits(0.), bits(0.), bits(1. / 512.), bits(448.)]
        );
    }

    #[test]
    fn ernie55_graph_replay_uses_device_positions() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let (t, cap) = (1u32, 129usize);
        let pos = gpu.put(&[126i32]);
        let (kv, score, ape) = (
            gpu.put(&vec![1f32; 512]),
            gpu.zeros(512),
            gpu.zeros(128 * 512),
        );
        let (pk, ps, norm, cs, cache) = (
            gpu.zeros(128 * 512),
            gpu.zeros(128 * 512),
            gpu.bf(&vec![1.; 512]),
            gpu.f(&table(cap)),
            gpu.zeros(512),
        );
        let k = fixture(512, 101, 1.);
        let input = gpu.bf(&k);
        let swa = gpu.zeros(3 * 512);
        let state = || gpu.get(&cache);
        s.begin_capture().unwrap();
        op.hca_compress_save_and_flush(
            s,
            kv.v(),
            score.v(),
            ape.v(),
            pos.v(),
            pk.v(),
            ps.v(),
            norm.v(),
            cs.v(),
            cache.v(),
            t,
            1e-6,
        )
        .unwrap();
        op.hca_qnorm_rope_kv_insert(s, None, input.v(), pos.v(), cs.v(), swa.v(), 1, 3, 1e-6)
            .unwrap();
        let graph = s.end_capture_instantiate().unwrap();
        let mut ring = vec![0.; 3 * 512];
        for p in [126i32, 127, 128] {
            unsafe {
                s.htod_async(pos.0.ptr(), (&p as *const i32).cast(), 4)
                    .unwrap();
            }
            graph.launch(s).unwrap();
            s.synchronize().unwrap();
            let cache = state();
            if p == 126 {
                assert!(cache.iter().all(|v| *v == 0))
            } else {
                let value = 2f64 / 128.;
                let expected = bits(value / (value * value + 1e-6).sqrt());
                assert!(cache.iter().all(|&v| v == expected));
            }
            let mut row = k.clone();
            rotate_tail(&mut row, &table(cap)[p as usize * 64..], false);
            ring[(p as usize % 3) * 512..][..512].copy_from_slice(&row);
            gpu.check_b("replayed_ring", &swa, &ring, 1e-6, 0.004);
        }
    }

    #[test]
    fn ernie55_decode_alignment_and_shape_contracts() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let (n, k) = (48usize, 96usize);
        let gate = Slab::new(n, k, 1, 5);
        let up = Slab::new(n, k, 1, 7);
        let (g, u) = (gpu.put(&gate.bytes), gpu.put(&up.bytes));
        let (gmat, umat) = (gate.matrix(&g), up.matrix(&u));
        let x = fixture(k + 8, 93, 0.3);
        let xx = gpu.bf(&x);
        let ids = gpu.put(&[0i32]);
        let out = gpu.zeros(n);
        let aligned = xx.v().slice(8, k).unwrap();
        let inters = gpu.put(&[n as i32]);
        op.mxfp4_moe_gate_up_situ(s, aligned, gmat, umat, ids.v(), inters.v(), out.v(), 1)
            .unwrap();
        let reference = gate
            .project(0, &x[8..])
            .into_iter()
            .zip(up.project(0, &x[8..]))
            .map(|(a, b)| situ(a, b))
            .collect::<Vec<_>>();
        gpu.check_b("mx_n48", &out, &reference, 2e-6, 0.004);
        assert!(
            op.mxfp4_moe_gate_up_situ(
                s,
                xx.v().slice(1, k).unwrap(),
                gmat,
                umat,
                ids.v(),
                inters.v(),
                out.v(),
                1
            )
            .is_err()
        );
        // Prefill wrappers also use vectorized uint4 loads and must reject 2-byte misaligned inputs.
        let pf_slots = gpu.put(&[0i32]);
        let pf_offs = gpu.put(&[0i32, 1i32]);
        let pf_active = gpu.put(&[1i32]);
        let pf_toks = gpu.put(&[0i32]);
        let pf_wts = gpu.put(&[1.0f32]);
        let pf_groups = ExpertGroups {
            slots: pf_slots.v(),
            inters: inters.v(),
            offsets: pf_offs.v(),
            active: pf_active.v(),
            groups: 1,
            routes: 1,
        };
        assert!(
            op.mxfp4_moe_pf_gate_up_situ(
                s,
                xx.v().slice(1, k).unwrap(),
                gmat,
                umat,
                pf_groups,
                pf_toks.v(),
                out.v(),
                1
            )
            .is_err()
        );
        op.mxfp4_moe_pf_gate_up_situ(
            s,
            aligned,
            gmat,
            umat,
            pf_groups,
            pf_toks.v(),
            out.v(),
            1,
        )
        .unwrap();
        gpu.check_b("mx_pf_n48", &out, &reference, 2e-6, 0.004);
        let down = Slab::new(n, k, 1, 9);
        let d_down = gpu.put(&down.bytes);
        let dmat = down.matrix(&d_down);
        let down_inters = gpu.put(&[k as i32]);
        let pf_groups = ExpertGroups {
            inters: down_inters.v(),
            ..pf_groups
        };
        let pf_out = gpu.zeros(n);
        assert!(
            op.mxfp4_moe_pf_down(
                s,
                xx.v().slice(1, k).unwrap(),
                dmat,
                pf_groups,
                pf_wts.v(),
                pf_out.v()
            )
            .is_err()
        );
        op.mxfp4_moe_pf_down(s, aligned, dmat, pf_groups, pf_wts.v(), pf_out.v())
            .unwrap();
        assert!(
            op.situ_mul_bf16(s, xx.v(), xx.v(), xx.v(), k as _, 4., 25.)
                .is_err()
        );
        assert!(
            op.situ_mul_bf16(s, xx.v(), xx.v(), out.v(), k as _, 4., 25.)
                .is_err()
        );
        assert!(ExpertMatrix::new(g.v(), n as _, k as _, n * k / 2).is_err());
    }

    #[test]
    fn ernie55_split_router_masks_pruned_bias_and_reap_route_stats_matches_cpu() {
        let gpu = Gpu::new();
        let (s, op) = (&gpu.s, &gpu.op);
        let (t, e, topk) = (2usize, 16usize, 4usize);
        let mut logits = vec![0.0f32; t * 2 * e];
        for i in 0..logits.len() {
            logits[i] = ((i * 19 + 5) % 31) as f32 * 0.2 - 3.0;
        }
        // Make pruned experts 0, 3, 7 have giant logits so an unmasked router would pick them!
        for r in 0..t {
            for &pe in &[0usize, 3, 7] {
                logits[r * 2 * e + pe] = 50.0;
                logits[r * 2 * e + e + pe] = 50.0;
            }
        }
        let mut bias = vec![0.1f32; e];
        for &pe in &[0usize, 3, 7] {
            bias[pe] = f32::NEG_INFINITY;
        }
        let scale: Vec<f32> = (0..e).map(|i| 1.0 + (i as f32) * 0.05).collect();
        let d_log = gpu.put(&logits);
        let d_bias = gpu.put(&bias);
        let d_scale = gpu.put(&scale);
        let d_ids = gpu.put(&vec![0i32; t * topk]);
        let d_wts = gpu.put(&vec![0.0f32; t * topk]);
        op.split_router(s, d_log.v(), d_bias.v(), d_scale.v(), d_ids.v(), d_wts.v(), t as u32, e as u32, topk as u32)
            .unwrap();
        let got_ids = gpu.get(&d_ids);
        let got_wts = gpu.get(&d_wts);
        for &id in &got_ids {
            assert!(!matches!(id, 0 | 3 | 7), "pruned expert {id} selected");
        }
        // Verify exact match against physically sliced live experts.
        let live: Vec<usize> = (0..e).filter(|i| !matches!(i, 0 | 3 | 7)).collect();
        let mut sl_log = Vec::new();
        for r in 0..t {
            for &i in &live { sl_log.push(logits[r * 2 * e + i]); }
            for &i in &live { sl_log.push(logits[r * 2 * e + e + i]); }
        }
        let sl_bias: Vec<f32> = live.iter().map(|&i| bias[i]).collect();
        let sl_scale: Vec<f32> = live.iter().map(|&i| scale[i]).collect();
        let d_sl_log = gpu.put(&sl_log);
        let d_sl_bias = gpu.put(&sl_bias);
        let d_sl_scale = gpu.put(&sl_scale);
        let d_sl_ids = gpu.put(&vec![0i32; t * topk]);
        let d_sl_wts = gpu.put(&vec![0.0f32; t * topk]);
        op.split_router(s, d_sl_log.v(), d_sl_bias.v(), d_sl_scale.v(), d_sl_ids.v(), d_sl_wts.v(), t as u32, live.len() as u32, topk as u32)
            .unwrap();
        let sl_ids = gpu.get(&d_sl_ids);
        let sl_wts = gpu.get(&d_sl_wts);
        for i in 0..t * topk {
            assert_eq!(got_ids[i] as usize, live[sl_ids[i] as usize]);
            assert_eq!(got_wts[i].to_bits(), sl_wts[i].to_bits());
        }

        // S1: mxfp4_moe_pf_down_reap collects exact FP32 unweighted L2 & max BEFORE weighting/BF16 cast.
        // Identical expert input + weights under gates [1.0, 0.1, 0.3, 0.0] must yield BIT-IDENTICAL stats,
        // and an all-negative expert output must preserve its negative maximum.
        let (rows_n, cols_k) = (64usize, 64usize);
        let packed_bytes = rows_n * cols_k / 2 + rows_n * (cols_k / 32);
        let stride = packed_bytes.next_multiple_of(4096);
        let mut slab = vec![0u8; 2 * stride];
        let mut rng = 0x1234_5678_9abc_def0u64;
        for b in &mut slab[..rows_n * cols_k / 2] {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (rng >> 32) as u8;
        }
        for s_b in &mut slab[rows_n * cols_k / 2..packed_bytes] {
            *s_b = 127; // scale = 1.0
        }
        for b in &mut slab[stride..stride + rows_n * cols_k / 2] {
            *b = 0x99; // two -0.5 nibbles
        }
        for s_b in &mut slab[stride + rows_n * cols_k / 2..stride + packed_bytes] {
            *s_b = 127;
        }
        let d_slab = gpu.put(&slab);
        let down_mat = ExpertMatrix::new(d_slab.v(), rows_n as u32, cols_k as u32, stride).unwrap();

        let routes = 5usize;
        let x_pos: Vec<f64> = (0..cols_k).map(|i| 0.25 + ((i % 7) as f64) * 0.1).collect();
        let mut mid_vals = Vec::with_capacity(routes * cols_k);
        for _ in 0..routes {
            mid_vals.extend_from_slice(&x_pos);
        }
        let d_mid = gpu.bf(&mid_vals);
        let gate_wts = [1.0f32, 0.1, 0.3, 0.0, 0.0];
        let d_rw = gpu.put(&gate_wts);
        let d_slots = gpu.put(&[0i32, 1i32]);
        let d_offs = gpu.put(&[0i32, 4i32, 5i32]);
        let d_act = gpu.put(&[2i32]);
        let inters = gpu.put(&[cols_k as i32; 2]);
        let gr = ExpertGroups {
            slots: d_slots.v(),
            inters: inters.v(),
            offsets: d_offs.v(),
            active: d_act.v(),
            groups: 2,
            routes: routes as u32,
        };
        let d_out_plain = gpu.zeros::<u16>(routes * rows_n);
        let d_out_reap = gpu.zeros::<u16>(routes * rows_n);
        let d_sq = gpu.put(&vec![0.0f32; routes]);
        let d_ord = gpu.put(&vec![0i32; routes]);
        op.mxfp4_moe_pf_down(s, d_mid.v(), down_mat, gr, d_rw.v(), d_out_plain.v())
            .unwrap();
        op.mxfp4_moe_pf_down_reap(
            s,
            d_mid.v(),
            down_mat,
            gr,
            d_rw.v(),
            d_out_reap.v(),
            d_sq.v(),
            d_ord.v(),
        )
        .unwrap();
        assert_eq!(
            gpu.get(&d_out_plain),
            gpu.get(&d_out_reap),
            "REAP down epilogue must produce bit-identical BF16 outputs"
        );
        let sq = gpu.get(&d_sq);
        let ord = gpu.get(&d_ord);
        let l2: Vec<f32> = sq.iter().map(|&v| v.max(0.0).sqrt()).collect();
        let mx: Vec<f32> = ord
            .iter()
            .map(|&v| Ernie55Ops::decode_ordered_f32(v as u32))
            .collect();
        assert!(l2[0] > 1.0, "expected non-trivial L2, got {}", l2[0]);
        for r in 1..4 {
            assert_eq!(l2[r].to_bits(), l2[0].to_bits(), "gate-dependent L2 drift at route {r}");
            assert_eq!(mx[r].to_bits(), mx[0].to_bits(), "gate-dependent max drift at route {r}");
        }
        assert!(l2[4] > 1.0, "zero-gate route must keep unweighted L2, got {}", l2[4]);
        assert!(mx[4] < -1.0, "all-negative route must preserve negative max, got {}", mx[4]);
    }
}
