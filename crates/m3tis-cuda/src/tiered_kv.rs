//! Shared clean-room Apache-2.0 tiered KV cache with native BF16 or FP16 hot rows and pinned sinks.
//!
//! Designed for global-attention layers across all M3TiS engines (`Inkling-2-Mini`, `Inkling-2-DSpark`,
//! `Qwen3.5-MoE`, `Qwen3.8-27B`, `Qwen4`, `LFM2.5-24B-A2B`) with `head_dim in {64, 128, 256}`.
//!
//! Layout invariants:
//! - While `cold_end == 0` (`cur_pos < n_sink + hot_window + flush_block`):
//!   all tokens `0 .. cur_pos` live contiguously in `hot_k`/`hot_v` in the model's native dtype.
//! - Once `cold_end > 0`:
//!   - Sinks: `0 .. n_sink` pinned at native precision (`sink_k`, `sink_v`).
//!   - Cold: `n_sink .. cold_end` compressed as `WhtQ4` (Randomized Hadamard + per-group-32 affine Q4,
//!     `5.0 bits/elem` = `3.20x` compression) or symmetric per-head-token `Int8` (`~1.94x` compression).
//!   - Hot: `hot_start (= cold_end) .. cur_pos` in the circular native-precision ring (`hot_k`, `hot_v`).
//!   - `hot_cap = n_sink + hot_window + flush_block + max_chunk_rows` guarantees no wrap-around overwrite.

use std::ffi::c_void;
use std::sync::Arc;

use crate::{
    CuDevicePtr, CudaContext, CudaError, CudaFunction, CudaModule, DeviceBuf, PinnedHostBuf,
    Result, Stream,
};

static TIERED_KV_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tiered_kv.cubin"));

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ColdKvFormat {
    /// Uniform storage in the model's hot dtype across the full context window.
    Bf16,
    /// Per-head-token symmetric INT8 + FP32 scale (~1.94x compression).
    Int8,
    /// Randomized Walsh-Hadamard Transform + per-group-32 affine Q4 (5.0 bpw, 3.20x compression).
    WhtQ4,
    /// StrataFlux-KV nested 2-bit VRAM + 4-bit zero-copy pinned-RAM (`gs = 64`, 2.50 bpw VRAM =
    /// 2.00x less VRAM than `WhtQ4`, 6.40x less than BF16; 6-bit total on top `1/128` 2-token groups).
    KVarN2Nested,
    /// Split GPU+CPU DDR5 Cold-KV Attention (Qwen4 sparse attention only): 0 MiB cold VRAM;
    /// cold FP16 blocks live in `MADV_HUGEPAGE` host DDR5 and are evaluated concurrently by an
    /// AVX2+F16C+FMA SpinPool via mapped-pinned doorbells inside captured CUDA Driver Graphs.
    CpuDdr5,
}

impl ColdKvFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::WhtQ4 => "q4",
            Self::KVarN2Nested => "kvarn2",
            Self::CpuDdr5 => "ddr5",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "fp16" | "off" | "none" => Some(Self::Bf16),
            "int8" | "q8" | "i8" => Some(Self::Int8),
            "q4" | "wht-q4" | "wht_q4" | "int4" => Some(Self::WhtQ4),
            "kvarn2" | "strataflux" | "q2" | "n2" => Some(Self::KVarN2Nested),
            "ddr5" | "cpu-ddr5" | "cpu_ddr5" => Some(Self::CpuDdr5),
            _ => None,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum KvHotDtype {
    #[default]
    Bf16,
    Fp16,
}

/// RoPE geometry for AKV in-place key repositioning (`K <- R(q - p) K`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AkvRopeParams {
    /// First rotary channel index inside `[0, head_dim)`.
    pub rotary_start: usize,
    /// Number of rotary channels (`0` disables RoPE repositioning -> pure lossless KV compaction).
    pub rotary_dim: usize,
    /// RoPE base frequency `theta` (e.g. `10_000.0`, `1_000_000.0`, `10_000_000.0`).
    pub rope_theta: f64,
    /// Position scale multiplier (`1.0 / linear_factor`; `1.0` for standard unscaled RoPE).
    pub rope_scale: f32,
    /// `false` for half-split (`rotate_half`), `true` for interleaved `(2i, 2i+1)` pairs.
    pub interleaved: bool,
}

impl AkvRopeParams {
    /// Disable RoPE rotation (exact bitwise KV compaction for NoPE / non-repositioned drop).
    pub const fn none() -> Self {
        Self {
            rotary_start: 0,
            rotary_dim: 0,
            rope_theta: 10_000.0,
            rope_scale: 1.0,
            interleaved: false,
        }
    }

    /// Standard half-split (`rotate_half`) RoPE across `[0, rotary_dim)`.
    pub const fn standard(rotary_dim: usize, rope_theta: f64) -> Self {
        Self {
            rotary_start: 0,
            rotary_dim,
            rope_theta,
            rope_scale: 1.0,
            interleaved: false,
        }
    }

    pub fn validate(&self, head_dim: usize) -> Result<()> {
        if self.rotary_dim == 0 {
            return Ok(());
        }
        if self.rotary_dim % 2 != 0
            || self.rotary_start.checked_add(self.rotary_dim).is_none_or(|end| end > head_dim)
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.rope_scale.is_finite()
            || self.rope_scale <= 0.0
        {
            return Err(CudaError {
                op: "AkvRopeParams::validate",
                code: 1,
                msg: format!(
                    "invalid AKV RoPE params (start={}, dim={}, head_dim={head_dim}, theta={}, scale={})",
                    self.rotary_start, self.rotary_dim, self.rope_theta, self.rope_scale
                ),
            });
        }
        Ok(())
    }
}

/// By-value kernel argument for Qwen4 sparse attention. Matches m3tis_tkv::F16View.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TieredKvF16View {
    pub hot_k: CuDevicePtr,
    pub hot_v: CuDevicePtr,
    pub sink_k: CuDevicePtr,
    pub sink_v: CuDevicePtr,
    pub cold_k_q: CuDevicePtr,
    pub cold_k_s: CuDevicePtr,
    pub cold_v_q: CuDevicePtr,
    pub cold_v_s: CuDevicePtr,
    pub cold_k_ref: CuDevicePtr,
    pub cold_v_ref: CuDevicePtr,
    pub hot_cap: i32,
    pub n_sink: i32,
    pub cold_end: i32,
    pub cold_fmt: ColdKvFormat,
}

const _: () = assert!(std::mem::size_of::<TieredKvF16View>() == 96);

/// By-value kernel argument for Split GPU+CPU DDR5 cold-KV attention (GPU attends sinks + hot ring only).
/// Matches `m3tis_tkv::Ddr5HotSinkView`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Ddr5HotSinkKvF16View {
    pub hot_k: CuDevicePtr,
    pub hot_v: CuDevicePtr,
    pub sink_k: CuDevicePtr,
    pub sink_v: CuDevicePtr,
    pub hot_cap: i32,
    pub n_sink: i32,
    pub cold_end: i32,
    pub _pad: i32,
}

const _: () = assert!(std::mem::size_of::<Ddr5HotSinkKvF16View>() == 48);

impl TieredKvF16View {
    pub(crate) fn kernel<'a>(&self, funcs: &'a [CudaFunction; 3]) -> &'a CudaFunction {
        match self.cold_fmt {
            ColdKvFormat::WhtQ4 => &funcs[0],
            ColdKvFormat::Int8 => &funcs[1],
            ColdKvFormat::KVarN2Nested => &funcs[2],
            ColdKvFormat::Bf16 | ColdKvFormat::CpuDdr5 => unreachable!("uniform or DDR5 cache has no tiered VRAM view"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TieredKvConfig {
    pub hot_dtype: KvHotDtype,
    pub cold_fmt: ColdKvFormat,
    /// Pinned lossless sink tokens at the start of the sequence (default: 64).
    pub n_sink: usize,
    /// Active lossless hot sliding window tail (default: 2048).
    pub hot_window: usize,
    /// Eviction block granularity (default: 128).
    pub flush_block: usize,
}

impl Default for TieredKvConfig {
    fn default() -> Self {
        Self {
            hot_dtype: KvHotDtype::Bf16,
            cold_fmt: ColdKvFormat::Bf16,
            n_sink: 64,
            hot_window: 2048,
            flush_block: 128,
        }
    }
}

impl TieredKvConfig {
    pub fn with_fp16(mut self) -> Self {
        self.hot_dtype = KvHotDtype::Fp16;
        self
    }

    pub fn fp16() -> Self {
        Self::default().with_fp16()
    }

    pub fn bf16() -> Self {
        Self::default()
    }

    pub fn tiered(cold_fmt: ColdKvFormat, n_sink: usize, hot_window: usize) -> Self {
        Self {
            hot_dtype: KvHotDtype::Bf16,
            cold_fmt,
            n_sink,
            hot_window: hot_window.max(256),
            flush_block: 128,
        }
    }

    /// Enforce a minimum hot window (e.g. `rel_extent = 1024` for Inkling-2-Mini so cold/sink tokens
    /// never fall inside the learned relative-bias horizon).
    pub fn with_min_hot_window(mut self, min_win: usize) -> Self {
        if self.cold_fmt != ColdKvFormat::Bf16 && self.hot_window < min_win {
            self.hot_window = min_win;
        }
        self
    }

    /// Returns whether this config actually activates a cold tier for the given `max_ctx`.
    pub fn is_active_for(&self, max_ctx: usize) -> bool {
        self.cold_fmt != ColdKvFormat::Bf16
            && max_ctx > self.n_sink + self.hot_window + self.flush_block
    }

    /// Exact cold VRAM bytes per `(token, kv_head)` for K + V combined.
    pub fn cold_bytes_per_kv_head(fmt: ColdKvFormat, head_dim: usize) -> usize {
        match fmt {
            ColdKvFormat::Bf16 => 2 * head_dim * 2,
            // K + V: `D` int8 + `4` bytes f32 scale each
            ColdKvFormat::Int8 => 2 * (head_dim + 4),
            // K + V: `D/2` nibbles + `(D/32) * 4` half2 scales each (5.0 bpw VRAM)
            ColdKvFormat::WhtQ4 => 2 * (head_dim / 2 + (head_dim / 32) * 4),
            // K + V: `D/4` 2-bit codes + `(D/64) * 4` half2 scales each (2.50 bpw VRAM; +4b in pinned RAM)
            ColdKvFormat::KVarN2Nested => 2 * (head_dim / 4 + (head_dim / 64) * 4),
            // Cold FP16 blocks live in host DDR5 RAM (`0` bytes of cold VRAM).
            ColdKvFormat::CpuDdr5 => 0,
        }
    }

    /// Predict exact VRAM allocation bytes for one global layer using this config.
    pub fn estimate_layer_vram_bytes(
        &self,
        max_ctx: usize,
        nh_kv: usize,
        head_dim: usize,
        max_chunk_rows: usize,
    ) -> usize {
        let bf16_tok_bytes = 2 * nh_kv * head_dim * 2;
        if !self.is_active_for(max_ctx) {
            return max_ctx * bf16_tok_bytes;
        }
        let hot_cap = self.n_sink + self.hot_window + self.flush_block + max_chunk_rows;
        let cold_cap = max_ctx.saturating_sub(self.n_sink).max(1);
        let sink_bytes = self.n_sink.max(1) * bf16_tok_bytes;
        let hot_bytes = hot_cap * bf16_tok_bytes;
        let cold_bytes = cold_cap * nh_kv * Self::cold_bytes_per_kv_head(self.cold_fmt, head_dim);
        sink_bytes + hot_bytes + cold_bytes
    }

    /// Marginal bytes per global token for max_ctx auto-sizing.
    pub fn bytes_per_extra_tok(&self, nh_kv: usize, head_dim: usize) -> usize {
        nh_kv * Self::cold_bytes_per_kv_head(self.cold_fmt, head_dim)
    }
}

pub struct TieredKvKernels {
    _module: CudaModule,
    copy_sinks: CudaFunction,
    evict_q4_64: CudaFunction,
    evict_q4_128: CudaFunction,
    evict_q4_256: CudaFunction,
    evict_int8_64: CudaFunction,
    evict_int8_128: CudaFunction,
    evict_int8_256: CudaFunction,
    evict_f16_q4_64: CudaFunction,
    evict_f16_q4_128: CudaFunction,
    evict_f16_q4_256: CudaFunction,
    evict_f16_int8_64: CudaFunction,
    evict_f16_int8_128: CudaFunction,
    evict_f16_int8_256: CudaFunction,
    evict_kvarn2_64: CudaFunction,
    evict_kvarn2_128: CudaFunction,
    evict_kvarn2_256: CudaFunction,
    evict_f16_kvarn2_64: CudaFunction,
    evict_f16_kvarn2_128: CudaFunction,
    evict_f16_kvarn2_256: CudaFunction,
    attend_q4_64: CudaFunction,
    attend_q4_128: CudaFunction,
    attend_q4_256: CudaFunction,
    attend_int8_64: CudaFunction,
    attend_int8_128: CudaFunction,
    attend_int8_256: CudaFunction,
    attend_kvarn2_64: CudaFunction,
    attend_kvarn2_128: CudaFunction,
    attend_kvarn2_256: CudaFunction,
    attend_tc_q4_64: CudaFunction,
    attend_tc_q4_128: CudaFunction,
    attend_tc_q4_256: CudaFunction,
    attend_tc_int8_64: CudaFunction,
    attend_tc_int8_128: CudaFunction,
    attend_tc_int8_256: CudaFunction,
    attend_tc_kvarn2_64: CudaFunction,
    attend_tc_kvarn2_128: CudaFunction,
    attend_tc_kvarn2_256: CudaFunction,
    reduce_splits: CudaFunction,
    kv_compact_repos_bf16: CudaFunction,
    kv_compact_repos_f16: CudaFunction,
}

impl TieredKvKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(TIERED_KV_CUBIN)?;
        Ok(Self {
            copy_sinks: module.function("m3tis_tiered_kv_copy_sinks")?,
            evict_q4_64: module.function("m3tis_tiered_kv_evict_q4_64")?,
            evict_q4_128: module.function("m3tis_tiered_kv_evict_q4_128")?,
            evict_q4_256: module.function("m3tis_tiered_kv_evict_q4_256")?,
            evict_int8_64: module.function("m3tis_tiered_kv_evict_int8_64")?,
            evict_int8_128: module.function("m3tis_tiered_kv_evict_int8_128")?,
            evict_int8_256: module.function("m3tis_tiered_kv_evict_int8_256")?,
            evict_f16_q4_64: module.function("m3tis_tiered_kv_evict_f16_q4_64")?,
            evict_f16_q4_128: module.function("m3tis_tiered_kv_evict_f16_q4_128")?,
            evict_f16_q4_256: module.function("m3tis_tiered_kv_evict_f16_q4_256")?,
            evict_f16_int8_64: module.function("m3tis_tiered_kv_evict_f16_int8_64")?,
            evict_f16_int8_128: module.function("m3tis_tiered_kv_evict_f16_int8_128")?,
            evict_f16_int8_256: module.function("m3tis_tiered_kv_evict_f16_int8_256")?,
            evict_kvarn2_64: module.function("m3tis_tiered_kv_evict_kvarn2_64")?,
            evict_kvarn2_128: module.function("m3tis_tiered_kv_evict_kvarn2_128")?,
            evict_kvarn2_256: module.function("m3tis_tiered_kv_evict_kvarn2_256")?,
            evict_f16_kvarn2_64: module.function("m3tis_tiered_kv_evict_f16_kvarn2_64")?,
            evict_f16_kvarn2_128: module.function("m3tis_tiered_kv_evict_f16_kvarn2_128")?,
            evict_f16_kvarn2_256: module.function("m3tis_tiered_kv_evict_f16_kvarn2_256")?,
            attend_q4_64: module.function("m3tis_tiered_kv_attend_q4_64")?,
            attend_q4_128: module.function("m3tis_tiered_kv_attend_q4_128")?,
            attend_q4_256: module.function("m3tis_tiered_kv_attend_q4_256")?,
            attend_int8_64: module.function("m3tis_tiered_kv_attend_int8_64")?,
            attend_int8_128: module.function("m3tis_tiered_kv_attend_int8_128")?,
            attend_int8_256: module.function("m3tis_tiered_kv_attend_int8_256")?,
            attend_kvarn2_64: module.function("m3tis_tiered_kv_attend_kvarn2_64")?,
            attend_kvarn2_128: module.function("m3tis_tiered_kv_attend_kvarn2_128")?,
            attend_kvarn2_256: module.function("m3tis_tiered_kv_attend_kvarn2_256")?,
            attend_tc_q4_64: module.function("m3tis_tiered_kv_attend_tc_q4_64")?,
            attend_tc_q4_128: module.function("m3tis_tiered_kv_attend_tc_q4_128")?,
            attend_tc_q4_256: module.function("m3tis_tiered_kv_attend_tc_q4_256")?,
            attend_tc_int8_64: module.function("m3tis_tiered_kv_attend_tc_int8_64")?,
            attend_tc_int8_128: module.function("m3tis_tiered_kv_attend_tc_int8_128")?,
            attend_tc_int8_256: module.function("m3tis_tiered_kv_attend_tc_int8_256")?,
            attend_tc_kvarn2_64: module.function("m3tis_tiered_kv_attend_tc_kvarn2_64")?,
            attend_tc_kvarn2_128: module.function("m3tis_tiered_kv_attend_tc_kvarn2_128")?,
            attend_tc_kvarn2_256: module.function("m3tis_tiered_kv_attend_tc_kvarn2_256")?,
            reduce_splits: module.function("m3tis_tiered_kv_reduce_splits")?,
            kv_compact_repos_bf16: module.function("m3tis_kv_compact_repos_bf16")?,
            kv_compact_repos_f16: module.function("m3tis_kv_compact_repos_f16")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_sinks(
        &self,
        stream: &Stream,
        mut hot_k: CuDevicePtr,
        mut hot_v: CuDevicePtr,
        mut sink_k: CuDevicePtr,
        mut sink_v: CuDevicePtr,
        pos0: usize,
        count: usize,
        nh_kv: usize,
        head_dim: usize,
        hot_cap: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut p0_i = pos0 as i32;
        let mut cnt_i = count as i32;
        let mut nkv_i = nh_kv as i32;
        let mut hd_i = head_dim as i32;
        let mut hc_i = hot_cap as i32;
        let mut args: [*mut c_void; 9] = [
            &mut hot_k as *mut _ as *mut c_void,
            &mut hot_v as *mut _ as *mut c_void,
            &mut sink_k as *mut _ as *mut c_void,
            &mut sink_v as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut cnt_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut hc_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.copy_sinks.launch(
                (count as u32, nh_kv as u32, 1),
                (head_dim.min(256) as u32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evict(
        &self,
        stream: &Stream,
        fmt: ColdKvFormat,
        head_dim: usize,
        hot_k: CuDevicePtr,
        hot_v: CuDevicePtr,
        cold_k_q: CuDevicePtr,
        cold_k_s: CuDevicePtr,
        cold_v_q: CuDevicePtr,
        cold_v_s: CuDevicePtr,
        evict_pos0: usize,
        n_evict: usize,
        n_sink: usize,
        nh_kv: usize,
        hot_cap: usize,
    ) -> Result<()> {
        self.evict_typed(
            KvHotDtype::Bf16,
            stream,
            fmt,
            head_dim,
            hot_k,
            hot_v,
            cold_k_q,
            cold_k_s,
            cold_v_q,
            cold_v_s,
            0,
            0,
            evict_pos0,
            n_evict,
            n_sink,
            nh_kv,
            hot_cap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evict_typed(
        &self,
        dtype: KvHotDtype,
        stream: &Stream,
        fmt: ColdKvFormat,
        head_dim: usize,
        mut hot_k: CuDevicePtr,
        mut hot_v: CuDevicePtr,
        mut cold_k_q: CuDevicePtr,
        mut cold_k_s: CuDevicePtr,
        mut cold_v_q: CuDevicePtr,
        mut cold_v_s: CuDevicePtr,
        mut cold_k_ref: CuDevicePtr,
        mut cold_v_ref: CuDevicePtr,
        evict_pos0: usize,
        n_evict: usize,
        n_sink: usize,
        nh_kv: usize,
        hot_cap: usize,
    ) -> Result<()> {
        if n_evict == 0 {
            return Ok(());
        }
        let mut ep_i = evict_pos0 as i32;
        let mut ne_i = n_evict as i32;
        let mut ns_i = n_sink as i32;
        let mut nkv_i = nh_kv as i32;
        let mut hc_i = hot_cap as i32;
        if fmt == ColdKvFormat::KVarN2Nested {
            let func = match (dtype, head_dim) {
                (KvHotDtype::Bf16, 64) => &self.evict_kvarn2_64,
                (KvHotDtype::Bf16, 128) => &self.evict_kvarn2_128,
                (KvHotDtype::Bf16, 256) => &self.evict_kvarn2_256,
                (KvHotDtype::Fp16, 64) => &self.evict_f16_kvarn2_64,
                (KvHotDtype::Fp16, 128) => &self.evict_f16_kvarn2_128,
                (KvHotDtype::Fp16, 256) => &self.evict_f16_kvarn2_256,
                _ => panic!("unsupported tiered KV evict ({fmt:?}, head_dim={head_dim})"),
            };
            let mut args: [*mut c_void; 13] = [
                &mut hot_k as *mut _ as *mut c_void,
                &mut hot_v as *mut _ as *mut c_void,
                &mut cold_k_q as *mut _ as *mut c_void,
                &mut cold_k_s as *mut _ as *mut c_void,
                &mut cold_v_q as *mut _ as *mut c_void,
                &mut cold_v_s as *mut _ as *mut c_void,
                &mut cold_k_ref as *mut _ as *mut c_void,
                &mut cold_v_ref as *mut _ as *mut c_void,
                &mut ep_i as *mut _ as *mut c_void,
                &mut ne_i as *mut _ as *mut c_void,
                &mut ns_i as *mut _ as *mut c_void,
                &mut nkv_i as *mut _ as *mut c_void,
                &mut hc_i as *mut _ as *mut c_void,
            ];
            return unsafe {
                func.launch((n_evict as u32, nh_kv as u32, 1), (32, 1, 1), 0, stream, &mut args)
            };
        }
        let func = match (dtype, fmt, head_dim) {
            (KvHotDtype::Bf16, ColdKvFormat::WhtQ4, 64) => &self.evict_q4_64,
            (KvHotDtype::Bf16, ColdKvFormat::WhtQ4, 128) => &self.evict_q4_128,
            (KvHotDtype::Bf16, ColdKvFormat::WhtQ4, 256) => &self.evict_q4_256,
            (KvHotDtype::Bf16, ColdKvFormat::Int8, 64) => &self.evict_int8_64,
            (KvHotDtype::Bf16, ColdKvFormat::Int8, 128) => &self.evict_int8_128,
            (KvHotDtype::Bf16, ColdKvFormat::Int8, 256) => &self.evict_int8_256,
            (KvHotDtype::Fp16, ColdKvFormat::WhtQ4, 64) => &self.evict_f16_q4_64,
            (KvHotDtype::Fp16, ColdKvFormat::WhtQ4, 128) => &self.evict_f16_q4_128,
            (KvHotDtype::Fp16, ColdKvFormat::WhtQ4, 256) => &self.evict_f16_q4_256,
            (KvHotDtype::Fp16, ColdKvFormat::Int8, 64) => &self.evict_f16_int8_64,
            (KvHotDtype::Fp16, ColdKvFormat::Int8, 128) => &self.evict_f16_int8_128,
            (KvHotDtype::Fp16, ColdKvFormat::Int8, 256) => &self.evict_f16_int8_256,
            _ => panic!("unsupported tiered KV evict ({fmt:?}, head_dim={head_dim})"),
        };
        let mut args: [*mut c_void; 11] = [
            &mut hot_k as *mut _ as *mut c_void,
            &mut hot_v as *mut _ as *mut c_void,
            &mut cold_k_q as *mut _ as *mut c_void,
            &mut cold_k_s as *mut _ as *mut c_void,
            &mut cold_v_q as *mut _ as *mut c_void,
            &mut cold_v_s as *mut _ as *mut c_void,
            &mut ep_i as *mut _ as *mut c_void,
            &mut ne_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut hc_i as *mut _ as *mut c_void,
        ];
        unsafe {
            func.launch((n_evict as u32, nh_kv as u32, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_cold_splitk(
        &self,
        stream: &Stream,
        fmt: ColdKvFormat,
        head_dim: usize,
        q: CuDevicePtr,
        q_row_stride: usize,
        sink_k: CuDevicePtr,
        sink_v: CuDevicePtr,
        cold_k_q: CuDevicePtr,
        cold_k_s: CuDevicePtr,
        cold_v_q: CuDevicePtr,
        cold_v_s: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        n_sink: usize,
        cold_len: usize,
        n_cold_splits: usize,
        total_splits: usize,
        scale: f32,
    ) -> Result<()> {
        self.attend_cold_splitk_ctrl(
            stream, fmt, head_dim, q, q_row_stride, sink_k, sink_v,
            cold_k_q, cold_k_s, cold_v_q, cold_v_s, part_m, part_l, part_o,
            rows, nh_q, nh_kv, n_sink, cold_len, n_cold_splits, total_splits, scale, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_cold_splitk_ctrl(
        &self,
        stream: &Stream,
        fmt: ColdKvFormat,
        head_dim: usize,
        q: CuDevicePtr,
        q_row_stride: usize,
        sink_k: CuDevicePtr,
        sink_v: CuDevicePtr,
        cold_k_q: CuDevicePtr,
        cold_k_s: CuDevicePtr,
        cold_v_q: CuDevicePtr,
        cold_v_s: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        n_sink: usize,
        cold_len: usize,
        n_cold_splits: usize,
        total_splits: usize,
        scale: f32,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        self.attend_cold_splitk_ctrl_with_ref(
            stream,
            fmt,
            head_dim,
            q,
            q_row_stride,
            sink_k,
            sink_v,
            cold_k_q,
            cold_k_s,
            cold_v_q,
            cold_v_s,
            0,
            0,
            part_m,
            part_l,
            part_o,
            rows,
            nh_q,
            nh_kv,
            n_sink,
            cold_len,
            n_cold_splits,
            total_splits,
            scale,
            ctrl_ptr,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_cold_splitk_ctrl_with_ref(
        &self,
        stream: &Stream,
        fmt: ColdKvFormat,
        head_dim: usize,
        q: CuDevicePtr,
        q_row_stride: usize,
        sink_k: CuDevicePtr,
        sink_v: CuDevicePtr,
        cold_k_q: CuDevicePtr,
        cold_k_s: CuDevicePtr,
        cold_v_q: CuDevicePtr,
        cold_v_s: CuDevicePtr,
        cold_k_ref: CuDevicePtr,
        cold_v_ref: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        n_sink: usize,
        cold_len: usize,
        n_cold_splits: usize,
        total_splits: usize,
        scale: f32,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        self.attend_cold_splitk_ctrl_sparse(
            stream, fmt, head_dim, q, q_row_stride, sink_k, sink_v,
            cold_k_q, cold_k_s, cold_v_q, cold_v_s, cold_k_ref, cold_v_ref,
            part_m, part_l, part_o, rows, nh_q, nh_kv, n_sink, cold_len,
            n_cold_splits, total_splits, scale, ctrl_ptr, 0, 0, 0, 0, 0,
        )
    }

    #[inline]
    pub fn should_use_tc_cold(
        fmt: ColdKvFormat,
        rows: usize,
        ctrl_ptr: CuDevicePtr,
        sparse_row_start: usize,
    ) -> bool {
        rows >= 16
            && (fmt != ColdKvFormat::KVarN2Nested || ctrl_ptr == 0)
            && (sparse_row_start == 0 || sparse_row_start % 16 == 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_cold_splitk_ctrl_sparse(
        &self,
        stream: &Stream,
        fmt: ColdKvFormat,
        head_dim: usize,
        mut q: CuDevicePtr,
        q_row_stride: usize,
        mut sink_k: CuDevicePtr,
        mut sink_v: CuDevicePtr,
        mut cold_k_q: CuDevicePtr,
        mut cold_k_s: CuDevicePtr,
        mut cold_v_q: CuDevicePtr,
        mut cold_v_s: CuDevicePtr,
        mut cold_k_ref: CuDevicePtr,
        mut cold_v_ref: CuDevicePtr,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        n_sink: usize,
        cold_len: usize,
        n_cold_splits: usize,
        total_splits: usize,
        mut scale: f32,
        mut ctrl_ptr: CuDevicePtr,
        mut tile_max_out: CuDevicePtr,
        tile_max_stride: usize,
        mut sparse_tiles: CuDevicePtr,
        n_sparse_tiles: usize,
        sparse_row_start: usize,
    ) -> Result<()> {
        if rows == 0 || n_cold_splits == 0 {
            return Ok(());
        }
        // Use 16-row Tensor Core cold attention whenever `rows >= 16` (including CUDA Graph `ctrl_ptr != 0`,
        // tile-max recording during verify, and sparse cold draft attention). For `KVarN2Nested`, TC uses
        // the full 6-bit path reading pinned-RAM refinement bytes over PCIe, so never switch `KVarN2Nested`
        // onto TC inside graphed decode/verify (`ctrl_ptr != 0`).
        let use_tc = Self::should_use_tc_cold(fmt, rows, ctrl_ptr, sparse_row_start);
        if use_tc {
            let mut qs_i = q_row_stride as i32;
            let mut r_i = rows as i32;
            let mut nq_i = nh_q as i32;
            let mut nkv_i = nh_kv as i32;
            let mut ns_i = n_sink as i32;
            let mut cl_i = cold_len as i32;
            let mut nsp_i = n_cold_splits as i32;
            let mut tsp_i = total_splits as i32;
            let mut tms_i = tile_max_stride as i32;
            let mut nst_i = n_sparse_tiles as i32;
            let mut srs_i = sparse_row_start as i32;
            let gx = ((rows + 15) / 16) as u32;
            if fmt == ColdKvFormat::KVarN2Nested {
                let func = match head_dim {
                    64 => &self.attend_tc_kvarn2_64,
                    128 => &self.attend_tc_kvarn2_128,
                    256 => &self.attend_tc_kvarn2_256,
                    _ => panic!("unsupported tiered KV TC attend ({fmt:?}, head_dim={head_dim})"),
                };
                let mut args: [*mut c_void; 27] = [
                    &mut q as *mut _ as *mut c_void,
                    &mut qs_i as *mut _ as *mut c_void,
                    &mut sink_k as *mut _ as *mut c_void,
                    &mut sink_v as *mut _ as *mut c_void,
                    &mut cold_k_q as *mut _ as *mut c_void,
                    &mut cold_k_s as *mut _ as *mut c_void,
                    &mut cold_v_q as *mut _ as *mut c_void,
                    &mut cold_v_s as *mut _ as *mut c_void,
                    &mut cold_k_ref as *mut _ as *mut c_void,
                    &mut cold_v_ref as *mut _ as *mut c_void,
                    &mut part_m as *mut _ as *mut c_void,
                    &mut part_l as *mut _ as *mut c_void,
                    &mut part_o as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut nq_i as *mut _ as *mut c_void,
                    &mut nkv_i as *mut _ as *mut c_void,
                    &mut ns_i as *mut _ as *mut c_void,
                    &mut cl_i as *mut _ as *mut c_void,
                    &mut nsp_i as *mut _ as *mut c_void,
                    &mut tsp_i as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut ctrl_ptr as *mut _ as *mut c_void,
                    &mut tile_max_out as *mut _ as *mut c_void,
                    &mut tms_i as *mut _ as *mut c_void,
                    &mut sparse_tiles as *mut _ as *mut c_void,
                    &mut nst_i as *mut _ as *mut c_void,
                    &mut srs_i as *mut _ as *mut c_void,
                ];
                return unsafe {
                    func.launch((gx, nh_q as u32, n_cold_splits as u32), (128, 1, 1), 0, stream, &mut args)
                };
            }
            let func = match (fmt, head_dim) {
                (ColdKvFormat::WhtQ4, 64) => &self.attend_tc_q4_64,
                (ColdKvFormat::WhtQ4, 128) => &self.attend_tc_q4_128,
                (ColdKvFormat::WhtQ4, 256) => &self.attend_tc_q4_256,
                (ColdKvFormat::Int8, 64) => &self.attend_tc_int8_64,
                (ColdKvFormat::Int8, 128) => &self.attend_tc_int8_128,
                (ColdKvFormat::Int8, 256) => &self.attend_tc_int8_256,
                _ => panic!("unsupported tiered KV TC attend ({fmt:?}, head_dim={head_dim})"),
            };
            let mut args: [*mut c_void; 25] = [
                &mut q as *mut _ as *mut c_void,
                &mut qs_i as *mut _ as *mut c_void,
                &mut sink_k as *mut _ as *mut c_void,
                &mut sink_v as *mut _ as *mut c_void,
                &mut cold_k_q as *mut _ as *mut c_void,
                &mut cold_k_s as *mut _ as *mut c_void,
                &mut cold_v_q as *mut _ as *mut c_void,
                &mut cold_v_s as *mut _ as *mut c_void,
                &mut part_m as *mut _ as *mut c_void,
                &mut part_l as *mut _ as *mut c_void,
                &mut part_o as *mut _ as *mut c_void,
                &mut r_i as *mut _ as *mut c_void,
                &mut nq_i as *mut _ as *mut c_void,
                &mut nkv_i as *mut _ as *mut c_void,
                &mut ns_i as *mut _ as *mut c_void,
                &mut cl_i as *mut _ as *mut c_void,
                &mut nsp_i as *mut _ as *mut c_void,
                &mut tsp_i as *mut _ as *mut c_void,
                &mut scale as *mut _ as *mut c_void,
                &mut ctrl_ptr as *mut _ as *mut c_void,
                &mut tile_max_out as *mut _ as *mut c_void,
                &mut tms_i as *mut _ as *mut c_void,
                &mut sparse_tiles as *mut _ as *mut c_void,
                &mut nst_i as *mut _ as *mut c_void,
                &mut srs_i as *mut _ as *mut c_void,
            ];
            return unsafe {
                func.launch((gx, nh_q as u32, n_cold_splits as u32), (128, 1, 1), 0, stream, &mut args)
            };
        }
        let mut qs_i = q_row_stride as i32;
        let mut r_i = rows as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut ns_i = n_sink as i32;
        let mut cl_i = cold_len as i32;
        let mut ncs_i = n_cold_splits as i32;
        let mut ts_i = total_splits as i32;
        let gy = ((nh_q + 3) / 4) as u32;
        let gz = ((rows + 3) / 4) as u32;
        if fmt == ColdKvFormat::KVarN2Nested {
            let func = match head_dim {
                64 => &self.attend_kvarn2_64,
                128 => &self.attend_kvarn2_128,
                256 => &self.attend_kvarn2_256,
                _ => panic!("unsupported tiered KV attend ({fmt:?}, head_dim={head_dim})"),
            };
            let mut args: [*mut c_void; 22] = [
                &mut q as *mut _ as *mut c_void,
                &mut qs_i as *mut _ as *mut c_void,
                &mut sink_k as *mut _ as *mut c_void,
                &mut sink_v as *mut _ as *mut c_void,
                &mut cold_k_q as *mut _ as *mut c_void,
                &mut cold_k_s as *mut _ as *mut c_void,
                &mut cold_v_q as *mut _ as *mut c_void,
                &mut cold_v_s as *mut _ as *mut c_void,
                &mut cold_k_ref as *mut _ as *mut c_void,
                &mut cold_v_ref as *mut _ as *mut c_void,
                &mut part_m as *mut _ as *mut c_void,
                &mut part_l as *mut _ as *mut c_void,
                &mut part_o as *mut _ as *mut c_void,
                &mut r_i as *mut _ as *mut c_void,
                &mut nq_i as *mut _ as *mut c_void,
                &mut nkv_i as *mut _ as *mut c_void,
                &mut ns_i as *mut _ as *mut c_void,
                &mut cl_i as *mut _ as *mut c_void,
                &mut ncs_i as *mut _ as *mut c_void,
                &mut ts_i as *mut _ as *mut c_void,
                &mut scale as *mut _ as *mut c_void,
                &mut ctrl_ptr as *mut _ as *mut c_void,
            ];
            return unsafe {
                func.launch((n_cold_splits as u32, gy, gz), (32, 4, 1), 0, stream, &mut args)
            };
        }
        let func = match (fmt, head_dim) {
            (ColdKvFormat::WhtQ4, 64) => &self.attend_q4_64,
            (ColdKvFormat::WhtQ4, 128) => &self.attend_q4_128,
            (ColdKvFormat::WhtQ4, 256) => &self.attend_q4_256,
            (ColdKvFormat::Int8, 64) => &self.attend_int8_64,
            (ColdKvFormat::Int8, 128) => &self.attend_int8_128,
            (ColdKvFormat::Int8, 256) => &self.attend_int8_256,
            _ => panic!("unsupported tiered KV attend ({fmt:?}, head_dim={head_dim})"),
        };
        let mut args: [*mut c_void; 20] = [
            &mut q as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut sink_k as *mut _ as *mut c_void,
            &mut sink_v as *mut _ as *mut c_void,
            &mut cold_k_q as *mut _ as *mut c_void,
            &mut cold_k_s as *mut _ as *mut c_void,
            &mut cold_v_q as *mut _ as *mut c_void,
            &mut cold_v_s as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut cl_i as *mut _ as *mut c_void,
            &mut ncs_i as *mut _ as *mut c_void,
            &mut ts_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            func.launch((n_cold_splits as u32, gy, gz), (32, 4, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reduce_splits(
        &self,
        stream: &Stream,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        mut out_m: CuDevicePtr,
        mut out_l: CuDevicePtr,
        mut out_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        n_splits: usize,
        head_dim: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut nq_i = nh_q as i32;
        let mut ns_i = n_splits as i32;
        let mut hd_i = head_dim as i32;
        let mut args: [*mut c_void; 10] = [
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut out_m as *mut _ as *mut c_void,
            &mut out_l as *mut _ as *mut c_void,
            &mut out_o as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.reduce_splits.launch(
                (rows as u32, nh_q as u32, 1),
                (head_dim as u32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Launch one chunk of `m3tis_kv_compact_repos_{bf16,f16}` copying `[src_pos0 .. src_pos0 + count)`
    /// to `[dst_pos0 .. dst_pos0 + count)` (modulo `cap`) with RoPE shift `pos_delta`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_compact_repos_chunk(
        &self,
        stream: &Stream,
        dtype: KvHotDtype,
        mut k_buf: CuDevicePtr,
        mut v_buf: CuDevicePtr,
        src_pos0: usize,
        dst_pos0: usize,
        pos_delta: i32,
        count: usize,
        nh_kv: usize,
        head_dim: usize,
        cap: usize,
        rope: AkvRopeParams,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 256 || nh_kv == 0 || cap == 0 {
            return Err(CudaError {
                op: "TieredKvKernels::kv_compact_repos_chunk",
                code: 1,
                msg: format!("invalid KV geometry (nh_kv={nh_kv}, head_dim={head_dim}, cap={cap})"),
            });
        }
        if k_buf == 0 || (v_buf != 0 && k_buf == v_buf) {
            return Err(CudaError {
                op: "TieredKvKernels::kv_compact_repos_chunk",
                code: 1,
                msg: "invalid or aliased K/V pointers".to_owned(),
            });
        }
        if count > cap {
            return Err(CudaError {
                op: "TieredKvKernels::kv_compact_repos_chunk",
                code: 1,
                msg: format!("chunk count ({count}) exceeds KV ring capacity ({cap})"),
            });
        }
        let s_mod = src_pos0 % cap;
        let d_mod = dst_pos0 % cap;
        if s_mod != d_mod {
            let fwd = if d_mod >= s_mod {
                d_mod - s_mod
            } else {
                cap - (s_mod - d_mod)
            };
            let bwd = cap - fwd;
            if count > fwd.min(bwd) {
                return Err(CudaError {
                    op: "TieredKvKernels::kv_compact_repos_chunk",
                    code: 1,
                    msg: format!(
                        "overlapping cyclic chunk copy (src={src_pos0}, dst={dst_pos0}, count={count}, cap={cap})"
                    ),
                });
            }
        }
        rope.validate(head_dim)?;
        let func = match dtype {
            KvHotDtype::Bf16 => &self.kv_compact_repos_bf16,
            KvHotDtype::Fp16 => &self.kv_compact_repos_f16,
        };
        let mut src_i = i32::try_from(src_pos0).map_err(|_| CudaError {
            op: "TieredKvKernels::kv_compact_repos_chunk",
            code: 1,
            msg: "src_pos0 exceeds i32::MAX".to_owned(),
        })?;
        let mut dst_i = i32::try_from(dst_pos0).map_err(|_| CudaError {
            op: "TieredKvKernels::kv_compact_repos_chunk",
            code: 1,
            msg: "dst_pos0 exceeds i32::MAX".to_owned(),
        })?;
        let mut delta_i = pos_delta;
        let mut cnt_i = i32::try_from(count).map_err(|_| CudaError {
            op: "TieredKvKernels::kv_compact_repos_chunk",
            code: 1,
            msg: "count exceeds i32::MAX".to_owned(),
        })?;
        let mut nkv_i = nh_kv as i32;
        let mut hd_i = head_dim as i32;
        let mut cap_i = i32::try_from(cap).map_err(|_| CudaError {
            op: "TieredKvKernels::kv_compact_repos_chunk",
            code: 1,
            msg: "cap exceeds i32::MAX".to_owned(),
        })?;
        let mut rs_i = rope.rotary_start as i32;
        let mut rd_i = rope.rotary_dim as i32;
        let mut il_i = i32::from(rope.interleaved);
        let mut theta_d = rope.rope_theta;
        let mut scale_f = rope.rope_scale;
        let mut args: [*mut c_void; 14] = [
            &mut k_buf as *mut _ as *mut c_void,
            &mut v_buf as *mut _ as *mut c_void,
            &mut src_i as *mut _ as *mut c_void,
            &mut dst_i as *mut _ as *mut c_void,
            &mut delta_i as *mut _ as *mut c_void,
            &mut cnt_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut rs_i as *mut _ as *mut c_void,
            &mut rd_i as *mut _ as *mut c_void,
            &mut il_i as *mut _ as *mut c_void,
            &mut theta_d as *mut _ as *mut c_void,
            &mut scale_f as *mut _ as *mut c_void,
        ];
        unsafe {
            func.launch(
                (count as u32, nh_kv as u32, 1),
                (head_dim as u32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Execute AKV in-place `drop` + RoPE `repos` on a raw `[cap, nh_kv, head_dim]` KV cache
    /// covering live positions `[min_pos .. seq_len)`.
    ///
    /// Dispatches strictly disjoint chunked GPU copies (`step <= src - dst`) in ascending order,
    /// requiring 0 extra VRAM and guaranteeing zero read/write hazards. Returns `new_seq_len`.
    #[allow(clippy::too_many_arguments)]
    pub fn akv_drop_and_repos_raw(
        &self,
        stream: &Stream,
        dtype: KvHotDtype,
        k_buf: CuDevicePtr,
        v_buf: CuDevicePtr,
        min_pos: usize,
        seq_len: usize,
        nh_kv: usize,
        head_dim: usize,
        cap: usize,
        drop_ranges: &[(usize, usize)],
        rope: AkvRopeParams,
    ) -> Result<usize> {
        let err = |msg: String| Err(CudaError {
            op: "TieredKvKernels::akv_drop_and_repos_raw",
            code: 1,
            msg,
        });
        if seq_len < min_pos || seq_len - min_pos > cap {
            return err(format!(
                "invalid live KV span [{min_pos}..{seq_len}) for cap={cap}"
            ));
        }
        rope.validate(head_dim)?;
        if drop_ranges.is_empty() {
            return Ok(seq_len);
        }

        // Validate, sort, and merge drop intervals strictly inside `[min_pos, seq_len]`.
        let mut sorted: Vec<(usize, usize)> = Vec::with_capacity(drop_ranges.len());
        for &(s, e) in drop_ranges {
            if s >= e || s < min_pos || e > seq_len {
                return err(format!(
                    "drop range [{s}, {e}) out of valid live range [{min_pos}, {seq_len}]"
                ));
            }
            sorted.push((s, e));
        }
        sorted.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
        for (s, e) in sorted {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }

        // Build surviving keep segments inside `[min_pos, seq_len)` and compact left in disjoint chunks.
        let mut dst = min_pos;
        let mut cur = min_pos;
        let mut keep_segs: Vec<(usize, usize, usize)> = Vec::with_capacity(merged.len() + 1);
        for &(ds, de) in &merged {
            if ds > cur {
                let len = ds - cur;
                keep_segs.push((cur, dst, len));
                dst += len;
            }
            cur = de;
        }
        if cur < seq_len {
            let len = seq_len - cur;
            keep_segs.push((cur, dst, len));
            dst += len;
        }

        for (src_start, dst_start, seg_len) in keep_segs {
            debug_assert!(dst_start <= src_start);
            if dst_start == src_start {
                continue;
            }
            let gap = src_start - dst_start;
            let pos_delta = -i32::try_from(gap).map_err(|_| CudaError {
                op: "TieredKvKernels::akv_drop_and_repos_raw",
                code: 1,
                msg: "AKV position delta exceeds i32::MAX".to_owned(),
            })?;
            let mut moved = 0usize;
            while moved < seg_len {
                let step = gap.min(seg_len - moved);
                self.kv_compact_repos_chunk(
                    stream,
                    dtype,
                    k_buf,
                    v_buf,
                    src_start + moved,
                    dst_start + moved,
                    pos_delta,
                    step,
                    nh_kv,
                    head_dim,
                    cap,
                    rope,
                )?;
                moved += step;
            }
        }
        Ok(dst)
    }
}

/// Host-RAM prefix snapshot for one `TieredKvLayer` (compact in tiered mode: cold archive stays quantized!).
#[derive(Clone)]
pub struct TieredKvSnapshot {
    pub cold_end: usize,
    pub hot_k: Vec<u8>,
    pub hot_v: Vec<u8>,
    pub sink_k: Vec<u8>,
    pub sink_v: Vec<u8>,
    pub cold_k_q: Vec<u8>,
    pub cold_k_s: Vec<u8>,
    pub cold_v_q: Vec<u8>,
    pub cold_v_s: Vec<u8>,
    /// Lower 4 refinement nibbles for `ColdKvFormat::KVarN2Nested` (empty for all other formats).
    pub cold_k_ref: Vec<u8>,
    pub cold_v_ref: Vec<u8>,
}

struct ColdStorage {
    cold_k_q: DeviceBuf,
    cold_k_s: DeviceBuf,
    cold_v_q: DeviceBuf,
    cold_v_s: DeviceBuf,
    /// Zero-copy GPU-mapped pinned host RAM refinement nibbles for `KVarN2Nested` (0 bytes VRAM).
    cold_k_ref: Option<(PinnedHostBuf, CuDevicePtr)>,
    cold_v_ref: Option<(PinnedHostBuf, CuDevicePtr)>,
    cold_cap: usize,
}

impl ColdStorage {
    #[inline]
    fn ref_ptrs(&self) -> (CuDevicePtr, CuDevicePtr) {
        (
            self.cold_k_ref.as_ref().map_or(0, |(_, p)| *p),
            self.cold_v_ref.as_ref().map_or(0, |(_, p)| *p),
        )
    }

    #[inline]
    fn host_ref_bytes(&self) -> usize {
        self.cold_k_ref.as_ref().map_or(0, |(b, _)| b.len())
            + self.cold_v_ref.as_ref().map_or(0, |(b, _)| b.len())
    }
}

/// KV state for one attention layer. Stores a uniform cache or a hot ring and sinks with a cold tier.
pub struct TieredKvLayer {
    pub max_ctx: usize,
    pub cfg: TieredKvConfig,
    pub nh_kv: usize,
    pub head_dim: usize,
    pub hot_cap: usize,
    pub hot_k: DeviceBuf,
    pub hot_v: DeviceBuf,
    sinks: Option<(DeviceBuf, DeviceBuf)>,
    cold: Option<ColdStorage>,
    paged: bool,
    /// `0` while no tokens have been evicted yet; otherwise `n_sink + cold_len`.
    cold_end: usize,
    vram_bytes: usize,
}

impl TieredKvLayer {
    pub fn alloc(
        ctx: &Arc<CudaContext>,
        cfg: TieredKvConfig,
        max_ctx: usize,
        nh_kv: usize,
        head_dim: usize,
        max_chunk_rows: usize,
    ) -> Result<Self> {
        Self::alloc_inner(ctx, cfg, max_ctx, nh_kv, head_dim, max_chunk_rows, false)
    }

    pub fn alloc_paged(
        ctx: &Arc<CudaContext>,
        cfg: TieredKvConfig,
        max_ctx: usize,
        nh_kv: usize,
        head_dim: usize,
        max_chunk_rows: usize,
    ) -> Result<Self> {
        if cfg.hot_dtype != KvHotDtype::Fp16
            || cfg.n_sink % 4 != 0
            || cfg.flush_block == 0
            || cfg.flush_block % 4 != 0
        {
            return Err(CudaError {
                op: "TieredKvLayer::alloc_paged",
                code: 1,
                msg: "paged KV requires FP16 and four-token-aligned sink and flush sizes".into(),
            });
        }
        Self::alloc_inner(ctx, cfg, max_ctx, nh_kv, head_dim, max_chunk_rows, true)
    }

    fn alloc_inner(
        ctx: &Arc<CudaContext>,
        cfg: TieredKvConfig,
        max_ctx: usize,
        nh_kv: usize,
        head_dim: usize,
        max_chunk_rows: usize,
        paged: bool,
    ) -> Result<Self> {
        let kv_dim = nh_kv * head_dim;
        if !paged && cfg.cold_fmt == ColdKvFormat::CpuDdr5 {
            return Err(CudaError {
                op: "TieredKvLayer::alloc",
                code: 1,
                msg: "--kv-tier ddr5 is supported only on Qwen4 sparse-attention models".into(),
            });
        }
        if !paged && !cfg.is_active_for(max_ctx) {
            let hot_k = ctx.alloc_device(max_ctx * kv_dim * 2)?;
            let hot_v = ctx.alloc_device(max_ctx * kv_dim * 2)?;
            let vram_bytes = hot_k.len() + hot_v.len();
            return Ok(Self {
                max_ctx,
                cfg: TieredKvConfig { hot_dtype: cfg.hot_dtype, ..TieredKvConfig::bf16() },
                nh_kv,
                head_dim,
                hot_cap: max_ctx,
                hot_k,
                hot_v,
                sinks: None,
                cold: None,
                paged: false,
                cold_end: 0,
                vram_bytes,
            });
        }
        assert!(
            matches!(head_dim, 64 | 128 | 256),
            "TieredKvLayer supports head_dim in {{64, 128, 256}} (got {head_dim})"
        );
        let hot_cap = cfg.n_sink + cfg.hot_window + cfg.flush_block + max_chunk_rows;
        let cold_cap = max_ctx.saturating_sub(cfg.n_sink).max(1);
        let hot_k = ctx.alloc_device(hot_cap * kv_dim * 2)?;
        let hot_v = ctx.alloc_device(hot_cap * kv_dim * 2)?;
        let sinks = if paged && cfg.n_sink == 0 {
            None
        } else {
            let bytes = cfg.n_sink.max(1) * kv_dim * 2;
            Some((ctx.alloc_device(bytes)?, ctx.alloc_device(bytes)?))
        };
        let mut vram_bytes = hot_k.len() + hot_v.len()
            + sinks.as_ref().map_or(0, |(k, v)| k.len() + v.len());
        let cold = if paged {
            None
        } else {
            let (q_bytes_per_head, s_bytes_per_head, ref_bytes_per_head) = match cfg.cold_fmt {
                ColdKvFormat::WhtQ4 => (head_dim / 2, (head_dim / 32) * 4, 0),
                ColdKvFormat::Int8 => (head_dim, 4, 0),
                ColdKvFormat::KVarN2Nested => (head_dim / 4, (head_dim / 64) * 4, head_dim / 2),
                ColdKvFormat::Bf16 | ColdKvFormat::CpuDdr5 => unreachable!(),
            };
            let cold_k_q = ctx.alloc_device(cold_cap * nh_kv * q_bytes_per_head)?;
            let cold_k_s = ctx.alloc_device(cold_cap * nh_kv * s_bytes_per_head)?;
            let cold_v_q = ctx.alloc_device(cold_cap * nh_kv * q_bytes_per_head)?;
            let cold_v_s = ctx.alloc_device(cold_cap * nh_kv * s_bytes_per_head)?;
            vram_bytes += cold_k_q.len() + cold_k_s.len() + cold_v_q.len() + cold_v_s.len();
            let (cold_k_ref, cold_v_ref) = if ref_bytes_per_head > 0 {
                let ref_bytes = cold_cap * nh_kv * ref_bytes_per_head;
                let kr = ctx.alloc_pinned(ref_bytes)?;
                let kr_ptr = kr.device_ptr()?;
                let vr = ctx.alloc_pinned(ref_bytes)?;
                let vr_ptr = vr.device_ptr()?;
                (Some((kr, kr_ptr)), Some((vr, vr_ptr)))
            } else {
                (None, None)
            };
            Some(ColdStorage {
                cold_k_q,
                cold_k_s,
                cold_v_q,
                cold_v_s,
                cold_k_ref,
                cold_v_ref,
                cold_cap,
            })
        };

        Ok(Self {
            max_ctx,
            cfg,
            nh_kv,
            head_dim,
            hot_cap,
            hot_k,
            hot_v,
            sinks,
            cold,
            paged,
            cold_end: 0,
            vram_bytes,
        })
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[inline]
    pub fn host_ref_bytes(&self) -> usize {
        self.cold.as_ref().map_or(0, ColdStorage::host_ref_bytes)
    }

    #[inline]
    pub fn is_tiered(&self) -> bool {
        self.cold.is_some()
    }

    pub fn is_paged(&self) -> bool {
        self.paged
    }

    pub fn has_eviction(&self) -> bool {
        self.is_tiered() || self.is_paged()
    }

    pub fn sink_ptrs(&self) -> (CuDevicePtr, CuDevicePtr) {
        self.sinks.as_ref().map_or((0, 0), |(k, v)| (k.ptr(), v.ptr()))
    }

    pub fn f16_view(&self) -> Option<TieredKvF16View> {
        let cold = self.cold.as_ref()?;
        let (sink_k, sink_v) = self.sink_ptrs();
        let (cold_k_ref, cold_v_ref) = cold.ref_ptrs();
        (self.cfg.hot_dtype == KvHotDtype::Fp16).then(|| TieredKvF16View {
            hot_k: self.hot_k.ptr(), hot_v: self.hot_v.ptr(),
            sink_k, sink_v,
            cold_k_q: cold.cold_k_q.ptr(), cold_k_s: cold.cold_k_s.ptr(),
            cold_v_q: cold.cold_v_q.ptr(), cold_v_s: cold.cold_v_s.ptr(),
            cold_k_ref, cold_v_ref,
            hot_cap: self.hot_cap as i32, n_sink: self.cfg.n_sink as i32,
            cold_end: self.cold_end as i32, cold_fmt: self.cfg.cold_fmt,
        })
    }

    pub fn ddr5_hotsink_view(&self) -> Ddr5HotSinkKvF16View {
        let (sink_k, sink_v) = self.sink_ptrs();
        Ddr5HotSinkKvF16View {
            hot_k: self.hot_k.ptr(),
            hot_v: self.hot_v.ptr(),
            sink_k,
            sink_v,
            hot_cap: self.hot_cap as i32,
            n_sink: self.cfg.n_sink as i32,
            cold_end: self.cold_end as i32,
            _pad: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.cold_end = 0;
    }

    #[inline]
    pub fn cold_end(&self) -> usize {
        self.cold_end
    }

    /// Number of archived cold tokens.
    #[inline]
    pub fn cold_len(&self) -> usize {
        self.cold_end.saturating_sub(self.cfg.n_sink)
    }

    /// First position still live in the circular BF16 hot ring (`0` before first eviction, else `cold_end`).
    #[inline]
    pub fn hot_start(&self) -> usize {
        self.cold_end
    }

    #[inline]
    pub fn hot_k_ptr(&self) -> CuDevicePtr {
        self.hot_k.ptr()
    }

    #[inline]
    pub fn hot_v_ptr(&self) -> CuDevicePtr {
        self.hot_v.ptr()
    }

    /// Call immediately after writing `rows` BF16 K/V tokens at `pos0 .. pos0 + rows` into `hot_k`/`hot_v`.
    /// Pins positions `< n_sink` into `sink_k`/`sink_v`.
    pub fn on_kv_written(
        &self,
        kernels: &TieredKvKernels,
        stream: &Stream,
        pos0: usize,
        rows: usize,
    ) -> Result<()> {
        let Some((sink_k, sink_v)) = &self.sinks else {
            return Ok(());
        };
        if pos0 < self.cfg.n_sink && rows > 0 {
            let count = (pos0 + rows).min(self.cfg.n_sink) - pos0;
            kernels.copy_sinks(
                stream,
                self.hot_k.ptr(),
                self.hot_v.ptr(),
                sink_k.ptr(),
                sink_v.ptr(),
                pos0,
                count,
                self.nh_kv,
                self.head_dim,
                self.hot_cap,
            )?;
        }
        Ok(())
    }

    /// Call AFTER tokens up to `committed_pos` are committed (never mid-speculative-verify!).
    /// Compresses oldest hot tokens beyond `hot_window` in `flush_block` chunks into the cold archive.
    pub fn maybe_evict(
        &mut self,
        kernels: &TieredKvKernels,
        stream: &Stream,
        committed_pos: usize,
    ) -> Result<usize> {
        let Some(ref cold) = self.cold else {
            return Ok(0);
        };
        let Some((evict_pos0, n_evict, new_cold_end)) = self.pending_evict_range(committed_pos) else {
            return Ok(0);
        };
        debug_assert!(new_cold_end - self.cfg.n_sink <= cold.cold_cap);
        let (cold_k_ref, cold_v_ref) = cold.ref_ptrs();
        kernels.evict_typed(
            self.cfg.hot_dtype,
            stream,
            self.cfg.cold_fmt,
            self.head_dim,
            self.hot_k.ptr(),
            self.hot_v.ptr(),
            cold.cold_k_q.ptr(),
            cold.cold_k_s.ptr(),
            cold.cold_v_q.ptr(),
            cold.cold_v_s.ptr(),
            cold_k_ref,
            cold_v_ref,
            evict_pos0,
            n_evict,
            self.cfg.n_sink,
            self.nh_kv,
            self.hot_cap,
        )?;
        self.cold_end = new_cold_end;
        Ok(n_evict)
    }

    fn committed_cold_end(&self, committed_pos: usize) -> usize {
        let threshold = self.cfg.n_sink + self.cfg.hot_window + self.cfg.flush_block;
        if committed_pos < threshold {
            return 0;
        }
        let blocks = (committed_pos - self.cfg.hot_window - self.cfg.n_sink) / self.cfg.flush_block;
        self.cfg.n_sink + blocks * self.cfg.flush_block
    }

    pub fn pending_evict_range(&self, committed_pos: usize) -> Option<(usize, usize, usize)> {
        if !self.has_eviction() {
            return None;
        }
        let start = self.cold_end.max(self.cfg.n_sink);
        let end = self.committed_cold_end(committed_pos);
        (end > start).then(|| (start, end - start, end))
    }

    pub fn advance_cold_end(&mut self, new_cold_end: usize) {
        debug_assert!(self.is_paged() && new_cold_end >= self.cold_end);
        self.cold_end = new_cold_end;
    }

    /// Run split-K online softmax over BF16 sinks (`0..n_sink`) + cold archive (`n_sink..cold_end`),
    /// writing splits `0..n_cold_splits` into `[rows, nh_q, total_splits]` partial buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_cold_splitk(
        &self,
        kernels: &TieredKvKernels,
        stream: &Stream,
        q: CuDevicePtr,
        q_row_stride: usize,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        n_cold_splits: usize,
        total_splits: usize,
        scale: f32,
    ) -> Result<()> {
        self.attend_cold_splitk_ctrl(
            kernels, stream, q, q_row_stride, part_m, part_l, part_o,
            rows, nh_q, n_cold_splits, total_splits, scale, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_cold_splitk_ctrl(
        &self,
        kernels: &TieredKvKernels,
        stream: &Stream,
        q: CuDevicePtr,
        q_row_stride: usize,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        n_cold_splits: usize,
        total_splits: usize,
        scale: f32,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        let cold = self.cold.as_ref().expect("attend_cold_splitk called on non-tiered layer");
        let cold_len = self.cold_len();
        let (cold_k_ref, cold_v_ref) = cold.ref_ptrs();
        debug_assert!(ctrl_ptr != 0 || cold_len > 0);
        kernels.attend_cold_splitk_ctrl_sparse(
            stream,
            self.cfg.cold_fmt,
            self.head_dim,
            q,
            q_row_stride,
            self.sink_ptrs().0,
            self.sink_ptrs().1,
            cold.cold_k_q.ptr(),
            cold.cold_k_s.ptr(),
            cold.cold_v_q.ptr(),
            cold.cold_v_s.ptr(),
            cold_k_ref,
            cold_v_ref,
            part_m,
            part_l,
            part_o,
            rows,
            nh_q,
            self.nh_kv,
            self.cfg.n_sink,
            cold_len,
            n_cold_splits,
            total_splits,
            scale,
            ctrl_ptr,
            0,
            0,
            0,
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_cold_splitk_ctrl_sparse(
        &self,
        kernels: &TieredKvKernels,
        stream: &Stream,
        q: CuDevicePtr,
        q_row_stride: usize,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        n_cold_splits: usize,
        total_splits: usize,
        scale: f32,
        ctrl_ptr: CuDevicePtr,
        tile_max_out: CuDevicePtr,
        tile_max_stride: usize,
        sparse_tiles: CuDevicePtr,
        n_sparse_tiles: usize,
        sparse_row_start: usize,
    ) -> Result<()> {
        let cold = self.cold.as_ref().expect("attend_cold_splitk_ctrl_sparse called on non-tiered layer");
        let cold_len = self.cold_len();
        let (cold_k_ref, cold_v_ref) = cold.ref_ptrs();
        debug_assert!(ctrl_ptr != 0 || cold_len > 0);
        kernels.attend_cold_splitk_ctrl_sparse(
            stream,
            self.cfg.cold_fmt,
            self.head_dim,
            q,
            q_row_stride,
            self.sink_ptrs().0,
            self.sink_ptrs().1,
            cold.cold_k_q.ptr(),
            cold.cold_k_s.ptr(),
            cold.cold_v_q.ptr(),
            cold.cold_v_s.ptr(),
            cold_k_ref,
            cold_v_ref,
            part_m,
            part_l,
            part_o,
            rows,
            nh_q,
            self.nh_kv,
            self.cfg.n_sink,
            cold_len,
            n_cold_splits,
            total_splits,
            scale,
            ctrl_ptr,
            tile_max_out,
            tile_max_stride,
            sparse_tiles,
            n_sparse_tiles,
            sparse_row_start,
        )
    }

    /// Next absolute token position strictly greater than `pos` where `maybe_evict` will advance
    /// `cold_end` (`None` for uniform KV). Clamping prefill chunks at these boundaries
    /// guarantees identical KV precision for every token whether prefilled cold or resumed from a snapshot.
    #[inline]
    pub fn next_eviction_boundary(&self, pos: usize) -> Option<usize> {
        if !self.has_eviction() { return None; }
        let threshold = self.cfg.n_sink + self.cfg.hot_window + self.cfg.flush_block;
        if pos < threshold {
            Some(threshold)
        } else {
            let steps = (pos - threshold) / self.cfg.flush_block + 1;
            Some(threshold + steps * self.cfg.flush_block)
        }
    }

    /// Snapshot live KV state up to `cur_pos` onto host RAM (cold archive stays quantized!).
    ///
    /// After first eviction (`cold_end > 0`), only the live circular hot-ring slices covering
    /// `[cold_end .. cur_pos)` are copied into a zero-initialized `hot_cap` ring buffer so unused
    /// slots can never leak KV bytes from a previous request. On any partial CUDA error, drains
    /// `stream` before dropping host destination buffers.
    pub fn snapshot(&self, stream: &Stream, cur_pos: usize) -> Result<TieredKvSnapshot> {
        let row_bytes = self.nh_kv * self.head_dim * 2;
        let hot_bytes = if self.cold_end > 0 {
            self.hot_cap * row_bytes
        } else {
            cur_pos.min(self.hot_cap) * row_bytes
        };
        let mut hot_k = vec![0u8; hot_bytes];
        let mut hot_v = vec![0u8; hot_bytes];
        let mut sink_k = Vec::new();
        let mut sink_v = Vec::new();
        let mut cold_k_q = Vec::new();
        let mut cold_k_s = Vec::new();
        let mut cold_v_q = Vec::new();
        let mut cold_v_s = Vec::new();
        let mut cold_k_ref = Vec::new();
        let mut cold_v_ref = Vec::new();

        let copy_res: Result<()> = (|| {
            if self.cold_end > 0 {
                let live_len = cur_pos.saturating_sub(self.cold_end).min(self.hot_cap);
                if live_len > 0 {
                    let start_slot = self.cold_end % self.hot_cap;
                    let first_slots = live_len.min(self.hot_cap - start_slot);
                    let second_slots = live_len - first_slots;
                    let first_off = start_slot * row_bytes;
                    let first_bytes = first_slots * row_bytes;
                    unsafe {
                        stream.dtoh_async(
                            hot_k[first_off..].as_mut_ptr(),
                            self.hot_k.at(first_off),
                            first_bytes,
                        )?;
                        stream.dtoh_async(
                            hot_v[first_off..].as_mut_ptr(),
                            self.hot_v.at(first_off),
                            first_bytes,
                        )?;
                    }
                    if second_slots > 0 {
                        let second_bytes = second_slots * row_bytes;
                        unsafe {
                            stream.dtoh_async(hot_k.as_mut_ptr(), self.hot_k.ptr(), second_bytes)?;
                            stream.dtoh_async(hot_v.as_mut_ptr(), self.hot_v.ptr(), second_bytes)?;
                        }
                    }
                }
            } else if hot_bytes > 0 {
                unsafe {
                    stream.dtoh_async(hot_k.as_mut_ptr(), self.hot_k.ptr(), hot_bytes)?;
                    stream.dtoh_async(hot_v.as_mut_ptr(), self.hot_v.ptr(), hot_bytes)?;
                }
            }

            if let Some((k, v)) = &self.sinks {
                let ns = cur_pos.min(self.cfg.n_sink);
                if ns > 0 {
                    let sb = ns * row_bytes;
                    sink_k.resize(sb, 0);
                    sink_v.resize(sb, 0);
                    unsafe {
                        stream.dtoh_async(sink_k.as_mut_ptr(), k.ptr(), sb)?;
                        stream.dtoh_async(sink_v.as_mut_ptr(), v.ptr(), sb)?;
                    }
                }
            }
            if let Some(ref cold) = self.cold {
                let cl = self.cold_len();
                if cl > 0 {
                    let (qb_h, sb_h, rb_h) = match self.cfg.cold_fmt {
                        ColdKvFormat::WhtQ4 => (self.head_dim / 2, (self.head_dim / 32) * 4, 0),
                        ColdKvFormat::Int8 => (self.head_dim, 4, 0),
                        ColdKvFormat::KVarN2Nested => {
                            (self.head_dim / 4, (self.head_dim / 64) * 4, self.head_dim / 2)
                        }
                        ColdKvFormat::Bf16 | ColdKvFormat::CpuDdr5 => unreachable!(),
                    };
                    let qb = cl * self.nh_kv * qb_h;
                    let sb = cl * self.nh_kv * sb_h;
                    cold_k_q.resize(qb, 0);
                    cold_k_s.resize(sb, 0);
                    cold_v_q.resize(qb, 0);
                    cold_v_s.resize(sb, 0);
                    unsafe {
                        stream.dtoh_async(cold_k_q.as_mut_ptr(), cold.cold_k_q.ptr(), qb)?;
                        stream.dtoh_async(cold_k_s.as_mut_ptr(), cold.cold_k_s.ptr(), sb)?;
                        stream.dtoh_async(cold_v_q.as_mut_ptr(), cold.cold_v_q.ptr(), qb)?;
                        stream.dtoh_async(cold_v_s.as_mut_ptr(), cold.cold_v_s.ptr(), sb)?;
                    }
                    if rb_h > 0 {
                        if let (Some((kr, _)), Some((vr, _))) = (&cold.cold_k_ref, &cold.cold_v_ref) {
                            // Ensure prior GPU evict_kvarn2 PCIe writes are visible before CPU reads.
                            stream.synchronize()?;
                            let rb = cl * self.nh_kv * rb_h;
                            cold_k_ref = kr.as_slice()[..rb].to_vec();
                            cold_v_ref = vr.as_slice()[..rb].to_vec();
                        }
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = copy_res {
            let _ = stream.synchronize();
            return Err(e);
        }

        Ok(TieredKvSnapshot {
            cold_end: self.cold_end,
            hot_k,
            hot_v,
            sink_k,
            sink_v,
            cold_k_q,
            cold_k_s,
            cold_v_q,
            cold_v_s,
            cold_k_ref,
            cold_v_ref,
        })
    }

    /// Snapshot the resident portion of paged KV. The pool owns the cold archive.
    pub fn snapshot_hot_sink(&self, stream: &Stream, cur_pos: usize) -> Result<TieredKvSnapshot> {
        debug_assert!(self.is_paged());
        self.snapshot(stream, cur_pos)
    }

    pub fn restore_hot_sink(
        &mut self,
        stream: &Stream,
        snap: &TieredKvSnapshot,
        cur_pos: usize,
    ) -> Result<()> {
        debug_assert!(self.is_paged());
        self.restore(stream, snap, cur_pos)
    }

    /// Validate every buffer length, position coverage invariant, and metadata bound of `snap`
    /// against this live layer at `expected_pos` before mutating GPU memory or `cold_end`.
    pub fn validate_snapshot(&self, snap: &TieredKvSnapshot, expected_pos: usize) -> Result<()> {
        let err = |msg: String| {
            Err(CudaError {
                op: "TieredKvLayer::restore",
                code: 1,
                msg,
            })
        };
        let kv_row_bytes = self
            .nh_kv
            .checked_mul(self.head_dim)
            .and_then(|x| x.checked_mul(2))
            .filter(|&x| x > 0)
            .ok_or_else(|| CudaError {
                op: "TieredKvLayer::restore",
                code: 1,
                msg: "invalid KV row byte size".to_owned(),
            })?;
        if snap.hot_k.len() != snap.hot_v.len() {
            return err(format!(
                "hot K/V byte length mismatch: {} vs {}",
                snap.hot_k.len(),
                snap.hot_v.len()
            ));
        }
        if snap.hot_k.len() % kv_row_bytes != 0 || snap.hot_k.len() > self.hot_k.len() {
            return err(format!(
                "hot KV bytes {} invalid for capacity {} (row={kv_row_bytes})",
                snap.hot_k.len(),
                self.hot_k.len()
            ));
        }
        if snap.sink_k.len() != snap.sink_v.len() || snap.sink_k.len() % kv_row_bytes != 0 {
            return err(format!(
                "sink KV byte lengths invalid: K={} V={} (row={kv_row_bytes})",
                snap.sink_k.len(),
                snap.sink_v.len()
            ));
        }
        if snap.cold_k_q.len() != snap.cold_v_q.len()
            || snap.cold_k_s.len() != snap.cold_v_s.len()
            || snap.cold_k_ref.len() != snap.cold_v_ref.len()
        {
            return err("cold K/V quantized, scale, or refinement byte length mismatch".to_owned());
        }
        if self.is_paged() {
            let hot_rows = if snap.cold_end == 0 { expected_pos } else { self.hot_cap };
            if expected_pos > self.max_ctx
                || snap.cold_end != self.committed_cold_end(expected_pos)
                || expected_pos.saturating_sub(snap.cold_end) > self.hot_cap
                || snap.hot_k.len() / kv_row_bytes != hot_rows
                || snap.sink_k.len() / kv_row_bytes != expected_pos.min(self.cfg.n_sink)
                || !snap.cold_k_q.is_empty()
                || !snap.cold_k_s.is_empty()
                || !snap.cold_k_ref.is_empty()
            {
                return err("invalid paged KV snapshot coverage or buffer lengths".to_owned());
            }
            return Ok(());
        }
        if let Some(ref cold) = self.cold {
            if snap.cold_end > expected_pos {
                return err(format!(
                    "tiered snapshot cold_end {} exceeds expected_pos {expected_pos}",
                    snap.cold_end
                ));
            }
            let live_hot = expected_pos - snap.cold_end;
            if live_hot > self.hot_cap {
                return err(format!(
                    "tiered snapshot uncovered hot span {live_hot} (pos={expected_pos}, cold_end={}) exceeds hot_cap {}",
                    snap.cold_end, self.hot_cap
                ));
            }
            let max_ref_bytes = cold.cold_k_ref.as_ref().map_or(0, |(b, _)| b.len());
            if snap.sink_k.len() > self.cfg.n_sink.max(1) * kv_row_bytes
                || snap.cold_k_q.len() > cold.cold_k_q.len()
                || snap.cold_k_s.len() > cold.cold_k_s.len()
                || snap.cold_k_ref.len() > max_ref_bytes
            {
                return err(format!(
                    "tiered snapshot exceeds capacity (sink {}/{}, cold_q {}/{}, cold_s {}/{}, cold_ref {}/{})",
                    snap.sink_k.len(),
                    self.cfg.n_sink.max(1) * kv_row_bytes,
                    snap.cold_k_q.len(),
                    cold.cold_k_q.len(),
                    snap.cold_k_s.len(),
                    cold.cold_k_s.len(),
                    snap.cold_k_ref.len(),
                    max_ref_bytes,
                ));
            }
            if snap.cold_end > 0 {
                if snap.cold_end < self.cfg.n_sink {
                    return err(format!(
                        "tiered snapshot cold_end {} < n_sink {}",
                        snap.cold_end, self.cfg.n_sink
                    ));
                }
                if snap.hot_k.len() != self.hot_k.len() {
                    return err(format!(
                        "tiered circular hot_k bytes {} != expected {}",
                        snap.hot_k.len(),
                        self.hot_k.len()
                    ));
                }
                let exp_sink = self
                    .cfg
                    .n_sink
                    .checked_mul(kv_row_bytes)
                    .ok_or_else(|| CudaError {
                        op: "TieredKvLayer::restore",
                        code: 1,
                        msg: "tiered sink byte size overflow".to_owned(),
                    })?;
                if snap.sink_k.len() != exp_sink {
                    return err(format!(
                        "tiered sink_k bytes {} != expected {exp_sink}",
                        snap.sink_k.len()
                    ));
                }
                let cl = snap.cold_end - self.cfg.n_sink;
                if cl > cold.cold_cap {
                    return err(format!(
                        "tiered snapshot cold_len {cl} exceeds cold_cap {}",
                        cold.cold_cap
                    ));
                }
                let (qb_h, sb_h, rb_h) = match self.cfg.cold_fmt {
                    ColdKvFormat::WhtQ4 => (self.head_dim / 2, (self.head_dim / 32) * 4, 0),
                    ColdKvFormat::Int8 => (self.head_dim, 4, 0),
                    ColdKvFormat::KVarN2Nested => {
                        (self.head_dim / 4, (self.head_dim / 64) * 4, self.head_dim / 2)
                    }
                    ColdKvFormat::Bf16 | ColdKvFormat::CpuDdr5 => unreachable!(),
                };
                let exp_q = cl
                    .checked_mul(self.nh_kv)
                    .and_then(|x| x.checked_mul(qb_h))
                    .ok_or_else(|| CudaError {
                        op: "TieredKvLayer::restore",
                        code: 1,
                        msg: "tiered cold quantized byte size overflow".to_owned(),
                    })?;
                let exp_s = cl
                    .checked_mul(self.nh_kv)
                    .and_then(|x| x.checked_mul(sb_h))
                    .ok_or_else(|| CudaError {
                        op: "TieredKvLayer::restore",
                        code: 1,
                        msg: "tiered cold scale byte size overflow".to_owned(),
                    })?;
                let exp_r = cl
                    .checked_mul(self.nh_kv)
                    .and_then(|x| x.checked_mul(rb_h))
                    .ok_or_else(|| CudaError {
                        op: "TieredKvLayer::restore",
                        code: 1,
                        msg: "tiered cold refinement byte size overflow".to_owned(),
                    })?;
                if snap.cold_k_q.len() != exp_q
                    || snap.cold_k_s.len() != exp_s
                    || snap.cold_k_ref.len() != exp_r
                {
                    return err(format!(
                        "tiered cold bytes ({}, {}, {}) != expected ({exp_q}, {exp_s}, {exp_r}) for cold_len={cl}",
                        snap.cold_k_q.len(),
                        snap.cold_k_s.len(),
                        snap.cold_k_ref.len(),
                    ));
                }
            } else {
                if !snap.cold_k_q.is_empty()
                    || !snap.cold_k_s.is_empty()
                    || !snap.cold_k_ref.is_empty()
                {
                    return err("non-empty cold archive with cold_end == 0".to_owned());
                }
                let exp_hot = expected_pos
                    .checked_mul(kv_row_bytes)
                    .ok_or_else(|| CudaError {
                        op: "TieredKvLayer::restore",
                        code: 1,
                        msg: "pre-eviction hot byte size overflow".to_owned(),
                    })?;
                if snap.hot_k.len() != exp_hot {
                    return err(format!(
                        "pre-eviction hot_k bytes {} != expected {exp_hot} for pos={expected_pos}",
                        snap.hot_k.len()
                    ));
                }
                let exp_sink = expected_pos
                    .min(self.cfg.n_sink)
                    .checked_mul(kv_row_bytes)
                    .ok_or_else(|| CudaError {
                        op: "TieredKvLayer::restore",
                        code: 1,
                        msg: "pre-eviction sink byte size overflow".to_owned(),
                    })?;
                if snap.sink_k.len() != exp_sink {
                    return err(format!(
                        "pre-eviction sink_k bytes {} != expected {exp_sink}",
                        snap.sink_k.len()
                    ));
                }
            }
        } else {
            if snap.cold_end != 0
                || !snap.sink_k.is_empty()
                || !snap.cold_k_q.is_empty()
                || !snap.cold_k_s.is_empty()
                || !snap.cold_k_ref.is_empty()
            {
                return err("tiered snapshot cannot restore into non-tiered BF16 layer".to_owned());
            }
            let exp_hot = expected_pos
                .min(self.hot_cap)
                .checked_mul(kv_row_bytes)
                .ok_or_else(|| CudaError {
                    op: "TieredKvLayer::restore",
                    code: 1,
                    msg: "BF16 hot byte size overflow".to_owned(),
                })?;
            if snap.hot_k.len() != exp_hot {
                return err(format!(
                    "BF16 snapshot hot_k bytes {} != expected {exp_hot} for pos={expected_pos} (hot_cap={})",
                    snap.hot_k.len(),
                    self.hot_cap
                ));
            }
        }
        Ok(())
    }

    pub fn restore(
        &mut self,
        stream: &Stream,
        snap: &TieredKvSnapshot,
        expected_pos: usize,
    ) -> Result<()> {
        self.restore_with_copy(stream, snap, expected_pos, |dst, src, len| unsafe {
            stream.htod_async(dst, src, len)
        })
    }

    fn restore_with_copy<F>(
        &mut self,
        stream: &Stream,
        snap: &TieredKvSnapshot,
        expected_pos: usize,
        mut copy_htod: F,
    ) -> Result<()>
    where
        F: FnMut(CuDevicePtr, *const u8, usize) -> Result<()>,
    {
        self.validate_snapshot(snap, expected_pos)?;
        let has_host_ref = self
            .cold
            .as_ref()
            .is_some_and(|c| c.cold_k_ref.is_some() && !snap.cold_k_ref.is_empty());
        if has_host_ref {
            // Drain any prior GPU kernels reading pinned ref buffers before overwriting on host.
            stream.synchronize()?;
        }
        let copy_res: Result<()> = (|| {
            if !snap.hot_k.is_empty() {
                copy_htod(self.hot_k.ptr(), snap.hot_k.as_ptr(), snap.hot_k.len())?;
                copy_htod(self.hot_v.ptr(), snap.hot_v.as_ptr(), snap.hot_v.len())?;
            }
            if let Some((k, v)) = &self.sinks {
                if !snap.sink_k.is_empty() {
                    copy_htod(k.ptr(), snap.sink_k.as_ptr(), snap.sink_k.len())?;
                    copy_htod(v.ptr(), snap.sink_v.as_ptr(), snap.sink_v.len())?;
                }
            }
            if let Some(ref cold) = self.cold {
                if !snap.cold_k_q.is_empty() {
                    copy_htod(cold.cold_k_q.ptr(), snap.cold_k_q.as_ptr(), snap.cold_k_q.len())?;
                    copy_htod(cold.cold_k_s.ptr(), snap.cold_k_s.as_ptr(), snap.cold_k_s.len())?;
                    copy_htod(cold.cold_v_q.ptr(), snap.cold_v_q.as_ptr(), snap.cold_v_q.len())?;
                    copy_htod(cold.cold_v_s.ptr(), snap.cold_v_s.as_ptr(), snap.cold_v_s.len())?;
                }
            }
            Ok(())
        })();
        if let Err(e) = copy_res {
            let _ = stream.synchronize();
            self.cold_end = 0;
            return Err(e);
        }
        if let Some(ref mut cold) = self.cold {
            if let (Some((kr, _)), Some((vr, _))) = (&mut cold.cold_k_ref, &mut cold.cold_v_ref) {
                if !snap.cold_k_ref.is_empty() {
                    kr.as_mut_slice()[..snap.cold_k_ref.len()].copy_from_slice(&snap.cold_k_ref);
                    vr.as_mut_slice()[..snap.cold_v_ref.len()].copy_from_slice(&snap.cold_v_ref);
                }
            }
        }
        self.cold_end = snap.cold_end;
        Ok(())
    }

    /// Execute AKV in-place `drop` + RoPE `repos` on this layer's live hot KV range
    /// `[self.cold_end .. cur_pos)`. Rejects ranges overlapping already-evicted cold tokens (`< cold_end`).
    /// For pre-eviction tiered layers (`cold_end == 0` with pinned sinks), also refreshes `sink_k`/`sink_v`
    /// if any drop modified positions `< n_sink`.
    pub fn akv_drop_and_repos(
        &self,
        kernels: &TieredKvKernels,
        stream: &Stream,
        cur_pos: usize,
        drop_ranges: &[(usize, usize)],
        rope: AkvRopeParams,
    ) -> Result<usize> {
        if self.is_paged() && !drop_ranges.is_empty() {
            let mut prev_end = self.cold_end;
            let mut dropped = 0usize;
            for &(s, e) in drop_ranges {
                if s >= e || s < prev_end || e > cur_pos {
                    return Err(CudaError {
                        op: "TieredKvLayer::akv_drop_and_repos",
                        code: 1,
                        msg: format!(
                            "invalid or out-of-range drop [{s}, {e}) for live hot span [{}..{cur_pos})",
                            self.cold_end
                        ),
                    });
                }
                prev_end = e;
                dropped += e - s;
            }
            let new_len = cur_pos - dropped;
            let expected_cold_end = self.committed_cold_end(new_len);
            if expected_cold_end != self.cold_end {
                return Err(CudaError {
                    op: "TieredKvLayer::akv_drop_and_repos",
                    code: 1,
                    msg: format!(
                        "paged drop from pos={cur_pos} to {new_len} crosses committed eviction frontier \
                         (cold_end={}, expected {expected_cold_end})",
                        self.cold_end
                    ),
                });
            }
        }
        let new_len = kernels.akv_drop_and_repos_raw(
            stream,
            self.cfg.hot_dtype,
            self.hot_k.ptr(),
            self.hot_v.ptr(),
            self.cold_end,
            cur_pos,
            self.nh_kv,
            self.head_dim,
            self.hot_cap,
            drop_ranges,
            rope,
        )?;
        if self.cold_end == 0 && self.sinks.is_some() {
            let touched_sinks = drop_ranges.iter().any(|&(s, _)| s < self.cfg.n_sink);
            if touched_sinks && new_len > 0 {
                let n = new_len.min(self.cfg.n_sink);
                let (sk, sv) = self.sink_ptrs();
                kernels.copy_sinks(
                    stream,
                    self.hot_k.ptr(),
                    self.hot_v.ptr(),
                    sk,
                    sv,
                    0,
                    n,
                    self.nh_kv,
                    self.head_dim,
                    self.hot_cap,
                )?;
            }
        }
        Ok(new_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::exl3_ref::f32_to_bf16;

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*state >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        u
    }

    fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    #[test]
    fn gpu_paged_alloc_evict_and_restore_wrapped_hot_ring() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.stream()?;
        let kernels = TieredKvKernels::load(&ctx)?;
        let cfg = TieredKvConfig { n_sink: 4, hot_window: 256, ..TieredKvConfig::fp16() };
        let mut layer = TieredKvLayer::alloc_paged(&ctx, cfg, 2048, 2, 256, 32)?;
        let row_bytes = 1024;
        assert!(layer.is_paged() && layer.has_eviction() && !layer.is_tiered());
        assert!(layer.f16_view().is_none());
        assert_eq!(layer.hot_cap, 420);
        assert_eq!(layer.vram_bytes(), 2 * (420 + 4) * row_bytes);
        assert_eq!(layer.next_eviction_boundary(0), Some(388));
        assert_eq!(layer.pending_evict_range(387), None);
        assert_eq!(layer.pending_evict_range(388), Some((4, 128, 132)));

        let pos = 640;
        for at in 0..pos {
            let offset = at % layer.hot_cap * row_bytes;
            let k = vec![(at % 251) as u8; row_bytes];
            let v = vec![(!at % 251) as u8; row_bytes];
            unsafe {
                stream.htod_async(layer.hot_k.at(offset), k.as_ptr(), row_bytes)?;
                stream.htod_async(layer.hot_v.at(offset), v.as_ptr(), row_bytes)?;
            }
            layer.on_kv_written(&kernels, &stream, at, 1)?;
            stream.synchronize()?;
            if let Some((_, count, end)) = layer.pending_evict_range(at + 1) {
                assert_eq!(count, 128);
                layer.advance_cold_end(end);
                assert_eq!(layer.pending_evict_range(at + 1), None);
            }
        }
        assert_eq!(layer.cold_end(), 260);
        let snapshot = layer.snapshot_hot_sink(&stream, pos)?;
        stream.synchronize()?;
        assert!(snapshot.cold_k_q.is_empty() && snapshot.cold_k_s.is_empty());
        assert!(snapshot.cold_v_q.is_empty() && snapshot.cold_v_s.is_empty());
        for at in layer.cold_end()..pos {
            let off = at % layer.hot_cap * row_bytes;
            assert!(snapshot.hot_k[off..off + row_bytes].iter().all(|&x| x == (at % 251) as u8));
            assert!(snapshot.hot_v[off..off + row_bytes].iter().all(|&x| x == (!at % 251) as u8));
        }
        for at in 0..cfg.n_sink {
            assert_eq!(snapshot.sink_k[at * row_bytes], (at % 251) as u8);
            assert_eq!(snapshot.sink_v[at * row_bytes], (!at % 251) as u8);
        }

        let mut restored = TieredKvLayer::alloc_paged(&ctx, cfg, 2048, 2, 256, 32)?;
        restored.restore_hot_sink(&stream, &snapshot, pos)?;
        let after = restored.snapshot_hot_sink(&stream, pos)?;
        stream.synchronize()?;
        assert_eq!(after.cold_end, snapshot.cold_end);
        assert_eq!(after.hot_k, snapshot.hot_k);
        assert_eq!(after.hot_v, snapshot.hot_v);
        assert_eq!(after.sink_k, snapshot.sink_k);
        assert_eq!(after.sink_v, snapshot.sink_v);
        assert!(restored.restore_hot_sink(&stream, &snapshot, pos + cfg.flush_block).is_err());
        Ok(())
    }

    /// Verify WhtQ4 and Int8 tiered eviction, split-K sink+cold+hot attention, outlier stress,
    /// and snapshot/restore across head_dim in {64, 128, 256} against an FP64 CPU reference.
    #[test]
    fn gpu_tiered_kv_wht_q4_and_int8_fp64_parity() {
        let ctx = CudaContext::new(0).expect("CUDA RTX 3090 required");
        let stream = ctx.stream().unwrap();
        let kernels = TieredKvKernels::load(&ctx).unwrap();

        let mut rng = 0xCAFE_BABE_1234_5678u64;
        for &head_dim in &[64usize, 128, 256] {
            let nh_kv = 4usize;
            let nh_q = 12usize;
            let n_sink = 64usize;
            let hot_window = 256usize;
            let total_seq = 640usize; // 64 sinks + 256 cold (2 flush blocks) + 320 hot!
            let rows = 35usize;       // tests 4-row split-K remainder (35 % 4 = 3) AND 16-row TC remainder (35 % 16 = 3)!
            let scale = (head_dim as f32).powf(-0.5);

            // Generate realistic KV with strong channel outliers on K (testing RHT smoothing!)
            let kv_dim = nh_kv * head_dim;
            let mut k_all = vec![0u16; total_seq * kv_dim];
            let mut v_all = vec![0u16; total_seq * kv_dim];
            for t in 0..total_seq {
                for kh in 0..nh_kv {
                    for d in 0..head_dim {
                        let mut kv = lcg(&mut rng) * 0.8;
                        let mut vv = lcg(&mut rng) * 0.8;
                        // Inject realistic channel outliers (8x spike on channels 3, 19, 47)
                        if d == 3 || d == 19 || d == 47 {
                            kv *= 8.0;
                            vv *= 5.0;
                        }
                        // Inject a sharp needle at cold token t = 142
                        if t == 142 && d < 16 {
                            kv += 3.0;
                        }
                        k_all[(t * nh_kv + kh) * head_dim + d] = f32_to_bf16(kv);
                        v_all[(t * nh_kv + kh) * head_dim + d] = f32_to_bf16(vv);
                    }
                }
            }
            let mut q_all = vec![0u16; rows * nh_q * head_dim];
            for r in 0..rows {
                for h in 0..nh_q {
                    for d in 0..head_dim {
                        let mut qv = lcg(&mut rng) * 0.9;
                        if r == 2 && d < 16 {
                            qv += 2.5; // queries the needle at cold token 142!
                        }
                        q_all[(r * nh_q + h) * head_dim + d] = f32_to_bf16(qv);
                    }
                }
            }

            // FP64 reference over sinks `0..64` + cold `64..320` (total 320 tokens)
            let cold_end = 320usize;
            let mut ref_out = vec![0.0f32; rows * nh_q * head_dim];
            for r in 0..rows {
                for h in 0..nh_q {
                    let kh = h / (nh_q / nh_kv);
                    let mut scores = vec![0.0f64; cold_end];
                    let mut max_s = f64::NEG_INFINITY;
                    for t in 0..cold_end {
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            let qv = bf16_to_f32(q_all[(r * nh_q + h) * head_dim + d]) as f64;
                            let kv = bf16_to_f32(k_all[(t * nh_kv + kh) * head_dim + d]) as f64;
                            dot += qv * kv;
                        }
                        let s = dot * (scale as f64);
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; head_dim];
                    for t in 0..cold_end {
                        let p = (scores[t] - max_s).exp();
                        l += p;
                        for d in 0..head_dim {
                            let vv = bf16_to_f32(v_all[(t * nh_kv + kh) * head_dim + d]) as f64;
                            acc[d] += p * vv;
                        }
                    }
                    for d in 0..head_dim {
                        ref_out[(r * nh_q + h) * head_dim + d] = (acc[d] / l) as f32;
                    }
                }
            }

            let d_q = ctx.alloc_device(q_all.len() * 2).unwrap();
            unsafe {
                stream.htod_async(d_q.ptr(), q_all.as_ptr() as *const u8, q_all.len() * 2).unwrap();
            }

            for &(fmt, min_cos) in &[
                (ColdKvFormat::Int8, 0.9995),
                (ColdKvFormat::WhtQ4, 0.9850),
                (ColdKvFormat::KVarN2Nested, 0.9900),
            ] {
                let cfg = TieredKvConfig::tiered(fmt, n_sink, hot_window);
                let mut layer = TieredKvLayer::alloc(&ctx, cfg, 2048, nh_kv, head_dim, 256).unwrap();
                assert!(layer.is_tiered());

                // Stream tokens in 200-token chunks into hot circular ring, calling on_kv_written + maybe_evict
                let mut pos = 0usize;
                while pos < total_seq {
                    let chunk = (total_seq - pos).min(200);
                    for dt in 0..chunk {
                        let p = pos + dt;
                        let h_slot = p % layer.hot_cap;
                        let src_off = p * kv_dim;
                        let dst_off = h_slot * kv_dim * 2;
                        unsafe {
                            stream
                                .htod_async(
                                    layer.hot_k.at(dst_off),
                                    k_all[src_off..src_off + kv_dim].as_ptr() as *const u8,
                                    kv_dim * 2,
                                )
                                .unwrap();
                            stream
                                .htod_async(
                                    layer.hot_v.at(dst_off),
                                    v_all[src_off..src_off + kv_dim].as_ptr() as *const u8,
                                    kv_dim * 2,
                                )
                                .unwrap();
                        }
                    }
                    layer.on_kv_written(&kernels, &stream, pos, chunk).unwrap();
                    pos += chunk;
                    layer.maybe_evict(&kernels, &stream, pos).unwrap();
                }
                assert_eq!(layer.cold_end(), cold_end);
                assert_eq!(layer.cold_len(), cold_end - n_sink);

                // Run 4-row-tiled split-K cold+sink attention (forcing non-TC path via device ctrl_ptr!)
                // so `rows = 35` genuinely exercises the 4-row remainder AND KVarN2 selective refinement!
                let n_splits = 4usize;
                let d_ctrl = ctx.alloc_device(16).unwrap();
                let ctrl_words = [
                    total_seq as i32,
                    layer.cold_len() as i32,
                    layer.cold_end() as i32,
                    n_sink as i32,
                ];
                unsafe {
                    stream
                        .htod_async(d_ctrl.ptr(), ctrl_words.as_ptr() as *const u8, 16)
                        .unwrap();
                }
                let d_pm = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
                let d_pl = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
                let d_po = ctx.alloc_device(rows * nh_q * n_splits * head_dim * 4).unwrap();
                let d_om = ctx.alloc_device(rows * nh_q * 4).unwrap();
                let d_ol = ctx.alloc_device(rows * nh_q * 4).unwrap();
                let d_oo = ctx.alloc_device(rows * nh_q * head_dim * 4).unwrap();

                layer
                    .attend_cold_splitk_ctrl(
                        &kernels,
                        &stream,
                        d_q.ptr(),
                        nh_q * head_dim,
                        d_pm.ptr(),
                        d_pl.ptr(),
                        d_po.ptr(),
                        rows,
                        nh_q,
                        n_splits,
                        n_splits,
                        scale,
                        d_ctrl.ptr(),
                    )
                    .unwrap();
                kernels
                    .reduce_splits(
                        &stream,
                        d_pm.ptr(),
                        d_pl.ptr(),
                        d_po.ptr(),
                        d_om.ptr(),
                        d_ol.ptr(),
                        d_oo.ptr(),
                        rows,
                        nh_q,
                        n_splits,
                        head_dim,
                    )
                    .unwrap();

                let mut h_ol = vec![0.0f32; rows * nh_q];
                let mut h_oo = vec![0.0f32; rows * nh_q * head_dim];
                unsafe {
                    stream.dtoh_async(h_ol.as_mut_ptr() as *mut u8, d_ol.ptr(), h_ol.len() * 4).unwrap();
                    stream.dtoh_async(h_oo.as_mut_ptr() as *mut u8, d_oo.ptr(), h_oo.len() * 4).unwrap();
                }
                stream.synchronize().unwrap();

                let mut got_out = vec![0.0f32; rows * nh_q * head_dim];
                for rh in 0..(rows * nh_q) {
                    let inv_l = 1.0 / h_ol[rh];
                    for d in 0..head_dim {
                        got_out[rh * head_dim + d] = h_oo[rh * head_dim + d] * inv_l;
                    }
                }
                let cs = cos_sim(&got_out, &ref_out);
                println!("[RTX 3090 TieredKV D={head_dim:3} fmt={:>4} splitK] cos_sim={cs:.6}", fmt.as_str());
                assert!(cs >= min_cos, "D={head_dim} fmt={fmt:?} splitK cos_sim={cs} < {min_cos}");

                // Also verify the Ampere sm_86 Tensor Core prefill kernel (`n_cold_splits=1, total_splits=1, rows=35`)!
                layer
                    .attend_cold_splitk(
                        &kernels,
                        &stream,
                        d_q.ptr(),
                        nh_q * head_dim,
                        d_om.ptr(),
                        d_ol.ptr(),
                        d_oo.ptr(),
                        rows,
                        nh_q,
                        1,
                        1,
                        scale,
                    )
                    .unwrap();
                let mut h_tcl = vec![0.0f32; rows * nh_q];
                let mut h_tco = vec![0.0f32; rows * nh_q * head_dim];
                unsafe {
                    stream.dtoh_async(h_tcl.as_mut_ptr() as *mut u8, d_ol.ptr(), h_tcl.len() * 4).unwrap();
                    stream.dtoh_async(h_tco.as_mut_ptr() as *mut u8, d_oo.ptr(), h_tco.len() * 4).unwrap();
                }
                stream.synchronize().unwrap();
                let mut got_tc = vec![0.0f32; rows * nh_q * head_dim];
                for rh in 0..(rows * nh_q) {
                    let inv_l = 1.0 / h_tcl[rh];
                    for d in 0..head_dim {
                        got_tc[rh * head_dim + d] = h_tco[rh * head_dim + d] * inv_l;
                    }
                }
                let cs_tc = cos_sim(&got_tc, &ref_out);
                let cs_vs_split = cos_sim(&got_tc, &got_out);
                println!(
                    "[RTX 3090 TieredKV D={head_dim:3} fmt={:>6} TC    ] cos_sim={cs_tc:.6} (vs splitK={cs_vs_split:.6})",
                    fmt.as_str()
                );
                assert!(cs_tc >= min_cos, "D={head_dim} fmt={fmt:?} TC cos_sim={cs_tc} < {min_cos}");
                let min_vs_split = if fmt == ColdKvFormat::KVarN2Nested { 0.9900 } else { 0.9995 };
                assert!(cs_vs_split >= min_vs_split, "D={head_dim} fmt={fmt:?} TC vs splitK={cs_vs_split}");

                // Verify snapshot -> reset -> restore produces bit-exact output!
                let snap = layer.snapshot(&stream, total_seq).unwrap();
                stream.synchronize().unwrap();
                let mut layer2 = TieredKvLayer::alloc(&ctx, cfg, 2048, nh_kv, head_dim, 256).unwrap();
                layer2.restore(&stream, &snap, total_seq).unwrap();
                layer2
                    .attend_cold_splitk_ctrl(
                        &kernels,
                        &stream,
                        d_q.ptr(),
                        nh_q * head_dim,
                        d_pm.ptr(),
                        d_pl.ptr(),
                        d_po.ptr(),
                        rows,
                        nh_q,
                        n_splits,
                        n_splits,
                        scale,
                        d_ctrl.ptr(),
                    )
                    .unwrap();
                kernels
                    .reduce_splits(
                        &stream,
                        d_pm.ptr(),
                        d_pl.ptr(),
                        d_po.ptr(),
                        d_om.ptr(),
                        d_ol.ptr(),
                        d_oo.ptr(),
                        rows,
                        nh_q,
                        n_splits,
                        head_dim,
                    )
                    .unwrap();
                let mut h_oo2 = vec![0.0f32; rows * nh_q * head_dim];
                unsafe {
                    stream.dtoh_async(h_oo2.as_mut_ptr() as *mut u8, d_oo.ptr(), h_oo2.len() * 4).unwrap();
                }
                stream.synchronize().unwrap();
                assert_eq!(h_oo, h_oo2, "snapshot/restore mismatch for D={head_dim} {fmt:?}");
            }
        }
    }

    #[test]
    fn gpu_tiered_kv_restore_rejects_mismatched_snapshot_without_mutating_state() {
        let ctx = CudaContext::new(0).expect("CUDA RTX 3090 required");
        let stream = ctx.stream().unwrap();
        let cfg = TieredKvConfig::tiered(ColdKvFormat::WhtQ4, 64, 256);
        let mut layer = TieredKvLayer::alloc(&ctx, cfg, 1024, 2, 128, 32).unwrap();
        assert!(layer.is_tiered());

        // 1. Oversized hot_k rejected cleanly
        let mut bad = TieredKvSnapshot {
            cold_end: 192,
            hot_k: vec![0u8; layer.hot_k.len() + 512],
            hot_v: vec![0u8; layer.hot_v.len() + 512],
            sink_k: vec![0u8; 64 * 2 * 128 * 2],
            sink_v: vec![0u8; 64 * 2 * 128 * 2],
            cold_k_q: vec![0u8; 128 * 2 * 64],
            cold_k_s: vec![0u8; 128 * 2 * 16],
            cold_v_q: vec![0u8; 128 * 2 * 64],
            cold_v_s: vec![0u8; 128 * 2 * 16],
            cold_k_ref: Vec::new(),
            cold_v_ref: Vec::new(),
        };
        assert!(layer.restore(&stream, &bad, 400).is_err());
        assert_eq!(layer.cold_end(), 0);

        // 2. Truncated cold_k_q for cold_end=192 rejected cleanly
        bad.hot_k.resize(layer.hot_k.len(), 0);
        bad.hot_v.resize(layer.hot_v.len(), 0);
        bad.cold_k_q.pop();
        assert!(layer.restore(&stream, &bad, 400).is_err());
        assert_eq!(layer.cold_end(), 0);

        // 3. Overflowing cold_end and uncovered pos rejected cleanly without arithmetic overflow
        bad.cold_k_q.push(0);
        let mut overflow_snap = bad.clone();
        overflow_snap.cold_end = usize::MAX;
        assert!(layer.restore(&stream, &overflow_snap, usize::MAX).is_err());
        assert_eq!(layer.cold_end(), 0);
        // Uncovered hot span: pos - cold_end > hot_cap
        assert!(layer.restore(&stream, &bad, 192 + layer.hot_cap + 1).is_err());
        assert_eq!(layer.cold_end(), 0);
        // Truncated pre-eviction hot_k for claimed pos=128 rejected cleanly
        let short_pre = TieredKvSnapshot {
            cold_end: 0,
            hot_k: vec![0u8; 32 * 2 * 128 * 2],
            hot_v: vec![0u8; 32 * 2 * 128 * 2],
            sink_k: vec![0u8; 32 * 2 * 128 * 2],
            sink_v: vec![0u8; 32 * 2 * 128 * 2],
            cold_k_q: Vec::new(),
            cold_k_s: Vec::new(),
            cold_v_q: Vec::new(),
            cold_v_s: Vec::new(),
            cold_k_ref: Vec::new(),
            cold_v_ref: Vec::new(),
        };
        assert!(layer.restore(&stream, &short_pre, 128).is_err());
        assert_eq!(layer.cold_end(), 0);

        // 4. Tiered snapshot rejected by uniform BF16 layer; truncated BF16 snapshot rejected too
        let mut bf16_layer = TieredKvLayer::alloc(&ctx, TieredKvConfig::bf16(), 256, 2, 128, 32).unwrap();
        assert!(bf16_layer.restore(&stream, &bad, 200).is_err());
        assert_eq!(bf16_layer.cold_end(), 0);
        let short_bf16 = TieredKvSnapshot {
            cold_end: 0,
            hot_k: vec![0u8; 16 * 2 * 128 * 2],
            hot_v: vec![0u8; 16 * 2 * 128 * 2],
            sink_k: Vec::new(),
            sink_v: Vec::new(),
            cold_k_q: Vec::new(),
            cold_k_s: Vec::new(),
            cold_v_q: Vec::new(),
            cold_v_s: Vec::new(),
            cold_k_ref: Vec::new(),
            cold_v_ref: Vec::new(),
        };
        assert!(bf16_layer.restore(&stream, &short_bf16, 64).is_err());

        // 5. KVarN2Nested rejects missing or mismatched refinement blobs without mutating state
        let mut kn2 = TieredKvLayer::alloc(
            &ctx,
            TieredKvConfig::tiered(ColdKvFormat::KVarN2Nested, 64, 256),
            1024,
            2,
            128,
            32,
        )
        .unwrap();
        let kn2_missing_ref = TieredKvSnapshot {
            cold_end: 192,
            hot_k: vec![0u8; kn2.hot_k.len()],
            hot_v: vec![0u8; kn2.hot_v.len()],
            sink_k: vec![0u8; 64 * 2 * 128 * 2],
            sink_v: vec![0u8; 64 * 2 * 128 * 2],
            cold_k_q: vec![0u8; 128 * 2 * 32],
            cold_k_s: vec![0u8; 128 * 2 * 8],
            cold_v_q: vec![0u8; 128 * 2 * 32],
            cold_v_s: vec![0u8; 128 * 2 * 8],
            cold_k_ref: Vec::new(),
            cold_v_ref: Vec::new(),
        };
        assert!(kn2.restore(&stream, &kn2_missing_ref, 400).is_err());
        assert_eq!(kn2.cold_end(), 0);
        // WhtQ4 layer rejects unexpected refinement blobs
        let mut wht_with_ref = bad.clone();
        wht_with_ref.cold_k_ref = vec![0u8; 16];
        wht_with_ref.cold_v_ref = vec![0u8; 16];
        assert!(layer.restore(&stream, &wht_with_ref, 400).is_err());
        assert_eq!(layer.cold_end(), 0);
    }

    #[test]
    fn gpu_tiered_kv_snapshot_never_leaks_previous_request_slots_after_reset() {
        let ctx = CudaContext::new(0).expect("CUDA RTX 3090 required");
        let stream = ctx.stream().unwrap();
        let kernels = TieredKvKernels::load(&ctx).unwrap();
        let nh_kv = 2usize;
        let head_dim = 128usize;
        let row_bytes = nh_kv * head_dim * 2;
        let cfg = TieredKvConfig::tiered(ColdKvFormat::WhtQ4, 64, 256); // flush_block=128
        let mut layer = TieredKvLayer::alloc(&ctx, cfg, 2048, nh_kv, head_dim, 64).unwrap();
        assert_eq!(layer.hot_cap, 64 + 256 + 128 + 64);

        // Pre-fill entire GPU hot ring with sentinel 0xAA from a "previous request"
        let sentinel = vec![0xAAu8; layer.hot_cap * row_bytes];
        unsafe {
            stream.htod_async(layer.hot_k.ptr(), sentinel.as_ptr(), sentinel.len()).unwrap();
            stream.htod_async(layer.hot_v.ptr(), sentinel.as_ptr(), sentinel.len()).unwrap();
        }
        stream.synchronize().unwrap();

        // Reset and run both a non-wrapping post-eviction sequence (cur_pos=460, cold_end=192)
        // and a wrapping post-eviction sequence (cur_pos=720, cold_end=448 -> wraps past hot_cap=512).
        for cur_pos in [460usize, 720usize] {
            layer.reset();
            unsafe {
                stream.htod_async(layer.hot_k.ptr(), sentinel.as_ptr(), sentinel.len()).unwrap();
                stream.htod_async(layer.hot_v.ptr(), sentinel.as_ptr(), sentinel.len()).unwrap();
            }
            let cur_row = vec![0x55u8; row_bytes];
            let mut pos = 0usize;
            while pos < cur_pos {
                let step = (cur_pos - pos).min(32);
                for r in 0..step {
                    let slot = (pos + r) % layer.hot_cap;
                    unsafe {
                        stream.htod_async(layer.hot_k.at(slot * row_bytes), cur_row.as_ptr(), row_bytes).unwrap();
                        stream.htod_async(layer.hot_v.at(slot * row_bytes), cur_row.as_ptr(), row_bytes).unwrap();
                    }
                }
                layer.on_kv_written(&kernels, &stream, pos, step).unwrap();
                pos += step;
                layer.maybe_evict(&kernels, &stream, pos).unwrap();
            }
            assert!(layer.cold_end() > 0);
            let snap = layer.snapshot(&stream, cur_pos).unwrap();
            stream.synchronize().unwrap();
            let mut is_live = vec![false; layer.hot_cap];
            for p in layer.cold_end()..cur_pos {
                is_live[p % layer.hot_cap] = true;
            }
            for slot in 0..layer.hot_cap {
                let k_slice = &snap.hot_k[slot * row_bytes..(slot + 1) * row_bytes];
                let v_slice = &snap.hot_v[slot * row_bytes..(slot + 1) * row_bytes];
                if is_live[slot] {
                    assert!(k_slice.iter().all(|&b| b == 0x55), "live slot {slot} corrupted");
                    assert!(v_slice.iter().all(|&b| b == 0x55), "live slot {slot} corrupted");
                } else {
                    assert!(k_slice.iter().all(|&b| b == 0x00), "unused slot {slot} leaked stale bytes!");
                    assert!(v_slice.iter().all(|&b| b == 0x00), "unused slot {slot} leaked stale bytes!");
                }
            }
        }

        // Verify next_eviction_boundary matches exact eviction thresholds (64+256+128=448, +128=576...)
        assert_eq!(layer.next_eviction_boundary(0), Some(448));
        assert_eq!(layer.next_eviction_boundary(447), Some(448));
        assert_eq!(layer.next_eviction_boundary(448), Some(576));
        assert_eq!(layer.next_eviction_boundary(575), Some(576));
        assert_eq!(layer.next_eviction_boundary(576), Some(704));
        let bf16 = TieredKvLayer::alloc(&ctx, TieredKvConfig::bf16(), 256, 2, 128, 32).unwrap();
        assert_eq!(bf16.next_eviction_boundary(0), None);
    }

    #[test]
    fn gpu_tiered_kv_kvarn2_vram_savings_needle_refinement_and_rescan_safety() {
        let ctx = CudaContext::new(0).expect("CUDA RTX 3090 required");
        let stream = ctx.stream().unwrap();
        let kernels = TieredKvKernels::load(&ctx).unwrap();

        // 1. Verify exact 2.00x cold VRAM reduction vs WhtQ4 (2.50 bpw vs 5.00 bpw) and 6.40x vs BF16.
        for &d in &[64usize, 128, 256] {
            let b_bf16 = TieredKvConfig::cold_bytes_per_kv_head(ColdKvFormat::Bf16, d);
            let b_q4 = TieredKvConfig::cold_bytes_per_kv_head(ColdKvFormat::WhtQ4, d);
            let b_n2 = TieredKvConfig::cold_bytes_per_kv_head(ColdKvFormat::KVarN2Nested, d);
            assert_eq!(b_n2 * 2, b_q4, "KVarN2Nested cold VRAM must be exactly 2.00x smaller than WhtQ4 (D={d})");
            assert_eq!(b_n2 * 32, b_bf16 * 5, "KVarN2Nested cold VRAM must be exact 2.50 bpw = 5/32 of BF16 (D={d})");

            let cfg_q4 = TieredKvConfig::tiered(ColdKvFormat::WhtQ4, 64, 256);
            let cfg_n2 = TieredKvConfig::tiered(ColdKvFormat::KVarN2Nested, 64, 256);
            let l_q4 = TieredKvLayer::alloc(&ctx, cfg_q4, 4096, 4, d, 128).unwrap();
            let l_n2 = TieredKvLayer::alloc(&ctx, cfg_n2, 4096, 4, d, 128).unwrap();
            assert_eq!(l_q4.host_ref_bytes(), 0);
            assert_eq!(l_n2.host_ref_bytes(), 2 * (4096 - 64) * 4 * (d / 2));
            let expected_saved = (4096 - 64) * 4 * (b_q4 - b_n2);
            assert_eq!(l_q4.vram_bytes() - l_n2.vram_bytes(), expected_saved);
            assert_eq!(
                l_n2.vram_bytes(),
                cfg_n2.estimate_layer_vram_bytes(4096, 4, d, 128)
            );
        }

        // Verify zero-sink VRAM estimate matches allocation exactly (n_sink.max(1) sink row).
        let cfg_zero_sink = TieredKvConfig::tiered(ColdKvFormat::KVarN2Nested, 0, 256);
        let l_zero_sink = TieredKvLayer::alloc(&ctx, cfg_zero_sink, 1024, 1, 64, 64).unwrap();
        assert_eq!(
            l_zero_sink.vram_bytes(),
            cfg_zero_sink.estimate_layer_vram_bytes(1024, 1, 64, 64)
        );
        assert_eq!(l_zero_sink.host_ref_bytes(), 2 * 1024 * 32);

        // 2. Needle-in-a-haystack (cold_len = 1024, sharp needle at cold token 577) across D in {64, 128, 256}:
        //    Verify StrataFlux-KV +4b delta refinement beats raw 2-bit VRAM-only scan and hits cos_sim >= 0.995.
        let mut rng = 0x57A7_AF10_0000_2026u64;
        for &head_dim in &[64usize, 128, 256] {
            let nh_kv = 2usize;
            let nh_q = 4usize;
            let n_sink = 64usize;
            let hot_window = 256usize;
            let total_seq = 1344usize; // 64 sinks + 1024 cold + 256 hot
            let cold_end = 1088usize;
            let needle_pos = n_sink + 577; // odd token inside cold archive!
            let rows = 3usize;
            let scale = (head_dim as f32).powf(-0.5);
            let kv_dim = nh_kv * head_dim;

            let mut k_all = vec![0u16; total_seq * kv_dim];
            let mut v_all = vec![0u16; total_seq * kv_dim];
            let mut needle_key = vec![0.0f32; head_dim];
            let mut needle_val = vec![0.0f32; head_dim];
            for d in 0..head_dim {
                needle_key[d] = if d % 3 == 0 { 2.4 } else { -1.1 };
                needle_val[d] = ((d as f32) * 0.13).sin() * 2.5;
            }
            for t in 0..total_seq {
                for kh in 0..nh_kv {
                    for d in 0..head_dim {
                        let (kv, vv) = if t == needle_pos {
                            (needle_key[d], needle_val[d])
                        } else {
                            let mut a = lcg(&mut rng) * 0.55;
                            let b = lcg(&mut rng) * 0.55;
                            if d == 5 || d == 29 {
                                a *= 6.0;
                            }
                            (a, b)
                        };
                        k_all[(t * nh_kv + kh) * head_dim + d] = f32_to_bf16(kv);
                        v_all[(t * nh_kv + kh) * head_dim + d] = f32_to_bf16(vv);
                    }
                }
            }
            // Row 0: normal needle query; Row 1: adversarial huge-norm query (stresses cancellation guard);
            // Row 2: uniform diffuse query.
            let mut q_all = vec![0u16; rows * nh_q * head_dim];
            for r in 0..rows {
                for h in 0..nh_q {
                    for d in 0..head_dim {
                        let qv = match r {
                            0 => needle_key[d] * 1.4,
                            1 => needle_key[d] * 8.0 + lcg(&mut rng) * 4.0,
                            _ => lcg(&mut rng) * 0.8,
                        };
                        q_all[(r * nh_q + h) * head_dim + d] = f32_to_bf16(qv);
                    }
                }
            }

            let mut ref_out = vec![0.0f32; rows * nh_q * head_dim];
            for r in 0..rows {
                for h in 0..nh_q {
                    let kh = h / (nh_q / nh_kv);
                    let mut scores = vec![0.0f64; cold_end];
                    let mut max_s = f64::NEG_INFINITY;
                    for t in 0..cold_end {
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            let qv = bf16_to_f32(q_all[(r * nh_q + h) * head_dim + d]) as f64;
                            let kv = bf16_to_f32(k_all[(t * nh_kv + kh) * head_dim + d]) as f64;
                            dot += qv * kv;
                        }
                        let s = dot * (scale as f64);
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; head_dim];
                    for t in 0..cold_end {
                        let p = (scores[t] - max_s).exp();
                        l += p;
                        for d in 0..head_dim {
                            let vv = bf16_to_f32(v_all[(t * nh_kv + kh) * head_dim + d]) as f64;
                            acc[d] += p * vv;
                        }
                    }
                    for d in 0..head_dim {
                        ref_out[(r * nh_q + h) * head_dim + d] = (acc[d] / l) as f32;
                    }
                }
            }

            let cfg = TieredKvConfig::tiered(ColdKvFormat::KVarN2Nested, n_sink, hot_window);
            let mut layer = TieredKvLayer::alloc(&ctx, cfg, 2048, nh_kv, head_dim, 256).unwrap();
            let mut pos = 0usize;
            while pos < total_seq {
                let chunk = (total_seq - pos).min(192);
                for dt in 0..chunk {
                    let p = pos + dt;
                    let h_slot = p % layer.hot_cap;
                    unsafe {
                        stream.htod_async(
                            layer.hot_k.at(h_slot * kv_dim * 2),
                            k_all[p * kv_dim..(p + 1) * kv_dim].as_ptr() as *const u8,
                            kv_dim * 2,
                        ).unwrap();
                        stream.htod_async(
                            layer.hot_v.at(h_slot * kv_dim * 2),
                            v_all[p * kv_dim..(p + 1) * kv_dim].as_ptr() as *const u8,
                            kv_dim * 2,
                        ).unwrap();
                    }
                }
                layer.on_kv_written(&kernels, &stream, pos, chunk).unwrap();
                pos += chunk;
                layer.maybe_evict(&kernels, &stream, pos).unwrap();
            }
            assert_eq!(layer.cold_end(), cold_end);

            let d_q = ctx.alloc_device(q_all.len() * 2).unwrap();
            unsafe {
                stream.htod_async(d_q.ptr(), q_all.as_ptr() as *const u8, q_all.len() * 2).unwrap();
            }
            let n_splits = 4usize;
            let d_pm = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
            let d_pl = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
            let d_po = ctx.alloc_device(rows * nh_q * n_splits * head_dim * 4).unwrap();
            let d_om = ctx.alloc_device(rows * nh_q * 4).unwrap();
            let d_ol = ctx.alloc_device(rows * nh_q * 4).unwrap();
            let d_oo = ctx.alloc_device(rows * nh_q * head_dim * 4).unwrap();

            // Run refined StrataFlux-KV (with +4b pinned RAM)
            layer.attend_cold_splitk(
                &kernels, &stream, d_q.ptr(), nh_q * head_dim,
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                rows, nh_q, n_splits, n_splits, scale,
            ).unwrap();
            kernels.reduce_splits(
                &stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                d_om.ptr(), d_ol.ptr(), d_oo.ptr(), rows, nh_q, n_splits, head_dim,
            ).unwrap();
            let mut h_ol = vec![0.0f32; rows * nh_q];
            let mut h_oo = vec![0.0f32; rows * nh_q * head_dim];
            unsafe {
                stream.dtoh_async(h_ol.as_mut_ptr() as *mut u8, d_ol.ptr(), h_ol.len() * 4).unwrap();
                stream.dtoh_async(h_oo.as_mut_ptr() as *mut u8, d_oo.ptr(), h_oo.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();
            let mut got_refined = vec![0.0f32; rows * nh_q * head_dim];
            for rh in 0..(rows * nh_q) {
                assert!(h_ol[rh].is_finite() && h_ol[rh] > 0.0, "non-finite/zero l at rh={rh}");
                for d in 0..head_dim {
                    let v = h_oo[rh * head_dim + d] / h_ol[rh];
                    assert!(v.is_finite(), "non-finite output at rh={rh} d={d}");
                    got_refined[rh * head_dim + d] = v;
                }
            }

            // Also run raw 2-bit only (`cold_k_ref = 0, cold_v_ref = 0`) to prove refinement improves accuracy!
            let cold = layer.cold.as_ref().unwrap();
            kernels.attend_cold_splitk_ctrl_with_ref(
                &stream, ColdKvFormat::KVarN2Nested, head_dim,
                d_q.ptr(), nh_q * head_dim,
                layer.sink_ptrs().0, layer.sink_ptrs().1,
                cold.cold_k_q.ptr(), cold.cold_k_s.ptr(),
                cold.cold_v_q.ptr(), cold.cold_v_s.ptr(),
                0, 0,
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                rows, nh_q, nh_kv, n_sink, layer.cold_len(), n_splits, n_splits, scale, 0,
            ).unwrap();
            kernels.reduce_splits(
                &stream, d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                d_om.ptr(), d_ol.ptr(), d_oo.ptr(), rows, nh_q, n_splits, head_dim,
            ).unwrap();
            unsafe {
                stream.dtoh_async(h_ol.as_mut_ptr() as *mut u8, d_ol.ptr(), h_ol.len() * 4).unwrap();
                stream.dtoh_async(h_oo.as_mut_ptr() as *mut u8, d_oo.ptr(), h_oo.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();
            let mut got_2b = vec![0.0f32; rows * nh_q * head_dim];
            for rh in 0..(rows * nh_q) {
                for d in 0..head_dim {
                    got_2b[rh * head_dim + d] = h_oo[rh * head_dim + d] / h_ol[rh];
                }
            }

            let needle_slice = 0..(nh_q * head_dim);
            let cs_needle_2b = cos_sim(&got_2b[needle_slice.clone()], &ref_out[needle_slice.clone()]);
            let cs_needle_ref = cos_sim(&got_refined[needle_slice.clone()], &ref_out[needle_slice.clone()]);
            let adv_slice = (nh_q * head_dim)..(2 * nh_q * head_dim);
            let cs_adv_ref = cos_sim(&got_refined[adv_slice.clone()], &ref_out[adv_slice.clone()]);
            println!(
                "[RTX 3090 StrataFlux-KV D={head_dim:3}] needle 2b={cs_needle_2b:.6} -> +4b={cs_needle_ref:.6}, adv={cs_adv_ref:.6}"
            );
            assert!(
                cs_needle_ref >= 0.9980 && cs_needle_ref > cs_needle_2b,
                "D={head_dim}: +4b refinement ({cs_needle_ref}) must beat 2b ({cs_needle_2b}) and hit >=0.998"
            );
            assert!(
                cs_adv_ref >= 0.9980,
                "D={head_dim}: adversarial high-norm query cos_sim={cs_adv_ref} < 0.998"
            );
        }
    }

    #[test]
    fn gpu_tiered_kv_kvarn2_false_positive_rescan_recovers_true_token() {
        // Construct a rotated false-positive token `fp_pos` whose 2-bit coarse score exceeds its
        // true 6-bit score by >30 nats (holding 100% of Pass-1 FP32 mass), while a second token
        // `true_pos` has a genuinely high score (+18) with distinct value vector.
        // Without the exact rescan fallback, FP32 cancellation in `l_c - w_old` loses `true_pos`;
        // with it, `attend_cold_splitk_kvarn2` recovers `true_pos`'s value accurately.
        let ctx = CudaContext::new(0).expect("CUDA RTX 3090 required");
        let stream = ctx.stream().unwrap();
        let kernels = TieredKvKernels::load(&ctx).unwrap();

        let head_dim = 64usize;
        let nh_kv = 1usize;
        let nh_q = 1usize;
        let n_sink = 64usize;
        let hot_window = 256usize;
        let scale = (head_dim as f32).powf(-0.5);

        // Inverse RHT on CPU for D=64 so we can specify exact rotated vectors!
        let rht_sign = |i: usize| -> f32 {
            let mut h = (i as u32 + 1).wrapping_mul(0x9E3779B1u32);
            h ^= h >> 15;
            h = h.wrapping_mul(0x85EBCA6Bu32);
            h ^= h >> 13;
            if (h & 1) != 0 { -1.0 } else { 1.0 }
        };
        let rht_inv = |rot: &[f32; 64]| -> [f32; 64] {
            let mut x = *rot;
            let mut step = 1usize;
            while step < 64 {
                let mut i = 0;
                while i < 64 {
                    for j in 0..step {
                        let a = x[i + j];
                        let b = x[i + j + step];
                        x[i + j] = a + b;
                        x[i + j + step] = a - b;
                    }
                    i += step * 2;
                }
                step <<= 1;
            }
            for i in 0..64 {
                x[i] = x[i] * 0.125 * rht_sign(i);
            }
            x
        };

        // Rotated query: +2.0 on dims 2..64, 0 on dims 0..2.
        let mut q_rot = [2.0f32; 64];
        q_rot[0] = 0.0;
        q_rot[1] = 0.0;
        let q_unrot = rht_inv(&q_rot);

        // False-positive key: mn=-2.0 (dim 0), mx=+14.0 (dim 1), dims 2..64 sit at q6=16:
        //   2b scaled dot = 62 * 2.0 * 3.968 / 8 = +61.51
        //   6b scaled dot = 62 * 2.0 * 2.063 / 8 = +31.98 (delta = -29.53 nats -> triggers rescan!)
        let mut k_fp_rot = [2.0635f32; 64];
        k_fp_rot[0] = -2.0;
        k_fp_rot[1] = 14.0;
        let k_fp = rht_inv(&k_fp_rot);

        // True winning token (in same cold split, different 2-token group):
        //   both 2b and 6b score ~ +48.05 (drowned in Pass 1 by +61.51, wins after rescan!)
        let k_true = rht_inv(&[3.1f32; 64]);

        let v_fp = [-3.0f32; 64];
        let mut v_true = [0.0f32; 64];
        for d in 0..64 {
            v_true[d] = 1.5 + (d as f32) * 0.05;
        }
        let q_bf16: Vec<u16> = q_unrot.iter().map(|&x| f32_to_bf16(x)).collect();
        let d_q = ctx.alloc_device(head_dim * 2).unwrap();
        unsafe {
            stream.htod_async(d_q.ptr(), q_bf16.as_ptr() as *const u8, head_dim * 2).unwrap();
        }
        let d_pm = ctx.alloc_device(4).unwrap();
        let d_pl = ctx.alloc_device(4).unwrap();
        let d_po = ctx.alloc_device(head_dim * 4).unwrap();

        // Case A: cold_len = 128 (`n_ref = 1`, true_pos recovered at 2-bit -> cos_sim > 0.92 vs v_fp = -0.97)
        // Case B: cold_len = 384 (`n_ref = 2`, both fp_pos and true_pos refined -> cos_sim > 0.9995, max_err < 0.30)
        for &(cold_len, min_cos, max_allowed_err) in &[(128usize, 0.92f64, 4.0f32), (384usize, 0.9995f64, 0.30f32)] {
            let total_seq = n_sink + cold_len + hot_window + 64;
            let fp_pos = n_sink + 10;
            let true_pos = n_sink + 40;
            let mut k_all = vec![0u16; total_seq * head_dim];
            let mut v_all = vec![0u16; total_seq * head_dim];
            for t in 0..total_seq {
                for d in 0..head_dim {
                    let (kv, vv) = if t == fp_pos {
                        (k_fp[d], v_fp[d])
                    } else if t == true_pos {
                        (k_true[d], v_true[d])
                    } else {
                        (0.0, 0.0)
                    };
                    k_all[t * head_dim + d] = f32_to_bf16(kv);
                    v_all[t * head_dim + d] = f32_to_bf16(vv);
                }
            }

            let cfg = TieredKvConfig::tiered(ColdKvFormat::KVarN2Nested, n_sink, hot_window);
            let mut layer = TieredKvLayer::alloc(&ctx, cfg, 1024, nh_kv, head_dim, 128).unwrap();
            let mut pos = 0usize;
            while pos < total_seq {
                let chunk = (total_seq - pos).min(128);
                for dt in 0..chunk {
                    let p = pos + dt;
                    let h_slot = p % layer.hot_cap;
                    unsafe {
                        stream.htod_async(
                            layer.hot_k.at(h_slot * head_dim * 2),
                            k_all[p * head_dim..(p + 1) * head_dim].as_ptr() as *const u8,
                            head_dim * 2,
                        ).unwrap();
                        stream.htod_async(
                            layer.hot_v.at(h_slot * head_dim * 2),
                            v_all[p * head_dim..(p + 1) * head_dim].as_ptr() as *const u8,
                            head_dim * 2,
                        ).unwrap();
                    }
                }
                layer.on_kv_written(&kernels, &stream, pos, chunk).unwrap();
                pos += chunk;
                layer.maybe_evict(&kernels, &stream, pos).unwrap();
            }
            assert_eq!(layer.cold_end(), n_sink + cold_len);

            layer.attend_cold_splitk(
                &kernels, &stream, d_q.ptr(), head_dim,
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                1, nh_q, 1, 1, scale,
            ).unwrap();
            let mut h_m = [0.0f32; 1];
            let mut h_l = [0.0f32; 1];
            let mut h_o = [0.0f32; 64];
            unsafe {
                stream.dtoh_async(h_m.as_mut_ptr() as *mut u8, d_pm.ptr(), 4).unwrap();
                stream.dtoh_async(h_l.as_mut_ptr() as *mut u8, d_pl.ptr(), 4).unwrap();
                stream.dtoh_async(h_o.as_mut_ptr() as *mut u8, d_po.ptr(), head_dim * 4).unwrap();
            }
            stream.synchronize().unwrap();
            assert!(h_l[0].is_finite() && h_l[0] > 0.0, "cold_len={cold_len} l={}", h_l[0]);
            assert!(
                h_m[0] > 45.0 && h_m[0] < 52.0,
                "cold_len={cold_len}: expected true_pos m≈48.05 after rescan, got {}",
                h_m[0]
            );
            let got: Vec<f32> = h_o.iter().map(|&x| x / h_l[0]).collect();
            let cs_true = cos_sim(&got, &v_true);
            let max_err = got.iter().zip(v_true.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!(
                "[RTX 3090 StrataFlux-KV rescan cold_len={cold_len}] m={:.2} l={:.4} cos_sim(v_true)={cs_true:.6} max_err={max_err:.5}",
                h_m[0], h_l[0]
            );
            assert!(
                cs_true >= min_cos && max_err <= max_allowed_err,
                "cold_len={cold_len}: rescan failed to recover true_pos: cos={cs_true} max_err={max_err}"
            );
        }

        // Case C: Two dominant false positives in the SAME 2-token refinement group (`fp0` and `fp1`),
        // with `n_sink = 0`, `n_splits = 1`:
        //   - cold_len = 128: coarse logits ≈ [61.52, 52.44, 38.75] -> refined ≈ [32.00, 27.19, 38.75].
        //   - cold_len = 4096: coarse logits ≈ [61.52, 52.44, 52.50] -> after removing both FPs,
        //     surviving `l_c ≈ 1.22e-4` escapes a `1e-4` cutoff but is caught by `l_c < 1.0f`.
        let k_fp1 = k_fp.map(|x| x * 0.854);
        let k_true_128 = rht_inv(&[2.5f32; 64]);   // 62 * 2 * 2.5 / 8 = 38.75
        let k_true_4096 = rht_inv(&[3.387f32; 64]); // 62 * 2 * 3.387 / 8 = 52.50 (exp(52.50 - 61.52) ≈ 1.22e-4)
        let v_true_c = rht_inv(&[8.0f32; 64]); // constant in rotated domain -> exact in 2-bit & 6-bit!
        for &(cold_len_c, k_true_vec, m_lo, m_hi) in &[
            (128usize, &k_true_128, 36.0f32, 41.0f32),
            (4096usize, &k_true_4096, 50.0f32, 55.0f32),
        ] {
            let total_c = cold_len_c + hot_window + 64;
            let mut kc = vec![0u16; total_c * head_dim];
            let mut vc = vec![0u16; total_c * head_dim];
            for t in 0..total_c {
                for d in 0..head_dim {
                    let (kv, vv) = if t == 10 {
                        (k_fp[d], v_fp[d])
                    } else if t == 11 {
                        (k_fp1[d], v_fp[d])
                    } else if t == 40 {
                        (k_true_vec[d], v_true_c[d])
                    } else {
                        (0.0, 0.0)
                    };
                    kc[t * head_dim + d] = f32_to_bf16(kv);
                    vc[t * head_dim + d] = f32_to_bf16(vv);
                }
            }
            let cfg_c = TieredKvConfig::tiered(ColdKvFormat::KVarN2Nested, 0, hot_window);
            let mut layer_c = TieredKvLayer::alloc(&ctx, cfg_c, total_c + 128, nh_kv, head_dim, 128).unwrap();
            let mut pos_c = 0usize;
            while pos_c < total_c {
                let chunk = (total_c - pos_c).min(128);
                for dt in 0..chunk {
                    let p = pos_c + dt;
                    let h_slot = p % layer_c.hot_cap;
                    unsafe {
                        stream.htod_async(
                            layer_c.hot_k.at(h_slot * head_dim * 2),
                            kc[p * head_dim..(p + 1) * head_dim].as_ptr() as *const u8,
                            head_dim * 2,
                        ).unwrap();
                        stream.htod_async(
                            layer_c.hot_v.at(h_slot * head_dim * 2),
                            vc[p * head_dim..(p + 1) * head_dim].as_ptr() as *const u8,
                            head_dim * 2,
                        ).unwrap();
                    }
                }
                layer_c.on_kv_written(&kernels, &stream, pos_c, chunk).unwrap();
                pos_c += chunk;
                layer_c.maybe_evict(&kernels, &stream, pos_c).unwrap();
            }
            assert_eq!(layer_c.cold_end(), cold_len_c);
            layer_c.attend_cold_splitk(
                &kernels, &stream, d_q.ptr(), head_dim,
                d_pm.ptr(), d_pl.ptr(), d_po.ptr(),
                1, nh_q, 1, 1, scale,
            ).unwrap();
            let mut hm_c = [0.0f32; 1];
            let mut hl_c = [0.0f32; 1];
            let mut ho_c = [0.0f32; 64];
            unsafe {
                stream.dtoh_async(hm_c.as_mut_ptr() as *mut u8, d_pm.ptr(), 4).unwrap();
                stream.dtoh_async(hl_c.as_mut_ptr() as *mut u8, d_pl.ptr(), 4).unwrap();
                stream.dtoh_async(ho_c.as_mut_ptr() as *mut u8, d_po.ptr(), head_dim * 4).unwrap();
            }
            stream.synchronize().unwrap();
            let got_c: Vec<f32> = ho_c.iter().map(|&x| x / hl_c[0]).collect();
            let cs_c = cos_sim(&got_c, &v_true_c);
            let max_err_c = got_c
                .iter()
                .zip(v_true_c.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!(
                "[RTX 3090 StrataFlux-KV 2-FP rescan cold_len={cold_len_c}] m={:.2} l={:.4} cos_sim={cs_c:.6} max_err={max_err_c:.5}",
                hm_c[0], hl_c[0]
            );
            assert!(
                hm_c[0] > m_lo && hm_c[0] < m_hi,
                "2-FP rescan cold_len={cold_len_c} m={} outside [{m_lo},{m_hi}]",
                hm_c[0]
            );
            assert!(
                got_c.iter().all(|&v| v.is_finite()) && cs_c > 0.9995 && max_err_c < 0.30,
                "2-FP rescan cold_len={cold_len_c} failed to recover v_true_c: cos={cs_c} max_err={max_err_c}"
            );
        }
    }

    #[test]
    fn gpu_tiered_kv_restore_invalidates_frontier_on_partial_transfer_failure() {
        let ctx = CudaContext::new(0).expect("CUDA RTX 3090 required");
        let stream = ctx.stream().unwrap();
        let cfg = TieredKvConfig::tiered(ColdKvFormat::KVarN2Nested, 64, 256);
        let mut layer = TieredKvLayer::alloc(&ctx, cfg, 1024, 2, 128, 32).unwrap();

        let make_snap = |cold_len: usize, fill: u8| TieredKvSnapshot {
            cold_end: 64 + cold_len,
            hot_k: vec![fill; layer.hot_k.len()],
            hot_v: vec![fill; layer.hot_v.len()],
            sink_k: vec![fill; 64 * 2 * 128 * 2],
            sink_v: vec![fill; 64 * 2 * 128 * 2],
            cold_k_q: vec![fill; cold_len * 2 * 32],
            cold_k_s: vec![fill; cold_len * 2 * 8],
            cold_v_q: vec![fill; cold_len * 2 * 32],
            cold_v_s: vec![fill; cold_len * 2 * 8],
            cold_k_ref: vec![fill; cold_len * 2 * 64],
            cold_v_ref: vec![fill; cold_len * 2 * 64],
        };

        let snap_old = make_snap(128, 0x33);
        let snap_new = make_snap(256, 0x77);
        layer.restore(&stream, &snap_old, 400).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(layer.cold_end(), 192);

        // Inject a failure on the 6th copy (`cold_k_s`) while restoring `snap_new`.
        let mut call_idx = 0usize;
        let res = layer.restore_with_copy(&stream, &snap_new, 528, |dst, src, len| {
            call_idx += 1;
            if call_idx == 6 {
                return Err(CudaError {
                    op: "injected_htod_failure",
                    code: 700,
                    msg: "simulated partial restore failure".into(),
                });
            }
            unsafe { stream.htod_async(dst, src, len) }
        });
        assert!(res.is_err());
        assert_eq!(
            layer.cold_end(),
            0,
            "partial transfer failure must invalidate cold_end rather than exposing mixed state"
        );
        // Pinned host refinement buffers must not have been overwritten with `snap_new` (0x77).
        let cold = layer.cold.as_ref().unwrap();
        let kr = &cold.cold_k_ref.as_ref().unwrap().0;
        assert!(
            kr.as_slice()[..snap_old.cold_k_ref.len()]
                .iter()
                .all(|&b| b == 0x33),
            "pinned ref plane was mutated despite failed GPU transfer"
        );
    }

    #[test]
    fn gpu_akv_drop_and_repos_bf16_f16_exact_rope_parity() {
        let ctx = CudaContext::new(0).expect("CUDA RTX 3090 required");
        let stream = ctx.stream().unwrap();
        let kernels = TieredKvKernels::load(&ctx).unwrap();

        fn f32_to_f16(v: f32) -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32;
            let mant = bits & 0x7fffff;
            if exp == 255 {
                return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
            }
            let h_exp = exp - 127 + 15;
            if h_exp >= 31 {
                return sign | 0x7c00;
            }
            if h_exp <= 0 {
                return sign;
            }
            let r = mant + 0x1000;
            if r >= 0x800000 {
                sign | (((h_exp + 1) as u16) << 10)
            } else {
                sign | ((h_exp as u16) << 10) | ((r >> 13) as u16)
            }
        }
        fn f16_to_f32(h: u16) -> f32 {
            let sign = ((h & 0x8000) as u32) << 16;
            let exp = ((h >> 10) & 0x1f) as i32;
            let mant = (h & 0x3ff) as u32;
            if exp == 0 {
                if mant == 0 {
                    return f32::from_bits(sign);
                }
                let mut m = mant;
                let mut e = -14i32;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
            }
            if exp == 31 {
                return f32::from_bits(sign | 0x7f800000 | (mant << 13));
            }
            f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
        }
        let apply_rope = |vec: &[f32], pos: usize, rope: AkvRopeParams| -> Vec<f32> {
            let mut out = vec.to_vec();
            if rope.rotary_dim == 0 {
                return out;
            }
            let half = rope.rotary_dim / 2;
            for p in 0..half {
                let inv_freq = rope.rope_theta.powf(-2.0 * (p as f64) / (rope.rotary_dim as f64));
                let angle = (pos as f64) * (rope.rope_scale as f64) * inv_freq;
                let (s, c) = angle.sin_cos();
                let (i0, i1) = if rope.interleaved {
                    (rope.rotary_start + 2 * p, rope.rotary_start + 2 * p + 1)
                } else {
                    (rope.rotary_start + p, rope.rotary_start + p + half)
                };
                let (x0, x1) = (vec[i0] as f64, vec[i1] as f64);
                out[i0] = (x0 * c - x1 * s) as f32;
                out[i1] = (x1 * c + x0 * s) as f32;
            }
            out
        };

        let mut rng = 0xA470_2610_2857_7001u64;
        let seq_len = 192usize;
        let nh_kv = 4usize;
        let head_dim = 128usize;
        // Include a tiny 3-token gap (`[10, 13)`) followed by a long segment to exercise multi-chunk
        // disjoint stepping (`step = gap.min(rem)`), plus unsorted & overlapping input intervals!
        let drop_ranges = [(110usize, 145usize), (10usize, 13usize), (140usize, 155usize)];
        let keep_positions: Vec<usize> = (0..seq_len)
            .filter(|&p| !(10..13).contains(&p) && !(110..155).contains(&p))
            .collect();
        let expected_new_len = keep_positions.len();
        assert_eq!(expected_new_len, seq_len - 3 - 45);

        let mut k_raw = vec![0.0f32; seq_len * nh_kv * head_dim];
        let mut v_raw = vec![0.0f32; seq_len * nh_kv * head_dim];
        for x in &mut k_raw {
            *x = lcg(&mut rng) * 1.5;
        }
        for x in &mut v_raw {
            *x = lcg(&mut rng) * 1.5;
        }

        let cases = [
            (KvHotDtype::Bf16, AkvRopeParams::standard(128, 1_000_000.0), 0.03f32),
            (KvHotDtype::Bf16, AkvRopeParams { rotary_start: 16, rotary_dim: 64, rope_theta: 10_000.0, rope_scale: 0.5, interleaved: true }, 0.03f32),
            (KvHotDtype::Bf16, AkvRopeParams::none(), 0.0f32),
            (KvHotDtype::Fp16, AkvRopeParams::standard(128, 1_000_000.0), 0.004f32),
            (KvHotDtype::Fp16, AkvRopeParams { rotary_start: 0, rotary_dim: 64, rope_theta: 500_000.0, rope_scale: 1.0, interleaved: true }, 0.004f32),
            (KvHotDtype::Fp16, AkvRopeParams::none(), 0.0f32),
        ];

        for (dtype, rope, max_k_tol) in cases {
            let mut k_init = vec![0u16; seq_len * nh_kv * head_dim];
            let mut v_init = vec![0u16; seq_len * nh_kv * head_dim];
            for t in 0..seq_len {
                for h in 0..nh_kv {
                    let base = (t * nh_kv + h) * head_dim;
                    let k_rot = apply_rope(&k_raw[base..base + head_dim], t, rope);
                    for d in 0..head_dim {
                        k_init[base + d] = match dtype {
                            KvHotDtype::Bf16 => f32_to_bf16(k_rot[d]),
                            KvHotDtype::Fp16 => f32_to_f16(k_rot[d]),
                        };
                        v_init[base + d] = match dtype {
                            KvHotDtype::Bf16 => f32_to_bf16(v_raw[base + d]),
                            KvHotDtype::Fp16 => f32_to_f16(v_raw[base + d]),
                        };
                    }
                }
            }

            let d_k = ctx.alloc_device(k_init.len() * 2).unwrap();
            let d_v = ctx.alloc_device(v_init.len() * 2).unwrap();
            unsafe {
                stream.htod_async(d_k.ptr(), k_init.as_ptr() as *const u8, k_init.len() * 2).unwrap();
                stream.htod_async(d_v.ptr(), v_init.as_ptr() as *const u8, v_init.len() * 2).unwrap();
            }

            let new_len = kernels
                .akv_drop_and_repos_raw(
                    &stream,
                    dtype,
                    d_k.ptr(),
                    d_v.ptr(),
                    0,
                    seq_len,
                    nh_kv,
                    head_dim,
                    seq_len,
                    &drop_ranges,
                    rope,
                )
                .unwrap();
            assert_eq!(new_len, expected_new_len);

            let mut k_out = vec![0u16; new_len * nh_kv * head_dim];
            let mut v_out = vec![0u16; new_len * nh_kv * head_dim];
            unsafe {
                stream.dtoh_async(k_out.as_mut_ptr() as *mut u8, d_k.ptr(), k_out.len() * 2).unwrap();
                stream.dtoh_async(v_out.as_mut_ptr() as *mut u8, d_v.ptr(), v_out.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();

            let mut max_k_err = 0.0f32;
            let mut k_got_f = Vec::with_capacity(k_out.len());
            let mut k_exp_f = Vec::with_capacity(k_out.len());
            for (new_t, &old_t) in keep_positions.iter().enumerate() {
                for h in 0..nh_kv {
                    let old_base = (old_t * nh_kv + h) * head_dim;
                    let new_base = (new_t * nh_kv + h) * head_dim;
                    // V must be 100% bit-identical to original V[old_t]!
                    assert_eq!(
                        &v_out[new_base..new_base + head_dim],
                        &v_init[old_base..old_base + head_dim],
                        "V mismatch at new_t={new_t} (old_t={old_t}) dtype={dtype:?}"
                    );
                    if rope.rotary_dim == 0 {
                        assert_eq!(
                            &k_out[new_base..new_base + head_dim],
                            &k_init[old_base..old_base + head_dim],
                            "NoPE K must be bit-identical at new_t={new_t}"
                        );
                        continue;
                    }
                    let k_fresh = apply_rope(&k_raw[old_base..old_base + head_dim], new_t, rope);
                    for d in 0..head_dim {
                        let got = match dtype {
                            KvHotDtype::Bf16 => bf16_to_f32(k_out[new_base + d]),
                            KvHotDtype::Fp16 => f16_to_f32(k_out[new_base + d]),
                        };
                        let exp = k_fresh[d];
                        k_got_f.push(got);
                        k_exp_f.push(exp);
                        max_k_err = max_k_err.max((got - exp).abs());
                    }
                }
            }
            if rope.rotary_dim > 0 {
                let cs = cos_sim(&k_got_f, &k_exp_f);
                assert!(
                    cs > 0.9999 && max_k_err <= max_k_tol,
                    "AKV repos mismatch dtype={dtype:?} interleaved={}: cos={cs:.6} max_err={max_k_err:.5} > {max_k_tol}",
                    rope.interleaved
                );
            }
        }

        // Verify pure in-place RoPE shift (`src_pos0 == dst_pos0`, `pos_delta = -37`) on BF16!
        let inplace_rope = AkvRopeParams::standard(head_dim, 1_000_000.0);
        let orig_pos = 100usize;
        let delta = -37i32;
        let mut k_in = vec![0u16; nh_kv * head_dim];
        for h in 0..nh_kv {
            let base = h * head_dim;
            let kr = apply_rope(&k_raw[base..base + head_dim], orig_pos, inplace_rope);
            for d in 0..head_dim {
                k_in[base + d] = f32_to_bf16(kr[d]);
            }
        }
        let d_kin = ctx.alloc_device(k_in.len() * 2).unwrap();
        unsafe {
            stream.htod_async(d_kin.ptr(), k_in.as_ptr() as *const u8, k_in.len() * 2).unwrap();
        }
        kernels
            .kv_compact_repos_chunk(
                &stream, KvHotDtype::Bf16, d_kin.ptr(), 0, 0, 0, delta, 1, nh_kv, head_dim, 1, inplace_rope,
            )
            .unwrap();
        let mut k_in_out = vec![0u16; nh_kv * head_dim];
        unsafe {
            stream.dtoh_async(k_in_out.as_mut_ptr() as *mut u8, d_kin.ptr(), k_in_out.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        for h in 0..nh_kv {
            let base = h * head_dim;
            let k_exp = apply_rope(&k_raw[base..base + head_dim], (orig_pos as i32 + delta) as usize, inplace_rope);
            for d in 0..head_dim {
                let err = (bf16_to_f32(k_in_out[base + d]) - k_exp[d]).abs();
                assert!(err <= 0.03, "in-place RoPE shift err={err} at h={h} d={d}");
            }
        }

        // Verify tiered cold-guard rejection and hot-ring wrapped drop.
        let cfg_t = TieredKvConfig::tiered(ColdKvFormat::WhtQ4, 64, 256);
        let mut tlayer = TieredKvLayer::alloc(&ctx, cfg_t, 1024, 2, 64, 64).unwrap();
        let row_b = 2 * 64 * 2;
        let zeros = vec![0u8; 64 * row_b];
        for p in (0..512).step_by(64) {
            let slot = p % tlayer.hot_cap;
            let first = (tlayer.hot_cap - slot).min(64);
            unsafe {
                stream.htod_async(tlayer.hot_k.at(slot * row_b), zeros.as_ptr(), first * row_b).unwrap();
                stream.htod_async(tlayer.hot_v.at(slot * row_b), zeros.as_ptr(), first * row_b).unwrap();
            }
            if first < 64 {
                unsafe {
                    stream.htod_async(tlayer.hot_k.ptr(), zeros.as_ptr(), (64 - first) * row_b).unwrap();
                    stream.htod_async(tlayer.hot_v.ptr(), zeros.as_ptr(), (64 - first) * row_b).unwrap();
                }
            }
            tlayer.on_kv_written(&kernels, &stream, p, 64).unwrap();
            tlayer.maybe_evict(&kernels, &stream, p + 64).unwrap();
        }
        assert_eq!(tlayer.cold_end(), 192);
        // Dropping inside immutable cold archive `< 192` MUST be rejected!
        assert!(tlayer
            .akv_drop_and_repos(&kernels, &stream, 512, &[(100, 140)], AkvRopeParams::standard(64, 10_000.0))
            .is_err());
        // Dropping strictly inside live hot ring `[192..512)` succeeds cleanly even across ring wrap!
        let nl = tlayer
            .akv_drop_and_repos(&kernels, &stream, 512, &[(220, 280)], AkvRopeParams::standard(64, 10_000.0))
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(nl, 452);

        // S7 regression: kv_compact_repos_chunk rejects partially overlapping linear & wrapped spans.
        let d_ov = ctx.alloc_device(16 * nh_kv * head_dim * 2).unwrap();
        assert!(kernels
            .kv_compact_repos_chunk(
                &stream, KvHotDtype::Bf16, d_ov.ptr(), 0, 0, 4, 4, 12, nh_kv, head_dim, 16, inplace_rope,
            )
            .is_err());
        assert!(kernels
            .kv_compact_repos_chunk(
                &stream, KvHotDtype::Bf16, d_ov.ptr(), 0, 14, 2, 4, 5, nh_kv, head_dim, 16, inplace_rope,
            )
            .is_err());
        assert!(kernels
            .kv_compact_repos_chunk(
                &stream, KvHotDtype::Bf16, d_ov.ptr(), 0, 14, 2, 4, 4, nh_kv, head_dim, 16, inplace_rope,
            )
            .is_ok());

        // S5 regression: paged layer rejects drop crossing committed eviction frontier BEFORE mutation.
        let cfg_p = TieredKvConfig {
            n_sink: 4,
            hot_window: 256,
            flush_block: 128,
            ..TieredKvConfig::fp16()
        };
        let mut player = TieredKvLayer::alloc_paged(&ctx, cfg_p, 1024, 2, 64, 64).unwrap();
        let row_p = 2 * 64 * 2;
        let p_zeros = vec![0u8; 64 * row_p];
        for p in (0..388).step_by(64) {
            let chunk = (388 - p).min(64);
            let slot = p % player.hot_cap;
            let first = (player.hot_cap - slot).min(chunk);
            unsafe {
                stream.htod_async(player.hot_k.at(slot * row_p), p_zeros.as_ptr(), first * row_p).unwrap();
                stream.htod_async(player.hot_v.at(slot * row_p), p_zeros.as_ptr(), first * row_p).unwrap();
            }
            if first < chunk {
                unsafe {
                    stream.htod_async(player.hot_k.ptr(), p_zeros.as_ptr(), (chunk - first) * row_p).unwrap();
                    stream.htod_async(player.hot_v.ptr(), p_zeros.as_ptr(), (chunk - first) * row_p).unwrap();
                }
            }
            player.on_kv_written(&kernels, &stream, p, chunk).unwrap();
            if let Some((_, _, end)) = player.pending_evict_range(p + chunk) {
                player.advance_cold_end(end);
            }
        }
        assert_eq!(player.cold_end(), 132);
        // Dropping [200, 201) would move pos 388 -> 387 where committed_cold_end(387) == 0 != 132!
        assert!(player
            .akv_drop_and_repos(&kernels, &stream, 388, &[(200, 201)], AkvRopeParams::standard(64, 10_000.0))
            .is_err());
        // Snapshot at unchanged cur_pos=388 must still restore cleanly.
        let snap_p = player.snapshot_hot_sink(&stream, 388).unwrap();
        player.restore(&stream, &snap_p, 388).unwrap();
        stream.synchronize().unwrap();
    }

    #[test]
    fn gpu_tiered_kv_tc_ctrl_sparse_draft_parity() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let kernels = TieredKvKernels::load(&ctx).unwrap();
        let qops = crate::qwen35_ops::Qwen35Ops::load(&ctx).unwrap();

        let nh_q = 8usize;
        let nh_kv = 2usize;
        let head_dim = 256usize;
        let n_sink = 64usize;
        let hot_window = 256usize;
        let flush_block = 128usize;
        let max_ctx = 1536usize;
        let cfg = TieredKvConfig {
            n_sink,
            hot_window,
            flush_block,
            cold_fmt: ColdKvFormat::WhtQ4,
            ..TieredKvConfig::bf16()
        };
        let mut layer = TieredKvLayer::alloc(&ctx, cfg, max_ctx, nh_kv, head_dim, 64).unwrap();

        let mut rng: u64 = 0x59A5_E001u64;
        let next_f = |s: &mut u64| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((*s >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };

        // Populate 960 tokens -> triggers eviction into cold WHT-Q4 (cold_len = 640 = 10 tiles of 64).
        let pos0 = 960usize;
        let mut k_all = vec![0u16; pos0 * nh_kv * head_dim];
        let mut v_all = vec![0u16; pos0 * nh_kv * head_dim];
        for x in &mut k_all { *x = to_bf16(next_f(&mut rng) * 0.4); }
        for x in &mut v_all { *x = to_bf16(next_f(&mut rng) * 0.4); }

        let rows = 32usize;
        let mut q_h = vec![0u16; rows * nh_q * head_dim];
        for x in &mut q_h { *x = to_bf16(next_f(&mut rng) * 0.4); }
        // Spike cold tiles 2 and 7 on kv_head 0 (cold idx 128+5 -> global 197, cold idx 448+9 -> global 521)
        // and cold tiles 0 and 8 on kv_head 1.
        for d in 0..head_dim {
            let q0 = f32::from_bits((q_h[d] as u32) << 16);
            k_all[((n_sink + 2 * 64 + 5) * nh_kv + 0) * head_dim + d] = to_bf16(q0 * 14.0);
            k_all[((n_sink + 7 * 64 + 9) * nh_kv + 0) * head_dim + d] = to_bf16(q0 * 11.0);
            let q1 = f32::from_bits((q_h[4 * head_dim + d] as u32) << 16);
            k_all[((n_sink + 0 * 64 + 3) * nh_kv + 1) * head_dim + d] = to_bf16(q1 * 14.0);
            k_all[((n_sink + 8 * 64 + 11) * nh_kv + 1) * head_dim + d] = to_bf16(q1 * 11.0);
        }

        let row_bytes = nh_kv * head_dim * 2;
        for p in (0..pos0).step_by(64) {
            let chunk = (pos0 - p).min(64);
            let slot = p % layer.hot_cap;
            let first = (layer.hot_cap - slot).min(chunk);
            unsafe {
                stream.htod_async(layer.hot_k.at(slot * row_bytes), k_all[p * nh_kv * head_dim..].as_ptr() as *const u8, first * row_bytes).unwrap();
                stream.htod_async(layer.hot_v.at(slot * row_bytes), v_all[p * nh_kv * head_dim..].as_ptr() as *const u8, first * row_bytes).unwrap();
            }
            if first < chunk {
                unsafe {
                    stream.htod_async(layer.hot_k.ptr(), k_all[(p + first) * nh_kv * head_dim..].as_ptr() as *const u8, (chunk - first) * row_bytes).unwrap();
                    stream.htod_async(layer.hot_v.ptr(), v_all[(p + first) * nh_kv * head_dim..].as_ptr() as *const u8, (chunk - first) * row_bytes).unwrap();
                }
            }
            layer.on_kv_written(&kernels, &stream, p, chunk).unwrap();
            layer.maybe_evict(&kernels, &stream, p + chunk).unwrap();
        }
        let cold_len = layer.cold_len();
        assert_eq!(cold_len, 640);

        let d_q = ctx.alloc_device(q_h.len() * 2).unwrap();
        let n_splits = 8usize;
        let d_pm_eager = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
        let d_pl_eager = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
        let d_po_eager = ctx.alloc_device(rows * nh_q * n_splits * head_dim * 4).unwrap();
        let d_pm_graph = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
        let d_pl_graph = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
        let d_po_graph = ctx.alloc_device(rows * nh_q * n_splits * head_dim * 4).unwrap();
        let d_ctrl = ctx.alloc_device(32).unwrap();
        let ctrl_h: [i32; 8] = [pos0 as i32, cold_len as i32, layer.hot_start() as i32, n_sink as i32, rows as i32, 0, 0, 0];
        let max_tiles = 16usize;
        let k_tiles = 2usize;
        let d_tm = ctx.alloc_device(nh_kv * max_tiles * 4).unwrap();
        let d_st = ctx.alloc_device(nh_kv * k_tiles * 4).unwrap();
        let init_tm = vec![-1e30f32; nh_kv * max_tiles];
        unsafe {
            stream.htod_async(d_q.ptr(), q_h.as_ptr() as *const u8, q_h.len() * 2).unwrap();
            stream.htod_async(d_ctrl.ptr(), ctrl_h.as_ptr() as *const u8, 32).unwrap();
            stream.htod_async(d_tm.ptr(), init_tm.as_ptr() as *const u8, init_tm.len() * 4).unwrap();
        }

        // Eager TC cold attend (ctrl=0) vs CUDA-Graphed TC cold attend (ctrl!=0 + tile_max recording)
        layer.attend_cold_splitk(
            &kernels, &stream, d_q.ptr(), nh_q * head_dim,
            d_pm_eager.ptr(), d_pl_eager.ptr(), d_po_eager.ptr(),
            rows, nh_q, n_splits, n_splits, 1.0 / (head_dim as f32).sqrt(),
        ).unwrap();

        stream.begin_capture().unwrap();
        layer.attend_cold_splitk_ctrl_sparse(
            &kernels, &stream, d_q.ptr(), nh_q * head_dim,
            d_pm_graph.ptr(), d_pl_graph.ptr(), d_po_graph.ptr(),
            rows, nh_q, n_splits, n_splits, 1.0 / (head_dim as f32).sqrt(),
            d_ctrl.ptr(), d_tm.ptr(), max_tiles, 0, 0, 0,
        ).unwrap();
        qops.select_sparse_tiles(
            &stream, d_tm.ptr(), d_st.ptr(), 1, nh_kv, max_tiles, k_tiles, 0, 0, d_ctrl.ptr(), true,
        ).unwrap();
        let exec = stream.end_capture_instantiate().unwrap();
        exec.launch(&stream).unwrap();

        let mut h_me = vec![0.0f32; rows * nh_q * n_splits];
        let mut h_mg = vec![0.0f32; rows * nh_q * n_splits];
        let mut h_oe = vec![0.0f32; rows * nh_q * n_splits * head_dim];
        let mut h_og = vec![0.0f32; rows * nh_q * n_splits * head_dim];
        let mut h_tiles = vec![0i32; nh_kv * k_tiles];
        unsafe {
            stream.dtoh_async(h_me.as_mut_ptr() as *mut u8, d_pm_eager.ptr(), h_me.len() * 4).unwrap();
            stream.dtoh_async(h_mg.as_mut_ptr() as *mut u8, d_pm_graph.ptr(), h_mg.len() * 4).unwrap();
            stream.dtoh_async(h_oe.as_mut_ptr() as *mut u8, d_po_eager.ptr(), h_oe.len() * 4).unwrap();
            stream.dtoh_async(h_og.as_mut_ptr() as *mut u8, d_po_graph.ptr(), h_og.len() * 4).unwrap();
            stream.dtoh_async(h_tiles.as_mut_ptr() as *mut u8, d_st.ptr(), h_tiles.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();

        // Graphed TC with tile_max recording must be BITWISE IDENTICAL to eager TC!
        assert_eq!(h_me, h_mg, "TC ctrl_ptr + tile_max m mismatch");
        assert_eq!(h_oe, h_og, "TC ctrl_ptr + tile_max o mismatch");
        assert_eq!(&h_tiles[0..2], &[2, 7], "tiered cold kv_head 0 sparse tiles mismatch");
        assert_eq!(&h_tiles[2..4], &[0, 8], "tiered cold kv_head 1 sparse tiles mismatch");

        // Now run TC Sparse Draft (`sparse_row_start = 16`, so rows 0..16 stay dense exact, rows 16..32 use sparse tiles!)
        layer.attend_cold_splitk_ctrl_sparse(
            &kernels, &stream, d_q.ptr(), nh_q * head_dim,
            d_pm_graph.ptr(), d_pl_graph.ptr(), d_po_graph.ptr(),
            rows, nh_q, n_splits, n_splits, 1.0 / (head_dim as f32).sqrt(),
            d_ctrl.ptr(), 0, 0, d_st.ptr(), k_tiles, 16,
        ).unwrap();
        unsafe {
            stream.dtoh_async(h_mg.as_mut_ptr() as *mut u8, d_pm_graph.ptr(), h_mg.len() * 4).unwrap();
            stream.dtoh_async(h_og.as_mut_ptr() as *mut u8, d_po_graph.ptr(), h_og.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let half_m = 16 * nh_q * n_splits;
        let half_o = half_m * head_dim;
        assert_eq!(&h_me[..half_m], &h_mg[..half_m], "TC sparse_row_start=16 altered dense rows 0..16");
        assert_eq!(&h_oe[..half_o], &h_og[..half_o], "TC sparse_row_start=16 altered dense rows 0..16 output");
        assert!(h_og[half_o..].iter().all(|x| x.is_finite()), "TC sparse draft produced non-finite output");

        // R1-1 / R2-3 kernel-level gate check: `KVarN2Nested` stays off TC whenever `ctrl_ptr != 0`
        // (even at `rows >= 16` and `sparse_row_start` aligned), while `WhtQ4`/`Int8` use TC.
        assert!(!TieredKvKernels::should_use_tc_cold(ColdKvFormat::KVarN2Nested, 32, d_ctrl.ptr(), 0));
        assert!(!TieredKvKernels::should_use_tc_cold(ColdKvFormat::KVarN2Nested, 64, d_ctrl.ptr(), 32));
        assert!(TieredKvKernels::should_use_tc_cold(ColdKvFormat::KVarN2Nested, 32, 0, 0));
        assert!(TieredKvKernels::should_use_tc_cold(ColdKvFormat::WhtQ4, 32, d_ctrl.ptr(), 0));
        assert!(TieredKvKernels::should_use_tc_cold(ColdKvFormat::WhtQ4, 64, d_ctrl.ptr(), 32));
        assert!(TieredKvKernels::should_use_tc_cold(ColdKvFormat::Int8, 16, d_ctrl.ptr(), 0));
    }
}
