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

use crate::{CuDevicePtr, CudaContext, CudaError, CudaFunction, CudaModule, DeviceBuf, Result, Stream};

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
}

impl ColdKvFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::WhtQ4 => "q4",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "fp16" | "off" | "none" => Some(Self::Bf16),
            "int8" | "q8" | "i8" => Some(Self::Int8),
            "q4" | "wht-q4" | "wht_q4" | "int4" => Some(Self::WhtQ4),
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
    pub hot_cap: i32,
    pub n_sink: i32,
    pub cold_end: i32,
    pub cold_fmt: ColdKvFormat,
}

impl TieredKvF16View {
    pub(crate) fn kernel<'a>(&self, pair: &'a [CudaFunction; 2]) -> &'a CudaFunction {
        match self.cold_fmt {
            ColdKvFormat::WhtQ4 => &pair[0],
            ColdKvFormat::Int8 => &pair[1],
            ColdKvFormat::Bf16 => unreachable!("uniform cache has no tiered view"),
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

    /// Exact cold bytes per `(token, kv_head)` for K + V combined.
    pub fn cold_bytes_per_kv_head(fmt: ColdKvFormat, head_dim: usize) -> usize {
        match fmt {
            ColdKvFormat::Bf16 => 2 * head_dim * 2,
            // K + V: `D` int8 + `4` bytes f32 scale each
            ColdKvFormat::Int8 => 2 * (head_dim + 4),
            // K + V: `D/2` nibbles + `(D/32) * 4` half2 scales each
            ColdKvFormat::WhtQ4 => 2 * (head_dim / 2 + (head_dim / 32) * 4),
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
        let cold_cap = max_ctx.saturating_sub(self.n_sink);
        let sink_bytes = self.n_sink * bf16_tok_bytes;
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
    attend_q4_64: CudaFunction,
    attend_q4_128: CudaFunction,
    attend_q4_256: CudaFunction,
    attend_int8_64: CudaFunction,
    attend_int8_128: CudaFunction,
    attend_int8_256: CudaFunction,
    attend_tc_q4_64: CudaFunction,
    attend_tc_q4_128: CudaFunction,
    attend_tc_q4_256: CudaFunction,
    attend_tc_int8_64: CudaFunction,
    attend_tc_int8_128: CudaFunction,
    attend_tc_int8_256: CudaFunction,
    reduce_splits: CudaFunction,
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
            attend_q4_64: module.function("m3tis_tiered_kv_attend_q4_64")?,
            attend_q4_128: module.function("m3tis_tiered_kv_attend_q4_128")?,
            attend_q4_256: module.function("m3tis_tiered_kv_attend_q4_256")?,
            attend_int8_64: module.function("m3tis_tiered_kv_attend_int8_64")?,
            attend_int8_128: module.function("m3tis_tiered_kv_attend_int8_128")?,
            attend_int8_256: module.function("m3tis_tiered_kv_attend_int8_256")?,
            attend_tc_q4_64: module.function("m3tis_tiered_kv_attend_tc_q4_64")?,
            attend_tc_q4_128: module.function("m3tis_tiered_kv_attend_tc_q4_128")?,
            attend_tc_q4_256: module.function("m3tis_tiered_kv_attend_tc_q4_256")?,
            attend_tc_int8_64: module.function("m3tis_tiered_kv_attend_tc_int8_64")?,
            attend_tc_int8_128: module.function("m3tis_tiered_kv_attend_tc_int8_128")?,
            attend_tc_int8_256: module.function("m3tis_tiered_kv_attend_tc_int8_256")?,
            reduce_splits: module.function("m3tis_tiered_kv_reduce_splits")?,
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
        self.evict_typed(KvHotDtype::Bf16, stream, fmt, head_dim, hot_k, hot_v, cold_k_q, cold_k_s, cold_v_q, cold_v_s, evict_pos0, n_evict, n_sink, nh_kv, hot_cap)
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
        evict_pos0: usize,
        n_evict: usize,
        n_sink: usize,
        nh_kv: usize,
        hot_cap: usize,
    ) -> Result<()> {
        if n_evict == 0 {
            return Ok(());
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
        let mut ep_i = evict_pos0 as i32;
        let mut ne_i = n_evict as i32;
        let mut ns_i = n_sink as i32;
        let mut nkv_i = nh_kv as i32;
        let mut hc_i = hot_cap as i32;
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
        mut q: CuDevicePtr,
        q_row_stride: usize,
        mut sink_k: CuDevicePtr,
        mut sink_v: CuDevicePtr,
        mut cold_k_q: CuDevicePtr,
        mut cold_k_s: CuDevicePtr,
        mut cold_v_q: CuDevicePtr,
        mut cold_v_s: CuDevicePtr,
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
    ) -> Result<()> {
        if rows == 0 || n_cold_splits == 0 {
            return Ok(());
        }
        if ctrl_ptr == 0 && rows >= 16 {
            let func = match (fmt, head_dim) {
                (ColdKvFormat::WhtQ4, 64) => &self.attend_tc_q4_64,
                (ColdKvFormat::WhtQ4, 128) => &self.attend_tc_q4_128,
                (ColdKvFormat::WhtQ4, 256) => &self.attend_tc_q4_256,
                (ColdKvFormat::Int8, 64) => &self.attend_tc_int8_64,
                (ColdKvFormat::Int8, 128) => &self.attend_tc_int8_128,
                (ColdKvFormat::Int8, 256) => &self.attend_tc_int8_256,
                _ => panic!("unsupported tiered KV TC attend ({fmt:?}, head_dim={head_dim})"),
            };
            let mut qs_i = q_row_stride as i32;
            let mut r_i = rows as i32;
            let mut nq_i = nh_q as i32;
            let mut nkv_i = nh_kv as i32;
            let mut ns_i = n_sink as i32;
            let mut cl_i = cold_len as i32;
            let mut nsp_i = n_cold_splits as i32;
            let mut tsp_i = total_splits as i32;
            let mut args: [*mut c_void; 19] = [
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
            ];
            let gx = ((rows + 15) / 16) as u32;
            return unsafe {
                func.launch((gx, nh_q as u32, n_cold_splits as u32), (128, 1, 1), 0, stream, &mut args)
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
        let mut qs_i = q_row_stride as i32;
        let mut r_i = rows as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut ns_i = n_sink as i32;
        let mut cl_i = cold_len as i32;
        let mut ncs_i = n_cold_splits as i32;
        let mut ts_i = total_splits as i32;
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
        let gy = ((nh_q + 3) / 4) as u32;
        let gz = ((rows + 3) / 4) as u32;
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
}

struct ColdStorage {
    cold_k_q: DeviceBuf,
    cold_k_s: DeviceBuf,
    cold_v_q: DeviceBuf,
    cold_v_s: DeviceBuf,
    cold_cap: usize,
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
            let (q_bytes_per_head, s_bytes_per_head) = match cfg.cold_fmt {
                ColdKvFormat::WhtQ4 => (head_dim / 2, (head_dim / 32) * 4),
                ColdKvFormat::Int8 => (head_dim, 4),
                ColdKvFormat::Bf16 => unreachable!(),
            };
            let cold_k_q = ctx.alloc_device(cold_cap * nh_kv * q_bytes_per_head)?;
            let cold_k_s = ctx.alloc_device(cold_cap * nh_kv * s_bytes_per_head)?;
            let cold_v_q = ctx.alloc_device(cold_cap * nh_kv * q_bytes_per_head)?;
            let cold_v_s = ctx.alloc_device(cold_cap * nh_kv * s_bytes_per_head)?;
            vram_bytes += cold_k_q.len() + cold_k_s.len() + cold_v_q.len() + cold_v_s.len();
            Some(ColdStorage { cold_k_q, cold_k_s, cold_v_q, cold_v_s, cold_cap })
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
        (self.cfg.hot_dtype == KvHotDtype::Fp16).then(|| TieredKvF16View {
            hot_k: self.hot_k.ptr(), hot_v: self.hot_v.ptr(),
            sink_k, sink_v,
            cold_k_q: cold.cold_k_q.ptr(), cold_k_s: cold.cold_k_s.ptr(),
            cold_v_q: cold.cold_v_q.ptr(), cold_v_s: cold.cold_v_s.ptr(),
            hot_cap: self.hot_cap as i32, n_sink: self.cfg.n_sink as i32,
            cold_end: self.cold_end as i32, cold_fmt: self.cfg.cold_fmt,
        })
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
        debug_assert!(ctrl_ptr != 0 || cold_len > 0);
        kernels.attend_cold_splitk_ctrl(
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
                    let (qb_h, sb_h) = match self.cfg.cold_fmt {
                        ColdKvFormat::WhtQ4 => (self.head_dim / 2, (self.head_dim / 32) * 4),
                        ColdKvFormat::Int8 => (self.head_dim, 4),
                        ColdKvFormat::Bf16 => unreachable!(),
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
        if snap.cold_k_q.len() != snap.cold_v_q.len() || snap.cold_k_s.len() != snap.cold_v_s.len() {
            return err("cold K/V quantized or scale byte length mismatch".to_owned());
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
            if snap.sink_k.len() > self.cfg.n_sink.max(1) * kv_row_bytes
                || snap.cold_k_q.len() > cold.cold_k_q.len()
                || snap.cold_k_s.len() > cold.cold_k_s.len()
            {
                return err(format!(
                    "tiered snapshot exceeds GPU capacity (sink {}/{}, cold_q {}/{}, cold_s {}/{})",
                    snap.sink_k.len(),
                    self.cfg.n_sink.max(1) * kv_row_bytes,
                    snap.cold_k_q.len(),
                    cold.cold_k_q.len(),
                    snap.cold_k_s.len(),
                    cold.cold_k_s.len(),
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
                let (qb_h, sb_h) = match self.cfg.cold_fmt {
                    ColdKvFormat::WhtQ4 => (self.head_dim / 2, (self.head_dim / 32) * 4),
                    ColdKvFormat::Int8 => (self.head_dim, 4),
                    ColdKvFormat::Bf16 => unreachable!(),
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
                if snap.cold_k_q.len() != exp_q || snap.cold_k_s.len() != exp_s {
                    return err(format!(
                        "tiered cold bytes ({}, {}) != expected ({exp_q}, {exp_s}) for cold_len={cl}",
                        snap.cold_k_q.len(),
                        snap.cold_k_s.len()
                    ));
                }
            } else {
                if !snap.cold_k_q.is_empty() || !snap.cold_k_s.is_empty() {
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
        self.validate_snapshot(snap, expected_pos)?;
        self.cold_end = snap.cold_end;
        if !snap.hot_k.is_empty() {
            unsafe {
                stream.htod_async(self.hot_k.ptr(), snap.hot_k.as_ptr(), snap.hot_k.len())?;
                stream.htod_async(self.hot_v.ptr(), snap.hot_v.as_ptr(), snap.hot_v.len())?;
            }
        }
        if let Some((k, v)) = &self.sinks {
            if !snap.sink_k.is_empty() {
                unsafe {
                    stream.htod_async(k.ptr(), snap.sink_k.as_ptr(), snap.sink_k.len())?;
                    stream.htod_async(v.ptr(), snap.sink_v.as_ptr(), snap.sink_v.len())?;
                }
            }
        }
        if let Some(ref cold) = self.cold {
            if !snap.cold_k_q.is_empty() {
                unsafe {
                    stream.htod_async(cold.cold_k_q.ptr(), snap.cold_k_q.as_ptr(), snap.cold_k_q.len())?;
                    stream.htod_async(cold.cold_k_s.ptr(), snap.cold_k_s.as_ptr(), snap.cold_k_s.len())?;
                    stream.htod_async(cold.cold_v_q.ptr(), snap.cold_v_q.as_ptr(), snap.cold_v_q.len())?;
                    stream.htod_async(cold.cold_v_s.ptr(), snap.cold_v_s.as_ptr(), snap.cold_v_s.len())?;
                }
            }
        }
        Ok(())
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

                // Run split-K cold+sink attention (n_cold_splits = 4) and reduce_splits!
                let n_splits = 4usize;
                let d_pm = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
                let d_pl = ctx.alloc_device(rows * nh_q * n_splits * 4).unwrap();
                let d_po = ctx.alloc_device(rows * nh_q * n_splits * head_dim * 4).unwrap();
                let d_om = ctx.alloc_device(rows * nh_q * 4).unwrap();
                let d_ol = ctx.alloc_device(rows * nh_q * 4).unwrap();
                let d_oo = ctx.alloc_device(rows * nh_q * head_dim * 4).unwrap();

                layer
                    .attend_cold_splitk(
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
                    "[RTX 3090 TieredKV D={head_dim:3} fmt={:>4} TC    ] cos_sim={cs_tc:.6} (vs splitK={cs_vs_split:.6})",
                    fmt.as_str()
                );
                assert!(cs_tc >= min_cos, "D={head_dim} fmt={fmt:?} TC cos_sim={cs_tc} < {min_cos}");
                assert!(cs_vs_split >= 0.9995, "D={head_dim} fmt={fmt:?} TC vs splitK={cs_vs_split}");

                // Verify snapshot -> reset -> restore produces bit-exact output!
                let snap = layer.snapshot(&stream, total_seq).unwrap();
                stream.synchronize().unwrap();
                let mut layer2 = TieredKvLayer::alloc(&ctx, cfg, 2048, nh_kv, head_dim, 256).unwrap();
                layer2.restore(&stream, &snap, total_seq).unwrap();
                layer2
                    .attend_cold_splitk(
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
        };
        assert!(bf16_layer.restore(&stream, &short_bf16, 64).is_err());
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
}
