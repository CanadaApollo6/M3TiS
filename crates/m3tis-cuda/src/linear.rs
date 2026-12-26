//! Clean-room Rust host wrappers for M3TiS `sm_86` dense linear & Q4 packing kernels (`linear_q4.cu`).

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, DeviceBuf, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const LINEAR_Q4_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/linear_q4.cubin"));

/// On-GPU affine 4-bit quantized weight matrix (`group_size = 64`, 4.5 bits/weight -> 3.55x VRAM savings vs BF16).
pub struct Q4Weight {
    pub qdata: DeviceBuf,  // [N, K / 8] u32
    pub scales: DeviceBuf, // [N, K / 64] half2 (.x = scale, .y = zero)
    pub n: usize,
    pub k: usize,
}

impl Q4Weight {
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.qdata.len() + self.scales.len()
    }
}

/// On-GPU affine 3-bit quantized weight matrix (`group_size = 64`, 3.50 bits/weight -> -22.2% VRAM & HBM bytes vs Q4!).
pub struct Q3Weight {
    pub qdata: DeviceBuf,  // [N, (K / 64) * 6] u32
    pub scales: DeviceBuf, // [N, K / 64] half2 (.x = scale, .y = zero)
    pub n: usize,
    pub k: usize,
}

impl Q3Weight {
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.qdata.len() + self.scales.len()
    }
}

/// Element type codes of the typed runtime LoRA kernels (`m3tis_lora_*_ex`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraDtype {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
}

impl LoraDtype {
    #[inline]
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

/// Row-major device rows: row `i` starts at element `i * stride` past `ptr`.
#[derive(Debug, Clone, Copy)]
pub struct LoraRows {
    pub ptr: CuDevicePtr,
    pub stride: usize,
    pub dtype: LoraDtype,
}

/// Runtime LoRA factors: `a` is `[rank, k]` and `b_t` is `[rank, n]`, already scaled by alpha / rank.
#[derive(Debug, Clone, Copy)]
pub struct LoraFactors {
    pub a: CuDevicePtr,
    pub b_t: CuDevicePtr,
    pub dtype: LoraDtype,
    pub rank: usize,
    pub k: usize,
    pub n: usize,
}

pub struct LinearKernels {
    _module: CudaModule,
    dequant_q4: CudaFunction,
    dequant_q3: CudaFunction,
    pack_bf16_to_q4: CudaFunction,
    linear_q4: CudaFunction,
    linear_q4_tc: CudaFunction,
    linear_q4_tc_m8: CudaFunction,
    linear_q4_tc64: CudaFunction,
    pack_bf16_to_q3: CudaFunction,
    linear_q3: CudaFunction,
    linear_q3_tc: CudaFunction,
    linear_q3_tc64: CudaFunction,
    linear_bf16: CudaFunction,
    linear_bf16_m8: CudaFunction,
    linear_bf16_tc16: CudaFunction,
    linear_bf16_tc64: CudaFunction,
    swiglu_bf16: CudaFunction,
    swiglu_split_bf16: CudaFunction,
    put_shared_slot_f32: CudaFunction,
    add_f32_inplace: CudaFunction,
    lora_merge_bf16: CudaFunction,
    lora_project_a: CudaFunction,
    lora_add_b: CudaFunction,
    lora_project_a_ex: CudaFunction,
    lora_add_b_ex: CudaFunction,
}

impl LinearKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(LINEAR_Q4_CUBIN)?;
        Ok(Self {
            dequant_q4: module.function("m3tis_dequant_q4_to_bf16")?,
            dequant_q3: module.function("m3tis_dequant_q3_to_bf16")?,
            pack_bf16_to_q4: module.function("m3tis_pack_bf16_to_q4")?,
            linear_q4: module.function("m3tis_linear_q4")?,
            linear_q4_tc: module.function("m3tis_linear_q4_tc")?,
            linear_q4_tc_m8: module.function("m3tis_linear_q4_tc_m8")?,
            linear_q4_tc64: module.function("m3tis_linear_q4_tc64")?,
            pack_bf16_to_q3: module.function("m3tis_pack_bf16_to_q3")?,
            linear_q3: module.function("m3tis_linear_q3")?,
            linear_q3_tc: module.function("m3tis_linear_q3_tc")?,
            linear_q3_tc64: module.function("m3tis_linear_q3_tc64")?,
            linear_bf16: module.function("m3tis_linear_bf16")?,
            linear_bf16_m8: module.function("m3tis_linear_bf16_m8")?,
            linear_bf16_tc16: module.function("m3tis_linear_bf16_tc16")?,
            linear_bf16_tc64: module.function("m3tis_linear_bf16_tc64")?,
            swiglu_bf16: module.function("m3tis_swiglu_bf16")?,
            swiglu_split_bf16: module.function("m3tis_swiglu_split_bf16")?,
            put_shared_slot_f32: module.function("m3tis_put_shared_slot_f32")?,
            add_f32_inplace: module.function("m3tis_add_f32_inplace")?,
            lora_merge_bf16: module.function("m3tis_lora_merge_bf16")?,
            lora_project_a: module.function("m3tis_lora_project_a")?,
            lora_add_b: module.function("m3tis_lora_add_b")?,
            lora_project_a_ex: module.function("m3tis_lora_project_a_ex")?,
            lora_add_b_ex: module.function("m3tis_lora_add_b_ex")?,
            _module: module,
        })
    }

    pub fn dequant_q4_rows_to_bf16(
        &self, stream: &Stream, w: &Q4Weight, row_start: usize, n_rows: usize, out_bf16: CuDevicePtr,
    ) -> Result<()> {
        assert!(row_start <= w.n && n_rows <= w.n - row_start);
        Self::dequant_rows(&self.dequant_q4, stream, w.qdata.at(row_start * (w.k / 64) * 32),
            w.scales.at(row_start * (w.k / 64) * 4), out_bf16, n_rows, w.k)
    }

    pub fn dequant_q3_rows_to_bf16(
        &self, stream: &Stream, w: &Q3Weight, row_start: usize, n_rows: usize, out_bf16: CuDevicePtr,
    ) -> Result<()> {
        assert!(row_start <= w.n && n_rows <= w.n - row_start);
        Self::dequant_rows(&self.dequant_q3, stream, w.qdata.at(row_start * (w.k / 64) * 24),
            w.scales.at(row_start * (w.k / 64) * 4), out_bf16, n_rows, w.k)
    }

    fn dequant_rows(
        kernel: &CudaFunction, stream: &Stream, mut q: CuDevicePtr, mut scales: CuDevicePtr,
        mut out: CuDevicePtr, n: usize, k: usize,
    ) -> Result<()> {
        if n == 0 { return Ok(()); }
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut args = [
            (&raw mut q).cast(), (&raw mut scales).cast(), (&raw mut out).cast(),
            (&raw mut ni).cast(), (&raw mut ki).cast(),
        ];
        unsafe { kernel.launch((n as u32, (k / 64) as u32, 1), (32, 1, 1), 0, stream, &mut args) }
    }

    /// Pack a device-resident row-major BF16 weight matrix `[N, K]` (`K % 64 == 0`) into affine Q4 (`gs = 64`).
    pub fn pack_bf16_to_q4(
        &self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        mut d_bf16: CuDevicePtr,
        n: usize,
        k: usize,
    ) -> Result<Q4Weight> {
        assert!(n > 0 && k > 0 && k % 64 == 0, "Q4 pack requires K % 64 == 0 (got N={n}, K={k})");
        let qdata = ctx.alloc_device(n * (k / 8) * 4)?;
        let scales = ctx.alloc_device(n * (k / 64) * 4)?;
        let mut q_ptr = qdata.ptr();
        let mut s_ptr = scales.ptr();
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 5] = [
            &mut d_bf16 as *mut _ as *mut c_void,
            &mut q_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.pack_bf16_to_q4.launch(
                (n as u32, (k / 64) as u32, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )?;
        }
        Ok(Q4Weight { qdata, scales, n, k })
    }

    /// Pack a chunk of BF16 rows `[n_chunk, K]` (`K % 64 == 0`) directly into pre-allocated `qdata` / `scales` slices.
    pub fn pack_bf16_to_q4_into(
        &self,
        stream: &Stream,
        mut d_bf16: CuDevicePtr,
        mut qdata_dst: CuDevicePtr,
        mut scales_dst: CuDevicePtr,
        n_chunk: usize,
        k: usize,
    ) -> Result<()> {
        assert!(n_chunk > 0 && k > 0 && k % 64 == 0);
        let mut n_i = n_chunk as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 5] = [
            &mut d_bf16 as *mut _ as *mut c_void,
            &mut qdata_dst as *mut _ as *mut c_void,
            &mut scales_dst as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.pack_bf16_to_q4.launch(
                (n_chunk as u32, (k / 64) as u32, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Compute `Y[rows, N] = X[rows, K] @ W_q4[N, K]^T` into BF16 or FP32 output with arbitrary row strides.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q4(
        &self,
        stream: &Stream,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        w: &Q4Weight,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> Result<()> {
        self.linear_q4_row_slice(stream, x_ptr, x_stride, w, 0, w.n, out_ptr, out_stride, rows, out_f32)
    }

    /// Compute `Y[rows, n_slice] = X[rows, K] @ W_q4[row_off..row_off+n_slice, K]^T` without allocating a sub-buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q4_row_slice(
        &self,
        stream: &Stream,
        mut x_ptr: CuDevicePtr,
        x_stride: usize,
        w: &Q4Weight,
        row_off: usize,
        n_slice: usize,
        mut out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> Result<()> {
        if rows == 0 || n_slice == 0 {
            return Ok(());
        }
        assert!(
            row_off <= w.n && n_slice <= w.n - row_off,
            "Q4 row slice [{row_off}..+{n_slice}) out of bounds for N={}",
            w.n
        );
        let mut xs_i = x_stride as i32;
        let mut q_ptr = w.qdata.at(row_off * (w.k / 8) * 4);
        let mut s_ptr = w.scales.at(row_off * (w.k / 64) * 4);
        let mut os_i = out_stride as i32;
        let mut r_i = rows as i32;
        let mut n_i = n_slice as i32;
        let mut k_i = w.k as i32;
        let mut f32_i: i32 = if out_f32 { 1 } else { 0 };
        let mut args: [*mut c_void; 10] = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut xs_i as *mut _ as *mut c_void,
            &mut q_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut os_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut f32_i as *mut _ as *mut c_void,
        ];
        // Dispatch Ampere sm_86 Tensor Core / coalesced GEMV Q4 kernels:
        // - rows >= 32: 64x128 8-warp native BF16 TC tile (`linear_q4_tc64`)
        // - rows == 1..=8 && K % 256 == 0: coalesced cp.async 16-row swapped-operand TC (`linear_q4_tc_m8`),
        //   keeping rows=1 serial decode and rows=2..=8 speculative verify bit-exact in rounding and reduction order!
        // - rows >= 9 || (rows >= 2 && N >= 256): 16x64 coalesced K=128 BF16 TC tile (`linear_q4_tc`)
        // - fallback: 16-group 128-bit warp GEMV (`linear_q4`, scalar-safe on misaligned X)
        let x_aligned16 = (x_ptr & 15) == 0 && x_stride % 8 == 0;
        if rows >= 32 && x_aligned16 {
            let gx = ((n_slice + 127) / 128) as u32;
            let gy = ((rows + 63) / 64) as u32;
            unsafe {
                self.linear_q4_tc64
                    .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut args)
            }
        } else if rows <= 8 && w.k % 256 == 0 && x_aligned16 && (q_ptr & 15) == 0 {
            let gx = ((n_slice + 15) / 16) as u32;
            unsafe {
                self.linear_q4_tc_m8
                    .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut args)
            }
        } else if (rows >= 16 || (rows >= 2 && n_slice >= 256)) && x_aligned16 {
            let gx = ((n_slice + 63) / 64) as u32;
            let gy = ((rows + 15) / 16) as u32;
            unsafe {
                self.linear_q4_tc
                    .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
            }
        } else {
            let gx = ((n_slice + 3) / 4) as u32;
            let gy = ((rows + 3) / 4) as u32;
            unsafe {
                self.linear_q4
                    .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
            }
        }
    }

    /// Pack a device-resident row-major BF16 weight matrix `[N, K]` (`K % 64 == 0`) into affine Q3 (`gs = 64`, 3.50 bpw).
    pub fn pack_bf16_to_q3(
        &self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        mut d_bf16: CuDevicePtr,
        n: usize,
        k: usize,
    ) -> Result<Q3Weight> {
        assert!(n > 0 && k > 0 && k % 64 == 0, "Q3 pack requires K % 64 == 0 (got N={n}, K={k})");
        let qdata = ctx.alloc_device(n * (k / 64) * 6 * 4)?;
        let scales = ctx.alloc_device(n * (k / 64) * 4)?;
        let mut q_ptr = qdata.ptr();
        let mut s_ptr = scales.ptr();
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 5] = [
            &mut d_bf16 as *mut _ as *mut c_void,
            &mut q_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.pack_bf16_to_q3.launch(
                (n as u32, (k / 64) as u32, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )?;
        }
        Ok(Q3Weight { qdata, scales, n, k })
    }

    /// Pack a chunk of BF16 rows `[n_chunk, K]` (`K % 64 == 0`) directly into pre-allocated Q3 `qdata` / `scales` slices.
    pub fn pack_bf16_to_q3_into(
        &self,
        stream: &Stream,
        mut d_bf16: CuDevicePtr,
        mut qdata_dst: CuDevicePtr,
        mut scales_dst: CuDevicePtr,
        n_chunk: usize,
        k: usize,
    ) -> Result<()> {
        assert!(n_chunk > 0 && k > 0 && k % 64 == 0, "Q3 pack requires K % 64 == 0 (got N={n_chunk}, K={k})");
        let mut n_i = n_chunk as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 5] = [
            &mut d_bf16 as *mut _ as *mut c_void,
            &mut qdata_dst as *mut _ as *mut c_void,
            &mut scales_dst as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.pack_bf16_to_q3.launch(
                (n_chunk as u32, (k / 64) as u32, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Compute `Y[rows, N] = X[rows, K] @ W_q3[N, K]^T` into BF16 or FP32 output with arbitrary row strides.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q3(
        &self,
        stream: &Stream,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        w: &Q3Weight,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> Result<()> {
        self.linear_q3_row_slice(stream, x_ptr, x_stride, w, 0, w.n, out_ptr, out_stride, rows, out_f32)
    }

    /// Compute `Y[rows, n_slice] = X[rows, K] @ W_q3[row_off..row_off+n_slice, K]^T` without allocating a sub-buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q3_row_slice(
        &self,
        stream: &Stream,
        mut x_ptr: CuDevicePtr,
        x_stride: usize,
        w: &Q3Weight,
        row_off: usize,
        n_slice: usize,
        mut out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> Result<()> {
        if rows == 0 || n_slice == 0 {
            return Ok(());
        }
        assert!(
            row_off <= w.n && n_slice <= w.n - row_off,
            "Q3 row slice [{row_off}..+{n_slice}) out of bounds for N={}",
            w.n
        );
        let mut xs_i = x_stride as i32;
        let mut q_ptr = w.qdata.at(row_off * (w.k / 64) * 6 * 4);
        let mut s_ptr = w.scales.at(row_off * (w.k / 64) * 4);
        let mut os_i = out_stride as i32;
        let mut r_i = rows as i32;
        let mut n_i = n_slice as i32;
        let mut k_i = w.k as i32;
        let mut f32_i: i32 = if out_f32 { 1 } else { 0 };
        let mut args: [*mut c_void; 10] = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut xs_i as *mut _ as *mut c_void,
            &mut q_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut os_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut f32_i as *mut _ as *mut c_void,
        ];
        let x_aligned16 = (x_ptr & 15) == 0 && x_stride % 8 == 0;
        if rows >= 32 && x_aligned16 {
            let gx = ((n_slice + 127) / 128) as u32;
            let gy = ((rows + 63) / 64) as u32;
            unsafe {
                self.linear_q3_tc64
                    .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut args)
            }
        } else if (rows >= 16 || (rows >= 2 && n_slice >= 256)) && x_aligned16 {
            let gx = ((n_slice + 63) / 64) as u32;
            let gy = ((rows + 15) / 16) as u32;
            unsafe {
                self.linear_q3_tc
                    .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
            }
        } else {
            let gx = ((n_slice + 3) / 4) as u32;
            let gy = ((rows + 3) / 4) as u32;
            unsafe {
                self.linear_q3
                    .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
            }
        }
    }

    /// Compute `Y[rows, N] = X[rows, K] @ W_bf16[N, K]^T` into BF16 or FP32 output with arbitrary row strides.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        stream: &Stream,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        w_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> Result<()> {
        self.linear_bf16_dispatch(
            stream, x_ptr, x_stride, w_ptr, out_ptr, out_stride, rows, n, k, out_f32, false,
        )
    }

    /// One launch over at most 8 rows that is bit-identical to a single-row [`Self::linear_bf16`]
    /// call per row. The tensor-core kernels `linear_bf16` picks for several rows round differently.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_rowwise(
        &self,
        stream: &Stream,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        w_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> Result<()> {
        assert!(
            rows <= 8,
            "linear_bf16_rowwise takes at most 8 rows, got {rows}"
        );
        self.linear_bf16_dispatch(
            stream, x_ptr, x_stride, w_ptr, out_ptr, out_stride, rows, n, k, out_f32, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bf16_dispatch(
        &self,
        stream: &Stream,
        mut x_ptr: CuDevicePtr,
        x_stride: usize,
        mut w_ptr: CuDevicePtr,
        mut out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        n: usize,
        k: usize,
        out_f32: bool,
        rowwise: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut xs_i = x_stride as i32;
        let mut os_i = out_stride as i32;
        let mut r_i = rows as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut f32_i: i32 = if out_f32 { 1 } else { 0 };
        let mut args: [*mut c_void; 9] = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut xs_i as *mut _ as *mut c_void,
            &mut w_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut os_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut f32_i as *mut _ as *mut c_void,
        ];
        let tc64_ctas = ((n + 127) / 128) * ((rows + 63) / 64);
        let tc16_ctas = ((n + 63) / 64) * ((rows + 15) / 16);
        if !rowwise && rows >= 32 && n >= 256 && tc64_ctas >= 32 && k % 64 == 0 && x_stride % 8 == 0
        {
            let gx = ((n + 127) / 128) as u32;
            let gy = ((rows + 63) / 64) as u32;
            unsafe {
                self.linear_bf16_tc64
                    .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut args)
            }
        } else if !rowwise
            && ((rows >= 128 && n >= 256 && tc16_ctas >= 16) || (rows >= 2 && n >= 1024))
            && k % 64 == 0
            && x_stride % 8 == 0
        {
            let gx = ((n + 63) / 64) as u32;
            let gy = ((rows + 15) / 16) as u32;
            unsafe {
                self.linear_bf16_tc16
                    .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
            }
        } else if rows <= 8 && n <= 1024 && k >= 256 && k % 8 == 0 && x_stride % 8 == 0 {
            unsafe {
                self.linear_bf16_m8
                    .launch((n as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)
            }
        } else {
            let gx = ((n + 3) / 4) as u32;
            let gy = ((rows + 3) / 4) as u32;
            unsafe {
                self.linear_bf16
                    .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
            }
        }
    }

    /// Clamped GLM-5.3 SwiGLU: `out = bf16(bf16(silu(clamp_hi(gate, lim))) * clamp(up, -lim, lim))`.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_bf16(
        &self,
        stream: &Stream,
        mut gate_ptr: CuDevicePtr,
        mut up_ptr: CuDevicePtr,
        mut out_ptr: CuDevicePtr,
        rows: usize,
        n: usize,
        mut limit: f32,
    ) -> Result<()> {
        let total = rows * n;
        if total == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut n_i = n as i32;
        let mut args: [*mut c_void; 6] = [
            &mut gate_ptr as *mut _ as *mut c_void,
            &mut up_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut limit as *mut _ as *mut c_void,
        ];
        let blocks = ((total + 255) / 256) as u32;
        unsafe {
            self.swiglu_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Clamped GLM-5.3 SwiGLU on fused `[gate | up]` (`gu[rows, 2 * N] -> out[rows, N]`).
    pub fn swiglu_split_bf16(
        &self,
        stream: &Stream,
        mut gu_ptr: CuDevicePtr,
        mut out_ptr: CuDevicePtr,
        rows: usize,
        n: usize,
        mut limit: f32,
    ) -> Result<()> {
        let total = rows * n;
        if total == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut n_i = n as i32;
        let mut args: [*mut c_void; 5] = [
            &mut gu_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut limit as *mut _ as *mut c_void,
        ];
        let blocks = ((total + 255) / 256) as u32;
        unsafe {
            self.swiglu_split_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Copy shared expert FP32 output `sy[rows, D]` into the last slot (`slots - 1`) of `slot_y[rows, slots, D]`.
    pub fn put_shared_slot_f32(
        &self,
        stream: &Stream,
        mut sy_ptr: CuDevicePtr,
        mut slot_y_ptr: CuDevicePtr,
        rows: usize,
        d: usize,
        slots: usize,
    ) -> Result<()> {
        let total = rows * d;
        if total == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = d as i32;
        let mut s_i = slots as i32;
        let mut args: [*mut c_void; 5] = [
            &mut sy_ptr as *mut _ as *mut c_void,
            &mut slot_y_ptr as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
        ];
        let blocks = ((total + 255) / 256) as u32;
        unsafe {
            self.put_shared_slot_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn add_f32_inplace(
        &self,
        stream: &Stream,
        mut dst_ptr: CuDevicePtr,
        mut src_ptr: CuDevicePtr,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut c_i = count as i32;
        let mut args: [*mut c_void; 3] = [
            &mut dst_ptr as *mut _ as *mut c_void,
            &mut src_ptr as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        let blocks = ((count + 255) / 256) as u32;
        unsafe {
            self.add_f32_inplace
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// In-place load-time PEFT LoRA merge into a row-major BF16 weight matrix `[N, K]`:
    /// `W[n, k] = bf16(f32(W[n, k]) + scale * sum_{i=0..rank-1} B[n, i] * A[i, k])`.
    /// `d_a` is `[rank, K]` F32 and `d_b` is `[N, rank]` F32 on device.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_merge_bf16(
        &self,
        stream: &Stream,
        mut d_w: CuDevicePtr,
        mut d_a: CuDevicePtr,
        mut d_b: CuDevicePtr,
        n: usize,
        k: usize,
        rank: usize,
        mut scale: f32,
    ) -> Result<()> {
        if n == 0 || k == 0 || rank == 0 {
            return Ok(());
        }
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut r_i = rank as i32;
        let mut args: [*mut c_void; 7] = [
            &mut d_w as *mut _ as *mut c_void,
            &mut d_a as *mut _ as *mut c_void,
            &mut d_b as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
        ];
        let gx = ((k + 31) / 32) as u32;
        let gy = ((n + 7) / 8) as u32;
        unsafe {
            self.lora_merge_bf16
                .launch((gx, gy, 1), (32, 8, 1), 0, stream, &mut args)
        }
    }

    /// Runtime LoRA low-rank residual add in-place on `d_y` (CUDA-graph-safe):
    /// `y[row, n] += sum_{r=0..rank-1} (sum_{k=0..K-1} x[row, k] * A[r, k]) * B_t[r, n]`.
    /// `d_a` is `[rank, K]` F32, `d_b_t` is pre-scaled `[rank, N]` F32, and `d_mid` is `[rows, rank]` F32 scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_add_inplace(
        &self,
        stream: &Stream,
        mut d_x: CuDevicePtr,
        x_is_f16: bool,
        mut d_a: CuDevicePtr,
        mut d_b_t: CuDevicePtr,
        mut d_mid: CuDevicePtr,
        mut d_y: CuDevicePtr,
        y_is_f16: bool,
        rows: usize,
        k: usize,
        n: usize,
        rank: usize,
    ) -> Result<()> {
        if rows == 0 || k == 0 || n == 0 || rank == 0 {
            return Ok(());
        }
        let mut rows_i = rows as i32;
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut r_i = rank as i32;
        let mut xf_i = i32::from(x_is_f16);
        let mut yf_i = i32::from(y_is_f16);

        let mut args_a: [*mut c_void; 7] = [
            &mut d_x as *mut _ as *mut c_void,
            &mut d_a as *mut _ as *mut c_void,
            &mut d_mid as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut xf_i as *mut _ as *mut c_void,
        ];
        let row_tiles = ((rows + 3) / 4) as u32;
        unsafe {
            self.lora_project_a
                .launch((rank as u32, row_tiles, 1), (128, 1, 1), 0, stream, &mut args_a)?;
        }

        let mut args_b: [*mut c_void; 7] = [
            &mut d_mid as *mut _ as *mut c_void,
            &mut d_b_t as *mut _ as *mut c_void,
            &mut d_y as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut yf_i as *mut _ as *mut c_void,
        ];
        let gx_b = ((n + 127) / 128) as u32;
        unsafe {
            self.lora_add_b
                .launch((gx_b, row_tiles, 1), (128, 1, 1), 0, stream, &mut args_b)
        }
    }

    /// Typed, strided form of [`Self::lora_add_inplace`]: `y[row, ..n] += (x[row, ..k] * A^T) * B_t`.
    ///
    /// Columns outside `y.ptr[row][..n]` are never touched, so offsetting `y.ptr` and keeping the
    /// full row stride updates one part of a stacked output in place. `d_mid` is FP32 scratch for
    /// `rows * rank` values. A row's result does not depend on `rows`. CUDA-graph-safe.
    pub fn lora_add_inplace_ex(
        &self,
        stream: &Stream,
        x: LoraRows,
        f: LoraFactors,
        mut d_mid: CuDevicePtr,
        y: LoraRows,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 || f.k == 0 || f.n == 0 || f.rank == 0 {
            return Ok(());
        }
        assert!(x.stride >= f.k && y.stride >= f.n, "LoRA row stride is narrower than its factors");
        let (mut x_ptr, mut y_ptr) = (x.ptr, y.ptr);
        let (mut a_ptr, mut b_ptr) = (f.a, f.b_t);
        let mut rows_i = rows as i32;
        let mut k_i = f.k as i32;
        let mut n_i = f.n as i32;
        let mut r_i = f.rank as i32;
        let (mut xs_i, mut ys_i) = (x.stride as i32, y.stride as i32);
        let (mut xd_i, mut yd_i) = (x.dtype as i32, y.dtype as i32);
        let mut fd_i = f.dtype as i32;
        let row_tiles = rows.div_ceil(4) as u32;

        let mut args_a: [*mut c_void; 9] = [
            (&raw mut x_ptr).cast(), (&raw mut a_ptr).cast(), (&raw mut d_mid).cast(),
            (&raw mut rows_i).cast(), (&raw mut k_i).cast(), (&raw mut r_i).cast(),
            (&raw mut xs_i).cast(), (&raw mut xd_i).cast(), (&raw mut fd_i).cast(),
        ];
        unsafe {
            self.lora_project_a_ex
                .launch((f.rank as u32, row_tiles, 1), (128, 1, 1), 0, stream, &mut args_a)?;
        }
        let mut args_b: [*mut c_void; 9] = [
            (&raw mut d_mid).cast(), (&raw mut b_ptr).cast(), (&raw mut y_ptr).cast(),
            (&raw mut rows_i).cast(), (&raw mut n_i).cast(), (&raw mut r_i).cast(),
            (&raw mut ys_i).cast(), (&raw mut yd_i).cast(), (&raw mut fd_i).cast(),
        ];
        unsafe {
            self.lora_add_b_ex
                .launch((f.n.div_ceil(128) as u32, row_tiles, 1), (128, 1, 1), 0, stream, &mut args_b)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::exl3_ref::f32_to_bf16;

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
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
        dot / (na.sqrt() * nb.sqrt())
    }

    /// Uploads in 32 MiB pieces, so a full lm_head does not need a host copy.
    fn random_bf16(ctx: &Arc<CudaContext>, s: &Stream, n: usize, scale: f32) -> DeviceBuf {
        let buf = ctx.alloc_device(n * 2).unwrap();
        let mut state = 3u32;
        for start in (0..n).step_by(1 << 24) {
            let part: Vec<u16> = (start..n.min(start + (1 << 24)))
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    f32_to_bf16(((state >> 8) as f32 / 8388608. - 1.) * scale)
                })
                .collect();
            unsafe {
                s.htod_async(buf.at(start * 2), part.as_ptr().cast(), part.len() * 2)
                    .unwrap()
            };
            s.synchronize().unwrap();
        }
        buf
    }

    #[test]
    fn bf16_rowwise_batch_is_bit_identical_to_single_rows() {
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).unwrap();
        // The last shape is the INTELLECT-4 lm_head. The first two take the m8 kernel, and
        // 1056 leaves a partial 256-wide pass.
        for (n, k) in [
            (512usize, 256usize),
            (1024, 4096),
            (2047, 1056),
            (4096, 128),
            (129280, 4096),
        ] {
            let w = random_bf16(&ctx, &s, n * k, 0.125);
            let x = random_bf16(&ctx, &s, 8 * k, 4.);
            let zeros = vec![0i32; 8 * n];
            for rows in [1usize, 2, 3, 5, 8] {
                for out_f32 in [true, false] {
                    let elem = if out_f32 { 4 } else { 2 };
                    let one = crate::tests::upload(&ctx, &s, &zeros);
                    let batch = crate::tests::upload(&ctx, &s, &zeros);
                    for r in 0..rows {
                        lin.linear_bf16(
                            &s,
                            x.at(r * k * 2),
                            k,
                            w.ptr(),
                            one.at(r * n * elem),
                            n,
                            1,
                            n,
                            k,
                            out_f32,
                        )
                        .unwrap();
                    }
                    lin.linear_bf16_rowwise(
                        &s,
                        x.ptr(),
                        k,
                        w.ptr(),
                        batch.ptr(),
                        n,
                        rows,
                        n,
                        k,
                        out_f32,
                    )
                    .unwrap();
                    let a: Vec<i32> = crate::tests::read(&s, &one);
                    let b: Vec<i32> = crate::tests::read(&s, &batch);
                    let diffs = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                    assert!(a.iter().filter(|&&v| v != 0).count() > rows * n / 4);
                    if rows == 8 && out_f32 {
                        eprintln!(
                            "lm_head {k}->{n} rows={rows}: {diffs} FP32 bit diffs of {}",
                            rows * n
                        );
                    }
                    assert_eq!(diffs, 0, "n={n} k={k} rows={rows} f32={out_f32}");
                }
            }
        }
    }

    #[test]
    fn q4_batch_of_eight_rows_is_bit_identical_to_single_rows() {
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).unwrap();
        // The last shape is the INTELLECT-4 lm_head.
        for (n, k) in [(2047usize, 256usize), (4096, 1280), (129280, 4096)] {
            let bf16 = random_bf16(&ctx, &s, n * k, 0.125);
            let w = lin.pack_bf16_to_q4(&ctx, &s, bf16.ptr(), n, k).unwrap();
            let x = random_bf16(&ctx, &s, 8 * k, 4.);
            let zeros = vec![0i32; 8 * n];
            let one = crate::tests::upload(&ctx, &s, &zeros);
            for r in 0..8 {
                lin.linear_q4(&s, x.at(r * k * 2), k, &w, one.at(r * n * 4), n, 1, true)
                    .unwrap();
            }
            let a: Vec<i32> = crate::tests::read(&s, &one);
            assert!(a.iter().filter(|&&v| v != 0).count() > 7 * n);
            for rows in 2..=8 {
                let batch = crate::tests::upload(&ctx, &s, &zeros);
                lin.linear_q4(&s, x.ptr(), k, &w, batch.ptr(), n, rows, true)
                    .unwrap();
                let b: Vec<i32> = crate::tests::read(&s, &batch);
                let diffs = a[..rows * n].iter().zip(&b).filter(|(x, y)| x != y).count();
                eprintln!(
                    "q4 lm_head {k}->{n} rows={rows}: {diffs} FP32 bit diffs of {}",
                    rows * n
                );
                assert_eq!(diffs, 0);
            }
        }
    }

    #[test]
    fn gpu_dequant_q4_q3_matches_gemv_and_repacks() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).unwrap();
        let (n, k) = (9, 192);
        let host: Vec<_> = (0..n * k).map(|i| {
            let x = ((i * 17 + i / 64) % 64) as f32;
            f32_to_bf16(if i / 64 == 5 { 0.125 } else { (x - 31.0) / 32.0 })
        }).collect();
        let upload = |v: &[u16]| {
            let buf = ctx.alloc_device(v.len() * 2).unwrap();
            unsafe { stream.htod_async(buf.ptr(), v.as_ptr().cast(), buf.len()).unwrap(); }
            stream.synchronize().unwrap();
            buf
        };
        let download = |buf: &DeviceBuf| {
            let mut v = vec![0u8; buf.len()];
            unsafe { stream.dtoh_async(v.as_mut_ptr(), buf.ptr(), v.len()).unwrap(); }
            stream.synchronize().unwrap();
            v
        };
        let src = upload(&host);
        let mut eye = vec![0u16; k * k];
        for j in 0..k { eye[j * k + j] = f32_to_bf16(1.0); }
        let x = upload(&eye);
        let out = ctx.alloc_device(n * k * 2).unwrap();
        let gemv = ctx.alloc_device(n * k * 2).unwrap();
        macro_rules! check {
            ($pack:ident, $unpack:ident, $linear:ident) => {{
                let w = lin.$pack(&ctx, &stream, src.ptr(), n, k).unwrap();
                lin.$unpack(&stream, &w, 0, 3, out.ptr()).unwrap();
                lin.$unpack(&stream, &w, 3, n - 3, out.at(3 * k * 2)).unwrap();
                for j in 0..k {
                    lin.$linear(&stream, x.at(j * k * 2), k, &w, gemv.at(j * n * 2), n, 1, false).unwrap();
                }
                let got = download(&out);
                let reference = download(&gemv);
                for i in 0..n * k {
                    let j = (i % k) * n + i / k;
                    assert_eq!(&got[i*2..i*2+2], &reference[j*2..j*2+2], "weight {i}");
                }
                let repacked = lin.$pack(&ctx, &stream, out.ptr(), n, k).unwrap();
                assert_eq!(download(&w.qdata), download(&repacked.qdata));
                assert_eq!(download(&w.scales), download(&repacked.scales));
            }};
        }
        check!(pack_bf16_to_q4, dequant_q4_rows_to_bf16, linear_q4);
        check!(pack_bf16_to_q3, dequant_q3_rows_to_bf16, linear_q3);
    }

    #[test]
    fn gpu_pack_bf16_to_q4_and_linear_q4_bf16_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).expect("load linear_q4.cubin");

        let rows = 5usize; // exercises both full 4-row tile + 1-row tail tile!
        let n = 131usize;  // non-multiple of 4 to test N tail!
        let k = 320usize;  // 5 groups of 64 -> exercises 4-group unroll + 1 tail group!

        let mut x_bf16 = vec![0u16; rows * k];
        let mut x_f32 = vec![0.0f32; rows * k];
        for i in 0..rows * k {
            let v = (((i * 29 + 7) % 199) as f32 - 99.0) * 0.015;
            let b = f32_to_bf16(v);
            x_bf16[i] = b;
            x_f32[i] = bf16_to_f32(b);
        }

        let mut w_bf16 = vec![0u16; n * k];
        let mut w_f32 = vec![0.0f32; n * k];
        for i in 0..n * k {
            let v = (((i * 53 + 13) % 251) as f32 - 125.0) * 0.008;
            let b = f32_to_bf16(v);
            w_bf16[i] = b;
            w_f32[i] = bf16_to_f32(b);
        }

        // CPU FP64 ground truth
        let mut y_ref = vec![0.0f32; rows * n];
        for r in 0..rows {
            for col in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += (x_f32[r * k + kk] as f64) * (w_f32[col * k + kk] as f64);
                }
                y_ref[r * n + col] = acc as f32;
            }
        }

        let d_x = ctx.alloc_device(x_bf16.len() * 2).unwrap();
        let d_w = ctx.alloc_device(w_bf16.len() * 2).unwrap();
        let d_out_bf16 = ctx.alloc_device(rows * n * 4).unwrap();
        let d_out_q4 = ctx.alloc_device(rows * n * 4).unwrap();
        unsafe {
            stream.htod_async(d_x.ptr(), x_bf16.as_ptr() as *const u8, x_bf16.len() * 2).unwrap();
            stream.htod_async(d_w.ptr(), w_bf16.as_ptr() as *const u8, w_bf16.len() * 2).unwrap();
        }

        let w_q4 = lin.pack_bf16_to_q4(&ctx, &stream, d_w.ptr(), n, k).unwrap();
        lin.linear_bf16(&stream, d_x.ptr(), k, d_w.ptr(), d_out_bf16.ptr(), n, rows, n, k, true).unwrap();
        lin.linear_q4(&stream, d_x.ptr(), k, &w_q4, d_out_q4.ptr(), n, rows, true).unwrap();

        let mut h_bf16 = vec![0.0f32; rows * n];
        let mut h_q4 = vec![0.0f32; rows * n];
        unsafe {
            stream.dtoh_async(h_bf16.as_mut_ptr() as *mut u8, d_out_bf16.ptr(), rows * n * 4).unwrap();
            stream.dtoh_async(h_q4.as_mut_ptr() as *mut u8, d_out_q4.ptr(), rows * n * 4).unwrap();
        }
        stream.synchronize().unwrap();

        let cos_bf16 = cos_sim(&h_bf16, &y_ref);
        let cos_q4 = cos_sim(&h_q4, &y_ref);

        // Also compute exact CPU Q4 dequant reference to prove GPU pack + GEMM is bit-accurate!
        let mut y_q4_cpu = vec![0.0f32; rows * n];
        let mut w_deq = vec![0.0f32; n * k];
        for row in 0..n {
            for grp in 0..(k / 64) {
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                for j in 0..64 {
                    let v = w_f32[row * k + grp * 64 + j];
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                let sc = if mx - mn > 1e-12 { (mx - mn) / 15.0 } else { 0.0 };
                for j in 0..64 {
                    let v = w_f32[row * k + grp * 64 + j];
                    let q = if sc > 0.0 { ((v - mn) / sc).round().clamp(0.0, 15.0) } else { 0.0 };
                    w_deq[row * k + grp * 64 + j] = q * sc + mn;
                }
            }
        }
        for r in 0..rows {
            for col in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += (x_f32[r * k + kk] as f64) * (w_deq[col * k + kk] as f64);
                }
                y_q4_cpu[r * n + col] = acc as f32;
            }
        }
        let cos_q4_vs_cpu_q4 = cos_sim(&h_q4, &y_q4_cpu);
        let cos_cpu_q4_vs_bf16 = cos_sim(&y_q4_cpu, &y_ref);
        println!(
            "[RTX 3090 linear] bf16={cos_bf16:.8}, q4_vs_bf16={cos_q4:.8}, cpu_q4_vs_bf16={cos_cpu_q4_vs_bf16:.8}, gpu_q4_vs_cpu_q4={cos_q4_vs_cpu_q4:.8}"
        );
        println!(
            "  sample y_ref[0..4]={:?} h_q4[0..4]={:?} y_q4_cpu[0..4]={:?}",
            &y_ref[0..4],
            &h_q4[0..4],
            &y_q4_cpu[0..4]
        );
        assert!(cos_bf16 > 0.999999, "BF16 linear mismatch: {cos_bf16}");
        assert!(
            cos_q4_vs_cpu_q4 > 0.999,
            "GPU Q4 != CPU Q4 oracle: {cos_q4_vs_cpu_q4}"
        );
        assert!(
            cos_q4 >= cos_cpu_q4_vs_bf16 - 0.001,
            "GPU Q4 quality below CPU Q4 oracle: gpu={cos_q4} cpu={cos_cpu_q4_vs_bf16}"
        );

        // Also test clamped SwiGLU (limit = 10.0)
        let g_h = [f32_to_bf16(15.0), f32_to_bf16(-2.0), f32_to_bf16(0.5)];
        let u_h = [f32_to_bf16(20.0), f32_to_bf16(-20.0), f32_to_bf16(2.0)];
        let d_g = ctx.alloc_device(6).unwrap();
        let d_u = ctx.alloc_device(6).unwrap();
        let d_o = ctx.alloc_device(6).unwrap();
        unsafe {
            stream.htod_async(d_g.ptr(), g_h.as_ptr() as *const u8, 6).unwrap();
            stream.htod_async(d_u.ptr(), u_h.as_ptr() as *const u8, 6).unwrap();
        }
        lin.swiglu_bf16(&stream, d_g.ptr(), d_u.ptr(), d_o.ptr(), 1, 3, 10.0).unwrap();
        let mut o_h = [0u16; 3];
        unsafe {
            stream.dtoh_async(o_h.as_mut_ptr() as *mut u8, d_o.ptr(), 6).unwrap();
        }
        stream.synchronize().unwrap();
        let o0 = bf16_to_f32(o_h[0]);
        let exp0 = (10.0f32 / (1.0 + (-10.0f32).exp())) * 10.0;
        assert!((o0 - exp0).abs() < 1.0, "SwiGLU clamp failed: got {o0}, expected {exp0}");

        // Also test sm_86 Tensor Core Q4 prefill path (rows = 21 >= 16, K = 1088 exercises 16-group + tail!)
        let tc_rows = 21usize;
        let tc_n = 131usize;
        let tc_k = 1088usize;
        let mut tx_bf16 = vec![0u16; tc_rows * tc_k];
        let mut tx_f32 = vec![0.0f32; tc_rows * tc_k];
        for i in 0..tc_rows * tc_k {
            let b = f32_to_bf16((((i * 31 + 17) % 197) as f32 - 98.0) * 0.012);
            tx_bf16[i] = b;
            tx_f32[i] = bf16_to_f32(b);
        }
        let mut tw_bf16 = vec![0u16; tc_n * tc_k];
        let mut tw_f32 = vec![0.0f32; tc_n * tc_k];
        for i in 0..tc_n * tc_k {
            let b = f32_to_bf16((((i * 67 + 5) % 241) as f32 - 120.0) * 0.009);
            tw_bf16[i] = b;
            tw_f32[i] = bf16_to_f32(b);
        }
        let d_tx = ctx.alloc_device(tx_bf16.len() * 2).unwrap();
        let d_tw = ctx.alloc_device(tw_bf16.len() * 2).unwrap();
        let d_ty_tc = ctx.alloc_device(tc_rows * tc_n * 4).unwrap();
        let d_ty_bf = ctx.alloc_device(tc_rows * tc_n * 4).unwrap();
        let d_ty_q4_ref = ctx.alloc_device(tc_rows * tc_n * 4).unwrap();
        unsafe {
            stream.htod_async(d_tx.ptr(), tx_bf16.as_ptr() as *const u8, tx_bf16.len() * 2).unwrap();
            stream.htod_async(d_tw.ptr(), tw_bf16.as_ptr() as *const u8, tw_bf16.len() * 2).unwrap();
        }
        let tw_q4 = lin.pack_bf16_to_q4(&ctx, &stream, d_tw.ptr(), tc_n, tc_k).unwrap();
        lin.linear_q4(&stream, d_tx.ptr(), tc_k, &tw_q4, d_ty_tc.ptr(), tc_n, tc_rows, true).unwrap();
        // Compare TC Q4 against scalar Q4 (15 rows + 6 rows) AND unquantized BF16!
        lin.linear_q4(&stream, d_tx.ptr(), tc_k, &tw_q4, d_ty_q4_ref.ptr(), tc_n, 15, true).unwrap();
        lin.linear_q4(&stream, d_tx.at(15 * tc_k * 2), tc_k, &tw_q4, d_ty_q4_ref.at(15 * tc_n * 4), tc_n, 6, true).unwrap();
        lin.linear_bf16(&stream, d_tx.ptr(), tc_k, d_tw.ptr(), d_ty_bf.ptr(), tc_n, tc_rows, tc_n, tc_k, true).unwrap();
        let mut h_ty_tc = vec![0.0f32; tc_rows * tc_n];
        let mut h_ty_q4 = vec![0.0f32; tc_rows * tc_n];
        let mut h_ty_bf = vec![0.0f32; tc_rows * tc_n];
        unsafe {
            stream.dtoh_async(h_ty_tc.as_mut_ptr() as *mut u8, d_ty_tc.ptr(), tc_rows * tc_n * 4).unwrap();
            stream.dtoh_async(h_ty_q4.as_mut_ptr() as *mut u8, d_ty_q4_ref.ptr(), tc_rows * tc_n * 4).unwrap();
            stream.dtoh_async(h_ty_bf.as_mut_ptr() as *mut u8, d_ty_bf.ptr(), tc_rows * tc_n * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let cos_tc_vs_q4 = cos_sim(&h_ty_tc, &h_ty_q4);
        let cos_tc_vs_bf = cos_sim(&h_ty_tc, &h_ty_bf);
        println!(
            "[RTX 3090 linear_q4_tc mma.sync.m16n8k16] rows={tc_rows} n={tc_n} k={tc_k} vs_q4={cos_tc_vs_q4:.8} vs_bf16={cos_tc_vs_bf:.8}"
        );
        assert!(cos_tc_vs_q4 > 0.99999, "Tensor Core Q4 != Scalar Q4: {cos_tc_vs_q4}");
        assert!(cos_tc_vs_bf > 0.990, "Tensor Core Q4 vs BF16 too low: {cos_tc_vs_bf}");

        // Test Q3 (3.50 bpw, gs=64) packer + 16-group decode + Tensor Core m16n8k16 parity!
        let tw_q3 = lin.pack_bf16_to_q3(&ctx, &stream, d_tw.ptr(), tc_n, tc_k).unwrap();
        let d_ty_q3_tc = ctx.alloc_device(tc_rows * tc_n * 4).unwrap();
        let d_ty_q3_ref = ctx.alloc_device(tc_rows * tc_n * 4).unwrap();
        lin.linear_q3(&stream, d_tx.ptr(), tc_k, &tw_q3, d_ty_q3_tc.ptr(), tc_n, tc_rows, true).unwrap();
        // Exercise BOTH nr==1 fast 16-group path (row 0) AND multi-row scalar path (rows 1..21)!
        lin.linear_q3(&stream, d_tx.ptr(), tc_k, &tw_q3, d_ty_q3_ref.ptr(), tc_n, 1, true).unwrap();
        lin.linear_q3(&stream, d_tx.at(tc_k * 2), tc_k, &tw_q3, d_ty_q3_ref.at(tc_n * 4), tc_n, 15, true).unwrap();
        lin.linear_q3(&stream, d_tx.at(16 * tc_k * 2), tc_k, &tw_q3, d_ty_q3_ref.at(16 * tc_n * 4), tc_n, 5, true).unwrap();
        let mut h_q3_tc = vec![0.0f32; tc_rows * tc_n];
        let mut h_q3_ref = vec![0.0f32; tc_rows * tc_n];
        unsafe {
            stream.dtoh_async(h_q3_tc.as_mut_ptr() as *mut u8, d_ty_q3_tc.ptr(), tc_rows * tc_n * 4).unwrap();
            stream.dtoh_async(h_q3_ref.as_mut_ptr() as *mut u8, d_ty_q3_ref.ptr(), tc_rows * tc_n * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let cos_q3_tc_vs_ref = cos_sim(&h_q3_tc, &h_q3_ref);
        let cos_q3_vs_bf = cos_sim(&h_q3_tc, &h_ty_bf);
        println!(
            "[RTX 3090 linear_q3 3.50bpw] tc_vs_decode={cos_q3_tc_vs_ref:.8} vs_bf16={cos_q3_vs_bf:.8}"
        );
        assert!(cos_q3_tc_vs_ref > 0.99999, "Tensor Core Q3 != Decode Q3: {cos_q3_tc_vs_ref}");
        assert!(cos_q3_vs_bf > 0.975, "Q3 vs BF16 too low: {cos_q3_vs_bf}");

        // Milestone 6: Test 64-row TC64 kernels (rows = 69 -> 1 full 64-row tile + 5-row tail!) for BOTH Q4 & Q3!
        let r64 = 69usize;
        let x64: Vec<u16> = (0..r64 * tc_k)
            .map(|i| f32_to_bf16((((i * 29 + 11) % 199) as f32 - 99.0) * 0.011))
            .collect();
        let d_x64 = ctx.alloc_device(x64.len() * 2).unwrap();
        let d_y64_q4 = ctx.alloc_device(r64 * tc_n * 4).unwrap();
        let d_y64_q4_ref = ctx.alloc_device(r64 * tc_n * 4).unwrap();
        let d_y64_q3 = ctx.alloc_device(r64 * tc_n * 4).unwrap();
        let d_y64_q3_ref = ctx.alloc_device(r64 * tc_n * 4).unwrap();
        unsafe {
            stream.htod_async(d_x64.ptr(), x64.as_ptr() as *const u8, x64.len() * 2).unwrap();
        }
        lin.linear_q4(&stream, d_x64.ptr(), tc_k, &tw_q4, d_y64_q4.ptr(), tc_n, r64, true).unwrap();
        lin.linear_q3(&stream, d_x64.ptr(), tc_k, &tw_q3, d_y64_q3.ptr(), tc_n, r64, true).unwrap();
        for off in (0..r64).step_by(16) {
            let m = (r64 - off).min(16);
            lin.linear_q4(&stream, d_x64.at(off * tc_k * 2), tc_k, &tw_q4, d_y64_q4_ref.at(off * tc_n * 4), tc_n, m, true).unwrap();
            lin.linear_q3(&stream, d_x64.at(off * tc_k * 2), tc_k, &tw_q3, d_y64_q3_ref.at(off * tc_n * 4), tc_n, m, true).unwrap();
        }
        let mut h64_q4 = vec![0.0f32; r64 * tc_n];
        let mut h64_q4_ref = vec![0.0f32; r64 * tc_n];
        let mut h64_q3 = vec![0.0f32; r64 * tc_n];
        let mut h64_q3_ref = vec![0.0f32; r64 * tc_n];
        unsafe {
            stream.dtoh_async(h64_q4.as_mut_ptr() as *mut u8, d_y64_q4.ptr(), r64 * tc_n * 4).unwrap();
            stream.dtoh_async(h64_q4_ref.as_mut_ptr() as *mut u8, d_y64_q4_ref.ptr(), r64 * tc_n * 4).unwrap();
            stream.dtoh_async(h64_q3.as_mut_ptr() as *mut u8, d_y64_q3.ptr(), r64 * tc_n * 4).unwrap();
            stream.dtoh_async(h64_q3_ref.as_mut_ptr() as *mut u8, d_y64_q3_ref.ptr(), r64 * tc_n * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let c_q4_64 = cos_sim(&h64_q4, &h64_q4_ref);
        let c_q3_64 = cos_sim(&h64_q3, &h64_q3_ref);
        // Also test BF16 TC64 (rows = 69) vs exact scalar BF16 (4-row slices)!
        let d_y64_bf = ctx.alloc_device(r64 * tc_n * 4).unwrap();
        let d_y64_bf_ref = ctx.alloc_device(r64 * tc_n * 4).unwrap();
        lin.linear_bf16(&stream, d_x64.ptr(), tc_k, d_tw.ptr(), d_y64_bf.ptr(), tc_n, r64, tc_n, tc_k, true).unwrap();
        for off in (0..r64).step_by(4) {
            let m = (r64 - off).min(4);
            lin.linear_bf16(&stream, d_x64.at(off * tc_k * 2), tc_k, d_tw.ptr(), d_y64_bf_ref.at(off * tc_n * 4), tc_n, m, tc_n, tc_k, true).unwrap();
        }
        let mut h64_bf = vec![0.0f32; r64 * tc_n];
        let mut h64_bf_ref = vec![0.0f32; r64 * tc_n];
        unsafe {
            stream.dtoh_async(h64_bf.as_mut_ptr() as *mut u8, d_y64_bf.ptr(), r64 * tc_n * 4).unwrap();
            stream.dtoh_async(h64_bf_ref.as_mut_ptr() as *mut u8, d_y64_bf_ref.ptr(), r64 * tc_n * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let c_bf_64 = cos_sim(&h64_bf, &h64_bf_ref);
        println!("[RTX 3090 linear_q4/q3/bf16 tc64 64x128] rows={r64} q4_cos={c_q4_64:.8} q3_cos={c_q3_64:.8} bf16_cos={c_bf_64:.8}");
        assert!(c_q4_64 > 0.99998, "Q4 tc64 mismatch: {c_q4_64}");
        assert!(c_q3_64 > 0.99998, "Q3 tc64 mismatch: {c_q3_64}");
        assert!(c_bf_64 > 0.999999, "BF16 tc64 mismatch: {c_bf_64}");

        // Wide-N double-buffered cp.async m8 + row_slice test (rows = 5, N = 4096, K = 1536 -> 3 chunks!)
        // Three 512-K chunks exercise prologue, `wait_group 1`, SMEM stage reuse, and final drain under compute-sanitizer.
        let (rw, nw, kw) = (5usize, 4096usize, 1536usize);
        let xw: Vec<u16> = (0..9 * kw)
            .map(|i| f32_to_bf16((((i * 37 + 5) % 197) as f32 - 98.0) * 0.012))
            .collect();
        let ww: Vec<u16> = (0..nw * kw)
            .map(|i| f32_to_bf16((((i * 61 + 13) % 241) as f32 - 120.0) * 0.007))
            .collect();
        let d_xw = ctx.alloc_device(xw.len() * 2).unwrap();
        let d_ww = ctx.alloc_device(ww.len() * 2).unwrap();
        unsafe {
            stream.htod_async(d_xw.ptr(), xw.as_ptr() as *const u8, xw.len() * 2).unwrap();
            stream.htod_async(d_ww.ptr(), ww.as_ptr() as *const u8, ww.len() * 2).unwrap();
        }
        let w_q4_wide = lin.pack_bf16_to_q4(&ctx, &stream, d_ww.ptr(), nw, kw).unwrap();
        let d_yw = ctx.alloc_device(rw * nw * 4).unwrap();
        let d_ym1 = ctx.alloc_device(nw * 4).unwrap();
        let d_yw_tc = ctx.alloc_device(9 * nw * 4).unwrap();
        let d_yw_bf = ctx.alloc_device(rw * nw * 4).unwrap();
        let d_yslice = ctx.alloc_device(rw * 1024 * 4).unwrap();
        lin.linear_q4(&stream, d_xw.ptr(), kw, &w_q4_wide, d_yw.ptr(), nw, rw, true).unwrap();
        lin.linear_q4(&stream, d_xw.ptr(), kw, &w_q4_wide, d_ym1.ptr(), nw, 1, true).unwrap();
        lin.linear_q4(&stream, d_xw.ptr(), kw, &w_q4_wide, d_yw_tc.ptr(), nw, 9, true).unwrap();
        lin.linear_bf16(&stream, d_xw.ptr(), kw, d_ww.ptr(), d_yw_bf.ptr(), nw, rw, nw, kw, true).unwrap();
        lin.linear_q4_row_slice(&stream, d_xw.ptr(), kw, &w_q4_wide, 2048, 1024, d_yslice.ptr(), 1024, rw, true).unwrap();
        let mut h_yw = vec![0.0f32; rw * nw];
        let mut h_ym1 = vec![0.0f32; nw];
        let mut h_yw_tc = vec![0.0f32; rw * nw];
        let mut h_yw_bf = vec![0.0f32; rw * nw];
        let mut h_yslice = vec![0.0f32; rw * 1024];
        unsafe {
            stream.dtoh_async(h_yw.as_mut_ptr() as *mut u8, d_yw.ptr(), h_yw.len() * 4).unwrap();
            stream.dtoh_async(h_ym1.as_mut_ptr() as *mut u8, d_ym1.ptr(), h_ym1.len() * 4).unwrap();
            stream.dtoh_async(h_yw_tc.as_mut_ptr() as *mut u8, d_yw_tc.ptr(), h_yw_tc.len() * 4).unwrap();
            stream.dtoh_async(h_yw_bf.as_mut_ptr() as *mut u8, d_yw_bf.ptr(), h_yw_bf.len() * 4).unwrap();
            stream.dtoh_async(h_yslice.as_mut_ptr() as *mut u8, d_yslice.ptr(), h_yslice.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        for j in 0..nw {
            assert_eq!(
                h_ym1[j].to_bits(),
                h_yw[j].to_bits(),
                "rows=1 vs rows=5 m8 bit mismatch at col {j}: m1={} m5={}",
                h_ym1[j],
                h_yw[j]
            );
        }
        let c_m8_tc = cos_sim(&h_yw, &h_yw_tc);
        let c_wide = cos_sim(&h_yw, &h_yw_bf);
        let mut h_yw_sub = Vec::with_capacity(rw * 1024);
        for r in 0..rw {
            h_yw_sub.extend_from_slice(&h_yw[r * nw + 2048..r * nw + 3072]);
        }
        let c_slice = cos_sim(&h_yslice, &h_yw_sub);
        println!("[RTX 3090 linear_q4_tc_m8 + slice] K={kw} m8_vs_q4tc={c_m8_tc:.8} m8_vs_bf16={c_wide:.8} slice_vs_m8={c_slice:.8} m1_vs_m5=bit-exact");
        assert!(c_m8_tc > 0.999999, "m8 vs q4_tc mismatch: {c_m8_tc}");
        assert!(c_wide > 0.985, "m8 vs bf16 mismatch: {c_wide}");
        assert!(c_slice > 0.999999, "row_slice mismatch: {c_slice}");

        // Regression test (S2 + S5 + S17): two-group near-tie fixture where FP32 GEMV vs BF16 m8 flips argmax
        // (GEMV logits ~[0.99987793, 1.0] -> token 1, m8 logits ~[1.00012207, 1.0] -> token 0), proving:
        // 1) rows=1 and rows=8 both take m8 and match bit-for-bit (same argmax = 0)
        // 2) misaligned x_ptr (+4B) falls cleanly to the scalar-safe GEMV path (argmax = 1) with 0 memcheck errors.
        {
            let (nt_n, nt_k) = (256usize, 512usize);
            let mut w_nt = vec![f32_to_bf16(0.0); nt_n * nt_k];
            // Row 0: group 0 spans [0, 1] -> 15 * fp16(1/15) = 0.99975586 (FP32) vs 1.0 (BF16); group 1 adds 2^-13!
            w_nt[1] = f32_to_bf16(1.0);
            w_nt[64] = f32_to_bf16(1.0 / 8192.0);
            // Row 1: constant 1.0 across group 1 (scale=0, zero=1.0 -> exact 1.0 in BOTH GEMV and m8!)
            for c in 64..128 {
                w_nt[nt_k + c] = f32_to_bf16(1.0);
            }
            let mut x_nt = vec![f32_to_bf16(0.0); 8 * nt_k];
            for r in 0..8 {
                x_nt[r * nt_k + 1] = f32_to_bf16(1.0);
                x_nt[r * nt_k + 64] = f32_to_bf16(1.0);
            }
            let d_wnt = ctx.alloc_device(w_nt.len() * 2).unwrap();
            let d_xnt = ctx.alloc_device(x_nt.len() * 2).unwrap();
            let d_xmis = ctx.alloc_device(nt_k * 2 + 4).unwrap();
            let d_y1 = ctx.alloc_device(nt_n * 4).unwrap();
            let d_y8 = ctx.alloc_device(8 * nt_n * 4).unwrap();
            let d_ymis = ctx.alloc_device(nt_n * 4).unwrap();
            unsafe {
                stream.htod_async(d_wnt.ptr(), w_nt.as_ptr() as *const u8, w_nt.len() * 2).unwrap();
                stream.htod_async(d_xnt.ptr(), x_nt.as_ptr() as *const u8, x_nt.len() * 2).unwrap();
                stream.htod_async(d_xmis.at(4), x_nt.as_ptr() as *const u8, nt_k * 2).unwrap();
            }
            let w_nt_q4 = lin.pack_bf16_to_q4(&ctx, &stream, d_wnt.ptr(), nt_n, nt_k).unwrap();
            lin.linear_q4(&stream, d_xnt.ptr(), nt_k, &w_nt_q4, d_y1.ptr(), nt_n, 1, true).unwrap();
            lin.linear_q4(&stream, d_xnt.ptr(), nt_k, &w_nt_q4, d_y8.ptr(), nt_n, 8, true).unwrap();
            lin.linear_q4(&stream, d_xmis.at(4), nt_k, &w_nt_q4, d_ymis.ptr(), nt_n, 1, true).unwrap();
            let mut h_y1 = vec![0.0f32; nt_n];
            let mut h_y8 = vec![0.0f32; 8 * nt_n];
            let mut h_ymis = vec![0.0f32; nt_n];
            unsafe {
                stream.dtoh_async(h_y1.as_mut_ptr() as *mut u8, d_y1.ptr(), h_y1.len() * 4).unwrap();
                stream.dtoh_async(h_y8.as_mut_ptr() as *mut u8, d_y8.ptr(), h_y8.len() * 4).unwrap();
                stream.dtoh_async(h_ymis.as_mut_ptr() as *mut u8, d_ymis.ptr(), h_ymis.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();
            let argmax = |v: &[f32]| -> usize {
                v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
            };
            assert_eq!(argmax(&h_y1), 0, "m1 argmax should select token 0 (logits={:?})", &h_y1[..2]);
            assert_eq!(argmax(&h_y8[..nt_n]), 0, "m8 argmax should select token 0 (logits={:?})", &h_y8[..2]);
            assert_eq!(argmax(&h_ymis), 1, "GEMV fixture should flip argmax to token 1 (logits={:?})", &h_ymis[..2]);
            for j in 0..nt_n {
                assert_eq!(h_y1[j].to_bits(), h_y8[j].to_bits(), "near-tie m1 vs m8 bit diff at col {j}");
                assert!((h_ymis[j] - h_y1[j]).abs() < 1e-3, "misaligned fallback diff at col {j}");
            }
        }

        // Milestone 8: Test 16x64 native BF16 TC16 path (rows = 11, N = 1024, K = 128 -> KDA f_b/g_b shape!)
        let (r16, n16, k16) = (11usize, 1024usize, 128usize);
        let x16: Vec<u16> = (0..r16 * k16)
            .map(|i| f32_to_bf16((((i * 41 + 9) % 193) as f32 - 96.0) * 0.014))
            .collect();
        let w16: Vec<u16> = (0..n16 * k16)
            .map(|i| f32_to_bf16((((i * 73 + 3) % 239) as f32 - 119.0) * 0.008))
            .collect();
        let d_x16 = ctx.alloc_device(x16.len() * 2).unwrap();
        let d_w16 = ctx.alloc_device(w16.len() * 2).unwrap();
        let d_y16_tc = ctx.alloc_device(r16 * n16 * 4).unwrap();
        let d_y16_ref = ctx.alloc_device(r16 * n16 * 4).unwrap();
        unsafe {
            stream.htod_async(d_x16.ptr(), x16.as_ptr() as *const u8, x16.len() * 2).unwrap();
            stream.htod_async(d_w16.ptr(), w16.as_ptr() as *const u8, w16.len() * 2).unwrap();
        }
        lin.linear_bf16(&stream, d_x16.ptr(), k16, d_w16.ptr(), d_y16_tc.ptr(), n16, r16, n16, k16, true).unwrap();
        for off in (0..r16).step_by(4) {
            let m = (r16 - off).min(4);
            lin.linear_bf16(&stream, d_x16.at(off * k16 * 2), k16, d_w16.ptr(), d_y16_ref.at(off * n16 * 4), n16, m, n16, k16, true).unwrap();
        }
        let mut h16_tc = vec![0.0f32; r16 * n16];
        let mut h16_ref = vec![0.0f32; r16 * n16];
        unsafe {
            stream.dtoh_async(h16_tc.as_mut_ptr() as *mut u8, d_y16_tc.ptr(), r16 * n16 * 4).unwrap();
            stream.dtoh_async(h16_ref.as_mut_ptr() as *mut u8, d_y16_ref.ptr(), r16 * n16 * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let c_bf_16 = cos_sim(&h16_tc, &h16_ref);
        println!("[RTX 3090 linear_bf16_tc16 16x64] rows={r16} n={n16} k={k16} bf16_cos={c_bf_16:.8}");
        assert!(c_bf_16 > 0.999999, "BF16 tc16 mismatch: {c_bf_16}");
    }

    #[test]
    fn gpu_lora_merge_bf16_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).expect("load linear_q4.cubin");

        // Non-multiples of tile (8, 32, 32) to exercise all boundary tails!
        let (n, k, r) = (133usize, 261usize, 37usize);
        let scale = 2.0f32;
        let mut w_bf16 = vec![0u16; n * k];
        let mut w_f64 = vec![0.0f64; n * k];
        for i in 0..n * k {
            let b = f32_to_bf16((((i * 37 + 13) % 211) as f32 - 105.0) * 0.008);
            w_bf16[i] = b;
            w_f64[i] = bf16_to_f32(b) as f64;
        }
        let a_f32: Vec<f32> = (0..r * k)
            .map(|i| (((i * 23 + 5) % 197) as f32 - 98.0) * 0.005)
            .collect();
        let b_f32: Vec<f32> = (0..n * r)
            .map(|i| (((i * 59 + 11) % 193) as f32 - 96.0) * 0.004)
            .collect();

        // CPU FP64 reference rounded to BF16
        let mut ref_f32 = vec![0.0f32; n * k];
        for row in 0..n {
            for col in 0..k {
                let mut acc = 0.0f64;
                for ri in 0..r {
                    acc += (b_f32[row * r + ri] as f64) * (a_f32[ri * k + col] as f64);
                }
                let merged = (w_f64[row * k + col] + (scale as f64) * acc) as f32;
                ref_f32[row * k + col] = bf16_to_f32(f32_to_bf16(merged));
            }
        }

        let d_w = ctx.alloc_device(w_bf16.len() * 2).unwrap();
        let d_a = ctx.alloc_device(a_f32.len() * 4).unwrap();
        let d_b = ctx.alloc_device(b_f32.len() * 4).unwrap();
        unsafe {
            stream.htod_async(d_w.ptr(), w_bf16.as_ptr() as *const u8, w_bf16.len() * 2).unwrap();
            stream.htod_async(d_a.ptr(), a_f32.as_ptr() as *const u8, a_f32.len() * 4).unwrap();
            stream.htod_async(d_b.ptr(), b_f32.as_ptr() as *const u8, b_f32.len() * 4).unwrap();
        }
        lin.lora_merge_bf16(&stream, d_w.ptr(), d_a.ptr(), d_b.ptr(), n, k, r, scale)
            .unwrap();
        let mut gpu_bf16 = vec![0u16; n * k];
        unsafe {
            stream
                .dtoh_async(gpu_bf16.as_mut_ptr() as *mut u8, d_w.ptr(), gpu_bf16.len() * 2)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_f32: Vec<f32> = gpu_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        let c = cos_sim(&gpu_f32, &ref_f32);
        let max_err = gpu_f32
            .iter()
            .zip(ref_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("[RTX 3090 lora_merge_bf16] n={n} k={k} r={r} cos={c:.8} max_abs_err={max_err:.6e}");
        assert!(c > 0.999999, "lora_merge_bf16 cos too low: {c}");
        assert!(max_err < 1e-2, "lora_merge_bf16 max_err too high: {max_err}");

        // Chunked row-slice LoRA merge (exact path used by Qwen3.8-27B EXL3 chunked dequant) must match full merge bit-for-bit!
        let d_w_chunk = ctx.alloc_device(w_bf16.len() * 2).unwrap();
        unsafe {
            stream
                .htod_async(d_w_chunk.ptr(), w_bf16.as_ptr() as *const u8, w_bf16.len() * 2)
                .unwrap();
        }
        let mut n0 = 0usize;
        while n0 < n {
            let nc = (n - n0).min(47);
            lin.lora_merge_bf16(
                &stream,
                d_w_chunk.at(n0 * k * 2),
                d_a.ptr(),
                d_b.at(n0 * r * 4),
                nc,
                k,
                r,
                scale,
            )
            .unwrap();
            n0 += nc;
        }
        let mut gpu_chunk_bf16 = vec![0u16; n * k];
        unsafe {
            stream
                .dtoh_async(gpu_chunk_bf16.as_mut_ptr() as *mut u8, d_w_chunk.ptr(), gpu_chunk_bf16.len() * 2)
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(gpu_chunk_bf16, gpu_bf16, "chunked lora_merge_bf16 diverged from full merge");
    }

    #[test]
    fn gpu_q3_pack_into_and_row_slice_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).expect("load linear_q4.cubin");

        let (rows, n, k) = (7usize, 512usize, 512usize);
        let x_bf16: Vec<u16> = (0..rows * k)
            .map(|i| f32_to_bf16((((i * 29 + 11) % 227) as f32 - 113.0) * 0.011))
            .collect();
        let w_bf16: Vec<u16> = (0..n * k)
            .map(|i| f32_to_bf16((((i * 43 + 7) % 233) as f32 - 116.0) * 0.009))
            .collect();

        let d_x = ctx.alloc_device(x_bf16.len() * 2).unwrap();
        let d_w = ctx.alloc_device(w_bf16.len() * 2).unwrap();
        unsafe {
            stream.htod_async(d_x.ptr(), x_bf16.as_ptr() as *const u8, x_bf16.len() * 2).unwrap();
            stream.htod_async(d_w.ptr(), w_bf16.as_ptr() as *const u8, w_bf16.len() * 2).unwrap();
        }

        // Pack in 2 chunks via pack_bf16_to_q3_into and compare bit-exact against one-shot pack_bf16_to_q3
        let w_full = lin.pack_bf16_to_q3(&ctx, &stream, d_w.ptr(), n, k).unwrap();
        let q_row_bytes = (k / 64) * 24;
        let sm_row_bytes = (k / 64) * 4;
        let q_bytes = n * q_row_bytes;
        let sm_bytes = n * sm_row_bytes;
        let w_chunked = Q3Weight {
            qdata: ctx.alloc_device(q_bytes).unwrap(),
            scales: ctx.alloc_device(sm_bytes).unwrap(),
            n,
            k,
        };
        let chunk = 192usize;
        let mut n0 = 0usize;
        while n0 < n {
            let nc = (n - n0).min(chunk);
            lin.pack_bf16_to_q3_into(
                &stream,
                d_w.at(n0 * k * 2),
                w_chunked.qdata.at(n0 * q_row_bytes),
                w_chunked.scales.at(n0 * sm_row_bytes),
                nc,
                k,
            )
            .unwrap();
            n0 += nc;
        }

        let mut q_a = vec![0u8; q_bytes];
        let mut q_b = vec![0u8; q_bytes];
        let mut sm_a = vec![0u8; sm_bytes];
        let mut sm_b = vec![0u8; sm_bytes];
        unsafe {
            stream.dtoh_async(q_a.as_mut_ptr(), w_full.qdata.ptr(), q_bytes).unwrap();
            stream.dtoh_async(q_b.as_mut_ptr(), w_chunked.qdata.ptr(), q_bytes).unwrap();
            stream.dtoh_async(sm_a.as_mut_ptr(), w_full.scales.ptr(), sm_bytes).unwrap();
            stream.dtoh_async(sm_b.as_mut_ptr(), w_chunked.scales.ptr(), sm_bytes).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(q_a, q_b, "chunked Q3 qdata mismatch");
        assert_eq!(sm_a, sm_b, "chunked Q3 scales_mins mismatch");

        // Verify linear_q3_row_slice matches linear_q3 slice bit-for-bit
        let (row_off, sub_n) = (128usize, 256usize);
        let d_y_full = ctx.alloc_device(rows * n * 4).unwrap();
        let d_y_sub = ctx.alloc_device(rows * sub_n * 4).unwrap();
        lin.linear_q3(&stream, d_x.ptr(), k, &w_chunked, d_y_full.ptr(), n, rows, true).unwrap();
        lin.linear_q3_row_slice(&stream, d_x.ptr(), k, &w_chunked, row_off, sub_n, d_y_sub.ptr(), sub_n, rows, true)
            .unwrap();
        let mut h_full = vec![0.0f32; rows * n];
        let mut h_sub = vec![0.0f32; rows * sub_n];
        unsafe {
            stream.dtoh_async(h_full.as_mut_ptr() as *mut u8, d_y_full.ptr(), h_full.len() * 4).unwrap();
            stream.dtoh_async(h_sub.as_mut_ptr() as *mut u8, d_y_sub.ptr(), h_sub.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        for r in 0..rows {
            for c in 0..sub_n {
                assert_eq!(
                    h_sub[r * sub_n + c].to_bits(),
                    h_full[r * n + row_off + c].to_bits(),
                    "Q3 row_slice mismatch at ({r}, {c})"
                );
            }
        }
    }

    #[test]
    fn gpu_q4_tc_m8_k_mod_256_tail_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).expect("load linear_q4.cubin");

        for &(rows, n, k) in &[(8usize, 512usize, 2304usize), (5usize, 130usize, 256usize)] {
            let x_bf16: Vec<u16> = (0..rows * k)
                .map(|i| f32_to_bf16((((i * 31 + 17) % 251) as f32 - 125.0) * 0.008))
                .collect();
            let w_bf16: Vec<u16> = (0..n * k)
                .map(|i| f32_to_bf16((((i * 47 + 13) % 241) as f32 - 120.0) * 0.007))
                .collect();
            let d_x = ctx.alloc_device(16 * k * 2).unwrap();
            let d_w = ctx.alloc_device(w_bf16.len() * 2).unwrap();
            let mut x_pad = vec![0u16; 16 * k];
            x_pad[..rows * k].copy_from_slice(&x_bf16);
            unsafe {
                stream.htod_async(d_x.ptr(), x_pad.as_ptr() as *const u8, x_pad.len() * 2).unwrap();
                stream.htod_async(d_w.ptr(), w_bf16.as_ptr() as *const u8, w_bf16.len() * 2).unwrap();
            }
            let w_q4 = lin.pack_bf16_to_q4(&ctx, &stream, d_w.ptr(), n, k).unwrap();
            let d_y_m8 = ctx.alloc_device(rows * n * 4).unwrap();
            let d_y_m1 = ctx.alloc_device(n * 4).unwrap();
            let d_y_tc16 = ctx.alloc_device(16 * n * 4).unwrap();
            let d_y_ref = ctx.alloc_device(rows * n * 4).unwrap();
            lin.linear_q4(&stream, d_x.ptr(), k, &w_q4, d_y_m8.ptr(), n, rows, true).unwrap();
            lin.linear_q4(&stream, d_x.ptr(), k, &w_q4, d_y_m1.ptr(), n, 1, true).unwrap();
            lin.linear_q4(&stream, d_x.ptr(), k, &w_q4, d_y_tc16.ptr(), n, 16, true).unwrap();
            lin.linear_bf16(&stream, d_x.ptr(), k, d_w.ptr(), d_y_ref.ptr(), n, rows, n, k, true).unwrap();
            let mut h_m8 = vec![0.0f32; rows * n];
            let mut h_m1 = vec![0.0f32; n];
            let mut h_tc16 = vec![0.0f32; 16 * n];
            let mut h_ref = vec![0.0f32; rows * n];
            unsafe {
                stream.dtoh_async(h_m8.as_mut_ptr() as *mut u8, d_y_m8.ptr(), h_m8.len() * 4).unwrap();
                stream.dtoh_async(h_m1.as_mut_ptr() as *mut u8, d_y_m1.ptr(), h_m1.len() * 4).unwrap();
                stream.dtoh_async(h_tc16.as_mut_ptr() as *mut u8, d_y_tc16.ptr(), h_tc16.len() * 4).unwrap();
                stream.dtoh_async(h_ref.as_mut_ptr() as *mut u8, d_y_ref.ptr(), h_ref.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();
            // Serial m=1 and batched m=rows must be 100% bit-exact on row 0
            for c in 0..n {
                assert_eq!(
                    h_m1[c].to_bits(),
                    h_m8[c].to_bits(),
                    "K={k} m=1 vs m={rows} bit mismatch at col {c}"
                );
            }
            // Exact match against m3tis_linear_q4_tc (rows=16) on the exact same Q4 weights!
            let mut max_err = 0.0f32;
            for i in 0..rows * n {
                max_err = max_err.max((h_m8[i] - h_tc16[i]).abs());
            }
            assert!(
                max_err < 1e-4,
                "K={k} Q4 tc_m8 vs tc16 max_err too high: {max_err} (m8[0]={} tc16[0]={} ref[0]={})",
                h_m8[0], h_tc16[0], h_ref[0]
            );
            // High cosine vs BF16 reference (Q4 quantization noise only)
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in h_m8.iter().zip(h_ref.iter()) {
                dot += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            println!("[RTX 3090 Q4 tc_m8 K={k} rows={rows} N={n}] max_err_vs_tc16={max_err:.2e} cos_vs_bf16={cos:.6}");
            assert!(cos > 0.98, "K={k} Q4 m8 vs BF16 cosine too low: {cos}");
        }
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127;
        let mant = bits & 0x007f_ffff;
        if exp > 15 {
            return sign | 0x7c00;
        }
        if exp < -14 {
            return sign;
        }
        let h_exp = ((exp + 15) as u16) << 10;
        let round = (mant + 0x0000_1000) >> 13;
        sign | (h_exp + (round as u16))
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h as u32) & 0x8000) << 16;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x03ff) as u32;
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let val = (mant as f32) * 2.0f32.powi(-24);
                if sign != 0 { -val } else { val }
            }
        } else if exp == 31 {
            f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        }
    }

    #[test]
    fn gpu_lora_add_inplace_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).expect("load linear_q4.cubin");

        let cases = [
            // (rows, k, n, rank, x_is_f16, y_is_f16)
            (1usize, 256usize, 512usize, 32usize, false, true),
            (4, 256, 512, 32, false, true),
            (17, 256, 515, 32, false, true),
            (1, 384, 256, 32, true, false),
            (13, 384, 259, 160, true, false), // rank > 128 multi-tile + unaligned N
            (5, 192, 200, 160, false, false),
        ];

        for &(rows, k, n, rank, x_is_f16, y_is_f16) in &cases {
            let x_f32: Vec<f32> = (0..rows * k)
                .map(|i| (((i * 19 + 7) % 199) as f32 - 99.0) * 0.015)
                .collect();
            let x_f16: Vec<u16> = x_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
            let x_eff: Vec<f32> = if x_is_f16 {
                x_f16.iter().map(|&h| f16_bits_to_f32(h)).collect()
            } else {
                x_f32.clone()
            };

            let a_f32: Vec<f32> = (0..rank * k)
                .map(|i| (((i * 23 + 3) % 131) as f32 - 65.0) * 0.008)
                .collect();
            let b_t_f32: Vec<f32> = (0..rank * n)
                .map(|i| (((i * 31 + 11) % 137) as f32 - 68.0) * 0.009)
                .collect();

            let y0_f32: Vec<f32> = (0..rows * n)
                .map(|i| (((i * 17 + 5) % 211) as f32 - 105.0) * 0.02)
                .collect();
            let y0_f16: Vec<u16> = y0_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
            let y0_eff: Vec<f32> = if y_is_f16 {
                y0_f16.iter().map(|&h| f16_bits_to_f32(h)).collect()
            } else {
                y0_f32.clone()
            };

            // CPU reference
            let mut ref_mid = vec![0.0f32; rows * rank];
            for row in 0..rows {
                for r in 0..rank {
                    let mut s = 0.0f64;
                    for j in 0..k {
                        s += (x_eff[row * k + j] as f64) * (a_f32[r * k + j] as f64);
                    }
                    ref_mid[row * rank + r] = s as f32;
                }
            }
            let mut ref_y = vec![0.0f32; rows * n];
            for row in 0..rows {
                for col in 0..n {
                    let mut s = y0_eff[row * n + col] as f64;
                    for r in 0..rank {
                        s += (ref_mid[row * rank + r] as f64) * (b_t_f32[r * n + col] as f64);
                    }
                    ref_y[row * n + col] = s as f32;
                }
            }

            let d_x = if x_is_f16 {
                let b = ctx.alloc_device(x_f16.len() * 2).unwrap();
                unsafe { stream.htod_async(b.ptr(), x_f16.as_ptr() as *const u8, x_f16.len() * 2).unwrap() };
                b
            } else {
                let b = ctx.alloc_device(x_f32.len() * 4).unwrap();
                unsafe { stream.htod_async(b.ptr(), x_f32.as_ptr() as *const u8, x_f32.len() * 4).unwrap() };
                b
            };
            let d_a = ctx.alloc_device(a_f32.len() * 4).unwrap();
            let d_b_t = ctx.alloc_device(b_t_f32.len() * 4).unwrap();
            let d_mid = ctx.alloc_device(rows * rank * 4).unwrap();
            let d_y = if y_is_f16 {
                let b = ctx.alloc_device(y0_f16.len() * 2).unwrap();
                unsafe { stream.htod_async(b.ptr(), y0_f16.as_ptr() as *const u8, y0_f16.len() * 2).unwrap() };
                b
            } else {
                let b = ctx.alloc_device(y0_f32.len() * 4).unwrap();
                unsafe { stream.htod_async(b.ptr(), y0_f32.as_ptr() as *const u8, y0_f32.len() * 4).unwrap() };
                b
            };
            unsafe {
                stream.htod_async(d_a.ptr(), a_f32.as_ptr() as *const u8, a_f32.len() * 4).unwrap();
                stream.htod_async(d_b_t.ptr(), b_t_f32.as_ptr() as *const u8, b_t_f32.len() * 4).unwrap();
            }

            // Capture and replay in CUDA Graph for rows == 1 to verify graph safety!
            if rows == 1 {
                stream.synchronize().unwrap();
                stream.begin_capture().unwrap();
                lin.lora_add_inplace(
                    &stream, d_x.ptr(), x_is_f16, d_a.ptr(), d_b_t.ptr(), d_mid.ptr(),
                    d_y.ptr(), y_is_f16, rows, k, n, rank,
                ).unwrap();
                let exec = stream.end_capture_instantiate().unwrap();
                exec.launch(&stream).unwrap();
            } else {
                lin.lora_add_inplace(
                    &stream, d_x.ptr(), x_is_f16, d_a.ptr(), d_b_t.ptr(), d_mid.ptr(),
                    d_y.ptr(), y_is_f16, rows, k, n, rank,
                ).unwrap();
            }

            let gpu_y: Vec<f32> = if y_is_f16 {
                let mut h = vec![0u16; rows * n];
                unsafe { stream.dtoh_async(h.as_mut_ptr() as *mut u8, d_y.ptr(), h.len() * 2).unwrap() };
                stream.synchronize().unwrap();
                h.iter().map(|&v| f16_bits_to_f32(v)).collect()
            } else {
                let mut h = vec![0.0f32; rows * n];
                unsafe { stream.dtoh_async(h.as_mut_ptr() as *mut u8, d_y.ptr(), h.len() * 4).unwrap() };
                stream.synchronize().unwrap();
                h
            };

            let max_err = gpu_y
                .iter()
                .zip(ref_y.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let tol = if y_is_f16 { 5e-3 } else { 1e-4 };
            assert!(
                max_err < tol,
                "lora_add_inplace failed rows={rows} k={k} n={n} rank={rank} xf16={x_is_f16} yf16={y_is_f16}: max_err={max_err}"
            );
        }

        // Typed + strided path. BF16 everywhere (what qwen35_moe uses) at every row count.
        use LoraDtype::{Bf16, F16, F32};
        for (k, n, rank) in [(256, 384, 64), (384, 259, 160)] {
            check_lora_ex(&ctx, &stream, &lin, [Bf16; 3], (k, n, rank), &[1, 5, 16, 64, 1024]);
            check_lora_ex(&ctx, &stream, &lin, [Bf16, F32, Bf16], (k, n, rank), &[1, 5, 16, 64, 1024]);
        }
        for x in [F32, F16, Bf16] {
            for y in [F32, F16, Bf16] {
                for f in [F32, F16, Bf16] {
                    check_lora_ex(&ctx, &stream, &lin, [x, y, f], (192, 131, 32), &[1, 6]);
                }
            }
        }
    }

    /// Host copy of a matrix in one of the LoRA element types: raw little-endian bytes and the
    /// exact values they hold.
    fn typed_values(vals: &[f32], dtype: LoraDtype) -> (Vec<u8>, Vec<f32>) {
        match dtype {
            LoraDtype::F32 => (vals.iter().flat_map(|v| v.to_le_bytes()).collect(), vals.to_vec()),
            LoraDtype::F16 => {
                let h: Vec<u16> = vals.iter().map(|&v| f32_to_f16_bits(v)).collect();
                (h.iter().flat_map(|v| v.to_le_bytes()).collect(), h.iter().map(|&v| f16_bits_to_f32(v)).collect())
            }
            LoraDtype::Bf16 => {
                let h: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
                (h.iter().flat_map(|v| v.to_le_bytes()).collect(), h.iter().map(|&v| bf16_to_f32(v)).collect())
            }
        }
    }

    fn upload_bytes(ctx: &Arc<CudaContext>, stream: &Stream, bytes: &[u8]) -> DeviceBuf {
        let buf = ctx.alloc_device(bytes.len()).unwrap();
        unsafe { stream.htod_async(buf.ptr(), bytes.as_ptr(), bytes.len()).unwrap() };
        stream.synchronize().unwrap();
        buf
    }

    /// Checks `lora_add_inplace_ex` with `[x, y, factor]` types against an FP64 reference, for a
    /// delta written into the middle of wider rows. Also checks that every other column keeps its
    /// bytes, that a row's bytes do not depend on `rows`, and that a captured graph replays them.
    fn check_lora_ex(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        lin: &LinearKernels,
        [xd, yd, fd]: [LoraDtype; 3],
        (k, n, rank): (usize, usize, usize),
        row_counts: &[usize],
    ) {
        let what = format!("x={xd:?} y={yd:?} f={fd:?} k={k} n={n} rank={rank}");
        let max_rows = *row_counts.iter().max().unwrap();
        let (x_stride, y_stride, col_off) = (k + 24, n + 141, 77usize);
        let wave = |i: usize, mul: usize, add: usize, m: usize, scale: f32| {
            (((i * mul + add) % m) as f32 - (m / 2) as f32) * scale
        };
        // NaN in the x padding turns any read past K into a visible failure.
        let x_vals: Vec<f32> = (0..max_rows * x_stride)
            .map(|i| if i % x_stride < k { wave(i, 19, 7, 1999, 0.0015) } else { f32::NAN })
            .collect();
        let y_vals: Vec<f32> = (0..max_rows * y_stride).map(|i| wave(i, 17, 5, 2111, 0.002)).collect();
        let a_vals: Vec<f32> = (0..rank * k).map(|i| wave(i, 23, 3, 1301, 0.0008)).collect();
        let b_vals: Vec<f32> = (0..rank * n).map(|i| wave(i, 31, 11, 1373, 0.0009)).collect();
        let (x_bytes, x) = typed_values(&x_vals, xd);
        let (y0_bytes, y0) = typed_values(&y_vals, yd);
        let (a_bytes, a) = typed_values(&a_vals, fd);
        let (b_bytes, b_t) = typed_values(&b_vals, fd);
        let [d_x, d_a, d_b] = [&x_bytes, &a_bytes, &b_bytes].map(|v| upload_bytes(ctx, stream, v));
        let d_mid = ctx.alloc_device(max_rows * rank * 4).unwrap();
        let eb = yd.bytes();

        let run = |rows: usize, graph: bool| -> Vec<u8> {
            let d_y = upload_bytes(ctx, stream, &y0_bytes[..rows * y_stride * eb]);
            let factors = LoraFactors { a: d_a.ptr(), b_t: d_b.ptr(), dtype: fd, rank, k, n };
            let x = LoraRows { ptr: d_x.ptr(), stride: x_stride, dtype: xd };
            let y = LoraRows { ptr: d_y.at(col_off * eb), stride: y_stride, dtype: yd };
            if graph {
                stream.begin_capture().unwrap();
                lin.lora_add_inplace_ex(stream, x, factors, d_mid.ptr(), y, rows).unwrap();
                stream.end_capture_instantiate().unwrap().launch(stream).unwrap();
            } else {
                lin.lora_add_inplace_ex(stream, x, factors, d_mid.ptr(), y, rows).unwrap();
            }
            let mut out = vec![0u8; rows * y_stride * eb];
            unsafe { stream.dtoh_async(out.as_mut_ptr(), d_y.ptr(), out.len()).unwrap() };
            stream.synchronize().unwrap();
            out
        };

        let full = run(max_rows, false);
        for &rows in row_counts {
            assert!(run(rows, false) == full[..rows * y_stride * eb], "{what}: rows={rows} changed a row's bytes");
        }
        assert!(run(row_counts[0], true) == full[..row_counts[0] * y_stride * eb], "{what}: graph replay differs");

        let value = |i: usize| match yd {
            LoraDtype::F32 => f32::from_le_bytes(full[i * 4..i * 4 + 4].try_into().unwrap()),
            LoraDtype::F16 => f16_bits_to_f32(u16::from_le_bytes([full[i * 2], full[i * 2 + 1]])),
            LoraDtype::Bf16 => bf16_to_f32(u16::from_le_bytes([full[i * 2], full[i * 2 + 1]])),
        };
        // Half an output ULP for the final rounding, plus FP32 accumulation error.
        let out_eps = match yd {
            LoraDtype::F32 => 2.0f64.powi(-24),
            LoraDtype::F16 => 2.0f64.powi(-11),
            LoraDtype::Bf16 => 2.0f64.powi(-8),
        };
        for row in 0..max_rows {
            let mut mid = vec![(0.0f64, 0.0f64); rank];
            for (r, m) in mid.iter_mut().enumerate() {
                for j in 0..k {
                    let t = x[row * x_stride + j] as f64 * a[r * k + j] as f64;
                    *m = (m.0 + t, m.1 + t.abs());
                }
            }
            for col in 0..y_stride {
                let i = row * y_stride + col;
                if !(col_off..col_off + n).contains(&col) {
                    assert_eq!(full[i * eb..(i + 1) * eb], y0_bytes[i * eb..(i + 1) * eb], "{what}: column {col} of row {row} was written");
                    continue;
                }
                let (mut want, mut mass) = (y0[i] as f64, (y0[i] as f64).abs());
                for (r, m) in mid.iter().enumerate() {
                    let b = b_t[r * n + col - col_off] as f64;
                    want += m.0 * b;
                    mass += m.1 * b.abs();
                }
                let err = (value(i) as f64 - want).abs();
                let tol = want.abs() * out_eps * 1.001 + mass * 8.0 * 2.0f64.powi(-24) + 2.0f64.powi(-25);
                assert!(err <= tol, "{what}: row {row} col {col}: got {} want {want} err {err:.3e} tol {tol:.3e}", value(i));
            }
        }

        // FP32 factors on packed rows reproduce the older kernels' bytes.
        if fd == LoraDtype::F32 && xd != LoraDtype::Bf16 && yd != LoraDtype::Bf16 {
            let (d_y_old, d_y_new) = (upload_bytes(ctx, stream, &y0_bytes[..2 * n * eb]), upload_bytes(ctx, stream, &y0_bytes[..2 * n * eb]));
            let d_xp = upload_bytes(ctx, stream, &typed_values(&x_vals[..k].repeat(2), xd).0);
            lin.lora_add_inplace(stream, d_xp.ptr(), xd == LoraDtype::F16, d_a.ptr(), d_b.ptr(), d_mid.ptr(),
                d_y_old.ptr(), yd == LoraDtype::F16, 2, k, n, rank).unwrap();
            lin.lora_add_inplace_ex(
                stream,
                LoraRows { ptr: d_xp.ptr(), stride: k, dtype: xd },
                LoraFactors { a: d_a.ptr(), b_t: d_b.ptr(), dtype: fd, rank, k, n },
                d_mid.ptr(),
                LoraRows { ptr: d_y_new.ptr(), stride: n, dtype: yd },
                2,
            ).unwrap();
            let [old, new] = [&d_y_old, &d_y_new].map(|buf| {
                let mut out = vec![0u8; buf.len()];
                unsafe { stream.dtoh_async(out.as_mut_ptr(), buf.ptr(), out.len()).unwrap() };
                stream.synchronize().unwrap();
                out
            });
            assert!(old == new, "{what}: differs from lora_add_inplace");
        }
    }

    #[test]
    fn gpu_q4_q3_lop3_tails_and_misaligned_x_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let lin = LinearKernels::load(&ctx).expect("load linear_q4.cubin");

        // Exercise odd group count (K=192 -> 3 groups: odd tail in tc16 + tc64), non-multiple N=133,
        // and rows covering GEMV (1, 5, 11), tc16 (17), and tc64 (37, 67).
        let n = 133usize;
        let k = 192usize;
        let max_rows = 67usize;
        let x_bf16: Vec<u16> = (0..max_rows * k)
            .map(|i| f32_to_bf16((((i * 37 + 19) % 251) as f32 - 125.0) * 0.009))
            .collect();
        let w_bf16: Vec<u16> = (0..n * k)
            .map(|i| f32_to_bf16((((i * 53 + 7) % 239) as f32 - 119.0) * 0.007))
            .collect();

        // Allocate X with +1 BF16 element (2 bytes) padding so `d_x_mis.at(2)` is misaligned!
        let d_x = ctx.alloc_device(x_bf16.len() * 2).unwrap();
        let d_x_mis = ctx.alloc_device((x_bf16.len() + 1) * 2).unwrap();
        let d_w = ctx.alloc_device(w_bf16.len() * 2).unwrap();
        unsafe {
            stream.htod_async(d_x.ptr(), x_bf16.as_ptr() as *const u8, x_bf16.len() * 2).unwrap();
            stream.htod_async(d_x_mis.at(2), x_bf16.as_ptr() as *const u8, x_bf16.len() * 2).unwrap();
            stream.htod_async(d_w.ptr(), w_bf16.as_ptr() as *const u8, w_bf16.len() * 2).unwrap();
        }
        let w_q4 = lin.pack_bf16_to_q4(&ctx, &stream, d_w.ptr(), n, k).unwrap();
        let w_q3 = lin.pack_bf16_to_q3(&ctx, &stream, d_w.ptr(), n, k).unwrap();

        // Read back packed Q4/Q3 weights + scales to form BOTH exact FP32-weight (for GEMV/misaligned)
        // and exact BF16-weight (for BF16 Tensor Core) ground truth!
        let mut h_q4 = vec![0u32; n * (k / 8)];
        let mut h_s4 = vec![0u16; n * (k / 64) * 2];
        let mut h_q3 = vec![0u32; n * (k / 64) * 6];
        let mut h_s3 = vec![0u16; n * (k / 64) * 2];
        unsafe {
            stream.dtoh_async(h_q4.as_mut_ptr() as *mut u8, w_q4.qdata.ptr(), h_q4.len() * 4).unwrap();
            stream.dtoh_async(h_s4.as_mut_ptr() as *mut u8, w_q4.scales.ptr(), h_s4.len() * 2).unwrap();
            stream.dtoh_async(h_q3.as_mut_ptr() as *mut u8, w_q3.qdata.ptr(), h_q3.len() * 4).unwrap();
            stream.dtoh_async(h_s3.as_mut_ptr() as *mut u8, w_q3.scales.ptr(), h_s3.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();

        let n_groups = k / 64;
        let mut w4_f32 = vec![0.0f32; n * k];
        let mut w4_bf16 = vec![0.0f32; n * k];
        let mut w3_f32 = vec![0.0f32; n * k];
        let mut w3_bf16 = vec![0.0f32; n * k];
        for row in 0..n {
            for grp in 0..n_groups {
                let sc4 = f16_bits_to_f32(h_s4[(row * n_groups + grp) * 2]);
                let zr4 = f16_bits_to_f32(h_s4[(row * n_groups + grp) * 2 + 1]);
                for j in 0..64 {
                    let word = h_q4[row * (k / 8) + grp * 8 + (j / 8)];
                    let q = (word >> ((j & 7) * 4)) & 0xF;
                    let v = (q as f32).mul_add(sc4, zr4);
                    w4_f32[row * k + grp * 64 + j] = v;
                    w4_bf16[row * k + grp * 64 + j] = bf16_to_f32(f32_to_bf16(v));
                }
                let sc3 = f16_bits_to_f32(h_s3[(row * n_groups + grp) * 2]);
                let zr3 = f16_bits_to_f32(h_s3[(row * n_groups + grp) * 2 + 1]);
                for half in 0..2 {
                    let base = row * (n_groups * 6) + grp * 6 + half * 3;
                    let (u0, u1, u2) = (h_q3[base], h_q3[base + 1], h_q3[base + 2]);
                    for lane in 0..32 {
                        let q = if lane == 30 {
                            (u0 >> 30) | ((u1 >> 28) & 4)
                        } else if lane == 31 {
                            (u1 >> 31) | ((u2 >> 29) & 6)
                        } else {
                            let w = match lane / 10 { 0 => u0, 1 => u1, _ => u2 };
                            (w >> (3 * (lane % 10))) & 7
                        };
                        let v = (q as f32).mul_add(sc3, zr3);
                        let idx = row * k + grp * 64 + half * 32 + lane;
                        w3_f32[idx] = v;
                        w3_bf16[idx] = bf16_to_f32(f32_to_bf16(v));
                    }
                }
            }
        }

        let matmul_ref = |rows: usize, w: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; rows * n];
            for r in 0..rows {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for j in 0..k {
                        acc += (bf16_to_f32(x_bf16[r * k + j]) as f64) * (w[c * k + j] as f64);
                    }
                    out[r * n + c] = acc as f32;
                }
            }
            out
        };

        for &rows in &[1usize, 5, 11, 17, 37, 67] {
            let ref4_f32 = matmul_ref(rows, &w4_f32);
            let ref4_bf16 = matmul_ref(rows, &w4_bf16);
            let ref3_f32 = matmul_ref(rows, &w3_f32);
            let ref3_bf16 = matmul_ref(rows, &w3_bf16);
            let d_y4 = ctx.alloc_device(rows * n * 4).unwrap();
            let d_y3 = ctx.alloc_device(rows * n * 4).unwrap();
            let d_y4_mis = ctx.alloc_device(rows * n * 4).unwrap();
            let d_y3_mis = ctx.alloc_device(rows * n * 4).unwrap();
            lin.linear_q4(&stream, d_x.ptr(), k, &w_q4, d_y4.ptr(), n, rows, true).unwrap();
            lin.linear_q3(&stream, d_x.ptr(), k, &w_q3, d_y3.ptr(), n, rows, true).unwrap();
            // Misaligned X pointer (`+2` bytes) must cleanly fall back to scalar GEMV with no CUDA fault!
            lin.linear_q4(&stream, d_x_mis.at(2), k, &w_q4, d_y4_mis.ptr(), n, rows, true).unwrap();
            lin.linear_q3(&stream, d_x_mis.at(2), k, &w_q3, d_y3_mis.ptr(), n, rows, true).unwrap();

            let mut h_y4 = vec![0.0f32; rows * n];
            let mut h_y3 = vec![0.0f32; rows * n];
            let mut h_y4m = vec![0.0f32; rows * n];
            let mut h_y3m = vec![0.0f32; rows * n];
            unsafe {
                stream.dtoh_async(h_y4.as_mut_ptr() as *mut u8, d_y4.ptr(), rows * n * 4).unwrap();
                stream.dtoh_async(h_y3.as_mut_ptr() as *mut u8, d_y3.ptr(), rows * n * 4).unwrap();
                stream.dtoh_async(h_y4m.as_mut_ptr() as *mut u8, d_y4_mis.ptr(), rows * n * 4).unwrap();
                stream.dtoh_async(h_y3m.as_mut_ptr() as *mut u8, d_y3_mis.ptr(), rows * n * 4).unwrap();
            }
            stream.synchronize().unwrap();

            // `N=133 < 256` & `K=192 % 256 != 0`: rows >= 16 dispatch BF16 TC (tc16/tc64), rows < 16 dispatch FP32 GEMV.
            let ref4 = if rows >= 16 { &ref4_bf16 } else { &ref4_f32 };
            let ref3 = if rows >= 16 { &ref3_bf16 } else { &ref3_f32 };
            let err4 = h_y4.iter().zip(ref4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let err3 = h_y3.iter().zip(ref3).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let err4m = h_y4m.iter().zip(&ref4_f32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let err3m = h_y3m.iter().zip(&ref3_f32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err4 < 1e-4, "Q4 aligned rows={rows} err={err4}");
            assert!(err3 < 1e-4, "Q3 aligned rows={rows} err={err3}");
            assert!(err4m < 1e-4, "Q4 misaligned rows={rows} err={err4m}");
            assert!(err3m < 1e-4, "Q3 misaligned rows={rows} err={err3m}");
        }

        // Directly exercise the in-kernel 16-group `uint4` alignment guard (`K=1088` = 17 groups, `rows=1`)
        // for both `m3tis_linear_q4` and `m3tis_linear_q3`: misaligned `d_x_mis.at(2)` must match aligned output.
        {
            let (n_lg, k_lg) = (64usize, 1088usize);
            let x_lg: Vec<u16> = (0..k_lg)
                .map(|i| f32_to_bf16((((i * 29 + 7) % 233) as f32 - 116.0) * 0.008))
                .collect();
            let w_lg: Vec<u16> = (0..n_lg * k_lg)
                .map(|i| f32_to_bf16((((i * 41 + 11) % 227) as f32 - 113.0) * 0.007))
                .collect();
            let d_xl = ctx.alloc_device(k_lg * 2).unwrap();
            let d_xl_mis = ctx.alloc_device((k_lg + 1) * 2).unwrap();
            let d_wl = ctx.alloc_device(w_lg.len() * 2).unwrap();
            unsafe {
                stream.htod_async(d_xl.ptr(), x_lg.as_ptr() as *const u8, k_lg * 2).unwrap();
                stream.htod_async(d_xl_mis.at(2), x_lg.as_ptr() as *const u8, k_lg * 2).unwrap();
                stream.htod_async(d_wl.ptr(), w_lg.as_ptr() as *const u8, w_lg.len() * 2).unwrap();
            }
            let w4_lg = lin.pack_bf16_to_q4(&ctx, &stream, d_wl.ptr(), n_lg, k_lg).unwrap();
            let w3_lg = lin.pack_bf16_to_q3(&ctx, &stream, d_wl.ptr(), n_lg, k_lg).unwrap();
            let d_y4a = ctx.alloc_device(n_lg * 4).unwrap();
            let d_y4m = ctx.alloc_device(n_lg * 4).unwrap();
            let d_y3a = ctx.alloc_device(n_lg * 4).unwrap();
            let d_y3m = ctx.alloc_device(n_lg * 4).unwrap();
            lin.linear_q4(&stream, d_xl.ptr(), k_lg, &w4_lg, d_y4a.ptr(), n_lg, 1, true).unwrap();
            lin.linear_q4(&stream, d_xl_mis.at(2), k_lg, &w4_lg, d_y4m.ptr(), n_lg, 1, true).unwrap();
            lin.linear_q3(&stream, d_xl.ptr(), k_lg, &w3_lg, d_y3a.ptr(), n_lg, 1, true).unwrap();
            lin.linear_q3(&stream, d_xl_mis.at(2), k_lg, &w3_lg, d_y3m.ptr(), n_lg, 1, true).unwrap();
            let mut h4a = vec![0.0f32; n_lg];
            let mut h4m = vec![0.0f32; n_lg];
            let mut h3a = vec![0.0f32; n_lg];
            let mut h3m = vec![0.0f32; n_lg];
            unsafe {
                stream.dtoh_async(h4a.as_mut_ptr() as *mut u8, d_y4a.ptr(), n_lg * 4).unwrap();
                stream.dtoh_async(h4m.as_mut_ptr() as *mut u8, d_y4m.ptr(), n_lg * 4).unwrap();
                stream.dtoh_async(h3a.as_mut_ptr() as *mut u8, d_y3a.ptr(), n_lg * 4).unwrap();
                stream.dtoh_async(h3m.as_mut_ptr() as *mut u8, d_y3m.ptr(), n_lg * 4).unwrap();
            }
            stream.synchronize().unwrap();
            let e4 = h4a.iter().zip(&h4m).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let e3 = h3a.iter().zip(&h3m).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(e4 < 1e-4, "Q4 K=1088 aligned vs misaligned diff={e4}");
            assert!(e3 < 1e-4, "Q3 K=1088 aligned vs misaligned diff={e3}");
        }
    }
}
