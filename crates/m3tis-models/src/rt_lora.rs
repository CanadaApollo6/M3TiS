//! Unmerged PEFT LoRA kept on GPU beside a frozen dense weight: `y = W x + scale * B (A x)`.
//!
//! The base weight keeps its exact bits in whatever format it has, so nothing is quantized twice.

use crate::weight_cache::PinnedUploader;
use m3tis_cuda::linear::{LinearKernels, LoraDtype, LoraFactors, LoraRows};
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, Stream};
use m3tis_format::exl3_ref::f32_to_bf16;
use m3tis_format::lora::{LoraPair, PeftLoraAdapter};
use std::error::Error;
use std::sync::Arc;

/// One projection's unmerged LoRA factors.
pub struct RtLora {
    pub(crate) a: DeviceBuf,   // [rank, k] BF16
    pub(crate) b_t: DeviceBuf, // [rank, n] BF16, scaled by alpha / rank and transposed
    pub(crate) rank: usize,
    pub(crate) k: usize,
    pub(crate) n: usize,
    /// First column of this projection in the output row, which may hold several projections.
    pub(crate) col_off: usize,
}

impl RtLora {
    pub(crate) fn upload(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        uploader: &mut PinnedUploader,
        adapter: &PeftLoraAdapter,
        pair: &LoraPair,
        col_off: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let (rank, k, n) = (pair.rank, pair.in_features, pair.out_features);
        let (a, b) = adapter.read_ab_f32(pair)?;
        let (a, b_t) = bf16_factors(&a, &b, rank, n, pair.scale);
        let mut upload = |v: &[u16]| {
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
            uploader.upload_bytes(ctx, stream, bytes)
        };
        Ok(Self { a: upload(&a)?, b_t: upload(&b_t)?, rank, k, n, col_off })
    }

    pub(crate) fn vram_bytes(&self) -> usize {
        self.a.len() + self.b_t.len()
    }

    /// Adds this projection's delta to `rows` output rows that already hold the base result.
    ///
    /// `x` is BF16. `out` is FP32 if `out_f32`, else BF16. `mid` is FP32 scratch for at least one
    /// row of `rank` values. Strides are in elements. CUDA-graph-safe.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_to(
        &self,
        lin: &LinearKernels,
        stream: &Stream,
        mid: &DeviceBuf,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        out_ptr: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        out_f32: bool,
    ) -> m3tis_cuda::Result<()> {
        let dtype = if out_f32 { LoraDtype::F32 } else { LoraDtype::Bf16 };
        let factors = LoraFactors {
            a: self.a.ptr(), b_t: self.b_t.ptr(), dtype: LoraDtype::Bf16, rank: self.rank, k: self.k, n: self.n,
        };
        // Rows are independent, so splitting them to fit the scratch changes no bits.
        let max_rows = mid.len() / (4 * self.rank);
        for row0 in (0..rows).step_by(max_rows) {
            let x = LoraRows {
                ptr: x_ptr + (row0 * x_stride * 2) as u64, stride: x_stride, dtype: LoraDtype::Bf16,
            };
            let y = LoraRows {
                ptr: out_ptr + ((row0 * out_stride + self.col_off) * dtype.bytes()) as u64,
                stride: out_stride,
                dtype,
            };
            lin.lora_add_inplace_ex(stream, x, factors, mid.ptr(), y, max_rows.min(rows - row0))?;
        }
        Ok(())
    }
}

/// `(A, scale * B^T)` as BF16, from FP32 `A` and FP32 `B` `[n, rank]`.
fn bf16_factors(a: &[f32], b: &[f32], rank: usize, n: usize, scale: f32) -> (Vec<u16>, Vec<u16>) {
    let a = a.iter().copied().map(f32_to_bf16).collect();
    let mut b_t = vec![0u16; rank * n];
    for (col, row) in b.chunks_exact(rank).enumerate() {
        for (r, &v) in row.iter().enumerate() {
            b_t[r * n + col] = f32_to_bf16(v * scale);
        }
    }
    (a, b_t)
}

pub(crate) fn check_lora_shape(
    pair: &LoraPair,
    base_name: &str,
    n: usize,
    k: usize,
) -> Result<(), Box<dyn Error>> {
    if (pair.out_features, pair.in_features) != (n, k) {
        return Err(format!(
            "LoRA shape mismatch for {base_name}: adapter=({}, {}), base=({n}, {k})",
            pair.out_features, pair.in_features
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_factors_scale_and_transpose_b_only() {
        // A is [2, 3] and B is [3, 2].
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [1.0, -2.0, 4.0, 8.0, 0.5, 0.0];
        let (a_bits, b_t) = bf16_factors(&a, &b, 2, 3, 2.0);
        assert_eq!(a_bits, a.map(f32_to_bf16));
        assert_eq!(b_t, [2.0, 8.0, 1.0, -4.0, 16.0, 0.0].map(f32_to_bf16));
        // The scale applies in FP32, before the one rounding to BF16.
        let v = f32::from_bits(0x3f80_c000);
        let (_, b_t) = bf16_factors(&[1.0], &[v], 1, 1, 1.5);
        assert_eq!(b_t, [f32_to_bf16(v * 1.5)]);
        assert_ne!(b_t, [f32_to_bf16(f32::from_bits((f32_to_bf16(v) as u32) << 16) * 1.5)]);
    }
}
