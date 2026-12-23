//! Clean-room Rust host wrapper for `sm_86` on-GPU EXL3 3-bit -> 2-bit MCG / MUL1 trellis requantization.

use crate::exl3::Codebook;
use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const EXL3_REQUANT_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/exl3_requant.cubin"));

pub struct Exl3RequantKernels {
    _module: CudaModule,
    encode_mcg: CudaFunction,
    encode_mul1: CudaFunction,
    requant_3b_to_2b: CudaFunction,
    requant_3b_to_2b_mul1: CudaFunction,
}

impl Exl3RequantKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(EXL3_REQUANT_CUBIN)?;
        Ok(Self {
            requant_3b_to_2b: module.function("m3tis_exl3_requant_3b_to_2b")?,
            requant_3b_to_2b_mul1: module.function("m3tis_exl3_requant_3b_to_2b_mul1")?,
            encode_mcg: module.function("m3tis_exl3_encode_fp32_mcg")?,
            encode_mul1: module.function("m3tis_exl3_encode_fp32_mul1")?,
            _module: module,
        })
    }

    /// Encode row-major, Hadamard-rotated [num_tiles, 16, 16] floats into
    /// [num_tiles, 4 * k2] little-endian words. Two independent warps per CTA.
    pub fn encode_fp32_cb(
        &self,
        stream: &Stream,
        mut in_tiles: CuDevicePtr,
        mut out_trellis: CuDevicePtr,
        num_tiles: usize,
        k2: usize,
        cb: Codebook,
    ) -> Result<()> {
        if !matches!(k2, 4 | 5 | 6 | 7 | 8 | 10) || num_tiles > i32::MAX as usize {
            return Err(crate::CudaError {
                op: "encode_fp32_cb",
                code: 1,
                msg: format!("invalid EXL3 k2={k2} or tile count {num_tiles}"),
            });
        }
        if num_tiles == 0 {
            return Ok(());
        }
        let mut count = num_tiles as i32;
        let mut width = k2 as i32;
        let mut args = [
            (&mut in_tiles as *mut CuDevicePtr).cast::<c_void>(),
            (&mut out_trellis as *mut CuDevicePtr).cast(),
            (&mut count as *mut i32).cast(),
            (&mut width as *mut i32).cast(),
        ];
        let func = match cb {
            Codebook::Mcg => &self.encode_mcg,
            Codebook::Mul1 => &self.encode_mul1,
        };
        unsafe { func.launch((num_tiles.div_ceil(2) as u32, 1, 1), (64, 1, 1), 0, stream, &mut args) }
    }

    /// Requantize `num_tiles` 3-bit (`k2 = 6`, 96 B/tile) tiles -> 2-bit (`k2 = 4`, 64 B/tile) on GPU
    /// using the selected EXL3 codebook (`Codebook::Mcg` or `Codebook::Mul1`).
    pub fn requant_3b_to_2b_cb(
        &self,
        stream: &Stream,
        mut in_trellis: CuDevicePtr,
        mut out_trellis: CuDevicePtr,
        num_tiles: usize,
        cb: Codebook,
    ) -> Result<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        let mut nt_i = num_tiles as i32;
        let mut args: [*mut c_void; 3] = [
            &mut in_trellis as *mut _ as *mut c_void,
            &mut out_trellis as *mut _ as *mut c_void,
            &mut nt_i as *mut _ as *mut c_void,
        ];
        let grid_x = ((num_tiles + 1) / 2) as u32;
        let func = match cb {
            Codebook::Mcg => &self.requant_3b_to_2b,
            Codebook::Mul1 => &self.requant_3b_to_2b_mul1,
        };
        unsafe { func.launch((grid_x, 1, 1), (64, 1, 1), 0, stream, &mut args) }
    }

    /// Requantize `num_tiles` 3-bit (`k2 = 6`, 96 B/tile) MCG tiles -> 2-bit (`k2 = 4`, 64 B/tile) on GPU.
    pub fn requant_3b_to_2b(
        &self,
        stream: &Stream,
        in_trellis: CuDevicePtr,
        out_trellis: CuDevicePtr,
        num_tiles: usize,
    ) -> Result<()> {
        self.requant_3b_to_2b_cb(stream, in_trellis, out_trellis, num_tiles, Codebook::Mcg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::exl3_ref::{decode_exl3_tile_16x16, decode_mcg_tile_16x16, Exl3Codebook};

    #[test]
    #[ignore = "requires CUDA"]
    fn gpu_exl3_encode_fp32_roundtrip() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.stream()?;
        let req = Exl3RequantKernels::load(&ctx)?;
        let tiles = 65;
        let mut seed = 17u32;
        let input: Vec<f32> = (0..tiles * 256).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) * (1.5 / i32::MAX as f32)
        }).collect();
        let src = ctx.alloc_device(input.len() * 4)?;
        let dst = ctx.alloc_device(tiles * 160)?;
        unsafe { stream.htod_async(src.ptr(), input.as_ptr().cast(), input.len() * 4)? };
        for (cb, reference) in [(Codebook::Mcg, Exl3Codebook::Mcg), (Codebook::Mul1, Exl3Codebook::Mul1)] {
            for k2 in [4, 5, 6, 7, 8, 10] {
                let mut words = vec![0u32; tiles * 4 * k2];
                req.encode_fp32_cb(&stream, src.ptr(), dst.ptr(), tiles, k2, cb)?;
                unsafe { stream.dtoh_async(words.as_mut_ptr().cast(), dst.ptr(), words.len() * 4)? };
                stream.synchronize()?;
                let decoded = words.chunks_exact(4 * k2).flat_map(|w| decode_exl3_tile_16x16(w, k2, reference));
                let (mut dot, mut xx, mut yy, mut err) = (0., 0., 0., 0.);
                for (&x, y) in input.iter().zip(decoded) {
                    dot += x*y;
                    xx += x*x;
                    yy += y*y;
                    err += (x-y).powi(2);
                }
                let mse = err / input.len() as f32;
                let cos = dot / (xx * yy).sqrt();
                println!("{reference:?} k2={k2} mse={mse} cos={cos}");
                assert!(cos > 0.92 && mse < 0.13);
            }
        }
        Ok(())
    }

    #[test]
    fn gpu_exl3_requant_3b_to_2b_quality_and_speed() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let req = Exl3RequantKernels::load(&ctx).unwrap();

        // Generate 32,768 synthetic 3-bit tiles (= 1 full GLM-5.3 4096x2048 expert matrix = 3 MiB -> 2 MiB!)
        let num_tiles = 32_768usize;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut in_words = vec![0u32; num_tiles * 24];
        for w in &mut in_words {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *w = seed as u32;
        }
        let d_in = ctx.alloc_device(in_words.len() * 4).unwrap();
        let d_out = ctx.alloc_device(num_tiles * 16 * 4).unwrap();
        unsafe {
            stream
                .htod_async(d_in.ptr(), in_words.as_ptr() as *const u8, in_words.len() * 4)
                .unwrap();
        }
        stream.synchronize().unwrap();

        let t0 = std::time::Instant::now();
        req.requant_3b_to_2b(&stream, d_in.ptr(), d_out.ptr(), num_tiles)
            .unwrap();
        stream.synchronize().unwrap();
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut out_words = vec![0u32; num_tiles * 16];
        unsafe {
            stream
                .dtoh_async(out_words.as_mut_ptr() as *mut u8, d_out.ptr(), out_words.len() * 4)
                .unwrap();
        }
        stream.synchronize().unwrap();

        // Measure cosine similarity & SNR on first 64 tiles via our exact CPU MCG decoder (verifying wraparound too!)
        let mut dot = 0.0f64;
        let mut n3 = 0.0f64;
        let mut n2 = 0.0f64;
        let mut err = 0.0f64;
        for t in 0..64 {
            let w3 = decode_mcg_tile_16x16(&in_words[t * 24..(t + 1) * 24], 6);
            let w2 = decode_mcg_tile_16x16(&out_words[t * 16..(t + 1) * 16], 4);
            for i in 0..256 {
                let a = w3[i] as f64;
                let b = w2[i] as f64;
                dot += a * b;
                n3 += a * a;
                n2 += b * b;
                err += (a - b) * (a - b);
            }
        }
        let cos = dot / (n3.sqrt() * n2.sqrt());
        let snr_db = 10.0 * (n3 / err.max(1e-30)).log10();
        println!(
            "[RTX 3090 EXL3 3b->2b 32-beam Viterbi] 32,768 tiles (1 matrix) in {dt_ms:.2} ms | cos_sim={cos:.5} | SQNR={snr_db:.2} dB"
        );
        assert!(cos > 0.94, "2-bit MCG Viterbi quality too low: cos={cos:.5}");

        // Verify MUL1 codebook requantization against exact CPU FP64 Exl3Codebook::Mul1 decoder!
        let t1 = std::time::Instant::now();
        req.requant_3b_to_2b_cb(&stream, d_in.ptr(), d_out.ptr(), num_tiles, Codebook::Mul1)
            .unwrap();
        stream.synchronize().unwrap();
        let dt_mul1_ms = t1.elapsed().as_secs_f64() * 1e3;
        unsafe {
            stream
                .dtoh_async(out_words.as_mut_ptr() as *mut u8, d_out.ptr(), out_words.len() * 4)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let mut mdot = 0.0f64;
        let mut mn3 = 0.0f64;
        let mut mn2 = 0.0f64;
        let mut merr = 0.0f64;
        for t in 0..64 {
            let w3 = decode_exl3_tile_16x16(&in_words[t * 24..(t + 1) * 24], 6, Exl3Codebook::Mul1);
            let w2 = decode_exl3_tile_16x16(&out_words[t * 16..(t + 1) * 16], 4, Exl3Codebook::Mul1);
            for i in 0..256 {
                let a = w3[i] as f64;
                let b = w2[i] as f64;
                mdot += a * b;
                mn3 += a * a;
                mn2 += b * b;
                merr += (a - b) * (a - b);
            }
        }
        let mcos = mdot / (mn3.sqrt() * mn2.sqrt());
        let msnr = 10.0 * (mn3 / merr.max(1e-30)).log10();
        println!(
            "[RTX 3090 EXL3 MUL1 3b->2b 32-beam Viterbi] 32,768 tiles in {dt_mul1_ms:.2} ms | cos_sim={mcos:.5} | SQNR={msnr:.2} dB"
        );
        assert!(mcos > 0.94, "2-bit MUL1 Viterbi quality too low: cos={mcos:.5}");
    }
}
