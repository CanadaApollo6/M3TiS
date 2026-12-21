//! Clean-room Rust host wrappers for Meta Muse-Glimmer-1.5 `sm_86` CUDA kernels (`muse_glimmer_ops.cu`).

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, DeviceBuf, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const MUSE_GLIMMER_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/muse_glimmer_ops.cubin"));

pub const MG_SWA_SPLITS: usize = 16;
pub const MG_GLOBAL_SPLITS: usize = 32;
pub const MG_ARGMAX_PARTS: usize = 128;

/// Native `fractional_q4` (`group_size = 256`) quantized weight matrix on GPU.
///
/// Exact layout matching Meta's `Muse-Glimmer-1.5-30B-INT4` and `-INT4-assistant` checkpoints:
/// - `qdata`: `[N, K / 8]` `u32` (direct zero-repack copy of HF `weight_packed` `U8[N, K/2]`, low nibble = even col)
/// - `scales`: `[N, K / 256]` `half2` (`.x = weight_scale (fp16)`, `.y = weight_offset (fp16)`)
/// - Dequant: `w = (q + offset) * scale`
pub struct Fq4Weight {
    pub qdata: DeviceBuf,
    pub scales: DeviceBuf,
    /// Derived half2[K / 256, N] for W4A8 verify. Embeddings and W4A16 omit it.
    pub sc_off_gm: Option<DeviceBuf>,
    pub n: usize,
    pub k: usize,
}

impl Fq4Weight {
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.qdata.len() + self.scales.len() + self.sc_off_gm.as_ref().map_or(0, DeviceBuf::len)
    }
}

/// Reusable scratch buffers for dynamic per-token symmetric INT8 activation quantization (`W4A8`).
pub struct ActI8Scratch {
    pub x_i8: DeviceBuf,      // [max_rows, max_k] i8
    pub act_scale: DeviceBuf, // [max_rows] f32
    pub grp_sum: DeviceBuf,   // [max_rows, max_k / 256] f32
    pub max_rows: usize,
    pub max_k: usize,
}

impl ActI8Scratch {
    pub fn alloc(ctx: &Arc<CudaContext>, max_rows: usize, max_k: usize) -> Result<Self> {
        assert!(max_k > 0 && max_k % 256 == 0, "ActI8Scratch max_k must be a multiple of 256");
        Ok(Self {
            x_i8: ctx.alloc_device(max_rows * max_k)?,
            act_scale: ctx.alloc_device(max_rows * 4)?,
            grp_sum: ctx.alloc_device(max_rows * (max_k / 256) * 4)?,
            max_rows,
            max_k,
        })
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.x_i8.len() + self.act_scale.len() + self.grp_sum.len()
    }
}

pub struct MuseGlimmerKernels {
    _module: CudaModule,
    zip_fq4_scales: CudaFunction,
    transpose_fq4_scales: CudaFunction,
    embed_fq4: CudaFunction,
    quant_act_i8: CudaFunction,
    fq4_w4a8_gemv: CudaFunction,
    fq4_w4a8_tc16_bn32: CudaFunction,
    fq4_w4a8_tc16: CudaFunction,
    fq4_w4a8_tc32: CudaFunction,
    fq4_w4a8_tc64: CudaFunction,
    fq4_w4a16_gemv: CudaFunction,
    fq4_w4a16_tc16: CudaFunction,
    rmsnorm: CudaFunction,
    post_norm_add: CudaFunction,
    sigmoid_gate_mul: CudaFunction,
    qk_norm_rope_swa_write: CudaFunction,
    qk_norm_nope_global_write: CudaFunction,
    swa_attn_part: CudaFunction,
    global_attn_part: CudaFunction,
    attn_merge: CudaFunction,
    copy_tap: CudaFunction,
    argmax_part: CudaFunction,
    argmax_merge: CudaFunction,
    dequant_q4_affine_gs32_bf16: CudaFunction,
    dequant_i8_sym_gs32_bf16: CudaFunction,
    vision_rope_2d_bf16: CudaFunction,
    gather_rows_bf16: CudaFunction,
    pixel_shuffle_bf16: CudaFunction,
    rmsnorm_weightless_bf16: CudaFunction,
}

// Three stages of INT8 activations, packed Q4 weights, and half2 metadata.
const fn verify_smem(bm: u32, bn: u32) -> u32 {
    3 * (bm * 256 + bn * 128 + bn * 4)
}

// TC32 exceeds the default 48 KiB. Opt in once, before any graph capture.
fn load_tc32(module: &CudaModule) -> Result<CudaFunction> {
    const MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
    type SetAttribute = unsafe extern "C" fn(crate::CuFunction, i32, i32) -> crate::CuResult;
    unsafe extern "C" {
        fn dlclose(handle: *mut c_void) -> i32;
    }
    let kernel = module.function("m3tis_mg_fq4_w4a8_tc32")?;
    unsafe {
        let lib = crate::dlopen(c"libcuda.so.1".as_ptr(), crate::RTLD_LAZY);
        if lib.is_null() {
            return Err(crate::CudaError {
                op: "dlopen",
                code: -1,
                msg: "failed to open libcuda.so.1".into(),
            });
        }
        let set_attr = crate::load_sym::<SetAttribute>(lib, "cuFuncSetAttribute");
        let result = set_attr.map(|set| {
            set(kernel.raw, MAX_DYNAMIC_SHARED_SIZE_BYTES, verify_smem(32, 64) as i32)
        });
        dlclose(lib);
        module.ctx.api.check(result?, "cuFuncSetAttribute")?;
    }
    Ok(kernel)
}

impl MuseGlimmerKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(MUSE_GLIMMER_CUBIN)?;
        Ok(Self {
            zip_fq4_scales: module.function("m3tis_mg_zip_fq4_scales")?,
            transpose_fq4_scales: module.function("m3tis_mg_transpose_fq4_scales")?,
            embed_fq4: module.function("m3tis_mg_embed_fq4")?,
            quant_act_i8: module.function("m3tis_mg_quant_act_i8")?,
            fq4_w4a8_gemv: module.function("m3tis_mg_fq4_w4a8_gemv")?,
            fq4_w4a8_tc16_bn32: module.function("m3tis_mg_fq4_w4a8_tc16_bn32")?,
            fq4_w4a8_tc32: load_tc32(&module)?,
            fq4_w4a8_tc16: module.function("m3tis_mg_fq4_w4a8_tc16")?,
            fq4_w4a8_tc64: module.function("m3tis_mg_fq4_w4a8_tc64")?,
            fq4_w4a16_gemv: module.function("m3tis_mg_fq4_w4a16_gemv")?,
            fq4_w4a16_tc16: module.function("m3tis_mg_fq4_w4a16_tc16")?,
            rmsnorm: module.function("m3tis_mg_rmsnorm")?,
            post_norm_add: module.function("m3tis_mg_post_norm_add")?,
            sigmoid_gate_mul: module.function("m3tis_mg_sigmoid_gate_mul")?,
            qk_norm_rope_swa_write: module.function("m3tis_mg_qk_norm_rope_swa_write")?,
            qk_norm_nope_global_write: module.function("m3tis_mg_qk_norm_nope_global_write")?,
            swa_attn_part: module.function("m3tis_mg_swa_attn_part")?,
            global_attn_part: module.function("m3tis_mg_global_attn_part")?,
            attn_merge: module.function("m3tis_mg_attn_merge")?,
            copy_tap: module.function("m3tis_mg_copy_tap")?,
            argmax_part: module.function("m3tis_mg_argmax_part")?,
            argmax_merge: module.function("m3tis_mg_argmax_merge")?,
            dequant_q4_affine_gs32_bf16: module.function("m3tis_mg_dequant_q4_affine_gs32_bf16")?,
            dequant_i8_sym_gs32_bf16: module.function("m3tis_mg_dequant_i8_sym_gs32_bf16")?,
            vision_rope_2d_bf16: module.function("m3tis_mg_vision_rope_2d_bf16")?,
            gather_rows_bf16: module.function("m3tis_mg_gather_rows_bf16")?,
            pixel_shuffle_bf16: module.function("m3tis_mg_pixel_shuffle_bf16")?,
            rmsnorm_weightless_bf16: module.function("m3tis_mg_rmsnorm_weightless_bf16")?,
            _module: module,
        })
    }

    /// Zip separate device F16 `scale[total]` and `offset[total]` buffers into `half2[total]`.
    pub fn zip_fq4_scales(
        &self,
        stream: &Stream,
        mut scale: CuDevicePtr,
        mut offset: CuDevicePtr,
        mut out: CuDevicePtr,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let mut total_i = total as i64;
        let mut args: [*mut c_void; 4] = [
            &mut scale as *mut _ as *mut c_void,
            &mut offset as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut total_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.zip_fq4_scales
                .launch((total.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Build the verify layout on the weight upload stream, outside graph capture.
    pub fn transpose_fq4_scales(&self, stream: &Stream, w: &mut Fq4Weight) -> Result<()> {
        let groups = w.k / 256;
        assert!(w.n > 0 && groups > 0 && w.k % 256 == 0);
        assert_eq!(w.scales.len(), w.n * groups * 4);
        let gm = w.scales.ctx.alloc_device(w.scales.len())?;
        let mut src = w.scales.ptr();
        let mut dst = gm.ptr();
        let mut n = w.n as i32;
        let mut g = groups as i32;
        let mut args = [
            &mut src as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
        ];
        unsafe {
            self.transpose_fq4_scales.launch(
                (w.n.div_ceil(32) as u32, groups.div_ceil(32) as u32, 1),
                (32, 8, 1),
                0,
                stream,
                &mut args,
            )?;
        }
        w.sc_off_gm = Some(gm);
        Ok(())
    }

    /// Gather `rows` token embeddings directly from GPU `Fq4Weight` `[vocab_size, H]`.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_fq4(
        &self,
        stream: &Stream,
        mut token_ids: CuDevicePtr,
        emb: &Fq4Weight,
        mut out: CuDevicePtr,
        rows: usize,
        norm_eps: f32,
        apply_norm: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(emb.k % 256 == 0, "embed_fq4 requires H % 256 == 0");
        let mut q_ptr = emb.qdata.ptr();
        let mut s_ptr = emb.scales.ptr();
        let mut rows_i = rows as i32;
        let mut vocab_i = emb.n as i32;
        let mut h_i = emb.k as i32;
        let mut eps = norm_eps;
        let mut norm_i = i32::from(apply_norm);
        let mut args: [*mut c_void; 9] = [
            &mut token_ids as *mut _ as *mut c_void,
            &mut q_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut vocab_i as *mut _ as *mut c_void,
            &mut h_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut norm_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.embed_fq4
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Quantize BF16 `x[rows, K]` (`K % 256 == 0`) into dynamic per-token symmetric INT8 + per-256 group sums.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_act_i8(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        x_stride: usize,
        scratch: &ActI8Scratch,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(
            rows <= scratch.max_rows && k <= scratch.max_k && k % 256 == 0,
            "quant_act_i8 dims out of bounds: rows={rows} (max {}), k={k} (max {})",
            scratch.max_rows,
            scratch.max_k
        );
        let mut xs_i = x_stride as i32;
        let mut xi8_ptr = scratch.x_i8.ptr();
        let mut sc_ptr = scratch.act_scale.ptr();
        let mut gs_ptr = scratch.grp_sum.ptr();
        let mut rows_i = rows as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut xs_i as *mut _ as *mut c_void,
            &mut xi8_ptr as *mut _ as *mut c_void,
            &mut sc_ptr as *mut _ as *mut c_void,
            &mut gs_ptr as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.quant_act_i8
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Exact QAD `W4A8` linear projection using pre-quantized `ActI8Scratch` activations.
    /// Dispatch GEMV for one row, TC16/TC32 for verify, and TC64 for prefill or row-major-only weights.
    #[allow(clippy::too_many_arguments)]
    pub fn fq4_linear_w4a8(
        &self,
        stream: &Stream,
        act: &ActI8Scratch,
        w: &Fq4Weight,
        mut out: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        n_offset: usize,
        n_rows: usize,
        out_f32: bool,
        mut out_mult: f32,
        mut softcap: f32,
    ) -> Result<()> {
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        assert!(n_offset <= w.n && n_rows <= w.n - n_offset && w.k > 0 && w.k % 256 == 0);
        assert!(rows <= act.max_rows && w.k <= act.max_k && out_stride >= n_rows);
        let (kernel, bm, bn, threads, smem, mut sc) = match (rows, &w.sc_off_gm) {
            (1, _) => (&self.fq4_w4a8_gemv, 1, 4, 128, 0, w.scales.ptr()),
            (2..=16, Some(gm)) if n_rows < 8192 => {
                (&self.fq4_w4a8_tc16_bn32, 16, 32, 128, verify_smem(16, 32), gm.ptr())
            }
            (2..=16, Some(gm)) => (&self.fq4_w4a8_tc16, 16, 64, 128, verify_smem(16, 64), gm.ptr()),
            (17..=32, Some(gm)) => (&self.fq4_w4a8_tc32, 32, 64, 256, verify_smem(32, 64), gm.ptr()),
            _ => (&self.fq4_w4a8_tc64, 64, 64, 256, 0, w.scales.ptr()),
        };
        let mut xi8 = act.x_i8.ptr();
        let mut asc = act.act_scale.ptr();
        let mut gsum = act.grp_sum.ptr();
        let mut qd = w.qdata.ptr();
        let mut scale_stride = w.n as i32;
        let mut os_i = out_stride as i32;
        let mut rows_i = rows as i32;
        let mut n_i = n_rows as i32;
        let mut k_i = w.k as i32;
        let mut noff_i = n_offset as i32;
        let mut f32_i = i32::from(out_f32);
        let mut args: [*mut c_void; 15] = [
            &mut xi8 as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut gsum as *mut _ as *mut c_void,
            &mut qd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut os_i as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut noff_i as *mut _ as *mut c_void,
            &mut f32_i as *mut _ as *mut c_void,
            &mut out_mult as *mut _ as *mut c_void,
            &mut softcap as *mut _ as *mut c_void,
            &mut scale_stride as *mut _ as *mut c_void,
        ];
        let argc = if smem == 0 { 14 } else { 15 };
        unsafe {
            kernel.launch(
                (n_rows.div_ceil(bn) as u32, rows.div_ceil(bm) as u32, 1),
                (threads, 1, 1),
                smem,
                stream,
                &mut args[..argc],
            )
        }
    }

    /// `W4A16` (BF16 activations, `gs=256` BF16-rounded `(q + offset) * scale`) linear projection.
    /// Used by the QAT W4A16 DFlash-2 drafter and optional `M3TIS_MG_W4A16=1` ablation mode
    /// (non-bit-identical across batch sizes due to BF16 Tensor Core vs FP32 GEMV accumulation).
    #[allow(clippy::too_many_arguments)]
    pub fn fq4_linear_w4a16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        x_stride: usize,
        w: &Fq4Weight,
        mut out: CuDevicePtr,
        out_stride: usize,
        rows: usize,
        n_offset: usize,
        n_rows: usize,
        out_f32: bool,
        mut out_mult: f32,
        mut softcap: f32,
    ) -> Result<()> {
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        assert!(n_offset + n_rows <= w.n && w.k % 256 == 0);
        let mut xs_i = x_stride as i32;
        let mut qd = w.qdata.ptr();
        let mut sc = w.scales.ptr();
        let mut os_i = out_stride as i32;
        let mut rows_i = rows as i32;
        let mut n_i = n_rows as i32;
        let mut k_i = w.k as i32;
        let mut noff_i = n_offset as i32;
        let mut f32_i = i32::from(out_f32);
        let mut args: [*mut c_void; 13] = [
            &mut x as *mut _ as *mut c_void,
            &mut xs_i as *mut _ as *mut c_void,
            &mut qd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut os_i as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut noff_i as *mut _ as *mut c_void,
            &mut f32_i as *mut _ as *mut c_void,
            &mut out_mult as *mut _ as *mut c_void,
            &mut softcap as *mut _ as *mut c_void,
        ];
        let x_aligned16 = (x & 15) == 0 && (x_stride & 7) == 0;
        unsafe {
            if rows >= 2 && x_aligned16 {
                self.fq4_w4a16_tc16.launch(
                    (n_rows.div_ceil(64) as u32, rows.div_ceil(16) as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut args,
                )
            } else {
                self.fq4_w4a16_gemv.launch(
                    (n_rows.div_ceil(4) as u32, rows.div_ceil(4) as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut args,
                )
            }
        }
    }

    /// RMSNorm: `centered = true` uses `(1.0 + w)` (decoder layers), `centered = false` uses `w` (final norm).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        dim: usize,
        mut eps: f32,
        centered: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut rows_i = rows as i32;
        let mut dim_i = dim as i32;
        let mut c_i = i32::from(centered);
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut dim_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Fused centered post-norm (`1.0 + w`, `post_eps`) + in-place residual add onto `residual`.
    #[allow(clippy::too_many_arguments)]
    pub fn post_norm_add(
        &self,
        stream: &Stream,
        mut residual: CuDevicePtr,
        mut h: CuDevicePtr,
        mut w: CuDevicePtr,
        rows: usize,
        dim: usize,
        mut post_eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut rows_i = rows as i32;
        let mut dim_i = dim as i32;
        let mut args: [*mut c_void; 6] = [
            &mut residual as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut dim_i as *mut _ as *mut c_void,
            &mut post_eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.post_norm_add
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// `out[r, i] = bf16(attn[r, i] * sigmoid(qkvg[r, gate_col_off + i]))`.
    #[allow(clippy::too_many_arguments)]
    pub fn sigmoid_gate_mul(
        &self,
        stream: &Stream,
        mut attn: CuDevicePtr,
        mut qkvg: CuDevicePtr,
        qkvg_stride: usize,
        gate_col_off: usize,
        mut out: CuDevicePtr,
        rows: usize,
        q_dim: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut qs_i = qkvg_stride as i32;
        let mut go_i = gate_col_off as i32;
        let mut rows_i = rows as i32;
        let mut qd_i = q_dim as i32;
        let mut args: [*mut c_void; 7] = [
            &mut attn as *mut _ as *mut c_void,
            &mut qkvg as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut go_i as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut qd_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.sigmoid_gate_mul.launch(
                (rows as u32, q_dim.div_ceil(256) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Local SWA layer: weightless QK-norm + RoPE + write K/V into BF16 ring buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_swa_write(
        &self,
        stream: &Stream,
        mut qkvg: CuDevicePtr,
        qkvg_stride: usize,
        mut q_out: CuDevicePtr,
        mut ring_k: CuDevicePtr,
        mut ring_v: CuDevicePtr,
        rows: usize,
        qh: usize,
        kvh: usize,
        ring_cap: usize,
        mut pos0: i64,
        mut eps: f32,
        mut theta: f32,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut qs_i = qkvg_stride as i32;
        let mut qh_i = qh as i32;
        let mut kvh_i = kvh as i32;
        let mut rcap_i = ring_cap as i32;
        let mut args: [*mut c_void; 12] = [
            &mut qkvg as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut ring_k as *mut _ as *mut c_void,
            &mut ring_v as *mut _ as *mut c_void,
            &mut qh_i as *mut _ as *mut c_void,
            &mut kvh_i as *mut _ as *mut c_void,
            &mut rcap_i as *mut _ as *mut c_void,
            &mut pos0 as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qk_norm_rope_swa_write.launch(
                (rows as u32, (qh + kvh) as u32, 1),
                (64, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Global NoPE layer: weightless QK-norm (NO RoPE) + write K/V into QAT `fractional_q4` (gs=32) or BF16 cache.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_nope_global_write(
        &self,
        stream: &Stream,
        mut qkvg: CuDevicePtr,
        qkvg_stride: usize,
        mut q_out: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut k_scales: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut v_scales: CuDevicePtr,
        rows: usize,
        qh: usize,
        kvh: usize,
        max_ctx: usize,
        mut pos0: i64,
        mut eps: f32,
        kv_q4: bool,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut qs_i = qkvg_stride as i32;
        let mut qh_i = qh as i32;
        let mut kvh_i = kvh as i32;
        let mut mc_i = max_ctx as i32;
        let mut q4_i = i32::from(kv_q4);
        let mut args: [*mut c_void; 14] = [
            &mut qkvg as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut k_scales as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut v_scales as *mut _ as *mut c_void,
            &mut qh_i as *mut _ as *mut c_void,
            &mut kvh_i as *mut _ as *mut c_void,
            &mut mc_i as *mut _ as *mut c_void,
            &mut pos0 as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut q4_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qk_norm_nope_global_write.launch(
                (rows as u32, (qh + kvh) as u32, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Split-KV FlashDecoding for Local SWA-2048 layer (BF16 ring KV).
    #[allow(clippy::too_many_arguments)]
    pub fn swa_attn(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut ring_k: CuDevicePtr,
        mut ring_v: CuDevicePtr,
        rows: usize,
        qh: usize,
        kvh: usize,
        ring_cap: usize,
        sliding_win: usize,
        mut pos0: i64,
        mut scale: f32,
        mut pm: CuDevicePtr,
        mut pl: CuDevicePtr,
        mut pacc: CuDevicePtr,
        mut out: CuDevicePtr,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let gqa = qh / kvh;
        let gqa_tiles = gqa.div_ceil(4);
        let mut m_i = rows as i32;
        let mut qh_i = qh as i32;
        let mut kvh_i = kvh as i32;
        let mut rcap_i = ring_cap as i32;
        let mut swin_i = sliding_win as i32;
        let mut args1: [*mut c_void; 14] = [
            &mut q as *mut _ as *mut c_void,
            &mut ring_k as *mut _ as *mut c_void,
            &mut ring_v as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut qh_i as *mut _ as *mut c_void,
            &mut kvh_i as *mut _ as *mut c_void,
            &mut rcap_i as *mut _ as *mut c_void,
            &mut swin_i as *mut _ as *mut c_void,
            &mut pos0 as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut pacc as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.swa_attn_part.launch(
                ((kvh * gqa_tiles) as u32, MG_SWA_SPLITS as u32, rows.div_ceil(8) as u32),
                (256, 1, 1),
                0,
                stream,
                &mut args1,
            )?;
        }
        let mut splits_i = MG_SWA_SPLITS as i32;
        let mut args2: [*mut c_void; 6] = [
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut pacc as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut qh_i as *mut _ as *mut c_void,
            &mut splits_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_merge.launch((rows as u32, qh as u32, 1), (128, 1, 1), 0, stream, &mut args2)
        }
    }

    /// Split-KV FlashDecoding for Global NoPE layer (QAT `fractional_q4` gs=32 OR BF16 KV).
    #[allow(clippy::too_many_arguments)]
    pub fn global_attn(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut k_scales: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut v_scales: CuDevicePtr,
        rows: usize,
        qh: usize,
        kvh: usize,
        mut pos0: i64,
        mut scale: f32,
        kv_q4: bool,
        mut pm: CuDevicePtr,
        mut pl: CuDevicePtr,
        mut pacc: CuDevicePtr,
        mut out: CuDevicePtr,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let gqa = qh / kvh;
        let gqa_tiles = gqa.div_ceil(4);
        let mut m_i = rows as i32;
        let mut qh_i = qh as i32;
        let mut kvh_i = kvh as i32;
        let mut q4_i = i32::from(kv_q4);
        let mut args1: [*mut c_void; 15] = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut k_scales as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut v_scales as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut qh_i as *mut _ as *mut c_void,
            &mut kvh_i as *mut _ as *mut c_void,
            &mut pos0 as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut q4_i as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut pacc as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.global_attn_part.launch(
                ((kvh * gqa_tiles) as u32, MG_GLOBAL_SPLITS as u32, rows.div_ceil(8) as u32),
                (256, 1, 1),
                0,
                stream,
                &mut args1,
            )?;
        }
        let mut splits_i = MG_GLOBAL_SPLITS as i32;
        let mut args2: [*mut c_void; 6] = [
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut pacc as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut qh_i as *mut _ as *mut c_void,
            &mut splits_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_merge.launch((rows as u32, qh as u32, 1), (128, 1, 1), 0, stream, &mut args2)
        }
    }

    /// Copy hidden states `x[rows, D]` into DFlash-2 tap slot `slot` of `taps[rows, n_taps * D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_tap(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut taps: CuDevicePtr,
        rows: usize,
        dim: usize,
        n_taps: usize,
        slot: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut rows_i = rows as i32;
        let mut dim_i = dim as i32;
        let mut nt_i = n_taps as i32;
        let mut sl_i = slot as i32;
        let mut args: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut taps as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut dim_i as *mut _ as *mut c_void,
            &mut nt_i as *mut _ as *mut c_void,
            &mut sl_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.copy_tap.launch(
                (rows as u32, dim.div_ceil(256) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// 2-stage deterministic FP32 argmax over `logits[rows, vocab]` -> `out_idx[rows]`.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_f32(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        vocab: usize,
        rows: usize,
        mut pval: CuDevicePtr,
        mut pidx: CuDevicePtr,
        mut out_idx: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut vocab_i = vocab as i32;
        let mut parts_i = MG_ARGMAX_PARTS as i32;
        let mut args1: [*mut c_void; 5] = [
            &mut logits as *mut _ as *mut c_void,
            &mut vocab_i as *mut _ as *mut c_void,
            &mut parts_i as *mut _ as *mut c_void,
            &mut pval as *mut _ as *mut c_void,
            &mut pidx as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_part.launch(
                (MG_ARGMAX_PARTS as u32, rows as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args1,
            )?;
        }
        let mut args2: [*mut c_void; 4] = [
            &mut pval as *mut _ as *mut c_void,
            &mut pidx as *mut _ as *mut c_void,
            &mut parts_i as *mut _ as *mut c_void,
            &mut out_idx as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_merge.launch((rows as u32, 1, 1), (128, 1, 1), 0, stream, &mut args2)
        }
    }

    /// Dequantize `int4_affine` (`gs = 32`) packed weight `[N, K/2] u8` + `scale/min [N, K/32] f16`
    /// into `[N, K] bf16` (`w = bf16(q * scale + min)`).
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_q4_affine_gs32_bf16(
        &self,
        stream: &Stream,
        mut packed: CuDevicePtr,
        mut scale: CuDevicePtr,
        mut min_val: CuDevicePtr,
        mut out: CuDevicePtr,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        assert!(k % 32 == 0, "dequant_q4_affine_gs32_bf16 requires k % 32 == 0 (got {k})");
        let total = n * (k / 2);
        let blocks = ((total + 255) / 256) as u32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 6] = [
            &mut packed as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut min_val as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dequant_q4_affine_gs32_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Dequantize `int8_symmetric` (`gs = 32`) weight `[N, K] i8` + `scale [N, K/32] f16`
    /// into `[N, K] bf16` (`w = bf16(q * scale)`).
    pub fn dequant_i8_sym_gs32_bf16(
        &self,
        stream: &Stream,
        mut weight: CuDevicePtr,
        mut scale: CuDevicePtr,
        mut out: CuDevicePtr,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        assert!(k % 32 == 0, "dequant_i8_sym_gs32_bf16 requires k % 32 == 0 (got {k})");
        let total = n * k;
        let blocks = ((total + 255) / 256) as u32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 5] = [
            &mut weight as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dequant_i8_sym_gs32_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// In-place 2D axial Vision RoPE (`rotate_half`, 1-indexed `(w + 1, h + 1)`) on `q, k [rows, nh, hd]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_rope_2d_bf16(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut k: CuDevicePtr,
        mut pos_wh: CuDevicePtr,
        rows: usize,
        nh: usize,
        hd: usize,
        mut theta: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(
            hd > 0 && hd % 4 == 0 && (hd / 2) <= 1024,
            "vision_rope_2d_bf16 requires hd % 4 == 0 && hd <= 2048 (got {hd})"
        );
        let mut r_i = rows as i32;
        let mut nh_i = nh as i32;
        let mut hd_i = hd as i32;
        let mut args: [*mut c_void; 7] = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut pos_wh as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nh_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
        ];
        unsafe {
            self.vision_rope_2d_bf16
                .launch((rows as u32, nh as u32, 1), ((hd / 2) as u32, 1, 1), 0, stream, &mut args)
        }
    }

    /// Gather rows from `src[src_rows, dim]` by `idx[out_rows]` into `out[out_rows, dim]`.
    pub fn gather_rows_bf16(
        &self,
        stream: &Stream,
        mut src: CuDevicePtr,
        mut idx: CuDevicePtr,
        mut out: CuDevicePtr,
        src_rows: usize,
        out_rows: usize,
        dim: usize,
    ) -> Result<()> {
        if out_rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut sr_i = src_rows as i32;
        let mut or_i = out_rows as i32;
        let mut d_i = dim as i32;
        let mut args: [*mut c_void; 6] = [
            &mut src as *mut _ as *mut c_void,
            &mut idx as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut sr_i as *mut _ as *mut c_void,
            &mut or_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gather_rows_bf16
                .launch((out_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Fused Muse-Glimmer `pixel_shuffle` (`[grid_h * grid_w, dim]` -> `[n_tokens, dim * merge_size^2]`).
    pub fn pixel_shuffle_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut out: CuDevicePtr,
        grid_h: usize,
        grid_w: usize,
        dim: usize,
        merge_size: usize,
    ) -> Result<()> {
        if grid_h == 0 || grid_w == 0 || dim == 0 {
            return Ok(());
        }
        assert!(
            merge_size > 0 && grid_h % merge_size == 0 && grid_w % merge_size == 0,
            "pixel_shuffle_bf16 requires grid ({grid_h}x{grid_w}) divisible by merge_size={merge_size}"
        );
        let total = grid_h * grid_w * dim;
        let blocks = ((total + 255) / 256) as u32;
        let mut gh_i = grid_h as i32;
        let mut gw_i = grid_w as i32;
        let mut d_i = dim as i32;
        let mut m_i = merge_size as i32;
        let mut args: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut gh_i as *mut _ as *mut c_void,
            &mut gw_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.pixel_shuffle_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    /// Weightless RMSNorm (`MuseGlimmerRMSNorm(with_scale=False)`), supporting in-place (`x == out`).
    pub fn rmsnorm_weightless_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        dim: usize,
        mut eps: f32,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut args: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_weightless_bf16
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    fn bf16_to_f32(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7fffff;
        if exp == 255 {
            return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7c00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let mant = (frac | 0x800000) >> (1 - new_exp);
            let round = (mant + 0x1000 + ((mant >> 13) & 1)) >> 13;
            return sign | (round as u16);
        }
        let round = frac + 0x0fff + ((frac >> 13) & 1);
        if round >= 0x800000 {
            sign | (((new_exp + 1) as u16) << 10)
        } else {
            sign | ((new_exp as u16) << 10) | ((round >> 13) as u16)
        }
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1f) as i32;
        let frac = (h & 0x03ff) as u32;
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7f800000 | (frac << 13));
        }
        f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*seed >> 33) as f32) / ((1u32 << 31) as f32);
        u * 2.0 - 1.0
    }

    fn make_fq4_weight(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        n: usize,
        k: usize,
        seed: &mut u64,
    ) -> (Fq4Weight, Vec<u8>, Vec<u16>, Vec<u16>) {
        assert_eq!(k % 256, 0);
        let groups = k / 256;
        let mut q_nibbles = vec![0u8; n * k];
        let mut packed = vec![0u8; n * (k / 2)];
        let mut scales_f16 = vec![0u16; n * groups];
        let mut offsets_f16 = vec![0u16; n * groups];
        let mut zipped = vec![0u8; n * groups * 4];
        for r in 0..n {
            for g in 0..groups {
                let sc = f32_to_f16(0.002 + 0.01 * (lcg(seed).abs()));
                let off = f32_to_f16(-12.0 + 10.0 * (lcg(seed) * 0.5 + 0.5));
                scales_f16[r * groups + g] = sc;
                offsets_f16[r * groups + g] = off;
                let z_off = (r * groups + g) * 4;
                zipped[z_off..z_off + 2].copy_from_slice(&sc.to_le_bytes());
                zipped[z_off + 2..z_off + 4].copy_from_slice(&off.to_le_bytes());
                for c in 0..256 {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let q = ((*seed >> 40) & 0xF) as u8;
                    q_nibbles[r * k + g * 256 + c] = q;
                }
            }
            for b in 0..(k / 2) {
                packed[r * (k / 2) + b] =
                    (q_nibbles[r * k + 2 * b] & 0xF) | ((q_nibbles[r * k + 2 * b + 1] & 0xF) << 4);
            }
        }
        let qdata = ctx.alloc_device(packed.len()).unwrap();
        let scales = ctx.alloc_device(zipped.len()).unwrap();
        unsafe {
            stream.htod_async(qdata.ptr(), packed.as_ptr(), packed.len()).unwrap();
            stream.htod_async(scales.ptr(), zipped.as_ptr(), zipped.len()).unwrap();
        }
        stream.synchronize().unwrap();
        (Fq4Weight { qdata, scales, sc_off_gm: None, n, k }, q_nibbles, scales_f16, offsets_f16)
    }

    #[test]
    fn muse_glimmer_verify_graph_matches_row_major_bits() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let mg = MuseGlimmerKernels::load(&ctx).unwrap();
        let mut seed = 42;
        for (n, k, rows) in [(8192, 256, 2), (67, 512, 16), (132, 1280, 24), (8196, 1024, 16)] {
            let (mut w, ..) = make_fq4_weight(&ctx, &stream, n, k, &mut seed);
            let act = ActI8Scratch::alloc(&ctx, rows, k).unwrap();
            let x: Vec<_> = (0..rows * k).map(|_| f32_to_bf16(lcg(&mut seed))).collect();
            let input = ctx.alloc_device(x.len() * 2).unwrap();
            let out = ctx.alloc_device(rows * n * 4).unwrap();
            unsafe {
                stream.htod_async(input.ptr(), x.as_ptr().cast(), input.len()).unwrap();
            }
            mg.quant_act_i8(&stream, input.ptr(), k, &act, rows, k).unwrap();
            let project = |weight: &Fq4Weight| {
                mg.fq4_linear_w4a8(&stream, &act, weight, out.ptr(), n, rows, 0, n, true, 1.0, 0.0)
                    .unwrap();
            };
            let read = || {
                let mut bits = vec![0u32; rows * n];
                unsafe {
                    stream.dtoh_async(bits.as_mut_ptr().cast(), out.ptr(), out.len()).unwrap();
                }
                stream.synchronize().unwrap();
                bits
            };
            project(&w);
            let expected = read();
            mg.transpose_fq4_scales(&stream, &mut w).unwrap();
            stream.begin_capture().unwrap();
            project(&w);
            let graph = stream.end_capture_instantiate().unwrap();
            for _ in 0..2 {
                stream.memset_d32_async(out.ptr(), u32::MAX, rows * n).unwrap();
                graph.launch(&stream).unwrap();
                for (i, (a, b)) in expected.iter().zip(read()).enumerate() {
                    assert_eq!(*a, b, "M={rows} N={n} K={k} index={i}");
                }
            }
        }
    }

    #[test]
    fn muse_glimmer_fq4_w4a8_w4a16_and_ops_parity() {
        let ctx = CudaContext::new(0).expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let mg = MuseGlimmerKernels::load(&ctx).expect("load muse_glimmer_ops");
        let mut seed = 0x1234_5678_9abc_def0u64;

        // 1. W4A8 GEMV, both verify tile heights, and prefill + W4A16 GEMV and TC16
        //    with non-power-of-2 N=131, K=768 (3 groups of 256), n_offset=17, softcap=20.0!
        let full_n = 160usize;
        let n_offset = 17usize;
        let n_rows = 131usize;
        let k = 768usize;
        let groups = k / 256;
        let (mut w, q_nib, sc_h, off_h) = make_fq4_weight(&ctx, &stream, full_n, k, &mut seed);
        mg.transpose_fq4_scales(&stream, &mut w).unwrap();
        let scratch = ActI8Scratch::alloc(&ctx, 128, k).unwrap();

        for &rows in &[1usize, 7, 16, 17, 32, 73] {
            let mut x_bf16 = vec![0u16; rows * k];
            for v in &mut x_bf16 {
                *v = f32_to_bf16(lcg(&mut seed) * 2.5);
            }
            let d_x = ctx.alloc_device(x_bf16.len() * 2).unwrap();
            let d_out = ctx.alloc_device(rows * n_rows * 4).unwrap();
            unsafe {
                stream.htod_async(d_x.ptr(), x_bf16.as_ptr() as *const u8, x_bf16.len() * 2).unwrap();
            }

            let out_mult = if rows == 16 { 0.19611614f32 } else { 1.0f32 };
            let softcap = if rows == 16 { 20.0f32 } else { 0.0f32 };

            mg.quant_act_i8(&stream, d_x.ptr(), k, &scratch, rows, k).unwrap();
            mg.fq4_linear_w4a8(
                &stream, &scratch, &w, d_out.ptr(), n_rows, rows, n_offset, n_rows, true, out_mult, softcap,
            )
            .unwrap();
            let mut got_w4a8 = vec![0f32; rows * n_rows];
            unsafe {
                stream.dtoh_async(got_w4a8.as_mut_ptr() as *mut u8, d_out.ptr(), got_w4a8.len() * 4).unwrap();
            }
            stream.synchronize().unwrap();

            // Exact CPU QAD W4A8 reference
            let mut max_err = 0.0f32;
            for r in 0..rows {
                let mut amax = 0.0f32;
                for c in 0..k {
                    amax = amax.max(bf16_to_f32(x_bf16[r * k + c]).abs());
                }
                let asc = f16_to_f32(f32_to_f16((amax / 127.0).max(2.0f32.powi(-24))));
                let mut xq = vec![0i32; k];
                let mut gsum = vec![0f32; groups];
                for g in 0..groups {
                    let mut s = 0i32;
                    for c in 0..256 {
                        let q = (bf16_to_f32(x_bf16[r * k + g * 256 + c]) / asc)
                            .round_ties_even()
                            .clamp(-127.0, 127.0) as i32;
                        xq[g * 256 + c] = q;
                        s += q;
                    }
                    gsum[g] = s as f32;
                }
                for n in 0..n_rows {
                    let wr = n + n_offset;
                    let mut acc = 0.0f64;
                    for g in 0..groups {
                        let sw = f16_to_f32(sc_h[wr * groups + g]) as f64;
                        let off = f16_to_f32(off_h[wr * groups + g]) as f64;
                        let mut idot = 0i64;
                        for c in 0..256 {
                            idot += (xq[g * 256 + c] as i64) * (q_nib[wr * k + g * 256 + c] as i64);
                        }
                        acc += sw * (idot as f64 + off * (gsum[g] as f64));
                    }
                    let mut ref_v = (acc as f32) * asc;
                    if out_mult != 1.0 {
                        ref_v *= out_mult;
                    }
                    if softcap > 0.0 {
                        ref_v = softcap * (ref_v / softcap).tanh();
                    }
                    max_err = max_err.max((got_w4a8[r * n_rows + n] - ref_v).abs());
                }
            }
            assert!(
                max_err < 1e-3,
                "W4A8 parity failed for rows={rows}: max_err={max_err}"
            );

            // Also test W4A16 on rows=1 and rows=16
            if rows == 1 || rows == 16 {
                mg.fq4_linear_w4a16(
                    &stream, d_x.ptr(), k, &w, d_out.ptr(), n_rows, rows, n_offset, n_rows, true, out_mult, softcap,
                )
                .unwrap();
                let mut got_w4a16 = vec![0f32; rows * n_rows];
                unsafe {
                    stream.dtoh_async(got_w4a16.as_mut_ptr() as *mut u8, d_out.ptr(), got_w4a16.len() * 4).unwrap();
                }
                stream.synchronize().unwrap();
                let mut max_err16 = 0.0f32;
                for r in 0..rows {
                    for n in 0..n_rows {
                        let wr = n + n_offset;
                        let mut acc = 0.0f64;
                        for g in 0..groups {
                            let sw = f16_to_f32(sc_h[wr * groups + g]) as f64;
                            let off = f16_to_f32(off_h[wr * groups + g]) as f64;
                            for c in 0..256 {
                                let wv = (q_nib[wr * k + g * 256 + c] as f64 + off) * sw;
                                acc += bf16_to_f32(x_bf16[r * k + g * 256 + c]) as f64 * wv;
                            }
                        }
                        let mut ref_v = acc as f32;
                        if out_mult != 1.0 {
                            ref_v *= out_mult;
                        }
                        if softcap > 0.0 {
                            ref_v = softcap * (ref_v / softcap).tanh();
                        }
                        max_err16 = max_err16.max((got_w4a16[r * n_rows + n] - ref_v).abs());
                    }
                }
                assert!(
                    max_err16 < 5e-2,
                    "W4A16 parity failed for rows={rows}: max_err={max_err16}"
                );
            }
        }

        // 2. Embed FQ4 (normed vs unnormed)
        let d_ids = ctx.alloc_device(12).unwrap();
        let ids: [i32; 3] = [0, 17, 159];
        unsafe {
            stream.htod_async(d_ids.ptr(), ids.as_ptr() as *const u8, 12).unwrap();
        }
        let d_emb = ctx.alloc_device(3 * k * 2).unwrap();
        for &apply_norm in &[false, true] {
            mg.embed_fq4(&stream, d_ids.ptr(), &w, d_emb.ptr(), 3, 1e-5, apply_norm).unwrap();
            let mut got = vec![0u16; 3 * k];
            unsafe {
                stream.dtoh_async(got.as_mut_ptr() as *mut u8, d_emb.ptr(), got.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            for (ri, &tok) in ids.iter().enumerate() {
                let mut row = vec![0f32; k];
                for g in 0..groups {
                    let sw = f16_to_f32(sc_h[tok as usize * groups + g]);
                    let off = f16_to_f32(off_h[tok as usize * groups + g]);
                    for c in 0..256 {
                        row[g * 256 + c] = bf16_to_f32(f32_to_bf16(
                            (q_nib[tok as usize * k + g * 256 + c] as f32 + off) * sw,
                        ));
                    }
                }
                if apply_norm {
                    let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / (k as f32);
                    let inv = (ms + 1e-5).sqrt().recip();
                    for v in &mut row {
                        *v = bf16_to_f32(f32_to_bf16(*v * inv));
                    }
                }
                let err = row
                    .iter()
                    .enumerate()
                    .map(|(c, &v)| (bf16_to_f32(got[ri * k + c]) - v).abs())
                    .fold(0.0f32, f32::max);
                assert!(err <= 2e-2, "embed_fq4(norm={apply_norm}) err={err}");
            }
        }

        // 3. SWA-16 RoPE wrap-around (seq=44 > ring_cap=32 = swin+16) & Global NoPE (kv_q4=false & true) parity!
        let seq = 44usize;
        let swin = 16usize;
        let ring_cap = swin + 16; // margin == max chunk (16) -> zero wrap collision!
        let qh = 4usize;
        let kvh = 2usize;
        let q_dim = qh * 128;
        let kv_dim = kvh * 128;
        let qkvg_dim = 2 * q_dim + 2 * kv_dim;
        let scale = 3.87f32 / 128.0f32.sqrt();
        let theta = 500_000.0f32;

        let mut qkvg_host = vec![0u16; seq * qkvg_dim];
        for v in &mut qkvg_host {
            *v = f32_to_bf16(lcg(&mut seed) * 1.5);
        }
        let d_qkvg = ctx.alloc_device(qkvg_host.len() * 2).unwrap();
        let d_q = ctx.alloc_device(seq * q_dim * 2).unwrap();
        let d_rk = ctx.alloc_device(ring_cap * kv_dim * 2).unwrap();
        let d_rv = ctx.alloc_device(ring_cap * kv_dim * 2).unwrap();
        let d_pm = ctx.alloc_device(seq * qh * MG_GLOBAL_SPLITS * 4).unwrap();
        let d_pl = ctx.alloc_device(seq * qh * MG_GLOBAL_SPLITS * 4).unwrap();
        let d_pacc = ctx.alloc_device(seq * qh * MG_GLOBAL_SPLITS * 128 * 4).unwrap();
        let d_out = ctx.alloc_device(seq * q_dim * 2).unwrap();
        unsafe {
            stream.htod_async(d_qkvg.ptr(), qkvg_host.as_ptr() as *const u8, qkvg_host.len() * 2).unwrap();
        }
        // Feed in 3 chunks (13, 15, 16) to exercise wrap-around + sliding window!
        let mut pos = 0usize;
        for &ch in &[13usize, 15, 16] {
            let src = d_qkvg.at(pos * qkvg_dim * 2);
            let qdst = d_q.at(pos * q_dim * 2);
            let odst = d_out.at(pos * q_dim * 2);
            mg.qk_norm_rope_swa_write(
                &stream, src, qkvg_dim, qdst, d_rk.ptr(), d_rv.ptr(), ch, qh, kvh, ring_cap, pos as i64, 1e-5, theta, 0,
            ).unwrap();
            mg.swa_attn(
                &stream, qdst, d_rk.ptr(), d_rv.ptr(), ch, qh, kvh, ring_cap, swin, pos as i64, scale,
                d_pm.ptr(), d_pl.ptr(), d_pacc.ptr(), odst, 0,
            ).unwrap();
            pos += ch;
        }
        let mut got_swa = vec![0u16; seq * q_dim];
        unsafe {
            stream.dtoh_async(got_swa.as_mut_ptr() as *mut u8, d_out.ptr(), got_swa.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();

        // CPU FP64 SWA reference
        let mut q_ref = vec![0f64; seq * q_dim];
        let mut k_ref = vec![0f64; seq * kv_dim];
        let mut v_ref = vec![0f64; seq * kv_dim];
        for p in 0..seq {
            let row = &qkvg_host[p * qkvg_dim..(p + 1) * qkvg_dim];
            for h in 0..qh {
                let sl = &row[h * 128..(h + 1) * 128];
                let ms: f64 = sl.iter().map(|&x| (bf16_to_f32(x) as f64).powi(2)).sum::<f64>() / 128.0;
                let inv = (ms + 1e-5).sqrt().recip();
                for d in 0..64 {
                    let a = bf16_to_f32(f32_to_bf16((bf16_to_f32(sl[d]) as f64 * inv) as f32)) as f64;
                    let b = bf16_to_f32(f32_to_bf16((bf16_to_f32(sl[d + 64]) as f64 * inv) as f32)) as f64;
                    let ang = (p as f64) * (theta as f64).powf(-2.0 * (d as f64) / 128.0);
                    let (sn, cs) = ang.sin_cos();
                    q_ref[p * q_dim + h * 128 + d] = bf16_to_f32(f32_to_bf16((a * cs - b * sn) as f32)) as f64;
                    q_ref[p * q_dim + h * 128 + d + 64] = bf16_to_f32(f32_to_bf16((b * cs + a * sn) as f32)) as f64;
                }
            }
            for kh in 0..kvh {
                let sl = &row[q_dim + kh * 128..q_dim + (kh + 1) * 128];
                let ms: f64 = sl.iter().map(|&x| (bf16_to_f32(x) as f64).powi(2)).sum::<f64>() / 128.0;
                let inv = (ms + 1e-5).sqrt().recip();
                for d in 0..64 {
                    let a = bf16_to_f32(f32_to_bf16((bf16_to_f32(sl[d]) as f64 * inv) as f32)) as f64;
                    let b = bf16_to_f32(f32_to_bf16((bf16_to_f32(sl[d + 64]) as f64 * inv) as f32)) as f64;
                    let ang = (p as f64) * (theta as f64).powf(-2.0 * (d as f64) / 128.0);
                    let (sn, cs) = ang.sin_cos();
                    k_ref[p * kv_dim + kh * 128 + d] = bf16_to_f32(f32_to_bf16((a * cs - b * sn) as f32)) as f64;
                    k_ref[p * kv_dim + kh * 128 + d + 64] = bf16_to_f32(f32_to_bf16((b * cs + a * sn) as f32)) as f64;
                }
                for d in 0..128 {
                    v_ref[p * kv_dim + kh * 128 + d] = bf16_to_f32(row[q_dim + kv_dim + kh * 128 + d]) as f64;
                }
            }
        }
        let mut swa_err = 0.0f64;
        for p in 0..seq {
            let lo = p.saturating_sub(swin - 1);
            for h in 0..qh {
                let kh = h / (qh / kvh);
                let mut scores = Vec::with_capacity(p - lo + 1);
                let mut mx = f64::NEG_INFINITY;
                for t in lo..=p {
                    let mut dot = 0.0;
                    for d in 0..128 {
                        dot += q_ref[p * q_dim + h * 128 + d] * k_ref[t * kv_dim + kh * 128 + d];
                    }
                    let s = dot * (scale as f64);
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut sum = 0.0;
                let mut out_v = [0.0f64; 128];
                for (ti, &s) in scores.iter().enumerate() {
                    let w = (s - mx).exp();
                    sum += w;
                    let t = lo + ti;
                    for d in 0..128 {
                        out_v[d] += w * v_ref[t * kv_dim + kh * 128 + d];
                    }
                }
                for d in 0..128 {
                    let rv = out_v[d] / sum;
                    let gv = bf16_to_f32(got_swa[p * q_dim + h * 128 + d]) as f64;
                    swa_err = swa_err.max((gv - rv).abs());
                }
            }
        }
        assert!(swa_err < 1e-2, "SWA-16 RoPE wrap-around parity failed: max_err={swa_err}");

        // 4. Global NoPE attention parity: BF16 KV vs QAT `fractional_q4` gs=32 KV
        let d_gk_bf16 = ctx.alloc_device(seq * kv_dim * 2).unwrap();
        let d_gv_bf16 = ctx.alloc_device(seq * kv_dim * 2).unwrap();
        let d_gk_q4 = ctx.alloc_device(seq * kvh * 64).unwrap();
        let d_gv_q4 = ctx.alloc_device(seq * kvh * 64).unwrap();
        let d_gks = ctx.alloc_device(seq * kvh * 16).unwrap();
        let d_gvs = ctx.alloc_device(seq * kvh * 16).unwrap();
        let d_out_bf16 = ctx.alloc_device(seq * q_dim * 2).unwrap();
        let d_out_q4 = ctx.alloc_device(seq * q_dim * 2).unwrap();

        mg.qk_norm_nope_global_write(
            &stream, d_qkvg.ptr(), qkvg_dim, d_q.ptr(), d_gk_bf16.ptr(), 0, d_gv_bf16.ptr(), 0,
            seq, qh, kvh, seq, 0, 1e-5, false, 0,
        ).unwrap();
        mg.global_attn(
            &stream, d_q.ptr(), d_gk_bf16.ptr(), 0, d_gv_bf16.ptr(), 0, seq, qh, kvh, 0, scale, false,
            d_pm.ptr(), d_pl.ptr(), d_pacc.ptr(), d_out_bf16.ptr(), 0,
        ).unwrap();

        mg.qk_norm_nope_global_write(
            &stream, d_qkvg.ptr(), qkvg_dim, d_q.ptr(), d_gk_q4.ptr(), d_gks.ptr(), d_gv_q4.ptr(), d_gvs.ptr(),
            seq, qh, kvh, seq, 0, 1e-5, true, 0,
        ).unwrap();
        mg.global_attn(
            &stream, d_q.ptr(), d_gk_q4.ptr(), d_gks.ptr(), d_gv_q4.ptr(), d_gvs.ptr(), seq, qh, kvh, 0, scale, true,
            d_pm.ptr(), d_pl.ptr(), d_pacc.ptr(), d_out_q4.ptr(), 0,
        ).unwrap();

        let mut g_bf16 = vec![0u16; seq * q_dim];
        let mut g_q4 = vec![0u16; seq * q_dim];
        unsafe {
            stream.dtoh_async(g_bf16.as_mut_ptr() as *mut u8, d_out_bf16.ptr(), g_bf16.len() * 2).unwrap();
            stream.dtoh_async(g_q4.as_mut_ptr() as *mut u8, d_out_q4.ptr(), g_q4.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();

        // Check BF16 vs Q4 global attention close agreement (within 4-bit KV quantization noise!)
        let mut dot_num = 0.0f64;
        let mut norm_a = 0.0f64;
        let mut norm_b = 0.0f64;
        for (&a, &b) in g_bf16.iter().zip(&g_q4) {
            let fa = bf16_to_f32(a) as f64;
            let fb = bf16_to_f32(b) as f64;
            assert!(fa.is_finite() && fb.is_finite());
            dot_num += fa * fb;
            norm_a += fa * fa;
            norm_b += fb * fb;
        }
        let cos = dot_num / (norm_a.sqrt() * norm_b.sqrt());
        assert!(cos > 0.99, "Global NoPE Q4-g32 KV cosine vs BF16 too low: {cos}");

        // Exact CPU `fractional_q4` (gs=32) quant/dequant reference check on the same Global NoPE KV!
        let quant_dequant_head_fq4_gs32 = |vals: &[f32; 128]| -> [f64; 128] {
            let mut out = [0.0f64; 128];
            for g in 0..4 {
                let sl = &vals[g * 32..(g + 1) * 32];
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for &v in sl {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                let diff = hi - lo;
                let span = if diff > 0.0 { diff } else { hi.abs() };
                let min_sc = (2.0f32).powi(-24).max(lo.abs() / 65000.0);
                let sc = f16_to_f32(f32_to_f16((span / 15.0).max(min_sc)));
                let inv_sc = 1.0 / sc;
                let off = f16_to_f32(f32_to_f16(lo * inv_sc));
                for (i, &v) in sl.iter().enumerate() {
                    let q = (v * inv_sc - off).round_ties_even().clamp(0.0, 15.0);
                    out[g * 32 + i] = ((q + off) * sc) as f64;
                }
            }
            out
        };
        let mut gq_ref = vec![0.0f64; seq * q_dim];
        let mut gk_ref_q4 = vec![0.0f64; seq * kv_dim];
        let mut gv_ref_q4 = vec![0.0f64; seq * kv_dim];
        for p in 0..seq {
            let row = &qkvg_host[p * qkvg_dim..(p + 1) * qkvg_dim];
            for h in 0..qh {
                let sl = &row[h * 128..(h + 1) * 128];
                let ms: f64 = sl.iter().map(|&x| (bf16_to_f32(x) as f64).powi(2)).sum::<f64>() / 128.0;
                let inv = (ms + 1e-5).sqrt().recip();
                for d in 0..128 {
                    gq_ref[p * q_dim + h * 128 + d] =
                        bf16_to_f32(f32_to_bf16((bf16_to_f32(sl[d]) as f64 * inv) as f32)) as f64;
                }
            }
            for kh in 0..kvh {
                let sl = &row[q_dim + kh * 128..q_dim + (kh + 1) * 128];
                let ms: f64 = sl.iter().map(|&x| (bf16_to_f32(x) as f64).powi(2)).sum::<f64>() / 128.0;
                let inv = (ms + 1e-5).sqrt().recip();
                let mut kh_f = [0.0f32; 128];
                let mut vh_f = [0.0f32; 128];
                for d in 0..128 {
                    kh_f[d] = bf16_to_f32(f32_to_bf16((bf16_to_f32(sl[d]) as f64 * inv) as f32));
                    vh_f[d] = bf16_to_f32(row[q_dim + kv_dim + kh * 128 + d]);
                }
                let kq = quant_dequant_head_fq4_gs32(&kh_f);
                let vq = quant_dequant_head_fq4_gs32(&vh_f);
                gk_ref_q4[p * kv_dim + kh * 128..p * kv_dim + (kh + 1) * 128].copy_from_slice(&kq);
                gv_ref_q4[p * kv_dim + kh * 128..p * kv_dim + (kh + 1) * 128].copy_from_slice(&vq);
            }
        }
        let mut gq4_err = 0.0f64;
        for p in 0..seq {
            for h in 0..qh {
                let kh = h / (qh / kvh);
                let mut scores = Vec::with_capacity(p + 1);
                let mut mx = f64::NEG_INFINITY;
                for t in 0..=p {
                    let mut dot = 0.0;
                    for d in 0..128 {
                        dot += gq_ref[p * q_dim + h * 128 + d] * gk_ref_q4[t * kv_dim + kh * 128 + d];
                    }
                    let s = dot * (scale as f64);
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut sum = 0.0;
                let mut out_v = [0.0f64; 128];
                for (t, &s) in scores.iter().enumerate() {
                    let w = (s - mx).exp();
                    sum += w;
                    for d in 0..128 {
                        out_v[d] += w * gv_ref_q4[t * kv_dim + kh * 128 + d];
                    }
                }
                for d in 0..128 {
                    let rv = out_v[d] / sum;
                    let gv = bf16_to_f32(g_q4[p * q_dim + h * 128 + d]) as f64;
                    gq4_err = gq4_err.max((gv - rv).abs());
                }
            }
        }
        assert!(
            gq4_err < 1.5e-2,
            "Global NoPE Q4-g32 exact quantized-KV parity failed: max_err={gq4_err}"
        );

        // 5. RMSNorm (centered `1+w` vs standard `w`), post_norm_add, sigmoid_gate_mul, argmax_f32
        let nr = 3usize;
        let nd = 512usize;
        let mut x_bf16 = vec![0u16; nr * nd];
        let mut w_bf16 = vec![0u16; nd];
        let mut res_bf16 = vec![0u16; nr * nd];
        for v in &mut x_bf16 {
            *v = f32_to_bf16(lcg(&mut seed) * 2.0);
        }
        for v in &mut w_bf16 {
            *v = f32_to_bf16(lcg(&mut seed) * 0.4);
        }
        for v in &mut res_bf16 {
            *v = f32_to_bf16(lcg(&mut seed) * 1.5);
        }
        let d_xn = ctx.alloc_device(nr * nd * 2).unwrap();
        let d_wn = ctx.alloc_device(nd * 2).unwrap();
        let d_res = ctx.alloc_device(nr * nd * 2).unwrap();
        let d_yn = ctx.alloc_device(nr * nd * 2).unwrap();
        unsafe {
            stream.htod_async(d_xn.ptr(), x_bf16.as_ptr() as *const u8, nr * nd * 2).unwrap();
            stream.htod_async(d_wn.ptr(), w_bf16.as_ptr() as *const u8, nd * 2).unwrap();
            stream.htod_async(d_res.ptr(), res_bf16.as_ptr() as *const u8, nr * nd * 2).unwrap();
        }
        for centered in [false, true] {
            mg.rmsnorm(&stream, d_xn.ptr(), d_wn.ptr(), d_yn.ptr(), nr, nd, 1e-5, centered).unwrap();
            let mut got = vec![0u16; nr * nd];
            unsafe {
                stream.dtoh_async(got.as_mut_ptr() as *mut u8, d_yn.ptr(), nr * nd * 2).unwrap();
            }
            stream.synchronize().unwrap();
            let mut err = 0.0f64;
            for r in 0..nr {
                let row = &x_bf16[r * nd..(r + 1) * nd];
                let ms: f64 = row.iter().map(|&v| (bf16_to_f32(v) as f64).powi(2)).sum::<f64>() / nd as f64;
                let inv = (ms + 1e-5).sqrt().recip();
                for c in 0..nd {
                    let wv = bf16_to_f32(w_bf16[c]) as f64 + if centered { 1.0 } else { 0.0 };
                    let rv = (bf16_to_f32(row[c]) as f64) * inv * wv;
                    err = err.max((bf16_to_f32(got[r * nd + c]) as f64 - rv).abs());
                }
            }
            assert!(err < 1.5e-2, "rmsnorm(centered={centered}) max_err={err}");
        }
        mg.post_norm_add(&stream, d_res.ptr(), d_xn.ptr(), d_wn.ptr(), nr, nd, 1e-8).unwrap();
        let mut got_res = vec![0u16; nr * nd];
        unsafe {
            stream.dtoh_async(got_res.as_mut_ptr() as *mut u8, d_res.ptr(), nr * nd * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let mut pna_err = 0.0f64;
        for r in 0..nr {
            let row = &x_bf16[r * nd..(r + 1) * nd];
            let ms: f64 = row.iter().map(|&v| (bf16_to_f32(v) as f64).powi(2)).sum::<f64>() / nd as f64;
            let inv = (ms + 1e-8).sqrt().recip();
            for c in 0..nd {
                let rv = (bf16_to_f32(res_bf16[r * nd + c]) as f64)
                    + (bf16_to_f32(row[c]) as f64) * inv * (1.0 + bf16_to_f32(w_bf16[c]) as f64);
                pna_err = pna_err.max((bf16_to_f32(got_res[r * nd + c]) as f64 - rv).abs());
            }
        }
        assert!(pna_err < 2e-2, "post_norm_add max_err={pna_err}");

        // Sigmoid attention gate: out[r, c] *= sigmoid(qkvg[r, gate_off + c])
        let mut att_buf = vec![0u16; seq * q_dim];
        for v in &mut att_buf {
            *v = f32_to_bf16(lcg(&mut seed) * 1.5);
        }
        let d_att = ctx.alloc_device(seq * q_dim * 2).unwrap();
        let d_att_out = ctx.alloc_device(seq * q_dim * 2).unwrap();
        unsafe {
            stream.htod_async(d_att.ptr(), att_buf.as_ptr() as *const u8, seq * q_dim * 2).unwrap();
        }
        mg.sigmoid_gate_mul(&stream, d_att.ptr(), d_qkvg.ptr(), qkvg_dim, q_dim + 2 * kv_dim, d_att_out.ptr(), seq, q_dim).unwrap();
        let mut got_att = vec![0u16; seq * q_dim];
        unsafe {
            stream.dtoh_async(got_att.as_mut_ptr() as *mut u8, d_att_out.ptr(), seq * q_dim * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let mut sg_err = 0.0f64;
        for r in 0..seq {
            for c in 0..q_dim {
                let a = bf16_to_f32(att_buf[r * q_dim + c]) as f64;
                let g = bf16_to_f32(qkvg_host[r * qkvg_dim + q_dim + 2 * kv_dim + c]) as f64;
                let rv = a / (1.0 + (-g).exp());
                sg_err = sg_err.max((bf16_to_f32(got_att[r * q_dim + c]) as f64 - rv).abs());
            }
        }
        assert!(sg_err < 1e-2, "sigmoid_gate_mul max_err={sg_err}");

        // Edge case: pathological constant-offset V (-50000.0) in Global Q4-g32 must stay finite (no fp16 offset overflow!)
        let mut edge_qkvg = vec![f32_to_bf16(0.25); qkvg_dim];
        for c in 0..kv_dim {
            edge_qkvg[q_dim + kv_dim + c] = f32_to_bf16(-50_000.0);
        }
        let d_eq = ctx.alloc_device(qkvg_dim * 2).unwrap();
        let d_eo = ctx.alloc_device(q_dim * 2).unwrap();
        unsafe {
            stream.htod_async(d_eq.ptr(), edge_qkvg.as_ptr() as *const u8, qkvg_dim * 2).unwrap();
        }
        mg.qk_norm_nope_global_write(
            &stream, d_eq.ptr(), qkvg_dim, d_q.ptr(), d_gk_q4.ptr(), d_gks.ptr(), d_gv_q4.ptr(), d_gvs.ptr(),
            1, qh, kvh, seq, 0, 1e-5, true, 0,
        ).unwrap();
        mg.global_attn(
            &stream, d_q.ptr(), d_gk_q4.ptr(), d_gks.ptr(), d_gv_q4.ptr(), d_gvs.ptr(), 1, qh, kvh, 0, scale, true,
            d_pm.ptr(), d_pl.ptr(), d_pacc.ptr(), d_eo.ptr(), 0,
        ).unwrap();
        let mut got_edge = vec![0u16; q_dim];
        unsafe {
            stream.dtoh_async(got_edge.as_mut_ptr() as *mut u8, d_eo.ptr(), q_dim * 2).unwrap();
        }
        stream.synchronize().unwrap();
        for &v in &got_edge {
            let fv = bf16_to_f32(v);
            assert!(fv.is_finite() && (fv + 50_000.0).abs() < 600.0, "constant -50000 Q4 KV corrupted: {fv}");
        }

        // Deterministic argmax_f32 including exact-tie lowest-index rule
        let vocab = 131_072usize;
        let a_rows = 3usize;
        let mut logits = vec![-1.0f32; a_rows * vocab];
        logits[0 * vocab + 7] = 5.0;
        logits[0 * vocab + 99_999] = 5.0; // tie -> must pick 7
        logits[1 * vocab + 131_071] = 12.25;
        logits[2 * vocab + 65_536] = 3.5;
        logits[2 * vocab + 65_535] = 3.5; // tie across partition boundary -> must pick 65_535
        let d_lg = ctx.alloc_device(a_rows * vocab * 4).unwrap();
        let d_apv = ctx.alloc_device(a_rows * 128 * 4).unwrap();
        let d_api = ctx.alloc_device(a_rows * 128 * 4).unwrap();
        let d_aout = ctx.alloc_device(a_rows * 4).unwrap();
        unsafe {
            stream.htod_async(d_lg.ptr(), logits.as_ptr() as *const u8, logits.len() * 4).unwrap();
        }
        mg.argmax_f32(&stream, d_lg.ptr(), vocab, a_rows, d_apv.ptr(), d_api.ptr(), d_aout.ptr()).unwrap();
        let mut got_idx = vec![0i32; a_rows];
        unsafe {
            stream.dtoh_async(got_idx.as_mut_ptr() as *mut u8, d_aout.ptr(), a_rows * 4).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(got_idx, vec![7, 131_071, 65_535], "argmax_f32 tie-break mismatch");

        // 6. Bit-for-bit FP32 equality across W4A8 `gemv` (rows=1), `tc16` (rows=16), and `tc64` (rows=64)
        //    at K=1536 (6 groups: exercises both the 4-group unroll and tail) with varied per-group scales!
        let k_big = 1536usize;
        let n_big = 131usize;
        let g_big = k_big / 256;
        let mut qn_big = vec![0u8; n_big * k_big];
        let mut sc_big = vec![0u16; n_big * g_big];
        let mut off_big = vec![0u16; n_big * g_big];
        for v in &mut qn_big {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((seed >> 32) & 0xF) as u8;
        }
        for i in 0..sc_big.len() {
            sc_big[i] = f32_to_f16(0.005 + 0.04 * (lcg(&mut seed) * 0.5 + 0.5));
            off_big[i] = f32_to_f16(-8.5 + 3.0 * lcg(&mut seed));
        }
        let mut pk_big = vec![0u8; n_big * (k_big / 2)];
        for r in 0..n_big {
            for b in 0..(k_big / 2) {
                pk_big[r * (k_big / 2) + b] = qn_big[r * k_big + 2 * b] | (qn_big[r * k_big + 2 * b + 1] << 4);
            }
        }
        let mut zip_big = Vec::with_capacity(sc_big.len() * 4);
        for (&s, &o) in sc_big.iter().zip(&off_big) {
            zip_big.extend_from_slice(&s.to_le_bytes());
            zip_big.extend_from_slice(&o.to_le_bytes());
        }
        let d_qb = ctx.alloc_device(pk_big.len()).unwrap();
        let d_sb = ctx.alloc_device(zip_big.len()).unwrap();
        let mut x_big = vec![0u16; 64 * k_big];
        for v in &mut x_big {
            *v = f32_to_bf16(lcg(&mut seed) * 2.5);
        }
        let d_xb = ctx.alloc_device(x_big.len() * 2).unwrap();
        let d_ob1 = ctx.alloc_device(n_big * 4).unwrap();
        let d_ob16 = ctx.alloc_device(16 * n_big * 4).unwrap();
        let d_ob64 = ctx.alloc_device(64 * n_big * 4).unwrap();
        let act_big = ActI8Scratch::alloc(&ctx, 64, k_big).unwrap();
        unsafe {
            stream.htod_async(d_qb.ptr(), pk_big.as_ptr(), pk_big.len()).unwrap();
            stream.htod_async(d_sb.ptr(), zip_big.as_ptr(), zip_big.len()).unwrap();
            stream.htod_async(d_xb.ptr(), x_big.as_ptr() as *const u8, x_big.len() * 2).unwrap();
        }
        let mut w_big = Fq4Weight { qdata: d_qb, scales: d_sb, sc_off_gm: None, n: n_big, k: k_big };
        mg.transpose_fq4_scales(&stream, &mut w_big).unwrap();
        mg.quant_act_i8(&stream, d_xb.ptr(), k_big, &act_big, 64, k_big).unwrap();
        mg.fq4_linear_w4a8(&stream, &act_big, &w_big, d_ob1.ptr(), n_big, 1, 0, n_big, true, 1.0, 0.0).unwrap();
        mg.fq4_linear_w4a8(&stream, &act_big, &w_big, d_ob16.ptr(), n_big, 16, 0, n_big, true, 1.0, 0.0).unwrap();
        mg.fq4_linear_w4a8(&stream, &act_big, &w_big, d_ob64.ptr(), n_big, 64, 0, n_big, true, 1.0, 0.0).unwrap();
        let mut o1 = vec![0f32; n_big];
        let mut o16 = vec![0f32; n_big];
        let mut o64 = vec![0f32; n_big];
        unsafe {
            stream.dtoh_async(o1.as_mut_ptr() as *mut u8, d_ob1.ptr(), n_big * 4).unwrap();
            stream.dtoh_async(o16.as_mut_ptr() as *mut u8, d_ob16.ptr(), n_big * 4).unwrap();
            stream.dtoh_async(o64.as_mut_ptr() as *mut u8, d_ob64.ptr(), n_big * 4).unwrap();
        }
        stream.synchronize().unwrap();
        for c in 0..n_big {
            assert_eq!(o1[c].to_bits(), o16[c].to_bits(), "W4A8 gemv != tc16 at col {c}: {} vs {}", o1[c], o16[c]);
            assert_eq!(o1[c].to_bits(), o64[c].to_bits(), "W4A8 gemv != tc64 at col {c}: {} vs {}", o1[c], o64[c]);
        }
    }

    #[test]
    fn muse_glimmer_vision_helpers_parity() {
        let ctx = CudaContext::new(0).expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let mg = MuseGlimmerKernels::load(&ctx).expect("load muse_glimmer_ops");
        let mut seed = 0xfeed_face_cafe_beefu64;

        // 1. int4_affine gs=32 dequant -> BF16
        let (n, k) = (37usize, 96usize);
        let gs = k / 32;
        let mut packed = vec![0u8; n * (k / 2)];
        let mut sc = vec![0u16; n * gs];
        let mut mn = vec![0u16; n * gs];
        for b in &mut packed {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (seed >> 40) as u8;
        }
        for i in 0..sc.len() {
            sc[i] = f32_to_f16(0.01 + 0.05 * (lcg(&mut seed) * 0.5 + 0.5));
            mn[i] = f32_to_f16(-0.4 + 0.2 * lcg(&mut seed));
        }
        let d_pk = ctx.alloc_device(packed.len()).unwrap();
        let d_sc = ctx.alloc_device(sc.len() * 2).unwrap();
        let d_mn = ctx.alloc_device(mn.len() * 2).unwrap();
        let d_out = ctx.alloc_device(n * k * 2).unwrap();
        unsafe {
            stream.htod_async(d_pk.ptr(), packed.as_ptr(), packed.len()).unwrap();
            stream.htod_async(d_sc.ptr(), sc.as_ptr() as *const u8, sc.len() * 2).unwrap();
            stream.htod_async(d_mn.ptr(), mn.as_ptr() as *const u8, mn.len() * 2).unwrap();
        }
        mg.dequant_q4_affine_gs32_bf16(&stream, d_pk.ptr(), d_sc.ptr(), d_mn.ptr(), d_out.ptr(), n, k)
            .unwrap();
        let mut got_q4 = vec![0u16; n * k];
        unsafe {
            stream.dtoh_async(got_q4.as_mut_ptr() as *mut u8, d_out.ptr(), n * k * 2).unwrap();
        }
        stream.synchronize().unwrap();
        for r in 0..n {
            for c in 0..k {
                let byte = packed[r * (k / 2) + c / 2];
                let q = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 } as f32;
                let s = f16_to_f32(sc[r * gs + c / 32]);
                let m = f16_to_f32(mn[r * gs + c / 32]);
                let expect = f32_to_bf16(q.mul_add(s, m));
                assert_eq!(got_q4[r * k + c], expect, "q4_affine mismatch at ({r},{c})");
            }
        }

        // 2. int8_symmetric gs=32 dequant -> BF16
        let mut w_i8 = vec![0i8; n * k];
        for v in &mut w_i8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (seed >> 48) as i8;
        }
        let d_i8 = ctx.alloc_device(w_i8.len()).unwrap();
        unsafe {
            stream.htod_async(d_i8.ptr(), w_i8.as_ptr() as *const u8, w_i8.len()).unwrap();
        }
        mg.dequant_i8_sym_gs32_bf16(&stream, d_i8.ptr(), d_sc.ptr(), d_out.ptr(), n, k).unwrap();
        let mut got_i8 = vec![0u16; n * k];
        unsafe {
            stream.dtoh_async(got_i8.as_mut_ptr() as *mut u8, d_out.ptr(), n * k * 2).unwrap();
        }
        stream.synchronize().unwrap();
        for r in 0..n {
            for c in 0..k {
                let expect = f32_to_bf16((w_i8[r * k + c] as f32) * f16_to_f32(sc[r * gs + c / 32]));
                assert_eq!(got_i8[r * k + c], expect, "i8_sym mismatch at ({r},{c})");
            }
        }

        // 3. 2D axial Vision RoPE (hd=96, nh=16, 1-indexed (w+1, h+1), rotate_half)
        let (rows, nh, hd) = (24usize, 16usize, 96usize);
        let mut q_h = vec![0u16; rows * nh * hd];
        let mut k_h = vec![0u16; rows * nh * hd];
        for v in q_h.iter_mut().chain(k_h.iter_mut()) {
            *v = f32_to_bf16(lcg(&mut seed) * 2.0);
        }
        let mut pos_wh = Vec::with_capacity(rows * 2);
        for r in 0..rows {
            pos_wh.push(((r % 6) + 1) as i32); // w + 1
            pos_wh.push(((r / 6) + 1) as i32); // h + 1
        }
        let d_q = ctx.alloc_device(q_h.len() * 2).unwrap();
        let d_k = ctx.alloc_device(k_h.len() * 2).unwrap();
        let d_pos = ctx.alloc_device(pos_wh.len() * 4).unwrap();
        unsafe {
            stream.htod_async(d_q.ptr(), q_h.as_ptr() as *const u8, q_h.len() * 2).unwrap();
            stream.htod_async(d_k.ptr(), k_h.as_ptr() as *const u8, k_h.len() * 2).unwrap();
            stream.htod_async(d_pos.ptr(), pos_wh.as_ptr() as *const u8, pos_wh.len() * 4).unwrap();
        }
        mg.vision_rope_2d_bf16(&stream, d_q.ptr(), d_k.ptr(), d_pos.ptr(), rows, nh, hd, 10_000.0)
            .unwrap();
        let mut got_q = vec![0u16; q_h.len()];
        let mut got_k = vec![0u16; k_h.len()];
        unsafe {
            stream.dtoh_async(got_q.as_mut_ptr() as *mut u8, d_q.ptr(), got_q.len() * 2).unwrap();
            stream.dtoh_async(got_k.as_mut_ptr() as *mut u8, d_k.ptr(), got_k.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let half = hd / 2;
        let qtr = hd / 4;
        let mut max_rope_err = 0.0f32;
        for r in 0..rows {
            for h in 0..nh {
                for p in 0..half {
                    let axis = if p < qtr { 0 } else { 1 };
                    let kf = if p < qtr { p } else { p - qtr };
                    let inv_freq = 1.0f32 / 10_000.0f32.powf((2.0 * kf as f32) / half as f32);
                    let ang = (pos_wh[r * 2 + axis] as f32) * inv_freq;
                    let c = bf16_to_f32(f32_to_bf16(ang.cos()));
                    let s = bf16_to_f32(f32_to_bf16(ang.sin()));
                    let base = (r * nh + h) * hd;
                    for (orig, got) in [(&q_h, &got_q), (&k_h, &got_k)] {
                        let x0 = bf16_to_f32(orig[base + p]);
                        let x1 = bf16_to_f32(orig[base + p + half]);
                        let e0 = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
                        let e1 = bf16_to_f32(f32_to_bf16(x1 * c + x0 * s));
                        max_rope_err = max_rope_err
                            .max((bf16_to_f32(got[base + p]) - e0).abs())
                            .max((bf16_to_f32(got[base + p + half]) - e1).abs());
                    }
                }
            }
        }
        assert!(max_rope_err <= 2e-2, "vision_rope_2d max_err={max_rope_err}");

        // 4. gather_rows_bf16 & pixel_shuffle_bf16 (non-square 4x6 grid, dim=19, merge_size=2)
        let (gh, gw, dim, ms) = (4usize, 6usize, 19usize, 2usize);
        let n_p = gh * gw;
        let src_rows: Vec<u16> = (0..(n_p * dim)).map(|i| f32_to_bf16((i % 251) as f32 * 0.25)).collect();
        let perm: Vec<i32> = (0..n_p as i32).rev().collect();
        let d_src = ctx.alloc_device(src_rows.len() * 2).unwrap();
        let d_perm = ctx.alloc_device(perm.len() * 4).unwrap();
        let d_gath = ctx.alloc_device(src_rows.len() * 2).unwrap();
        let d_shuf = ctx.alloc_device(src_rows.len() * 2).unwrap();
        unsafe {
            stream.htod_async(d_src.ptr(), src_rows.as_ptr() as *const u8, src_rows.len() * 2).unwrap();
            stream.htod_async(d_perm.ptr(), perm.as_ptr() as *const u8, perm.len() * 4).unwrap();
        }
        mg.gather_rows_bf16(&stream, d_src.ptr(), d_perm.ptr(), d_gath.ptr(), n_p, n_p, dim).unwrap();
        mg.pixel_shuffle_bf16(&stream, d_src.ptr(), d_shuf.ptr(), gh, gw, dim, ms).unwrap();
        let mut got_gath = vec![0u16; src_rows.len()];
        let mut got_shuf = vec![0u16; src_rows.len()];
        unsafe {
            stream.dtoh_async(got_gath.as_mut_ptr() as *mut u8, d_gath.ptr(), got_gath.len() * 2).unwrap();
            stream.dtoh_async(got_shuf.as_mut_ptr() as *mut u8, d_shuf.ptr(), got_shuf.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        for r in 0..n_p {
            let sr = perm[r] as usize;
            assert_eq!(&got_gath[r * dim..(r + 1) * dim], &src_rows[sr * dim..(sr + 1) * dim]);
        }
        let bw = gw / ms;
        let f2 = ms * ms;
        for br in 0..(gh / ms) {
            for bc in 0..bw {
                let tok = br * bw + bc;
                for d in 0..dim {
                    for ir in 0..ms {
                        for ic in 0..ms {
                            let s = ir * ms + ic;
                            let sr = (br * ms + ir) * gw + (bc * ms + ic);
                            assert_eq!(
                                got_shuf[tok * dim * f2 + d * f2 + s],
                                src_rows[sr * dim + d],
                                "pixel_shuffle mismatch at tok={tok} d={d} s={s}"
                            );
                        }
                    }
                }
            }
        }

        // 5. rmsnorm_weightless_bf16 (in-place!)
        let (nr, nd) = (5usize, 320usize);
        let x_rn: Vec<u16> = (0..(nr * nd)).map(|_| f32_to_bf16(lcg(&mut seed) * 3.0)).collect();
        let d_rn = ctx.alloc_device(x_rn.len() * 2).unwrap();
        unsafe {
            stream.htod_async(d_rn.ptr(), x_rn.as_ptr() as *const u8, x_rn.len() * 2).unwrap();
        }
        mg.rmsnorm_weightless_bf16(&stream, d_rn.ptr(), d_rn.ptr(), nr, nd, 1e-5).unwrap();
        let mut got_rn = vec![0u16; x_rn.len()];
        unsafe {
            stream.dtoh_async(got_rn.as_mut_ptr() as *mut u8, d_rn.ptr(), got_rn.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let mut max_rn_err = 0.0f32;
        for r in 0..nr {
            let ms_v: f32 = (0..nd).map(|c| bf16_to_f32(x_rn[r * nd + c]).powi(2)).sum::<f32>() / nd as f32;
            let inv = (ms_v + 1e-5).sqrt().recip();
            for c in 0..nd {
                let expect = bf16_to_f32(f32_to_bf16(bf16_to_f32(x_rn[r * nd + c]) * inv));
                max_rn_err = max_rn_err.max((bf16_to_f32(got_rn[r * nd + c]) - expect).abs());
            }
        }
        assert!(max_rn_err <= 2e-2, "rmsnorm_weightless max_err={max_rn_err}");
    }
}
