//! Clean-room Rust host wrappers for native `sm_86` NVFP4 & MXFP8 MoE kernels (`nvfp4_moe.cu`).

use crate::{CuDevicePtr, CudaContext, CudaError, CudaFunction, CudaModule, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

#[inline]
fn check_mult32(op: &'static str, name: &str, val: usize) -> Result<()> {
    if val % 32 != 0 {
        return Err(CudaError {
            op,
            code: 1,
            msg: format!("{op} requires {name} % 32 == 0 (got {val})"),
        });
    }
    Ok(())
}

const NVFP4_MOE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nvfp4_moe.cubin"));

pub struct Nvfp4MoeKernels {
    _module: CudaModule,
    moe_router: CudaFunction,
    nvfp4_gate_up_situ: CudaFunction,
    nvfp4_down_reduce: CudaFunction,
    mxfp8_gate_up_situ: CudaFunction,
    mxfp8_down_reduce: CudaFunction,
    dequant_nvfp4_to_bf16: CudaFunction,
    dequant_mxfp8_to_bf16: CudaFunction,
    situ_interleaved_bf16: CudaFunction,
    gather_rows_bf16: CudaFunction,
    reduce_sorted_slots_bf16: CudaFunction,
    group_small_batch: CudaFunction,
    nvfp4_gate_up_situ_batched: CudaFunction,
    nvfp4_down_batched: CudaFunction,
    mxfp8_gate_up_situ_batched: CudaFunction,
    mxfp8_down_batched: CudaFunction,
    nvfp4_pf_gate_up_situ: CudaFunction,
    nvfp4_pf_down: CudaFunction,
    mxfp8_pf_gate_up_situ: CudaFunction,
    mxfp8_pf_down: CudaFunction,
    mxfp8_expert_gs: CudaFunction,
    requant_mxfp8_to_nvfp4: CudaFunction,
}

impl Nvfp4MoeKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(NVFP4_MOE_CUBIN)?;
        Ok(Self {
            moe_router: module.function("m3tis_inkling2_moe_router")?,
            nvfp4_gate_up_situ: module.function("m3tis_nvfp4_moe_gate_up_situ")?,
            nvfp4_down_reduce: module.function("m3tis_nvfp4_moe_down_reduce")?,
            mxfp8_gate_up_situ: module.function("m3tis_mxfp8_moe_gate_up_situ")?,
            mxfp8_down_reduce: module.function("m3tis_mxfp8_moe_down_reduce")?,
            dequant_nvfp4_to_bf16: module.function("m3tis_dequant_nvfp4_to_bf16")?,
            dequant_mxfp8_to_bf16: module.function("m3tis_dequant_mxfp8_to_bf16")?,
            situ_interleaved_bf16: module.function("m3tis_inkling2_situ_interleaved_bf16")?,
            gather_rows_bf16: module.function("m3tis_gather_rows_bf16")?,
            reduce_sorted_slots_bf16: module.function("m3tis_reduce_sorted_slots_bf16")?,
            group_small_batch: module.function("m3tis_moe_group_small_batch")?,
            nvfp4_gate_up_situ_batched: module.function("m3tis_nvfp4_moe_gate_up_situ_batched")?,
            nvfp4_down_batched: module.function("m3tis_nvfp4_moe_down_batched")?,
            mxfp8_gate_up_situ_batched: module.function("m3tis_mxfp8_moe_gate_up_situ_batched")?,
            mxfp8_down_batched: module.function("m3tis_mxfp8_moe_down_batched")?,
            nvfp4_pf_gate_up_situ: module.function("m3tis_nvfp4_moe_pf_gate_up_situ")?,
            nvfp4_pf_down: module.function("m3tis_nvfp4_moe_pf_down")?,
            mxfp8_pf_gate_up_situ: module.function("m3tis_mxfp8_moe_pf_gate_up_situ")?,
            mxfp8_pf_down: module.function("m3tis_mxfp8_moe_pf_down")?,
            mxfp8_expert_gs: module.function("m3tis_mxfp8_expert_gs")?,
            requant_mxfp8_to_nvfp4: module.function("m3tis_requant_mxfp8_to_nvfp4")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router(
        &self,
        stream: &Stream,
        mut logits_f32: CuDevicePtr,
        mut bias_f32: CuDevicePtr,
        mut out_ids: CuDevicePtr,
        mut out_w: CuDevicePtr,
        rows: usize,
        num_experts: usize,
        top_k: usize,
        mut route_scale: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if num_experts == 0 || num_experts > 512 || top_k == 0 || top_k > 16 || top_k > num_experts {
            return Err(crate::CudaError {
                op: "m3tis_inkling2_moe_router",
                code: -1,
                msg: format!(
                    "unsupported routing dimensions num_experts={num_experts} (max 512) top_k={top_k} (max 16)"
                ),
            });
        }
        let mut r_i = rows as i32;
        let mut e_i = num_experts as i32;
        let mut k_i = top_k as i32;
        let mut args: [*mut c_void; 8] = [
            &mut logits_f32 as *mut _ as *mut c_void,
            &mut bias_f32 as *mut _ as *mut c_void,
            &mut out_ids as *mut _ as *mut c_void,
            &mut out_w as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut e_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut route_scale as *mut _ as *mut c_void,
        ];
        unsafe {
            self.moe_router
                .launch((rows as u32, 1, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_gate_up_situ(
        &self,
        stream: &Stream,
        mut x_bf16: CuDevicePtr,
        mut expert_ids: CuDevicePtr,
        mut route_w: CuDevicePtr,
        mut w13_u8: CuDevicePtr,
        mut w13_scale: CuDevicePtr,
        mut w13_gs: CuDevicePtr,
        mut mid_bf16: CuDevicePtr,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
        mut gate_cap: f32,
        mut up_cap: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        check_mult32("nvfp4_gate_up_situ", "K", hidden)?;
        let mut r_i = rows as i32;
        let mut tk_i = top_k as i32;
        let mut i_i = inter as i32;
        let mut k_i = hidden as i32;
        let mut args: [*mut c_void; 13] = [
            &mut x_bf16 as *mut _ as *mut c_void,
            &mut expert_ids as *mut _ as *mut c_void,
            &mut route_w as *mut _ as *mut c_void,
            &mut w13_u8 as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut w13_gs as *mut _ as *mut c_void,
            &mut mid_bf16 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
        ];
        let gx = ((inter + 15) / 16) as u32;
        let gy = (rows * top_k) as u32;
        unsafe {
            self.nvfp4_gate_up_situ
                .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_down_reduce(
        &self,
        stream: &Stream,
        mut mid_bf16: CuDevicePtr,
        mut expert_ids: CuDevicePtr,
        mut w2_u8: CuDevicePtr,
        mut w2_scale: CuDevicePtr,
        mut w2_gs: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        rows: usize,
        top_k: usize,
        hidden: usize,
        inter: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        check_mult32("nvfp4_down_reduce", "I", inter)?;
        let mut r_i = rows as i32;
        let mut tk_i = top_k as i32;
        let mut d_i = hidden as i32;
        let mut i_i = inter as i32;
        let mut args: [*mut c_void; 10] = [
            &mut mid_bf16 as *mut _ as *mut c_void,
            &mut expert_ids as *mut _ as *mut c_void,
            &mut w2_u8 as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut w2_gs as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
        ];
        let gx = ((hidden + 3) / 4) as u32;
        let gy = rows as u32;
        unsafe {
            self.nvfp4_down_reduce
                .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_gate_up_situ(
        &self,
        stream: &Stream,
        mut x_bf16: CuDevicePtr,
        mut expert_ids: CuDevicePtr,
        mut route_w: CuDevicePtr,
        mut w13_fp8: CuDevicePtr,
        mut w13_scale: CuDevicePtr,
        mut mid_bf16: CuDevicePtr,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
        mut gate_cap: f32,
        mut up_cap: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        check_mult32("mxfp8_gate_up_situ", "K", hidden)?;
        let mut r_i = rows as i32;
        let mut tk_i = top_k as i32;
        let mut i_i = inter as i32;
        let mut k_i = hidden as i32;
        let mut args: [*mut c_void; 12] = [
            &mut x_bf16 as *mut _ as *mut c_void,
            &mut expert_ids as *mut _ as *mut c_void,
            &mut route_w as *mut _ as *mut c_void,
            &mut w13_fp8 as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut mid_bf16 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
        ];
        let gx = ((inter + 15) / 16) as u32;
        let gy = (rows * top_k) as u32;
        unsafe {
            self.mxfp8_gate_up_situ
                .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_down_reduce(
        &self,
        stream: &Stream,
        mut mid_bf16: CuDevicePtr,
        mut expert_ids: CuDevicePtr,
        mut w2_fp8: CuDevicePtr,
        mut w2_scale: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        rows: usize,
        top_k: usize,
        hidden: usize,
        inter: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        check_mult32("mxfp8_down_reduce", "I", inter)?;
        let mut r_i = rows as i32;
        let mut tk_i = top_k as i32;
        let mut d_i = hidden as i32;
        let mut i_i = inter as i32;
        let mut args: [*mut c_void; 9] = [
            &mut mid_bf16 as *mut _ as *mut c_void,
            &mut expert_ids as *mut _ as *mut c_void,
            &mut w2_fp8 as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
        ];
        let gx = ((hidden + 3) / 4) as u32;
        let gy = rows as u32;
        unsafe {
            self.mxfp8_down_reduce
                .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_nvfp4_to_bf16(
        &self,
        stream: &Stream,
        mut w_u8: CuDevicePtr,
        mut w_scale: CuDevicePtr,
        mut global_scale: f32,
        mut dst_bf16: CuDevicePtr,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 6] = [
            &mut w_u8 as *mut _ as *mut c_void,
            &mut w_scale as *mut _ as *mut c_void,
            &mut global_scale as *mut _ as *mut c_void,
            &mut dst_bf16 as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        let total_blks = n * (k / 16);
        let gx = ((total_blks + 255) / 256) as u32;
        unsafe {
            self.dequant_nvfp4_to_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_mxfp8_to_bf16(
        &self,
        stream: &Stream,
        mut w_fp8: CuDevicePtr,
        mut w_scale: CuDevicePtr,
        mut dst_bf16: CuDevicePtr,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 5] = [
            &mut w_fp8 as *mut _ as *mut c_void,
            &mut w_scale as *mut _ as *mut c_void,
            &mut dst_bf16 as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        let total_chunks = n * (k / 8);
        let gx = ((total_chunks + 255) / 256) as u32;
        unsafe {
            self.dequant_mxfp8_to_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn situ_interleaved_bf16(
        &self,
        stream: &Stream,
        mut gate_up: CuDevicePtr,
        mut gammas: CuDevicePtr,
        mut out: CuDevicePtr,
        m: usize,
        inter: usize,
        mut gate_cap: f32,
        mut up_cap: f32,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let mut m_i = m as i32;
        let mut i_i = inter as i32;
        let mut args: [*mut c_void; 7] = [
            &mut gate_up as *mut _ as *mut c_void,
            &mut gammas as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
        ];
        let gx = ((m * inter + 255) / 256) as u32;
        unsafe {
            self.situ_interleaved_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn gather_rows_bf16(
        &self,
        stream: &Stream,
        mut src: CuDevicePtr,
        mut src_rows: CuDevicePtr,
        mut dst: CuDevicePtr,
        m: usize,
        d: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let mut m_i = m as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 5] = [
            &mut src as *mut _ as *mut c_void,
            &mut src_rows as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        let gx = ((m * d + 255) / 256) as u32;
        unsafe {
            self.gather_rows_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn reduce_sorted_slots_bf16(
        &self,
        stream: &Stream,
        mut sorted_y: CuDevicePtr,
        mut tok_slot_pos: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        t: usize,
        top_k: usize,
        d: usize,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let mut t_i = t as i32;
        let mut tk_i = top_k as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 6] = [
            &mut sorted_y as *mut _ as *mut c_void,
            &mut tok_slot_pos as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        let gx = ((t * d + 255) / 256) as u32;
        unsafe {
            self.reduce_sorted_slots_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn group_small_batch(
        &self,
        stream: &Stream,
        mut expert_ids: CuDevicePtr,
        mut route_w: CuDevicePtr,
        mut unique_experts: CuDevicePtr,
        mut expert_offsets: CuDevicePtr,
        mut num_active_out: CuDevicePtr,
        mut slot_tok: CuDevicePtr,
        mut slot_rw: CuDevicePtr,
        mut tok_slot_pos: CuDevicePtr,
        rows: usize,
        top_k: usize,
        num_experts: usize,
    ) -> Result<()> {
        if !(1..=512).contains(&num_experts) {
            return Err(CudaError {
                op: "group_small_batch",
                code: 1,
                msg: format!("expected 1..=512 experts, got {num_experts}"),
            });
        }
        let mut r_i = rows as i32;
        let mut tk_i = top_k as i32;
        let mut e_i = num_experts as i32;
        let mut args: [*mut c_void; 11] = [
            &mut expert_ids as *mut _ as *mut c_void,
            &mut route_w as *mut _ as *mut c_void,
            &mut unique_experts as *mut _ as *mut c_void,
            &mut expert_offsets as *mut _ as *mut c_void,
            &mut num_active_out as *mut _ as *mut c_void,
            &mut slot_tok as *mut _ as *mut c_void,
            &mut slot_rw as *mut _ as *mut c_void,
            &mut tok_slot_pos as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut e_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.group_small_batch
                .launch((1, 1, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_gate_up_situ_batched(
        &self,
        stream: &Stream,
        mut x_bf16: CuDevicePtr,
        mut unique_experts: CuDevicePtr,
        mut expert_offsets: CuDevicePtr,
        mut num_active_ptr: CuDevicePtr,
        mut slot_tok: CuDevicePtr,
        mut slot_rw: CuDevicePtr,
        mut w13_u8: CuDevicePtr,
        mut w13_scale: CuDevicePtr,
        mut w13_gs: CuDevicePtr,
        mut sorted_mid: CuDevicePtr,
        max_active: usize,
        inter: usize,
        k: usize,
        mut gate_cap: f32,
        mut up_cap: f32,
    ) -> Result<()> {
        check_mult32("nvfp4_gate_up_situ_batched", "K", k)?;
        let mut i_i = inter as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 14] = [
            &mut x_bf16 as *mut _ as *mut c_void,
            &mut unique_experts as *mut _ as *mut c_void,
            &mut expert_offsets as *mut _ as *mut c_void,
            &mut num_active_ptr as *mut _ as *mut c_void,
            &mut slot_tok as *mut _ as *mut c_void,
            &mut slot_rw as *mut _ as *mut c_void,
            &mut w13_u8 as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut w13_gs as *mut _ as *mut c_void,
            &mut sorted_mid as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
        ];
        let gx = ((inter + 15) / 16) as u32;
        unsafe {
            self.nvfp4_gate_up_situ_batched.launch(
                (gx, max_active as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_down_batched(
        &self,
        stream: &Stream,
        mut sorted_mid: CuDevicePtr,
        mut unique_experts: CuDevicePtr,
        mut expert_offsets: CuDevicePtr,
        mut num_active_ptr: CuDevicePtr,
        mut w2_u8: CuDevicePtr,
        mut w2_scale: CuDevicePtr,
        mut w2_gs: CuDevicePtr,
        mut sorted_y: CuDevicePtr,
        max_active: usize,
        d: usize,
        inter: usize,
    ) -> Result<()> {
        check_mult32("nvfp4_down_batched", "I", inter)?;
        let mut d_i = d as i32;
        let mut i_i = inter as i32;
        let mut args: [*mut c_void; 10] = [
            &mut sorted_mid as *mut _ as *mut c_void,
            &mut unique_experts as *mut _ as *mut c_void,
            &mut expert_offsets as *mut _ as *mut c_void,
            &mut num_active_ptr as *mut _ as *mut c_void,
            &mut w2_u8 as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut w2_gs as *mut _ as *mut c_void,
            &mut sorted_y as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
        ];
        let gx = ((d + 15) / 16) as u32;
        unsafe {
            self.nvfp4_down_batched.launch(
                (gx, max_active as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_gate_up_situ_batched(
        &self,
        stream: &Stream,
        mut x_bf16: CuDevicePtr,
        mut unique_experts: CuDevicePtr,
        mut expert_offsets: CuDevicePtr,
        mut num_active_ptr: CuDevicePtr,
        mut slot_tok: CuDevicePtr,
        mut slot_rw: CuDevicePtr,
        mut w13_fp8: CuDevicePtr,
        mut w13_scale: CuDevicePtr,
        mut sorted_mid: CuDevicePtr,
        max_active: usize,
        inter: usize,
        k: usize,
        mut gate_cap: f32,
        mut up_cap: f32,
    ) -> Result<()> {
        check_mult32("mxfp8_gate_up_situ_batched", "K", k)?;
        let mut i_i = inter as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 13] = [
            &mut x_bf16 as *mut _ as *mut c_void,
            &mut unique_experts as *mut _ as *mut c_void,
            &mut expert_offsets as *mut _ as *mut c_void,
            &mut num_active_ptr as *mut _ as *mut c_void,
            &mut slot_tok as *mut _ as *mut c_void,
            &mut slot_rw as *mut _ as *mut c_void,
            &mut w13_fp8 as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut sorted_mid as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
        ];
        let gx = ((inter + 15) / 16) as u32;
        unsafe {
            self.mxfp8_gate_up_situ_batched.launch(
                (gx, max_active as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_down_batched(
        &self,
        stream: &Stream,
        mut sorted_mid: CuDevicePtr,
        mut unique_experts: CuDevicePtr,
        mut expert_offsets: CuDevicePtr,
        mut num_active_ptr: CuDevicePtr,
        mut w2_fp8: CuDevicePtr,
        mut w2_scale: CuDevicePtr,
        mut sorted_y: CuDevicePtr,
        max_active: usize,
        d: usize,
        inter: usize,
    ) -> Result<()> {
        check_mult32("mxfp8_down_batched", "I", inter)?;
        let mut d_i = d as i32;
        let mut i_i = inter as i32;
        let mut args: [*mut c_void; 9] = [
            &mut sorted_mid as *mut _ as *mut c_void,
            &mut unique_experts as *mut _ as *mut c_void,
            &mut expert_offsets as *mut _ as *mut c_void,
            &mut num_active_ptr as *mut _ as *mut c_void,
            &mut w2_fp8 as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut sorted_y as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
        ];
        let gx = ((d + 15) / 16) as u32;
        unsafe {
            self.mxfp8_down_batched.launch(
                (gx, max_active as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_pf_gate_up_situ(
        &self,
        stream: &Stream,
        mut x_bf16: CuDevicePtr,
        mut unique_experts: CuDevicePtr,
        mut expert_offsets: CuDevicePtr,
        mut num_active_ptr: CuDevicePtr,
        mut slot_tok: CuDevicePtr,
        mut slot_rw: CuDevicePtr,
        mut w13_u8: CuDevicePtr,
        mut w13_scale: CuDevicePtr,
        mut w13_gs: CuDevicePtr,
        mut sorted_mid: CuDevicePtr,
        max_active: usize,
        inter: usize,
        k: usize,
        mut gate_cap: f32,
        mut up_cap: f32,
    ) -> Result<()> {
        if max_active == 0 {
            return Ok(());
        }
        debug_assert_eq!(k % 64, 0, "nvfp4_pf_gate_up_situ requires K % 64 == 0");
        let mut i_i = inter as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 14] = [
            &mut x_bf16 as *mut _ as *mut c_void,
            &mut unique_experts as *mut _ as *mut c_void,
            &mut expert_offsets as *mut _ as *mut c_void,
            &mut num_active_ptr as *mut _ as *mut c_void,
            &mut slot_tok as *mut _ as *mut c_void,
            &mut slot_rw as *mut _ as *mut c_void,
            &mut w13_u8 as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut w13_gs as *mut _ as *mut c_void,
            &mut sorted_mid as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
        ];
        let gx = ((2 * inter + 127) / 128) as u32;
        unsafe {
            self.nvfp4_pf_gate_up_situ.launch(
                (gx, max_active as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_pf_down(
        &self,
        stream: &Stream,
        mut sorted_mid: CuDevicePtr,
        mut unique_experts: CuDevicePtr,
        mut expert_offsets: CuDevicePtr,
        mut num_active_ptr: CuDevicePtr,
        mut w2_u8: CuDevicePtr,
        mut w2_scale: CuDevicePtr,
        mut w2_gs: CuDevicePtr,
        mut sorted_y: CuDevicePtr,
        max_active: usize,
        d: usize,
        inter: usize,
    ) -> Result<()> {
        if max_active == 0 {
            return Ok(());
        }
        debug_assert_eq!(inter % 64, 0, "nvfp4_pf_down requires I % 64 == 0");
        debug_assert_eq!(d % 2, 0, "nvfp4_pf_down requires D % 2 == 0");
        let mut d_i = d as i32;
        let mut i_i = inter as i32;
        let mut args: [*mut c_void; 10] = [
            &mut sorted_mid as *mut _ as *mut c_void,
            &mut unique_experts as *mut _ as *mut c_void,
            &mut expert_offsets as *mut _ as *mut c_void,
            &mut num_active_ptr as *mut _ as *mut c_void,
            &mut w2_u8 as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut w2_gs as *mut _ as *mut c_void,
            &mut sorted_y as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
        ];
        let gx = ((d + 127) / 128) as u32;
        unsafe {
            self.nvfp4_pf_down.launch(
                (gx, max_active as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_pf_gate_up_situ(
        &self,
        stream: &Stream,
        mut x_bf16: CuDevicePtr,
        mut unique_experts: CuDevicePtr,
        mut expert_offsets: CuDevicePtr,
        mut num_active_ptr: CuDevicePtr,
        mut slot_tok: CuDevicePtr,
        mut slot_rw: CuDevicePtr,
        mut w13_fp8: CuDevicePtr,
        mut w13_scale: CuDevicePtr,
        mut sorted_mid: CuDevicePtr,
        max_active: usize,
        inter: usize,
        k: usize,
        mut gate_cap: f32,
        mut up_cap: f32,
    ) -> Result<()> {
        if max_active == 0 {
            return Ok(());
        }
        debug_assert_eq!(k % 64, 0, "mxfp8_pf_gate_up_situ requires K % 64 == 0");
        let mut i_i = inter as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 13] = [
            &mut x_bf16 as *mut _ as *mut c_void,
            &mut unique_experts as *mut _ as *mut c_void,
            &mut expert_offsets as *mut _ as *mut c_void,
            &mut num_active_ptr as *mut _ as *mut c_void,
            &mut slot_tok as *mut _ as *mut c_void,
            &mut slot_rw as *mut _ as *mut c_void,
            &mut w13_fp8 as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut sorted_mid as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
        ];
        let gx = ((2 * inter + 127) / 128) as u32;
        unsafe {
            self.mxfp8_pf_gate_up_situ.launch(
                (gx, max_active as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_pf_down(
        &self,
        stream: &Stream,
        mut sorted_mid: CuDevicePtr,
        mut unique_experts: CuDevicePtr,
        mut expert_offsets: CuDevicePtr,
        mut num_active_ptr: CuDevicePtr,
        mut w2_fp8: CuDevicePtr,
        mut w2_scale: CuDevicePtr,
        mut sorted_y: CuDevicePtr,
        max_active: usize,
        d: usize,
        inter: usize,
    ) -> Result<()> {
        if max_active == 0 {
            return Ok(());
        }
        debug_assert_eq!(inter % 64, 0, "mxfp8_pf_down requires I % 64 == 0");
        debug_assert_eq!(d % 2, 0, "mxfp8_pf_down requires D % 2 == 0");
        let mut d_i = d as i32;
        let mut i_i = inter as i32;
        let mut args: [*mut c_void; 9] = [
            &mut sorted_mid as *mut _ as *mut c_void,
            &mut unique_experts as *mut _ as *mut c_void,
            &mut expert_offsets as *mut _ as *mut c_void,
            &mut num_active_ptr as *mut _ as *mut c_void,
            &mut w2_fp8 as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut sorted_y as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
        ];
        let gx = ((d + 127) / 128) as u32;
        unsafe {
            self.mxfp8_pf_down.launch(
                (gx, max_active as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Requantize one MXFP8 expert matrix `[n, k]` on GPU -> native NVFP4 (`dst_u8`, `dst_scale`, `dst_gs`).
    #[allow(clippy::too_many_arguments)]
    pub fn requant_mxfp8_to_nvfp4_expert(
        &self,
        stream: &Stream,
        mut w_fp8: CuDevicePtr,
        mut w_mx_scale: CuDevicePtr,
        mut dst_u8: CuDevicePtr,
        mut dst_scale: CuDevicePtr,
        mut dst_gs: CuDevicePtr,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut args1: [*mut c_void; 5] = [
            &mut w_fp8 as *mut _ as *mut c_void,
            &mut w_mx_scale as *mut _ as *mut c_void,
            &mut dst_gs as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp8_expert_gs
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args1)?;
        }
        let mut args2: [*mut c_void; 7] = [
            &mut w_fp8 as *mut _ as *mut c_void,
            &mut w_mx_scale as *mut _ as *mut c_void,
            &mut dst_gs as *mut _ as *mut c_void,
            &mut dst_u8 as *mut _ as *mut c_void,
            &mut dst_scale as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        let total_blks = n * (k / 16);
        let gx = ((total_blks + 255) / 256) as u32;
        unsafe {
            self.requant_mxfp8_to_nvfp4
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::LinearKernels;
    use m3tis_format::exl3_ref::f32_to_bf16;

    #[test]
    fn group_small_batch_supports_384_experts() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let moe = Nvfp4MoeKernels::load(&ctx).unwrap();
        let ids = [383i32, 0, 256, 383];
        let weights = [0.25f32, 0.75, 0.5, 0.5];
        let [d_ids, d_w, d_unique, d_offsets, d_count, d_tok, d_weight, d_pos] =
            [16, 16, 384 * 4, 385 * 4, 4, 16, 16, 16]
                .map(|bytes| ctx.alloc_device(bytes).unwrap());
        unsafe {
            stream.htod_async(d_ids.ptr(), ids.as_ptr().cast(), 16).unwrap();
            stream.htod_async(d_w.ptr(), weights.as_ptr().cast(), 16).unwrap();
        }
        let group = |experts| {
            moe.group_small_batch(
                &stream, d_ids.ptr(), d_w.ptr(), d_unique.ptr(), d_offsets.ptr(), d_count.ptr(),
                d_tok.ptr(), d_weight.ptr(), d_pos.ptr(), 2, 2, experts,
            )
        };
        group(384).unwrap();

        let (mut unique, mut offsets, mut count, mut tok, mut weight, mut pos) =
            ([0i32; 3], [0i32; 4], 0i32, [0i32; 4], [0f32; 4], [0i32; 4]);
        unsafe {
            stream.dtoh_async(unique.as_mut_ptr().cast(), d_unique.ptr(), 12).unwrap();
            stream.dtoh_async(offsets.as_mut_ptr().cast(), d_offsets.ptr(), 16).unwrap();
            stream.dtoh_async((&mut count as *mut i32).cast(), d_count.ptr(), 4).unwrap();
            stream.dtoh_async(tok.as_mut_ptr().cast(), d_tok.ptr(), 16).unwrap();
            stream.dtoh_async(weight.as_mut_ptr().cast(), d_weight.ptr(), 16).unwrap();
            stream.dtoh_async(pos.as_mut_ptr().cast(), d_pos.ptr(), 16).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(count, 3);
        assert_eq!(unique, [0, 256, 383]);
        assert_eq!(offsets, [0, 1, 2, 4]);
        for (i, &expert) in ids.iter().enumerate() {
            let sorted_expert = unique.iter().position(|&e| e == expert).unwrap();
            assert!((offsets[sorted_expert]..offsets[sorted_expert + 1]).contains(&pos[i]));
            assert_eq!(tok[pos[i] as usize], (i / 2) as i32);
            assert_eq!(weight[pos[i] as usize], weights[i]);
        }
        for experts in [0, 513] {
            assert_eq!(group(experts).unwrap_err().op, "group_small_batch");
        }
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn fp4_cpu(nib: u8) -> f64 {
        const LUT: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        LUT[(nib & 0xF) as usize]
    }

    fn fp8_cpu(b: u8) -> f64 {
        let sign = if (b & 0x80) != 0 { -1.0 } else { 1.0 };
        let exp = ((b >> 3) & 0xF) as i32;
        let mant = (b & 0x7) as f64;
        if exp == 0 {
            sign * (mant / 8.0) * 2.0f64.powi(-6)
        } else {
            sign * (1.0 + mant / 8.0) * 2.0f64.powi(exp - 7)
        }
    }

    fn ue8m0_cpu(e: u8) -> f64 {
        if e == 0 {
            2.0f64.powi(-127)
        } else {
            2.0f64.powi(e as i32 - 127)
        }
    }

    fn situ_cpu(g: f64, u: f64, gc: f64, uc: f64) -> f64 {
        let sig = 1.0 / (1.0 + (-g).exp());
        (gc * (g / gc).tanh()) * sig * (uc * (u / uc).tanh())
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

    #[test]
    fn gpu_nvfp4_and_mxfp8_moe_fp64_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let moe = Nvfp4MoeKernels::load(&ctx).expect("load nvfp4_moe.cubin");
        let lin = LinearKernels::load(&ctx).expect("load linear_q4.cubin");

        let (rows, e_cnt, top_k, d, inter) = (3usize, 16usize, 4usize, 128usize, 64usize);
        let (gate_cap, up_cap, route_scale) = (4.0f32, 25.0f32, 8.0f32);

        // 1. Test router parity vs CPU FP64
        let logits: Vec<f32> = (0..rows * e_cnt)
            .map(|i| (((i * 31 + 7) % 101) as f32 - 50.0) * 0.07)
            .collect();
        let bias: Vec<f32> = (0..e_cnt)
            .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.01)
            .collect();
        let d_logits = ctx.alloc_device(logits.len() * 4).unwrap();
        let d_bias = ctx.alloc_device(bias.len() * 4).unwrap();
        let d_ids = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_rw = ctx.alloc_device(rows * top_k * 4).unwrap();
        unsafe {
            stream.htod_async(d_logits.ptr(), logits.as_ptr() as *const u8, logits.len() * 4).unwrap();
            stream.htod_async(d_bias.ptr(), bias.as_ptr() as *const u8, bias.len() * 4).unwrap();
        }
        moe.moe_router(
            &stream,
            d_logits.ptr(),
            d_bias.ptr(),
            d_ids.ptr(),
            d_rw.ptr(),
            rows,
            e_cnt,
            top_k,
            route_scale,
        )
        .unwrap();
        let mut h_ids = vec![0i32; rows * top_k];
        let mut h_rw = vec![0.0f32; rows * top_k];
        unsafe {
            stream.dtoh_async(h_ids.as_mut_ptr() as *mut u8, d_ids.ptr(), h_ids.len() * 4).unwrap();
            stream.dtoh_async(h_rw.as_mut_ptr() as *mut u8, d_rw.ptr(), h_rw.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();

        for r in 0..rows {
            let mut scored: Vec<(f64, i32, f64)> = (0..e_cnt)
                .map(|e| {
                    let s = 1.0 / (1.0 + (-(logits[r * e_cnt + e] as f64)).exp());
                    (s + bias[e] as f64, e as i32, s)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let sum_s: f64 = scored[..top_k].iter().map(|x| x.2).sum();
            for s in 0..top_k {
                assert_eq!(h_ids[r * top_k + s], scored[s].1);
                let ref_w = (scored[s].2 / (sum_s + 1e-20) * route_scale as f64) as f32;
                assert!((h_rw[r * top_k + s] - ref_w).abs() < 1e-5);
            }
        }

        // 2. Test NVFP4 gate_up_situ + down_reduce + dequant_nvfp4_to_bf16 vs CPU FP64
        let x_bf16: Vec<u16> = (0..rows * d)
            .map(|i| f32_to_bf16((((i * 43 + 11) % 199) as f32 - 99.0) * 0.015))
            .collect();
        let x_f64: Vec<f64> = x_bf16.iter().map(|&b| bf16_to_f32(b) as f64).collect();
        let w13_u8: Vec<u8> = (0..e_cnt * 2 * inter * (d / 2))
            .map(|i| ((i * 73 + 19) & 0xFF) as u8)
            .collect();
        let w13_sc: Vec<u8> = (0..e_cnt * 2 * inter * (d / 16))
            .map(|i| {
                // valid non-NaN positive E4M3FN scales (exp 4..10)
                let exp = (4 + (i % 7)) as u8;
                let mant = ((i * 5) % 8) as u8;
                (exp << 3) | mant
            })
            .collect();
        let w13_gs: Vec<f32> = (0..e_cnt).map(|e| 0.0004 + (e as f32) * 0.00005).collect();
        let w2_u8: Vec<u8> = (0..e_cnt * d * (inter / 2))
            .map(|i| ((i * 53 + 7) & 0xFF) as u8)
            .collect();
        let w2_sc: Vec<u8> = (0..e_cnt * d * (inter / 16))
            .map(|i| {
                let exp = (4 + (i % 7)) as u8;
                let mant = ((i * 3) % 8) as u8;
                (exp << 3) | mant
            })
            .collect();
        let w2_gs: Vec<f32> = (0..e_cnt).map(|e| 0.0005 + (e as f32) * 0.00004).collect();

        // CPU FP64 NVFP4 MoE reference
        let mut nv_ref = vec![0.0f32; rows * d];
        for r in 0..rows {
            for s in 0..top_k {
                let e = h_ids[r * top_k + s] as usize;
                let rw = h_rw[r * top_k + s] as f64;
                let mut mid = vec![0.0f64; inter];
                for j in 0..inter {
                    let mut dg = 0.0f64;
                    let mut du = 0.0f64;
                    let rg = e * 2 * inter + 2 * j;
                    let ru = rg + 1;
                    for c in 0..d {
                        let b_g = w13_u8[rg * (d / 2) + (c / 2)];
                        let b_u = w13_u8[ru * (d / 2) + (c / 2)];
                        let ng = if (c & 1) == 0 { b_g & 0xF } else { b_g >> 4 };
                        let nu = if (c & 1) == 0 { b_u & 0xF } else { b_u >> 4 };
                        let sg = fp8_cpu(w13_sc[rg * (d / 16) + (c / 16)]) * w13_gs[e] as f64;
                        let su = fp8_cpu(w13_sc[ru * (d / 16) + (c / 16)]) * w13_gs[e] as f64;
                        let xv = x_f64[r * d + c];
                        dg += xv * fp4_cpu(ng) * sg;
                        du += xv * fp4_cpu(nu) * su;
                    }
                    let y = (situ_cpu(dg, du, gate_cap as f64, up_cap as f64) * rw) as f32;
                    mid[j] = bf16_to_f32(f32_to_bf16(y)) as f64;
                }
                for n in 0..d {
                    let rn = e * d + n;
                    let mut acc = 0.0f64;
                    for c in 0..inter {
                        let b = w2_u8[rn * (inter / 2) + (c / 2)];
                        let nb = if (c & 1) == 0 { b & 0xF } else { b >> 4 };
                        let sc = fp8_cpu(w2_sc[rn * (inter / 16) + (c / 16)]) * w2_gs[e] as f64;
                        acc += mid[c] * fp4_cpu(nb) * sc;
                    }
                    nv_ref[r * d + n] += acc as f32;
                }
            }
        }

        let d_x = ctx.alloc_device(x_bf16.len() * 2).unwrap();
        let d_w13_u8 = ctx.alloc_device(w13_u8.len()).unwrap();
        let d_w13_sc = ctx.alloc_device(w13_sc.len()).unwrap();
        let d_w13_gs = ctx.alloc_device(w13_gs.len() * 4).unwrap();
        let d_w2_u8 = ctx.alloc_device(w2_u8.len()).unwrap();
        let d_w2_sc = ctx.alloc_device(w2_sc.len()).unwrap();
        let d_w2_gs = ctx.alloc_device(w2_gs.len() * 4).unwrap();
        let d_mid = ctx.alloc_device(rows * top_k * inter * 2).unwrap();
        let d_out = ctx.alloc_device(rows * d * 2).unwrap();
        unsafe {
            stream.htod_async(d_x.ptr(), x_bf16.as_ptr() as *const u8, x_bf16.len() * 2).unwrap();
            stream.htod_async(d_w13_u8.ptr(), w13_u8.as_ptr(), w13_u8.len()).unwrap();
            stream.htod_async(d_w13_sc.ptr(), w13_sc.as_ptr(), w13_sc.len()).unwrap();
            stream.htod_async(d_w13_gs.ptr(), w13_gs.as_ptr() as *const u8, w13_gs.len() * 4).unwrap();
            stream.htod_async(d_w2_u8.ptr(), w2_u8.as_ptr(), w2_u8.len()).unwrap();
            stream.htod_async(d_w2_sc.ptr(), w2_sc.as_ptr(), w2_sc.len()).unwrap();
            stream.htod_async(d_w2_gs.ptr(), w2_gs.as_ptr() as *const u8, w2_gs.len() * 4).unwrap();
        }
        moe.nvfp4_gate_up_situ(
            &stream, d_x.ptr(), d_ids.ptr(), d_rw.ptr(),
            d_w13_u8.ptr(), d_w13_sc.ptr(), d_w13_gs.ptr(),
            d_mid.ptr(), rows, top_k, inter, d, gate_cap, up_cap,
        ).unwrap();
        moe.nvfp4_down_reduce(
            &stream, d_mid.ptr(), d_ids.ptr(),
            d_w2_u8.ptr(), d_w2_sc.ptr(), d_w2_gs.ptr(),
            d_out.ptr(), rows, top_k, d, inter,
        ).unwrap();
        let mut h_nv = vec![0u16; rows * d];
        unsafe {
            stream.dtoh_async(h_nv.as_mut_ptr() as *mut u8, d_out.ptr(), h_nv.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let nv_gpu: Vec<f32> = h_nv.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_nv = cos_sim(&nv_gpu, &nv_ref);
        println!("[RTX 3090 NVFP4 MoE fused] cos_sim={c_nv:.8}");
        assert!(c_nv > 0.9999, "NVFP4 MoE cos too low: {c_nv}");

        // Also test dequant_nvfp4_to_bf16 + linear_bf16 parity on expert 0!
        let d_deq = ctx.alloc_device(2 * inter * d * 2).unwrap();
        moe.dequant_nvfp4_to_bf16(
            &stream, d_w13_u8.ptr(), d_w13_sc.ptr(), w13_gs[0], d_deq.ptr(), 2 * inter, d,
        ).unwrap();
        let d_gu_deq = ctx.alloc_device(rows * 2 * inter * 4).unwrap();
        lin.linear_bf16(
            &stream, d_x.ptr(), d, d_deq.ptr(), d_gu_deq.ptr(), 2 * inter, rows, 2 * inter, d, true,
        ).unwrap();
        let mut h_gu = vec![0.0f32; rows * 2 * inter];
        unsafe {
            stream.dtoh_async(h_gu.as_mut_ptr() as *mut u8, d_gu_deq.ptr(), h_gu.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let mut h_gu_ref = vec![0.0f32; rows * 2 * inter];
        for r in 0..rows {
            for n in 0..2 * inter {
                let mut acc = 0.0f64;
                for c in 0..d {
                    let b = w13_u8[n * (d / 2) + (c / 2)];
                    let nib = if (c & 1) == 0 { b & 0xF } else { b >> 4 };
                    let sc = fp8_cpu(w13_sc[n * (d / 16) + (c / 16)]) * w13_gs[0] as f64;
                    acc += x_f64[r * d + c] * fp4_cpu(nib) * sc;
                }
                h_gu_ref[r * 2 * inter + n] = acc as f32;
            }
        }
        let c_deq = cos_sim(&h_gu, &h_gu_ref);
        println!("[RTX 3090 NVFP4 dequant->bf16] cos_sim={c_deq:.8}");
        assert!(c_deq > 0.99995, "NVFP4 dequant cos too low: {c_deq}");

        // 3. Test MXFP8 gate_up_situ + down_reduce vs CPU FP64
        let m13_fp8: Vec<u8> = (0..e_cnt * 2 * inter * d)
            .map(|i| {
                let sgn = ((i & 1) as u8) << 7;
                let exp = ((i * 7 + 3) % 14) as u8; // avoids NaN 0x7f/0xff
                let mant = ((i * 3) % 8) as u8;
                sgn | (exp << 3) | mant
            })
            .collect();
        let m13_sc: Vec<u8> = (0..e_cnt * 2 * inter * (d / 32))
            .map(|i| (118 + (i % 6)) as u8)
            .collect();
        let m2_fp8: Vec<u8> = (0..e_cnt * d * inter)
            .map(|i| {
                let sgn = (((i + 1) & 1) as u8) << 7;
                let exp = ((i * 5 + 2) % 14) as u8;
                let mant = ((i * 7) % 8) as u8;
                sgn | (exp << 3) | mant
            })
            .collect();
        let m2_sc: Vec<u8> = (0..e_cnt * d * (inter / 32))
            .map(|i| (118 + (i % 6)) as u8)
            .collect();

        let mut mx_ref = vec![0.0f32; rows * d];
        for r in 0..rows {
            for s in 0..top_k {
                let e = h_ids[r * top_k + s] as usize;
                let rw = h_rw[r * top_k + s] as f64;
                let mut mid = vec![0.0f64; inter];
                for j in 0..inter {
                    let mut dg = 0.0f64;
                    let mut du = 0.0f64;
                    let rg = e * 2 * inter + 2 * j;
                    let ru = rg + 1;
                    for c in 0..d {
                        let sg = ue8m0_cpu(m13_sc[rg * (d / 32) + (c / 32)]);
                        let su = ue8m0_cpu(m13_sc[ru * (d / 32) + (c / 32)]);
                        let xv = x_f64[r * d + c];
                        dg += xv * fp8_cpu(m13_fp8[rg * d + c]) * sg;
                        du += xv * fp8_cpu(m13_fp8[ru * d + c]) * su;
                    }
                    let y = (situ_cpu(dg, du, gate_cap as f64, up_cap as f64) * rw) as f32;
                    mid[j] = bf16_to_f32(f32_to_bf16(y)) as f64;
                }
                for n in 0..d {
                    let rn = e * d + n;
                    let mut acc = 0.0f64;
                    for c in 0..inter {
                        let sc = ue8m0_cpu(m2_sc[rn * (inter / 32) + (c / 32)]);
                        acc += mid[c] * fp8_cpu(m2_fp8[rn * inter + c]) * sc;
                    }
                    mx_ref[r * d + n] += acc as f32;
                }
            }
        }

        let d_m13 = ctx.alloc_device(m13_fp8.len()).unwrap();
        let d_m13s = ctx.alloc_device(m13_sc.len()).unwrap();
        let d_m2 = ctx.alloc_device(m2_fp8.len()).unwrap();
        let d_m2s = ctx.alloc_device(m2_sc.len()).unwrap();
        unsafe {
            stream.htod_async(d_m13.ptr(), m13_fp8.as_ptr(), m13_fp8.len()).unwrap();
            stream.htod_async(d_m13s.ptr(), m13_sc.as_ptr(), m13_sc.len()).unwrap();
            stream.htod_async(d_m2.ptr(), m2_fp8.as_ptr(), m2_fp8.len()).unwrap();
            stream.htod_async(d_m2s.ptr(), m2_sc.as_ptr(), m2_sc.len()).unwrap();
        }
        moe.mxfp8_gate_up_situ(
            &stream, d_x.ptr(), d_ids.ptr(), d_rw.ptr(),
            d_m13.ptr(), d_m13s.ptr(),
            d_mid.ptr(), rows, top_k, inter, d, gate_cap, up_cap,
        ).unwrap();
        moe.mxfp8_down_reduce(
            &stream, d_mid.ptr(), d_ids.ptr(),
            d_m2.ptr(), d_m2s.ptr(),
            d_out.ptr(), rows, top_k, d, inter,
        ).unwrap();
        let mut h_mx = vec![0u16; rows * d];
        unsafe {
            stream.dtoh_async(h_mx.as_mut_ptr() as *mut u8, d_out.ptr(), h_mx.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let mx_gpu: Vec<f32> = h_mx.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_mx = cos_sim(&mx_gpu, &mx_ref);
        println!("[RTX 3090 MXFP8 MoE fused] cos_sim={c_mx:.8}");
        assert!(c_mx > 0.9999, "MXFP8 MoE cos too low: {c_mx}");

        // 4. Test Zero-Sync GPU Batched NVFP4 & MXFP8 MoE vs FP64 reference!
        let d_ue = ctx.alloc_device(e_cnt * 4).unwrap();
        let d_eo = ctx.alloc_device((e_cnt + 1) * 4).unwrap();
        let d_na = ctx.alloc_device(4).unwrap();
        let d_st = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_srw = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_tsp = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_sy = ctx.alloc_device(rows * top_k * d * 2).unwrap();
        let max_active = (rows * top_k).min(e_cnt);

        moe.group_small_batch(
            &stream, d_ids.ptr(), d_rw.ptr(),
            d_ue.ptr(), d_eo.ptr(), d_na.ptr(), d_st.ptr(), d_srw.ptr(), d_tsp.ptr(),
            rows, top_k, e_cnt,
        ).unwrap();

        moe.nvfp4_gate_up_situ_batched(
            &stream, d_x.ptr(), d_ue.ptr(), d_eo.ptr(), d_na.ptr(), d_st.ptr(), d_srw.ptr(),
            d_w13_u8.ptr(), d_w13_sc.ptr(), d_w13_gs.ptr(), d_mid.ptr(),
            max_active, inter, d, gate_cap, up_cap,
        ).unwrap();
        moe.nvfp4_down_batched(
            &stream, d_mid.ptr(), d_ue.ptr(), d_eo.ptr(), d_na.ptr(),
            d_w2_u8.ptr(), d_w2_sc.ptr(), d_w2_gs.ptr(), d_sy.ptr(),
            max_active, d, inter,
        ).unwrap();
        moe.reduce_sorted_slots_bf16(&stream, d_sy.ptr(), d_tsp.ptr(), d_out.ptr(), rows, top_k, d).unwrap();
        let mut h_nvb = vec![0u16; rows * d];
        unsafe { stream.dtoh_async(h_nvb.as_mut_ptr() as *mut u8, d_out.ptr(), h_nvb.len() * 2).unwrap(); }
        stream.synchronize().unwrap();
        let nvb_gpu: Vec<f32> = h_nvb.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_nvb = cos_sim(&nvb_gpu, &nv_ref);
        println!("[RTX 3090 NVFP4 MoE batched] cos_sim={c_nvb:.8}");
        assert!(c_nvb > 0.9999, "NVFP4 batched cos too low: {c_nvb}");
        assert_eq!(h_nvb, h_nv, "NVFP4 batched must match serial down_reduce bit-for-bit!");

        moe.mxfp8_gate_up_situ_batched(
            &stream, d_x.ptr(), d_ue.ptr(), d_eo.ptr(), d_na.ptr(), d_st.ptr(), d_srw.ptr(),
            d_m13.ptr(), d_m13s.ptr(), d_mid.ptr(),
            max_active, inter, d, gate_cap, up_cap,
        ).unwrap();
        moe.mxfp8_down_batched(
            &stream, d_mid.ptr(), d_ue.ptr(), d_eo.ptr(), d_na.ptr(),
            d_m2.ptr(), d_m2s.ptr(), d_sy.ptr(),
            max_active, d, inter,
        ).unwrap();
        moe.reduce_sorted_slots_bf16(&stream, d_sy.ptr(), d_tsp.ptr(), d_out.ptr(), rows, top_k, d).unwrap();
        let mut h_mxb = vec![0u16; rows * d];
        unsafe { stream.dtoh_async(h_mxb.as_mut_ptr() as *mut u8, d_out.ptr(), h_mxb.len() * 2).unwrap(); }
        stream.synchronize().unwrap();
        let mxb_gpu: Vec<f32> = h_mxb.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_mxb = cos_sim(&mxb_gpu, &mx_ref);
        println!("[RTX 3090 MXFP8 MoE batched] cos_sim={c_mxb:.8}");
        assert!(c_mxb > 0.9999, "MXFP8 batched cos too low: {c_mxb}");
        assert_eq!(h_mxb, h_mx, "MXFP8 batched must match serial down_reduce bit-for-bit!");
        assert!(
            moe.nvfp4_gate_up_situ(&stream, d_x.ptr(), d_ids.ptr(), d_rw.ptr(), d_w13_u8.ptr(), d_w13_sc.ptr(), d_w13_gs.ptr(), d_mid.ptr(), 1, top_k, inter, 48, gate_cap, up_cap).is_err(),
            "non-multiple-of-32 K must return Err"
        );

        // 5. Test on-GPU MXFP8 -> NVFP4 requantizer parity!
        let d_rq_u8 = ctx.alloc_device(2 * inter * (d / 2)).unwrap();
        let d_rq_sc = ctx.alloc_device(2 * inter * (d / 16)).unwrap();
        let d_rq_gs = ctx.alloc_device(4).unwrap();
        moe.requant_mxfp8_to_nvfp4_expert(
            &stream, d_m13.ptr(), d_m13s.ptr(), d_rq_u8.ptr(), d_rq_sc.ptr(), d_rq_gs.ptr(), 2 * inter, d,
        ).unwrap();
        let mut h_rq_gs = 0.0f32;
        unsafe { stream.dtoh_async(&mut h_rq_gs as *mut f32 as *mut u8, d_rq_gs.ptr(), 4).unwrap(); }
        stream.synchronize().unwrap();
        let d_deq_mx = ctx.alloc_device(2 * inter * d * 2).unwrap();
        let d_deq_nv = ctx.alloc_device(2 * inter * d * 2).unwrap();
        moe.dequant_mxfp8_to_bf16(&stream, d_m13.ptr(), d_m13s.ptr(), d_deq_mx.ptr(), 2 * inter, d).unwrap();
        moe.dequant_nvfp4_to_bf16(&stream, d_rq_u8.ptr(), d_rq_sc.ptr(), h_rq_gs, d_deq_nv.ptr(), 2 * inter, d).unwrap();
        let mut h_dmx = vec![0u16; 2 * inter * d];
        let mut h_dnv = vec![0u16; 2 * inter * d];
        unsafe {
            stream.dtoh_async(h_dmx.as_mut_ptr() as *mut u8, d_deq_mx.ptr(), h_dmx.len() * 2).unwrap();
            stream.dtoh_async(h_dnv.as_mut_ptr() as *mut u8, d_deq_nv.ptr(), h_dnv.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let f_mx: Vec<f32> = h_dmx.iter().map(|&b| bf16_to_f32(b)).collect();
        let f_nv: Vec<f32> = h_dnv.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_rq = cos_sim(&f_nv, &f_mx);
        println!("[RTX 3090 MXFP8->NVFP4 requant] gs={h_rq_gs:.6e} cos_sim={c_rq:.6}");
        assert!(c_rq > 0.99, "MXFP8->NVFP4 requant cos too low: {c_rq}");
    }

    #[test]
    fn gpu_nvfp4_and_mxfp8_tc_prefill_fp64_parity() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let moe = Nvfp4MoeKernels::load(&ctx).expect("load nvfp4_moe.cubin");

        // Exercise multi-tile M (`cnt > 16` with partial tail `nr < 16`) and partial N CTA (`D = 192`).
        let (rows, e_cnt, top_k, d, inter) = (37usize, 8usize, 4usize, 192usize, 128usize);
        let (gate_cap, up_cap, route_scale) = (4.0f32, 25.0f32, 8.0f32);

        let logits: Vec<f32> = (0..rows * e_cnt)
            .map(|i| (((i * 37 + 13) % 101) as f32 - 50.0) * 0.06)
            .collect();
        let bias: Vec<f32> = (0..e_cnt)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.01)
            .collect();
        let d_logits = ctx.alloc_device(logits.len() * 4).unwrap();
        let d_bias = ctx.alloc_device(bias.len() * 4).unwrap();
        let d_ids = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_rw = ctx.alloc_device(rows * top_k * 4).unwrap();
        unsafe {
            stream.htod_async(d_logits.ptr(), logits.as_ptr() as *const u8, logits.len() * 4).unwrap();
            stream.htod_async(d_bias.ptr(), bias.as_ptr() as *const u8, bias.len() * 4).unwrap();
        }
        moe.moe_router(
            &stream, d_logits.ptr(), d_bias.ptr(), d_ids.ptr(), d_rw.ptr(),
            rows, e_cnt, top_k, route_scale,
        ).unwrap();
        let mut h_ids = vec![0i32; rows * top_k];
        let mut h_rw = vec![0.0f32; rows * top_k];
        unsafe {
            stream.dtoh_async(h_ids.as_mut_ptr() as *mut u8, d_ids.ptr(), h_ids.len() * 4).unwrap();
            stream.dtoh_async(h_rw.as_mut_ptr() as *mut u8, d_rw.ptr(), h_rw.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();

        let x_bf16: Vec<u16> = (0..rows * d)
            .map(|i| f32_to_bf16((((i * 43 + 11) % 199) as f32 - 99.0) * 0.012))
            .collect();
        let x_f64: Vec<f64> = x_bf16.iter().map(|&b| bf16_to_f32(b) as f64).collect();

        let w13_u8: Vec<u8> = (0..e_cnt * 2 * inter * (d / 2))
            .map(|i| ((i * 73 + 19) & 0xFF) as u8)
            .collect();
        let w13_sc: Vec<u8> = (0..e_cnt * 2 * inter * (d / 16))
            .map(|i| (((4 + (i % 7)) as u8) << 3) | (((i * 5) % 8) as u8))
            .collect();
        let w13_gs: Vec<f32> = (0..e_cnt).map(|e| 0.0004 + (e as f32) * 0.00005).collect();
        let w2_u8: Vec<u8> = (0..e_cnt * d * (inter / 2))
            .map(|i| ((i * 53 + 7) & 0xFF) as u8)
            .collect();
        let w2_sc: Vec<u8> = (0..e_cnt * d * (inter / 16))
            .map(|i| (((4 + (i % 7)) as u8) << 3) | (((i * 3) % 8) as u8))
            .collect();
        let w2_gs: Vec<f32> = (0..e_cnt).map(|e| 0.0005 + (e as f32) * 0.00004).collect();

        let m13_fp8: Vec<u8> = (0..e_cnt * 2 * inter * d)
            .map(|i| (((i & 1) as u8) << 7) | ((((i * 7 + 3) % 14) as u8) << 3) | (((i * 3) % 8) as u8))
            .collect();
        let m13_sc: Vec<u8> = (0..e_cnt * 2 * inter * (d / 32))
            .map(|i| (118 + (i % 6)) as u8)
            .collect();
        let m2_fp8: Vec<u8> = (0..e_cnt * d * inter)
            .map(|i| ((((i + 1) & 1) as u8) << 7) | ((((i * 5 + 2) % 14) as u8) << 3) | (((i * 7) % 8) as u8))
            .collect();
        let m2_sc: Vec<u8> = (0..e_cnt * d * (inter / 32))
            .map(|i| (118 + (i % 6)) as u8)
            .collect();

        let mut nv_ref = vec![0.0f32; rows * d];
        let mut mx_ref = vec![0.0f32; rows * d];
        for r in 0..rows {
            for s in 0..top_k {
                let e = h_ids[r * top_k + s] as usize;
                let rw = h_rw[r * top_k + s] as f64;
                let mut nv_mid = vec![0.0f64; inter];
                let mut mx_mid = vec![0.0f64; inter];
                for j in 0..inter {
                    let rg = e * 2 * inter + 2 * j;
                    let ru = rg + 1;
                    let (mut nvg, mut nvu, mut mxg, mut mxu) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for c in 0..d {
                        let xv = x_f64[r * d + c];
                        let bg = w13_u8[rg * (d / 2) + (c / 2)];
                        let bu = w13_u8[ru * (d / 2) + (c / 2)];
                        let ng = if (c & 1) == 0 { bg & 0xF } else { bg >> 4 };
                        let nu = if (c & 1) == 0 { bu & 0xF } else { bu >> 4 };
                        let sg = fp8_cpu(w13_sc[rg * (d / 16) + (c / 16)]) * w13_gs[e] as f64;
                        let su = fp8_cpu(w13_sc[ru * (d / 16) + (c / 16)]) * w13_gs[e] as f64;
                        nvg += xv * fp4_cpu(ng) * sg;
                        nvu += xv * fp4_cpu(nu) * su;

                        let msg = ue8m0_cpu(m13_sc[rg * (d / 32) + (c / 32)]);
                        let msu = ue8m0_cpu(m13_sc[ru * (d / 32) + (c / 32)]);
                        mxg += xv * fp8_cpu(m13_fp8[rg * d + c]) * msg;
                        mxu += xv * fp8_cpu(m13_fp8[ru * d + c]) * msu;
                    }
                    let y_nv = (situ_cpu(nvg, nvu, gate_cap as f64, up_cap as f64) * rw) as f32;
                    let y_mx = (situ_cpu(mxg, mxu, gate_cap as f64, up_cap as f64) * rw) as f32;
                    nv_mid[j] = bf16_to_f32(f32_to_bf16(y_nv)) as f64;
                    mx_mid[j] = bf16_to_f32(f32_to_bf16(y_mx)) as f64;
                }
                for n in 0..d {
                    let rn = e * d + n;
                    let (mut anv, mut amx) = (0.0f64, 0.0f64);
                    for c in 0..inter {
                        let b = w2_u8[rn * (inter / 2) + (c / 2)];
                        let nb = if (c & 1) == 0 { b & 0xF } else { b >> 4 };
                        let sc = fp8_cpu(w2_sc[rn * (inter / 16) + (c / 16)]) * w2_gs[e] as f64;
                        anv += nv_mid[c] * fp4_cpu(nb) * sc;

                        let msc = ue8m0_cpu(m2_sc[rn * (inter / 32) + (c / 32)]);
                        amx += mx_mid[c] * fp8_cpu(m2_fp8[rn * inter + c]) * msc;
                    }
                    nv_ref[r * d + n] += anv as f32;
                    mx_ref[r * d + n] += amx as f32;
                }
            }
        }

        let d_x = ctx.alloc_device(x_bf16.len() * 2).unwrap();
        let d_w13_u8 = ctx.alloc_device(w13_u8.len()).unwrap();
        let d_w13_sc = ctx.alloc_device(w13_sc.len()).unwrap();
        let d_w13_gs = ctx.alloc_device(w13_gs.len() * 4).unwrap();
        let d_w2_u8 = ctx.alloc_device(w2_u8.len()).unwrap();
        let d_w2_sc = ctx.alloc_device(w2_sc.len()).unwrap();
        let d_w2_gs = ctx.alloc_device(w2_gs.len() * 4).unwrap();
        let d_m13 = ctx.alloc_device(m13_fp8.len()).unwrap();
        let d_m13s = ctx.alloc_device(m13_sc.len()).unwrap();
        let d_m2 = ctx.alloc_device(m2_fp8.len()).unwrap();
        let d_m2s = ctx.alloc_device(m2_sc.len()).unwrap();
        let d_ue = ctx.alloc_device(e_cnt * 4).unwrap();
        let d_eo = ctx.alloc_device((e_cnt + 1) * 4).unwrap();
        let d_na = ctx.alloc_device(4).unwrap();
        let d_st = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_srw = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_tsp = ctx.alloc_device(rows * top_k * 4).unwrap();
        let d_mid = ctx.alloc_device(rows * top_k * inter * 2).unwrap();
        let d_sy = ctx.alloc_device(rows * top_k * d * 2).unwrap();
        let d_out = ctx.alloc_device(rows * d * 2).unwrap();
        unsafe {
            stream.htod_async(d_x.ptr(), x_bf16.as_ptr() as *const u8, x_bf16.len() * 2).unwrap();
            stream.htod_async(d_w13_u8.ptr(), w13_u8.as_ptr(), w13_u8.len()).unwrap();
            stream.htod_async(d_w13_sc.ptr(), w13_sc.as_ptr(), w13_sc.len()).unwrap();
            stream.htod_async(d_w13_gs.ptr(), w13_gs.as_ptr() as *const u8, w13_gs.len() * 4).unwrap();
            stream.htod_async(d_w2_u8.ptr(), w2_u8.as_ptr(), w2_u8.len()).unwrap();
            stream.htod_async(d_w2_sc.ptr(), w2_sc.as_ptr(), w2_sc.len()).unwrap();
            stream.htod_async(d_w2_gs.ptr(), w2_gs.as_ptr() as *const u8, w2_gs.len() * 4).unwrap();
            stream.htod_async(d_m13.ptr(), m13_fp8.as_ptr(), m13_fp8.len()).unwrap();
            stream.htod_async(d_m13s.ptr(), m13_sc.as_ptr(), m13_sc.len()).unwrap();
            stream.htod_async(d_m2.ptr(), m2_fp8.as_ptr(), m2_fp8.len()).unwrap();
            stream.htod_async(d_m2s.ptr(), m2_sc.as_ptr(), m2_sc.len()).unwrap();
        }
        let max_active = (rows * top_k).min(e_cnt);
        moe.group_small_batch(
            &stream, d_ids.ptr(), d_rw.ptr(),
            d_ue.ptr(), d_eo.ptr(), d_na.ptr(), d_st.ptr(), d_srw.ptr(), d_tsp.ptr(),
            rows, top_k, e_cnt,
        ).unwrap();

        moe.nvfp4_pf_gate_up_situ(
            &stream, d_x.ptr(), d_ue.ptr(), d_eo.ptr(), d_na.ptr(), d_st.ptr(), d_srw.ptr(),
            d_w13_u8.ptr(), d_w13_sc.ptr(), d_w13_gs.ptr(), d_mid.ptr(),
            max_active, inter, d, gate_cap, up_cap,
        ).unwrap();
        moe.nvfp4_pf_down(
            &stream, d_mid.ptr(), d_ue.ptr(), d_eo.ptr(), d_na.ptr(),
            d_w2_u8.ptr(), d_w2_sc.ptr(), d_w2_gs.ptr(), d_sy.ptr(),
            max_active, d, inter,
        ).unwrap();
        moe.reduce_sorted_slots_bf16(&stream, d_sy.ptr(), d_tsp.ptr(), d_out.ptr(), rows, top_k, d).unwrap();
        let mut h_nv = vec![0u16; rows * d];
        unsafe { stream.dtoh_async(h_nv.as_mut_ptr() as *mut u8, d_out.ptr(), h_nv.len() * 2).unwrap(); }
        stream.synchronize().unwrap();
        let nv_gpu: Vec<f32> = h_nv.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_nv = cos_sim(&nv_gpu, &nv_ref);
        println!("[RTX 3090 NVFP4 TC MoE prefill] cos_sim={c_nv:.8}");
        assert!(c_nv > 0.9999, "NVFP4 TC prefill cos too low: {c_nv}");

        moe.mxfp8_pf_gate_up_situ(
            &stream, d_x.ptr(), d_ue.ptr(), d_eo.ptr(), d_na.ptr(), d_st.ptr(), d_srw.ptr(),
            d_m13.ptr(), d_m13s.ptr(), d_mid.ptr(),
            max_active, inter, d, gate_cap, up_cap,
        ).unwrap();
        moe.mxfp8_pf_down(
            &stream, d_mid.ptr(), d_ue.ptr(), d_eo.ptr(), d_na.ptr(),
            d_m2.ptr(), d_m2s.ptr(), d_sy.ptr(),
            max_active, d, inter,
        ).unwrap();
        moe.reduce_sorted_slots_bf16(&stream, d_sy.ptr(), d_tsp.ptr(), d_out.ptr(), rows, top_k, d).unwrap();
        let mut h_mx = vec![0u16; rows * d];
        unsafe { stream.dtoh_async(h_mx.as_mut_ptr() as *mut u8, d_out.ptr(), h_mx.len() * 2).unwrap(); }
        stream.synchronize().unwrap();
        let mx_gpu: Vec<f32> = h_mx.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_mx = cos_sim(&mx_gpu, &mx_ref);
        println!("[RTX 3090 MXFP8 TC MoE prefill] cos_sim={c_mx:.8}");
        assert!(c_mx > 0.9999, "MXFP8 TC prefill cos too low: {c_mx}");
    }
}
