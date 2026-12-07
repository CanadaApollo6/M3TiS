//! Clean-room Apache-2.0 CUDA kernel wrappers for Inkling-2-Mini DSpark + Markov RNN MTP drafter
//! (`mtp.safetensors`) and exact speculative SConv history rollback.

use std::ffi::c_void;
use std::sync::Arc;

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};

static INKLING2_DSPARK_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/inkling2_dspark.cubin"));

pub struct Inkling2DSparkKernels {
    _module: CudaModule,
    mix_rmsnorm: CudaFunction,
    qk_norm_rope: CudaFunction,
    ctx_k_norm_rope_store: CudaFunction,
    block_kv_store: CudaFunction,
    block_attn: CudaFunction,
    block_attn_splitk_part: CudaFunction,
    block_attn_splitk_reduce: CudaFunction,
    add_rmsnorm_bf16: CudaFunction,
    silu_mul_bf16: CudaFunction,
    markov_gate: CudaFunction,
    add_softcap_argmax_stage1: CudaFunction,
    argmax_stage2: CudaFunction,
    sconv_save_history: CudaFunction,
    sconv_commit_history: CudaFunction,
    concat_markov_ctx: CudaFunction,
    add_bias_f32: CudaFunction,
    store_tap: CudaFunction,
    markov_step_in: CudaFunction,
}

impl Inkling2DSparkKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(INKLING2_DSPARK_CUBIN)?;
        let mix_rmsnorm = module.function("m3tis_dspark_mix_rmsnorm")?;
        let qk_norm_rope = module.function("m3tis_dspark_qk_norm_rope")?;
        let ctx_k_norm_rope_store = module.function("m3tis_dspark_ctx_k_norm_rope_store")?;
        let block_kv_store = module.function("m3tis_dspark_block_kv_store")?;
        let block_attn = module.function("m3tis_dspark_block_attn")?;
        let block_attn_splitk_part = module.function("m3tis_dspark_block_attn_splitk_part")?;
        let block_attn_splitk_reduce = module.function("m3tis_dspark_block_attn_splitk_reduce")?;
        let add_rmsnorm_bf16 = module.function("m3tis_dspark_add_rmsnorm_bf16")?;
        let silu_mul_bf16 = module.function("m3tis_dspark_silu_mul_bf16")?;
        let markov_gate = module.function("m3tis_dspark_markov_gate")?;
        let add_softcap_argmax_stage1 =
            module.function("m3tis_dspark_add_softcap_argmax_stage1")?;
        let argmax_stage2 = module.function("m3tis_dspark_argmax_stage2")?;
        let sconv_save_history = module.function("m3tis_sconv_save_history")?;
        let sconv_commit_history = module.function("m3tis_sconv_commit_history")?;
        let concat_markov_ctx = module.function("m3tis_dspark_concat_markov_ctx")?;
        let add_bias_f32 = module.function("m3tis_dspark_add_bias_f32")?;
        let store_tap = module.function("m3tis_dspark_store_tap")?;
        let markov_step_in = module.function("m3tis_dspark_markov_step_in")?;
        Ok(Self {
            _module: module,
            mix_rmsnorm,
            qk_norm_rope,
            ctx_k_norm_rope_store,
            block_kv_store,
            block_attn,
            block_attn_splitk_part,
            block_attn_splitk_reduce,
            add_rmsnorm_bf16,
            silu_mul_bf16,
            markov_gate,
            add_softcap_argmax_stage1,
            argmax_stage2,
            sconv_save_history,
            sconv_commit_history,
            concat_markov_ctx,
            add_bias_f32,
            store_tap,
            markov_step_in,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mix_rmsnorm(
        &self,
        stream: &Stream,
        mut targets: CuDevicePtr,
        mut alpha: CuDevicePtr,
        mut norm_w: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        n_taps: usize,
        d: usize,
        mut eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if d > 256 * 24 || n_taps > 16 {
            return Err(crate::CudaError {
                op: "m3tis_dspark_mix_rmsnorm",
                code: 1,
                msg: format!("D={d}, n_taps={n_taps} (maximum D=6144, n_taps=16)"),
            });
        }
        let mut r_i = rows as i32;
        let mut nt_i = n_taps as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 8] = [
            &mut targets as *mut _ as *mut c_void,
            &mut alpha as *mut _ as *mut c_void,
            &mut norm_w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nt_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mix_rmsnorm
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        stream: &Stream,
        mut qkv: CuDevicePtr,
        mut q_norm_w: CuDevicePtr,
        mut k_norm_w: CuDevicePtr,
        rows: usize,
        row_stride: usize,
        nh_q: usize,
        nh_k: usize,
        pos0: usize,
        mut rope_theta: f32,
        mut eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut rs_i = row_stride as i32;
        let mut nq_i = nh_q as i32;
        let mut nk_i = nh_k as i32;
        let mut p0_i = pos0 as i32;
        let mut args: [*mut c_void; 10] = [
            &mut qkv as *mut _ as *mut c_void,
            &mut q_norm_w as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut rs_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nk_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qk_norm_rope.launch(
                (rows as u32, (nh_q + nh_k) as u32, 1),
                (64, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ctx_k_norm_rope_store(
        &self,
        stream: &Stream,
        mut kv_ctx: CuDevicePtr,
        mut k_norm_w: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        rows: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        mut rope_theta: f32,
        mut eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut nkv_i = nh_kv as i32;
        let mut p0_i = pos0 as i32;
        let mut cap_i = kv_cap as i32;
        let mut args: [*mut c_void; 10] = [
            &mut kv_ctx as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ctx_k_norm_rope_store.launch(
                (rows as u32, nh_kv as u32, 1),
                (64, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn block_kv_store(
        &self,
        stream: &Stream,
        mut qkv: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        block_size: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
    ) -> Result<()> {
        let mut bs_i = block_size as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut p0_i = pos0 as i32;
        let mut cap_i = kv_cap as i32;
        let mut args: [*mut c_void; 8] = [
            &mut qkv as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut bs_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.block_kv_store.launch(
                (block_size as u32, nh_kv as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn block_attn(
        &self,
        stream: &Stream,
        mut qkv: CuDevicePtr,
        qkv_stride: usize,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut out: CuDevicePtr,
        block_size: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window: usize,
        mut scale: f32,
    ) -> Result<()> {
        let mut qs_i = qkv_stride as i32;
        let mut bs_i = block_size as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut p0_i = pos0 as i32;
        let mut cap_i = kv_cap as i32;
        let mut win_i = window as i32;
        let mut args: [*mut c_void; 12] = [
            &mut qkv as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut bs_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut win_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
        ];
        unsafe {
            self.block_attn
                .launch((nh_q as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn block_attn_splitk(
        &self,
        stream: &Stream,
        qkv: CuDevicePtr,
        qkv_stride: usize,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        part_m: CuDevicePtr,
        part_l: CuDevicePtr,
        part_o: CuDevicePtr,
        out: CuDevicePtr,
        block_size: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window: usize,
        n_splits: usize,
        scale: f32,
    ) -> Result<()> {
        self.block_attn_splitk_part(
            stream, qkv, qkv_stride, k_cache, v_cache, part_m, part_l, part_o,
            block_size, nh_q, nh_kv, pos0, kv_cap, window, n_splits, scale,
            0, 0, n_splits,
        )?;
        self.block_attn_splitk_reduce(stream, part_m, part_l, part_o, out, block_size, nh_q, n_splits)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn block_attn_splitk_part(
        &self,
        stream: &Stream,
        mut qkv: CuDevicePtr,
        qkv_stride: usize,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        block_size: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        kv_cap: usize,
        window: usize,
        n_splits: usize,
        mut scale: f32,
        kv_start_override: usize,
        split_offset: usize,
        total_splits: usize,
    ) -> Result<()> {
        if n_splits == 0 {
            return Ok(());
        }
        let mut qs_i = qkv_stride as i32;
        let mut bs_i = block_size as i32;
        let mut nq_i = nh_q as i32;
        let mut nkv_i = nh_kv as i32;
        let mut p0_i = pos0 as i32;
        let mut cap_i = kv_cap as i32;
        let mut win_i = window as i32;
        let mut ns_i = n_splits as i32;
        let mut kso_i = kv_start_override as i32;
        let mut so_i = split_offset as i32;
        let mut ts_i = total_splits as i32;
        let mut args1: [*mut c_void; 18] = [
            &mut qkv as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut bs_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut win_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut kso_i as *mut _ as *mut c_void,
            &mut so_i as *mut _ as *mut c_void,
            &mut ts_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.block_attn_splitk_part.launch(
                (n_splits as u32, nh_q as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args1,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn block_attn_splitk_reduce(
        &self,
        stream: &Stream,
        mut part_m: CuDevicePtr,
        mut part_l: CuDevicePtr,
        mut part_o: CuDevicePtr,
        mut out: CuDevicePtr,
        block_size: usize,
        nh_q: usize,
        total_splits: usize,
    ) -> Result<()> {
        let mut bs_i = block_size as i32;
        let mut nq_i = nh_q as i32;
        let mut ns_i = total_splits as i32;
        let mut args2: [*mut c_void; 7] = [
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut part_o as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut bs_i as *mut _ as *mut c_void,
            &mut nq_i as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.block_attn_splitk_reduce.launch(
                (block_size as u32, nh_q as u32, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args2,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut residual: CuDevicePtr,
        mut norm_w: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        d: usize,
        mut eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if d > 256 * 24 {
            return Err(crate::CudaError {
                op: "m3tis_dspark_add_rmsnorm_bf16",
                code: 1,
                msg: format!("D={d} exceeds 6144"),
            });
        }
        let mut r_i = rows as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut residual as *mut _ as *mut c_void,
            &mut norm_w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.add_rmsnorm_bf16
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn silu_mul_bf16(
        &self,
        stream: &Stream,
        mut gate_up: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut i_i = inter as i32;
        let mut args: [*mut c_void; 4] = [
            &mut gate_up as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut i_i as *mut _ as *mut c_void,
        ];
        let gx = ((rows * inter + 255) / 256) as u32;
        unsafe {
            self.silu_mul_bf16
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn markov_gate(
        &self,
        stream: &Stream,
        mut step_raw: CuDevicePtr,
        mut ctx_row: CuDevicePtr,
        mut state_in: CuDevicePtr,
        mut state_out: CuDevicePtr,
        mut latent: CuDevicePtr,
        rank: usize,
    ) -> Result<()> {
        let mut rk_i = rank as i32;
        let mut args: [*mut c_void; 6] = [
            &mut step_raw as *mut _ as *mut c_void,
            &mut ctx_row as *mut _ as *mut c_void,
            &mut state_in as *mut _ as *mut c_void,
            &mut state_out as *mut _ as *mut c_void,
            &mut latent as *mut _ as *mut c_void,
            &mut rk_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.markov_gate
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_softcap_argmax(
        &self,
        stream: &Stream,
        mut base_logits: CuDevicePtr,
        mut step_bias: CuDevicePtr,
        mut fold_bias: CuDevicePtr,
        mut out_logits_f32: CuDevicePtr,
        mut block_vals: CuDevicePtr,
        mut block_ids: CuDevicePtr,
        mut out_id: CuDevicePtr,
        vocab: usize,
        mut softcap: f32,
    ) -> Result<()> {
        let num_blocks = ((vocab + 255) / 256).min(256);
        let mut v_i = vocab as i32;
        let mut args1: [*mut c_void; 8] = [
            &mut base_logits as *mut _ as *mut c_void,
            &mut step_bias as *mut _ as *mut c_void,
            &mut fold_bias as *mut _ as *mut c_void,
            &mut out_logits_f32 as *mut _ as *mut c_void,
            &mut block_vals as *mut _ as *mut c_void,
            &mut block_ids as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
            &mut softcap as *mut _ as *mut c_void,
        ];
        unsafe {
            self.add_softcap_argmax_stage1.launch(
                (num_blocks as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args1,
            )?;
        }
        let mut nb_i = num_blocks as i32;
        let mut args2: [*mut c_void; 4] = [
            &mut block_vals as *mut _ as *mut c_void,
            &mut block_ids as *mut _ as *mut c_void,
            &mut out_id as *mut _ as *mut c_void,
            &mut nb_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_stage2
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args2)
        }
    }

    pub fn sconv_save_history(
        &self,
        stream: &Stream,
        mut conv_state: CuDevicePtr,
        mut x: CuDevicePtr,
        mut hist: CuDevicePtr,
        t: usize,
        c: usize,
    ) -> Result<()> {
        let mut t_i = t as i32;
        let mut c_i = c as i32;
        let mut args: [*mut c_void; 5] = [
            &mut conv_state as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut hist as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        let gx = (((3 + t) * c + 255) / 256) as u32;
        unsafe {
            self.sconv_save_history
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn sconv_commit_history(
        &self,
        stream: &Stream,
        hist: CuDevicePtr,
        conv_state: CuDevicePtr,
        n_acc: usize,
        c: usize,
    ) -> Result<()> {
        self.sconv_commit_history_ctrl(stream, hist, conv_state, n_acc, c, 0)
    }

    pub fn sconv_commit_history_ctrl(
        &self,
        stream: &Stream,
        mut hist: CuDevicePtr,
        mut conv_state: CuDevicePtr,
        n_acc: usize,
        c: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        let mut na_i = n_acc as i32;
        let mut c_i = c as i32;
        let mut args: [*mut c_void; 5] = [
            &mut hist as *mut _ as *mut c_void,
            &mut conv_state as *mut _ as *mut c_void,
            &mut na_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        let gx = ((3 * c + 255) / 256) as u32;
        unsafe {
            self.sconv_commit_history
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn concat_markov_ctx(
        &self,
        stream: &Stream,
        mut hidden: CuDevicePtr,
        mut f_rnn: CuDevicePtr,
        mut out: CuDevicePtr,
        n_spec: usize,
        d: usize,
    ) -> Result<()> {
        let mut ns_i = n_spec as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 5] = [
            &mut hidden as *mut _ as *mut c_void,
            &mut f_rnn as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut ns_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        let gx = ((n_spec * 2 * d + 255) / 256) as u32;
        unsafe {
            self.concat_markov_ctx
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn add_bias_f32(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut bias: CuDevicePtr,
        rows: usize,
        c: usize,
    ) -> Result<()> {
        let mut r_i = rows as i32;
        let mut c_i = c as i32;
        let mut args: [*mut c_void; 4] = [
            &mut x as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        let gx = ((rows * c + 255) / 256) as u32;
        unsafe {
            self.add_bias_f32
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn store_tap(
        &self,
        stream: &Stream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        rows: usize,
        n_taps: usize,
        tap_idx: usize,
        d: usize,
    ) -> Result<()> {
        let mut r_i = rows as i32;
        let mut nt_i = n_taps as i32;
        let mut ti_i = tap_idx as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 6] = [
            &mut src as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut nt_i as *mut _ as *mut c_void,
            &mut ti_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        let gx = ((rows * d + 255) / 256) as u32;
        unsafe {
            self.store_tap
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn markov_step_in(
        &self,
        stream: &Stream,
        mut st_in: CuDevicePtr,
        mut prev_tok_ptr: CuDevicePtr,
        mut markov_w1: CuDevicePtr,
        mut step_in: CuDevicePtr,
        rank: usize,
        w1_vocab: usize,
    ) -> Result<()> {
        let mut r_i = rank as i32;
        let mut v_i = w1_vocab as i32;
        let mut args: [*mut c_void; 6] = [
            &mut st_in as *mut _ as *mut c_void,
            &mut prev_tok_ptr as *mut _ as *mut c_void,
            &mut markov_w1 as *mut _ as *mut c_void,
            &mut step_in as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
        ];
        let gx = ((rank + 255) / 256) as u32;
        unsafe {
            self.markov_step_in
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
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

    fn round_bf16_f32(x: f32) -> f32 {
        bf16_to_f32(f32_to_bf16(x))
    }

    fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*seed >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0) - 1.0;
        u
    }

    #[test]
    fn gpu_inkling2_dspark_fp64_parity() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let k = Inkling2DSparkKernels::load(&ctx).unwrap();
        let mut rng = 0x5EED_D5DA_7001u64;

        // 1. mix_rmsnorm parity vs FP64
        let (rows, n_taps, d, eps) = (6usize, 4usize, 512usize, 1e-6f32);
        let targets: Vec<u16> = (0..rows * n_taps * d).map(|_| f32_to_bf16(lcg(&mut rng))).collect();
        let alpha = [0.15f32, 0.25, 0.35, 0.25];
        let nw: Vec<u16> = (0..d).map(|_| f32_to_bf16(0.8 + 0.4 * lcg(&mut rng))).collect();
        let d_t = ctx.alloc_device(targets.len() * 2).unwrap();
        let d_a = ctx.alloc_device(alpha.len() * 4).unwrap();
        let d_nw = ctx.alloc_device(nw.len() * 2).unwrap();
        let d_out = ctx.alloc_device(rows * d * 2).unwrap();
        unsafe {
            stream.htod_async(d_t.ptr(), targets.as_ptr() as *const u8, targets.len() * 2).unwrap();
            stream.htod_async(d_a.ptr(), alpha.as_ptr() as *const u8, alpha.len() * 4).unwrap();
            stream.htod_async(d_nw.ptr(), nw.as_ptr() as *const u8, nw.len() * 2).unwrap();
        }
        k.mix_rmsnorm(&stream, d_t.ptr(), d_a.ptr(), d_nw.ptr(), d_out.ptr(), rows, n_taps, d, eps).unwrap();
        let mut h_out = vec![0u16; rows * d];
        unsafe { stream.dtoh_async(h_out.as_mut_ptr() as *mut u8, d_out.ptr(), h_out.len() * 2).unwrap(); }
        stream.synchronize().unwrap();

        let mut ref_mix = vec![0.0f32; rows * d];
        for r in 0..rows {
            let mut m = vec![0.0f64; d];
            let mut sq = 0.0f64;
            for c in 0..d {
                let mut acc = 0.0f64;
                for t in 0..n_taps {
                    acc += (alpha[t] as f64) * (bf16_to_f32(targets[(r * n_taps + t) * d + c]) as f64);
                }
                m[c] = acc;
                sq += acc * acc;
            }
            let rstd = 1.0 / (sq / (d as f64) + eps as f64).sqrt();
            for c in 0..d {
                ref_mix[r * d + c] = (m[c] * rstd * (bf16_to_f32(nw[c]) as f64)) as f32;
            }
        }
        let gpu_mix: Vec<f32> = h_out.iter().map(|&b| bf16_to_f32(b)).collect();
        let c_mix = cos_sim(&gpu_mix, &ref_mix);
        println!("[RTX 3090 DSpark mix_rmsnorm] cos_sim={c_mix:.8}");
        assert!(c_mix > 0.99999);

        // 2. Bidirectional Block GQA (single-pass == split-K == FP64 reference, including circular SWA wrap!)
        let (block_size, nh_q, nh_kv, hd) = (8usize, 24usize, 8usize, 128usize);
        let (pos0, kv_cap, window) = (640usize, 512usize, 128usize); // tests circular wrap + SWA window!
        let qkv_stride = (nh_q + 2 * nh_kv) * hd;
        let qkv: Vec<u16> = (0..block_size * qkv_stride).map(|_| f32_to_bf16(0.5 * lcg(&mut rng))).collect();
        let k_cache: Vec<u16> = (0..kv_cap * nh_kv * hd).map(|_| f32_to_bf16(0.5 * lcg(&mut rng))).collect();
        let v_cache: Vec<u16> = (0..kv_cap * nh_kv * hd).map(|_| f32_to_bf16(0.5 * lcg(&mut rng))).collect();
        let d_qkv = ctx.alloc_device(qkv.len() * 2).unwrap();
        let d_kc = ctx.alloc_device(k_cache.len() * 2).unwrap();
        let d_vc = ctx.alloc_device(v_cache.len() * 2).unwrap();
        let d_ao1 = ctx.alloc_device(block_size * nh_q * hd * 2).unwrap();
        let d_ao2 = ctx.alloc_device(block_size * nh_q * hd * 2).unwrap();
        let n_splits = 4usize;
        let d_pm = ctx.alloc_device(block_size * nh_q * n_splits * 4).unwrap();
        let d_pl = ctx.alloc_device(block_size * nh_q * n_splits * 4).unwrap();
        let d_po = ctx.alloc_device(block_size * nh_q * n_splits * hd * 4).unwrap();
        unsafe {
            stream.htod_async(d_qkv.ptr(), qkv.as_ptr() as *const u8, qkv.len() * 2).unwrap();
            stream.htod_async(d_kc.ptr(), k_cache.as_ptr() as *const u8, k_cache.len() * 2).unwrap();
            stream.htod_async(d_vc.ptr(), v_cache.as_ptr() as *const u8, v_cache.len() * 2).unwrap();
        }
        let scale = (hd as f32).powf(-0.5);
        k.block_attn(&stream, d_qkv.ptr(), qkv_stride, d_kc.ptr(), d_vc.ptr(), d_ao1.ptr(), block_size, nh_q, nh_kv, pos0, kv_cap, window, scale).unwrap();
        k.block_attn_splitk(&stream, d_qkv.ptr(), qkv_stride, d_kc.ptr(), d_vc.ptr(), d_pm.ptr(), d_pl.ptr(), d_po.ptr(), d_ao2.ptr(), block_size, nh_q, nh_kv, pos0, kv_cap, window, n_splits, scale).unwrap();
        let mut h_ao1 = vec![0u16; block_size * nh_q * hd];
        let mut h_ao2 = vec![0u16; block_size * nh_q * hd];
        unsafe {
            stream.dtoh_async(h_ao1.as_mut_ptr() as *mut u8, d_ao1.ptr(), h_ao1.len() * 2).unwrap();
            stream.dtoh_async(h_ao2.as_mut_ptr() as *mut u8, d_ao2.ptr(), h_ao2.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();

        let kv_end = pos0 + block_size;
        let kv_start = kv_end - window;
        let mut ref_ao = vec![0.0f32; block_size * nh_q * hd];
        for t in 0..block_size {
            for h in 0..nh_q {
                let h_kv = h / (nh_q / nh_kv);
                let mut scores = Vec::with_capacity(window);
                let mut max_s = f64::NEG_INFINITY;
                for kp in kv_start..kv_end {
                    let slot = kp % kv_cap;
                    let mut dot = 0.0f64;
                    for c in 0..hd {
                        let qv = bf16_to_f32(qkv[t * qkv_stride + h * hd + c]) as f64;
                        let kv = bf16_to_f32(k_cache[(slot * nh_kv + h_kv) * hd + c]) as f64;
                        dot += qv * kv;
                    }
                    let s = dot * (scale as f64);
                    if s > max_s { max_s = s; }
                    scores.push(s);
                }
                let mut l = 0.0f64;
                let mut acc = vec![0.0f64; hd];
                for (j, &s) in scores.iter().enumerate() {
                    let p = (s - max_s).exp();
                    l += p;
                    let slot = (kv_start + j) % kv_cap;
                    for c in 0..hd {
                        let vv = bf16_to_f32(v_cache[(slot * nh_kv + h_kv) * hd + c]) as f64;
                        acc[c] += p * vv;
                    }
                }
                for c in 0..hd {
                    ref_ao[(t * nh_q + h) * hd + c] = (acc[c] / l) as f32;
                }
            }
        }
        let g1: Vec<f32> = h_ao1.iter().map(|&b| bf16_to_f32(b)).collect();
        let g2: Vec<f32> = h_ao2.iter().map(|&b| bf16_to_f32(b)).collect();
        let c1 = cos_sim(&g1, &ref_ao);
        let c2 = cos_sim(&g2, &ref_ao);
        println!("[RTX 3090 DSpark BlockAttn] fused_cos={c1:.8} splitk_cos={c2:.8}");
        assert!(c1 > 0.99999 && c2 > 0.99999);

        // 3. Markov Gate + Add Softcap Argmax parity
        let rank = 256usize;
        let step_raw: Vec<f32> = (0..3 * rank).map(|_| lcg(&mut rng) * 2.0).collect();
        let ctx_row: Vec<f32> = (0..3 * rank).map(|_| lcg(&mut rng) * 2.0).collect();
        let st_in: Vec<u16> = (0..rank).map(|_| f32_to_bf16(lcg(&mut rng))).collect();
        let d_sr = ctx.alloc_device(step_raw.len() * 4).unwrap();
        let d_cr = ctx.alloc_device(ctx_row.len() * 4).unwrap();
        let d_si = ctx.alloc_device(rank * 2).unwrap();
        let d_so = ctx.alloc_device(rank * 2).unwrap();
        let d_la = ctx.alloc_device(rank * 2).unwrap();
        unsafe {
            stream.htod_async(d_sr.ptr(), step_raw.as_ptr() as *const u8, step_raw.len() * 4).unwrap();
            stream.htod_async(d_cr.ptr(), ctx_row.as_ptr() as *const u8, ctx_row.len() * 4).unwrap();
            stream.htod_async(d_si.ptr(), st_in.as_ptr() as *const u8, rank * 2).unwrap();
        }
        k.markov_gate(&stream, d_sr.ptr(), d_cr.ptr(), d_si.ptr(), d_so.ptr(), d_la.ptr(), rank).unwrap();
        let mut h_so = vec![0u16; rank];
        let mut h_la = vec![0u16; rank];
        unsafe {
            stream.dtoh_async(h_so.as_mut_ptr() as *mut u8, d_so.ptr(), rank * 2).unwrap();
            stream.dtoh_async(h_la.as_mut_ptr() as *mut u8, d_la.ptr(), rank * 2).unwrap();
        }
        stream.synchronize().unwrap();
        for c in 0..rank {
            let g_in = round_bf16_f32(step_raw[c] + ctx_row[c]);
            let c_in = round_bf16_f32(step_raw[rank + c] + ctx_row[rank + c]);
            let o_in = round_bf16_f32(step_raw[2 * rank + c] + ctx_row[2 * rank + c]);
            let st = bf16_to_f32(st_in[c]);
            let g = round_bf16_f32(1.0 / (1.0 + (-g_in).exp()));
            let cand = round_bf16_f32(c_in.tanh());
            let ref_s = round_bf16_f32(round_bf16_f32(g * st) + round_bf16_f32(round_bf16_f32(1.0 - g) * cand));
            let ref_l = round_bf16_f32(o_in.tanh());
            assert!((bf16_to_f32(h_so[c]) - ref_s).abs() <= 1e-2, "state mismatch at {c}");
            assert!((bf16_to_f32(h_la[c]) - ref_l).abs() <= 1e-2, "latent mismatch at {c}");
        }

        // Argmax test across 200_058 vocab
        let vocab = 200_058usize;
        let mut base_l: Vec<u16> = (0..vocab).map(|_| f32_to_bf16(lcg(&mut rng) * 5.0)).collect();
        let step_b: Vec<u16> = (0..vocab).map(|_| f32_to_bf16(lcg(&mut rng) * 2.0)).collect();
        let fold_b: Vec<u16> = (0..vocab).map(|_| f32_to_bf16(lcg(&mut rng) * 0.5)).collect();
        let target_win = 154_321usize;
        base_l[target_win] = f32_to_bf16(25.0);
        let d_bl = ctx.alloc_device(vocab * 2).unwrap();
        let d_sb = ctx.alloc_device(vocab * 2).unwrap();
        let d_fb = ctx.alloc_device(vocab * 2).unwrap();
        let d_bv = ctx.alloc_device(256 * 4).unwrap();
        let d_bi = ctx.alloc_device(256 * 4).unwrap();
        let d_oid = ctx.alloc_device(4).unwrap();
        unsafe {
            stream.htod_async(d_bl.ptr(), base_l.as_ptr() as *const u8, vocab * 2).unwrap();
            stream.htod_async(d_sb.ptr(), step_b.as_ptr() as *const u8, vocab * 2).unwrap();
            stream.htod_async(d_fb.ptr(), fold_b.as_ptr() as *const u8, vocab * 2).unwrap();
        }
        k.add_softcap_argmax(&stream, d_bl.ptr(), d_sb.ptr(), d_fb.ptr(), 0, d_bv.ptr(), d_bi.ptr(), d_oid.ptr(), vocab, 30.0).unwrap();
        let mut got_id = -1i32;
        unsafe { stream.dtoh_async(&mut got_id as *mut i32 as *mut u8, d_oid.ptr(), 4).unwrap(); }
        stream.synchronize().unwrap();
        assert_eq!(got_id as usize, target_win);

        // 4. Zero-copy mapped pinned-host `markov_step_in` gather test (0 VRAM)
        let w1_vocab = 64usize;
        let mut p_w1 = ctx.alloc_pinned(w1_vocab * rank * 2).unwrap();
        let w1_u16: Vec<u16> = (0..w1_vocab * rank).map(|i| (i as u16).wrapping_mul(17) ^ 0x3F80).collect();
        let w1_bytes = unsafe { std::slice::from_raw_parts(w1_u16.as_ptr() as *const u8, w1_u16.len() * 2) };
        p_w1.as_mut_slice().copy_from_slice(w1_bytes);
        let d_w1_mapped = p_w1.device_ptr().unwrap();
        let pick_tok = 41i32;
        stream.memset_d32_async(d_oid.ptr(), pick_tok as u32, 1).unwrap();
        let d_step_in = ctx.alloc_device(2 * rank * 2).unwrap();
        k.markov_step_in(&stream, d_si.ptr(), d_oid.ptr(), d_w1_mapped, d_step_in.ptr(), rank, w1_vocab).unwrap();
        let mut h_step_in = vec![0u16; 2 * rank];
        unsafe { stream.dtoh_async(h_step_in.as_mut_ptr() as *mut u8, d_step_in.ptr(), 2 * rank * 2).unwrap(); }
        stream.synchronize().unwrap();
        assert_eq!(&h_step_in[..rank], &st_in[..]);
        assert_eq!(&h_step_in[rank..], &w1_u16[pick_tok as usize * rank..(pick_tok as usize + 1) * rank]);
        println!("[RTX 3090 DSpark MarkovGate + SoftcapArgmax + MappedStepIn] EXACT match (winner={got_id})");
    }

    #[test]
    fn gpu_inkling2_small_draft_taps_and_residual_fp64() {
        use crate::tests::{read, upload};
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let k = Inkling2DSparkKernels::load(&ctx).unwrap();
        let (rows, n_taps, d) = (4, 8, 4608);
        assert!(k.mix_rmsnorm(&stream, 0, 0, 0, 0, rows, n_taps, 6145, 0.0).is_err());
        assert!(k.mix_rmsnorm(&stream, 0, 0, 0, 0, rows, 17, d, 0.0).is_err());
        assert!(k.add_rmsnorm_bf16(&stream, 0, 0, 0, 0, rows, 6145, 0.0).is_err());
        let alpha: Vec<_> = (1..=n_taps).map(|t| t as f32 / 36.0).collect();
        let taps: Vec<_> =
            (0..rows * n_taps * d).map(|i| f32_to_bf16(((i * 37 % 251) as f32 - 125.0) / 63.0)).collect();
        let norm: Vec<_> = (0..d).map(|i| f32_to_bf16(0.5 + (i % 17) as f32 / 16.0)).collect();
        let residual: Vec<_> =
            (0..rows * d).map(|i| f32_to_bf16(((i * 23 % 79) as f32 - 39.0) / 42.0)).collect();
        let a = upload(&ctx, &stream, &alpha);
        let t = upload(&ctx, &stream, &taps);
        let w = upload(&ctx, &stream, &norm);
        let res = upload(&ctx, &stream, &residual);
        let mix = ctx.alloc_device(rows * d * 2).unwrap();
        let out = ctx.alloc_device(rows * d * 2).unwrap();
        k.mix_rmsnorm(&stream, t.ptr(), a.ptr(), w.ptr(), mix.ptr(), rows, n_taps, d, 1e-6).unwrap();
        k.add_rmsnorm_bf16(&stream, mix.ptr(), res.ptr(), w.ptr(), out.ptr(), rows, d, 1e-6).unwrap();
        let mixed = read::<u16>(&stream, &mix);
        let added = read::<u16>(&stream, &res);
        let normalized = read::<u16>(&stream, &out);
        for r in 0..rows {
            let mut reference = vec![0.0; d];
            for c in 0..d {
                reference[c] = (0..n_taps)
                    .map(|t| f64::from(alpha[t]) * f64::from(bf16_to_f32(taps[(r * n_taps + t) * d + c])))
                    .sum();
            }
            let check_norm = |values: &[f64], actual: &[u16]| {
                let rms = (values.iter().map(|v| v * v).sum::<f64>() / d as f64 + 1e-6).sqrt();
                for c in 0..d {
                    let expected = values[c] / rms * f64::from(bf16_to_f32(norm[c]));
                    let val = f64::from(bf16_to_f32(actual[r * d + c]));
                    assert!((val - expected).abs() <= 0.004 * expected.abs() + 1e-6, "row {r} column {c}");
                }
            };
            check_norm(&reference, &mixed);
            for c in 0..d {
                let i = r * d + c;
                reference[c] = f64::from(bf16_to_f32(mixed[i])) + f64::from(bf16_to_f32(residual[i]));
                assert_eq!(added[i], f32_to_bf16(reference[c] as f32));
            }
            check_norm(&reference, &normalized);
        }
    }

    #[test]
    fn gpu_sconv_commit_history_ctrl_graph_parity() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let k = Inkling2DSparkKernels::load(&ctx).unwrap();

        let (c_dim, max_k) = (512usize, 8usize);
        // History layout produced by sconv_save_history: [prev_state(3 rows), x_in(max_k rows)] = 11 rows.
        let hist: Vec<u16> = (0..(3 + max_k) * c_dim)
            .map(|i| ((i * 53 + 19) & 0xFFFF) as u16)
            .collect();
        let d_hist = ctx.alloc_device(hist.len() * 2).unwrap();
        let d_st_g = ctx.alloc_device(3 * c_dim * 2).unwrap();
        let d_st_e = ctx.alloc_device(3 * c_dim * 2).unwrap();
        let d_ctrl = ctx.alloc_device(16).unwrap();
        unsafe {
            stream.htod_async(d_hist.ptr(), hist.as_ptr() as *const u8, hist.len() * 2).unwrap();
        }
        stream.synchronize().unwrap();

        stream.begin_capture().unwrap();
        k.sconv_commit_history_ctrl(&stream, d_hist.ptr(), d_st_g.ptr(), 0, c_dim, d_ctrl.ptr())
            .unwrap();
        let exec = stream.end_capture_instantiate().unwrap();

        let st_words = (3 * c_dim * 2) / 4;
        for n_acc in [0usize, 1, 2, 3, 5, 8] {
            let ctrl = [n_acc as i32, 0, 0, 0];
            unsafe {
                stream.htod_async(d_ctrl.ptr(), ctrl.as_ptr() as *const u8, 16).unwrap();
            }
            stream.memset_d32_async(d_st_g.ptr(), 0, st_words).unwrap();
            stream.memset_d32_async(d_st_e.ptr(), 0, st_words).unwrap();
            exec.launch(&stream).unwrap();
            k.sconv_commit_history(&stream, d_hist.ptr(), d_st_e.ptr(), n_acc, c_dim).unwrap();
            let mut h_g = vec![0u16; 3 * c_dim];
            let mut h_e = vec![0u16; 3 * c_dim];
            unsafe {
                stream.dtoh_async(h_g.as_mut_ptr() as *mut u8, d_st_g.ptr(), h_g.len() * 2).unwrap();
                stream.dtoh_async(h_e.as_mut_ptr() as *mut u8, d_st_e.ptr(), h_e.len() * 2).unwrap();
            }
            stream.synchronize().unwrap();
            let expected = &hist[n_acc * c_dim..(n_acc + 3) * c_dim];
            assert_eq!(h_e.as_slice(), expected, "sconv_commit_history mismatch vs reference for n_acc={n_acc}");
            assert_eq!(h_g.as_slice(), expected, "sconv_commit_history_ctrl mismatch vs reference for n_acc={n_acc}");
        }
    }
}
