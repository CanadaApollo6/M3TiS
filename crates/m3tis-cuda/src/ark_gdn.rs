//! Clean-room Rust host wrappers, GPU state/weights, and PyTorch-parity tests for
//! Block-Exit Ark-GDN + Dense RoPE CUDA kernels (`ark_gdn_ops.cu`).

use crate::linear::LinearKernels;
use crate::{CuDevicePtr, CudaContext, CudaError, CudaFunction, CudaModule, DeviceBuf, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

#[inline]
fn invalid_arg(msg: &'static str) -> CudaError {
    CudaError {
        op: "ark_gdn",
        code: 1, // CUDA_ERROR_INVALID_VALUE
        msg: msg.to_string(),
    }
}

const ARK_GDN_OPS_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ark_gdn_ops.cubin"));

pub const ARK_GDN_DECODE_SPLITS: usize = 32;

/// Routing override mode matching `BlockExitForceRouting` in `block_exit.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ArkGdnForceMode {
    Learned = 0,
    WindowOnly = 1,
    NoGdn = 2,
}

/// Whether the Ampere `sm_86` BF16 Tensor Core prefill global-merge kernel is enabled
/// (`M3TIS_ARK_TC_PREFILL`, enabled by default; set `=0` to force the scalar fallback).
pub fn ark_tc_prefill_enabled() -> bool {
    static ARK_TC_PREFILL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ARK_TC_PREFILL
        .get_or_init(|| std::env::var("M3TIS_ARK_TC_PREFILL").map_or(true, |v| v != "0"))
}

/// Whether the Ampere `sm_86` Chunkwise Tensor-Core WY GDN prefill pipeline (`BT=64`) is enabled
/// (`M3TIS_ARK_WY_PREFILL`, enabled by default; set `=0` to force the scalar register-resident GDN fallback).
pub fn ark_wy_prefill_enabled() -> bool {
    static ARK_WY_PREFILL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ARK_WY_PREFILL
        .get_or_init(|| std::env::var("M3TIS_ARK_WY_PREFILL").map_or(true, |v| v != "0"))
}

/// Geometry & routing hyperparameters shared across all adapted layers of one model.
#[derive(Debug, Clone, Copy)]
pub struct ArkGdnParams {
    pub hidden_size: usize,
    pub nh_q: usize,
    pub nh_kv: usize,
    pub head_dim: usize,
    pub sink_tokens: usize,
    pub local_window: usize,
    pub block_span: usize,
    pub kv_block_size: usize,
    pub r_q: usize,
    pub r_k: usize,
    pub r_v: usize,
    pub rope_theta: f32,
    pub rope_linear_factor: f32,
    pub rms_norm_eps: f32,
    pub attn_scale: f32,
    pub qk_norm: bool,
    pub add_one_norm: bool,
    pub router_sem_zscore: bool,
    pub router_sem_scale: f32,
    pub router_hnov_scale: f32,
    pub rotary_dim: usize,
    pub attn_output_gate: bool,
    pub mrope_h: usize,
    pub mrope_w: usize,
    /// Minimum sequence position before block-exit eviction may drop tokens to GDN state.
    /// Any exiting block with `j_evict < min_evict_pos` is kept verbatim in global KV while
    /// still updating causal router statistics. `0` disables the floor (pure learned routing).
    pub min_evict_pos: usize,
    /// V5 residual 2-layer SiLU bottleneck MLP rank for block-exit router (`0` disables MLP).
    pub router_mlp_rank: usize,
    /// V5 lag-1 Bayesian prior pseudo-observation count for block z-score (`0.0` uses V4 inclusive z-score).
    pub router_prior_count: f32,
    /// V5 causal 2-token boundary straddle carry weight (`0.0` disables cross-block carry).
    pub router_block_carry: f32,
    /// V5 Householder negative-eigenvalue GDN (`beta in (0, 2)` via `2 * sigmoid(b_proj(x))`).
    pub allow_neg_eigval: bool,
}

impl ArkGdnParams {
    #[inline]
    pub fn win_obs_window(&self) -> usize {
        self.local_window - self.block_span
    }

    #[inline]
    pub fn win_min_d(&self) -> usize {
        4usize.min(self.win_obs_window().saturating_sub(1).max(1))
    }

    #[inline]
    pub fn router_mlp_offset(&self) -> usize {
        3 * self.nh_kv + self.nh_q
    }

    #[inline]
    pub fn gates_stride(&self) -> usize {
        3 * self.nh_kv + self.nh_q + self.router_mlp_rank
    }

    #[inline]
    pub fn lora_mid_stride(&self) -> usize {
        self.r_q + self.r_k + self.r_v
    }
}

/// Device-resident Block-Exit Ark-GDN side-adapter weights for one adapted layer (~1-2% of backbone).
pub struct ArkGdnLayerWeights {
    pub lora_a_fused: DeviceBuf,                  // [r_q + r_k + r_v, H] BF16
    pub gates_fused: DeviceBuf,                   // [3*nh_kv + nh_q + r_r, H] BF16 ([a, b, router, mass, router_mlp_a])
    pub q_lora_b_t: DeviceBuf,                    // [r_q, nh_q * D] BF16
    pub k_lora_b_t: DeviceBuf,                    // [r_k, nh_kv * D] BF16
    pub v_lora_b_t: DeviceBuf,                    // [r_v, nh_kv * D] BF16
    pub q_norm_rec: Option<DeviceBuf>,            // [D] BF16
    pub k_norm_rec: Option<DeviceBuf>,            // [D] BF16
    pub a_log: DeviceBuf,                         // [nh_kv] F32
    pub dt_bias: DeviceBuf,                       // [nh_kv] F32
    pub b_proj_bias: DeviceBuf,                   // [nh_kv] F32
    pub gdn_scale: DeviceBuf,                     // [nh_q, D] F32
    pub router_proj_bias: DeviceBuf,              // [nh_kv] F32
    pub router_mlp_b: Option<DeviceBuf>,          // [nh_kv, r_r] BF16 (V5)
    pub router_blk_prior_mean: Option<DeviceBuf>, // [nh_kv] F32 (V5)
    pub router_blk_prior_std: Option<DeviceBuf>,  // [nh_kv] F32 (V5)
    pub router_stat_weights: DeviceBuf,           // [nh_kv, 3] F32
    pub router_threshold: DeviceBuf,              // [nh_kv] F32
    pub mass_proj_bias: DeviceBuf,                // [nh_q] F32
    pub raw_mass_scale: DeviceBuf,                // [nh_q] F32
    /// Validated V5 router MLP rank baked into `gates_fused` (`0` when MLP disabled).
    pub router_mlp_rank: usize,
}

impl ArkGdnLayerWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        q_lora_a: &[u16],
        q_lora_b_t: &[u16],
        k_lora_a: &[u16],
        k_lora_b_t: &[u16],
        v_lora_a: &[u16],
        v_lora_b_t: &[u16],
        q_norm_rec: Option<&[u16]>,
        k_norm_rec: Option<&[u16]>,
        a_proj: &[u16],
        a_log: &[f32],
        dt_bias: &[f32],
        b_proj: &[u16],
        b_proj_bias: &[f32],
        gdn_scale: &[f32],
        router_proj: &[u16],
        router_proj_bias: &[f32],
        router_stat_weights: &[f32],
        router_threshold: &[f32],
        mass_proj: &[u16],
        mass_proj_bias: &[f32],
        raw_mass_scale: &[f32],
    ) -> Result<Self> {
        Self::upload_v5(
            ctx,
            stream,
            q_lora_a,
            q_lora_b_t,
            k_lora_a,
            k_lora_b_t,
            v_lora_a,
            v_lora_b_t,
            q_norm_rec,
            k_norm_rec,
            a_proj,
            a_log,
            dt_bias,
            b_proj,
            b_proj_bias,
            gdn_scale,
            router_proj,
            router_proj_bias,
            router_stat_weights,
            router_threshold,
            mass_proj,
            mass_proj_bias,
            raw_mass_scale,
            None,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_v5(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        q_lora_a: &[u16],
        q_lora_b_t: &[u16],
        k_lora_a: &[u16],
        k_lora_b_t: &[u16],
        v_lora_a: &[u16],
        v_lora_b_t: &[u16],
        q_norm_rec: Option<&[u16]>,
        k_norm_rec: Option<&[u16]>,
        a_proj: &[u16],
        a_log: &[f32],
        dt_bias: &[f32],
        b_proj: &[u16],
        b_proj_bias: &[f32],
        gdn_scale: &[f32],
        router_proj: &[u16],
        router_proj_bias: &[f32],
        router_stat_weights: &[f32],
        router_threshold: &[f32],
        mass_proj: &[u16],
        mass_proj_bias: &[f32],
        raw_mass_scale: &[f32],
        router_mlp_a: Option<&[u16]>,
        router_mlp_b: Option<&[u16]>,
        router_blk_prior_mean: Option<&[f32]>,
        router_blk_prior_std: Option<&[f32]>,
    ) -> Result<Self> {
        let nh_kv = a_log.len();
        if nh_kv == 0 || a_proj.len() % nh_kv != 0 {
            return Err(invalid_arg("Ark-GDN a_proj / a_log dimension mismatch"));
        }
        let hidden = a_proj.len() / nh_kv;
        if hidden == 0 {
            return Err(invalid_arg("Ark-GDN hidden_size must be > 0"));
        }
        let router_mlp_rank = match (router_mlp_a, router_mlp_b) {
            (None, None) => 0usize,
            (Some(ma), Some(mb)) => {
                if ma.is_empty() || ma.len() % hidden != 0 {
                    return Err(invalid_arg("Ark-GDN router_mlp_a length not divisible by hidden_size"));
                }
                let r = ma.len() / hidden;
                if mb.len() != nh_kv * r {
                    return Err(invalid_arg("Ark-GDN router_mlp_b length != nh_kv * router_mlp_rank"));
                }
                r
            }
            _ => {
                return Err(invalid_arg("Ark-GDN router_mlp_a and router_mlp_b must be paired"));
            }
        };
        match (router_blk_prior_mean, router_blk_prior_std) {
            (None, None) => {}
            (Some(pm), Some(ps)) => {
                if pm.len() != nh_kv || ps.len() != nh_kv {
                    return Err(invalid_arg("Ark-GDN router_blk_prior_mean/std length != nh_kv"));
                }
            }
            _ => {
                return Err(invalid_arg("Ark-GDN router_blk_prior_mean and router_blk_prior_std must be paired"));
            }
        }

        let mut lora_a_cat = Vec::with_capacity(q_lora_a.len() + k_lora_a.len() + v_lora_a.len());
        lora_a_cat.extend_from_slice(q_lora_a);
        lora_a_cat.extend_from_slice(k_lora_a);
        lora_a_cat.extend_from_slice(v_lora_a);

        let mlp_a_len = router_mlp_a.map_or(0, <[u16]>::len);
        let mut gates_cat = Vec::with_capacity(
            a_proj.len() + b_proj.len() + router_proj.len() + mass_proj.len() + mlp_a_len,
        );
        gates_cat.extend_from_slice(a_proj);
        gates_cat.extend_from_slice(b_proj);
        gates_cat.extend_from_slice(router_proj);
        gates_cat.extend_from_slice(mass_proj);
        if let Some(ma) = router_mlp_a {
            gates_cat.extend_from_slice(ma);
        }

        let up_u16 = |s: &[u16]| -> Result<DeviceBuf> {
            let buf = ctx.alloc_device(s.len() * 2)?;
            unsafe { stream.htod_async(buf.ptr(), s.as_ptr() as *const u8, s.len() * 2)? };
            Ok(buf)
        };
        let up_f32 = |s: &[f32]| -> Result<DeviceBuf> {
            let buf = ctx.alloc_device(s.len() * 4)?;
            unsafe { stream.htod_async(buf.ptr(), s.as_ptr() as *const u8, s.len() * 4)? };
            Ok(buf)
        };

        let w = Self {
            lora_a_fused: up_u16(&lora_a_cat)?,
            gates_fused: up_u16(&gates_cat)?,
            q_lora_b_t: up_u16(q_lora_b_t)?,
            k_lora_b_t: up_u16(k_lora_b_t)?,
            v_lora_b_t: up_u16(v_lora_b_t)?,
            q_norm_rec: match q_norm_rec {
                Some(s) => Some(up_u16(s)?),
                None => None,
            },
            k_norm_rec: match k_norm_rec {
                Some(s) => Some(up_u16(s)?),
                None => None,
            },
            a_log: up_f32(a_log)?,
            dt_bias: up_f32(dt_bias)?,
            b_proj_bias: up_f32(b_proj_bias)?,
            gdn_scale: up_f32(gdn_scale)?,
            router_proj_bias: up_f32(router_proj_bias)?,
            router_mlp_b: match router_mlp_b {
                Some(s) => Some(up_u16(s)?),
                None => None,
            },
            router_blk_prior_mean: match router_blk_prior_mean {
                Some(s) => Some(up_f32(s)?),
                None => None,
            },
            router_blk_prior_std: match router_blk_prior_std {
                Some(s) => Some(up_f32(s)?),
                None => None,
            },
            router_stat_weights: up_f32(router_stat_weights)?,
            router_threshold: up_f32(router_threshold)?,
            mass_proj_bias: up_f32(mass_proj_bias)?,
            raw_mass_scale: up_f32(raw_mass_scale)?,
            router_mlp_rank,
        };
        stream.synchronize()?;
        Ok(w)
    }

    pub fn vram_bytes(&self) -> usize {
        self.lora_a_fused.len()
            + self.gates_fused.len()
            + self.q_lora_b_t.len()
            + self.k_lora_b_t.len()
            + self.v_lora_b_t.len()
            + self.q_norm_rec.as_ref().map_or(0, DeviceBuf::len)
            + self.k_norm_rec.as_ref().map_or(0, DeviceBuf::len)
            + self.a_log.len()
            + self.dt_bias.len()
            + self.b_proj_bias.len()
            + self.gdn_scale.len()
            + self.router_proj_bias.len()
            + self.router_mlp_b.as_ref().map_or(0, DeviceBuf::len)
            + self.router_blk_prior_mean.as_ref().map_or(0, DeviceBuf::len)
            + self.router_blk_prior_std.as_ref().map_or(0, DeviceBuf::len)
            + self.router_stat_weights.len()
            + self.router_threshold.len()
            + self.mass_proj_bias.len()
            + self.raw_mass_scale.len()
    }
}

/// Device-resident mutable streaming state for one Block-Exit Ark-GDN layer.
pub struct ArkGdnLayerState {
    pub nh_kv: usize,
    pub head_dim: usize,
    pub sink_tokens: usize,
    pub local_window: usize,
    pub kv_block_size: usize,
    pub max_blocks_per_head: usize,
    pub cap_blocks: usize,

    pub sink_k: DeviceBuf,             // [nh_kv, S, D] BF16
    pub sink_v: DeviceBuf,             // [nh_kv, S, D] BF16
    pub ring_k_exp: DeviceBuf,         // [nh_kv, W, D] BF16
    pub ring_v: DeviceBuf,             // [nh_kv, W, D] BF16
    pub ring_k_r: DeviceBuf,           // [nh_kv, W, D] BF16
    pub ring_v_r: DeviceBuf,           // [nh_kv, W, D] BF16
    pub ring_g: DeviceBuf,             // [nh_kv, W] F32
    pub ring_beta: DeviceBuf,          // [nh_kv, W] BF16
    pub ring_pos: DeviceBuf,           // [W] i32
    pub ring_win_mid: DeviceBuf,       // [nh_kv, W] F32
    pub ring_partial_score: DeviceBuf, // [nh_kv, W] F32

    pub k_sum: DeviceBuf,              // [nh_kv, D] F32
    pub knov_sum: DeviceBuf,           // [nh_kv] F32
    pub knov_sq: DeviceBuf,            // [nh_kv] F32
    pub vnorm_sum: DeviceBuf,          // [nh_kv] F32
    pub vnorm_sq: DeviceBuf,           // [nh_kv] F32
    pub rp_sum: DeviceBuf,             // [nh_kv] F32
    pub rp_sq: DeviceBuf,              // [nh_kv] F32
    pub h_sum: DeviceBuf,              // [H] F32 when router_hnov_scale > 0 else [1] F32
    pub hnov_sum: DeviceBuf,           // [1] F32
    pub hnov_sq: DeviceBuf,            // [1] F32
    pub wmid_sum: DeviceBuf,           // [nh_kv] F32
    pub wmid_sq: DeviceBuf,            // [nh_kv] F32
    pub blk_sum: DeviceBuf,            // [nh_kv] F32
    pub blk_sq: DeviceBuf,             // [nh_kv] F32
    pub prev_blk_tail: DeviceBuf,      // [nh_kv] F32 (V5 boundary straddle carry)
    pub pending_keep_block: DeviceBuf, // [nh_kv] u8 (padded to 4B)

    pub gdn_state: DeviceBuf,          // [nh_kv, D, D] F32
    pub d_eff: DeviceBuf,              // [nh_kv] F32

    pub global_k_pool: DeviceBuf,      // [cap_blocks, kv_block_size, D] BF16
    pub global_v_pool: DeviceBuf,      // [cap_blocks, kv_block_size, D] BF16
    pub block_table: DeviceBuf,        // [nh_kv, max_blocks_per_head] i32
    pub kv_lens: DeviceBuf,            // [nh_kv] i32
    pub next_free_block: DeviceBuf,    // [1] i32
}

impl ArkGdnLayerState {
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        params: &ArkGdnParams,
        max_ctx: usize,
        initial_blocks: usize,
    ) -> Result<Self> {
        let hkv = params.nh_kv;
        let d = params.head_dim;
        let s = params.sink_tokens.max(1);
        let w = params.local_window;
        let bs = params.kv_block_size;
        let max_blocks_per_head = (max_ctx + bs - 1) / bs;
        let cap_blocks = initial_blocks.max(hkv * 2);

        let h_sum_bytes = if params.router_hnov_scale > 0.0 {
            params.hidden_size * 4
        } else {
            4
        };

        let st = Self {
            nh_kv: hkv,
            head_dim: d,
            sink_tokens: params.sink_tokens,
            local_window: w,
            kv_block_size: bs,
            max_blocks_per_head,
            cap_blocks,
            sink_k: ctx.alloc_device(hkv * s * d * 2)?,
            sink_v: ctx.alloc_device(hkv * s * d * 2)?,
            ring_k_exp: ctx.alloc_device(hkv * w * d * 2)?,
            ring_v: ctx.alloc_device(hkv * w * d * 2)?,
            ring_k_r: ctx.alloc_device(hkv * w * d * 2)?,
            ring_v_r: ctx.alloc_device(hkv * w * d * 2)?,
            ring_g: ctx.alloc_device(hkv * w * 4)?,
            ring_beta: ctx.alloc_device(hkv * w * 2)?,
            ring_pos: ctx.alloc_device(w * 4)?,
            ring_win_mid: ctx.alloc_device(hkv * w * 4)?,
            ring_partial_score: ctx.alloc_device(hkv * w * 4)?,
            k_sum: ctx.alloc_device(hkv * d * 4)?,
            knov_sum: ctx.alloc_device(hkv * 4)?,
            knov_sq: ctx.alloc_device(hkv * 4)?,
            vnorm_sum: ctx.alloc_device(hkv * 4)?,
            vnorm_sq: ctx.alloc_device(hkv * 4)?,
            rp_sum: ctx.alloc_device(hkv * 4)?,
            rp_sq: ctx.alloc_device(hkv * 4)?,
            h_sum: ctx.alloc_device(h_sum_bytes)?,
            hnov_sum: ctx.alloc_device(4)?,
            hnov_sq: ctx.alloc_device(4)?,
            wmid_sum: ctx.alloc_device(hkv * 4)?,
            wmid_sq: ctx.alloc_device(hkv * 4)?,
            blk_sum: ctx.alloc_device(hkv * 4)?,
            blk_sq: ctx.alloc_device(hkv * 4)?,
            prev_blk_tail: ctx.alloc_device(hkv * 4)?,
            pending_keep_block: ctx.alloc_device(((hkv + 3) / 4) * 4)?,
            gdn_state: ctx.alloc_device(hkv * d * d * 4)?,
            d_eff: ctx.alloc_device(hkv * 4)?,
            global_k_pool: ctx.alloc_device(cap_blocks * bs * d * 2)?,
            global_v_pool: ctx.alloc_device(cap_blocks * bs * d * 2)?,
            block_table: ctx.alloc_device((hkv * max_blocks_per_head).max(1) * 4)?,
            kv_lens: ctx.alloc_device(hkv * 4)?,
            next_free_block: ctx.alloc_device(4)?,
        };
        st.reset(stream)?;
        Ok(st)
    }

    pub fn reset(&self, stream: &Stream) -> Result<()> {
        let zero = |buf: &DeviceBuf| -> Result<()> {
            debug_assert_eq!(buf.len() % 4, 0);
            stream.memset_d32_async(buf.ptr(), 0, buf.len() / 4)
        };
        zero(&self.ring_win_mid)?;
        zero(&self.ring_partial_score)?;
        zero(&self.k_sum)?;
        zero(&self.knov_sum)?;
        zero(&self.knov_sq)?;
        zero(&self.vnorm_sum)?;
        zero(&self.vnorm_sq)?;
        zero(&self.rp_sum)?;
        zero(&self.rp_sq)?;
        zero(&self.h_sum)?;
        zero(&self.hnov_sum)?;
        zero(&self.hnov_sq)?;
        zero(&self.wmid_sum)?;
        zero(&self.wmid_sq)?;
        zero(&self.blk_sum)?;
        zero(&self.blk_sq)?;
        zero(&self.prev_blk_tail)?;
        zero(&self.pending_keep_block)?;
        zero(&self.gdn_state)?;
        zero(&self.d_eff)?;
        zero(&self.kv_lens)?;
        zero(&self.next_free_block)?;
        stream.memset_d32_async(self.ring_pos.ptr(), 0xFFFF_FFFF, self.ring_pos.len() / 4)?;
        Ok(())
    }

    /// Ensure the paged global KV pool has room for `extra_blocks_needed` more blocks beyond
    /// currently allocated `next_free_block`. Returns `Ok(true)` if the pool was reallocated.
    pub fn ensure_pool_blocks(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        extra_blocks_needed: usize,
    ) -> Result<bool> {
        let mut used_i32 = 0i32;
        unsafe {
            stream.dtoh_async(
                &mut used_i32 as *mut i32 as *mut u8,
                self.next_free_block.ptr(),
                4,
            )?;
        }
        stream.synchronize()?;
        let used = used_i32.max(0) as usize;
        let need = used.saturating_add(extra_blocks_needed);
        if need <= self.cap_blocks {
            return Ok(false);
        }
        let max_total = self.nh_kv * self.max_blocks_per_head;
        let new_cap = need.max(self.cap_blocks * 2).min(max_total.max(need));
        let block_bytes = self.kv_block_size * self.head_dim * 2;
        let new_k = ctx.alloc_device(new_cap * block_bytes)?;
        let new_v = ctx.alloc_device(new_cap * block_bytes)?;
        let copy_bytes = used.min(self.cap_blocks) * block_bytes;
        if copy_bytes > 0 {
            stream.dtod_async(new_k.ptr(), self.global_k_pool.ptr(), copy_bytes)?;
            stream.dtod_async(new_v.ptr(), self.global_v_pool.ptr(), copy_bytes)?;
            stream.synchronize()?;
        }
        self.global_k_pool = new_k;
        self.global_v_pool = new_v;
        self.cap_blocks = new_cap;
        Ok(true)
    }

    pub fn read_kv_lens(&self, stream: &Stream) -> Result<Vec<i32>> {
        let mut out = vec![0i32; self.nh_kv];
        unsafe {
            stream.dtoh_async(
                out.as_mut_ptr() as *mut u8,
                self.kv_lens.ptr(),
                self.nh_kv * 4,
            )?;
        }
        stream.synchronize()?;
        Ok(out)
    }

    pub fn read_used_blocks(&self, stream: &Stream) -> Result<usize> {
        let mut used = 0i32;
        unsafe {
            stream.dtoh_async(
                &mut used as *mut i32 as *mut u8,
                self.next_free_block.ptr(),
                4,
            )?;
        }
        stream.synchronize()?;
        Ok(used.max(0) as usize)
    }

    pub fn vram_bytes(&self) -> usize {
        self.sink_k.len()
            + self.sink_v.len()
            + self.ring_k_exp.len()
            + self.ring_v.len()
            + self.ring_k_r.len()
            + self.ring_v_r.len()
            + self.ring_g.len()
            + self.ring_beta.len()
            + self.ring_pos.len()
            + self.ring_win_mid.len()
            + self.ring_partial_score.len()
            + self.k_sum.len()
            + self.knov_sum.len()
            + self.knov_sq.len()
            + self.vnorm_sum.len()
            + self.vnorm_sq.len()
            + self.rp_sum.len()
            + self.rp_sq.len()
            + self.h_sum.len()
            + self.hnov_sum.len()
            + self.hnov_sq.len()
            + self.wmid_sum.len()
            + self.wmid_sq.len()
            + self.blk_sum.len()
            + self.blk_sq.len()
            + self.prev_blk_tail.len()
            + self.pending_keep_block.len()
            + self.gdn_state.len()
            + self.d_eff.len()
            + self.global_k_pool.len()
            + self.global_v_pool.len()
            + self.block_table.len()
            + self.kv_lens.len()
            + self.next_free_block.len()
    }

    pub fn gdn_state_bytes(&self) -> usize {
        self.gdn_state.len()
    }

    pub fn global_kv_pool_bytes(&self) -> usize {
        self.global_k_pool.len() + self.global_v_pool.len()
    }

    fn fixed_bufs(&self) -> [&DeviceBuf; 29] {
        [
            &self.sink_k,
            &self.sink_v,
            &self.ring_k_exp,
            &self.ring_v,
            &self.ring_k_r,
            &self.ring_v_r,
            &self.ring_g,
            &self.ring_beta,
            &self.ring_pos,
            &self.ring_win_mid,
            &self.ring_partial_score,
            &self.k_sum,
            &self.knov_sum,
            &self.knov_sq,
            &self.vnorm_sum,
            &self.vnorm_sq,
            &self.rp_sum,
            &self.rp_sq,
            &self.h_sum,
            &self.hnov_sum,
            &self.hnov_sq,
            &self.wmid_sum,
            &self.wmid_sq,
            &self.blk_sum,
            &self.blk_sq,
            &self.prev_blk_tail,
            &self.pending_keep_block,
            &self.gdn_state,
            &self.d_eff,
        ]
    }

    pub fn fixed_state_bytes(&self) -> usize {
        self.fixed_bufs().iter().map(|b| b.len()).sum()
    }

    /// Capture an exact host-RAM snapshot of this layer's live streaming Ark-GDN state
    /// (all fixed ring/router/GDN buffers plus only the `0..used_blocks` active global KV blocks).
    pub fn snapshot_to_host(&self, stream: &Stream) -> Result<ArkGdnLayerSnapshot> {
        let mut used_i32 = 0i32;
        let mut kv_lens = vec![0i32; self.nh_kv];
        unsafe {
            stream.dtoh_async(
                &mut used_i32 as *mut i32 as *mut u8,
                self.next_free_block.ptr(),
                4,
            )?;
            stream.dtoh_async(
                kv_lens.as_mut_ptr() as *mut u8,
                self.kv_lens.ptr(),
                self.nh_kv * 4,
            )?;
        }
        stream.synchronize()?;

        let used_blocks = (used_i32.max(0) as usize).min(self.cap_blocks);
        let mut fixed_state = vec![0u8; self.fixed_state_bytes()];
        let mut off = 0usize;
        for buf in self.fixed_bufs() {
            let len = buf.len();
            if len > 0 {
                unsafe {
                    stream.dtoh_async(fixed_state.as_mut_ptr().add(off), buf.ptr(), len)?;
                }
            }
            off += len;
        }

        let mut block_table_used = Vec::with_capacity(self.nh_kv);
        for (h, &kvl) in kv_lens.iter().enumerate() {
            let n_blks = (kvl.max(0) as usize)
                .div_ceil(self.kv_block_size)
                .min(self.max_blocks_per_head);
            let mut row = vec![0i32; n_blks];
            if n_blks > 0 {
                let byte_off = h * self.max_blocks_per_head * 4;
                unsafe {
                    stream.dtoh_async(
                        row.as_mut_ptr() as *mut u8,
                        self.block_table.at(byte_off),
                        n_blks * 4,
                    )?;
                }
            }
            block_table_used.push(row);
        }

        let block_bytes = self.kv_block_size * self.head_dim * 2;
        let pool_bytes = used_blocks * block_bytes;
        let mut global_k_used = vec![0u8; pool_bytes];
        let mut global_v_used = vec![0u8; pool_bytes];
        if pool_bytes > 0 {
            unsafe {
                stream.dtoh_async(global_k_used.as_mut_ptr(), self.global_k_pool.ptr(), pool_bytes)?;
                stream.dtoh_async(global_v_used.as_mut_ptr(), self.global_v_pool.ptr(), pool_bytes)?;
            }
        }
        stream.synchronize()?;

        Ok(ArkGdnLayerSnapshot {
            fixed_state,
            kv_lens,
            used_blocks,
            block_table_used,
            global_k_used,
            global_v_used,
        })
    }

    /// Validate that a deserialized or cached `ArkGdnLayerSnapshot` matches this layer's
    /// geometry and has strictly in-bounds physical block indices before any GPU write.
    pub fn validate_snapshot(&self, snap: &ArkGdnLayerSnapshot) -> std::result::Result<(), String> {
        let want_fixed = self.fixed_state_bytes();
        if snap.fixed_state.len() != want_fixed {
            return Err(format!(
                "ArkGdn fixed_state bytes {} != expected {want_fixed}",
                snap.fixed_state.len()
            ));
        }
        if snap.kv_lens.len() != self.nh_kv || snap.block_table_used.len() != self.nh_kv {
            return Err(format!(
                "ArkGdn head count mismatch kv_lens={} bt={} expected={}",
                snap.kv_lens.len(),
                snap.block_table_used.len(),
                self.nh_kv
            ));
        }
        let max_total = self.nh_kv.saturating_mul(self.max_blocks_per_head);
        if snap.used_blocks > max_total {
            return Err(format!(
                "ArkGdn used_blocks {} exceeds max_total {max_total}",
                snap.used_blocks
            ));
        }
        let block_bytes = self.kv_block_size * self.head_dim * 2;
        let want_pool = snap
            .used_blocks
            .checked_mul(block_bytes)
            .ok_or_else(|| "ArkGdn pool byte count overflow".to_owned())?;
        if snap.global_k_used.len() != want_pool || snap.global_v_used.len() != want_pool {
            return Err(format!(
                "ArkGdn global KV bytes (k={}, v={}) != expected {want_pool}",
                snap.global_k_used.len(),
                snap.global_v_used.len()
            ));
        }
        let mut seen = vec![false; snap.used_blocks];
        for (h, (&kvl, row)) in snap.kv_lens.iter().zip(&snap.block_table_used).enumerate() {
            if kvl < 0 {
                return Err(format!("ArkGdn head {h} negative kv_len {kvl}"));
            }
            let need_blks = (kvl as usize).div_ceil(self.kv_block_size);
            if need_blks > self.max_blocks_per_head {
                return Err(format!(
                    "ArkGdn head {h} kv_len {kvl} needs {need_blks} blocks > max {}",
                    self.max_blocks_per_head
                ));
            }
            if row.len() != need_blks {
                return Err(format!(
                    "ArkGdn head {h} block_table len {} != need_blks {need_blks}",
                    row.len()
                ));
            }
            for &phys in row {
                if phys < 0 || (phys as usize) >= snap.used_blocks {
                    return Err(format!(
                        "ArkGdn head {h} physical block {phys} out of 0..{}",
                        snap.used_blocks
                    ));
                }
                let p = phys as usize;
                if seen[p] {
                    return Err(format!("ArkGdn duplicate physical block {phys} on head {h}"));
                }
                seen[p] = true;
            }
        }
        Ok(())
    }

    /// Restore an exact host snapshot onto the GPU, dynamically growing the paged global KV pool
    /// if `snap.used_blocks > self.cap_blocks`. Returns `Ok(true)` if the pool was reallocated.
    pub fn restore_from_host(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        snap: &ArkGdnLayerSnapshot,
    ) -> Result<bool> {
        self.validate_snapshot(snap).map_err(|msg| crate::CudaError {
            op: "ark_gdn_restore_from_host",
            code: 1,
            msg,
        })?;
        let mut grew = false;
        if snap.used_blocks > self.cap_blocks {
            let max_total = self.nh_kv * self.max_blocks_per_head;
            let new_cap = snap
                .used_blocks
                .max(self.cap_blocks * 2)
                .min(max_total.max(snap.used_blocks));
            let block_bytes = self.kv_block_size * self.head_dim * 2;
            let new_k = ctx.alloc_device(new_cap * block_bytes)?;
            let new_v = ctx.alloc_device(new_cap * block_bytes)?;
            self.global_k_pool = new_k;
            self.global_v_pool = new_v;
            self.cap_blocks = new_cap;
            grew = true;
        }

        let mut off = 0usize;
        for buf in self.fixed_bufs() {
            let len = buf.len();
            if len > 0 {
                unsafe {
                    stream.htod_async(buf.ptr(), snap.fixed_state.as_ptr().add(off), len)?;
                }
            }
            off += len;
        }
        let used_i32 = snap.used_blocks as i32;
        unsafe {
            stream.htod_async(
                self.next_free_block.ptr(),
                &used_i32 as *const i32 as *const u8,
                4,
            )?;
            stream.htod_async(
                self.kv_lens.ptr(),
                snap.kv_lens.as_ptr() as *const u8,
                self.nh_kv * 4,
            )?;
        }
        for (h, row) in snap.block_table_used.iter().enumerate() {
            if !row.is_empty() {
                let byte_off = h * self.max_blocks_per_head * 4;
                unsafe {
                    stream.htod_async(
                        self.block_table.at(byte_off),
                        row.as_ptr() as *const u8,
                        row.len() * 4,
                    )?;
                }
            }
        }
        if !snap.global_k_used.is_empty() {
            unsafe {
                stream.htod_async(
                    self.global_k_pool.ptr(),
                    snap.global_k_used.as_ptr(),
                    snap.global_k_used.len(),
                )?;
                stream.htod_async(
                    self.global_v_pool.ptr(),
                    snap.global_v_used.as_ptr(),
                    snap.global_v_used.len(),
                )?;
            }
        }
        stream.synchronize()?;
        Ok(grew)
    }
}

/// Exact host-RAM snapshot of one `ArkGdnLayerState` for RAM / `M3TISPFX` v2 prefix caching.
#[derive(Clone)]
pub struct ArkGdnLayerSnapshot {
    pub fixed_state: Vec<u8>,
    pub kv_lens: Vec<i32>,
    pub used_blocks: usize,
    pub block_table_used: Vec<Vec<i32>>,
    pub global_k_used: Vec<u8>,
    pub global_v_used: Vec<u8>,
}

/// Shared per-model scratch buffers for Block-Exit Ark-GDN prefill (`<= max_chunk`) and decode.
pub struct ArkGdnScratch {
    pub max_chunk: usize,
    pub part_rows: usize,
    pub q_exp: DeviceBuf,           // [C, nh_q, D] BF16
    pub k_norope: DeviceBuf,        // [C, nh_kv, D] BF16
    pub k_exp: DeviceBuf,           // [C, nh_kv, D] BF16
    pub v_cur: DeviceBuf,           // [C, nh_kv, D] BF16
    pub q_r: DeviceBuf,             // [C, nh_q, D] BF16
    pub k_r: DeviceBuf,             // [C, nh_kv, D] BF16
    pub v_r: DeviceBuf,             // [C, nh_kv, D] BF16
    pub lora_mid: DeviceBuf,        // [C, r_q + r_k + r_v] BF16
    pub gates_raw: DeviceBuf,       // [C, 3*nh_kv + nh_q] F32
    pub hnov_r_out: DeviceBuf,      // [C] F32

    pub ev_k_r: DeviceBuf,          // [nh_kv, D] BF16
    pub ev_v_r: DeviceBuf,          // [nh_kv, D] BF16
    pub ev_g: DeviceBuf,            // [nh_kv] F32
    pub ev_beta: DeviceBuf,         // [nh_kv] BF16
    pub ev_keep: DeviceBuf,         // [nh_kv] u8 (padded 4B)

    pub o_base: DeviceBuf,          // [C, nh_q, D] F32
    pub lse_base: DeviceBuf,        // [C, nh_q] F32
    pub o_gdn: DeviceBuf,           // [C, nh_q, D] F32
    pub o_part: DeviceBuf,          // [nh_q, ARK_GDN_DECODE_SPLITS, D] F32
    pub lse_part: DeviceBuf,        // [nh_q, ARK_GDN_DECODE_SPLITS] F32

    pub p_loc_kv: DeviceBuf,        // [C, nh_kv, W] F32
    pub chunk_win_mid: DeviceBuf,   // [nh_kv, W + C] F32
    pub chunk_partial: DeviceBuf,   // [nh_kv, W + C] F32
    pub chunk_g: DeviceBuf,         // [C, nh_kv] F32
    pub chunk_beta: DeviceBuf,      // [C, nh_kv] BF16
    pub ev_keep_chunk: DeviceBuf,   // [C, nh_kv] u8 (padded 4B)
    pub d_eff_chunk: DeviceBuf,     // [C, nh_kv] F32
    pub global_frontier: DeviceBuf, // [C, nh_kv] i32

    // Chunkwise Tensor-Core WY GDN prefill scratch (BT=64; allocated once per model when max_chunk >= 64)
    pub wy_n_chunks: usize,
    pub wy_k_hat: Option<DeviceBuf>,    // [N_chunks, nh_kv, 64, D] BF16
    pub wy_k_dec: Option<DeviceBuf>,    // [N_chunks, nh_kv, 64, D] BF16
    pub wy_w: Option<DeviceBuf>,        // [N_chunks, nh_kv, 64, D] BF16
    pub wy_u0: Option<DeviceBuf>,       // [N_chunks, nh_kv, 64, D] BF16
    pub wy_u: Option<DeviceBuf>,        // [N_chunks, nh_kv, 64, D] BF16
    pub wy_g_cum: Option<DeviceBuf>,    // [N_chunks, nh_kv, 64] F32
    pub wy_h_chunks: Option<DeviceBuf>, // [N_chunks, nh_kv, D, D] BF16
}

impl ArkGdnScratch {
    pub fn new(ctx: &Arc<CudaContext>, params: &ArkGdnParams, max_chunk: usize) -> Result<Self> {
        let c = max_chunk.max(1);
        let hq = params.nh_q;
        let hkv = params.nh_kv;
        let d = params.head_dim;
        let w = params.local_window;
        let part_rows = if d == 256 { c.min(16) } else { 1 };
        let wy_n_chunks = if c >= 64 { (c + 63) / 64 } else { 0 };
        let wy_vec_bytes = wy_n_chunks * hkv * 64 * d * 2;
        let wy_g_bytes = wy_n_chunks * hkv * 64 * 4;
        let wy_h_bytes = wy_n_chunks * hkv * d * d * 2;
        Ok(Self {
            max_chunk: c,
            part_rows,
            q_exp: ctx.alloc_device(c * hq * d * 2)?,
            k_norope: ctx.alloc_device(c * hkv * d * 2)?,
            k_exp: ctx.alloc_device(c * hkv * d * 2)?,
            v_cur: ctx.alloc_device(c * hkv * d * 2)?,
            q_r: ctx.alloc_device(c * hq * d * 2)?,
            k_r: ctx.alloc_device(c * hkv * d * 2)?,
            v_r: ctx.alloc_device(c * hkv * d * 2)?,
            lora_mid: ctx.alloc_device(c * params.lora_mid_stride().max(1) * 2)?,
            gates_raw: ctx.alloc_device(c * params.gates_stride() * 4)?,
            hnov_r_out: ctx.alloc_device(c * 4)?,
            ev_k_r: ctx.alloc_device(hkv * d * 2)?,
            ev_v_r: ctx.alloc_device(hkv * d * 2)?,
            ev_g: ctx.alloc_device(hkv * 4)?,
            ev_beta: ctx.alloc_device(((hkv * 2) + 3) & !3)?,
            ev_keep: ctx.alloc_device((hkv + 3) & !3)?,
            o_base: ctx.alloc_device(c * hq * d * 4)?,
            lse_base: ctx.alloc_device(c * hq * 4)?,
            o_gdn: ctx.alloc_device(c * hq * d * 4)?,
            o_part: ctx.alloc_device(part_rows * hq * ARK_GDN_DECODE_SPLITS * d * 4)?,
            lse_part: ctx.alloc_device(part_rows * hq * ARK_GDN_DECODE_SPLITS * 4)?,
            p_loc_kv: ctx.alloc_device(c * hkv * w * 4)?,
            chunk_win_mid: ctx.alloc_device(hkv * (w + c) * 4)?,
            chunk_partial: ctx.alloc_device(hkv * (w + c) * 4)?,
            chunk_g: ctx.alloc_device(c * hkv * 4)?,
            chunk_beta: ctx.alloc_device(((c * hkv * 2) + 3) & !3)?,
            ev_keep_chunk: ctx.alloc_device((c * hkv + 3) & !3)?,
            d_eff_chunk: ctx.alloc_device(c * hkv * 4)?,
            global_frontier: ctx.alloc_device(c * hkv * 4)?,
            wy_n_chunks,
            wy_k_hat: if wy_n_chunks > 0 { Some(ctx.alloc_device(wy_vec_bytes)?) } else { None },
            wy_k_dec: if wy_n_chunks > 0 { Some(ctx.alloc_device(wy_vec_bytes)?) } else { None },
            wy_w: if wy_n_chunks > 0 { Some(ctx.alloc_device(wy_vec_bytes)?) } else { None },
            wy_u0: if wy_n_chunks > 0 { Some(ctx.alloc_device(wy_vec_bytes)?) } else { None },
            wy_u: if wy_n_chunks > 0 { Some(ctx.alloc_device(wy_vec_bytes)?) } else { None },
            wy_g_cum: if wy_n_chunks > 0 { Some(ctx.alloc_device(wy_g_bytes)?) } else { None },
            wy_h_chunks: if wy_n_chunks > 0 { Some(ctx.alloc_device(wy_h_bytes)?) } else { None },
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.q_exp.len()
            + self.k_norope.len()
            + self.k_exp.len()
            + self.v_cur.len()
            + self.q_r.len()
            + self.k_r.len()
            + self.v_r.len()
            + self.lora_mid.len()
            + self.gates_raw.len()
            + self.hnov_r_out.len()
            + self.ev_k_r.len()
            + self.ev_v_r.len()
            + self.ev_g.len()
            + self.ev_beta.len()
            + self.ev_keep.len()
            + self.o_base.len()
            + self.lse_base.len()
            + self.o_gdn.len()
            + self.o_part.len()
            + self.lse_part.len()
            + self.p_loc_kv.len()
            + self.chunk_win_mid.len()
            + self.chunk_partial.len()
            + self.chunk_g.len()
            + self.chunk_beta.len()
            + self.ev_keep_chunk.len()
            + self.d_eff_chunk.len()
            + self.global_frontier.len()
            + self.wy_k_hat.as_ref().map_or(0, DeviceBuf::len)
            + self.wy_k_dec.as_ref().map_or(0, DeviceBuf::len)
            + self.wy_w.as_ref().map_or(0, DeviceBuf::len)
            + self.wy_u0.as_ref().map_or(0, DeviceBuf::len)
            + self.wy_u.as_ref().map_or(0, DeviceBuf::len)
            + self.wy_g_cum.as_ref().map_or(0, DeviceBuf::len)
            + self.wy_h_chunks.as_ref().map_or(0, DeviceBuf::len)
    }
}

/// Per-layer read-only speculative verify staging buffers (`max_verify <= 16` tokens, ~150 KiB/layer).
/// Written during `forward_ark_gdn_verify_d256` and consumed by `commit_ark_gdn_verify_d256` inside
/// CUDA-graph `commit_verify` with zero redundant QKV/LoRA/base-attention recomputation.
pub struct ArkGdnVerifyBufs {
    pub max_verify: usize,
    pub x_norm: DeviceBuf,    // [V, H] BF16
    pub k_norope: DeviceBuf,  // [V, nh_kv, D] BF16
    pub k_exp: DeviceBuf,     // [V, nh_kv, D] BF16
    pub v_cur: DeviceBuf,     // [V, nh_kv, D] BF16
    pub k_r: DeviceBuf,       // [V, nh_kv, D] BF16
    pub v_r: DeviceBuf,       // [V, nh_kv, D] BF16
    pub gates_raw: DeviceBuf, // [V, gates_stride] F32
    pub p_loc_kv: DeviceBuf,  // [V, nh_kv, W] F32
}

impl ArkGdnVerifyBufs {
    pub fn new(ctx: &Arc<CudaContext>, params: &ArkGdnParams, max_verify: usize) -> Result<Self> {
        let v = max_verify.max(1);
        let hkv = params.nh_kv;
        let d = params.head_dim;
        let w = params.local_window;
        Ok(Self {
            max_verify: v,
            x_norm: ctx.alloc_device(v * params.hidden_size * 2)?,
            k_norope: ctx.alloc_device(v * hkv * d * 2)?,
            k_exp: ctx.alloc_device(v * hkv * d * 2)?,
            v_cur: ctx.alloc_device(v * hkv * d * 2)?,
            k_r: ctx.alloc_device(v * hkv * d * 2)?,
            v_r: ctx.alloc_device(v * hkv * d * 2)?,
            gates_raw: ctx.alloc_device(v * params.gates_stride() * 4)?,
            p_loc_kv: ctx.alloc_device(v * hkv * w * 4)?,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.x_norm.len()
            + self.k_norope.len()
            + self.k_exp.len()
            + self.v_cur.len()
            + self.k_r.len()
            + self.v_r.len()
            + self.gates_raw.len()
            + self.p_loc_kv.len()
    }
}

/// Loaded `ark_gdn_ops.cubin` functions for Dense RoPE and Block-Exit Ark-GDN.
pub struct ArkGdnOps {
    _module: CudaModule,
    rmsnorm_bf16: CudaFunction,
    residual_add_bf16: CudaFunction,
    qknorm_rope_d128: CudaFunction,
    dense_gqa_prefill_d128: CudaFunction,
    dense_gqa_decode_split_d128: CudaFunction,
    dense_gqa_decode_reduce_d128: CudaFunction,
    argmax_part_f32: CudaFunction,
    argmax_reduce_f32: CudaFunction,
    lora_b_add_norm_d128: CudaFunction,
    hnov_zscore_bf16: CudaFunction,
    decode_route_ring_d128: CudaFunction,
    decode_evict_and_readout_d128: CudaFunction,
    decode_base_attn_winmid_d128: CudaFunction,
    decode_global_split_d128: CudaFunction,
    decode_final_merge_d128: CudaFunction,
    prefill_base_attn_d128: CudaFunction,
    prefill_route_evict_d128: CudaFunction,
    prefill_gdn_chunk_d128: CudaFunction,
    prefill_commit_ring_d128: CudaFunction,
    prefill_global_merge_d128: CudaFunction,
    prefill_global_merge_tc_d128: CudaFunction,
    wy_prep_d128: CudaFunction,
    wy_state_d128: CudaFunction,
    wy_readout_d128: CudaFunction,
    // D=256 Block-Exit Ark-GDN kernels (Ornith / Qwen3.5 / Gemma 3)
    qknorm_rope_d256: CudaFunction,
    lora_b_add_norm_d256: CudaFunction,
    decode_route_ring_d256: CudaFunction,
    decode_evict_and_readout_d256: CudaFunction,
    decode_base_attn_winmid_d256: CudaFunction,
    decode_global_split_d256: CudaFunction,
    decode_final_merge_d256: CudaFunction,
    prefill_base_attn_d256: CudaFunction,
    prefill_route_evict_d256: CudaFunction,
    prefill_gdn_chunk_d256: CudaFunction,
    prefill_commit_ring_d256: CudaFunction,
    prefill_global_merge_d256: CudaFunction,
    prefill_global_merge_tc_d256: CudaFunction,
    verify_final_merge_d256: CudaFunction,
    wy_prep_d256: CudaFunction,
    wy_state_d256: CudaFunction,
    wy_readout_d256: CudaFunction,
}

impl ArkGdnOps {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(ARK_GDN_OPS_CUBIN)?;
        Ok(Self {
            rmsnorm_bf16: module.function("m3tis_ark_rmsnorm_bf16")?,
            residual_add_bf16: module.function("m3tis_ark_residual_add_bf16")?,
            qknorm_rope_d128: module.function("m3tis_ark_qknorm_rope_d128")?,
            dense_gqa_prefill_d128: module.function("m3tis_ark_dense_gqa_prefill_d128")?,
            dense_gqa_decode_split_d128: module.function("m3tis_ark_dense_gqa_decode_split_d128")?,
            dense_gqa_decode_reduce_d128: module.function("m3tis_ark_dense_gqa_decode_reduce_d128")?,
            argmax_part_f32: module.function("m3tis_ark_argmax_part_f32")?,
            argmax_reduce_f32: module.function("m3tis_ark_argmax_reduce_f32")?,
            lora_b_add_norm_d128: module.function("m3tis_ark_gdn_lora_b_add_norm_d128")?,
            hnov_zscore_bf16: module.function("m3tis_ark_gdn_hnov_zscore_bf16")?,
            decode_route_ring_d128: module.function("m3tis_ark_gdn_decode_route_ring_d128")?,
            decode_evict_and_readout_d128: module.function("m3tis_ark_gdn_decode_evict_and_readout_d128")?,
            decode_base_attn_winmid_d128: module.function("m3tis_ark_gdn_decode_base_attn_winmid_d128")?,
            decode_global_split_d128: module.function("m3tis_ark_gdn_decode_global_split_d128")?,
            decode_final_merge_d128: module.function("m3tis_ark_gdn_decode_final_merge_d128")?,
            prefill_base_attn_d128: module.function("m3tis_ark_gdn_prefill_base_attn_d128")?,
            prefill_route_evict_d128: module.function("m3tis_ark_gdn_prefill_route_evict_d128")?,
            prefill_gdn_chunk_d128: module.function("m3tis_ark_gdn_prefill_gdn_chunk_d128")?,
            prefill_commit_ring_d128: module.function("m3tis_ark_gdn_prefill_commit_ring_d128")?,
            prefill_global_merge_d128: module.function("m3tis_ark_gdn_prefill_global_merge_d128")?,
            prefill_global_merge_tc_d128: module.function("m3tis_ark_gdn_prefill_global_merge_tc_d128")?,
            wy_prep_d128: module.function("m3tis_ark_gdn_wy_prep_d128")?,
            wy_state_d128: module.function("m3tis_ark_gdn_wy_state_d128")?,
            wy_readout_d128: module.function("m3tis_ark_gdn_wy_readout_d128")?,
            qknorm_rope_d256: module.function("m3tis_ark_qknorm_rope_d256")?,
            lora_b_add_norm_d256: module.function("m3tis_ark_gdn_lora_b_add_norm_d256")?,
            decode_route_ring_d256: module.function("m3tis_ark_gdn_decode_route_ring_d256")?,
            decode_evict_and_readout_d256: module.function("m3tis_ark_gdn_decode_evict_and_readout_d256")?,
            decode_base_attn_winmid_d256: module.function("m3tis_ark_gdn_decode_base_attn_winmid_d256")?,
            decode_global_split_d256: module.function("m3tis_ark_gdn_decode_global_split_d256")?,
            decode_final_merge_d256: module.function("m3tis_ark_gdn_decode_final_merge_d256")?,
            prefill_base_attn_d256: module.function("m3tis_ark_gdn_prefill_base_attn_d256")?,
            prefill_route_evict_d256: module.function("m3tis_ark_gdn_prefill_route_evict_d256")?,
            prefill_gdn_chunk_d256: module.function("m3tis_ark_gdn_prefill_gdn_chunk_d256")?,
            prefill_commit_ring_d256: module.function("m3tis_ark_gdn_prefill_commit_ring_d256")?,
            prefill_global_merge_d256: module.function("m3tis_ark_gdn_prefill_global_merge_d256")?,
            prefill_global_merge_tc_d256: module.function("m3tis_ark_gdn_prefill_global_merge_tc_d256")?,
            verify_final_merge_d256: module.function("m3tis_ark_gdn_verify_final_merge_d256")?,
            wy_prep_d256: module.function("m3tis_ark_gdn_wy_prep_d256")?,
            wy_state_d256: module.function("m3tis_ark_gdn_wy_state_d256")?,
            wy_readout_d256: module.function("m3tis_ark_gdn_wy_readout_d256")?,
            _module: module,
        })
    }

    pub fn rmsnorm_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: usize,
        h: usize,
        mut eps: f32,
        add_one: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut h_i = h as i32;
        let mut add1_i: i32 = if add_one { 1 } else { 0 };
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut h_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut add1_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_bf16
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn residual_add_bf16(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut delta: CuDevicePtr,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut c_i = count as i32;
        let mut args: [*mut c_void; 3] = [
            &mut x as *mut _ as *mut c_void,
            &mut delta as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        let blocks = ((count + 255) / 256) as u32;
        unsafe {
            self.residual_add_bf16
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qknorm_rope_d128(
        &self,
        stream: &Stream,
        mut q_raw: CuDevicePtr,
        mut k_raw: CuDevicePtr,
        mut v_raw: CuDevicePtr,
        mut q_norm_w: CuDevicePtr,
        mut k_norm_w: CuDevicePtr,
        mut q_exp_out: CuDevicePtr,
        mut k_norope_out: CuDevicePtr,
        mut k_exp_out: CuDevicePtr,
        mut v_out: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        q_stride: usize,
        kv_stride: usize,
        pos0: usize,
        dense_max_seq: usize,
        mut rope_theta: f32,
        mut rope_linear_factor: f32,
        mut eps: f32,
        add_one_norm: bool,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut hq_i = nh_q as i32;
        let mut hkv_i = nh_kv as i32;
        let mut qs_i = q_stride as i32;
        let mut kvs_i = kv_stride as i32;
        let mut pos_i = pos0 as i32;
        let mut dmax_i = dense_max_seq as i32;
        let mut add1_i: i32 = if add_one_norm { 1 } else { 0 };
        let mut args: [*mut c_void; 21] = [
            &mut q_raw as *mut _ as *mut c_void,
            &mut k_raw as *mut _ as *mut c_void,
            &mut v_raw as *mut _ as *mut c_void,
            &mut q_norm_w as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut q_exp_out as *mut _ as *mut c_void,
            &mut k_norope_out as *mut _ as *mut c_void,
            &mut k_exp_out as *mut _ as *mut c_void,
            &mut v_out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut kvs_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut dmax_i as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
            &mut rope_linear_factor as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut add1_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qknorm_rope_d128.launch(
                (rows as u32, (nh_q + nh_kv) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_gqa_prefill_d128(
        &self,
        stream: &Stream,
        mut q_exp: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        rows: usize,
        nh_q: usize,
        nh_kv: usize,
        pos0: usize,
        mut attn_scale: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut r_i = rows as i32;
        let mut hq_i = nh_q as i32;
        let mut hkv_i = nh_kv as i32;
        let mut pos_i = pos0 as i32;
        let mut args: [*mut c_void; 9] = [
            &mut q_exp as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dense_gqa_prefill_d128.launch(
                (((rows + 31) / 32) as u32, nh_q as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_gqa_decode_d128(
        &self,
        stream: &Stream,
        mut q_exp: CuDevicePtr,
        mut k_cache: CuDevicePtr,
        mut v_cache: CuDevicePtr,
        mut o_part: CuDevicePtr,
        mut lse_part: CuDevicePtr,
        mut out_bf16: CuDevicePtr,
        nh_q: usize,
        nh_kv: usize,
        num_splits: usize,
        pos0: usize,
        mut attn_scale: f32,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        let mut hq_i = nh_q as i32;
        let mut hkv_i = nh_kv as i32;
        let mut sp_i = num_splits as i32;
        let mut pos_i = pos0 as i32;
        let mut split_args: [*mut c_void; 11] = [
            &mut q_exp as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut o_part as *mut _ as *mut c_void,
            &mut lse_part as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut sp_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dense_gqa_decode_split_d128.launch(
                (nh_kv as u32, num_splits as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut split_args,
            )?;
        }
        let mut red_args: [*mut c_void; 5] = [
            &mut o_part as *mut _ as *mut c_void,
            &mut lse_part as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut sp_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dense_gqa_decode_reduce_d128.launch(
                (nh_q as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut red_args,
            )
        }
    }

    pub fn argmax_f32(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        mut part_vals: CuDevicePtr,
        mut part_idxs: CuDevicePtr,
        mut out_idx: CuDevicePtr,
        n: usize,
        num_parts: usize,
    ) -> Result<()> {
        let mut n_i = n as i32;
        let mut p_i = num_parts as i32;
        let mut args1: [*mut c_void; 4] = [
            &mut logits as *mut _ as *mut c_void,
            &mut part_vals as *mut _ as *mut c_void,
            &mut part_idxs as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_part_f32
                .launch((num_parts as u32, 1, 1), (256, 1, 1), 0, stream, &mut args1)?;
        }
        let mut args2: [*mut c_void; 4] = [
            &mut part_vals as *mut _ as *mut c_void,
            &mut part_idxs as *mut _ as *mut c_void,
            &mut out_idx as *mut _ as *mut c_void,
            &mut p_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_reduce_f32
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args2)
        }
    }

    /// Execute one complete Block-Exit Ark-GDN single-token decode step (post q/k/v_proj, pre o_proj).
    /// 100% GPU-resident with zero host-GPU syncs; CUDA-graph-ready when `ctrl_ptr != 0`.
    ///
    /// Precondition: caller must ensure `state.ensure_pool_blocks` has sufficient headroom for any
    /// newly evicted global KV blocks before launching; if the pool is full, evictions are dropped.
    /// Note: keeps `o_base`/`o_E` in FP32 through the partition-ratio GDN merge before the final BF16 store.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ark_gdn_decode_d128(
        &self,
        linear: &LinearKernels,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        x_norm: CuDevicePtr,    // [1, H] BF16
        q_raw: CuDevicePtr,     // [1, q_stride] BF16
        k_raw: CuDevicePtr,     // [1, kv_stride] BF16
        v_raw: CuDevicePtr,     // [1, kv_stride] BF16
        q_stride: usize,
        kv_stride: usize,
        q_norm_w: CuDevicePtr,  // [128] BF16 (or 0)
        k_norm_w: CuDevicePtr,  // [128] BF16 (or 0)
        out_bf16: CuDevicePtr,  // [1, nh_q * 128] BF16
        pos0: usize,
        force_mode: ArkGdnForceMode,
        threshold_scale: f32,
        ctrl_ptr: CuDevicePtr,  // nullable [1] i32 = offset
    ) -> Result<()> {
        debug_assert_eq!(params.head_dim, 128);
        if weights.router_mlp_rank != params.router_mlp_rank {
            return Err(invalid_arg("Ark-GDN weights.router_mlp_rank != params.router_mlp_rank"));
        }
        let skip_gdn = ctrl_ptr == 0
            && force_mode != ArkGdnForceMode::WindowOnly
            && params.min_evict_pos > 0
            && pos0 + 1 <= params.min_evict_pos;
        // 1. Fused adapter input projections: lora_a -> BF16 (skipped in zero-tax short-ctx), gates -> FP32
        if !skip_gdn {
            linear.linear_bf16(
                stream,
                x_norm,
                params.hidden_size,
                weights.lora_a_fused.ptr(),
                scratch.lora_mid.ptr(),
                params.lora_mid_stride(),
                1,
                params.lora_mid_stride(),
                params.hidden_size,
                false,
            )?;
        }
        linear.linear_bf16(
            stream,
            x_norm,
            params.hidden_size,
            weights.gates_fused.ptr(),
            scratch.gates_raw.ptr(),
            params.gates_stride(),
            1,
            params.gates_stride(),
            params.hidden_size,
            true,
        )?;

        // 2. Fused LoRA-B + residual add + q/k_norm_rec -> q_r, k_r, v_r
        if !skip_gdn {
            self.launch_lora_b_add_norm_d128(
                stream, params, weights, scratch, q_raw, k_raw, v_raw, q_stride, kv_stride, 1,
            )?;
        }

        // 3. Fused QK-norm + RoPE -> q_exp, k_norope, k_exp, v_cur
        self.qknorm_rope_d128(
            stream,
            q_raw,
            k_raw,
            v_raw,
            q_norm_w,
            k_norm_w,
            scratch.q_exp.ptr(),
            scratch.k_norope.ptr(),
            scratch.k_exp.ptr(),
            scratch.v_cur.ptr(),
            1,
            params.nh_q,
            params.nh_kv,
            q_stride,
            kv_stride,
            pos0,
            0,
            params.rope_theta,
            params.rope_linear_factor,
            params.rms_norm_eps,
            params.add_one_norm,
            ctrl_ptr,
        )?;

        // 3b. Optional V3 layer-wise hidden-state novelty z-score (skipped when router_hnov_scale == 0)
        let mut p_hnov_out: CuDevicePtr = if params.router_hnov_scale > 0.0 {
            self.launch_hnov_zscore_bf16(stream, params, state, scratch, x_norm, 1, pos0, ctrl_ptr)?;
            scratch.hnov_r_out.ptr()
        } else {
            0
        };

        // 4. Route + block evict to paged pool + d_eff update + write ring
        let mut p_kn = scratch.k_norope.ptr();
        let mut p_ke = scratch.k_exp.ptr();
        let mut p_vc = scratch.v_cur.ptr();
        let mut p_kr = scratch.k_r.ptr();
        let mut p_vr = scratch.v_r.ptr();
        let mut p_gr = scratch.gates_raw.ptr();
        let mut p_al = weights.a_log.ptr();
        let mut p_dt = weights.dt_bias.ptr();
        let mut p_bb = weights.b_proj_bias.ptr();
        let mut p_rb = weights.router_proj_bias.ptr();
        let mut p_rw = weights.router_stat_weights.ptr();
        let mut p_rt = weights.router_threshold.ptr();

        let mut p_sk = state.sink_k.ptr();
        let mut p_sv = state.sink_v.ptr();
        let mut p_rke = state.ring_k_exp.ptr();
        let mut p_rv = state.ring_v.ptr();
        let mut p_rkr = state.ring_k_r.ptr();
        let mut p_rvr = state.ring_v_r.ptr();
        let mut p_rg = state.ring_g.ptr();
        let mut p_rbe = state.ring_beta.ptr();
        let mut p_rp = state.ring_pos.ptr();
        let mut p_rwm = state.ring_win_mid.ptr();
        let mut p_rps = state.ring_partial_score.ptr();

        let mut p_ks = state.k_sum.ptr();
        let mut p_kns = state.knov_sum.ptr();
        let mut p_knq = state.knov_sq.ptr();
        let mut p_vns = state.vnorm_sum.ptr();
        let mut p_vnq = state.vnorm_sq.ptr();
        let mut p_rps_sum = state.rp_sum.ptr();
        let mut p_rps_sq = state.rp_sq.ptr();
        let mut p_wms = state.wmid_sum.ptr();
        let mut p_wmq = state.wmid_sq.ptr();
        let mut p_bls = state.blk_sum.ptr();
        let mut p_blq = state.blk_sq.ptr();
        let mut p_pkb = state.pending_keep_block.ptr();
        let mut p_de = state.d_eff.ptr();

        let mut p_gkp = state.global_k_pool.ptr();
        let mut p_gvp = state.global_v_pool.ptr();
        let mut p_bt = state.block_table.ptr();
        let mut p_kl = state.kv_lens.ptr();
        let mut p_nfb = state.next_free_block.ptr();

        let mut p_ekr = scratch.ev_k_r.ptr();
        let mut p_evr = scratch.ev_v_r.ptr();
        let mut p_eg = scratch.ev_g.ptr();
        let mut p_eb = scratch.ev_beta.ptr();
        let mut p_ek = scratch.ev_keep.ptr();

        let mut hkv_i = params.nh_kv as i32;
        let mut s_i = params.sink_tokens as i32;
        let mut w_i = params.local_window as i32;
        let mut bspan_i = params.block_span as i32;
        let mut kvbs_i = state.kv_block_size as i32;
        let mut mbph_i = state.max_blocks_per_head as i32;
        let mut cap_i = state.cap_blocks as i32;
        let mut pos_i = pos0 as i32;
        let mut fmode_i = force_mode as i32;
        let mut thr_s = threshold_scale;
        let mut rsem_z_i: i32 = if params.router_sem_zscore { 1 } else { 0 };
        let mut rsem_s = params.router_sem_scale;
        let mut min_ev_i = params.min_evict_pos as i32;
        let mut ctrl = ctrl_ptr;
        let mut p_mlpb: CuDevicePtr = weights.router_mlp_b.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_pm: CuDevicePtr = weights.router_blk_prior_mean.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ps: CuDevicePtr = weights.router_blk_prior_std.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ptail = state.prev_blk_tail.ptr();
        let mut mlp_r_i = params.router_mlp_rank as i32;
        let mut mlp_off_i = params.router_mlp_offset() as i32;
        let mut prior_c_f = params.router_prior_count;
        let mut carry_f = params.router_block_carry;
        let mut skip_gdn_i: i32 = if skip_gdn { 1 } else { 0 };

        let mut route_args: [*mut c_void; 70] = [
            &mut p_kn as *mut _ as *mut c_void,
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_kr as *mut _ as *mut c_void,
            &mut p_vr as *mut _ as *mut c_void,
            &mut p_gr as *mut _ as *mut c_void,
            &mut p_al as *mut _ as *mut c_void,
            &mut p_dt as *mut _ as *mut c_void,
            &mut p_bb as *mut _ as *mut c_void,
            &mut p_rb as *mut _ as *mut c_void,
            &mut p_rw as *mut _ as *mut c_void,
            &mut p_rt as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rkr as *mut _ as *mut c_void,
            &mut p_rvr as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rbe as *mut _ as *mut c_void,
            &mut p_rp as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_rps as *mut _ as *mut c_void,
            &mut p_ks as *mut _ as *mut c_void,
            &mut p_kns as *mut _ as *mut c_void,
            &mut p_knq as *mut _ as *mut c_void,
            &mut p_vns as *mut _ as *mut c_void,
            &mut p_vnq as *mut _ as *mut c_void,
            &mut p_rps_sum as *mut _ as *mut c_void,
            &mut p_rps_sq as *mut _ as *mut c_void,
            &mut p_hnov_out as *mut _ as *mut c_void,
            &mut p_wms as *mut _ as *mut c_void,
            &mut p_wmq as *mut _ as *mut c_void,
            &mut p_bls as *mut _ as *mut c_void,
            &mut p_blq as *mut _ as *mut c_void,
            &mut p_pkb as *mut _ as *mut c_void,
            &mut p_de as *mut _ as *mut c_void,
            &mut p_gkp as *mut _ as *mut c_void,
            &mut p_gvp as *mut _ as *mut c_void,
            &mut p_bt as *mut _ as *mut c_void,
            &mut p_kl as *mut _ as *mut c_void,
            &mut p_nfb as *mut _ as *mut c_void,
            &mut p_ekr as *mut _ as *mut c_void,
            &mut p_evr as *mut _ as *mut c_void,
            &mut p_eg as *mut _ as *mut c_void,
            &mut p_eb as *mut _ as *mut c_void,
            &mut p_ek as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut bspan_i as *mut _ as *mut c_void,
            &mut kvbs_i as *mut _ as *mut c_void,
            &mut mbph_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut thr_s as *mut _ as *mut c_void,
            &mut rsem_z_i as *mut _ as *mut c_void,
            &mut rsem_s as *mut _ as *mut c_void,
            &mut min_ev_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
            &mut p_mlpb as *mut _ as *mut c_void,
            &mut p_pm as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_ptail as *mut _ as *mut c_void,
            &mut mlp_r_i as *mut _ as *mut c_void,
            &mut mlp_off_i as *mut _ as *mut c_void,
            &mut prior_c_f as *mut _ as *mut c_void,
            &mut carry_f as *mut _ as *mut c_void,
            &mut skip_gdn_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.decode_route_ring_d128.launch(
                (params.nh_kv as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut route_args,
            )?;
        }

        // 5. Fused register-resident GDN update + all-G query readout (skipped in zero-tax short-ctx)
        let mut p_qr = scratch.q_r.ptr();
        let mut p_gs = weights.gdn_scale.ptr();
        let mut p_gst = state.gdn_state.ptr();
        let mut p_ogdn = scratch.o_gdn.ptr();
        let mut hq_i = params.nh_q as i32;
        let mut neg_eig_i: i32 = if params.allow_neg_eigval { 1 } else { 0 };
        if !skip_gdn {
            let mut gdn_args: [*mut c_void; 19] = [
                &mut p_qr as *mut _ as *mut c_void,
                &mut p_ekr as *mut _ as *mut c_void,
                &mut p_evr as *mut _ as *mut c_void,
                &mut p_eg as *mut _ as *mut c_void,
                &mut p_eb as *mut _ as *mut c_void,
                &mut p_ek as *mut _ as *mut c_void,
                &mut p_gs as *mut _ as *mut c_void,
                &mut p_gst as *mut _ as *mut c_void,
                &mut p_de as *mut _ as *mut c_void,
                &mut p_ogdn as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
                &mut w_i as *mut _ as *mut c_void,
                &mut pos_i as *mut _ as *mut c_void,
                &mut fmode_i as *mut _ as *mut c_void,
                &mut ctrl as *mut _ as *mut c_void,
                &mut neg_eig_i as *mut _ as *mut c_void,
                &mut min_ev_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.decode_evict_and_readout_d128.launch(
                    (params.nh_kv as u32, 4, 1),
                    (32, 4, 1),
                    0,
                    stream,
                    &mut gdn_args,
                )?;
            }
        }

        // 6. Base softmax attention (Sinks U Local Ring) + win_mid accumulation
        let mut p_qe = scratch.q_exp.ptr();
        let mut p_ob = scratch.o_base.ptr();
        let mut p_lb = scratch.lse_base.ptr();
        let mut wmin_i = params.win_min_d() as i32;
        let mut wobs_i = params.win_obs_window() as i32;
        let mut asc = params.attn_scale;
        let mut base_args: [*mut c_void; 18] = [
            &mut p_qe as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rp as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_ob as *mut _ as *mut c_void,
            &mut p_lb as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut wmin_i as *mut _ as *mut c_void,
            &mut wobs_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.decode_base_attn_winmid_d128.launch(
                (params.nh_kv as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut base_args,
            )?;
        }

        // 7. Paged global Split-KV FlashDecoding
        let mut p_op = scratch.o_part.ptr();
        let mut p_lp = scratch.lse_part.ptr();
        let mut nsp_i = ARK_GDN_DECODE_SPLITS as i32;
        let mut glob_args: [*mut c_void; 18] = [
            &mut p_qe as *mut _ as *mut c_void,
            &mut p_gkp as *mut _ as *mut c_void,
            &mut p_gvp as *mut _ as *mut c_void,
            &mut p_bt as *mut _ as *mut c_void,
            &mut p_kl as *mut _ as *mut c_void,
            &mut p_op as *mut _ as *mut c_void,
            &mut p_lp as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut nsp_i as *mut _ as *mut c_void,
            &mut kvbs_i as *mut _ as *mut c_void,
            &mut mbph_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.decode_global_split_d128.launch(
                (params.nh_kv as u32, ARK_GDN_DECODE_SPLITS as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut glob_args,
            )?;
        }

        // 8. Final exact LSE merge + partition-ratio GDN merge -> out_bf16
        let mut p_mb = weights.mass_proj_bias.ptr();
        let mut p_rms = weights.raw_mass_scale.ptr();
        let mut p_out = out_bf16;
        let mut merge_args: [*mut c_void; 18] = [
            &mut p_ob as *mut _ as *mut c_void,
            &mut p_lb as *mut _ as *mut c_void,
            &mut p_op as *mut _ as *mut c_void,
            &mut p_lp as *mut _ as *mut c_void,
            &mut p_ogdn as *mut _ as *mut c_void,
            &mut p_de as *mut _ as *mut c_void,
            &mut p_gr as *mut _ as *mut c_void,
            &mut p_mb as *mut _ as *mut c_void,
            &mut p_rms as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut nsp_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.decode_final_merge_d128.launch(
                (params.nh_q as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut merge_args,
            )
        }
    }

    /// Execute one Block-Exit Ark-GDN chunked prefill step (`1 <= rows <= scratch.max_chunk`).
    /// Exact step-by-step parity with `forward_ark_gdn_decode_d128`, supporting arbitrary `pos0 >= 0`.
    #[allow(clippy::too_many_arguments)]
    /// Execute one complete Block-Exit Ark-GDN chunked prefill pass (`rows <= scratch.max_chunk`).
    ///
    /// Precondition: caller must ensure `state.ensure_pool_blocks` has headroom for up to `rows`
    /// evicted tokens across all KV heads before launching.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ark_gdn_prefill_chunk_d128(
        &self,
        linear: &LinearKernels,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        x_norm: CuDevicePtr,   // [rows, H] BF16
        q_raw: CuDevicePtr,    // [rows, q_stride] BF16
        k_raw: CuDevicePtr,    // [rows, kv_stride] BF16
        v_raw: CuDevicePtr,    // [rows, kv_stride] BF16
        q_stride: usize,
        kv_stride: usize,
        q_norm_w: CuDevicePtr, // [128] BF16 (or 0)
        k_norm_w: CuDevicePtr, // [128] BF16 (or 0)
        out_bf16: CuDevicePtr, // [rows, nh_q * 128] BF16
        rows: usize,
        pos0: usize,
        force_mode: ArkGdnForceMode,
        threshold_scale: f32,
    ) -> Result<()> {
        self.forward_ark_gdn_prefill_chunk_d128_impl(
            linear,
            stream,
            params,
            weights,
            state,
            scratch,
            x_norm,
            q_raw,
            k_raw,
            v_raw,
            q_stride,
            kv_stride,
            q_norm_w,
            k_norm_w,
            out_bf16,
            rows,
            pos0,
            force_mode,
            threshold_scale,
            ark_tc_prefill_enabled(),
            ark_wy_prefill_enabled(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_ark_gdn_prefill_chunk_d128_impl(
        &self,
        linear: &LinearKernels,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        x_norm: CuDevicePtr,   // [rows, H] BF16
        q_raw: CuDevicePtr,    // [rows, q_stride] BF16
        k_raw: CuDevicePtr,    // [rows, kv_stride] BF16
        v_raw: CuDevicePtr,    // [rows, kv_stride] BF16
        q_stride: usize,
        kv_stride: usize,
        q_norm_w: CuDevicePtr, // [128] BF16 (or 0)
        k_norm_w: CuDevicePtr, // [128] BF16 (or 0)
        out_bf16: CuDevicePtr, // [rows, nh_q * 128] BF16
        rows: usize,
        pos0: usize,
        force_mode: ArkGdnForceMode,
        threshold_scale: f32,
        use_tc: bool,
        use_wy: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(rows <= scratch.max_chunk);
        debug_assert_eq!(params.head_dim, 128);
        if weights.router_mlp_rank != params.router_mlp_rank {
            return Err(invalid_arg("Ark-GDN weights.router_mlp_rank != params.router_mlp_rank"));
        }
        let skip_gdn = force_mode != ArkGdnForceMode::WindowOnly
            && params.min_evict_pos > 0
            && pos0 + rows <= params.min_evict_pos;

        // 1. Batched adapter projections on Tensor Cores (skip GDN LoRA on zero-tax short-ctx)
        if !skip_gdn {
            linear.linear_bf16(
                stream,
                x_norm,
                params.hidden_size,
                weights.lora_a_fused.ptr(),
                scratch.lora_mid.ptr(),
                params.lora_mid_stride(),
                rows,
                params.lora_mid_stride(),
                params.hidden_size,
                false,
            )?;
        }
        linear.linear_bf16(
            stream,
            x_norm,
            params.hidden_size,
            weights.gates_fused.ptr(),
            scratch.gates_raw.ptr(),
            params.gates_stride(),
            rows,
            params.gates_stride(),
            params.hidden_size,
            true,
        )?;

        // 2. Batched fused LoRA-B + residual add + q/k_norm_rec
        if !skip_gdn {
            self.launch_lora_b_add_norm_d128(
                stream, params, weights, scratch, q_raw, k_raw, v_raw, q_stride, kv_stride, rows,
            )?;
        }

        // 3. Batched QK-norm + RoPE
        self.qknorm_rope_d128(
            stream,
            q_raw,
            k_raw,
            v_raw,
            q_norm_w,
            k_norm_w,
            scratch.q_exp.ptr(),
            scratch.k_norope.ptr(),
            scratch.k_exp.ptr(),
            scratch.v_cur.ptr(),
            rows,
            params.nh_q,
            params.nh_kv,
            q_stride,
            kv_stride,
            pos0,
            0,
            params.rope_theta,
            params.rope_linear_factor,
            params.rms_norm_eps,
            params.add_one_norm,
            0,
        )?;

        let mut c_i = rows as i32;
        let mut hq_i = params.nh_q as i32;
        let mut hkv_i = params.nh_kv as i32;
        let mut gstr_i = params.gates_stride() as i32;
        let mut s_i = params.sink_tokens as i32;
        let mut w_i = params.local_window as i32;
        let mut bspan_i = params.block_span as i32;
        let mut wmin_i = params.win_min_d() as i32;
        let mut wobs_i = params.win_obs_window() as i32;
        let mut kvbs_i = state.kv_block_size as i32;
        let mut mbph_i = state.max_blocks_per_head as i32;
        let mut cap_i = state.cap_blocks as i32;
        let mut pos_i = pos0 as i32;
        let mut fmode_i = force_mode as i32;
        let mut thr_s = threshold_scale;
        let mut asc = params.attn_scale;

        let mut p_qe = scratch.q_exp.ptr();
        let mut p_kn = scratch.k_norope.ptr();
        let mut p_ke = scratch.k_exp.ptr();
        let mut p_vc = scratch.v_cur.ptr();
        let mut p_qr = scratch.q_r.ptr();
        let mut p_kr = scratch.k_r.ptr();
        let mut p_vr = scratch.v_r.ptr();
        let mut p_gr = scratch.gates_raw.ptr();

        let mut p_sk = state.sink_k.ptr();
        let mut p_sv = state.sink_v.ptr();
        let mut p_rke = state.ring_k_exp.ptr();
        let mut p_rv = state.ring_v.ptr();
        let mut p_rkr = state.ring_k_r.ptr();
        let mut p_rvr = state.ring_v_r.ptr();
        let mut p_rg = state.ring_g.ptr();
        let mut p_rbe = state.ring_beta.ptr();
        let mut p_rp = state.ring_pos.ptr();
        let mut p_rwm = state.ring_win_mid.ptr();
        let mut p_rps = state.ring_partial_score.ptr();

        let mut p_ob = scratch.o_base.ptr();
        let mut p_lb = scratch.lse_base.ptr();
        let mut p_ploc = scratch.p_loc_kv.ptr();

        // 4. Parallel base attention (Sinks U Local W) -> o_base, lse_base, p_loc_kv
        let mut base_args: [*mut c_void; 17] = [
            &mut p_qe as *mut _ as *mut c_void,
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_ob as *mut _ as *mut c_void,
            &mut p_lb as *mut _ as *mut c_void,
            &mut p_ploc as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_base_attn_d128.launch(
                (rows as u32, params.nh_kv as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut base_args,
            )?;
        }

        // 4b. Optional V3 layer-wise hidden-state novelty z-score across the chunk
        let mut p_hnov_out: CuDevicePtr = if params.router_hnov_scale > 0.0 {
            self.launch_hnov_zscore_bf16(stream, params, state, scratch, x_norm, rows, pos0, 0)?;
            scratch.hnov_r_out.ptr()
        } else {
            0
        };

        // 5. Deterministic win_mid + routing + block eviction to paged KV + d_eff_chunk
        let mut p_al = weights.a_log.ptr();
        let mut p_dt = weights.dt_bias.ptr();
        let mut p_bb = weights.b_proj_bias.ptr();
        let mut p_rb = weights.router_proj_bias.ptr();
        let mut p_rw = weights.router_stat_weights.ptr();
        let mut p_rt = weights.router_threshold.ptr();
        let mut p_ks = state.k_sum.ptr();
        let mut p_kns = state.knov_sum.ptr();
        let mut p_knq = state.knov_sq.ptr();
        let mut p_vns = state.vnorm_sum.ptr();
        let mut p_vnq = state.vnorm_sq.ptr();
        let mut p_rps_sum = state.rp_sum.ptr();
        let mut p_rps_sq = state.rp_sq.ptr();
        let mut p_wms = state.wmid_sum.ptr();
        let mut p_wmq = state.wmid_sq.ptr();
        let mut p_bls = state.blk_sum.ptr();
        let mut p_blq = state.blk_sq.ptr();
        let mut p_pkb = state.pending_keep_block.ptr();
        let mut p_de = state.d_eff.ptr();
        let mut p_gkp = state.global_k_pool.ptr();
        let mut p_gvp = state.global_v_pool.ptr();
        let mut p_bt = state.block_table.ptr();
        let mut p_kl = state.kv_lens.ptr();
        let mut p_nfb = state.next_free_block.ptr();
        let mut p_cwm = scratch.chunk_win_mid.ptr();
        let mut p_cp = scratch.chunk_partial.ptr();
        let mut p_cg = scratch.chunk_g.ptr();
        let mut p_cb = scratch.chunk_beta.ptr();
        let mut p_evk = scratch.ev_keep_chunk.ptr();
        let mut p_dec = scratch.d_eff_chunk.ptr();
        let mut p_gf = scratch.global_frontier.ptr();
        let mut rsem_z_i: i32 = if params.router_sem_zscore { 1 } else { 0 };
        let mut rsem_s = params.router_sem_scale;
        let mut min_ev_i = params.min_evict_pos as i32;
        let mut p_mlpb: CuDevicePtr = weights.router_mlp_b.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_pm: CuDevicePtr = weights.router_blk_prior_mean.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ps: CuDevicePtr = weights.router_blk_prior_std.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ptail = state.prev_blk_tail.ptr();
        let mut mlp_r_i = params.router_mlp_rank as i32;
        let mut mlp_off_i = params.router_mlp_offset() as i32;
        let mut prior_c_f = params.router_prior_count;
        let mut carry_f = params.router_block_carry;

        let mut route_args: [*mut c_void; 67] = [
            &mut p_kn as *mut _ as *mut c_void,
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_gr as *mut _ as *mut c_void,
            &mut p_ploc as *mut _ as *mut c_void,
            &mut p_al as *mut _ as *mut c_void,
            &mut p_dt as *mut _ as *mut c_void,
            &mut p_bb as *mut _ as *mut c_void,
            &mut p_rb as *mut _ as *mut c_void,
            &mut p_rw as *mut _ as *mut c_void,
            &mut p_rt as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_rps as *mut _ as *mut c_void,
            &mut p_ks as *mut _ as *mut c_void,
            &mut p_kns as *mut _ as *mut c_void,
            &mut p_knq as *mut _ as *mut c_void,
            &mut p_vns as *mut _ as *mut c_void,
            &mut p_vnq as *mut _ as *mut c_void,
            &mut p_rps_sum as *mut _ as *mut c_void,
            &mut p_rps_sq as *mut _ as *mut c_void,
            &mut p_hnov_out as *mut _ as *mut c_void,
            &mut p_wms as *mut _ as *mut c_void,
            &mut p_wmq as *mut _ as *mut c_void,
            &mut p_bls as *mut _ as *mut c_void,
            &mut p_blq as *mut _ as *mut c_void,
            &mut p_pkb as *mut _ as *mut c_void,
            &mut p_de as *mut _ as *mut c_void,
            &mut p_gkp as *mut _ as *mut c_void,
            &mut p_gvp as *mut _ as *mut c_void,
            &mut p_bt as *mut _ as *mut c_void,
            &mut p_kl as *mut _ as *mut c_void,
            &mut p_nfb as *mut _ as *mut c_void,
            &mut p_cwm as *mut _ as *mut c_void,
            &mut p_cp as *mut _ as *mut c_void,
            &mut p_cg as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_evk as *mut _ as *mut c_void,
            &mut p_dec as *mut _ as *mut c_void,
            &mut p_gf as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut gstr_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut bspan_i as *mut _ as *mut c_void,
            &mut wmin_i as *mut _ as *mut c_void,
            &mut wobs_i as *mut _ as *mut c_void,
            &mut kvbs_i as *mut _ as *mut c_void,
            &mut mbph_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut thr_s as *mut _ as *mut c_void,
            &mut rsem_z_i as *mut _ as *mut c_void,
            &mut rsem_s as *mut _ as *mut c_void,
            &mut min_ev_i as *mut _ as *mut c_void,
            &mut p_mlpb as *mut _ as *mut c_void,
            &mut p_pm as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_ptail as *mut _ as *mut c_void,
            &mut mlp_r_i as *mut _ as *mut c_void,
            &mut mlp_off_i as *mut _ as *mut c_void,
            &mut prior_c_f as *mut _ as *mut c_void,
            &mut carry_f as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_route_evict_d128.launch(
                (params.nh_kv as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut route_args,
            )?;
        }

        // 6. GDN chunk update + readout (Chunkwise Tensor-Core WY for rows >= 64, scalar fallback otherwise)
        let mut p_gs = weights.gdn_scale.ptr();
        let mut p_gst = state.gdn_state.ptr();
        let mut p_ogdn = scratch.o_gdn.ptr();
        let mut neg_eig_i: i32 = if params.allow_neg_eigval { 1 } else { 0 };
        let gdn_active = !skip_gdn
            && pos0 + rows > params.sink_tokens + params.local_window
            && (force_mode == ArkGdnForceMode::WindowOnly
                || params.min_evict_pos == 0
                || pos0 + rows > params.min_evict_pos + params.local_window);
        if gdn_active {
            let n_wy = (rows + 63) / 64;
            if use_wy && rows >= 64 && scratch.wy_n_chunks >= n_wy {
                self.launch_wy_gdn_prefill(
                    stream, params, weights, state, scratch, rows, pos0, force_mode,
                )?;
            } else {
                let mut gdn_args: [*mut c_void; 23] = [
                    &mut p_qr as *mut _ as *mut c_void,
                    &mut p_kr as *mut _ as *mut c_void,
                    &mut p_vr as *mut _ as *mut c_void,
                    &mut p_cg as *mut _ as *mut c_void,
                    &mut p_cb as *mut _ as *mut c_void,
                    &mut p_evk as *mut _ as *mut c_void,
                    &mut p_rkr as *mut _ as *mut c_void,
                    &mut p_rvr as *mut _ as *mut c_void,
                    &mut p_rg as *mut _ as *mut c_void,
                    &mut p_rbe as *mut _ as *mut c_void,
                    &mut p_gs as *mut _ as *mut c_void,
                    &mut p_gst as *mut _ as *mut c_void,
                    &mut p_dec as *mut _ as *mut c_void,
                    &mut p_ogdn as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                    &mut hq_i as *mut _ as *mut c_void,
                    &mut hkv_i as *mut _ as *mut c_void,
                    &mut s_i as *mut _ as *mut c_void,
                    &mut w_i as *mut _ as *mut c_void,
                    &mut pos_i as *mut _ as *mut c_void,
                    &mut fmode_i as *mut _ as *mut c_void,
                    &mut neg_eig_i as *mut _ as *mut c_void,
                    &mut min_ev_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.prefill_gdn_chunk_d128.launch(
                        (params.nh_kv as u32, 4, 1),
                        (32, 4, 1),
                        0,
                        stream,
                        &mut gdn_args,
                    )?;
                }
            }
        }

        // 7. Commit final sink + ring state
        let mut skip_gdn_i: i32 = if skip_gdn { 1 } else { 0 };
        let mut commit_args: [*mut c_void; 25] = [
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_kr as *mut _ as *mut c_void,
            &mut p_vr as *mut _ as *mut c_void,
            &mut p_cg as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_cwm as *mut _ as *mut c_void,
            &mut p_cp as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rkr as *mut _ as *mut c_void,
            &mut p_rvr as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rbe as *mut _ as *mut c_void,
            &mut p_rp as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_rps as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut skip_gdn_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_commit_ring_d128.launch(
                (params.nh_kv as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut commit_args,
            )?;
        }

        // 8. Paged global attention + LSE merge + partition-ratio GDN merge -> out_bf16
        let mut p_mb = weights.mass_proj_bias.ptr();
        let mut p_rms = weights.raw_mass_scale.ptr();
        let mut p_out = out_bf16;
        let mut merge_args: [*mut c_void; 21] = [
            &mut p_qe as *mut _ as *mut c_void,
            &mut p_gkp as *mut _ as *mut c_void,
            &mut p_gvp as *mut _ as *mut c_void,
            &mut p_bt as *mut _ as *mut c_void,
            &mut p_gf as *mut _ as *mut c_void,
            &mut p_ob as *mut _ as *mut c_void,
            &mut p_lb as *mut _ as *mut c_void,
            &mut p_ogdn as *mut _ as *mut c_void,
            &mut p_dec as *mut _ as *mut c_void,
            &mut p_gr as *mut _ as *mut c_void,
            &mut p_mb as *mut _ as *mut c_void,
            &mut p_rms as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut gstr_i as *mut _ as *mut c_void,
            &mut kvbs_i as *mut _ as *mut c_void,
            &mut mbph_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
        ];
        if use_tc {
            unsafe {
                self.prefill_global_merge_tc_d128.launch(
                    (((rows + 15) / 16) as u32, params.nh_q as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut merge_args,
                )
            }
        } else {
            unsafe {
                self.prefill_global_merge_d128.launch(
                    (((rows + 31) / 32) as u32, params.nh_q as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut merge_args,
                )
            }
        }
    }

    /// 3-stage Chunkwise Tensor-Core WY GDN prefill (`BT=64`) for `D=128` or `D=256`.
    #[allow(clippy::too_many_arguments)]
    fn launch_wy_gdn_prefill(
        &self,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        rows: usize,
        pos0: usize,
        force_mode: ArkGdnForceMode,
    ) -> Result<()> {
        let n_chunks = (rows + 63) / 64;
        debug_assert!(n_chunks > 0 && n_chunks <= scratch.wy_n_chunks);
        let is_d256 = params.head_dim == 256;
        let (f_prep, f_state, f_readout, v_tiles) = if is_d256 {
            (&self.wy_prep_d256, &self.wy_state_d256, &self.wy_readout_d256, 8u32)
        } else {
            (&self.wy_prep_d128, &self.wy_state_d128, &self.wy_readout_d128, 4u32)
        };

        let mut p_kr = scratch.k_r.ptr();
        let mut p_vr = scratch.v_r.ptr();
        let mut p_cg = scratch.chunk_g.ptr();
        let mut p_cb = scratch.chunk_beta.ptr();
        let mut p_evk = scratch.ev_keep_chunk.ptr();
        let mut p_rkr = state.ring_k_r.ptr();
        let mut p_rvr = state.ring_v_r.ptr();
        let mut p_rg = state.ring_g.ptr();
        let mut p_rbe = state.ring_beta.ptr();

        let mut p_khat = scratch.wy_k_hat.as_ref().expect("wy_k_hat").ptr();
        let mut p_kdec = scratch.wy_k_dec.as_ref().expect("wy_k_dec").ptr();
        let mut p_w = scratch.wy_w.as_ref().expect("wy_w").ptr();
        let mut p_u0 = scratch.wy_u0.as_ref().expect("wy_u0").ptr();
        let mut p_u = scratch.wy_u.as_ref().expect("wy_u").ptr();
        let mut p_gcum = scratch.wy_g_cum.as_ref().expect("wy_g_cum").ptr();
        let mut p_hchk = scratch.wy_h_chunks.as_ref().expect("wy_h_chunks").ptr();

        let mut c_i = rows as i32;
        let mut nchk_i = n_chunks as i32;
        let mut hq_i = params.nh_q as i32;
        let mut hkv_i = params.nh_kv as i32;
        let mut s_i = params.sink_tokens as i32;
        let mut w_i = params.local_window as i32;
        let mut pos_i = pos0 as i32;
        let mut neg_eig_i: i32 = if params.allow_neg_eigval { 1 } else { 0 };

        // Stage 1: parallel WY prep across all (N_chunks, nh_kv)
        let mut prep_args: [*mut c_void; 20] = [
            &mut p_kr as *mut _ as *mut c_void,
            &mut p_vr as *mut _ as *mut c_void,
            &mut p_cg as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_evk as *mut _ as *mut c_void,
            &mut p_rkr as *mut _ as *mut c_void,
            &mut p_rvr as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rbe as *mut _ as *mut c_void,
            &mut p_khat as *mut _ as *mut c_void,
            &mut p_kdec as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_u0 as *mut _ as *mut c_void,
            &mut p_gcum as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut neg_eig_i as *mut _ as *mut c_void,
        ];
        unsafe {
            f_prep.launch(
                (n_chunks as u32, params.nh_kv as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut prep_args,
            )?;
        }

        // Stage 2: chunkwise Tensor-Core state recurrence (D/32 V-slices x nh_kv)
        let want_readout = force_mode == ArkGdnForceMode::Learned;
        let mut p_gst_in = state.gdn_state.ptr();
        let mut p_gst_out = state.gdn_state.ptr();
        let mut p_hchk_arg: CuDevicePtr = if want_readout { p_hchk } else { 0 };
        let mut p_u_arg: CuDevicePtr = if want_readout { p_u } else { 0 };
        let mut state_args: [*mut c_void; 10] = [
            &mut p_kdec as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_u0 as *mut _ as *mut c_void,
            &mut p_gcum as *mut _ as *mut c_void,
            &mut p_gst_in as *mut _ as *mut c_void,
            &mut p_gst_out as *mut _ as *mut c_void,
            &mut p_hchk_arg as *mut _ as *mut c_void,
            &mut p_u_arg as *mut _ as *mut c_void,
            &mut nchk_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
        ];
        unsafe {
            f_state.launch(
                (params.nh_kv as u32, v_tiles, 1),
                (128, 1, 1),
                0,
                stream,
                &mut state_args,
            )?;
        }

        // Stage 3: 100%-parallel Tensor-Core query readout across all (N_chunks, nh_q)
        if want_readout {
            let mut p_qr = scratch.q_r.ptr();
            let mut p_gs = weights.gdn_scale.ptr();
            let mut p_dec = scratch.d_eff_chunk.ptr();
            let mut p_ogdn = scratch.o_gdn.ptr();
            let mut read_args: [*mut c_void; 11] = [
                &mut p_qr as *mut _ as *mut c_void,
                &mut p_khat as *mut _ as *mut c_void,
                &mut p_hchk as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
                &mut p_gcum as *mut _ as *mut c_void,
                &mut p_gs as *mut _ as *mut c_void,
                &mut p_dec as *mut _ as *mut c_void,
                &mut p_ogdn as *mut _ as *mut c_void,
                &mut c_i as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
            ];
            unsafe {
                f_readout.launch(
                    (n_chunks as u32, params.nh_q as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut read_args,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_lora_b_add_norm_d128(
        &self,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        scratch: &ArkGdnScratch,
        mut q_raw: CuDevicePtr,
        mut k_raw: CuDevicePtr,
        mut v_raw: CuDevicePtr,
        q_stride: usize,
        kv_stride: usize,
        rows: usize,
    ) -> Result<()> {
        let mut p_mid = scratch.lora_mid.ptr();
        let mut p_qb = weights.q_lora_b_t.ptr();
        let mut p_kb = weights.k_lora_b_t.ptr();
        let mut p_vb = weights.v_lora_b_t.ptr();
        let mut p_qnr = weights.q_norm_rec.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_knr = weights.k_norm_rec.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_qr = scratch.q_r.ptr();
        let mut p_kr = scratch.k_r.ptr();
        let mut p_vr = scratch.v_r.ptr();
        let mut r_i = rows as i32;
        let mut hq_i = params.nh_q as i32;
        let mut hkv_i = params.nh_kv as i32;
        let mut qs_i = q_stride as i32;
        let mut kvs_i = kv_stride as i32;
        let mut rq_i = params.r_q as i32;
        let mut rk_i = params.r_k as i32;
        let mut rv_i = params.r_v as i32;
        let mut eps = params.rms_norm_eps;
        let mut add1_i: i32 = if params.add_one_norm { 1 } else { 0 };
        let mut args: [*mut c_void; 22] = [
            &mut q_raw as *mut _ as *mut c_void,
            &mut k_raw as *mut _ as *mut c_void,
            &mut v_raw as *mut _ as *mut c_void,
            &mut p_mid as *mut _ as *mut c_void,
            &mut p_qb as *mut _ as *mut c_void,
            &mut p_kb as *mut _ as *mut c_void,
            &mut p_vb as *mut _ as *mut c_void,
            &mut p_qnr as *mut _ as *mut c_void,
            &mut p_knr as *mut _ as *mut c_void,
            &mut p_qr as *mut _ as *mut c_void,
            &mut p_kr as *mut _ as *mut c_void,
            &mut p_vr as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut kvs_i as *mut _ as *mut c_void,
            &mut rq_i as *mut _ as *mut c_void,
            &mut rk_i as *mut _ as *mut c_void,
            &mut rv_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut add1_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.lora_b_add_norm_d128.launch(
                (rows as u32, (params.nh_q + 2 * params.nh_kv) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hnov_zscore_bf16_i32(
        &self,
        stream: &Stream,
        params: &ArkGdnParams,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        mut x_norm: CuDevicePtr,
        mut rows_i32: i32,
        pos0: usize,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        let mut p_hs = state.h_sum.ptr();
        let mut p_hns = state.hnov_sum.ptr();
        let mut p_hnq = state.hnov_sq.ptr();
        let mut p_out = scratch.hnov_r_out.ptr();
        let mut h_i = params.hidden_size as i32;
        let mut s_i = params.sink_tokens as i32;
        let mut pos_i = pos0 as i32;
        let mut hnov_s = params.router_hnov_scale;
        let mut args: [*mut c_void; 11] = [
            &mut x_norm as *mut _ as *mut c_void,
            &mut p_hs as *mut _ as *mut c_void,
            &mut p_hns as *mut _ as *mut c_void,
            &mut p_hnq as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut rows_i32 as *mut _ as *mut c_void,
            &mut h_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut hnov_s as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hnov_zscore_bf16
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hnov_zscore_bf16(
        &self,
        stream: &Stream,
        params: &ArkGdnParams,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        x_norm: CuDevicePtr,
        rows: usize,
        pos0: usize,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        self.launch_hnov_zscore_bf16_i32(stream, params, state, scratch, x_norm, rows as i32, pos0, ctrl_ptr)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_qknorm_rope_d256(
        &self,
        stream: &Stream,
        params: &ArkGdnParams,
        mut q_raw: CuDevicePtr,
        mut k_raw: CuDevicePtr,
        mut v_raw: CuDevicePtr,
        mut q_norm_w: CuDevicePtr,
        mut k_norm_w: CuDevicePtr,
        mut mrope_pos: CuDevicePtr,
        mut q_exp_out: CuDevicePtr,
        mut k_norope_out: CuDevicePtr,
        mut k_exp_out: CuDevicePtr,
        mut v_out: CuDevicePtr,
        rows: usize,
        q_stride: usize,
        kv_stride: usize,
        pos0: usize,
        rope_delta: i32,
        mut ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        let mut r_i = rows as i32;
        let mut hq_i = params.nh_q as i32;
        let mut hkv_i = params.nh_kv as i32;
        let mut qs_i = q_stride as i32;
        let mut kvs_i = kv_stride as i32;
        let mut qhs_i: i32 = if params.attn_output_gate { 512 } else { 256 };
        let mut rdim_i = params.rotary_dim as i32;
        let mut pos_i = pos0 as i32;
        let mut rdelta_i = rope_delta;
        let mut mh_i = params.mrope_h as i32;
        let mut mw_i = params.mrope_w as i32;
        let mut theta = params.rope_theta;
        let mut lfac = params.rope_linear_factor;
        let mut eps = params.rms_norm_eps;
        let mut add1_i: i32 = if params.add_one_norm { 1 } else { 0 };
        let mut args: [*mut c_void; 26] = [
            &mut q_raw as *mut _ as *mut c_void,
            &mut k_raw as *mut _ as *mut c_void,
            &mut v_raw as *mut _ as *mut c_void,
            &mut q_norm_w as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut mrope_pos as *mut _ as *mut c_void,
            &mut q_exp_out as *mut _ as *mut c_void,
            &mut k_norope_out as *mut _ as *mut c_void,
            &mut k_exp_out as *mut _ as *mut c_void,
            &mut v_out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut kvs_i as *mut _ as *mut c_void,
            &mut qhs_i as *mut _ as *mut c_void,
            &mut rdim_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut rdelta_i as *mut _ as *mut c_void,
            &mut mh_i as *mut _ as *mut c_void,
            &mut mw_i as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
            &mut lfac as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut add1_i as *mut _ as *mut c_void,
            &mut ctrl_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qknorm_rope_d256.launch(
                (rows as u32, (params.nh_q + params.nh_kv) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_lora_b_add_norm_d256(
        &self,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        scratch: &ArkGdnScratch,
        mut q_raw: CuDevicePtr,
        mut k_raw: CuDevicePtr,
        mut v_raw: CuDevicePtr,
        mut q_r_out: CuDevicePtr,
        mut k_r_out: CuDevicePtr,
        mut v_r_out: CuDevicePtr,
        q_stride: usize,
        kv_stride: usize,
        rows: usize,
    ) -> Result<()> {
        let mut p_mid = scratch.lora_mid.ptr();
        let mut p_qb = weights.q_lora_b_t.ptr();
        let mut p_kb = weights.k_lora_b_t.ptr();
        let mut p_vb = weights.v_lora_b_t.ptr();
        let mut p_qnr = weights.q_norm_rec.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_knr = weights.k_norm_rec.as_ref().map_or(0, DeviceBuf::ptr);
        let mut r_i = rows as i32;
        let mut hq_i = params.nh_q as i32;
        let mut hkv_i = params.nh_kv as i32;
        let mut qs_i = q_stride as i32;
        let mut kvs_i = kv_stride as i32;
        let mut qhs_i: i32 = if params.attn_output_gate { 512 } else { 256 };
        let mut rq_i = params.r_q as i32;
        let mut rk_i = params.r_k as i32;
        let mut rv_i = params.r_v as i32;
        let mut eps = params.rms_norm_eps;
        // Exported q_norm_rec/k_norm_rec from ark-gdn already have (1 + w) folded in!
        let mut add1_i: i32 = 0;
        let mut args: [*mut c_void; 23] = [
            &mut q_raw as *mut _ as *mut c_void,
            &mut k_raw as *mut _ as *mut c_void,
            &mut v_raw as *mut _ as *mut c_void,
            &mut p_mid as *mut _ as *mut c_void,
            &mut p_qb as *mut _ as *mut c_void,
            &mut p_kb as *mut _ as *mut c_void,
            &mut p_vb as *mut _ as *mut c_void,
            &mut p_qnr as *mut _ as *mut c_void,
            &mut p_knr as *mut _ as *mut c_void,
            &mut q_r_out as *mut _ as *mut c_void,
            &mut k_r_out as *mut _ as *mut c_void,
            &mut v_r_out as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut qs_i as *mut _ as *mut c_void,
            &mut kvs_i as *mut _ as *mut c_void,
            &mut qhs_i as *mut _ as *mut c_void,
            &mut rq_i as *mut _ as *mut c_void,
            &mut rk_i as *mut _ as *mut c_void,
            &mut rv_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut add1_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.lora_b_add_norm_d256.launch(
                (rows as u32, (params.nh_q + 2 * params.nh_kv) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Execute one complete Block-Exit Ark-GDN single-token decode step for `head_dim == 256`
    /// (Ornith / Qwen3.5 / Gemma 3). Zero host-GPU syncs; CUDA-graph-ready via `ctrl_ptr` (`ctrl[0]=pos0`, `ctrl[5]=rope_delta`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ark_gdn_decode_d256(
        &self,
        linear: &LinearKernels,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        x_norm: CuDevicePtr,    // [1, H] BF16
        q_raw: CuDevicePtr,     // [1, q_stride] BF16 (qg_raw when attn_output_gate=true)
        k_raw: CuDevicePtr,     // [1, kv_stride] BF16
        v_raw: CuDevicePtr,     // [1, kv_stride] BF16
        q_stride: usize,
        kv_stride: usize,
        q_norm_w: CuDevicePtr,  // [256] BF16 (or 0)
        k_norm_w: CuDevicePtr,  // [256] BF16 (or 0)
        out_bf16: CuDevicePtr,  // [1, nh_q * 256] BF16
        pos0: usize,
        rope_delta: i32,
        force_mode: ArkGdnForceMode,
        threshold_scale: f32,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        self.forward_ark_gdn_decode_d256_ex(
            linear,
            stream,
            params,
            weights,
            state,
            scratch,
            x_norm,
            q_raw,
            k_raw,
            v_raw,
            q_stride,
            kv_stride,
            q_norm_w,
            k_norm_w,
            out_bf16,
            pos0,
            rope_delta,
            force_mode,
            threshold_scale,
            ctrl_ptr,
            None,
        )
    }

    /// Extended single-token decode (`D=256`) with optional `skip_gdn_override` for CUDA-graph
    /// callers that enforce graph recapture before `offset` reaches `min_evict_pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ark_gdn_decode_d256_ex(
        &self,
        linear: &LinearKernels,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        x_norm: CuDevicePtr,
        q_raw: CuDevicePtr,
        k_raw: CuDevicePtr,
        v_raw: CuDevicePtr,
        q_stride: usize,
        kv_stride: usize,
        q_norm_w: CuDevicePtr,
        k_norm_w: CuDevicePtr,
        out_bf16: CuDevicePtr,
        pos0: usize,
        rope_delta: i32,
        force_mode: ArkGdnForceMode,
        threshold_scale: f32,
        ctrl_ptr: CuDevicePtr,
        skip_gdn_override: Option<bool>,
    ) -> Result<()> {
        debug_assert_eq!(params.head_dim, 256);
        if weights.router_mlp_rank != params.router_mlp_rank {
            return Err(invalid_arg("Ark-GDN weights.router_mlp_rank != params.router_mlp_rank"));
        }
        let skip_gdn = skip_gdn_override.unwrap_or_else(|| {
            ctrl_ptr == 0
                && force_mode != ArkGdnForceMode::WindowOnly
                && params.min_evict_pos > 0
                && pos0 + 1 <= params.min_evict_pos
        });
        if !skip_gdn {
            linear.linear_bf16(
                stream,
                x_norm,
                params.hidden_size,
                weights.lora_a_fused.ptr(),
                scratch.lora_mid.ptr(),
                params.lora_mid_stride(),
                1,
                params.lora_mid_stride(),
                params.hidden_size,
                false,
            )?;
        }
        linear.linear_bf16(
            stream,
            x_norm,
            params.hidden_size,
            weights.gates_fused.ptr(),
            scratch.gates_raw.ptr(),
            params.gates_stride(),
            1,
            params.gates_stride(),
            params.hidden_size,
            true,
        )?;
        if !skip_gdn {
            self.launch_lora_b_add_norm_d256(
                stream,
                params,
                weights,
                scratch,
                q_raw,
                k_raw,
                v_raw,
                scratch.q_r.ptr(),
                scratch.k_r.ptr(),
                scratch.v_r.ptr(),
                q_stride,
                kv_stride,
                1,
            )?;
        }
        self.launch_qknorm_rope_d256(
            stream,
            params,
            q_raw,
            k_raw,
            v_raw,
            q_norm_w,
            k_norm_w,
            0,
            scratch.q_exp.ptr(),
            scratch.k_norope.ptr(),
            scratch.k_exp.ptr(),
            scratch.v_cur.ptr(),
            1,
            q_stride,
            kv_stride,
            pos0,
            rope_delta,
            ctrl_ptr,
        )?;

        let mut p_hnov_out: CuDevicePtr = if params.router_hnov_scale > 0.0 {
            self.launch_hnov_zscore_bf16(stream, params, state, scratch, x_norm, 1, pos0, ctrl_ptr)?;
            scratch.hnov_r_out.ptr()
        } else {
            0
        };

        let mut p_kn = scratch.k_norope.ptr();
        let mut p_ke = scratch.k_exp.ptr();
        let mut p_vc = scratch.v_cur.ptr();
        let mut p_kr = scratch.k_r.ptr();
        let mut p_vr = scratch.v_r.ptr();
        let mut p_gr = scratch.gates_raw.ptr();
        let mut p_al = weights.a_log.ptr();
        let mut p_dt = weights.dt_bias.ptr();
        let mut p_bb = weights.b_proj_bias.ptr();
        let mut p_rb = weights.router_proj_bias.ptr();
        let mut p_rw = weights.router_stat_weights.ptr();
        let mut p_rt = weights.router_threshold.ptr();

        let mut p_sk = state.sink_k.ptr();
        let mut p_sv = state.sink_v.ptr();
        let mut p_rke = state.ring_k_exp.ptr();
        let mut p_rv = state.ring_v.ptr();
        let mut p_rkr = state.ring_k_r.ptr();
        let mut p_rvr = state.ring_v_r.ptr();
        let mut p_rg = state.ring_g.ptr();
        let mut p_rbe = state.ring_beta.ptr();
        let mut p_rp = state.ring_pos.ptr();
        let mut p_rwm = state.ring_win_mid.ptr();
        let mut p_rps = state.ring_partial_score.ptr();

        let mut p_ks = state.k_sum.ptr();
        let mut p_kns = state.knov_sum.ptr();
        let mut p_knq = state.knov_sq.ptr();
        let mut p_vns = state.vnorm_sum.ptr();
        let mut p_vnq = state.vnorm_sq.ptr();
        let mut p_rps_sum = state.rp_sum.ptr();
        let mut p_rps_sq = state.rp_sq.ptr();
        let mut p_wms = state.wmid_sum.ptr();
        let mut p_wmq = state.wmid_sq.ptr();
        let mut p_bls = state.blk_sum.ptr();
        let mut p_blq = state.blk_sq.ptr();
        let mut p_pkb = state.pending_keep_block.ptr();
        let mut p_de = state.d_eff.ptr();

        let mut p_gkp = state.global_k_pool.ptr();
        let mut p_gvp = state.global_v_pool.ptr();
        let mut p_bt = state.block_table.ptr();
        let mut p_kl = state.kv_lens.ptr();
        let mut p_nfb = state.next_free_block.ptr();

        let mut p_ekr = scratch.ev_k_r.ptr();
        let mut p_evr = scratch.ev_v_r.ptr();
        let mut p_eg = scratch.ev_g.ptr();
        let mut p_eb = scratch.ev_beta.ptr();
        let mut p_ek = scratch.ev_keep.ptr();

        let mut hq_i = params.nh_q as i32;
        let mut hkv_i = params.nh_kv as i32;
        let mut s_i = params.sink_tokens as i32;
        let mut w_i = params.local_window as i32;
        let mut bspan_i = params.block_span as i32;
        let mut kvbs_i = state.kv_block_size as i32;
        let mut mbph_i = state.max_blocks_per_head as i32;
        let mut cap_i = state.cap_blocks as i32;
        let mut pos_i = pos0 as i32;
        let mut fmode_i = force_mode as i32;
        let mut thr_s = threshold_scale;
        let mut rsem_z_i: i32 = if params.router_sem_zscore { 1 } else { 0 };
        let mut rsem_s = params.router_sem_scale;
        let mut min_ev_i = params.min_evict_pos as i32;
        let mut ctrl = ctrl_ptr;
        let mut p_mlpb: CuDevicePtr = weights.router_mlp_b.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_pm: CuDevicePtr = weights.router_blk_prior_mean.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ps: CuDevicePtr = weights.router_blk_prior_std.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ptail = state.prev_blk_tail.ptr();
        let mut mlp_r_i = params.router_mlp_rank as i32;
        let mut mlp_off_i = params.router_mlp_offset() as i32;
        let mut prior_c_f = params.router_prior_count;
        let mut carry_f = params.router_block_carry;
        let mut skip_gdn_i: i32 = if skip_gdn { 1 } else { 0 };

        let mut route_args: [*mut c_void; 70] = [
            &mut p_kn as *mut _ as *mut c_void,
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_kr as *mut _ as *mut c_void,
            &mut p_vr as *mut _ as *mut c_void,
            &mut p_gr as *mut _ as *mut c_void,
            &mut p_al as *mut _ as *mut c_void,
            &mut p_dt as *mut _ as *mut c_void,
            &mut p_bb as *mut _ as *mut c_void,
            &mut p_rb as *mut _ as *mut c_void,
            &mut p_rw as *mut _ as *mut c_void,
            &mut p_rt as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rkr as *mut _ as *mut c_void,
            &mut p_rvr as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rbe as *mut _ as *mut c_void,
            &mut p_rp as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_rps as *mut _ as *mut c_void,
            &mut p_ks as *mut _ as *mut c_void,
            &mut p_kns as *mut _ as *mut c_void,
            &mut p_knq as *mut _ as *mut c_void,
            &mut p_vns as *mut _ as *mut c_void,
            &mut p_vnq as *mut _ as *mut c_void,
            &mut p_rps_sum as *mut _ as *mut c_void,
            &mut p_rps_sq as *mut _ as *mut c_void,
            &mut p_hnov_out as *mut _ as *mut c_void,
            &mut p_wms as *mut _ as *mut c_void,
            &mut p_wmq as *mut _ as *mut c_void,
            &mut p_bls as *mut _ as *mut c_void,
            &mut p_blq as *mut _ as *mut c_void,
            &mut p_pkb as *mut _ as *mut c_void,
            &mut p_de as *mut _ as *mut c_void,
            &mut p_gkp as *mut _ as *mut c_void,
            &mut p_gvp as *mut _ as *mut c_void,
            &mut p_bt as *mut _ as *mut c_void,
            &mut p_kl as *mut _ as *mut c_void,
            &mut p_nfb as *mut _ as *mut c_void,
            &mut p_ekr as *mut _ as *mut c_void,
            &mut p_evr as *mut _ as *mut c_void,
            &mut p_eg as *mut _ as *mut c_void,
            &mut p_eb as *mut _ as *mut c_void,
            &mut p_ek as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut bspan_i as *mut _ as *mut c_void,
            &mut kvbs_i as *mut _ as *mut c_void,
            &mut mbph_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut thr_s as *mut _ as *mut c_void,
            &mut rsem_z_i as *mut _ as *mut c_void,
            &mut rsem_s as *mut _ as *mut c_void,
            &mut min_ev_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
            &mut p_mlpb as *mut _ as *mut c_void,
            &mut p_pm as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_ptail as *mut _ as *mut c_void,
            &mut mlp_r_i as *mut _ as *mut c_void,
            &mut mlp_off_i as *mut _ as *mut c_void,
            &mut prior_c_f as *mut _ as *mut c_void,
            &mut carry_f as *mut _ as *mut c_void,
            &mut skip_gdn_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.decode_route_ring_d256.launch(
                (params.nh_kv as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut route_args,
            )?;
        }

        let mut p_qr = scratch.q_r.ptr();
        let mut p_gs = weights.gdn_scale.ptr();
        let mut p_gst = state.gdn_state.ptr();
        let mut p_ogdn = scratch.o_gdn.ptr();
        let mut neg_eig_i: i32 = if params.allow_neg_eigval { 1 } else { 0 };
        if !skip_gdn {
            let mut gdn_args: [*mut c_void; 19] = [
                &mut p_qr as *mut _ as *mut c_void,
                &mut p_ekr as *mut _ as *mut c_void,
                &mut p_evr as *mut _ as *mut c_void,
                &mut p_eg as *mut _ as *mut c_void,
                &mut p_eb as *mut _ as *mut c_void,
                &mut p_ek as *mut _ as *mut c_void,
                &mut p_gs as *mut _ as *mut c_void,
                &mut p_gst as *mut _ as *mut c_void,
                &mut p_de as *mut _ as *mut c_void,
                &mut p_ogdn as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
                &mut w_i as *mut _ as *mut c_void,
                &mut pos_i as *mut _ as *mut c_void,
                &mut fmode_i as *mut _ as *mut c_void,
                &mut ctrl as *mut _ as *mut c_void,
                &mut neg_eig_i as *mut _ as *mut c_void,
                &mut min_ev_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.decode_evict_and_readout_d256.launch(
                    (params.nh_kv as u32, 8, 1),
                    (32, 8, 1),
                    0,
                    stream,
                    &mut gdn_args,
                )?;
            }
        }

        let mut p_qe = scratch.q_exp.ptr();
        let mut p_ob = scratch.o_base.ptr();
        let mut p_lb = scratch.lse_base.ptr();
        let mut wmin_i = params.win_min_d() as i32;
        let mut wobs_i = params.win_obs_window() as i32;
        let mut asc = params.attn_scale;
        let mut base_args: [*mut c_void; 18] = [
            &mut p_qe as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rp as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_ob as *mut _ as *mut c_void,
            &mut p_lb as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut wmin_i as *mut _ as *mut c_void,
            &mut wobs_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.decode_base_attn_winmid_d256.launch(
                (params.nh_kv as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut base_args,
            )?;
        }

        let mut p_op = scratch.o_part.ptr();
        let mut p_lp = scratch.lse_part.ptr();
        let mut nsp_i = ARK_GDN_DECODE_SPLITS as i32;
        let mut glob_args: [*mut c_void; 18] = [
            &mut p_qe as *mut _ as *mut c_void,
            &mut p_gkp as *mut _ as *mut c_void,
            &mut p_gvp as *mut _ as *mut c_void,
            &mut p_bt as *mut _ as *mut c_void,
            &mut p_kl as *mut _ as *mut c_void,
            &mut p_op as *mut _ as *mut c_void,
            &mut p_lp as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut nsp_i as *mut _ as *mut c_void,
            &mut kvbs_i as *mut _ as *mut c_void,
            &mut mbph_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.decode_global_split_d256.launch(
                (1, params.nh_kv as u32, ARK_GDN_DECODE_SPLITS as u32),
                (128, 1, 1),
                0,
                stream,
                &mut glob_args,
            )?;
        }

        let mut p_mb = weights.mass_proj_bias.ptr();
        let mut p_rms = weights.raw_mass_scale.ptr();
        let mut p_qg: CuDevicePtr = if params.attn_output_gate { q_raw } else { 0 };
        let mut p_out = out_bf16;
        let mut merge_args: [*mut c_void; 19] = [
            &mut p_ob as *mut _ as *mut c_void,
            &mut p_lb as *mut _ as *mut c_void,
            &mut p_op as *mut _ as *mut c_void,
            &mut p_lp as *mut _ as *mut c_void,
            &mut p_ogdn as *mut _ as *mut c_void,
            &mut p_de as *mut _ as *mut c_void,
            &mut p_gr as *mut _ as *mut c_void,
            &mut p_mb as *mut _ as *mut c_void,
            &mut p_rms as *mut _ as *mut c_void,
            &mut p_qg as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut nsp_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.decode_final_merge_d256.launch(
                (params.nh_q as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut merge_args,
            )
        }
    }

    /// Execute one Block-Exit Ark-GDN chunked prefill step for `head_dim == 256` (`rows <= scratch.max_chunk`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ark_gdn_prefill_chunk_d256(
        &self,
        linear: &LinearKernels,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        x_norm: CuDevicePtr,
        q_raw: CuDevicePtr,
        k_raw: CuDevicePtr,
        v_raw: CuDevicePtr,
        q_stride: usize,
        kv_stride: usize,
        q_norm_w: CuDevicePtr,
        k_norm_w: CuDevicePtr,
        mrope_pos: CuDevicePtr,
        out_bf16: CuDevicePtr,
        rows: usize,
        pos0: usize,
        rope_delta: i32,
        force_mode: ArkGdnForceMode,
        threshold_scale: f32,
    ) -> Result<()> {
        let use_tc = ark_tc_prefill_enabled();
        let use_wy = ark_wy_prefill_enabled();
        self.forward_ark_gdn_prefill_chunk_d256_impl(
            linear,
            stream,
            params,
            weights,
            state,
            scratch,
            x_norm,
            q_raw,
            k_raw,
            v_raw,
            q_stride,
            kv_stride,
            q_norm_w,
            k_norm_w,
            mrope_pos,
            out_bf16,
            rows,
            pos0,
            rope_delta,
            force_mode,
            threshold_scale,
            use_tc,
            use_wy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_ark_gdn_prefill_chunk_d256_impl(
        &self,
        linear: &LinearKernels,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        x_norm: CuDevicePtr,
        q_raw: CuDevicePtr,
        k_raw: CuDevicePtr,
        v_raw: CuDevicePtr,
        q_stride: usize,
        kv_stride: usize,
        q_norm_w: CuDevicePtr,
        k_norm_w: CuDevicePtr,
        mrope_pos: CuDevicePtr,
        out_bf16: CuDevicePtr,
        rows: usize,
        pos0: usize,
        rope_delta: i32,
        force_mode: ArkGdnForceMode,
        threshold_scale: f32,
        use_tc: bool,
        use_wy: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(rows <= scratch.max_chunk);
        debug_assert_eq!(params.head_dim, 256);
        if weights.router_mlp_rank != params.router_mlp_rank {
            return Err(invalid_arg("Ark-GDN weights.router_mlp_rank != params.router_mlp_rank"));
        }
        let skip_gdn = force_mode != ArkGdnForceMode::WindowOnly
            && params.min_evict_pos > 0
            && pos0 + rows <= params.min_evict_pos;

        if !skip_gdn {
            linear.linear_bf16(
                stream,
                x_norm,
                params.hidden_size,
                weights.lora_a_fused.ptr(),
                scratch.lora_mid.ptr(),
                params.lora_mid_stride(),
                rows,
                params.lora_mid_stride(),
                params.hidden_size,
                false,
            )?;
        }
        linear.linear_bf16(
            stream,
            x_norm,
            params.hidden_size,
            weights.gates_fused.ptr(),
            scratch.gates_raw.ptr(),
            params.gates_stride(),
            rows,
            params.gates_stride(),
            params.hidden_size,
            true,
        )?;
        if !skip_gdn {
            self.launch_lora_b_add_norm_d256(
                stream,
                params,
                weights,
                scratch,
                q_raw,
                k_raw,
                v_raw,
                scratch.q_r.ptr(),
                scratch.k_r.ptr(),
                scratch.v_r.ptr(),
                q_stride,
                kv_stride,
                rows,
            )?;
        }
        self.launch_qknorm_rope_d256(
            stream,
            params,
            q_raw,
            k_raw,
            v_raw,
            q_norm_w,
            k_norm_w,
            mrope_pos,
            scratch.q_exp.ptr(),
            scratch.k_norope.ptr(),
            scratch.k_exp.ptr(),
            scratch.v_cur.ptr(),
            rows,
            q_stride,
            kv_stride,
            pos0,
            rope_delta,
            0,
        )?;

        let mut c_i = rows as i32;
        let mut span_stride_i = (params.local_window + scratch.max_chunk) as i32;
        let mut hq_i = params.nh_q as i32;
        let mut hkv_i = params.nh_kv as i32;
        let mut gstr_i = params.gates_stride() as i32;
        let mut qgs_i = q_stride as i32;
        let mut s_i = params.sink_tokens as i32;
        let mut w_i = params.local_window as i32;
        let mut bspan_i = params.block_span as i32;
        let mut wmin_i = params.win_min_d() as i32;
        let mut wobs_i = params.win_obs_window() as i32;
        let mut kvbs_i = state.kv_block_size as i32;
        let mut mbph_i = state.max_blocks_per_head as i32;
        let mut cap_i = state.cap_blocks as i32;
        let mut pos_i = pos0 as i32;
        let mut fmode_i = force_mode as i32;
        let mut thr_s = threshold_scale;
        let mut asc = params.attn_scale;
        let mut ro_i: i32 = 0;
        let mut ctrl: CuDevicePtr = 0;

        let mut p_qe = scratch.q_exp.ptr();
        let mut p_kn = scratch.k_norope.ptr();
        let mut p_ke = scratch.k_exp.ptr();
        let mut p_vc = scratch.v_cur.ptr();
        let mut p_qr = scratch.q_r.ptr();
        let mut p_kr = scratch.k_r.ptr();
        let mut p_vr = scratch.v_r.ptr();
        let mut p_gr = scratch.gates_raw.ptr();

        let mut p_sk = state.sink_k.ptr();
        let mut p_sv = state.sink_v.ptr();
        let mut p_rke = state.ring_k_exp.ptr();
        let mut p_rv = state.ring_v.ptr();
        let mut p_rkr = state.ring_k_r.ptr();
        let mut p_rvr = state.ring_v_r.ptr();
        let mut p_rg = state.ring_g.ptr();
        let mut p_rbe = state.ring_beta.ptr();
        let mut p_rp = state.ring_pos.ptr();
        let mut p_rwm = state.ring_win_mid.ptr();
        let mut p_rps = state.ring_partial_score.ptr();

        let mut p_ob = scratch.o_base.ptr();
        let mut p_lb = scratch.lse_base.ptr();
        let mut p_ploc = scratch.p_loc_kv.ptr();

        let mut base_args: [*mut c_void; 18] = [
            &mut p_qe as *mut _ as *mut c_void,
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_ob as *mut _ as *mut c_void,
            &mut p_lb as *mut _ as *mut c_void,
            &mut p_ploc as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_base_attn_d256.launch(
                (rows as u32, params.nh_kv as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut base_args,
            )?;
        }

        let mut p_hnov_out: CuDevicePtr = if params.router_hnov_scale > 0.0 {
            self.launch_hnov_zscore_bf16(stream, params, state, scratch, x_norm, rows, pos0, 0)?;
            scratch.hnov_r_out.ptr()
        } else {
            0
        };

        let mut p_al = weights.a_log.ptr();
        let mut p_dt = weights.dt_bias.ptr();
        let mut p_bb = weights.b_proj_bias.ptr();
        let mut p_rb = weights.router_proj_bias.ptr();
        let mut p_rw = weights.router_stat_weights.ptr();
        let mut p_rt = weights.router_threshold.ptr();
        let mut p_ks = state.k_sum.ptr();
        let mut p_kns = state.knov_sum.ptr();
        let mut p_knq = state.knov_sq.ptr();
        let mut p_vns = state.vnorm_sum.ptr();
        let mut p_vnq = state.vnorm_sq.ptr();
        let mut p_rps_sum = state.rp_sum.ptr();
        let mut p_rps_sq = state.rp_sq.ptr();
        let mut p_wms = state.wmid_sum.ptr();
        let mut p_wmq = state.wmid_sq.ptr();
        let mut p_bls = state.blk_sum.ptr();
        let mut p_blq = state.blk_sq.ptr();
        let mut p_pkb = state.pending_keep_block.ptr();
        let mut p_de = state.d_eff.ptr();
        let mut p_gkp = state.global_k_pool.ptr();
        let mut p_gvp = state.global_v_pool.ptr();
        let mut p_bt = state.block_table.ptr();
        let mut p_kl = state.kv_lens.ptr();
        let mut p_nfb = state.next_free_block.ptr();
        let mut p_cwm = scratch.chunk_win_mid.ptr();
        let mut p_cp = scratch.chunk_partial.ptr();
        let mut p_cg = scratch.chunk_g.ptr();
        let mut p_cb = scratch.chunk_beta.ptr();
        let mut p_evk = scratch.ev_keep_chunk.ptr();
        let mut p_dec = scratch.d_eff_chunk.ptr();
        let mut p_gf = scratch.global_frontier.ptr();
        let mut rsem_z_i: i32 = if params.router_sem_zscore { 1 } else { 0 };
        let mut rsem_s = params.router_sem_scale;
        let mut min_ev_i = params.min_evict_pos as i32;
        let mut p_mlpb: CuDevicePtr = weights.router_mlp_b.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_pm: CuDevicePtr = weights.router_blk_prior_mean.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ps: CuDevicePtr = weights.router_blk_prior_std.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ptail = state.prev_blk_tail.ptr();
        let mut mlp_r_i = params.router_mlp_rank as i32;
        let mut mlp_off_i = params.router_mlp_offset() as i32;
        let mut prior_c_f = params.router_prior_count;
        let mut carry_f = params.router_block_carry;

        let mut route_args: [*mut c_void; 70] = [
            &mut p_kn as *mut _ as *mut c_void,
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_gr as *mut _ as *mut c_void,
            &mut p_ploc as *mut _ as *mut c_void,
            &mut p_al as *mut _ as *mut c_void,
            &mut p_dt as *mut _ as *mut c_void,
            &mut p_bb as *mut _ as *mut c_void,
            &mut p_rb as *mut _ as *mut c_void,
            &mut p_rw as *mut _ as *mut c_void,
            &mut p_rt as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_rps as *mut _ as *mut c_void,
            &mut p_ks as *mut _ as *mut c_void,
            &mut p_kns as *mut _ as *mut c_void,
            &mut p_knq as *mut _ as *mut c_void,
            &mut p_vns as *mut _ as *mut c_void,
            &mut p_vnq as *mut _ as *mut c_void,
            &mut p_rps_sum as *mut _ as *mut c_void,
            &mut p_rps_sq as *mut _ as *mut c_void,
            &mut p_hnov_out as *mut _ as *mut c_void,
            &mut p_wms as *mut _ as *mut c_void,
            &mut p_wmq as *mut _ as *mut c_void,
            &mut p_bls as *mut _ as *mut c_void,
            &mut p_blq as *mut _ as *mut c_void,
            &mut p_pkb as *mut _ as *mut c_void,
            &mut p_de as *mut _ as *mut c_void,
            &mut p_gkp as *mut _ as *mut c_void,
            &mut p_gvp as *mut _ as *mut c_void,
            &mut p_bt as *mut _ as *mut c_void,
            &mut p_kl as *mut _ as *mut c_void,
            &mut p_nfb as *mut _ as *mut c_void,
            &mut p_cwm as *mut _ as *mut c_void,
            &mut p_cp as *mut _ as *mut c_void,
            &mut p_cg as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_evk as *mut _ as *mut c_void,
            &mut p_dec as *mut _ as *mut c_void,
            &mut p_gf as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut span_stride_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut gstr_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut bspan_i as *mut _ as *mut c_void,
            &mut wmin_i as *mut _ as *mut c_void,
            &mut wobs_i as *mut _ as *mut c_void,
            &mut kvbs_i as *mut _ as *mut c_void,
            &mut mbph_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut thr_s as *mut _ as *mut c_void,
            &mut rsem_z_i as *mut _ as *mut c_void,
            &mut rsem_s as *mut _ as *mut c_void,
            &mut min_ev_i as *mut _ as *mut c_void,
            &mut ro_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
            &mut p_mlpb as *mut _ as *mut c_void,
            &mut p_pm as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_ptail as *mut _ as *mut c_void,
            &mut mlp_r_i as *mut _ as *mut c_void,
            &mut mlp_off_i as *mut _ as *mut c_void,
            &mut prior_c_f as *mut _ as *mut c_void,
            &mut carry_f as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_route_evict_d256.launch(
                (params.nh_kv as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut route_args,
            )?;
        }

        let mut p_gs = weights.gdn_scale.ptr();
        let mut p_gst_in = state.gdn_state.ptr();
        let mut p_gst_out = state.gdn_state.ptr();
        let mut p_ogdn = scratch.o_gdn.ptr();
        let mut neg_eig_i: i32 = if params.allow_neg_eigval { 1 } else { 0 };
        let gdn_active = !skip_gdn
            && pos0 + rows > params.sink_tokens + params.local_window
            && (force_mode == ArkGdnForceMode::WindowOnly
                || params.min_evict_pos == 0
                || pos0 + rows > params.min_evict_pos + params.local_window);
        if gdn_active {
            let n_wy = (rows + 63) / 64;
            if use_wy && rows >= 64 && scratch.wy_n_chunks >= n_wy {
                self.launch_wy_gdn_prefill(
                    stream, params, weights, state, scratch, rows, pos0, force_mode,
                )?;
            } else {
                let mut gdn_args: [*mut c_void; 25] = [
                    &mut p_qr as *mut _ as *mut c_void,
                    &mut p_kr as *mut _ as *mut c_void,
                    &mut p_vr as *mut _ as *mut c_void,
                    &mut p_cg as *mut _ as *mut c_void,
                    &mut p_cb as *mut _ as *mut c_void,
                    &mut p_evk as *mut _ as *mut c_void,
                    &mut p_rkr as *mut _ as *mut c_void,
                    &mut p_rvr as *mut _ as *mut c_void,
                    &mut p_rg as *mut _ as *mut c_void,
                    &mut p_rbe as *mut _ as *mut c_void,
                    &mut p_gs as *mut _ as *mut c_void,
                    &mut p_gst_in as *mut _ as *mut c_void,
                    &mut p_gst_out as *mut _ as *mut c_void,
                    &mut p_dec as *mut _ as *mut c_void,
                    &mut p_ogdn as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                    &mut hq_i as *mut _ as *mut c_void,
                    &mut hkv_i as *mut _ as *mut c_void,
                    &mut s_i as *mut _ as *mut c_void,
                    &mut w_i as *mut _ as *mut c_void,
                    &mut pos_i as *mut _ as *mut c_void,
                    &mut fmode_i as *mut _ as *mut c_void,
                    &mut ctrl as *mut _ as *mut c_void,
                    &mut neg_eig_i as *mut _ as *mut c_void,
                    &mut min_ev_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.prefill_gdn_chunk_d256.launch(
                        (params.nh_kv as u32, 8, 1),
                        (32, 8, 1),
                        0,
                        stream,
                        &mut gdn_args,
                    )?;
                }
            }
        }

        let mut skip_gdn_i: i32 = if skip_gdn { 1 } else { 0 };
        let mut commit_args: [*mut c_void; 27] = [
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_kr as *mut _ as *mut c_void,
            &mut p_vr as *mut _ as *mut c_void,
            &mut p_cg as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_cwm as *mut _ as *mut c_void,
            &mut p_cp as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rkr as *mut _ as *mut c_void,
            &mut p_rvr as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rbe as *mut _ as *mut c_void,
            &mut p_rp as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_rps as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut span_stride_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
            &mut skip_gdn_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_commit_ring_d256.launch(
                (params.nh_kv as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut commit_args,
            )?;
        }

        let mut p_mb = weights.mass_proj_bias.ptr();
        let mut p_rms = weights.raw_mass_scale.ptr();
        let mut p_qg: CuDevicePtr = if params.attn_output_gate { q_raw } else { 0 };
        let mut p_out = out_bf16;
        if use_tc {
            let mut tc_args: [*mut c_void; 23] = [
                &mut p_qe as *mut _ as *mut c_void,
                &mut p_gkp as *mut _ as *mut c_void,
                &mut p_gvp as *mut _ as *mut c_void,
                &mut p_bt as *mut _ as *mut c_void,
                &mut p_gf as *mut _ as *mut c_void,
                &mut p_ob as *mut _ as *mut c_void,
                &mut p_lb as *mut _ as *mut c_void,
                &mut p_ogdn as *mut _ as *mut c_void,
                &mut p_dec as *mut _ as *mut c_void,
                &mut p_gr as *mut _ as *mut c_void,
                &mut p_mb as *mut _ as *mut c_void,
                &mut p_rms as *mut _ as *mut c_void,
                &mut p_qg as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut c_i as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
                &mut gstr_i as *mut _ as *mut c_void,
                &mut qgs_i as *mut _ as *mut c_void,
                &mut kvbs_i as *mut _ as *mut c_void,
                &mut mbph_i as *mut _ as *mut c_void,
                &mut fmode_i as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
            ];
            unsafe {
                self.prefill_global_merge_tc_d256.launch(
                    (((rows + 15) / 16) as u32, params.nh_q as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut tc_args,
                )
            }
        } else {
            let mut p_null: CuDevicePtr = 0;
            let mut merge_args: [*mut c_void; 33] = [
                &mut p_qe as *mut _ as *mut c_void,
                &mut p_gkp as *mut _ as *mut c_void,
                &mut p_gvp as *mut _ as *mut c_void,
                &mut p_bt as *mut _ as *mut c_void,
                &mut p_gf as *mut _ as *mut c_void,
                &mut p_ob as *mut _ as *mut c_void,
                &mut p_lb as *mut _ as *mut c_void,
                &mut p_ogdn as *mut _ as *mut c_void,
                &mut p_dec as *mut _ as *mut c_void,
                &mut p_gr as *mut _ as *mut c_void,
                &mut p_mb as *mut _ as *mut c_void,
                &mut p_rms as *mut _ as *mut c_void,
                &mut p_qg as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut c_i as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
                &mut gstr_i as *mut _ as *mut c_void,
                &mut qgs_i as *mut _ as *mut c_void,
                &mut kvbs_i as *mut _ as *mut c_void,
                &mut mbph_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
                &mut w_i as *mut _ as *mut c_void,
                &mut pos_i as *mut _ as *mut c_void,
                &mut fmode_i as *mut _ as *mut c_void,
                &mut ro_i as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut ctrl as *mut _ as *mut c_void,
            ];
            unsafe {
                self.prefill_global_merge_d256.launch(
                    (((rows + 15) / 16) as u32, params.nh_q as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut merge_args,
                )
            }
        }
    }

    /// Read-only speculative verify (`1 <= rows <= vbufs.max_verify`) for DFlash / DFlash2 on `D=256`.
    /// Produces exact causal outputs without mutating ANY persistent `ArkGdnLayerState`, while staging
    /// `vbufs` so `commit_ark_gdn_verify_d256` can advance `accept_len` tokens in 4 lightweight kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ark_gdn_verify_d256(
        &self,
        linear: &LinearKernels,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        vbufs: &ArkGdnVerifyBufs,
        x_norm: CuDevicePtr,
        q_raw: CuDevicePtr,
        k_raw: CuDevicePtr,
        v_raw: CuDevicePtr,
        q_stride: usize,
        kv_stride: usize,
        q_norm_w: CuDevicePtr,
        k_norm_w: CuDevicePtr,
        out_bf16: CuDevicePtr,
        rows: usize,
        pos0: usize,
        rope_delta: i32,
        force_mode: ArkGdnForceMode,
        threshold_scale: f32,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(rows <= vbufs.max_verify && rows <= scratch.max_chunk);
        debug_assert_eq!(params.head_dim, 256);
        if weights.router_mlp_rank != params.router_mlp_rank {
            return Err(invalid_arg("Ark-GDN weights.router_mlp_rank != params.router_mlp_rank"));
        }

        // Save x_norm for commit_verify h_nov (async D2D, ~64 KiB -> <0.5 us)
        if params.router_hnov_scale > 0.0 {
            stream.dtod_async(vbufs.x_norm.ptr(), x_norm, rows * params.hidden_size * 2)?;
        }

        linear.linear_bf16(
            stream,
            x_norm,
            params.hidden_size,
            weights.lora_a_fused.ptr(),
            scratch.lora_mid.ptr(),
            params.lora_mid_stride(),
            rows,
            params.lora_mid_stride(),
            params.hidden_size,
            false,
        )?;
        linear.linear_bf16(
            stream,
            x_norm,
            params.hidden_size,
            weights.gates_fused.ptr(),
            vbufs.gates_raw.ptr(),
            params.gates_stride(),
            rows,
            params.gates_stride(),
            params.hidden_size,
            true,
        )?;
        self.launch_lora_b_add_norm_d256(
            stream,
            params,
            weights,
            scratch,
            q_raw,
            k_raw,
            v_raw,
            scratch.q_r.ptr(),
            vbufs.k_r.ptr(),
            vbufs.v_r.ptr(),
            q_stride,
            kv_stride,
            rows,
        )?;
        self.launch_qknorm_rope_d256(
            stream,
            params,
            q_raw,
            k_raw,
            v_raw,
            q_norm_w,
            k_norm_w,
            0,
            scratch.q_exp.ptr(),
            vbufs.k_norope.ptr(),
            vbufs.k_exp.ptr(),
            vbufs.v_cur.ptr(),
            rows,
            q_stride,
            kv_stride,
            pos0,
            rope_delta,
            ctrl_ptr,
        )?;

        let mut c_i = rows as i32;
        let mut span_stride_i = (params.local_window + scratch.max_chunk) as i32;
        let mut hq_i = params.nh_q as i32;
        let mut hkv_i = params.nh_kv as i32;
        let mut gstr_i = params.gates_stride() as i32;
        let mut qgs_i = q_stride as i32;
        let mut s_i = params.sink_tokens as i32;
        let mut w_i = params.local_window as i32;
        let mut bspan_i = params.block_span as i32;
        let mut wmin_i = params.win_min_d() as i32;
        let mut wobs_i = params.win_obs_window() as i32;
        let mut kvbs_i = state.kv_block_size as i32;
        let mut mbph_i = state.max_blocks_per_head as i32;
        let mut cap_i = state.cap_blocks as i32;
        let mut pos_i = pos0 as i32;
        let mut fmode_i = force_mode as i32;
        let mut thr_s = threshold_scale;
        let mut asc = params.attn_scale;
        let mut ro_i: i32 = 1;
        let mut ctrl = ctrl_ptr;

        let mut p_qe = scratch.q_exp.ptr();
        let mut p_kn = vbufs.k_norope.ptr();
        let mut p_ke = vbufs.k_exp.ptr();
        let mut p_vc = vbufs.v_cur.ptr();
        let mut p_qr = scratch.q_r.ptr();
        let mut p_kr = vbufs.k_r.ptr();
        let mut p_vr = vbufs.v_r.ptr();
        let mut p_gr = vbufs.gates_raw.ptr();

        let mut p_sk = state.sink_k.ptr();
        let mut p_sv = state.sink_v.ptr();
        let mut p_rke = state.ring_k_exp.ptr();
        let mut p_rv = state.ring_v.ptr();
        let mut p_rkr = state.ring_k_r.ptr();
        let mut p_rvr = state.ring_v_r.ptr();
        let mut p_rg = state.ring_g.ptr();
        let mut p_rbe = state.ring_beta.ptr();
        let mut p_rwm = state.ring_win_mid.ptr();
        let mut p_rps = state.ring_partial_score.ptr();

        let mut p_ob = scratch.o_base.ptr();
        let mut p_lb = scratch.lse_base.ptr();
        let mut p_ploc = vbufs.p_loc_kv.ptr();

        let mut base_args: [*mut c_void; 18] = [
            &mut p_qe as *mut _ as *mut c_void,
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_ob as *mut _ as *mut c_void,
            &mut p_lb as *mut _ as *mut c_void,
            &mut p_ploc as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_base_attn_d256.launch(
                (rows as u32, params.nh_kv as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut base_args,
            )?;
        }

        // Read-only route & eviction decisions (does not mutate persistent moments, ring, or global KV)
        let mut p_hnov_null: CuDevicePtr = 0;
        let mut p_al = weights.a_log.ptr();
        let mut p_dt = weights.dt_bias.ptr();
        let mut p_bb = weights.b_proj_bias.ptr();
        let mut p_rb = weights.router_proj_bias.ptr();
        let mut p_rw = weights.router_stat_weights.ptr();
        let mut p_rt = weights.router_threshold.ptr();
        let mut p_ks = state.k_sum.ptr();
        let mut p_kns = state.knov_sum.ptr();
        let mut p_knq = state.knov_sq.ptr();
        let mut p_vns = state.vnorm_sum.ptr();
        let mut p_vnq = state.vnorm_sq.ptr();
        let mut p_rps_sum = state.rp_sum.ptr();
        let mut p_rps_sq = state.rp_sq.ptr();
        let mut p_wms = state.wmid_sum.ptr();
        let mut p_wmq = state.wmid_sq.ptr();
        let mut p_bls = state.blk_sum.ptr();
        let mut p_blq = state.blk_sq.ptr();
        let mut p_pkb = state.pending_keep_block.ptr();
        let mut p_de = state.d_eff.ptr();
        let mut p_gkp = state.global_k_pool.ptr();
        let mut p_gvp = state.global_v_pool.ptr();
        let mut p_bt = state.block_table.ptr();
        let mut p_kl = state.kv_lens.ptr();
        let mut p_nfb = state.next_free_block.ptr();
        let mut p_cwm = scratch.chunk_win_mid.ptr();
        let mut p_cp = scratch.chunk_partial.ptr();
        let mut p_cg = scratch.chunk_g.ptr();
        let mut p_cb = scratch.chunk_beta.ptr();
        let mut p_evk = scratch.ev_keep_chunk.ptr();
        let mut p_dec = scratch.d_eff_chunk.ptr();
        let mut p_gf = scratch.global_frontier.ptr();
        let mut rsem_z_i: i32 = if params.router_sem_zscore { 1 } else { 0 };
        let mut rsem_s = params.router_sem_scale;
        let mut min_ev_i = params.min_evict_pos as i32;
        let mut p_mlpb: CuDevicePtr = weights.router_mlp_b.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_pm: CuDevicePtr = weights.router_blk_prior_mean.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ps: CuDevicePtr = weights.router_blk_prior_std.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ptail = state.prev_blk_tail.ptr();
        let mut mlp_r_i = params.router_mlp_rank as i32;
        let mut mlp_off_i = params.router_mlp_offset() as i32;
        let mut prior_c_f = params.router_prior_count;
        let mut carry_f = params.router_block_carry;

        let mut route_args: [*mut c_void; 70] = [
            &mut p_kn as *mut _ as *mut c_void,
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_gr as *mut _ as *mut c_void,
            &mut p_ploc as *mut _ as *mut c_void,
            &mut p_al as *mut _ as *mut c_void,
            &mut p_dt as *mut _ as *mut c_void,
            &mut p_bb as *mut _ as *mut c_void,
            &mut p_rb as *mut _ as *mut c_void,
            &mut p_rw as *mut _ as *mut c_void,
            &mut p_rt as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_rps as *mut _ as *mut c_void,
            &mut p_ks as *mut _ as *mut c_void,
            &mut p_kns as *mut _ as *mut c_void,
            &mut p_knq as *mut _ as *mut c_void,
            &mut p_vns as *mut _ as *mut c_void,
            &mut p_vnq as *mut _ as *mut c_void,
            &mut p_rps_sum as *mut _ as *mut c_void,
            &mut p_rps_sq as *mut _ as *mut c_void,
            &mut p_hnov_null as *mut _ as *mut c_void,
            &mut p_wms as *mut _ as *mut c_void,
            &mut p_wmq as *mut _ as *mut c_void,
            &mut p_bls as *mut _ as *mut c_void,
            &mut p_blq as *mut _ as *mut c_void,
            &mut p_pkb as *mut _ as *mut c_void,
            &mut p_de as *mut _ as *mut c_void,
            &mut p_gkp as *mut _ as *mut c_void,
            &mut p_gvp as *mut _ as *mut c_void,
            &mut p_bt as *mut _ as *mut c_void,
            &mut p_kl as *mut _ as *mut c_void,
            &mut p_nfb as *mut _ as *mut c_void,
            &mut p_cwm as *mut _ as *mut c_void,
            &mut p_cp as *mut _ as *mut c_void,
            &mut p_cg as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_evk as *mut _ as *mut c_void,
            &mut p_dec as *mut _ as *mut c_void,
            &mut p_gf as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut span_stride_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut gstr_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut bspan_i as *mut _ as *mut c_void,
            &mut wmin_i as *mut _ as *mut c_void,
            &mut wobs_i as *mut _ as *mut c_void,
            &mut kvbs_i as *mut _ as *mut c_void,
            &mut mbph_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut thr_s as *mut _ as *mut c_void,
            &mut rsem_z_i as *mut _ as *mut c_void,
            &mut rsem_s as *mut _ as *mut c_void,
            &mut min_ev_i as *mut _ as *mut c_void,
            &mut ro_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
            &mut p_mlpb as *mut _ as *mut c_void,
            &mut p_pm as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_ptail as *mut _ as *mut c_void,
            &mut mlp_r_i as *mut _ as *mut c_void,
            &mut mlp_off_i as *mut _ as *mut c_void,
            &mut prior_c_f as *mut _ as *mut c_void,
            &mut carry_f as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_route_evict_d256.launch(
                (params.nh_kv as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut route_args,
            )?;
        }

        // Read-only register-resident GDN verify (`gdn_state_out = 0` leaves committed state untouched!)
        let mut p_gs = weights.gdn_scale.ptr();
        let mut p_gst_in = state.gdn_state.ptr();
        let mut p_gst_out: CuDevicePtr = 0;
        let mut p_ogdn = scratch.o_gdn.ptr();
        let mut neg_eig_i: i32 = if params.allow_neg_eigval { 1 } else { 0 };
        let mut gdn_args: [*mut c_void; 25] = [
            &mut p_qr as *mut _ as *mut c_void,
            &mut p_kr as *mut _ as *mut c_void,
            &mut p_vr as *mut _ as *mut c_void,
            &mut p_cg as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_evk as *mut _ as *mut c_void,
            &mut p_rkr as *mut _ as *mut c_void,
            &mut p_rvr as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rbe as *mut _ as *mut c_void,
            &mut p_gs as *mut _ as *mut c_void,
            &mut p_gst_in as *mut _ as *mut c_void,
            &mut p_gst_out as *mut _ as *mut c_void,
            &mut p_dec as *mut _ as *mut c_void,
            &mut p_ogdn as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
            &mut neg_eig_i as *mut _ as *mut c_void,
            &mut min_ev_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_gdn_chunk_d256.launch(
                (params.nh_kv as u32, 8, 1),
                (32, 8, 1),
                0,
                stream,
                &mut gdn_args,
            )?;
        }

        // Global merge (attending to committed global_kv + any newly-promoted verify keys in ring!)
        let mut p_mb = weights.mass_proj_bias.ptr();
        let mut p_rms = weights.raw_mass_scale.ptr();
        let mut p_qg: CuDevicePtr = if params.attn_output_gate { q_raw } else { 0 };
        let mut p_out = out_bf16;
        if rows <= scratch.part_rows {
            // Split-K FlashDecoding across all verify rows co-scheduled on the same (hkv, split) for L2 reuse.
            let mut p_op = scratch.o_part.ptr();
            let mut p_lp = scratch.lse_part.ptr();
            let mut nsp_i = ARK_GDN_DECODE_SPLITS as i32;
            let mut glob_args: [*mut c_void; 18] = [
                &mut p_qe as *mut _ as *mut c_void,
                &mut p_gkp as *mut _ as *mut c_void,
                &mut p_gvp as *mut _ as *mut c_void,
                &mut p_bt as *mut _ as *mut c_void,
                &mut p_kl as *mut _ as *mut c_void,
                &mut p_op as *mut _ as *mut c_void,
                &mut p_lp as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
                &mut nsp_i as *mut _ as *mut c_void,
                &mut kvbs_i as *mut _ as *mut c_void,
                &mut mbph_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
                &mut w_i as *mut _ as *mut c_void,
                &mut pos_i as *mut _ as *mut c_void,
                &mut fmode_i as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut ctrl as *mut _ as *mut c_void,
            ];
            unsafe {
                self.decode_global_split_d256.launch(
                    (rows as u32, params.nh_kv as u32, ARK_GDN_DECODE_SPLITS as u32),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut glob_args,
                )?;
            }
            let mut vmerge_args: [*mut c_void; 29] = [
                &mut p_qe as *mut _ as *mut c_void,
                &mut p_ob as *mut _ as *mut c_void,
                &mut p_lb as *mut _ as *mut c_void,
                &mut p_op as *mut _ as *mut c_void,
                &mut p_lp as *mut _ as *mut c_void,
                &mut p_ogdn as *mut _ as *mut c_void,
                &mut p_dec as *mut _ as *mut c_void,
                &mut p_gr as *mut _ as *mut c_void,
                &mut p_mb as *mut _ as *mut c_void,
                &mut p_rms as *mut _ as *mut c_void,
                &mut p_qg as *mut _ as *mut c_void,
                &mut p_rke as *mut _ as *mut c_void,
                &mut p_rv as *mut _ as *mut c_void,
                &mut p_ke as *mut _ as *mut c_void,
                &mut p_vc as *mut _ as *mut c_void,
                &mut p_evk as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut c_i as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
                &mut nsp_i as *mut _ as *mut c_void,
                &mut gstr_i as *mut _ as *mut c_void,
                &mut qgs_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
                &mut w_i as *mut _ as *mut c_void,
                &mut pos_i as *mut _ as *mut c_void,
                &mut fmode_i as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut ctrl as *mut _ as *mut c_void,
            ];
            unsafe {
                self.verify_final_merge_d256.launch(
                    (params.nh_q as u32, rows as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut vmerge_args,
                )
            }
        } else {
            let mut merge_args: [*mut c_void; 33] = [
                &mut p_qe as *mut _ as *mut c_void,
                &mut p_gkp as *mut _ as *mut c_void,
                &mut p_gvp as *mut _ as *mut c_void,
                &mut p_bt as *mut _ as *mut c_void,
                &mut p_gf as *mut _ as *mut c_void,
                &mut p_ob as *mut _ as *mut c_void,
                &mut p_lb as *mut _ as *mut c_void,
                &mut p_ogdn as *mut _ as *mut c_void,
                &mut p_dec as *mut _ as *mut c_void,
                &mut p_gr as *mut _ as *mut c_void,
                &mut p_mb as *mut _ as *mut c_void,
                &mut p_rms as *mut _ as *mut c_void,
                &mut p_qg as *mut _ as *mut c_void,
                &mut p_rke as *mut _ as *mut c_void,
                &mut p_rv as *mut _ as *mut c_void,
                &mut p_ke as *mut _ as *mut c_void,
                &mut p_vc as *mut _ as *mut c_void,
                &mut p_evk as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut c_i as *mut _ as *mut c_void,
                &mut hq_i as *mut _ as *mut c_void,
                &mut hkv_i as *mut _ as *mut c_void,
                &mut gstr_i as *mut _ as *mut c_void,
                &mut qgs_i as *mut _ as *mut c_void,
                &mut kvbs_i as *mut _ as *mut c_void,
                &mut mbph_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
                &mut w_i as *mut _ as *mut c_void,
                &mut pos_i as *mut _ as *mut c_void,
                &mut fmode_i as *mut _ as *mut c_void,
                &mut ro_i as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut ctrl as *mut _ as *mut c_void,
            ];
            unsafe {
                self.prefill_global_merge_d256.launch(
                    (((rows + 15) / 16) as u32, params.nh_q as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut merge_args,
                )
            }
        }
    }

    /// Commit `accept_len` accepted draft tokens from `vbufs` into persistent `ArkGdnLayerState`.
    /// When `ctrl_ptr != 0`, reads `pos0 = ctrl[0]` and `accept_len = ctrl[4]` dynamically (CUDA-graph-ready!).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_ark_gdn_verify_d256(
        &self,
        stream: &Stream,
        params: &ArkGdnParams,
        weights: &ArkGdnLayerWeights,
        state: &ArkGdnLayerState,
        scratch: &ArkGdnScratch,
        vbufs: &ArkGdnVerifyBufs,
        accept_len: usize,
        pos0: usize,
        force_mode: ArkGdnForceMode,
        threshold_scale: f32,
        ctrl_ptr: CuDevicePtr,
    ) -> Result<()> {
        if ctrl_ptr == 0 && accept_len == 0 {
            return Ok(());
        }
        debug_assert_eq!(params.head_dim, 256);
        if weights.router_mlp_rank != params.router_mlp_rank {
            return Err(invalid_arg("Ark-GDN weights.router_mlp_rank != params.router_mlp_rank"));
        }

        let mut c_i: i32 = if ctrl_ptr != 0 { -1 } else { accept_len as i32 };
        let mut span_stride_i = (params.local_window + scratch.max_chunk) as i32;
        let mut hq_i = params.nh_q as i32;
        let mut hkv_i = params.nh_kv as i32;
        let mut gstr_i = params.gates_stride() as i32;
        let mut s_i = params.sink_tokens as i32;
        let mut w_i = params.local_window as i32;
        let mut bspan_i = params.block_span as i32;
        let mut wmin_i = params.win_min_d() as i32;
        let mut wobs_i = params.win_obs_window() as i32;
        let mut kvbs_i = state.kv_block_size as i32;
        let mut mbph_i = state.max_blocks_per_head as i32;
        let mut cap_i = state.cap_blocks as i32;
        let mut pos_i = pos0 as i32;
        let mut fmode_i = force_mode as i32;
        let mut thr_s = threshold_scale;
        let mut ro_i: i32 = 0;
        let mut ctrl = ctrl_ptr;

        // 1. Optional V3 h_nov commit on accepted tokens
        let mut p_hnov_out: CuDevicePtr = if params.router_hnov_scale > 0.0 {
            self.launch_hnov_zscore_bf16_i32(
                stream,
                params,
                state,
                scratch,
                vbufs.x_norm.ptr(),
                c_i,
                pos0,
                ctrl_ptr,
            )?;
            scratch.hnov_r_out.ptr()
        } else {
            0
        };

        // 2. Commit routing moments, block evictions, paged KV appends, and d_eff
        let mut p_kn = vbufs.k_norope.ptr();
        let mut p_ke = vbufs.k_exp.ptr();
        let mut p_vc = vbufs.v_cur.ptr();
        let mut p_kr = vbufs.k_r.ptr();
        let mut p_vr = vbufs.v_r.ptr();
        let mut p_gr = vbufs.gates_raw.ptr();
        let mut p_ploc = vbufs.p_loc_kv.ptr();

        let mut p_al = weights.a_log.ptr();
        let mut p_dt = weights.dt_bias.ptr();
        let mut p_bb = weights.b_proj_bias.ptr();
        let mut p_rb = weights.router_proj_bias.ptr();
        let mut p_rw = weights.router_stat_weights.ptr();
        let mut p_rt = weights.router_threshold.ptr();
        let mut p_sk = state.sink_k.ptr();
        let mut p_sv = state.sink_v.ptr();
        let mut p_rke = state.ring_k_exp.ptr();
        let mut p_rv = state.ring_v.ptr();
        let mut p_rkr = state.ring_k_r.ptr();
        let mut p_rvr = state.ring_v_r.ptr();
        let mut p_rg = state.ring_g.ptr();
        let mut p_rbe = state.ring_beta.ptr();
        let mut p_rp = state.ring_pos.ptr();
        let mut p_rwm = state.ring_win_mid.ptr();
        let mut p_rps = state.ring_partial_score.ptr();
        let mut p_ks = state.k_sum.ptr();
        let mut p_kns = state.knov_sum.ptr();
        let mut p_knq = state.knov_sq.ptr();
        let mut p_vns = state.vnorm_sum.ptr();
        let mut p_vnq = state.vnorm_sq.ptr();
        let mut p_rps_sum = state.rp_sum.ptr();
        let mut p_rps_sq = state.rp_sq.ptr();
        let mut p_wms = state.wmid_sum.ptr();
        let mut p_wmq = state.wmid_sq.ptr();
        let mut p_bls = state.blk_sum.ptr();
        let mut p_blq = state.blk_sq.ptr();
        let mut p_pkb = state.pending_keep_block.ptr();
        let mut p_de = state.d_eff.ptr();
        let mut p_gkp = state.global_k_pool.ptr();
        let mut p_gvp = state.global_v_pool.ptr();
        let mut p_bt = state.block_table.ptr();
        let mut p_kl = state.kv_lens.ptr();
        let mut p_nfb = state.next_free_block.ptr();
        let mut p_cwm = scratch.chunk_win_mid.ptr();
        let mut p_cp = scratch.chunk_partial.ptr();
        let mut p_cg = scratch.chunk_g.ptr();
        let mut p_cb = scratch.chunk_beta.ptr();
        let mut p_evk = scratch.ev_keep_chunk.ptr();
        let mut p_dec = scratch.d_eff_chunk.ptr();
        let mut p_gf = scratch.global_frontier.ptr();
        let mut rsem_z_i: i32 = if params.router_sem_zscore { 1 } else { 0 };
        let mut rsem_s = params.router_sem_scale;
        let mut min_ev_i = params.min_evict_pos as i32;
        let mut p_mlpb: CuDevicePtr = weights.router_mlp_b.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_pm: CuDevicePtr = weights.router_blk_prior_mean.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ps: CuDevicePtr = weights.router_blk_prior_std.as_ref().map_or(0, DeviceBuf::ptr);
        let mut p_ptail = state.prev_blk_tail.ptr();
        let mut mlp_r_i = params.router_mlp_rank as i32;
        let mut mlp_off_i = params.router_mlp_offset() as i32;
        let mut prior_c_f = params.router_prior_count;
        let mut carry_f = params.router_block_carry;

        let mut route_args: [*mut c_void; 70] = [
            &mut p_kn as *mut _ as *mut c_void,
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_gr as *mut _ as *mut c_void,
            &mut p_ploc as *mut _ as *mut c_void,
            &mut p_al as *mut _ as *mut c_void,
            &mut p_dt as *mut _ as *mut c_void,
            &mut p_bb as *mut _ as *mut c_void,
            &mut p_rb as *mut _ as *mut c_void,
            &mut p_rw as *mut _ as *mut c_void,
            &mut p_rt as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_rps as *mut _ as *mut c_void,
            &mut p_ks as *mut _ as *mut c_void,
            &mut p_kns as *mut _ as *mut c_void,
            &mut p_knq as *mut _ as *mut c_void,
            &mut p_vns as *mut _ as *mut c_void,
            &mut p_vnq as *mut _ as *mut c_void,
            &mut p_rps_sum as *mut _ as *mut c_void,
            &mut p_rps_sq as *mut _ as *mut c_void,
            &mut p_hnov_out as *mut _ as *mut c_void,
            &mut p_wms as *mut _ as *mut c_void,
            &mut p_wmq as *mut _ as *mut c_void,
            &mut p_bls as *mut _ as *mut c_void,
            &mut p_blq as *mut _ as *mut c_void,
            &mut p_pkb as *mut _ as *mut c_void,
            &mut p_de as *mut _ as *mut c_void,
            &mut p_gkp as *mut _ as *mut c_void,
            &mut p_gvp as *mut _ as *mut c_void,
            &mut p_bt as *mut _ as *mut c_void,
            &mut p_kl as *mut _ as *mut c_void,
            &mut p_nfb as *mut _ as *mut c_void,
            &mut p_cwm as *mut _ as *mut c_void,
            &mut p_cp as *mut _ as *mut c_void,
            &mut p_cg as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_evk as *mut _ as *mut c_void,
            &mut p_dec as *mut _ as *mut c_void,
            &mut p_gf as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut span_stride_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut gstr_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut bspan_i as *mut _ as *mut c_void,
            &mut wmin_i as *mut _ as *mut c_void,
            &mut wobs_i as *mut _ as *mut c_void,
            &mut kvbs_i as *mut _ as *mut c_void,
            &mut mbph_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut thr_s as *mut _ as *mut c_void,
            &mut rsem_z_i as *mut _ as *mut c_void,
            &mut rsem_s as *mut _ as *mut c_void,
            &mut min_ev_i as *mut _ as *mut c_void,
            &mut ro_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
            &mut p_mlpb as *mut _ as *mut c_void,
            &mut p_pm as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_ptail as *mut _ as *mut c_void,
            &mut mlp_r_i as *mut _ as *mut c_void,
            &mut mlp_off_i as *mut _ as *mut c_void,
            &mut prior_c_f as *mut _ as *mut c_void,
            &mut carry_f as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_route_evict_d256.launch(
                (params.nh_kv as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut route_args,
            )?;
        }

        // 3. Advance GDN state only (`o_gdn_out = 0` skips all query readouts)
        let mut p_null: CuDevicePtr = 0;
        let mut p_gs = weights.gdn_scale.ptr();
        let mut p_gst_in = state.gdn_state.ptr();
        let mut p_gst_out = state.gdn_state.ptr();
        let mut neg_eig_i: i32 = if params.allow_neg_eigval { 1 } else { 0 };
        let mut gdn_args: [*mut c_void; 25] = [
            &mut p_null as *mut _ as *mut c_void,
            &mut p_kr as *mut _ as *mut c_void,
            &mut p_vr as *mut _ as *mut c_void,
            &mut p_cg as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_evk as *mut _ as *mut c_void,
            &mut p_rkr as *mut _ as *mut c_void,
            &mut p_rvr as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rbe as *mut _ as *mut c_void,
            &mut p_gs as *mut _ as *mut c_void,
            &mut p_gst_in as *mut _ as *mut c_void,
            &mut p_gst_out as *mut _ as *mut c_void,
            &mut p_dec as *mut _ as *mut c_void,
            &mut p_null as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut hq_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut fmode_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
            &mut neg_eig_i as *mut _ as *mut c_void,
            &mut min_ev_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_gdn_chunk_d256.launch(
                (params.nh_kv as u32, 8, 1),
                (32, 8, 1),
                0,
                stream,
                &mut gdn_args,
            )?;
        }

        // 4. Commit sink & local ring
        let mut skip_gdn_i: i32 = 0;
        let mut commit_args: [*mut c_void; 27] = [
            &mut p_ke as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_kr as *mut _ as *mut c_void,
            &mut p_vr as *mut _ as *mut c_void,
            &mut p_cg as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_cwm as *mut _ as *mut c_void,
            &mut p_cp as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_rke as *mut _ as *mut c_void,
            &mut p_rv as *mut _ as *mut c_void,
            &mut p_rkr as *mut _ as *mut c_void,
            &mut p_rvr as *mut _ as *mut c_void,
            &mut p_rg as *mut _ as *mut c_void,
            &mut p_rbe as *mut _ as *mut c_void,
            &mut p_rp as *mut _ as *mut c_void,
            &mut p_rwm as *mut _ as *mut c_void,
            &mut p_rps as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut span_stride_i as *mut _ as *mut c_void,
            &mut hkv_i as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
            &mut w_i as *mut _ as *mut c_void,
            &mut pos_i as *mut _ as *mut c_void,
            &mut ctrl as *mut _ as *mut c_void,
            &mut skip_gdn_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prefill_commit_ring_d256.launch(
                (params.nh_kv as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut commit_args,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::ark_gdn::ArkGdnAdapter;
    use m3tis_format::exl3_ref::f32_to_bf16;
    use std::path::Path;

    fn bf16_to_f32(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    fn read_dev_u16(stream: &Stream, buf: &DeviceBuf, n: usize) -> Vec<u16> {
        let mut out = vec![0u16; n];
        unsafe {
            stream
                .dtoh_async(out.as_mut_ptr() as *mut u8, buf.ptr(), n * 2)
                .unwrap();
        }
        stream.synchronize().unwrap();
        out
    }

    fn read_dev_f32(stream: &Stream, buf: &DeviceBuf, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        unsafe {
            stream
                .dtoh_async(out.as_mut_ptr() as *mut u8, buf.ptr(), n * 4)
                .unwrap();
        }
        stream.synchronize().unwrap();
        out
    }

    fn upload_u16(ctx: &Arc<CudaContext>, stream: &Stream, data: &[u16]) -> DeviceBuf {
        let buf = ctx.alloc_device(data.len() * 2).unwrap();
        unsafe {
            stream
                .htod_async(buf.ptr(), data.as_ptr() as *const u8, data.len() * 2)
                .unwrap();
        }
        stream.synchronize().unwrap();
        buf
    }

    fn diff_bf16_slices(a: &[u16], b: &[u16]) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let mut max_d = 0.0f32;
        let mut sum_d = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (bf16_to_f32(x) - bf16_to_f32(y)).abs();
            if d > max_d {
                max_d = d;
            }
            sum_d += d as f64;
        }
        (max_d, (sum_d / a.len().max(1) as f64) as f32)
    }

    fn diff_f32_slices(a: &[f32], b: &[f32]) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let mut max_d = 0.0f32;
        let mut sum_d = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            if d > max_d {
                max_d = d;
            }
            sum_d += d as f64;
        }
        (max_d, (sum_d / a.len().max(1) as f64) as f32)
    }

    #[test]
    fn ark_gdn_synthetic_prefill_decode_and_graph_parity() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        for (router_sem_zscore, router_sem_scale, router_hnov_scale) in [
            (false, 0.4f32, 0.0f32),
            (true, 0.6f32, 0.5f32),
        ] {
        let params = ArkGdnParams {
            hidden_size: 256,
            nh_q: 4,
            nh_kv: 2,
            head_dim: 128,
            sink_tokens: 4,
            local_window: 32,
            block_span: 8,
            kv_block_size: 16,
            r_q: 16,
            r_k: 16,
            r_v: 8,
            rope_theta: 1_000_000.0,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 128.0f32.powf(-0.5),
            qk_norm: true,
            add_one_norm: false,
            router_sem_zscore,
            router_sem_scale,
            router_hnov_scale,
            rotary_dim: 128,
            attn_output_gate: false,
            mrope_h: 0,
            mrope_w: 0,
            min_evict_pos: 0,
            router_mlp_rank: 0,
            router_prior_count: 0.0,
            router_block_carry: 0.0,
            allow_neg_eigval: false,
        };
        let t_total = 112usize;
        let h = params.hidden_size;
        let q_dim = params.nh_q * 128;
        let kv_dim = params.nh_kv * 128;

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rand_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            u * 2.0 * scale
        };
        let mut mk_bf16 = |n: usize, scale: f32| -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(rand_f32(scale))).collect()
        };

        let weights = ArkGdnLayerWeights::upload(
            &ctx,
            &stream,
            &mk_bf16(params.r_q * h, 0.05),
            &mk_bf16(params.r_q * q_dim, 0.05),
            &mk_bf16(params.r_k * h, 0.05),
            &mk_bf16(params.r_k * kv_dim, 0.05),
            &mk_bf16(params.r_v * h, 0.05),
            &mk_bf16(params.r_v * kv_dim, 0.05),
            Some(&vec![f32_to_bf16(1.0); 128]),
            Some(&vec![f32_to_bf16(1.0); 128]),
            &mk_bf16(params.nh_kv * h, 0.05),
            &vec![0.5f32; params.nh_kv],
            &vec![-2.0f32; params.nh_kv],
            &mk_bf16(params.nh_kv * h, 0.05),
            &vec![0.0f32; params.nh_kv],
            &vec![128.0f32.sqrt(); q_dim],
            &mk_bf16(params.nh_kv * h, 0.05),
            &vec![0.0f32; params.nh_kv],
            &vec![1.2, 0.5, 0.3, 1.2, 0.5, 0.3],
            &vec![0.5f32; params.nh_kv], // low threshold to guarantee promotions + pool growth!
            &mk_bf16(params.nh_q * h, 0.05),
            &vec![-1.0f32; params.nh_q],
            &vec![0.54132485f32; params.nh_q],
        )
        .unwrap();

        let mut x_host = mk_bf16(t_total * h, 0.5);
        for t in 18..22 {
            for c in 0..h {
                x_host[t * h + c] = f32_to_bf16(bf16_to_f32(x_host[t * h + c]) * 4.0);
            }
        }
        let q_host = mk_bf16(t_total * q_dim, 0.5);
        let k_host = mk_bf16(t_total * kv_dim, 0.5);
        let v_host = mk_bf16(t_total * kv_dim, 0.5);
        let qn_host = vec![f32_to_bf16(1.0); 128];
        let kn_host = vec![f32_to_bf16(1.0); 128];

        let d_x = upload_u16(&ctx, &stream, &x_host);
        let d_q = upload_u16(&ctx, &stream, &q_host);
        let d_k = upload_u16(&ctx, &stream, &k_host);
        let d_v = upload_u16(&ctx, &stream, &v_host);
        let d_qn = upload_u16(&ctx, &stream, &qn_host);
        let d_kn = upload_u16(&ctx, &stream, &kn_host);

        let scratch = ArkGdnScratch::new(&ctx, &params, t_total).unwrap();

        // A. Pure step-by-step decode with tiny initial pool (forces dynamic pool growth!)
        let mut st_dec = ArkGdnLayerState::new(&ctx, &stream, &params, 512, 2).unwrap();
        let d_out_dec = ctx.alloc_device(t_total * q_dim * 2).unwrap();
        for t in 0..t_total {
            st_dec.ensure_pool_blocks(&ctx, &stream, params.nh_kv).unwrap();
            ops.forward_ark_gdn_decode_d128(
                &linear,
                &stream,
                &params,
                &weights,
                &st_dec,
                &scratch,
                d_x.at(t * h * 2),
                d_q.at(t * q_dim * 2),
                d_k.at(t * kv_dim * 2),
                d_v.at(t * kv_dim * 2),
                q_dim,
                kv_dim,
                d_qn.ptr(),
                d_kn.ptr(),
                d_out_dec.at(t * q_dim * 2),
                t,
                ArkGdnForceMode::Learned,
                1.0,
                0,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let out_dec = read_dev_u16(&stream, &d_out_dec, t_total * q_dim);
        let kvl_dec = st_dec.read_kv_lens(&stream).unwrap();
        let deff_dec = read_dev_f32(&stream, &st_dec.d_eff, params.nh_kv);
        let gst_dec = read_dev_f32(&stream, &st_dec.gdn_state, params.nh_kv * 128 * 128);
        assert!(kvl_dec.iter().sum::<i32>() > 0, "expected promotions: {kvl_dec:?}");

        // B. Split multi-chunk prefill (50 + 37) + CUDA-graph single-token decode (25 steps)!
        let st_mix = ArkGdnLayerState::new(&ctx, &stream, &params, 512, 32).unwrap();
        let d_out_mix = ctx.alloc_device(t_total * q_dim * 2).unwrap();
        for (pos0, rows) in [(0usize, 50usize), (50usize, 37usize)] {
            ops.forward_ark_gdn_prefill_chunk_d128(
                &linear,
                &stream,
                &params,
                &weights,
                &st_mix,
                &scratch,
                d_x.at(pos0 * h * 2),
                d_q.at(pos0 * q_dim * 2),
                d_k.at(pos0 * kv_dim * 2),
                d_v.at(pos0 * kv_dim * 2),
                q_dim,
                kv_dim,
                d_qn.ptr(),
                d_kn.ptr(),
                d_out_mix.at(pos0 * q_dim * 2),
                rows,
                pos0,
                ArkGdnForceMode::Learned,
                1.0,
            )
            .unwrap();
        }
        // Remaining 25 tokens via captured CUDA Graph with ctrl_ptr!
        let d_ctrl = ctx.alloc_device(4).unwrap();
        let d_x1 = ctx.alloc_device(h * 2).unwrap();
        let d_q1 = ctx.alloc_device(q_dim * 2).unwrap();
        let d_k1 = ctx.alloc_device(kv_dim * 2).unwrap();
        let d_v1 = ctx.alloc_device(kv_dim * 2).unwrap();
        let d_o1 = ctx.alloc_device(q_dim * 2).unwrap();
        stream.begin_capture().unwrap();
        ops.forward_ark_gdn_decode_d128(
            &linear,
            &stream,
            &params,
            &weights,
            &st_mix,
            &scratch,
            d_x1.ptr(),
            d_q1.ptr(),
            d_k1.ptr(),
            d_v1.ptr(),
            q_dim,
            kv_dim,
            d_qn.ptr(),
            d_kn.ptr(),
            d_o1.ptr(),
            0,
            ArkGdnForceMode::Learned,
            1.0,
            d_ctrl.ptr(),
        )
        .unwrap();
        let graph = stream.end_capture_instantiate().unwrap();
        for t in 87..t_total {
            let pos_i32 = t as i32;
            unsafe {
                stream.htod_async(d_ctrl.ptr(), &pos_i32 as *const i32 as *const u8, 4).unwrap();
            }
            stream.dtod_async(d_x1.ptr(), d_x.at(t * h * 2), h * 2).unwrap();
            stream.dtod_async(d_q1.ptr(), d_q.at(t * q_dim * 2), q_dim * 2).unwrap();
            stream.dtod_async(d_k1.ptr(), d_k.at(t * kv_dim * 2), kv_dim * 2).unwrap();
            stream.dtod_async(d_v1.ptr(), d_v.at(t * kv_dim * 2), kv_dim * 2).unwrap();
            graph.launch(&stream).unwrap();
            stream.dtod_async(d_out_mix.at(t * q_dim * 2), d_o1.ptr(), q_dim * 2).unwrap();
        }
        stream.synchronize().unwrap();
        let out_mix = read_dev_u16(&stream, &d_out_mix, t_total * q_dim);
        let kvl_mix = st_mix.read_kv_lens(&stream).unwrap();
        let deff_mix = read_dev_f32(&stream, &st_mix.d_eff, params.nh_kv);
        let gst_mix = read_dev_f32(&stream, &st_mix.gdn_state, params.nh_kv * 128 * 128);

        assert_eq!(kvl_dec, kvl_mix, "prefill+graph decode kv_lens mismatch");
        let (de_max, _) = diff_f32_slices(&deff_dec, &deff_mix);
        let (gs_max, gs_mean) = diff_f32_slices(&gst_dec, &gst_mix);
        let (o_max, o_mean) = diff_bf16_slices(&out_dec, &out_mix);
        eprintln!(
            "Synthetic prefill+graph vs decode: kv_lens={kvl_dec:?} d_eff_max={de_max:.2e} gdn_max={gs_max:.2e} gdn_mean={gs_mean:.2e} out_max={o_max:.2e} out_mean={o_mean:.2e}"
        );
        assert!(de_max < 1e-5, "d_eff drift: {de_max}");
        assert!(gs_max < 1e-4, "gdn_state drift: {gs_max}");
        assert!(o_max < 2e-2 && o_mean < 1e-3, "out drift: max={o_max} mean={o_mean}");
        }
    }

    #[test]
    #[ignore = "set M3TIS_ARK_GDN_FIXTURE and M3TIS_ARK_GDN_ADAPTER to verify real Qwen3-1.7B Layer 0 PyTorch parity"]
    fn ark_gdn_real_qwen3_layer0_pytorch_parity() {
        let fixture_str = std::env::var("M3TIS_ARK_GDN_FIXTURE")
            .expect("M3TIS_ARK_GDN_FIXTURE env var must point to ark_gdn_layer0_fixture.bin");
        let adapter_str = std::env::var("M3TIS_ARK_GDN_ADAPTER")
            .expect("M3TIS_ARK_GDN_ADAPTER env var must point to Block-Exit Ark-GDN adapter dir");
        let fixture_path = Path::new(&fixture_str);
        let adapter_dir = Path::new(&adapter_str);
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        let adapter = ArkGdnAdapter::open(adapter_dir).unwrap();
        let l0 = adapter.read_layer(0).unwrap();
        let c = &adapter.config;
        let params = ArkGdnParams {
            hidden_size: c.hidden_size,
            nh_q: c.num_heads,
            nh_kv: c.num_kv_heads,
            head_dim: c.head_dim,
            sink_tokens: c.sink_tokens,
            local_window: c.local_window,
            block_span: c.block_span,
            kv_block_size: c.kv_block_size,
            r_q: c.gdn_q_lora_rank,
            r_k: c.gdn_k_lora_rank,
            r_v: c.gdn_v_lora_rank,
            rope_theta: c.rope_theta,
            rope_linear_factor: c.rope_linear_factor,
            rms_norm_eps: c.rms_norm_eps,
            attn_scale: c.attn_scale.unwrap_or((c.head_dim as f32).powf(-0.5)),
            qk_norm: c.qk_norm,
            add_one_norm: false,
            router_sem_zscore: c.router_sem_zscore,
            router_sem_scale: c.router_sem_scale,
            router_hnov_scale: c.router_hnov_scale,
            rotary_dim: c.effective_rotary_dim(),
            attn_output_gate: c.attn_output_gate,
            mrope_h: 0,
            mrope_w: 0,
            min_evict_pos: 0,
            router_mlp_rank: c.router_mlp_rank,
            router_prior_count: c.router_prior_count,
            router_block_carry: c.router_block_carry,
            allow_neg_eigval: c.allow_neg_eigval,
        };

        let weights = ArkGdnLayerWeights::upload_v5(
            &ctx,
            &stream,
            &l0.q_rec_lora_a_bf16,
            &l0.q_rec_lora_b_t_bf16,
            &l0.k_rec_lora_a_bf16,
            &l0.k_rec_lora_b_t_bf16,
            &l0.v_rec_lora_a_bf16,
            &l0.v_rec_lora_b_t_bf16,
            l0.q_norm_rec_bf16.as_deref(),
            l0.k_norm_rec_bf16.as_deref(),
            &l0.a_proj_bf16,
            &l0.a_log_f32,
            &l0.dt_bias_f32,
            &l0.b_proj_bf16,
            &l0.b_proj_bias_f32,
            &l0.gdn_scale_f32,
            &l0.router_proj_bf16,
            &l0.router_proj_bias_f32,
            &l0.router_stat_weights_f32,
            &l0.router_threshold_f32,
            &l0.mass_proj_bf16,
            &l0.mass_proj_bias_f32,
            &l0.raw_mass_scale_f32,
            l0.router_mlp_a_bf16.as_deref(),
            l0.router_mlp_b_bf16.as_deref(),
            l0.router_blk_prior_mean_f32.as_deref(),
            l0.router_blk_prior_std_f32.as_deref(),
        )
        .unwrap();

        let bytes = std::fs::read(fixture_path).unwrap();
        let mut cur = 0usize;
        let mut take_u32 = || {
            let v = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
            cur += 4;
            v as usize
        };
        let t_len = take_u32();
        let h = take_u32();
        let nh_q = take_u32();
        let nh_kv = take_u32();
        let d = take_u32();
        let _pad = take_u32();
        assert_eq!((h, nh_q, nh_kv, d), (c.hidden_size, c.num_heads, c.num_kv_heads, c.head_dim));
        let q_dim = nh_q * d;
        let kv_dim = nh_kv * d;

        let take_u16 = |cur: &mut usize, n: usize| -> Vec<u16> {
            let s = &bytes[*cur..*cur + n * 2];
            *cur += n * 2;
            s.chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect()
        };
        let take_i32 = |cur: &mut usize, n: usize| -> Vec<i32> {
            let s = &bytes[*cur..*cur + n * 4];
            *cur += n * 4;
            s.chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };
        let take_f32 = |cur: &mut usize, n: usize| -> Vec<f32> {
            let s = &bytes[*cur..*cur + n * 4];
            *cur += n * 4;
            s.chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };

        let x_h = take_u16(&mut cur, t_len * h);
        let q_raw_h = take_u16(&mut cur, t_len * q_dim);
        let k_raw_h = take_u16(&mut cur, t_len * kv_dim);
        let v_raw_h = take_u16(&mut cur, t_len * kv_dim);
        let qn_h = take_u16(&mut cur, d);
        let kn_h = take_u16(&mut cur, d);
        let o_ref = take_u16(&mut cur, t_len * q_dim);
        let kvl_ref = take_i32(&mut cur, nh_kv);
        let deff_ref = take_f32(&mut cur, nh_kv);
        let gst_ref = take_f32(&mut cur, nh_kv * d * d);
        let wmid_ref = take_f32(&mut cur, nh_kv * params.local_window);
        assert_eq!(cur, bytes.len());

        let d_x = upload_u16(&ctx, &stream, &x_h);
        let d_q = upload_u16(&ctx, &stream, &q_raw_h);
        let d_k = upload_u16(&ctx, &stream, &k_raw_h);
        let d_v = upload_u16(&ctx, &stream, &v_raw_h);
        let d_qn = upload_u16(&ctx, &stream, &qn_h);
        let d_kn = upload_u16(&ctx, &stream, &kn_h);
        let scratch = ArkGdnScratch::new(&ctx, &params, t_len).unwrap();

        // 1. Single-token decode path vs PyTorch
        let st_dec = ArkGdnLayerState::new(&ctx, &stream, &params, 4096, 64).unwrap();
        let d_out_dec = ctx.alloc_device(t_len * q_dim * 2).unwrap();
        for t in 0..t_len {
            ops.forward_ark_gdn_decode_d128(
                &linear,
                &stream,
                &params,
                &weights,
                &st_dec,
                &scratch,
                d_x.at(t * h * 2),
                d_q.at(t * q_dim * 2),
                d_k.at(t * kv_dim * 2),
                d_v.at(t * kv_dim * 2),
                q_dim,
                kv_dim,
                d_qn.ptr(),
                d_kn.ptr(),
                d_out_dec.at(t * q_dim * 2),
                t,
                ArkGdnForceMode::Learned,
                1.0,
                0,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let out_dec = read_dev_u16(&stream, &d_out_dec, t_len * q_dim);
        let kvl_dec = st_dec.read_kv_lens(&stream).unwrap();
        let deff_dec = read_dev_f32(&stream, &st_dec.d_eff, nh_kv);
        let gst_dec = read_dev_f32(&stream, &st_dec.gdn_state, nh_kv * d * d);
        let wmid_dec = read_dev_f32(&stream, &st_dec.ring_win_mid, nh_kv * params.local_window);

        let (de_max, _) = diff_f32_slices(&deff_dec, &deff_ref);
        let (gs_max, gs_mean) = diff_f32_slices(&gst_dec, &gst_ref);
        let (wm_max, _) = diff_f32_slices(&wmid_dec, &wmid_ref);
        let (o_max, o_mean) = diff_bf16_slices(&out_dec, &o_ref);
        let deff_scale = deff_ref.iter().copied().fold(1.0f32, f32::max);
        let gst_scale = gst_ref.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        eprintln!(
            "Real Layer 0 Decode vs PyTorch (zscore={} hnov={}): kv_lens={kvl_dec:?} (ref={kvl_ref:?}) d_eff_max={de_max:.2e} (rel={:.2e}) gdn_max={gs_max:.2e} gdn_mean={gs_mean:.2e} wmid_max={wm_max:.2e} out_max={o_max:.2e} out_mean={o_mean:.2e}",
            params.router_sem_zscore,
            params.router_hnov_scale,
            de_max / deff_scale,
        );
        assert_eq!(kvl_dec, kvl_ref, "kv_lens mismatch vs PyTorch!");
        assert!(
            de_max < (0.1f32).max(0.01 * deff_scale),
            "d_eff mismatch vs PyTorch: {de_max} (scale={deff_scale})"
        );
        assert!(wm_max < 1e-2, "ring_win_mid mismatch vs PyTorch: {wm_max}");
        assert!(
            gs_max < (1e-2f32).max(0.02 * gst_scale) && gs_mean < 5e-4,
            "gdn_state mismatch vs PyTorch: max={gs_max} (scale={gst_scale}) mean={gs_mean}"
        );
        assert!(
            o_mean < 3e-3,
            "o_pre mean diff too large vs PyTorch: max={o_max} mean={o_mean}"
        );

        // 2. Full single-chunk prefill (T=200) vs PyTorch AND vs M3TiS decode!
        let st_pf = ArkGdnLayerState::new(&ctx, &stream, &params, 4096, 64).unwrap();
        let d_out_pf = ctx.alloc_device(t_len * q_dim * 2).unwrap();
        ops.forward_ark_gdn_prefill_chunk_d128(
            &linear,
            &stream,
            &params,
            &weights,
            &st_pf,
            &scratch,
            d_x.ptr(),
            d_q.ptr(),
            d_k.ptr(),
            d_v.ptr(),
            q_dim,
            kv_dim,
            d_qn.ptr(),
            d_kn.ptr(),
            d_out_pf.ptr(),
            t_len,
            0,
            ArkGdnForceMode::Learned,
            1.0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let out_pf = read_dev_u16(&stream, &d_out_pf, t_len * q_dim);
        let kvl_pf = st_pf.read_kv_lens(&stream).unwrap();
        let deff_pf = read_dev_f32(&stream, &st_pf.d_eff, nh_kv);
        let gst_pf = read_dev_f32(&stream, &st_pf.gdn_state, nh_kv * d * d);
        let (pfo_max, pfo_mean) = diff_bf16_slices(&out_pf, &out_dec);
        let (pfgs_max, _) = diff_f32_slices(&gst_pf, &gst_dec);
        let (pfde_max, _) = diff_f32_slices(&deff_pf, &deff_dec);
        eprintln!(
            "Real Qwen3-1.7B L0 Prefill(200) vs Decode: kv_lens={kvl_pf:?} d_eff_max={pfde_max:.2e} gdn_max={pfgs_max:.2e} out_max={pfo_max:.2e} out_mean={pfo_mean:.2e}"
        );
        assert_eq!(kvl_pf, kvl_ref);
        assert!(pfde_max < 1e-4);
        assert!(pfgs_max < 1e-3);
        assert!(pfo_mean < 1e-3);
    }

    #[test]
    fn dense_gqa_prefill_vs_split_decode_parity() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        let t_len = 131usize;
        let nh_q = 16usize;
        let nh_kv = 8usize;
        let d = 128usize;
        let scale = (d as f32).powf(-0.5);

        let mut seed = 0xfeed_face_cafe_beefu64;
        let mut mk = |n: usize| -> Vec<u16> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let v = (((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 1.2;
                    f32_to_bf16(v)
                })
                .collect()
        };
        let d_q = upload_u16(&ctx, &stream, &mk(t_len * nh_q * d));
        let d_k = upload_u16(&ctx, &stream, &mk(t_len * nh_kv * d));
        let d_v = upload_u16(&ctx, &stream, &mk(t_len * nh_kv * d));
        let d_out_pf = ctx.alloc_device(t_len * nh_q * d * 2).unwrap();
        let d_out_dec = ctx.alloc_device(nh_q * d * 2).unwrap();
        let d_op = ctx.alloc_device(nh_q * ARK_GDN_DECODE_SPLITS * d * 4).unwrap();
        let d_lp = ctx.alloc_device(nh_q * ARK_GDN_DECODE_SPLITS * 4).unwrap();

        ops.dense_gqa_prefill_d128(
            &stream,
            d_q.ptr(),
            d_k.ptr(),
            d_v.ptr(),
            d_out_pf.ptr(),
            t_len,
            nh_q,
            nh_kv,
            0,
            scale,
        )
        .unwrap();
        let last = t_len - 1;
        ops.dense_gqa_decode_d128(
            &stream,
            d_q.at(last * nh_q * d * 2),
            d_k.ptr(),
            d_v.ptr(),
            d_op.ptr(),
            d_lp.ptr(),
            d_out_dec.ptr(),
            nh_q,
            nh_kv,
            ARK_GDN_DECODE_SPLITS,
            last,
            scale,
            0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let pf_all = read_dev_u16(&stream, &d_out_pf, t_len * nh_q * d);
        let dec_last = read_dev_u16(&stream, &d_out_dec, nh_q * d);
        let (max_d, mean_d) = diff_bf16_slices(&pf_all[last * nh_q * d..], &dec_last);
        assert!(max_d <= 1e-2 && mean_d < 1e-3, "dense GQA parity: max={max_d} mean={mean_d}");
    }

    #[test]
    fn ark_gdn_d256_synthetic_prefill_decode_graph_and_dflash_verify_parity() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        let params = ArkGdnParams {
            hidden_size: 256,
            nh_q: 8,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 32,
            block_span: 8,
            kv_block_size: 16,
            r_q: 32,
            r_k: 32,
            r_v: 16,
            rope_theta: 10_000_000.0,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 256.0f32.powf(-0.5),
            qk_norm: true,
            add_one_norm: true,
            router_sem_zscore: true,
            router_sem_scale: 0.6,
            router_hnov_scale: 0.5,
            rotary_dim: 64,
            attn_output_gate: true,
            mrope_h: 11,
            mrope_w: 10,
            min_evict_pos: 0,
            router_mlp_rank: 0,
            router_prior_count: 0.0,
            router_block_carry: 0.0,
            allow_neg_eigval: false,
        };
        let t_total = 112usize;
        let h = params.hidden_size;
        let q_dim = params.nh_q * 256;
        let qg_dim = params.nh_q * 512;
        let kv_dim = params.nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;
        let rope_delta: i32 = 7;

        let mut seed = 0x2026_035b_015a_3b01u64;
        let mut rand_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            u * 2.0 * scale
        };
        let mut mk_bf16 = |n: usize, scale: f32| -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(rand_f32(scale))).collect()
        };

        let qn_zero_centered = mk_bf16(256, 0.15);
        let kn_zero_centered = mk_bf16(256, 0.15);
        let qn_folded: Vec<u16> = qn_zero_centered.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let kn_folded: Vec<u16> = kn_zero_centered.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();

        let weights = ArkGdnLayerWeights::upload(
            &ctx,
            &stream,
            &mk_bf16(params.r_q * h, 0.04),
            &mk_bf16(params.r_q * q_dim, 0.04),
            &mk_bf16(params.r_k * h, 0.04),
            &mk_bf16(params.r_k * kv_dim, 0.04),
            &mk_bf16(params.r_v * h, 0.04),
            &mk_bf16(params.r_v * kv_dim, 0.04),
            Some(&qn_folded),
            Some(&kn_folded),
            &mk_bf16(params.nh_kv * h, 0.04),
            &vec![0.4f32; params.nh_kv],
            &vec![-2.0f32; params.nh_kv],
            &mk_bf16(params.nh_kv * h, 0.04),
            &vec![0.0f32; params.nh_kv],
            &vec![256.0f32.sqrt(); q_dim],
            &mk_bf16(params.nh_kv * h, 0.04),
            &vec![0.0f32; params.nh_kv],
            &vec![1.2, 0.5, 0.3, 1.2, 0.5, 0.3],
            &vec![0.15f32; params.nh_kv],
            &mk_bf16(params.nh_q * h, 0.04),
            &vec![-1.0f32; params.nh_q],
            &vec![0.54132485f32; params.nh_q],
        )
        .unwrap();

        let mut x_host = mk_bf16(t_total * h, 0.5);
        for t in (18..22).chain(54..58) {
            for c in 0..h {
                x_host[t * h + c] = f32_to_bf16(bf16_to_f32(x_host[t * h + c]) * 4.0);
            }
        }
        // Packed Qwen3.5 qkv_full_raw: [t_total, qg_dim + 2*kv_dim]
        let mut qkv_host = mk_bf16(t_total * qkv_stride, 0.5);
        for t in (18..22).chain(54..58) {
            for c in qg_dim..qkv_stride {
                qkv_host[t * qkv_stride + c] = f32_to_bf16(bf16_to_f32(qkv_host[t * qkv_stride + c]) * 4.0);
            }
        }
        let d_x = upload_u16(&ctx, &stream, &x_host);
        let d_qkv = upload_u16(&ctx, &stream, &qkv_host);
        let d_qn = upload_u16(&ctx, &stream, &qn_zero_centered);
        let d_kn = upload_u16(&ctx, &stream, &kn_zero_centered);

        let scratch = ArkGdnScratch::new(&ctx, &params, t_total).unwrap();
        let vbufs = ArkGdnVerifyBufs::new(&ctx, &params, 16).unwrap();

        // A. Pure serial decode (with dynamic pool growth from 2 blocks)
        let mut st_dec = ArkGdnLayerState::new(&ctx, &stream, &params, 512, 2).unwrap();
        let d_out_dec = ctx.alloc_device(t_total * q_dim * 2).unwrap();
        for t in 0..t_total {
            st_dec.ensure_pool_blocks(&ctx, &stream, params.nh_kv).unwrap();
            let row_off = t * qkv_stride * 2;
            ops.forward_ark_gdn_decode_d256(
                &linear,
                &stream,
                &params,
                &weights,
                &st_dec,
                &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(row_off),
                d_qkv.at(row_off + qg_dim * 2),
                d_qkv.at(row_off + (qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                d_out_dec.at(t * q_dim * 2),
                t,
                rope_delta,
                ArkGdnForceMode::Learned,
                1.0,
                0,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let out_dec = read_dev_u16(&stream, &d_out_dec, t_total * q_dim);
        let kvl_dec = st_dec.read_kv_lens(&stream).unwrap();
        let deff_dec = read_dev_f32(&stream, &st_dec.d_eff, params.nh_kv);
        let gst_dec = read_dev_f32(&stream, &st_dec.gdn_state, params.nh_kv * 256 * 256);
        assert!(kvl_dec.iter().sum::<i32>() > 0, "expected D=256 promotions: {kvl_dec:?}");

        // B. Multi-chunk prefill (50 + 37) + CUDA-graph decode (25 steps with ctrl[5]=rope_delta)
        let st_mix = ArkGdnLayerState::new(&ctx, &stream, &params, 512, 32).unwrap();
        let d_out_mix = ctx.alloc_device(t_total * q_dim * 2).unwrap();
        for (pos0, rows) in [(0usize, 50usize), (50usize, 37usize)] {
            let row_off = pos0 * qkv_stride * 2;
            ops.forward_ark_gdn_prefill_chunk_d256(
                &linear,
                &stream,
                &params,
                &weights,
                &st_mix,
                &scratch,
                d_x.at(pos0 * h * 2),
                d_qkv.at(row_off),
                d_qkv.at(row_off + qg_dim * 2),
                d_qkv.at(row_off + (qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                0,
                d_out_mix.at(pos0 * q_dim * 2),
                rows,
                pos0,
                rope_delta,
                ArkGdnForceMode::Learned,
                1.0,
            )
            .unwrap();
        }
        let d_ctrl = ctx.alloc_device(32).unwrap();
        let d_x1 = ctx.alloc_device(h * 2).unwrap();
        let d_qkv1 = ctx.alloc_device(qkv_stride * 2).unwrap();
        let d_o1 = ctx.alloc_device(q_dim * 2).unwrap();
        stream.begin_capture().unwrap();
        ops.forward_ark_gdn_decode_d256(
            &linear,
            &stream,
            &params,
            &weights,
            &st_mix,
            &scratch,
            d_x1.ptr(),
            d_qkv1.ptr(),
            d_qkv1.at(qg_dim * 2),
            d_qkv1.at((qg_dim + kv_dim) * 2),
            qkv_stride,
            qkv_stride,
            d_qn.ptr(),
            d_kn.ptr(),
            d_o1.ptr(),
            0,
            0,
            ArkGdnForceMode::Learned,
            1.0,
            d_ctrl.ptr(),
        )
        .unwrap();
        let dec_graph = stream.end_capture_instantiate().unwrap();
        for t in 87..t_total {
            let ctrl_host: [i32; 8] = [t as i32, 0, 0, 0, 1, rope_delta, 0, 0];
            unsafe {
                stream
                    .htod_async(d_ctrl.ptr(), ctrl_host.as_ptr() as *const u8, 32)
                    .unwrap();
            }
            stream.dtod_async(d_x1.ptr(), d_x.at(t * h * 2), h * 2).unwrap();
            stream
                .dtod_async(d_qkv1.ptr(), d_qkv.at(t * qkv_stride * 2), qkv_stride * 2)
                .unwrap();
            dec_graph.launch(&stream).unwrap();
            stream
                .dtod_async(d_out_mix.at(t * q_dim * 2), d_o1.ptr(), q_dim * 2)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let out_mix = read_dev_u16(&stream, &d_out_mix, t_total * q_dim);
        let kvl_mix = st_mix.read_kv_lens(&stream).unwrap();
        let deff_mix = read_dev_f32(&stream, &st_mix.d_eff, params.nh_kv);
        let gst_mix = read_dev_f32(&stream, &st_mix.gdn_state, params.nh_kv * 256 * 256);

        assert_eq!(kvl_dec, kvl_mix, "D=256 prefill+graph decode kv_lens mismatch");
        let (de_max, _) = diff_f32_slices(&deff_dec, &deff_mix);
        let (gs_max, gs_mean) = diff_f32_slices(&gst_dec, &gst_mix);
        let (o_max, o_mean) = diff_bf16_slices(&out_dec, &out_mix);
        eprintln!(
            "D=256 prefill+graph vs decode: kv_lens={kvl_dec:?} d_eff_max={de_max:.2e} gdn_max={gs_max:.2e} gdn_mean={gs_mean:.2e} out_max={o_max:.2e} out_mean={o_mean:.2e}"
        );
        assert!(de_max < 1e-5, "D=256 d_eff drift: {de_max}");
        assert!(gs_max < 1e-4, "D=256 gdn_state drift: {gs_max}");
        assert!(o_max < 2e-2 && o_mean < 1e-3, "D=256 out drift: max={o_max} mean={o_mean}");

        // C. Prefill(50) + repeated DFlash speculative verify (m=10) + CUDA-graph commit_verify (partial accepts!)
        let st_ver = ArkGdnLayerState::new(&ctx, &stream, &params, 512, 32).unwrap();
        let d_out_ver = ctx.alloc_device(t_total * q_dim * 2).unwrap();
        ops.forward_ark_gdn_prefill_chunk_d256(
            &linear,
            &stream,
            &params,
            &weights,
            &st_ver,
            &scratch,
            d_x.ptr(),
            d_qkv.ptr(),
            d_qkv.at(qg_dim * 2),
            d_qkv.at((qg_dim + kv_dim) * 2),
            qkv_stride,
            qkv_stride,
            d_qn.ptr(),
            d_kn.ptr(),
            0,
            d_out_ver.ptr(),
            50,
            0,
            rope_delta,
            ArkGdnForceMode::Learned,
            1.0,
        )
        .unwrap();

        // Capture CUDA-graph commit_verify!
        let d_cctrl = ctx.alloc_device(32).unwrap();
        stream.begin_capture().unwrap();
        ops.commit_ark_gdn_verify_d256(
            &stream,
            &params,
            &weights,
            &st_ver,
            &scratch,
            &vbufs,
            0,
            0,
            ArkGdnForceMode::Learned,
            1.0,
            d_cctrl.ptr(),
        )
        .unwrap();
        let commit_graph = stream.end_capture_instantiate().unwrap();

        let d_ver_tmp = ctx.alloc_device(16 * q_dim * 2).unwrap();
        let mut cur = 50usize;
        let accept_plan = [6usize, 9, 5, 11, 7, 10, 8, 6];
        for &acc_want in &accept_plan {
            if cur >= t_total {
                break;
            }
            let acc = acc_want.min(t_total - cur);
            let m = (t_total - cur).min(12).max(acc);
            let ctrl_v: [i32; 8] = [cur as i32, 0, 0, 0, m as i32, rope_delta, 0, 0];
            unsafe {
                stream
                    .htod_async(d_ctrl.ptr(), ctrl_v.as_ptr() as *const u8, 32)
                    .unwrap();
            }
            let row_off = cur * qkv_stride * 2;
            ops.forward_ark_gdn_verify_d256(
                &linear,
                &stream,
                &params,
                &weights,
                &st_ver,
                &scratch,
                &vbufs,
                d_x.at(cur * h * 2),
                d_qkv.at(row_off),
                d_qkv.at(row_off + qg_dim * 2),
                d_qkv.at(row_off + (qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                d_ver_tmp.ptr(),
                m,
                0,
                0,
                ArkGdnForceMode::Learned,
                1.0,
                d_ctrl.ptr(),
            )
            .unwrap();
            stream
                .dtod_async(d_out_ver.at(cur * q_dim * 2), d_ver_tmp.ptr(), acc * q_dim * 2)
                .unwrap();
            let ctrl_c: [i32; 8] = [cur as i32, 0, 0, 0, acc as i32, rope_delta, 0, 0];
            unsafe {
                stream
                    .htod_async(d_cctrl.ptr(), ctrl_c.as_ptr() as *const u8, 32)
                    .unwrap();
            }
            commit_graph.launch(&stream).unwrap();
            cur += acc;
        }
        assert_eq!(cur, t_total);
        stream.synchronize().unwrap();
        let out_ver = read_dev_u16(&stream, &d_out_ver, t_total * q_dim);
        let kvl_ver = st_ver.read_kv_lens(&stream).unwrap();
        let deff_ver = read_dev_f32(&stream, &st_ver.d_eff, params.nh_kv);
        let gst_ver = read_dev_f32(&stream, &st_ver.gdn_state, params.nh_kv * 256 * 256);

        assert_eq!(kvl_dec, kvl_ver, "D=256 DFlash verify+commit kv_lens mismatch");
        let (vde_max, _) = diff_f32_slices(&deff_dec, &deff_ver);
        let (vgs_max, vgs_mean) = diff_f32_slices(&gst_dec, &gst_ver);
        let (vo_max, vo_mean) = diff_bf16_slices(&out_dec, &out_ver);
        eprintln!(
            "D=256 DFlash verify+commit vs decode: kv_lens={kvl_ver:?} d_eff_max={vde_max:.2e} gdn_max={vgs_max:.2e} gdn_mean={vgs_mean:.2e} out_max={vo_max:.2e} out_mean={vo_mean:.2e}"
        );
        assert!(vde_max < 1e-5, "D=256 verify d_eff drift: {vde_max}");
        assert!(vgs_max < 1e-4, "D=256 verify gdn_state drift: {vgs_max}");
        assert!(vo_max < 2e-2 && vo_mean < 1e-3, "D=256 verify out drift: max={vo_max} mean={vo_mean}");
    }

    #[test]
    #[ignore = "set M3TIS_ARK_GDN_D256_FIXTURE and M3TIS_ARK_GDN_D256_ADAPTER to verify real Qwen3.5 Layer 3 PyTorch parity"]
    fn ark_gdn_d256_qwen35_layer3_pytorch_parity() {
        use m3tis_format::ark_gdn::ArkGdnAdapter;
        use m3tis_format::safetensors::SafetensorsIndex;
        use std::path::Path;

        let fix_str = std::env::var("M3TIS_ARK_GDN_D256_FIXTURE")
            .expect("M3TIS_ARK_GDN_D256_FIXTURE must point to safetensors fixture");
        let ad_str = std::env::var("M3TIS_ARK_GDN_D256_ADAPTER")
            .expect("M3TIS_ARK_GDN_D256_ADAPTER must point to exported v2 adapter dir");

        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        let adapter = ArkGdnAdapter::open(Path::new(&ad_str)).unwrap();
        let c = &adapter.config;
        let full_mask = vec![false, false, false, true];
        adapter
            .validate_against_qwen35_model(
                c.num_hidden_layers,
                c.hidden_size,
                c.num_heads,
                c.num_kv_heads,
                c.head_dim,
                c.effective_rotary_dim(),
                &full_mask,
            )
            .unwrap();
        let l3 = adapter.read_layer(3).unwrap();
        let params = ArkGdnParams {
            hidden_size: c.hidden_size,
            nh_q: c.num_heads,
            nh_kv: c.num_kv_heads,
            head_dim: c.head_dim,
            sink_tokens: c.sink_tokens,
            local_window: c.local_window,
            block_span: c.block_span,
            kv_block_size: c.kv_block_size,
            r_q: c.gdn_q_lora_rank,
            r_k: c.gdn_k_lora_rank,
            r_v: c.gdn_v_lora_rank,
            rope_theta: c.rope_theta,
            rope_linear_factor: c.rope_linear_factor,
            rms_norm_eps: c.rms_norm_eps,
            attn_scale: c.attn_scale.unwrap_or((c.head_dim as f32).powf(-0.5)),
            qk_norm: true,
            add_one_norm: true,
            router_sem_zscore: c.router_sem_zscore,
            router_sem_scale: c.router_sem_scale,
            router_hnov_scale: c.router_hnov_scale,
            rotary_dim: c.effective_rotary_dim(),
            attn_output_gate: c.attn_output_gate,
            mrope_h: 11,
            mrope_w: 10,
            min_evict_pos: 0,
            router_mlp_rank: c.router_mlp_rank,
            router_prior_count: c.router_prior_count,
            router_block_carry: c.router_block_carry,
            allow_neg_eigval: c.allow_neg_eigval,
        };
        let weights = ArkGdnLayerWeights::upload_v5(
            &ctx,
            &stream,
            &l3.q_rec_lora_a_bf16,
            &l3.q_rec_lora_b_t_bf16,
            &l3.k_rec_lora_a_bf16,
            &l3.k_rec_lora_b_t_bf16,
            &l3.v_rec_lora_a_bf16,
            &l3.v_rec_lora_b_t_bf16,
            l3.q_norm_rec_bf16.as_deref(),
            l3.k_norm_rec_bf16.as_deref(),
            &l3.a_proj_bf16,
            &l3.a_log_f32,
            &l3.dt_bias_f32,
            &l3.b_proj_bf16,
            &l3.b_proj_bias_f32,
            &l3.gdn_scale_f32,
            &l3.router_proj_bf16,
            &l3.router_proj_bias_f32,
            &l3.router_stat_weights_f32,
            &l3.router_threshold_f32,
            &l3.mass_proj_bf16,
            &l3.mass_proj_bias_f32,
            &l3.raw_mass_scale_f32,
            l3.router_mlp_a_bf16.as_deref(),
            l3.router_mlp_b_bf16.as_deref(),
            l3.router_blk_prior_mean_f32.as_deref(),
            l3.router_blk_prior_std_f32.as_deref(),
        )
        .unwrap();

        let st_idx = SafetensorsIndex::open_file(Path::new(&fix_str)).unwrap();
        let read_u16 = |name: &str| -> Vec<u16> {
            let raw = st_idx.read_vec(name).unwrap();
            raw.chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect()
        };
        let read_i32 = |name: &str| -> Vec<i32> {
            let raw = st_idx.read_vec(name).unwrap();
            raw.chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };
        let read_f32 = |name: &str| -> Vec<f32> {
            let raw = st_idx.read_vec(name).unwrap();
            raw.chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };

        let x_h = read_u16("x_norm");
        let qkv_h = read_u16("qkv_raw");
        let qn_h = read_u16("q_norm_w");
        let kn_h = read_u16("k_norm_w");
        let ref_o_pre = read_u16("ref_o_pre");
        let ref_kv_lens = read_i32("ref_kv_lens");
        let ref_d_eff = read_f32("ref_d_eff");
        let ref_gdn = read_f32("ref_gdn_state");

        let h = params.hidden_size;
        let t_len = x_h.len() / h;
        let q_dim = params.nh_q * 256;
        let qg_dim = params.nh_q * 512;
        let kv_dim = params.nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;
        assert_eq!(qkv_h.len(), t_len * qkv_stride);

        let d_x = upload_u16(&ctx, &stream, &x_h);
        let d_qkv = upload_u16(&ctx, &stream, &qkv_h);
        let d_qn = upload_u16(&ctx, &stream, &qn_h);
        let d_kn = upload_u16(&ctx, &stream, &kn_h);
        let scratch = ArkGdnScratch::new(&ctx, &params, t_len).unwrap();

        // 1. Token-by-token streaming decode parity vs PyTorch BlockExitArkGDNLayer
        let st_dec = ArkGdnLayerState::new(&ctx, &stream, &params, t_len + 16, 32).unwrap();
        let d_out_dec = ctx.alloc_device(t_len * q_dim * 2).unwrap();
        for t in 0..t_len {
            let row_off = t * qkv_stride * 2;
            ops.forward_ark_gdn_decode_d256(
                &linear,
                &stream,
                &params,
                &weights,
                &st_dec,
                &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(row_off),
                d_qkv.at(row_off + qg_dim * 2),
                d_qkv.at(row_off + (qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                d_out_dec.at(t * q_dim * 2),
                t,
                0,
                ArkGdnForceMode::Learned,
                1.0,
                0,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let out_dec = read_dev_u16(&stream, &d_out_dec, t_len * q_dim);
        let kvl_dec = st_dec.read_kv_lens(&stream).unwrap();
        let deff_dec = read_dev_f32(&stream, &st_dec.d_eff, params.nh_kv);
        let gst_dec = read_dev_f32(&stream, &st_dec.gdn_state, params.nh_kv * 256 * 256);

        let (de_max, _) = diff_f32_slices(&deff_dec, &ref_d_eff);
        let (gs_max, gs_mean) = diff_f32_slices(&gst_dec, &ref_gdn);
        let (o_max, o_mean) = diff_bf16_slices(&out_dec, &ref_o_pre);
        eprintln!(
            "PyTorch Qwen3.5 L3 D=256 vs M3TiS Decode: ref_kv={ref_kv_lens:?} got_kv={kvl_dec:?} d_eff_max={de_max:.2e} gdn_max={gs_max:.2e} gdn_mean={gs_mean:.2e} out_max={o_max:.2e} out_mean={o_mean:.2e}"
        );
        assert_eq!(kvl_dec, ref_kv_lens, "D=256 PyTorch vs M3TiS kv_lens mismatch");
        assert!(de_max < 1e-4, "D=256 PyTorch vs M3TiS d_eff drift: {de_max}");
        assert!(gs_max < 5e-3 && gs_mean < 1e-4, "D=256 PyTorch vs M3TiS gdn_state drift: max={gs_max} mean={gs_mean}");
        assert!(o_mean < 2e-3, "D=256 PyTorch vs M3TiS o_pre drift: max={o_max} mean={o_mean}");

        // 2. Full chunked prefill parity vs PyTorch reference
        let st_pf = ArkGdnLayerState::new(&ctx, &stream, &params, t_len + 16, 32).unwrap();
        let d_out_pf = ctx.alloc_device(t_len * q_dim * 2).unwrap();
        ops.forward_ark_gdn_prefill_chunk_d256(
            &linear,
            &stream,
            &params,
            &weights,
            &st_pf,
            &scratch,
            d_x.ptr(),
            d_qkv.ptr(),
            d_qkv.at(qg_dim * 2),
            d_qkv.at((qg_dim + kv_dim) * 2),
            qkv_stride,
            qkv_stride,
            d_qn.ptr(),
            d_kn.ptr(),
            0,
            d_out_pf.ptr(),
            t_len,
            0,
            0,
            ArkGdnForceMode::Learned,
            1.0,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let out_pf = read_dev_u16(&stream, &d_out_pf, t_len * q_dim);
        let kvl_pf = st_pf.read_kv_lens(&stream).unwrap();
        let deff_pf = read_dev_f32(&stream, &st_pf.d_eff, params.nh_kv);
        let gst_pf = read_dev_f32(&stream, &st_pf.gdn_state, params.nh_kv * 256 * 256);
        let (pde_max, _) = diff_f32_slices(&deff_pf, &ref_d_eff);
        let (pgs_max, _) = diff_f32_slices(&gst_pf, &ref_gdn);
        let (po_max, po_mean) = diff_bf16_slices(&out_pf, &ref_o_pre);
        eprintln!(
            "PyTorch Qwen3.5 L3 D=256 vs M3TiS Prefill: got_kv={kvl_pf:?} d_eff_max={pde_max:.2e} gdn_max={pgs_max:.2e} out_max={po_max:.2e} out_mean={po_mean:.2e}"
        );
        assert_eq!(kvl_pf, ref_kv_lens, "D=256 PyTorch vs M3TiS prefill kv_lens mismatch");
        assert!(pde_max < 1e-4, "D=256 PyTorch vs M3TiS prefill d_eff drift: {pde_max}");
        assert!(pgs_max < 5e-3, "D=256 PyTorch vs M3TiS prefill gdn_state drift: {pgs_max}");
        assert!(po_mean < 2e-3, "D=256 PyTorch vs M3TiS prefill o_pre drift: max={po_max} mean={po_mean}");
    }

    #[test]
    fn ark_gdn_d256_prefill_tc_matches_scalar() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        let mut seed = 0x2026_7c50_cafe_1234u64;
        let next_f32 = |s: &mut u64, scale: f32| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*s >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            u * 2.0 * scale
        };
        let mk_bf16 = |s: &mut u64, n: usize, scale: f32| -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(next_f32(s, scale))).collect()
        };

        for &attn_output_gate in &[true, false] {
            let params = ArkGdnParams {
                hidden_size: 256,
                nh_q: 8,
                nh_kv: 2,
                head_dim: 256,
                sink_tokens: 4,
                local_window: 32,
                block_span: 8,
                kv_block_size: 16,
                r_q: 32,
                r_k: 32,
                r_v: 16,
                rope_theta: 10_000_000.0,
                rope_linear_factor: 1.0,
                rms_norm_eps: 1e-6,
                attn_scale: 256.0f32.powf(-0.5),
                qk_norm: true,
                add_one_norm: true,
                router_sem_zscore: true,
                router_sem_scale: 0.6,
                router_hnov_scale: 0.5,
                rotary_dim: 64,
                attn_output_gate,
                mrope_h: 11,
                mrope_w: 10,
                min_evict_pos: 0,
                router_mlp_rank: 0,
                router_prior_count: 0.0,
                router_block_carry: 0.0,
                allow_neg_eigval: false,
            };
            let h = params.hidden_size;
            let q_dim = params.nh_q * 256;
            let qg_dim = if attn_output_gate { params.nh_q * 512 } else { q_dim };
            let kv_dim = params.nh_kv * 256;
            let qkv_stride = qg_dim + 2 * kv_dim;

            let qn_zc = mk_bf16(&mut seed, 256, 0.15);
            let kn_zc = mk_bf16(&mut seed, 256, 0.15);
            let qn_fold: Vec<u16> = qn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
            let kn_fold: Vec<u16> = kn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
            let qa = mk_bf16(&mut seed, params.r_q * h, 0.04);
            let qb = mk_bf16(&mut seed, params.r_q * q_dim, 0.04);
            let ka = mk_bf16(&mut seed, params.r_k * h, 0.04);
            let kb = mk_bf16(&mut seed, params.r_k * kv_dim, 0.04);
            let va = mk_bf16(&mut seed, params.r_v * h, 0.04);
            let vb = mk_bf16(&mut seed, params.r_v * kv_dim, 0.04);
            let a_proj = mk_bf16(&mut seed, params.nh_kv * h, 0.04);
            let a_log: Vec<f32> = (0..params.nh_kv).map(|_| -1.2 + next_f32(&mut seed, 0.2)).collect();
            let dt_bias: Vec<f32> = (0..params.nh_kv).map(|_| -1.0 + next_f32(&mut seed, 0.2)).collect();
            let b_proj = mk_bf16(&mut seed, params.nh_kv * h, 0.04);
            let b_bias: Vec<f32> = (0..params.nh_kv).map(|_| -0.5 + next_f32(&mut seed, 0.2)).collect();
            let gdn_scale: Vec<f32> = (0..q_dim).map(|_| 0.7 + next_f32(&mut seed, 0.1)).collect();
            let r_proj = mk_bf16(&mut seed, params.nh_kv * h, 0.04);
            let r_bias: Vec<f32> = (0..params.nh_kv).map(|_| next_f32(&mut seed, 0.2)).collect();
            let r_sw: Vec<f32> = (0..params.nh_kv * 5).map(|_| next_f32(&mut seed, 0.4)).collect();
            let m_proj = mk_bf16(&mut seed, params.nh_q * h, 0.04);
            let m_bias: Vec<f32> = (0..params.nh_q).map(|_| next_f32(&mut seed, 0.2)).collect();
            let m_rms: Vec<f32> = (0..params.nh_q).map(|_| 0.1 + next_f32(&mut seed, 0.1)).collect();
            let weights = ArkGdnLayerWeights::upload(
                &ctx,
                &stream,
                &qa,
                &qb,
                &ka,
                &kb,
                &va,
                &vb,
                Some(&qn_fold),
                Some(&kn_fold),
                &a_proj,
                &a_log,
                &dt_bias,
                &b_proj,
                &b_bias,
                &gdn_scale,
                &r_proj,
                &r_bias,
                &r_sw,
                &[-0.35f32, -0.10],
                &m_proj,
                &m_bias,
                &m_rms,
            )
            .unwrap();

            // Exercises chunk sizes C = 1, 7, 16, 64, 256 across global_frontier = 0 -> >150 tokens.
            let chunks = [1usize, 7, 16, 64, 256, 33];
            let t_total: usize = chunks.iter().sum();
            let d_x = upload_u16(&ctx, &stream, &mk_bf16(&mut seed, t_total * h, 0.5));
            let d_qkv = upload_u16(&ctx, &stream, &mk_bf16(&mut seed, t_total * qkv_stride, 0.4));
            let d_qn = upload_u16(&ctx, &stream, &qn_zc);
            let d_kn = upload_u16(&ctx, &stream, &kn_zc);

            let scratch = ArkGdnScratch::new(&ctx, &params, 256).unwrap();
            let st_tc = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 64).unwrap();
            let st_sc = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 64).unwrap();
            let d_out_tc = ctx.alloc_device(t_total * q_dim * 2).unwrap();
            let d_out_sc = ctx.alloc_device(t_total * q_dim * 2).unwrap();

            let mut pos = 0usize;
            for &c in &chunks {
                ops.forward_ark_gdn_prefill_chunk_d256_impl(
                    &linear,
                    &stream,
                    &params,
                    &weights,
                    &st_tc,
                    &scratch,
                    d_x.at(pos * h * 2),
                    d_qkv.at(pos * qkv_stride * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                    qkv_stride,
                    qkv_stride,
                    d_qn.ptr(),
                    d_kn.ptr(),
                    0,
                    d_out_tc.at(pos * q_dim * 2),
                    c,
                    pos,
                    0,
                    ArkGdnForceMode::Learned,
                    1.0,
                    true,
                    false,
                )
                .unwrap();
                ops.forward_ark_gdn_prefill_chunk_d256_impl(
                    &linear,
                    &stream,
                    &params,
                    &weights,
                    &st_sc,
                    &scratch,
                    d_x.at(pos * h * 2),
                    d_qkv.at(pos * qkv_stride * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                    qkv_stride,
                    qkv_stride,
                    d_qn.ptr(),
                    d_kn.ptr(),
                    0,
                    d_out_sc.at(pos * q_dim * 2),
                    c,
                    pos,
                    0,
                    ArkGdnForceMode::Learned,
                    1.0,
                    false,
                    false,
                )
                .unwrap();
                pos += c;
            }
            stream.synchronize().unwrap();
            let kvl_tc = st_tc.read_kv_lens(&stream).unwrap();
            let kvl_sc = st_sc.read_kv_lens(&stream).unwrap();
            assert_eq!(kvl_tc, kvl_sc);
            assert!(
                kvl_tc.iter().any(|&n| n > 40),
                "expected significant global KV occupancy to exercise multi-tile TC path, got {kvl_tc:?}"
            );
            let out_tc = read_dev_u16(&stream, &d_out_tc, t_total * q_dim);
            let out_sc = read_dev_u16(&stream, &d_out_sc, t_total * q_dim);
            let (o_max, o_mean) = diff_bf16_slices(&out_tc, &out_sc);
            eprintln!(
                "D=256 TC vs Scalar prefill (gate={attn_output_gate}): kv_lens={kvl_tc:?} max={o_max:.2e} mean={o_mean:.2e}"
            );
            assert!(
                o_max < 2e-2 && o_mean < 1e-3,
                "TC vs scalar prefill drift (gate={attn_output_gate}): max={o_max} mean={o_mean}"
            );
        }
    }

    #[test]
    fn ark_gdn_d256_min_evict_pos_prefix_and_transition() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        let params = ArkGdnParams {
            hidden_size: 256,
            nh_q: 8,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 32,
            block_span: 8,
            kv_block_size: 16,
            r_q: 32,
            r_k: 32,
            r_v: 16,
            rope_theta: 10_000_000.0,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 256.0f32.powf(-0.5),
            qk_norm: true,
            add_one_norm: true,
            router_sem_zscore: true,
            router_sem_scale: 0.6,
            router_hnov_scale: 0.5,
            rotary_dim: 64,
            attn_output_gate: true,
            mrope_h: 11,
            mrope_w: 10,
            min_evict_pos: 72,
            router_mlp_rank: 0,
            router_prior_count: 0.0,
            router_block_carry: 0.0,
            allow_neg_eigval: false,
        };
        let t_phase1 = 100usize; // max j_evict = 99 - 32 = 67 < 72 => 100% kept, d_eff == 0
        let t_total = 176usize;  // crosses min_evict_pos=72 at pos=104 (j_evict=72)
        let h = params.hidden_size;
        let q_dim = params.nh_q * 256;
        let qg_dim = params.nh_q * 512;
        let kv_dim = params.nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;

        let mut seed = 0x2026_0e71_c700_0072u64;
        let mut rand_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            u * 2.0 * scale
        };
        let mut mk_bf16 = |n: usize, scale: f32| -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(rand_f32(scale))).collect()
        };

        let qn_zc = mk_bf16(256, 0.15);
        let kn_zc = mk_bf16(256, 0.15);
        let qn_fold: Vec<u16> = qn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let kn_fold: Vec<u16> = kn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        // High router thresholds so every block past min_evict_pos gets evicted unless force_keep applies.
        let weights = ArkGdnLayerWeights::upload(
            &ctx,
            &stream,
            &mk_bf16(params.r_q * h, 0.04),
            &mk_bf16(params.r_q * q_dim, 0.04),
            &mk_bf16(params.r_k * h, 0.04),
            &mk_bf16(params.r_k * kv_dim, 0.04),
            &mk_bf16(params.r_v * h, 0.04),
            &mk_bf16(params.r_v * kv_dim, 0.04),
            Some(&qn_fold),
            Some(&kn_fold),
            &mk_bf16(params.nh_kv * h, 0.04),
            &[-1.0f32, -1.1],
            &[-0.8f32, -0.9],
            &mk_bf16(params.nh_kv * h, 0.04),
            &[-0.4f32, -0.5],
            &vec![0.7f32; q_dim],
            &mk_bf16(params.nh_kv * h, 0.04),
            &[0.0f32, 0.0],
            &[0.3f32; 10],
            &[5.0f32, 5.0],
            &mk_bf16(params.nh_q * h, 0.04),
            &[0.0f32; 8],
            &[0.1f32; 8],
        )
        .unwrap();

        let d_x = upload_u16(&ctx, &stream, &mk_bf16(t_total * h, 0.5));
        let d_qkv = upload_u16(&ctx, &stream, &mk_bf16(t_total * qkv_stride, 0.4));
        let d_qn = upload_u16(&ctx, &stream, &qn_zc);
        let d_kn = upload_u16(&ctx, &stream, &kn_zc);

        let scratch = ArkGdnScratch::new(&ctx, &params, 32).unwrap();
        let st_pf = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 32).unwrap();
        let st_dec = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 32).unwrap();
        let d_out_pf = ctx.alloc_device(t_total * q_dim * 2).unwrap();
        let d_out_dec = ctx.alloc_device(t_total * q_dim * 2).unwrap();

        // Phase 1: prefill up to t_phase1 (all j_evict < min_evict_pos=72).
        let mut pos = 0usize;
        while pos < t_phase1 {
            let c = (t_phase1 - pos).min(25);
            ops.forward_ark_gdn_prefill_chunk_d256(
                &linear,
                &stream,
                &params,
                &weights,
                &st_pf,
                &scratch,
                d_x.at(pos * h * 2),
                d_qkv.at(pos * qkv_stride * 2),
                d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                0,
                d_out_pf.at(pos * q_dim * 2),
                c,
                pos,
                0,
                ArkGdnForceMode::Learned,
                1.0,
            )
            .unwrap();
            pos += c;
        }
        stream.synchronize().unwrap();
        let kvl_p1 = st_pf.read_kv_lens(&stream).unwrap();
        let deff_p1 = read_dev_f32(&stream, &st_pf.d_eff, params.nh_kv);
        let expected_kept = (t_phase1 - params.sink_tokens - params.local_window) as i32;
        assert_eq!(kvl_p1, vec![expected_kept; params.nh_kv]);
        assert!(
            deff_p1.iter().all(|&v| v == 0.0),
            "expected zero GDN eviction before min_evict_pos, got d_eff={deff_p1:?}"
        );

        // Phase 2: continue past min_evict_pos=72 to t_total.
        while pos < t_total {
            let c = (t_total - pos).min(25);
            ops.forward_ark_gdn_prefill_chunk_d256(
                &linear,
                &stream,
                &params,
                &weights,
                &st_pf,
                &scratch,
                d_x.at(pos * h * 2),
                d_qkv.at(pos * qkv_stride * 2),
                d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                0,
                d_out_pf.at(pos * q_dim * 2),
                c,
                pos,
                0,
                ArkGdnForceMode::Learned,
                1.0,
            )
            .unwrap();
            pos += c;
        }

        // Token-by-token decode over the entire 0..t_total sequence.
        for t in 0..t_total {
            ops.forward_ark_gdn_decode_d256(
                &linear,
                &stream,
                &params,
                &weights,
                &st_dec,
                &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(t * qkv_stride * 2),
                d_qkv.at((t * qkv_stride + qg_dim) * 2),
                d_qkv.at((t * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                d_out_dec.at(t * q_dim * 2),
                t,
                0,
                ArkGdnForceMode::Learned,
                1.0,
                0,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();

        let kvl_pf = st_pf.read_kv_lens(&stream).unwrap();
        let kvl_dec = st_dec.read_kv_lens(&stream).unwrap();
        let deff_pf = read_dev_f32(&stream, &st_pf.d_eff, params.nh_kv);
        let deff_dec = read_dev_f32(&stream, &st_dec.d_eff, params.nh_kv);
        // Block-exit routing decides keep/evict at each block boundary `(j_evict - S) % block_span == 0`.
        // With S=4, block_span=8, min_evict_pos=72, blocks starting at j_evict in {4, 12, ..., 68}
        // (9 blocks = 72 tokens covering 4..76) are force-kept; blocks starting at j_evict >= 76 evict (thr=5.0).
        let expected_kept_after = (params
            .min_evict_pos
            .saturating_sub(params.sink_tokens)
            .div_ceil(params.block_span)
            * params.block_span) as i32;
        assert_eq!(kvl_pf, vec![expected_kept_after; params.nh_kv]);
        assert_eq!(kvl_pf, kvl_dec);
        assert!(deff_pf.iter().all(|&v| v > 0.0), "expected learned eviction after min_evict_pos");
        let (de_max, _) = diff_f32_slices(&deff_pf, &deff_dec);
        assert!(de_max < 1e-4, "d_eff prefill vs decode drift: {de_max}");
        let out_pf = read_dev_u16(&stream, &d_out_pf, t_total * q_dim);
        let out_dec = read_dev_u16(&stream, &d_out_dec, t_total * q_dim);
        let (o_max, o_mean) = diff_bf16_slices(&out_pf, &out_dec);
        assert!(o_max < 2e-2 && o_mean < 1e-3, "min_evict_pos prefill vs decode drift: max={o_max} mean={o_mean}");
    }

    #[test]
    fn ark_gdn_d256_snapshot_restore_and_validation() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        let params = ArkGdnParams {
            hidden_size: 256,
            nh_q: 8,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 32,
            block_span: 8,
            kv_block_size: 16,
            r_q: 32,
            r_k: 32,
            r_v: 16,
            rope_theta: 10_000_000.0,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 256.0f32.powf(-0.5),
            qk_norm: true,
            add_one_norm: true,
            router_sem_zscore: true,
            router_sem_scale: 0.6,
            router_hnov_scale: 0.5,
            rotary_dim: 64,
            attn_output_gate: true,
            mrope_h: 11,
            mrope_w: 10,
            min_evict_pos: 64,
            router_mlp_rank: 0,
            router_prior_count: 0.0,
            router_block_carry: 0.0,
            allow_neg_eigval: false,
        };
        let t_pre = 128usize;
        let t_dec = 24usize;
        let t_total = t_pre + t_dec;
        let h = params.hidden_size;
        let q_dim = params.nh_q * 256;
        let qg_dim = params.nh_q * 512;
        let kv_dim = params.nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;

        let mut seed = 0x2026_54a9_5b07_f00du64;
        let mut rand_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            u * 2.0 * scale
        };
        let mut mk_bf16 = |n: usize, scale: f32| -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(rand_f32(scale))).collect()
        };

        let qn_zc = mk_bf16(256, 0.15);
        let kn_zc = mk_bf16(256, 0.15);
        let qn_fold: Vec<u16> = qn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let kn_fold: Vec<u16> = kn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let weights = ArkGdnLayerWeights::upload(
            &ctx,
            &stream,
            &mk_bf16(params.r_q * h, 0.04),
            &mk_bf16(params.r_q * q_dim, 0.04),
            &mk_bf16(params.r_k * h, 0.04),
            &mk_bf16(params.r_k * kv_dim, 0.04),
            &mk_bf16(params.r_v * h, 0.04),
            &mk_bf16(params.r_v * kv_dim, 0.04),
            Some(&qn_fold),
            Some(&kn_fold),
            &mk_bf16(params.nh_kv * h, 0.04),
            &[-1.1f32, -1.2],
            &[-0.9f32, -0.8],
            &mk_bf16(params.nh_kv * h, 0.04),
            &[-0.4f32, -0.5],
            &vec![0.7f32; q_dim],
            &mk_bf16(params.nh_kv * h, 0.04),
            &[0.1f32, -0.1],
            &[0.25f32; 10],
            &[-0.2f32, 0.1],
            &mk_bf16(params.nh_q * h, 0.04),
            &[0.0f32; 8],
            &[0.1f32; 8],
        )
        .unwrap();

        let d_x = upload_u16(&ctx, &stream, &mk_bf16(t_total * h, 0.5));
        let d_qkv = upload_u16(&ctx, &stream, &mk_bf16(t_total * qkv_stride, 0.4));
        let d_qn = upload_u16(&ctx, &stream, &qn_zc);
        let d_kn = upload_u16(&ctx, &stream, &kn_zc);

        let scratch = ArkGdnScratch::new(&ctx, &params, 64).unwrap();
        let mut st_ref = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 4).unwrap();
        let d_out_pre = ctx.alloc_device(t_pre * q_dim * 2).unwrap();
        for pos in (0..t_pre).step_by(64) {
            let c = (t_pre - pos).min(64);
            st_ref
                .ensure_pool_blocks(&ctx, &stream, params.nh_kv * (c.div_ceil(params.kv_block_size) + 1))
                .unwrap();
            ops.forward_ark_gdn_prefill_chunk_d256(
                &linear,
                &stream,
                &params,
                &weights,
                &st_ref,
                &scratch,
                d_x.at(pos * h * 2),
                d_qkv.at(pos * qkv_stride * 2),
                d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                0,
                d_out_pre.at(pos * q_dim * 2),
                c,
                pos,
                0,
                ArkGdnForceMode::Learned,
                1.0,
            )
            .unwrap();
        }
        let snap = st_ref.snapshot_to_host(&stream).unwrap();
        assert!(snap.used_blocks >= 8, "expected >=8 global KV blocks, got {}", snap.used_blocks);

        // Fresh state with tiny initial_blocks=1 forces dynamic pool growth during restore_from_host.
        let mut st_res = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 1).unwrap();
        assert!(st_res.cap_blocks < snap.used_blocks);
        let grew = st_res.restore_from_host(&ctx, &stream, &snap).unwrap();
        assert!(grew, "expected restore_from_host to grow global KV pool");
        assert!(st_res.cap_blocks >= snap.used_blocks);

        let d_out_ref = ctx.alloc_device(t_dec * q_dim * 2).unwrap();
        let d_out_res = ctx.alloc_device(t_dec * q_dim * 2).unwrap();
        for step in 0..t_dec {
            let t = t_pre + step;
            st_ref.ensure_pool_blocks(&ctx, &stream, params.nh_kv).unwrap();
            st_res.ensure_pool_blocks(&ctx, &stream, params.nh_kv).unwrap();
            ops.forward_ark_gdn_decode_d256(
                &linear,
                &stream,
                &params,
                &weights,
                &st_ref,
                &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(t * qkv_stride * 2),
                d_qkv.at((t * qkv_stride + qg_dim) * 2),
                d_qkv.at((t * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                d_out_ref.at(step * q_dim * 2),
                t,
                0,
                ArkGdnForceMode::Learned,
                1.0,
                0,
            )
            .unwrap();
            ops.forward_ark_gdn_decode_d256(
                &linear,
                &stream,
                &params,
                &weights,
                &st_res,
                &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(t * qkv_stride * 2),
                d_qkv.at((t * qkv_stride + qg_dim) * 2),
                d_qkv.at((t * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride,
                qkv_stride,
                d_qn.ptr(),
                d_kn.ptr(),
                d_out_res.at(step * q_dim * 2),
                t,
                0,
                ArkGdnForceMode::Learned,
                1.0,
                0,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(
            read_dev_u16(&stream, &d_out_ref, t_dec * q_dim),
            read_dev_u16(&stream, &d_out_res, t_dec * q_dim),
            "restored Ark-GDN decode outputs must be bit-exact"
        );
        assert_eq!(st_ref.read_kv_lens(&stream).unwrap(), st_res.read_kv_lens(&stream).unwrap());
        assert_eq!(
            read_dev_f32(&stream, &st_ref.d_eff, params.nh_kv),
            read_dev_f32(&stream, &st_res.d_eff, params.nh_kv)
        );

        // Corrupt snapshot validation checks:
        let mut bad_fixed = snap.clone();
        bad_fixed.fixed_state.pop();
        assert!(st_res.validate_snapshot(&bad_fixed).is_err());

        let mut bad_phys = snap.clone();
        bad_phys.block_table_used[0][0] = bad_phys.used_blocks as i32;
        assert!(st_res.validate_snapshot(&bad_phys).is_err());

        let mut bad_dup = snap.clone();
        bad_dup.block_table_used[0][1] = bad_dup.block_table_used[0][0];
        assert!(st_res.validate_snapshot(&bad_dup).is_err());

        let mut bad_neg = snap.clone();
        bad_neg.kv_lens[0] = -1;
        assert!(st_res.validate_snapshot(&bad_neg).is_err());

        let mut bad_pool = snap.clone();
        bad_pool.global_k_used.pop();
        assert!(st_res.validate_snapshot(&bad_pool).is_err());
    }

    #[test]
    fn ark_gdn_v5_all_features_prefill_decode_verify_and_snapshot_d256() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        let params = ArkGdnParams {
            hidden_size: 256,
            nh_q: 8,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 32,
            block_span: 8,
            kv_block_size: 16,
            r_q: 32,
            r_k: 32,
            r_v: 16,
            rope_theta: 10_000_000.0,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 256.0f32.powf(-0.5),
            qk_norm: true,
            add_one_norm: true,
            router_sem_zscore: true,
            router_sem_scale: 0.6,
            router_hnov_scale: 0.5,
            rotary_dim: 64,
            attn_output_gate: true,
            mrope_h: 11,
            mrope_w: 10,
            min_evict_pos: 48,
            router_mlp_rank: 32,
            router_prior_count: 16.0,
            router_block_carry: 0.25,
            allow_neg_eigval: true,
        };
        let t_pre = 264usize; // crosses min_evict_pos and multiple non-64 chunks
        let t_ver = 12usize;
        let t_acc = 9usize;
        let t_tail = 16usize;
        let t_total = t_pre + t_acc + t_tail;
        let t_alloc = t_pre + t_ver + t_tail;
        let h = params.hidden_size;
        let q_dim = params.nh_q * 256;
        let qg_dim = params.nh_q * 512;
        let kv_dim = params.nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;

        let mut seed = 0x5555_0123_cafe_babeu64;
        let mut rand_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            u * 2.0 * scale
        };
        let mut mk_bf16 = |n: usize, scale: f32| -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(rand_f32(scale))).collect()
        };

        let qn_zc = mk_bf16(256, 0.15);
        let kn_zc = mk_bf16(256, 0.15);
        let qn_fold: Vec<u16> = qn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let kn_fold: Vec<u16> = kn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let mlp_a = mk_bf16(params.router_mlp_rank * h, 0.08);
        let mlp_b = mk_bf16(params.nh_kv * params.router_mlp_rank, 0.08);
        let prior_mean = vec![0.15f32, -0.05];
        let prior_std = vec![0.85f32, 1.10];

        let weights = ArkGdnLayerWeights::upload_v5(
            &ctx,
            &stream,
            &mk_bf16(params.r_q * h, 0.04),
            &mk_bf16(params.r_q * q_dim, 0.04),
            &mk_bf16(params.r_k * h, 0.04),
            &mk_bf16(params.r_k * kv_dim, 0.04),
            &mk_bf16(params.r_v * h, 0.04),
            &mk_bf16(params.r_v * kv_dim, 0.04),
            Some(&qn_fold),
            Some(&kn_fold),
            &mk_bf16(params.nh_kv * h, 0.04),
            &[-1.2f32, -1.0],
            &[-0.8f32, -0.9],
            &mk_bf16(params.nh_kv * h, 0.04),
            &[-1.0f32, -0.8],
            &vec![0.7f32; q_dim],
            &mk_bf16(params.nh_kv * h, 0.04),
            &[0.1f32, -0.1],
            &[0.3f32; 10],
            &[0.05f32, 0.15],
            &mk_bf16(params.nh_q * h, 0.04),
            &[0.0f32; 8],
            &[0.15f32; 8],
            Some(&mlp_a),
            Some(&mlp_b),
            Some(&prior_mean),
            Some(&prior_std),
        )
        .unwrap();

        let d_x = upload_u16(&ctx, &stream, &mk_bf16(t_alloc * h, 0.5));
        let d_qkv = upload_u16(&ctx, &stream, &mk_bf16(t_alloc * qkv_stride, 0.35));
        let d_qn = upload_u16(&ctx, &stream, &qn_zc);
        let d_kn = upload_u16(&ctx, &stream, &kn_zc);

        let scratch = ArkGdnScratch::new(&ctx, &params, 192).unwrap();
        let vbufs = ArkGdnVerifyBufs::new(&ctx, &params, t_ver).unwrap();

        // 1. Scalar prefill (use_tc=false, use_wy=false) on non-multiple-of-64 chunks: [40, 73, 151]
        let chunk_lens = [40usize, 73, 151];
        assert_eq!(chunk_lens.iter().sum::<usize>(), t_pre);
        let mut st_sc = ArkGdnLayerState::new(&ctx, &stream, &params, t_alloc + 16, 16).unwrap();
        let d_out_sc = ctx.alloc_device(t_pre * q_dim * 2).unwrap();
        let mut pos = 0usize;
        for &c in &chunk_lens {
            st_sc.ensure_pool_blocks(&ctx, &stream, params.nh_kv * (c.div_ceil(params.kv_block_size) + 1)).unwrap();
            ops.forward_ark_gdn_prefill_chunk_d256_impl(
                &linear, &stream, &params, &weights, &st_sc, &scratch,
                d_x.at(pos * h * 2),
                d_qkv.at(pos * qkv_stride * 2),
                d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(), 0,
                d_out_sc.at(pos * q_dim * 2),
                c, pos, 0, ArkGdnForceMode::Learned, 1.0, false, false,
            ).unwrap();
            pos += c;
        }

        // 2. WY + TC prefill (use_tc=true, use_wy=true) on the same chunks
        let mut st_wy = ArkGdnLayerState::new(&ctx, &stream, &params, t_alloc + 16, 16).unwrap();
        let d_out_wy = ctx.alloc_device(t_pre * q_dim * 2).unwrap();
        let mut pos = 0usize;
        for &c in &chunk_lens {
            st_wy.ensure_pool_blocks(&ctx, &stream, params.nh_kv * (c.div_ceil(params.kv_block_size) + 1)).unwrap();
            ops.forward_ark_gdn_prefill_chunk_d256_impl(
                &linear, &stream, &params, &weights, &st_wy, &scratch,
                d_x.at(pos * h * 2),
                d_qkv.at(pos * qkv_stride * 2),
                d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(), 0,
                d_out_wy.at(pos * q_dim * 2),
                c, pos, 0, ArkGdnForceMode::Learned, 1.0, true, true,
            ).unwrap();
            pos += c;
        }

        // 3. Serial 1-token decode across full t_total (with zero-tax short-ctx < 48, then full >= 48)
        let mut st_dec = ArkGdnLayerState::new(&ctx, &stream, &params, t_alloc + 16, 16).unwrap();
        let d_out_dec = ctx.alloc_device(t_total * q_dim * 2).unwrap();
        for t in 0..t_total {
            st_dec.ensure_pool_blocks(&ctx, &stream, params.nh_kv).unwrap();
            ops.forward_ark_gdn_decode_d256(
                &linear, &stream, &params, &weights, &st_dec, &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(t * qkv_stride * 2),
                d_qkv.at((t * qkv_stride + qg_dim) * 2),
                d_qkv.at((t * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(),
                d_out_dec.at(t * q_dim * 2),
                t, 0, ArkGdnForceMode::Learned, 1.0, 0,
            ).unwrap();
        }

        // 4. Verify + commit on st_sc at pos=t_pre, then snapshot/restore and decode t_tail
        let d_out_ver = ctx.alloc_device(t_ver * q_dim * 2).unwrap();
        st_sc.ensure_pool_blocks(&ctx, &stream, params.nh_kv * 2).unwrap();
        ops.forward_ark_gdn_verify_d256(
            &linear, &stream, &params, &weights, &st_sc, &scratch, &vbufs,
            d_x.at(t_pre * h * 2),
            d_qkv.at(t_pre * qkv_stride * 2),
            d_qkv.at((t_pre * qkv_stride + qg_dim) * 2),
            d_qkv.at((t_pre * qkv_stride + qg_dim + kv_dim) * 2),
            qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(),
            d_out_ver.ptr(), t_ver, t_pre, 0, ArkGdnForceMode::Learned, 1.0, 0,
        ).unwrap();
        ops.commit_ark_gdn_verify_d256(
            &stream, &params, &weights, &st_sc, &scratch, &vbufs,
            t_acc, t_pre, ArkGdnForceMode::Learned, 1.0, 0,
        ).unwrap();

        let snap = st_sc.snapshot_to_host(&stream).unwrap();
        let mut st_snap = ArkGdnLayerState::new(&ctx, &stream, &params, t_alloc + 16, 2).unwrap();
        st_snap.restore_from_host(&ctx, &stream, &snap).unwrap();

        let d_out_tail_sc = ctx.alloc_device(t_tail * q_dim * 2).unwrap();
        let d_out_tail_snap = ctx.alloc_device(t_tail * q_dim * 2).unwrap();
        for s in 0..t_tail {
            let t = t_pre + t_acc + s;
            st_sc.ensure_pool_blocks(&ctx, &stream, params.nh_kv).unwrap();
            st_snap.ensure_pool_blocks(&ctx, &stream, params.nh_kv).unwrap();
            ops.forward_ark_gdn_decode_d256(
                &linear, &stream, &params, &weights, &st_sc, &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(t * qkv_stride * 2),
                d_qkv.at((t * qkv_stride + qg_dim) * 2),
                d_qkv.at((t * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(),
                d_out_tail_sc.at(s * q_dim * 2),
                t, 0, ArkGdnForceMode::Learned, 1.0, 0,
            ).unwrap();
            ops.forward_ark_gdn_decode_d256(
                &linear, &stream, &params, &weights, &st_snap, &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(t * qkv_stride * 2),
                d_qkv.at((t * qkv_stride + qg_dim) * 2),
                d_qkv.at((t * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(),
                d_out_tail_snap.at(s * q_dim * 2),
                t, 0, ArkGdnForceMode::Learned, 1.0, 0,
            ).unwrap();
        }
        stream.synchronize().unwrap();

        // Check routing parity: both prefill paths must agree on kept blocks and both promote + evict
        let kvl_wy = st_wy.read_kv_lens(&stream).unwrap();
        let deff_wy = read_dev_f32(&stream, &st_wy.d_eff, params.nh_kv);
        let ptail_sc = read_dev_f32(&stream, &st_sc.prev_blk_tail, params.nh_kv);
        let ptail_dec = read_dev_f32(&stream, &st_dec.prev_blk_tail, params.nh_kv);
        assert!(deff_wy.iter().all(|&v| v > 0.05), "V5 test must exercise GDN eviction, got d_eff={deff_wy:?}");
        assert!(kvl_wy.iter().all(|&v| v >= 48), "V5 test must exercise global KV promotion, got kv_lens={kvl_wy:?}");
        assert_eq!(st_sc.read_kv_lens(&stream).unwrap(), st_dec.read_kv_lens(&stream).unwrap());
        let (pt_max, _) = diff_f32_slices(&ptail_sc, &ptail_dec);
        assert!(pt_max < 1e-3, "prev_blk_tail drift between prefill+verify and decode: {pt_max}");

        // Compare WY+TC prefill vs scalar prefill on outputs
        let out_sc = read_dev_u16(&stream, &d_out_sc, t_pre * q_dim);
        let out_wy = read_dev_u16(&stream, &d_out_wy, t_pre * q_dim);
        let out_dec_all = read_dev_u16(&stream, &d_out_dec, t_total * q_dim);
        let (wy_sc_max, wy_sc_mean) = diff_bf16_slices(&out_wy, &out_sc);
        let (sc_dec_max, sc_dec_mean) = diff_bf16_slices(&out_sc, &out_dec_all[..t_pre * q_dim]);
        eprintln!(
            "V5 D=256 all-features: kv_lens={kvl_wy:?} d_eff={deff_wy:?} wy_vs_sc=(max={wy_sc_max:.2e}, mean={wy_sc_mean:.2e}) sc_vs_dec=(max={sc_dec_max:.2e}, mean={sc_dec_mean:.2e})"
        );
        assert!(
            wy_sc_max < 2e-2 && wy_sc_mean < 1e-3,
            "V5 D=256 WY+TC vs scalar prefill drift: max={wy_sc_max} mean={wy_sc_mean}"
        );
        assert!(
            sc_dec_max < 2e-2 && sc_dec_mean < 1e-3,
            "V5 D=256 scalar prefill vs decode drift: max={sc_dec_max} mean={sc_dec_mean}"
        );

        // Compare verify outputs (first t_acc rows) vs serial decode
        let out_ver = read_dev_u16(&stream, &d_out_ver, t_ver * q_dim);
        let (ver_max, ver_mean) = diff_bf16_slices(
            &out_ver[..t_acc * q_dim],
            &out_dec_all[t_pre * q_dim..(t_pre + t_acc) * q_dim],
        );
        assert!(ver_max < 2e-2 && ver_mean < 1e-3, "V5 D=256 verify vs decode drift: max={ver_max} mean={ver_mean}");

        // Compare post-commit tail decode vs continuous serial decode AND snapshot-restored bit-exactness
        let out_tail_sc = read_dev_u16(&stream, &d_out_tail_sc, t_tail * q_dim);
        let out_tail_snap = read_dev_u16(&stream, &d_out_tail_snap, t_tail * q_dim);
        assert_eq!(out_tail_sc, out_tail_snap, "V5 snapshot restore must be bit-exact including prev_blk_tail");
        let (tail_max, tail_mean) = diff_bf16_slices(
            &out_tail_sc,
            &out_dec_all[(t_pre + t_acc) * q_dim..t_total * q_dim],
        );
        assert!(tail_max < 2e-2 && tail_mean < 1e-3, "V5 post-commit tail vs decode drift: max={tail_max} mean={tail_mean}");
    }

    #[test]
    fn ark_gdn_v5_wy_tc_and_tc_global_merge_d128() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        let params = ArkGdnParams {
            hidden_size: 256,
            nh_q: 8,
            nh_kv: 2,
            head_dim: 128,
            sink_tokens: 4,
            local_window: 32,
            block_span: 8,
            kv_block_size: 16,
            r_q: 32,
            r_k: 32,
            r_v: 16,
            rope_theta: 1_000_000.0,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 128.0f32.powf(-0.5),
            qk_norm: true,
            add_one_norm: false,
            router_sem_zscore: true,
            router_sem_scale: 0.6,
            router_hnov_scale: 0.5,
            rotary_dim: 128,
            attn_output_gate: false,
            mrope_h: 0,
            mrope_w: 0,
            min_evict_pos: 40,
            router_mlp_rank: 32,
            router_prior_count: 16.0,
            router_block_carry: 0.25,
            allow_neg_eigval: true,
        };
        let chunk_lens = [73usize, 195];
        let t_total: usize = chunk_lens.iter().sum();
        let h = params.hidden_size;
        let q_dim = params.nh_q * 128;
        let kv_dim = params.nh_kv * 128;
        let qkv_stride = q_dim + 2 * kv_dim;

        let mut seed = 0x128d_5555_9999_0001u64;
        let mut rand_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            u * 2.0 * scale
        };
        let mut mk_bf16 = |n: usize, scale: f32| -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(rand_f32(scale))).collect()
        };

        let qn = mk_bf16(128, 0.15);
        let kn = mk_bf16(128, 0.15);
        let qn_ones: Vec<u16> = qn.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let kn_ones: Vec<u16> = kn.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let mlp_a = mk_bf16(params.router_mlp_rank * h, 0.08);
        let mlp_b = mk_bf16(params.nh_kv * params.router_mlp_rank, 0.08);
        let prior_mean = vec![0.1f32, -0.1];
        let prior_std = vec![0.9f32, 1.05];

        let weights = ArkGdnLayerWeights::upload_v5(
            &ctx, &stream,
            &mk_bf16(params.r_q * h, 0.04),
            &mk_bf16(params.r_q * q_dim, 0.04),
            &mk_bf16(params.r_k * h, 0.04),
            &mk_bf16(params.r_k * kv_dim, 0.04),
            &mk_bf16(params.r_v * h, 0.04),
            &mk_bf16(params.r_v * kv_dim, 0.04),
            Some(&qn_ones),
            Some(&kn_ones),
            &mk_bf16(params.nh_kv * h, 0.04),
            &[-1.1f32, -1.0],
            &[-0.8f32, -0.7],
            &mk_bf16(params.nh_kv * h, 0.04),
            &[-0.9f32, -0.7],
            &vec![0.75f32; q_dim],
            &mk_bf16(params.nh_kv * h, 0.04),
            &[0.05f32, -0.05],
            &[0.3f32; 10],
            &[0.0f32, 0.1],
            &mk_bf16(params.nh_q * h, 0.04),
            &[0.0f32; 8],
            &[0.15f32; 8],
            Some(&mlp_a),
            Some(&mlp_b),
            Some(&prior_mean),
            Some(&prior_std),
        )
        .unwrap();

        let d_x = upload_u16(&ctx, &stream, &mk_bf16(t_total * h, 0.5));
        let d_qkv = upload_u16(&ctx, &stream, &mk_bf16(t_total * qkv_stride, 0.35));
        let d_qn = upload_u16(&ctx, &stream, &qn_ones);
        let d_kn = upload_u16(&ctx, &stream, &kn_ones);
        let scratch = ArkGdnScratch::new(&ctx, &params, 256).unwrap();

        let run_mode = |use_tc: bool, use_wy: bool| -> (Vec<u16>, Vec<f32>, Vec<i32>) {
            let mut st = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 16).unwrap();
            let d_out = ctx.alloc_device(t_total * q_dim * 2).unwrap();
            let mut pos = 0usize;
            for &c in &chunk_lens {
                st.ensure_pool_blocks(&ctx, &stream, params.nh_kv * (c.div_ceil(params.kv_block_size) + 1)).unwrap();
                ops.forward_ark_gdn_prefill_chunk_d128_impl(
                    &linear, &stream, &params, &weights, &st, &scratch,
                    d_x.at(pos * h * 2),
                    d_qkv.at(pos * qkv_stride * 2),
                    d_qkv.at((pos * qkv_stride + q_dim) * 2),
                    d_qkv.at((pos * qkv_stride + q_dim + kv_dim) * 2),
                    qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(),
                    d_out.at(pos * q_dim * 2),
                    c, pos, ArkGdnForceMode::Learned, 1.0, use_tc, use_wy,
                ).unwrap();
                pos += c;
            }
            stream.synchronize().unwrap();
            let out = read_dev_u16(&stream, &d_out, t_total * q_dim);
            let gst = read_dev_f32(&stream, &st.gdn_state, params.nh_kv * 128 * 128);
            let kvl = st.read_kv_lens(&stream).unwrap();
            (out, gst, kvl)
        };

        let (out_ref, gst_ref, kvl_ref) = run_mode(false, false);
        let (out_tc, gst_tc, kvl_tc) = run_mode(true, false);
        let (out_wy, gst_wy, kvl_wy) = run_mode(false, true);
        let (out_both, gst_both, kvl_both) = run_mode(true, true);

        // Serial decode reference
        let mut st_dec = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 16).unwrap();
        let d_out_dec = ctx.alloc_device(t_total * q_dim * 2).unwrap();
        for t in 0..t_total {
            st_dec.ensure_pool_blocks(&ctx, &stream, params.nh_kv).unwrap();
            ops.forward_ark_gdn_decode_d128(
                &linear, &stream, &params, &weights, &st_dec, &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(t * qkv_stride * 2),
                d_qkv.at((t * qkv_stride + q_dim) * 2),
                d_qkv.at((t * qkv_stride + q_dim + kv_dim) * 2),
                qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(),
                d_out_dec.at(t * q_dim * 2),
                t, ArkGdnForceMode::Learned, 1.0, 0,
            ).unwrap();
        }
        stream.synchronize().unwrap();
        let out_dec = read_dev_u16(&stream, &d_out_dec, t_total * q_dim);
        let gst_dec = read_dev_f32(&stream, &st_dec.gdn_state, params.nh_kv * 128 * 128);

        assert_eq!(kvl_ref, kvl_tc);
        assert_eq!(kvl_ref, kvl_wy);
        assert_eq!(kvl_ref, kvl_both);
        assert_eq!(kvl_ref, st_dec.read_kv_lens(&stream).unwrap());
        assert!(kvl_ref.iter().all(|&v| v >= 40), "expected global KV promotions, got {kvl_ref:?}");
        let g_norm: f32 = gst_ref.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(g_norm > 0.5, "expected non-trivial GDN state norm, got {g_norm}");

        let (tc_max, tc_mean) = diff_bf16_slices(&out_tc, &out_ref);
        assert!(tc_max < 2e-2 && tc_mean < 1e-3, "D=128 TC global-merge vs scalar: max={tc_max} mean={tc_mean}");
        assert_eq!(gst_tc, gst_ref, "TC global-merge must not alter scalar GDN state");

        let (wy_max, wy_mean) = diff_bf16_slices(&out_wy, &out_ref);
        let (wy_st_max, wy_st_mean) = diff_f32_slices(&gst_wy, &gst_ref);
        let (both_max, both_mean) = diff_bf16_slices(&out_both, &out_dec);
        let (dec_st_max, dec_st_mean) = diff_f32_slices(&gst_both, &gst_dec);
        eprintln!(
            "V5 D=128 WY+TC: kv_lens={kvl_ref:?} tc=(max={tc_max:.2e}, mean={tc_mean:.2e}) wy_out=(max={wy_max:.2e}, mean={wy_mean:.2e}) wy_st=(max={wy_st_max:.2e}, mean={wy_st_mean:.2e}) both_vs_dec=(max={both_max:.2e}, mean={both_mean:.2e})"
        );
        assert!(wy_max < 2e-2 && wy_mean < 1e-3, "D=128 WY TC GDN out vs scalar: max={wy_max} mean={wy_mean}");
        assert!(wy_st_max < 2e-2 && wy_st_mean < 2e-3, "D=128 WY TC GDN state vs scalar: max={wy_st_max} mean={wy_st_mean}");
        assert!(both_max < 2e-2 && both_mean < 1e-3, "D=128 V5 WY+TC vs decode: max={both_max} mean={both_mean}");
        assert!(dec_st_max < 2e-2 && dec_st_mean < 2e-3, "D=128 V5 WY state vs decode: max={dec_st_max} mean={dec_st_mean}");
    }

    #[test]
    fn ark_gdn_zero_tax_short_ctx_crossing_min_evict_pos_exact() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        // Non-block-aligned min_evict_pos=72 with S=4, W=32, B_span=8 -> blocks 4..76 force-kept.
        // We poison scratch.q_r, k_r, v_r, o_gdn with NaN before every short-ctx step (t < 72)
        // and verify bit-for-bit equality against running the full path (skip_gdn_override=Some(false))
        // from t=0..144 (crossing both min_evict_pos=72 and min_evict_pos+W=104!).
        let params = ArkGdnParams {
            hidden_size: 256,
            nh_q: 8,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 32,
            block_span: 8,
            kv_block_size: 16,
            r_q: 32,
            r_k: 32,
            r_v: 16,
            rope_theta: 10_000_000.0,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 256.0f32.powf(-0.5),
            qk_norm: true,
            add_one_norm: true,
            router_sem_zscore: true,
            router_sem_scale: 0.6,
            router_hnov_scale: 0.5,
            rotary_dim: 64,
            attn_output_gate: true,
            mrope_h: 11,
            mrope_w: 10,
            min_evict_pos: 72,
            router_mlp_rank: 16,
            router_prior_count: 16.0,
            router_block_carry: 0.25,
            allow_neg_eigval: true,
        };
        let t_total = 144usize;
        let h = params.hidden_size;
        let q_dim = params.nh_q * 256;
        let qg_dim = params.nh_q * 512;
        let kv_dim = params.nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;

        let mut seed = 0x0a0a_7777_beef_1234u64;
        let mut rand_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            u * 2.0 * scale
        };
        let mut mk_bf16 = |n: usize, scale: f32| -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(rand_f32(scale))).collect()
        };

        let qn_zc = mk_bf16(256, 0.15);
        let kn_zc = mk_bf16(256, 0.15);
        let qn_fold: Vec<u16> = qn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let kn_fold: Vec<u16> = kn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let weights = ArkGdnLayerWeights::upload_v5(
            &ctx, &stream,
            &mk_bf16(params.r_q * h, 0.04),
            &mk_bf16(params.r_q * q_dim, 0.04),
            &mk_bf16(params.r_k * h, 0.04),
            &mk_bf16(params.r_k * kv_dim, 0.04),
            &mk_bf16(params.r_v * h, 0.04),
            &mk_bf16(params.r_v * kv_dim, 0.04),
            Some(&qn_fold),
            Some(&kn_fold),
            &mk_bf16(params.nh_kv * h, 0.04),
            &[-1.1f32, -1.2],
            &[-0.8f32, -0.7],
            &mk_bf16(params.nh_kv * h, 0.04),
            &[-0.9f32, -0.8],
            &vec![0.7f32; q_dim],
            &mk_bf16(params.nh_kv * h, 0.04),
            &[0.1f32, -0.1],
            &[0.25f32; 10],
            &[5.0f32, 5.0], // force eviction immediately after min_evict_pos
            &mk_bf16(params.nh_q * h, 0.04),
            &[0.0f32; 8],
            &[0.15f32; 8],
            Some(&mk_bf16(params.router_mlp_rank * h, 0.08)),
            Some(&mk_bf16(params.nh_kv * params.router_mlp_rank, 0.08)),
            Some(&[0.0f32, 0.0]),
            Some(&[1.0f32, 1.0]),
        )
        .unwrap();

        let d_x = upload_u16(&ctx, &stream, &mk_bf16(t_total * h, 0.5));
        let d_qkv = upload_u16(&ctx, &stream, &mk_bf16(t_total * qkv_stride, 0.35));
        let d_qn = upload_u16(&ctx, &stream, &qn_zc);
        let d_kn = upload_u16(&ctx, &stream, &kn_zc);
        let scratch = ArkGdnScratch::new(&ctx, &params, 128).unwrap();

        let nan_q_r = vec![0x7fc0u16; scratch.q_r.len() / 2];
        let nan_k_r = vec![0x7fc0u16; scratch.k_r.len() / 2];
        let nan_v_r = vec![0x7fc0u16; scratch.v_r.len() / 2];
        let nan_o_gdn = vec![f32::NAN; scratch.o_gdn.len() / 4];

        let mut st_fast = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 16).unwrap();
        let mut st_full = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 16).unwrap();
        // Poison ring_k_r / ring_v_r in st_fast to prove short-ctx promoted slots are NEVER read by GDN!
        let nan_ring_kr = vec![0x7fc0u16; st_fast.ring_k_r.len() / 2];
        let nan_ring_vr = vec![0x7fc0u16; st_fast.ring_v_r.len() / 2];
        let poison_u16 = |buf: &DeviceBuf, data: &[u16]| unsafe {
            stream
                .htod_async(buf.ptr(), data.as_ptr() as *const u8, data.len() * 2)
                .unwrap();
        };
        let poison_f32 = |buf: &DeviceBuf, data: &[f32]| unsafe {
            stream
                .htod_async(buf.ptr(), data.as_ptr() as *const u8, data.len() * 4)
                .unwrap();
        };
        poison_u16(&st_fast.ring_k_r, &nan_ring_kr);
        poison_u16(&st_fast.ring_v_r, &nan_ring_vr);

        let d_out_fast = ctx.alloc_device(t_total * q_dim * 2).unwrap();
        let d_out_full = ctx.alloc_device(t_total * q_dim * 2).unwrap();

        for t in 0..t_total {
            st_fast.ensure_pool_blocks(&ctx, &stream, params.nh_kv).unwrap();
            st_full.ensure_pool_blocks(&ctx, &stream, params.nh_kv).unwrap();
            if t + 1 <= params.min_evict_pos {
                // Poison GDN scratch before every short-ctx step!
                poison_u16(&scratch.q_r, &nan_q_r[..q_dim]);
                poison_u16(&scratch.k_r, &nan_k_r[..kv_dim]);
                poison_u16(&scratch.v_r, &nan_v_r[..kv_dim]);
                poison_f32(&scratch.o_gdn, &nan_o_gdn[..q_dim]);
            }
            ops.forward_ark_gdn_decode_d256_ex(
                &linear, &stream, &params, &weights, &st_fast, &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(t * qkv_stride * 2),
                d_qkv.at((t * qkv_stride + qg_dim) * 2),
                d_qkv.at((t * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(),
                d_out_fast.at(t * q_dim * 2),
                t, 0, ArkGdnForceMode::Learned, 1.0, 0,
                None, // auto zero-tax short-ctx for t + 1 <= min_evict_pos
            ).unwrap();
            ops.forward_ark_gdn_decode_d256_ex(
                &linear, &stream, &params, &weights, &st_full, &scratch,
                d_x.at(t * h * 2),
                d_qkv.at(t * qkv_stride * 2),
                d_qkv.at((t * qkv_stride + qg_dim) * 2),
                d_qkv.at((t * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(),
                d_out_full.at(t * q_dim * 2),
                t, 0, ArkGdnForceMode::Learned, 1.0, 0,
                Some(false), // force full GDN computation on every step
            ).unwrap();
        }
        stream.synchronize().unwrap();

        let out_fast = read_dev_u16(&stream, &d_out_fast, t_total * q_dim);
        let out_full = read_dev_u16(&stream, &d_out_full, t_total * q_dim);
        assert!(
            out_fast.iter().all(|&u| bf16_to_f32(u).is_finite()),
            "zero-tax short-ctx leaked NaN from poisoned GDN buffers!"
        );
        assert_eq!(out_fast, out_full, "zero-tax short-ctx decode must be BIT-EXACT across min_evict_pos");
        assert_eq!(st_fast.read_kv_lens(&stream).unwrap(), st_full.read_kv_lens(&stream).unwrap());
        let gst_fast = read_dev_f32(&stream, &st_fast.gdn_state, params.nh_kv * 256 * 256);
        let gst_full = read_dev_f32(&stream, &st_full.gdn_state, params.nh_kv * 256 * 256);
        assert!(gst_fast.iter().all(|v| v.is_finite()), "gdn_state has NaN after crossing min_evict_pos");
        assert_eq!(gst_fast, gst_full, "gdn_state must be BIT-EXACT after crossing min_evict_pos");
        assert!(gst_fast.iter().map(|v| v * v).sum::<f32>() > 0.1, "expected active GDN after min_evict_pos+W");

        // Also test chunked prefill crossing min_evict_pos with poisoned ring_k_r/ring_v_r under WY TC!
        let mut st_pf = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 16).unwrap();
        poison_u16(&st_pf.ring_k_r, &nan_ring_kr);
        poison_u16(&st_pf.ring_v_r, &nan_ring_vr);
        let d_out_pf = ctx.alloc_device(t_total * q_dim * 2).unwrap();
        for &(pos0, c) in &[(0usize, 72usize), (72usize, 72usize)] {
            st_pf.ensure_pool_blocks(&ctx, &stream, params.nh_kv * (c.div_ceil(params.kv_block_size) + 1)).unwrap();
            ops.forward_ark_gdn_prefill_chunk_d256_impl(
                &linear, &stream, &params, &weights, &st_pf, &scratch,
                d_x.at(pos0 * h * 2),
                d_qkv.at(pos0 * qkv_stride * 2),
                d_qkv.at((pos0 * qkv_stride + qg_dim) * 2),
                d_qkv.at((pos0 * qkv_stride + qg_dim + kv_dim) * 2),
                qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(), 0,
                d_out_pf.at(pos0 * q_dim * 2),
                c, pos0, 0, ArkGdnForceMode::Learned, 1.0, true, true,
            ).unwrap();
        }
        stream.synchronize().unwrap();
        let out_pf = read_dev_u16(&stream, &d_out_pf, t_total * q_dim);
        let gst_pf = read_dev_f32(&stream, &st_pf.gdn_state, params.nh_kv * 256 * 256);
        assert!(out_pf.iter().all(|&u| bf16_to_f32(u).is_finite()), "WY prefill leaked NaN across min_evict_pos");
        assert!(gst_pf.iter().all(|v| v.is_finite()), "WY gdn_state leaked NaN across min_evict_pos");
        let (pf_max, pf_mean) = diff_bf16_slices(&out_pf, &out_full);
        let (st_max, st_mean) = diff_f32_slices(&gst_pf, &gst_full);
        assert!(pf_max < 2e-2 && pf_mean < 1e-3, "WY prefill crossing min_evict_pos drift: max={pf_max} mean={pf_mean}");
        assert!(st_max < 2e-2 && st_mean < 2e-3, "WY gdn_state crossing min_evict_pos drift: max={st_max} mean={st_mean}");
    }

    #[test]
    fn ark_gdn_wy_tc_allow_neg_eigval_stress_d256() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        for allow_neg in [false, true] {
            let params = ArkGdnParams {
                hidden_size: 256,
                nh_q: 8,
                nh_kv: 2,
                head_dim: 256,
                sink_tokens: 4,
                local_window: 32,
                block_span: 8,
                kv_block_size: 16,
                r_q: 32,
                r_k: 32,
                r_v: 16,
                rope_theta: 10_000_000.0,
                rope_linear_factor: 1.0,
                rms_norm_eps: 1e-6,
                attn_scale: 256.0f32.powf(-0.5),
                qk_norm: true,
                add_one_norm: true,
                router_sem_zscore: true,
                router_sem_scale: 0.6,
                router_hnov_scale: 0.5,
                rotary_dim: 64,
                attn_output_gate: true,
                mrope_h: 11,
                mrope_w: 10,
                min_evict_pos: 0,
                router_mlp_rank: 32,
                router_prior_count: 16.0,
                router_block_carry: 0.25,
                allow_neg_eigval: allow_neg,
            };
            let chunk_lens = [64usize, 65, 191, 256];
            let t_total: usize = chunk_lens.iter().sum();
            let h = params.hidden_size;
            let q_dim = params.nh_q * 256;
            let qg_dim = params.nh_q * 512;
            let kv_dim = params.nh_kv * 256;
            let qkv_stride = qg_dim + 2 * kv_dim;

            let mut seed = if allow_neg { 0xdead_beef_0002u64 } else { 0xdead_beef_0001u64 };
            let mut rand_f32 = |scale: f32| -> f32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
                u * 2.0 * scale
            };
            let mut mk_bf16 = |n: usize, scale: f32| -> Vec<u16> {
                (0..n).map(|_| f32_to_bf16(rand_f32(scale))).collect()
            };

            let qn_zc = mk_bf16(256, 0.15);
            let kn_zc = mk_bf16(256, 0.15);
            let qn_fold: Vec<u16> = qn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
            let kn_fold: Vec<u16> = kn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
            let weights = ArkGdnLayerWeights::upload_v5(
                &ctx, &stream,
                &mk_bf16(params.r_q * h, 0.04),
                &mk_bf16(params.r_q * q_dim, 0.04),
                &mk_bf16(params.r_k * h, 0.04),
                &mk_bf16(params.r_k * kv_dim, 0.04),
                &mk_bf16(params.r_v * h, 0.04),
                &mk_bf16(params.r_v * kv_dim, 0.04),
                Some(&qn_fold),
                Some(&kn_fold),
                &mk_bf16(params.nh_kv * h, 0.04),
                &[-1.0f32, -1.3],
                &[-0.6f32, -0.8],
                &mk_bf16(params.nh_kv * h, 0.05),
                // Positive b_proj_bias exercises beta > 1.0 (negative Householder eigenvalues) when allow_neg=true!
                &[0.3f32, -0.4],
                &vec![0.75f32; q_dim],
                &mk_bf16(params.nh_kv * h, 0.04),
                &[0.0f32, 0.0],
                &[0.25f32; 10],
                &[0.2f32, 0.3],
                &mk_bf16(params.nh_q * h, 0.04),
                &[0.0f32; 8],
                &[0.2f32; 8],
                Some(&mk_bf16(params.router_mlp_rank * h, 0.08)),
                Some(&mk_bf16(params.nh_kv * params.router_mlp_rank, 0.08)),
                Some(&[0.0f32, 0.0]),
                Some(&[1.0f32, 1.0]),
            )
            .unwrap();

            let d_x = upload_u16(&ctx, &stream, &mk_bf16(t_total * h, 0.5));
            let d_qkv = upload_u16(&ctx, &stream, &mk_bf16(t_total * qkv_stride, 0.35));
            let d_qn = upload_u16(&ctx, &stream, &qn_zc);
            let d_kn = upload_u16(&ctx, &stream, &kn_zc);
            let scratch = ArkGdnScratch::new(&ctx, &params, 256).unwrap();

            let mut st_sc = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 32).unwrap();
            let mut st_wy = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 32).unwrap();
            let d_out_sc = ctx.alloc_device(t_total * q_dim * 2).unwrap();
            let d_out_wy = ctx.alloc_device(t_total * q_dim * 2).unwrap();

            let mut pos = 0usize;
            for &c in &chunk_lens {
                let need = params.nh_kv * (c.div_ceil(params.kv_block_size) + 1);
                st_sc.ensure_pool_blocks(&ctx, &stream, need).unwrap();
                st_wy.ensure_pool_blocks(&ctx, &stream, need).unwrap();
                ops.forward_ark_gdn_prefill_chunk_d256_impl(
                    &linear, &stream, &params, &weights, &st_sc, &scratch,
                    d_x.at(pos * h * 2),
                    d_qkv.at(pos * qkv_stride * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                    qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(), 0,
                    d_out_sc.at(pos * q_dim * 2),
                    c, pos, 0, ArkGdnForceMode::Learned, 1.0, false, false,
                ).unwrap();
                ops.forward_ark_gdn_prefill_chunk_d256_impl(
                    &linear, &stream, &params, &weights, &st_wy, &scratch,
                    d_x.at(pos * h * 2),
                    d_qkv.at(pos * qkv_stride * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                    qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(), 0,
                    d_out_wy.at(pos * q_dim * 2),
                    c, pos, 0, ArkGdnForceMode::Learned, 1.0, false, true,
                ).unwrap();
                pos += c;
            }
            stream.synchronize().unwrap();

            let out_sc = read_dev_u16(&stream, &d_out_sc, t_total * q_dim);
            let out_wy = read_dev_u16(&stream, &d_out_wy, t_total * q_dim);
            let gst_sc = read_dev_f32(&stream, &st_sc.gdn_state, params.nh_kv * 256 * 256);
            let gst_wy = read_dev_f32(&stream, &st_wy.gdn_state, params.nh_kv * 256 * 256);
            let (o_max, o_mean) = diff_bf16_slices(&out_wy, &out_sc);
            let (s_max, s_mean) = diff_f32_slices(&gst_wy, &gst_sc);
            eprintln!(
                "D=256 WY stress (allow_neg={allow_neg}): out=(max={o_max:.2e}, mean={o_mean:.2e}) state=(max={s_max:.2e}, mean={s_mean:.2e})"
            );
            assert!(
                o_max < 2e-2 && o_mean < 1e-3,
                "D=256 WY stress (allow_neg={allow_neg}) out drift: max={o_max} mean={o_mean}"
            );
            assert!(
                s_max < 3e-2 && s_mean < 2e-3,
                "D=256 WY stress (allow_neg={allow_neg}) state drift: max={s_max} mean={s_mean}"
            );
        }
    }

    #[test]
    fn ark_gdn_wy_tc_allow_neg_eigval_repeated_keys_4096_d256() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();

        // Reproduce the adversarial repeated-key, beta~2, weak-decay regime over 4096 tokens
        // where BF16-rounded T = (I+A)^{-1} or |k_bf|^2 > 1 diverges exponentially.
        // mode: 0 = random constant key, 1 = 3-equal-entry key (|k_bf|^2 = 1.0027 > 1).
        let cases: &[(&str, u8, f32, f32, f32)] = &[
            ("identical_b5_a-9", 0, 0.0, 5.0, -9.0),
            ("identical_b5_a-6", 0, 0.0, 5.0, -6.0),
            ("identical_b6.5_a-5", 0, 0.0, 6.5, -5.0),
            ("identical_b6.5_a-9", 0, 0.0, 6.5, -9.0),
            ("three_equal_b6.5_a-9", 1, 0.0, 6.5, -9.0),
            ("noise0.2pct_b5_a-9", 0, 0.002, 5.0, -9.0),
        ];

        let params = ArkGdnParams {
            hidden_size: 128,
            nh_q: 4,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 32,
            block_span: 8,
            kv_block_size: 16,
            r_q: 16,
            r_k: 16,
            r_v: 16,
            rope_theta: 10_000_000.0,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 256.0f32.powf(-0.5),
            qk_norm: true,
            add_one_norm: true,
            router_sem_zscore: true,
            router_sem_scale: 0.6,
            router_hnov_scale: 0.0,
            rotary_dim: 64,
            attn_output_gate: true,
            mrope_h: 11,
            mrope_w: 10,
            min_evict_pos: 0,
            router_mlp_rank: 0,
            router_prior_count: 16.0,
            router_block_carry: 0.25,
            allow_neg_eigval: true,
        };
        let t_total = 4096usize;
        let chunk = 512usize;
        let h = params.hidden_size;
        let q_dim = params.nh_q * 256;
        let qg_dim = params.nh_q * 512;
        let kv_dim = params.nh_kv * 256;
        let qkv_stride = qg_dim + 2 * kv_dim;

        let mut seed = 0x4096_aaaa_bbbb_0001u64;
        let mut rand_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            u * 2.0 * scale
        };

        // Base constant row repeated across all 4096 tokens (plus optional 0.2% noise)
        let base_x: Vec<f32> = (0..h).map(|_| rand_f32(0.5)).collect();
        let base_qkv: Vec<f32> = (0..qkv_stride).map(|_| rand_f32(0.4)).collect();
        let qn_zc: Vec<u16> = (0..256).map(|_| f32_to_bf16(rand_f32(0.1))).collect();
        let kn_zc: Vec<u16> = (0..256).map(|_| f32_to_bf16(rand_f32(0.1))).collect();
        let qn_fold: Vec<u16> = qn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let kn_fold: Vec<u16> = kn_zc.iter().map(|&u| f32_to_bf16(1.0 + bf16_to_f32(u))).collect();
        let d_qn = upload_u16(&ctx, &stream, &qn_zc);
        let d_kn = upload_u16(&ctx, &stream, &kn_zc);
        let scratch = ArkGdnScratch::new(&ctx, &params, chunk).unwrap();

        // Also validate upload_v5 rejects mismatched/unpaired V5 weights.
        let zeros_u16 = |n: usize| vec![0u16; n];
        let bad = ArkGdnLayerWeights::upload_v5(
            &ctx, &stream,
            &zeros_u16(params.r_q * h), &zeros_u16(params.r_q * q_dim),
            &zeros_u16(params.r_k * h), &zeros_u16(params.r_k * kv_dim),
            &zeros_u16(params.r_v * h), &zeros_u16(params.r_v * kv_dim),
            None, None,
            &zeros_u16(params.nh_kv * h), &[-1.0, -1.0], &[0.0, 0.0],
            &zeros_u16(params.nh_kv * h), &[0.0, 0.0], &vec![1.0; q_dim],
            &zeros_u16(params.nh_kv * h), &[0.0, 0.0], &[0.0; 6], &[0.0, 0.0],
            &zeros_u16(params.nh_q * h), &[0.0; 4], &[0.0; 4],
            Some(&zeros_u16(16 * h)), None, None, None,
        );
        assert!(bad.is_err(), "unpaired router_mlp_a without router_mlp_b must fail");

        let ones_256 = vec![f32_to_bf16(1.0); 256];
        for &(label, mode, noise, b_bias, a_log_v) in cases {
            let mut row_qkv = base_qkv.clone();
            if mode == 1 {
                // Exact 3-equal-entry K vector per KV head: 1/sqrt(3) = 0.57735 -> BF16 0.578125 -> 3 * 0.578125^2 = 1.0026855 > 1!
                for hkv in 0..params.nh_kv {
                    let k_off = qg_dim + hkv * 256;
                    for d in 0..256 {
                        row_qkv[k_off + d] = if d < 3 { 1.0 } else { 0.0 };
                    }
                }
            }
            let mut x_host = Vec::with_capacity(t_total * h);
            let mut qkv_host = Vec::with_capacity(t_total * qkv_stride);
            for _ in 0..t_total {
                for &v in &base_x {
                    let nv = if noise > 0.0 { v + rand_f32(noise) } else { v };
                    x_host.push(f32_to_bf16(nv));
                }
                for &v in &row_qkv {
                    let nv = if noise > 0.0 { v + rand_f32(noise) } else { v };
                    qkv_host.push(f32_to_bf16(nv));
                }
            }
            let d_x = upload_u16(&ctx, &stream, &x_host);
            let d_qkv = upload_u16(&ctx, &stream, &qkv_host);

            // Force every block to evict into GDN (thr=10.0) with zero proj weights on a/b so
            // g = -exp(a_log_v) * softplus(dt_bias) and beta = 2 * sigmoid(b_bias) are exact.
            let kn_rec = if mode == 1 { &ones_256 } else { &kn_fold };
            let weights = ArkGdnLayerWeights::upload_v5(
                &ctx, &stream,
                &zeros_u16(params.r_q * h), &zeros_u16(params.r_q * q_dim),
                &zeros_u16(params.r_k * h), &zeros_u16(params.r_k * kv_dim),
                &zeros_u16(params.r_v * h), &zeros_u16(params.r_v * kv_dim),
                Some(&qn_fold), Some(kn_rec),
                &zeros_u16(params.nh_kv * h), &[a_log_v, a_log_v], &[0.0, 0.0],
                &zeros_u16(params.nh_kv * h), &[b_bias, b_bias], &vec![0.75; q_dim],
                &zeros_u16(params.nh_kv * h), &[0.0, 0.0], &[0.25; 6], &[10.0, 10.0],
                &zeros_u16(params.nh_q * h), &[0.0; 4], &[0.2; 4],
                None, None, Some(&[0.0, 0.0]), Some(&[1.0, 1.0]),
            )
            .unwrap();

            let mut st_sc = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 8).unwrap();
            let mut st_wy = ArkGdnLayerState::new(&ctx, &stream, &params, t_total + 16, 8).unwrap();
            let d_out_sc = ctx.alloc_device(t_total * q_dim * 2).unwrap();
            let d_out_wy = ctx.alloc_device(t_total * q_dim * 2).unwrap();

            for pos in (0..t_total).step_by(chunk) {
                let c = (t_total - pos).min(chunk);
                st_sc.ensure_pool_blocks(&ctx, &stream, 4).unwrap();
                st_wy.ensure_pool_blocks(&ctx, &stream, 4).unwrap();
                ops.forward_ark_gdn_prefill_chunk_d256_impl(
                    &linear, &stream, &params, &weights, &st_sc, &scratch,
                    d_x.at(pos * h * 2),
                    d_qkv.at(pos * qkv_stride * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                    qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(), 0,
                    d_out_sc.at(pos * q_dim * 2),
                    c, pos, 0, ArkGdnForceMode::Learned, 1.0, false, false,
                ).unwrap();
                ops.forward_ark_gdn_prefill_chunk_d256_impl(
                    &linear, &stream, &params, &weights, &st_wy, &scratch,
                    d_x.at(pos * h * 2),
                    d_qkv.at(pos * qkv_stride * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim) * 2),
                    d_qkv.at((pos * qkv_stride + qg_dim + kv_dim) * 2),
                    qkv_stride, qkv_stride, d_qn.ptr(), d_kn.ptr(), 0,
                    d_out_wy.at(pos * q_dim * 2),
                    c, pos, 0, ArkGdnForceMode::Learned, 1.0, false, true,
                ).unwrap();
            }
            stream.synchronize().unwrap();

            let out_sc = read_dev_u16(&stream, &d_out_sc, t_total * q_dim);
            let out_wy = read_dev_u16(&stream, &d_out_wy, t_total * q_dim);
            let gst_sc = read_dev_f32(&stream, &st_sc.gdn_state, params.nh_kv * 256 * 256);
            let gst_wy = read_dev_f32(&stream, &st_wy.gdn_state, params.nh_kv * 256 * 256);
            assert!(gst_wy.iter().all(|v| v.is_finite()), "{label}: WY state non-finite");
            let o_num: f64 = out_sc.iter().zip(out_wy.iter()).map(|(&a, &b)| {
                let d = (bf16_to_f32(a) - bf16_to_f32(b)) as f64;
                d * d
            }).sum::<f64>().sqrt();
            let o_den: f64 = out_sc.iter().map(|&a| { let v = bf16_to_f32(a) as f64; v * v }).sum::<f64>().sqrt().max(1e-12);
            let s_num: f64 = gst_sc.iter().zip(gst_wy.iter()).map(|(&a, &b)| { let d = (a - b) as f64; d * d }).sum::<f64>().sqrt();
            let s_den: f64 = gst_sc.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt().max(1e-12);
            let o_rel = o_num / o_den;
            let s_rel = s_num / s_den;
            eprintln!("WY repeated-key 4096 [{label}]: out_rel={o_rel:.3e} state_rel={s_rel:.3e}");
            assert!(o_rel < 5e-2, "{label}: WY output diverged rel={o_rel:.3e}");
            assert!(s_rel < 2.0, "{label}: WY state diverged rel={s_rel:.3e}");
        }

        // Also test D=128 identical-key (b=6.5 -> beta=2.0, a=-9.0) over 32,768 tokens!
        {
            let p128 = ArkGdnParams {
                head_dim: 128,
                attn_scale: 128.0f32.powf(-0.5),
                add_one_norm: false,
                rotary_dim: 128,
                attn_output_gate: false,
                mrope_h: 0,
                mrope_w: 0,
                ..params
            };
            let t32k = 32_768usize;
            let c32k = 1024usize;
            let q128 = p128.nh_q * 128;
            let kv128 = p128.nh_kv * 128;
            let s128 = q128 + 2 * kv128;
            let ones_128 = vec![f32_to_bf16(1.0); 128];
            let d_qn128 = upload_u16(&ctx, &stream, &ones_128);
            let d_kn128 = upload_u16(&ctx, &stream, &ones_128);
            let sc128 = ArkGdnScratch::new(&ctx, &p128, c32k).unwrap();

            let row_x128: Vec<u16> = base_x.iter().map(|&v| f32_to_bf16(v)).collect();
            let mut row_qkv128: Vec<u16> = (0..s128).map(|_| f32_to_bf16(rand_f32(0.4))).collect();
            // Include 3-equal-entry key on head 1 and random constant key on head 0.
            for d in 0..128 {
                row_qkv128[q128 + 128 + d] = f32_to_bf16(if d < 3 { 1.0 } else { 0.0 });
            }
            let x_chunk: Vec<u16> = (0..c32k).flat_map(|_| row_x128.iter().copied()).collect();
            let qkv_chunk: Vec<u16> = (0..c32k).flat_map(|_| row_qkv128.iter().copied()).collect();
            let d_x128 = upload_u16(&ctx, &stream, &x_chunk);
            let d_qkv128 = upload_u16(&ctx, &stream, &qkv_chunk);

            let w128 = ArkGdnLayerWeights::upload_v5(
                &ctx, &stream,
                &zeros_u16(p128.r_q * h), &zeros_u16(p128.r_q * q128),
                &zeros_u16(p128.r_k * h), &zeros_u16(p128.r_k * kv128),
                &zeros_u16(p128.r_v * h), &zeros_u16(p128.r_v * kv128),
                Some(&ones_128), Some(&ones_128),
                &zeros_u16(p128.nh_kv * h), &[-9.0, -9.0], &[0.0, 0.0],
                &zeros_u16(p128.nh_kv * h), &[6.5, 6.5], &vec![0.75; q128],
                &zeros_u16(p128.nh_kv * h), &[0.0, 0.0], &[0.25; 6], &[10.0, 10.0],
                &zeros_u16(p128.nh_q * h), &[0.0; 4], &[0.2; 4],
                None, None, Some(&[0.0, 0.0]), Some(&[1.0, 1.0]),
            )
            .unwrap();

            let mut st_sc = ArkGdnLayerState::new(&ctx, &stream, &p128, t32k + 16, 8).unwrap();
            let mut st_wy = ArkGdnLayerState::new(&ctx, &stream, &p128, t32k + 16, 8).unwrap();
            let d_out_sc = ctx.alloc_device(c32k * q128 * 2).unwrap();
            let d_out_wy = ctx.alloc_device(c32k * q128 * 2).unwrap();

            let mut o_num_4k = 0.0f64;
            let mut o_den_4k = 0.0f64;
            for pos in (0..t32k).step_by(c32k) {
                st_sc.ensure_pool_blocks(&ctx, &stream, 4).unwrap();
                st_wy.ensure_pool_blocks(&ctx, &stream, 4).unwrap();
                ops.forward_ark_gdn_prefill_chunk_d128_impl(
                    &linear, &stream, &p128, &w128, &st_sc, &sc128,
                    d_x128.ptr(), d_qkv128.ptr(),
                    d_qkv128.at(q128 * 2), d_qkv128.at((q128 + kv128) * 2),
                    s128, s128, d_qn128.ptr(), d_kn128.ptr(),
                    d_out_sc.ptr(), c32k, pos, ArkGdnForceMode::Learned, 1.0, false, false,
                ).unwrap();
                ops.forward_ark_gdn_prefill_chunk_d128_impl(
                    &linear, &stream, &p128, &w128, &st_wy, &sc128,
                    d_x128.ptr(), d_qkv128.ptr(),
                    d_qkv128.at(q128 * 2), d_qkv128.at((q128 + kv128) * 2),
                    s128, s128, d_qn128.ptr(), d_kn128.ptr(),
                    d_out_wy.ptr(), c32k, pos, ArkGdnForceMode::Learned, 1.0, false, true,
                ).unwrap();
                if pos < 4096 {
                    stream.synchronize().unwrap();
                    let osc4 = read_dev_u16(&stream, &d_out_sc, c32k * q128);
                    let owy4 = read_dev_u16(&stream, &d_out_wy, c32k * q128);
                    for (&a, &b) in osc4.iter().zip(owy4.iter()) {
                        let va = bf16_to_f32(a) as f64;
                        let d = va - (bf16_to_f32(b) as f64);
                        o_num_4k += d * d;
                        o_den_4k += va * va;
                    }
                }
            }
            let o_rel_4k = o_num_4k.sqrt() / o_den_4k.sqrt().max(1e-12);
            stream.synchronize().unwrap();
            let out_sc = read_dev_u16(&stream, &d_out_sc, c32k * q128);
            let out_wy = read_dev_u16(&stream, &d_out_wy, c32k * q128);
            let gst_sc = read_dev_f32(&stream, &st_sc.gdn_state, p128.nh_kv * 128 * 128);
            let gst_wy = read_dev_f32(&stream, &st_wy.gdn_state, p128.nh_kv * 128 * 128);
            assert!(gst_wy.iter().all(|v| v.is_finite()), "D=128 32K WY state non-finite");
            let o_num: f64 = out_sc.iter().zip(out_wy.iter()).map(|(&a, &b)| {
                let d = (bf16_to_f32(a) - bf16_to_f32(b)) as f64;
                d * d
            }).sum::<f64>().sqrt();
            let o_den: f64 = out_sc.iter().map(|&a| { let v = bf16_to_f32(a) as f64; v * v }).sum::<f64>().sqrt().max(1e-12);
            let s_num: f64 = gst_sc.iter().zip(gst_wy.iter()).map(|(&a, &b)| { let d = (a - b) as f64; d * d }).sum::<f64>().sqrt();
            let s_den: f64 = gst_sc.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt().max(1e-12);
            let o_rel = o_num / o_den;
            let s_rel = s_num / s_den;
            let o_wy_norm: f64 = out_wy.iter().map(|&a| { let v = bf16_to_f32(a) as f64; v * v }).sum::<f64>().sqrt();
            let s_wy_norm: f64 = gst_wy.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
            eprintln!(
                "WY repeated-key D=128 [b6.5_a-9]: 4K_out_rel={o_rel_4k:.3e} 32K_out_rel={o_rel:.3e} (sc={o_den:.3e} wy={o_wy_norm:.3e}) 32K_state_rel={s_rel:.3e} (sc={s_den:.3e} wy={s_wy_norm:.3e})"
            );
            assert!(o_rel_4k < 5e-2, "D=128 4K WY output diverged rel={o_rel_4k:.3e}");
            assert!(o_rel < 0.75 && o_wy_norm < 2.0 * o_den, "D=128 32K WY output unbounded rel={o_rel:.3e}");
            assert!(s_rel < 2.0 && s_wy_norm < 3.0 * s_den, "D=128 32K WY state unbounded rel={s_rel:.3e}");
        }
    }
}

