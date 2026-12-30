//! Clean-room Rust host driver for M3TiS `sm_86` EXL3 (MCG & MUL1) Grouped MoE & Dequant kernels.
//! Supports arbitrary per-expert mixed bitwidth (1b..8b in a single launch),
//! Ampere register-pipelined tile-ahead loads, FWHT128 rotations, SwiGLU, and chunked GPU EXL3->BF16 dequant.

use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, DeviceBuf, Event, PinnedHostBuf, Result, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const EXL3_MOE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/exl3_moe.cubin"));

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputDType {
    F16 = 0,
    Bf16 = 1,
    F32 = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codebook {
    Mcg = 1,
    Mul1 = 2,
}

/// Device-resident view of one layer's (or FSR VRAM slab's) EXL3 experts.
#[derive(Debug, Clone, Copy)]
pub struct Exl3ExpertsView {
    /// `[experts]` u64 device pointers to gate/up/down trellises.
    pub gt_ptrs: CuDevicePtr,
    pub ut_ptrs: CuDevicePtr,
    pub dt_ptrs: CuDevicePtr,
    /// `[experts]` i32 half-bit widths (`k2 = 2 * bits`: 4=2b, 5=2.5b, 6=3b, 8=4b, ...). The grouped kernels compile even widths plus 5 and 7 (`M3TIS_EACH_GROUPED_K2` in kernels/exl3_moe.cu); other widths trap.
    pub k2_g: CuDevicePtr,
    pub k2_u: CuDevicePtr,
    pub k2_d: CuDevicePtr,
    /// `[experts, K]` / `[experts, N]` fp16 Hadamard input/output scales.
    pub suh_g: CuDevicePtr,
    pub suh_u: CuDevicePtr,
    pub svh_g: CuDevicePtr,
    pub svh_u: CuDevicePtr,
    pub suh_d: CuDevicePtr,
    pub svh_d: CuDevicePtr,
    /// Number of addressable expert slots (e.g. `vram_slots` for FSR pool, or `E` for resident).
    pub experts: usize,
    pub dims: usize,
    pub inter: usize,
    /// `[experts]` i32 widths of ragged experts: gate and up keep their first `inters[slot]` output
    /// columns and down the matching inputs, `inter` at most and a multiple of 256 below it. The
    /// packed trellises have no padding; scales, `z` and `xd` keep the stride of `inter`. `None`
    /// when every slot is `inter` wide.
    pub inters: Option<CuDevicePtr>,
    /// SwiGLU clamp (modes 0/1) or SiTU gate softcap (mode 2). Zero disables the limit.
    pub swiglu_limit: f32,
    /// SiTU up-projection softcap. Zero disables the limit.
    pub up_limit: f32,
    /// `0` = bf16-rounded GLM SwiGLU, `1` = fp32 SwiGLU, `2` = Inkling-2 SiTU.
    pub act_mode: i32,
    /// Procedural EXL3 codebook (`Mcg` for GLM-5.3, `Mul1` for Qwen3.5-MoE / Ornith-1.5).
    pub codebook: Codebook,
}

/// Reusable GPU scratch buffers for `Exl3MoeKernels::run_moe`.
pub struct Exl3MoeScratch {
    pub max_rows: usize,
    pub max_slots: usize,
    pub max_sk: usize,
    pub uids: DeviceBuf,    // [max_p] i32
    pub ucount: DeviceBuf,  // [1] i32
    pub members: DeviceBuf, // [max_p * max_rows] i32
    pub xg: DeviceBuf,      // [max_p * dims] f16
    pub xu: DeviceBuf,      // [max_p * dims] f16
    pub xd: DeviceBuf,      // [max_p * inter] f16
    pub z: DeviceBuf,       // [max(2 * max_sk * max_p * inter, max_sk * max_p * dims)] f32
    pub slot_y: DeviceBuf,  // [max_p * dims] f32
}

impl Exl3MoeScratch {
    pub fn alloc(
        ctx: &Arc<CudaContext>,
        max_rows: usize,
        max_slots: usize,
        dims: usize,
        inter: usize,
        max_sk: usize,
    ) -> Result<Self> {
        let max_p = max_rows * max_slots;
        let max_p_split = max_rows.min(8) * max_slots;
        let z_gu = (2 * max_sk * max_p_split * inter).max(2 * max_p * inter);
        let z_d = (max_sk * max_p_split * dims).max(max_p * dims);
        let z_elems = z_gu.max(z_d).max(1);
        Ok(Self {
            max_rows,
            max_slots,
            max_sk,
            uids: ctx.alloc_device(max_p * 4)?,
            ucount: ctx.alloc_device(4)?,
            members: ctx.alloc_device(max_p * max_rows * 4)?,
            xg: ctx.alloc_device(max_p * dims * 2)?,
            xu: ctx.alloc_device(max_p * dims * 2)?,
            xd: ctx.alloc_device(max_p * inter * 2)?,
            z: ctx.alloc_device(z_elems * 4)?,
            slot_y: ctx.alloc_device(max_p * dims * 4)?,
        })
    }
}

pub struct Exl3PrefillScratch {
    pub max_pairs: usize,
    pub max_tiles: usize,
    pub xg: DeviceBuf,           // [max_pairs * dims] f16
    pub xu: DeviceBuf,           // [max_pairs * dims] f16
    pub xd: DeviceBuf,           // [max_pairs * inter] f16
    pub z: DeviceBuf,            // [max(2 * max_pairs * inter, max_pairs * dims)] f32
    pub d_pair_row: DeviceBuf,   // [max_pairs] i32
    pub d_pair_slot: DeviceBuf,  // [max_pairs] i32
    pub d_pair_wt: DeviceBuf,    // [max_pairs] f32
    pub d_tile_slot: DeviceBuf,  // [max_tiles] i32
    pub d_tile_off: DeviceBuf,   // [max_tiles] i32
    pub d_tile_cnt: DeviceBuf,   // [max_tiles] i32
    pub h_pair_row: [PinnedHostBuf; 2],
    pub h_pair_slot: [PinnedHostBuf; 2],
    pub h_pair_wt: [PinnedHostBuf; 2],
    pub h_tile_slot: [PinnedHostBuf; 2],
    pub h_tile_off: [PinnedHostBuf; 2],
    pub h_tile_cnt: [PinnedHostBuf; 2],
    pub meta_done: [Event; 2],
    pub meta_armed: [bool; 2],
    pub vram_bytes: usize,
    // Lazy REAP calibration buffers (`0 B` allocated during normal inference!)
    reap_sq: Option<DeviceBuf>,
    reap_max_ord: Option<DeviceBuf>,
}

impl Exl3PrefillScratch {
    pub fn alloc(
        ctx: &Arc<CudaContext>,
        max_pairs: usize,
        max_tiles: usize,
        dims: usize,
        inter: usize,
    ) -> Result<Self> {
        let z_elems = (2 * max_pairs * inter).max(max_pairs * dims).max(1);
        let xg = ctx.alloc_device(max_pairs * dims * 2)?;
        let xu = ctx.alloc_device(max_pairs * dims * 2)?;
        let xd = ctx.alloc_device(max_pairs * inter * 2)?;
        let z = ctx.alloc_device(z_elems * 4)?;
        let d_pair_row = ctx.alloc_device(max_pairs * 4)?;
        let d_pair_slot = ctx.alloc_device(max_pairs * 4)?;
        let d_pair_wt = ctx.alloc_device(max_pairs * 4)?;
        let d_tile_slot = ctx.alloc_device(max_tiles * 4)?;
        let d_tile_off = ctx.alloc_device(max_tiles * 4)?;
        let d_tile_cnt = ctx.alloc_device(max_tiles * 4)?;
        let vram_bytes = xg.len()
            + xu.len()
            + xd.len()
            + z.len()
            + d_pair_row.len()
            + d_pair_slot.len()
            + d_pair_wt.len()
            + d_tile_slot.len()
            + d_tile_off.len()
            + d_tile_cnt.len();
        Ok(Self {
            max_pairs,
            max_tiles,
            xg,
            xu,
            xd,
            z,
            d_pair_row,
            d_pair_slot,
            d_pair_wt,
            d_tile_slot,
            d_tile_off,
            d_tile_cnt,
            h_pair_row: [ctx.alloc_pinned(max_pairs * 4)?, ctx.alloc_pinned(max_pairs * 4)?],
            h_pair_slot: [ctx.alloc_pinned(max_pairs * 4)?, ctx.alloc_pinned(max_pairs * 4)?],
            h_pair_wt: [ctx.alloc_pinned(max_pairs * 4)?, ctx.alloc_pinned(max_pairs * 4)?],
            h_tile_slot: [ctx.alloc_pinned(max_tiles * 4)?, ctx.alloc_pinned(max_tiles * 4)?],
            h_tile_off: [ctx.alloc_pinned(max_tiles * 4)?, ctx.alloc_pinned(max_tiles * 4)?],
            h_tile_cnt: [ctx.alloc_pinned(max_tiles * 4)?, ctx.alloc_pinned(max_tiles * 4)?],
            meta_done: [ctx.event()?, ctx.event()?],
            meta_armed: [false, false],
            vram_bytes,
            reap_sq: None,
            reap_max_ord: None,
        })
    }

    /// Lazily allocate tiny `[max_pairs]` device buffers for REAP calibration (`0 B` in normal serving).
    pub fn ensure_reap_bufs(&mut self, ctx: &Arc<CudaContext>) -> Result<(CuDevicePtr, CuDevicePtr)> {
        if self.reap_sq.is_none() {
            self.reap_sq = Some(ctx.alloc_device(self.max_pairs * 4)?);
            self.reap_max_ord = Some(ctx.alloc_device(self.max_pairs * 4)?);
        }
        Ok((
            self.reap_sq.as_ref().unwrap().ptr(),
            self.reap_max_ord.as_ref().unwrap().ptr(),
        ))
    }
}


/// Which kernels of a routed MoE wave to launch: all of them, the expert kernels
/// (grouping through the down GEMM), or only the down epilogue and combine. `Combine`
/// reads the slot outputs of unmapped picks from the given `slot_y` instead of the
/// scratch's own, so a second scratch can finish picks a first wave left out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoePart {
    All,
    Compute,
    Combine(CuDevicePtr),
}

#[derive(Clone, Copy)]
enum ExpertPath {
    Gated,
    GatedReap(CuDevicePtr, CuDevicePtr),
    Relu2 { logical_inter: usize },
}

/// Kernel switches that default to on; `NAME=0` turns one off.
fn env_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v != "0")
}

/// Fewest expert groups in a wave whose `down` GEMM is folded. On a 3090 with Ornith's experts
/// (3,072 x 1,024, 3 bpw) a folded wave of 2 to 8 rows takes 1 to 4 us longer at 2 to 4 experts,
/// breaks even between 6 and 12, and saves 1 to 11 us at 16 and 10 to 19 us at 32 and more.
const FOLD_MIN_GROUPS: usize = 16;

pub struct Exl3MoeKernels {
    _module: CudaModule,
    /// Fold the `down` GEMM of MUL1 verify waves with at least this many expert groups
    /// (`M3TIS_EXL3_FOLD=0` turns folding off).
    fold_groups: usize,
    /// Group with match masks where they fit (`M3TIS_EXL3_GROUP_FAST=0` turns it off).
    group_masks: bool,
    group: CudaFunction,
    group_fast: CudaFunction,
    rot_in: CudaFunction,
    grouped_mcg_ahead_m1: CudaFunction,
    grouped_mcg_ahead_m8: CudaFunction,
    grouped_mcg_ahead: CudaFunction,
    grouped_mcg_plain: CudaFunction,
    grouped_mul1_ahead_m1: CudaFunction,
    grouped_mul1_ahead_m8: CudaFunction,
    grouped_mul1_ahead: CudaFunction,
    down_folded: CudaFunction,
    compact_mul1: CudaFunction,
    grouped_mul1_plain: CudaFunction,
    gateup_epilogue: CudaFunction,
    relu2_mask: CudaFunction,
    down_combine: CudaFunction,
    down_combine_reap: CudaFunction,
    pf_rot_in: CudaFunction,
    pf_gemm_mcg: CudaFunction,
    pf_gemm_mul1: CudaFunction,
    pf_down_scatter: CudaFunction,
    pf_down_scatter_reap: CudaFunction,
    dequant_tiles_chunk: CudaFunction,
    dequant_fwht_n: CudaFunction,
    dequant_fwht_k_transpose_bf16: CudaFunction,
    rot_in_items: CudaFunction,
    compact_packed_mul1: CudaFunction,
    gateup_epilogue_items: CudaFunction,
    down_combine_cols: CudaFunction,
}

impl Exl3MoeKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(EXL3_MOE_CUBIN)?;
        Ok(Self {
            fold_groups: if env_on("M3TIS_EXL3_FOLD") { FOLD_MIN_GROUPS } else { usize::MAX },
            group_masks: env_on("M3TIS_EXL3_GROUP_FAST"),
            group: module.function("m3tis_exl3_group")?,
            group_fast: module.function("m3tis_exl3_group_fast")?,
            rot_in: module.function("m3tis_exl3_rot_in")?,
            grouped_mcg_ahead_m1: module.function("m3tis_exl3_grouped_mcg_ahead_m1")?,
            grouped_mcg_ahead_m8: module.function("m3tis_exl3_grouped_mcg_ahead_m8")?,
            grouped_mcg_ahead: module.function("m3tis_exl3_grouped_mcg_ahead")?,
            grouped_mcg_plain: module.function("m3tis_exl3_grouped_mcg_plain")?,
            grouped_mul1_ahead_m1: module.function("m3tis_exl3_grouped_mul1_ahead_m1")?,
            grouped_mul1_ahead_m8: module.function("m3tis_exl3_grouped_mul1_ahead_m8")?,
            grouped_mul1_ahead: module.function("m3tis_exl3_grouped_mul1_ahead")?,
            down_folded: module.function("m3tis_exl3_down_folded")?,
            compact_mul1: module.function("m3tis_exl3_compact_mul1")?,
            grouped_mul1_plain: module.function("m3tis_exl3_grouped_mul1_plain")?,
            gateup_epilogue: module.function("m3tis_exl3_gateup_epilogue")?,
            relu2_mask: module.function("m3tis_exl3_relu2_mask")?,
            down_combine: module.function("m3tis_exl3_down_combine")?,
            down_combine_reap: module.function("m3tis_exl3_down_combine_reap")?,
            pf_rot_in: module.function("m3tis_exl3_pf_rot_in")?,
            pf_gemm_mcg: module.function("m3tis_exl3_pf_gemm")?,
            pf_gemm_mul1: module.function("m3tis_exl3_pf_gemm_mul1")?,
            pf_down_scatter: module.function("m3tis_exl3_pf_down_scatter")?,
            pf_down_scatter_reap: module.function("m3tis_exl3_pf_down_scatter_reap")?,
            dequant_tiles_chunk: module.function("m3tis_exl3_dequant_tiles_chunk")?,
            dequant_fwht_n: module.function("m3tis_exl3_dequant_fwht_n")?,
            dequant_fwht_k_transpose_bf16: module.function("m3tis_exl3_dequant_fwht_k_transpose_bf16")?,
            rot_in_items: module.function("m3tis_exl3_rot_in_items")?,
            compact_packed_mul1: module.function("m3tis_exl3_compact_packed_mul1")?,
            gateup_epilogue_items: module.function("m3tis_exl3_gateup_epilogue_items")?,
            down_combine_cols: module.function("m3tis_exl3_down_combine_cols")?,
            _module: module,
        })
    }

    /// Chunked on-GPU EXL3 -> row-major BF16 `[n_chunk, k_dim]` weight reconstruction.
    ///
    /// Reconstructs `W_out[dn, k] = bf16(suh[k] * (H_K * W_q[:, n0..n0+n_chunk] * H_N)[k, dn] * svh[n0 + dn])`.
    /// Requires `k_dim % 128 == 0`, `n_dim % 128 == 0`, `n0 % 128 == 0`, `n_chunk % 128 == 0`, `n0 + n_chunk <= n_dim`.
    /// `tmp_f32_ptr` must hold at least `k_dim * n_chunk * 4` bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_to_bf16_chunk(
        &self,
        stream: &Stream,
        trellis_ptr: CuDevicePtr,
        suh_ptr: CuDevicePtr,
        svh_ptr: CuDevicePtr,
        tmp_f32_ptr: CuDevicePtr,
        out_bf16_ptr: CuDevicePtr,
        k_dim: usize,
        n_dim: usize,
        n0: usize,
        n_chunk: usize,
        k2: usize,
        codebook: Codebook,
    ) -> Result<()> {
        assert_eq!(k_dim % 128, 0);
        assert_eq!(n_dim % 128, 0);
        assert_eq!(n0 % 128, 0);
        assert_eq!(n_chunk % 128, 0);
        assert!(n_chunk > 0 && n0 + n_chunk <= n_dim);
        assert!((2..=16).contains(&k2));

        // Stage 1: Decode 16x16 trellis tiles into fp32 tmp[k_dim, n_chunk]
        {
            let mut tr = trellis_ptr;
            let mut tmp = tmp_f32_ptr;
            let mut nt_tot = (n_dim / 16) as i32;
            let mut nt_start = (n0 / 16) as i32;
            let mut nc = n_chunk as i32;
            let mut k2_i = k2 as i32;
            let mut cb_i = codebook as i32;
            let mut args: [*mut c_void; 7] = [
                &mut tr as *mut _ as *mut c_void,
                &mut tmp as *mut _ as *mut c_void,
                &mut nt_tot as *mut _ as *mut c_void,
                &mut nt_start as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
                &mut k2_i as *mut _ as *mut c_void,
                &mut cb_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.dequant_tiles_chunk.launch(
                    ((n_chunk / 16) as u32, (k_dim / 16) as u32, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        // Stage 2: In-place FWHT128 along N + multiply by svh[n0..n0+n_chunk]
        {
            let mut tmp = tmp_f32_ptr;
            let mut svh = svh_ptr;
            let mut n0_i = n0 as i32;
            let mut nc = n_chunk as i32;
            let mut args: [*mut c_void; 4] = [
                &mut tmp as *mut _ as *mut c_void,
                &mut svh as *mut _ as *mut c_void,
                &mut n0_i as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            unsafe {
                self.dequant_fwht_n.launch(
                    (k_dim as u32, (n_chunk / 128) as u32, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        // Stage 3: FWHT128 along K + multiply by suh + transpose -> row-major BF16 [n_chunk, k_dim]
        {
            let mut tmp = tmp_f32_ptr;
            let mut suh = suh_ptr;
            let mut out = out_bf16_ptr;
            let mut k_i = k_dim as i32;
            let mut nc = n_chunk as i32;
            let mut args: [*mut c_void; 5] = [
                &mut tmp as *mut _ as *mut c_void,
                &mut suh as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            unsafe {
                self.dequant_fwht_k_transpose_bf16.launch(
                    ((n_chunk / 32) as u32, (k_dim / 128) as u32, 1),
                    (32, 4, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

    /// Choose split-K factor so `(k / 16) % (sk * 4) == 0` while keeping strong SM occupancy on RTX 3090 (82 SMs).
    #[inline]
    fn pick_sk(k: usize, rows: usize, _nexp_max: usize, max_sk: usize) -> usize {
        let k_groups = (k / 16) / 4; // 4 warps per block
        // Keep identical split-K across decode (rows=1) and DFlash verify (rows<=8) for 100% bit-exact greedy parity!
        let target = if rows <= 8 { 4 } else { 1 };
        let mut sk = target.min(max_sk).min(k_groups).max(1);
        while sk > 1 && (k_groups % sk) != 0 {
            sk -= 1;
        }
        sk
    }

    /// `pick_sk` for the `down` GEMM, whose K is each slot's own width when experts are ragged. A
    /// 256-wide slot has one k-tile per warp at four splits, so the split must divide four.
    fn pick_down_sk(v: &Exl3ExpertsView, rows: usize, nexp_max: usize, max_sk: usize) -> usize {
        let mut sk = Self::pick_sk(v.inter, rows, nexp_max, max_sk);
        while v.inters.is_some() && 4 % sk != 0 {
            sk -= 1;
        }
        sk
    }

    /// Execute full routed EXL3 MoE layer on `stream`:
    /// `group -> rot_in -> grouped_mcg(gate+up) -> gateup_epilogue -> grouped_mcg(down) -> down_combine`.
    ///
    /// - `mapped_picks`: `[rows, slots]` i32 VRAM slot indices (`0..experts`), with skipped/shared slots `>= experts`.
    /// - `wts`: optional `[rows, slots]` f32 weights (if `0`, skips final combine and leaves per-slot outputs in `scratch.slot_y`).
    /// - `out`: `[rows, dims]` f32 weighted sum output (when `wts != 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe(
        &self,
        stream: &Stream,
        v: &Exl3ExpertsView,
        sc: &Exl3MoeScratch,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        x_dtype: InputDType,
        mapped_picks: CuDevicePtr,
        wts_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        rows: usize,
        slots: usize,
        use_ahead: bool,
    ) -> Result<()> {
        self.run_moe_ext(
            stream,
            v,
            sc,
            x_ptr,
            x_stride,
            x_dtype,
            mapped_picks,
            wts_ptr,
            out_ptr,
            rows,
            slots,
            use_ahead,
            rows * slots,
            false,
        )
    }

    /// Resident MUL1 up -> unclamped ReLU² -> down. Uses the up and down
    /// fields only (gate pointers may be null). `inter` includes any padding.
    /// Set `logical_inter` to None for full width. Picks must be distinct
    /// resident ids per row. Weights `[rows,slots]` and output `[rows,dims]` are FP32.
    /// All storage, including the device pointer tables, must live through replay.
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_relu2_resident(
        &self,
        stream: &Stream,
        v: &Exl3ExpertsView,
        sc: &Exl3MoeScratch,
        x: CuDevicePtr,
        x_stride: usize,
        x_dtype: InputDType,
        picks: CuDevicePtr,
        weights: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        slots: usize,
        logical_inter: Option<usize>,
    ) -> Result<()> {
        let logical_inter = logical_inter.unwrap_or(v.inter);
        assert_eq!(v.codebook, Codebook::Mul1);
        assert!(v.inters.is_none(), "ReLU² experts have one width");
        assert!((1..=128).contains(&rows) && (1..=v.experts.min(16)).contains(&slots));
        assert!(v.experts <= i32::MAX as usize && (1..=v.inter).contains(&logical_inter));
        assert!((1..=128 * 65535).contains(&v.dims) && (1..=128 * 65535).contains(&v.inter));
        assert!((v.dims..=i32::MAX as usize).contains(&x_stride));
        assert!(
            [x, picks, weights, out, v.ut_ptrs, v.dt_ptrs, v.k2_u, v.k2_d, v.suh_u, v.svh_u, v.suh_d, v.svh_d]
                .iter()
                .all(|&p| p != 0)
        );
        let pairs = rows * slots;
        assert!(sc.xg.len() >= pairs * v.dims * 2 && sc.xd.len() >= pairs * v.inter * 2);
        self.run_moe_ext_inner(
            stream,
            v,
            sc,
            x,
            x_stride,
            x_dtype,
            picks,
            weights,
            out,
            rows,
            slots,
            true,
            pairs,
            false,
            false,
            rows,
            MoePart::All,
            ExpertPath::Relu2 { logical_inter },
        )
    }

    /// Extended routed EXL3 MoE launcher with tight `max_unique` grid sizing (cuts Wave 2 CTA grid 18x-36x!)
    /// and optional in-place `accum_out` (`out += acc`, eliminating separate `add_f32_inplace` launch!).
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_ext(
        &self,
        stream: &Stream,
        v: &Exl3ExpertsView,
        sc: &Exl3MoeScratch,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        x_dtype: InputDType,
        mapped_picks: CuDevicePtr,
        wts_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        rows: usize,
        slots: usize,
        use_ahead: bool,
        max_unique: usize,
        accum_out: bool,
    ) -> Result<()> {
        self.run_moe_ext_inner(
            stream,
            v,
            sc,
            x_ptr,
            x_stride,
            x_dtype,
            mapped_picks,
            wts_ptr,
            out_ptr,
            rows,
            slots,
            use_ahead,
            max_unique,
            accum_out,
            false,
            rows,
            MoePart::All,
            ExpertPath::Gated,
        )
    }

    /// Decode an order-preserving IEEE-754 `u32` written by REAP kernels back to `f32`.
    #[inline]
    pub fn decode_ordered_f32(ord: u32) -> f32 {
        if ord == 0 {
            return 0.0;
        }
        let bits = if (ord & 0x8000_0000) != 0 {
            ord & 0x7FFF_FFFF
        } else {
            !ord
        };
        f32::from_bits(bits)
    }

    /// REAP calibration sibling of `run_moe_ext`: produces bit-identical `out_ptr` while
    /// accumulating exact unweighted per-pair `(||f_e(t)||_2^2, ord(max_d f_e(t)_d))` into
    /// pre-zeroed `reap_sq` (`[rows * slots]` f32) and `reap_max_ord` (`[rows * slots]` u32).
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_ext_reap(
        &self,
        stream: &Stream,
        v: &Exl3ExpertsView,
        sc: &Exl3MoeScratch,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        x_dtype: InputDType,
        mapped_picks: CuDevicePtr,
        wts_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        reap_sq: CuDevicePtr,
        reap_max_ord: CuDevicePtr,
        rows: usize,
        slots: usize,
        use_ahead: bool,
        max_unique: usize,
        accum_out: bool,
    ) -> Result<()> {
        assert!(reap_sq != 0 && reap_max_ord != 0 && reap_sq % 4 == 0 && reap_max_ord % 4 == 0);
        self.run_moe_ext_inner(
            stream,
            v,
            sc,
            x_ptr,
            x_stride,
            x_dtype,
            mapped_picks,
            wts_ptr,
            out_ptr,
            rows,
            slots,
            use_ahead,
            max_unique,
            accum_out,
            false,
            rows,
            MoePart::All,
            ExpertPath::GatedReap(reap_sq, reap_max_ord),
        )
    }

    /// Same as `run_moe_ext`, when the caller already populated `sc.uids`, `sc.ucount`, `sc.members`
    /// (e.g. via fused `m3tis_qwen35_route_remap_group`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_ext_pregrouped(
        &self,
        stream: &Stream,
        v: &Exl3ExpertsView,
        sc: &Exl3MoeScratch,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        x_dtype: InputDType,
        mapped_picks: CuDevicePtr,
        wts_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        rows: usize,
        slots: usize,
        use_ahead: bool,
        max_unique: usize,
        accum_out: bool,
    ) -> Result<()> {
        self.run_moe_ext_inner(
            stream,
            v,
            sc,
            x_ptr,
            x_stride,
            x_dtype,
            mapped_picks,
            wts_ptr,
            out_ptr,
            rows,
            slots,
            use_ahead,
            max_unique,
            accum_out,
            true,
            rows,
            MoePart::All,
            ExpertPath::Gated,
        )
    }

    /// `run_moe_ext_pregrouped` limited to one `part`. `Compute` then `Combine(sc.slot_y)`
    /// with the same arguments writes exactly the bits `All` does (which may fold its `down`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_ext_part(
        &self, stream: &Stream, v: &Exl3ExpertsView, sc: &Exl3MoeScratch,
        x_ptr: CuDevicePtr, x_stride: usize, x_dtype: InputDType, mapped_picks: CuDevicePtr,
        wts_ptr: CuDevicePtr, out_ptr: CuDevicePtr, rows: usize, slots: usize, use_ahead: bool,
        max_unique: usize, accum_out: bool, part: MoePart,
    ) -> Result<()> {
        self.run_moe_ext_inner(stream, v, sc, x_ptr, x_stride, x_dtype, mapped_picks, wts_ptr, out_ptr,
            rows, slots, use_ahead, max_unique, accum_out, false, rows, part, ExpertPath::Gated)
    }

    pub fn run_moe_ext_pregrouped_part(&self, stream: &Stream, v: &Exl3ExpertsView, sc: &Exl3MoeScratch,
            x_ptr: CuDevicePtr, x_stride: usize, x_dtype: InputDType, mapped_picks: CuDevicePtr,
            wts_ptr: CuDevicePtr, out_ptr: CuDevicePtr, rows: usize, slots: usize, use_ahead: bool,
            max_unique: usize, accum_out: bool, part: MoePart) -> Result<()> {
        self.run_moe_ext_inner(stream, v, sc, x_ptr, x_stride, x_dtype, mapped_picks, wts_ptr, out_ptr,
            rows, slots, use_ahead, max_unique, accum_out, true, rows, part, ExpertPath::Gated)
    }

    /// Run compact 16-row work items. Each uid is a physical expert slot and its
    /// sixteen members are packed (row, top-k slot) codes followed by -1 padding.
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_compact(&self, stream: &Stream, v: &Exl3ExpertsView, sc: &Exl3MoeScratch,
            x: CuDevicePtr, mapped_picks: CuDevicePtr, weights: CuDevicePtr, out: CuDevicePtr,
            rows: usize, slots: usize, tiles: usize) -> Result<()> {
        assert!(rows >= 16 && tiles > 0 && tiles * 16 * 4 <= sc.members.len());
        self.run_moe_ext_inner(stream, v, sc, x, v.dims, InputDType::F32, mapped_picks,
            weights, out, rows, slots, true, tiles, false, true, 16, MoePart::All, ExpertPath::Gated)
    }

    /// Whether a wave of `rows` rows and up to `groups` experts runs its `down` GEMM with the
    /// K-splits folded into one block. Folding trades four short blocks for a longer one, so it
    /// needs enough experts to keep the GPU full: hit waves have them, small miss waves do not.
    /// Splits in two (Flash-Next's 640) stay plain: folding them was 1 to 4 us slower at any size.
    fn folds(&self, rows: usize, groups: usize, sk: usize) -> bool {
        (2..=8).contains(&rows) && sk == 4 && groups >= self.fold_groups
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_ext_inner(
        &self,
        stream: &Stream,
        v: &Exl3ExpertsView,
        sc: &Exl3MoeScratch,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        x_dtype: InputDType,
        mapped_picks: CuDevicePtr,
        wts_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        rows: usize,
        slots: usize,
        use_ahead: bool,
        max_unique: usize,
        accum_out: bool,
        skip_group: bool,
        maxm: usize,
        part: MoePart,
        path: ExpertPath,
    ) -> Result<()> {
        assert!(rows > 0 && rows <= sc.max_rows);
        assert!(slots > 0 && slots <= sc.max_slots);
        assert_eq!(v.dims % 128, 0);
        assert_eq!(v.inter % 128, 0);
        assert!(v.experts > 0);

        let p = rows * slots;
        let nexp_max = if maxm < rows { max_unique.clamp(1, p) } else { max_unique.clamp(1, p).min(v.experts) };
        let mt = (maxm + 15) / 16;
        let inters = v.inters.unwrap_or(0);
        let (compute, combine) = (!matches!(part, MoePart::Combine(_)), part != MoePart::Compute);

        // 1. Group active VRAM slots into unique expert lists (O(P) fast path when P <= 256!)
        if compute && !skip_group {
            let mut pick_a = mapped_picks;
            let mut uids_a = sc.uids.ptr();
            let mut ucnt_a = sc.ucount.ptr();
            let mut mem_a = sc.members.ptr();
            let mut rows_i = rows as i32;
            let mut slots_i = slots as i32;
            let mut exp_i = v.experts as i32;
            let mut maxm_i = maxm as i32;
            let mut args: [*mut c_void; 8] = [
                &mut pick_a as *mut _ as *mut c_void,
                &mut uids_a as *mut _ as *mut c_void,
                &mut ucnt_a as *mut _ as *mut c_void,
                &mut mem_a as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut slots_i as *mut _ as *mut c_void,
                &mut exp_i as *mut _ as *mut c_void,
                &mut maxm_i as *mut _ as *mut c_void,
            ];
            // One row has at most 32 picks, which the plain scan groups as fast.
            if self.group_masks && rows > 1 && p <= 256 && slots <= 32 {
                unsafe { self.group_fast.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)? };
            } else {
                let shmem = (p * 4) as u32;
                let block_x = if p <= 256 { 256u32 } else { 1024u32 };
                unsafe { self.group.launch((1, 1, 1), (block_x, 1, 1), shmem, stream, &mut args)? };
            }
        }

        // 2. Matrix zero is the sole up projection for ReLU², or the gate
        // for a gated expert. Both paths use the same grouped GEMMs.
        let single = matches!(path, ExpertPath::Relu2 { .. });
        let mats = if single { 1 } else { 2 };
        if compute {
            let mut xa = x_ptr;
            let mut xs = x_stride as i32;
            let mut xd = x_dtype as i32;
            let mut pa = mapped_picks;
            let mut su0 = if single { v.suh_u } else { v.suh_g };
            let mut su1 = v.suh_u;
            let mut o0 = sc.xg.ptr();
            let mut o1 = sc.xu.ptr();
            let mut k_i = v.dims as i32;
            let mut slots_i = slots as i32;
            let mut exp_i = v.experts as i32;
            let mut args: [*mut c_void; 11] = [
                &mut xa as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut xd as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut su0 as *mut _ as *mut c_void,
                &mut su1 as *mut _ as *mut c_void,
                &mut o0 as *mut _ as *mut c_void,
                &mut o1 as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut slots_i as *mut _ as *mut c_void,
                &mut exp_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.rot_in.launch(
                    (p as u32, (v.dims / 128) as u32, mats as u32),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        let column_first = v.codebook == Codebook::Mul1 && skip_group && maxm < rows;
        let (grouped_fn, cols_per_blk) = match v.codebook {
            Codebook::Mcg => {
                if !use_ahead {
                    (&self.grouped_mcg_plain, 128usize)
                } else if rows == 1 {
                    (&self.grouped_mcg_ahead_m1, 64usize)
                } else if rows <= 8 {
                    (&self.grouped_mcg_ahead_m8, 64usize)
                } else {
                    (&self.grouped_mcg_ahead, 128usize)
                }
            }
            Codebook::Mul1 => {
                if column_first {
                    (&self.compact_mul1, 64usize)
                } else if !use_ahead {
                    (&self.grouped_mul1_plain, 128usize)
                } else if rows == 1 {
                    (&self.grouped_mul1_ahead_m1, 64usize)
                } else if rows <= 8 {
                    (&self.grouped_mul1_ahead_m8, 64usize)
                } else {
                    (&self.grouped_mul1_ahead, 128usize)
                }
            }
        };

        let grid = |width: usize, depth: usize| {
            let columns = (width / cols_per_blk) as u32;
            let groups = nexp_max as u32;
            if column_first { (columns, groups, depth as u32) } else { (groups, columns, depth as u32) }
        };

        // 3. Grouped projection GEMM
        let sk_gu = Self::pick_sk(v.dims, rows, nexp_max, sc.max_sk);
        assert!(mats * sk_gu * p * v.inter <= sc.z.len() / 4, "Exl3MoeScratch.z overflow (gate+up)");
        if compute {
            let mut x0 = sc.xg.ptr();
            let mut x1 = sc.xu.ptr();
            let mut tp0 = if single { v.ut_ptrs } else { v.gt_ptrs };
            let mut tp1 = v.ut_ptrs;
            let mut k20 = if single { v.k2_u } else { v.k2_g };
            let mut k21 = v.k2_u;
            let mut uids = sc.uids.ptr();
            let mut ucnt = sc.ucount.ptr();
            let mut mem = sc.members.ptr();
            let mut z = sc.z.ptr();
            let mut k_i = v.dims as i32;
            let mut n_i = v.inter as i32;
            let mut p_i = p as i32;
            let mut sk_i = sk_gu as i32;
            let mut maxm_i = maxm as i32;
            let mut slots_i = slots as i32;
            let (mut n_of, mut k_of) = (inters, 0u64);
            let mut args: [*mut c_void; 18] = [
                &mut x0 as *mut _ as *mut c_void,
                &mut x1 as *mut _ as *mut c_void,
                &mut tp0 as *mut _ as *mut c_void,
                &mut tp1 as *mut _ as *mut c_void,
                &mut k20 as *mut _ as *mut c_void,
                &mut k21 as *mut _ as *mut c_void,
                &mut uids as *mut _ as *mut c_void,
                &mut ucnt as *mut _ as *mut c_void,
                &mut mem as *mut _ as *mut c_void,
                &mut z as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut p_i as *mut _ as *mut c_void,
                &mut sk_i as *mut _ as *mut c_void,
                &mut maxm_i as *mut _ as *mut c_void,
                &mut slots_i as *mut _ as *mut c_void,
                &mut n_of as *mut _ as *mut c_void,
                &mut k_of as *mut _ as *mut c_void,
            ];
            unsafe {
                grouped_fn.launch(
                    grid(v.inter, mats * sk_gu * mt),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        // 4. Finish the projection, activate, and rotate for the down GEMM.
        if let ExpertPath::Relu2 { logical_inter } = path {
            let (mut z, mut picks, mut sv, mut su, mut xd) =
                (sc.z.ptr(), mapped_picks, v.svh_u, v.suh_d, sc.xd.ptr());
            let (mut pairs, mut n, mut sk, mut experts, mut logical) =
                (p as i32, v.inter as i32, sk_gu as i32, v.experts as i32, logical_inter as i32);
            let mut args = [
                (&raw mut z).cast(), (&raw mut picks).cast(), (&raw mut sv).cast(),
                (&raw mut su).cast(), (&raw mut xd).cast(), (&raw mut pairs).cast(),
                (&raw mut n).cast(), (&raw mut sk).cast(), (&raw mut experts).cast(),
                (&raw mut logical).cast(),
            ];
            unsafe {
                self.relu2_mask.launch((p as u32, (v.inter / 128) as u32, 1),
                    (32, 1, 1), 0, stream, &mut args)?;
            }
        } else if compute {
            let mut z = sc.z.ptr();
            let mut pa = mapped_picks;
            let mut svg = v.svh_g;
            let mut svu = v.svh_u;
            let mut sud = v.suh_d;
            let mut xd = sc.xd.ptr();
            let mut p_i = p as i32;
            let mut n_i = v.inter as i32;
            let mut sk_i = sk_gu as i32;
            let mut exp_i = v.experts as i32;
            let mut lim = v.swiglu_limit;
            let mut up_lim = v.up_limit;
            let mut am = v.act_mode;
            let mut n_of = inters;
            let mut args: [*mut c_void; 14] = [
                &mut z as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut svg as *mut _ as *mut c_void,
                &mut svu as *mut _ as *mut c_void,
                &mut sud as *mut _ as *mut c_void,
                &mut xd as *mut _ as *mut c_void,
                &mut p_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut sk_i as *mut _ as *mut c_void,
                &mut exp_i as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
                &mut up_lim as *mut _ as *mut c_void,
                &mut am as *mut _ as *mut c_void,
                &mut n_of as *mut _ as *mut c_void,
            ];
            unsafe {
                self.gateup_epilogue.launch(
                    (p as u32, (v.inter / 128) as u32, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        // 5. Grouped down projection (one matrix).
        let sk_d = Self::pick_down_sk(v, rows, nexp_max, sc.max_sk);
        assert!(sk_d * p * v.dims <= sc.z.len() / 4, "Exl3MoeScratch.z overflow (down)");
        // Only a wave that also combines may fold: `Combine` alone cannot tell how many planes
        // `z` holds. For the same reason a ReLU² wave, which nemotron_h combines again, does not.
        let folded = part == MoePart::All
            && !single
            && use_ahead
            && v.codebook == Codebook::Mul1
            && maxm == rows
            && self.folds(rows, nexp_max, sk_d);
        if folded {
            let (mut x, mut tp, mut k2s) = (sc.xd.ptr(), v.dt_ptrs, v.k2_d);
            let (mut uids, mut ucnt, mut mem, mut z) =
                (sc.uids.ptr(), sc.ucount.ptr(), sc.members.ptr(), sc.z.ptr());
            let (mut k, mut n, mut m, mut slots_i, mut k_of) =
                (v.inter as i32, v.dims as i32, maxm as i32, slots as i32, inters);
            let mut args = [
                (&raw mut x).cast(), (&raw mut tp).cast(), (&raw mut k2s).cast(), (&raw mut uids).cast(),
                (&raw mut ucnt).cast(), (&raw mut mem).cast(), (&raw mut z).cast(), (&raw mut k).cast(),
                (&raw mut n).cast(), (&raw mut m).cast(), (&raw mut slots_i).cast(), (&raw mut k_of).cast(),
            ];
            unsafe {
                self.down_folded.launch((nexp_max as u32, (v.dims / 64) as u32, 1), (128, 1, 1), 0, stream, &mut args)?;
            }
        } else if compute {
            let mut x0 = sc.xd.ptr();
            let mut x1 = sc.xd.ptr();
            let mut tp0 = v.dt_ptrs;
            let mut tp1 = v.dt_ptrs;
            let mut k20 = v.k2_d;
            let mut k21 = v.k2_d;
            let mut uids = sc.uids.ptr();
            let mut ucnt = sc.ucount.ptr();
            let mut mem = sc.members.ptr();
            let mut z = sc.z.ptr();
            let mut k_i = v.inter as i32;
            let mut n_i = v.dims as i32;
            let mut p_i = p as i32;
            let mut sk_i = sk_d as i32;
            let mut maxm_i = maxm as i32;
            let mut slots_i = slots as i32;
            let (mut n_of, mut k_of) = (0u64, inters);
            let mut args: [*mut c_void; 18] = [
                &mut x0 as *mut _ as *mut c_void,
                &mut x1 as *mut _ as *mut c_void,
                &mut tp0 as *mut _ as *mut c_void,
                &mut tp1 as *mut _ as *mut c_void,
                &mut k20 as *mut _ as *mut c_void,
                &mut k21 as *mut _ as *mut c_void,
                &mut uids as *mut _ as *mut c_void,
                &mut ucnt as *mut _ as *mut c_void,
                &mut mem as *mut _ as *mut c_void,
                &mut z as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut p_i as *mut _ as *mut c_void,
                &mut sk_i as *mut _ as *mut c_void,
                &mut maxm_i as *mut _ as *mut c_void,
                &mut slots_i as *mut _ as *mut c_void,
                &mut n_of as *mut _ as *mut c_void,
                &mut k_of as *mut _ as *mut c_void,
            ];
            unsafe {
                grouped_fn.launch(
                    grid(v.dims, sk_d * mt),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        // 6. Fused Down Epilogue + Weighted Slot Combine into `out[rows, dims]`
        if combine {
            let mut z = sc.z.ptr();
            let mut pa = mapped_picks;
            let mut svd = v.svh_d;
            let mut sy = if let MoePart::Combine(y) = part { y } else { sc.slot_y.ptr() };
            let mut wa = wts_ptr;
            let mut oa = out_ptr;
            let mut p_i = p as i32;
            let mut d_i = v.dims as i32;
            let mut sk_i = if folded { 1 } else { sk_d as i32 };
            let mut exp_i = v.experts as i32;
            let mut slots_i = slots as i32;
            let mut acc_i: i32 = if accum_out { 1 } else { 0 };
            if let ExpertPath::GatedReap(mut rsq, mut rord) = path {
                let mut args: [*mut c_void; 14] = [
                    &mut z as *mut _ as *mut c_void,
                    &mut pa as *mut _ as *mut c_void,
                    &mut svd as *mut _ as *mut c_void,
                    &mut sy as *mut _ as *mut c_void,
                    &mut wa as *mut _ as *mut c_void,
                    &mut oa as *mut _ as *mut c_void,
                    &mut rsq as *mut _ as *mut c_void,
                    &mut rord as *mut _ as *mut c_void,
                    &mut p_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut sk_i as *mut _ as *mut c_void,
                    &mut exp_i as *mut _ as *mut c_void,
                    &mut slots_i as *mut _ as *mut c_void,
                    &mut acc_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.down_combine_reap.launch(
                        (rows as u32, (v.dims / 128) as u32, 1),
                        ((slots * 32) as u32, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            } else {
                let mut args: [*mut c_void; 12] = [
                    &mut z as *mut _ as *mut c_void,
                    &mut pa as *mut _ as *mut c_void,
                    &mut svd as *mut _ as *mut c_void,
                    &mut sy as *mut _ as *mut c_void,
                    &mut wa as *mut _ as *mut c_void,
                    &mut oa as *mut _ as *mut c_void,
                    &mut p_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut sk_i as *mut _ as *mut c_void,
                    &mut exp_i as *mut _ as *mut c_void,
                    &mut slots_i as *mut _ as *mut c_void,
                    &mut acc_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.down_combine.launch(
                        (rows as u32, (v.dims / 128) as u32, 1),
                        ((slots * 32) as u32, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Execute one Expert-Major flat-tile streaming prefill wave on `stream` and scatter-add
    /// (`atomicAdd`) weighted outputs directly into `out_ptr[B, dims]` (fp32).
    ///
    /// - `pair_row[p]`: token index `0..B-1` into `x_ptr` (bf16) and `out_ptr` (fp32).
    /// - `pair_slot[p]`: VRAM slot `0..v.experts-1` inside `v` (either Tier-1 VRAM slab or double-buffered stage ring).
    /// - `pair_wt[p]`: router weight for `(pair_row[p], pair_slot[p])`.
    /// - `tile_slot[t], tile_off[t], tile_cnt[t]`: flat 16-row Tensor Core tiles (`1 <= tile_cnt[t] <= 16`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_wave(
        &self,
        stream: &Stream,
        v: &Exl3ExpertsView,
        sc: &mut Exl3PrefillScratch,
        buf_idx: usize,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        out_ptr: CuDevicePtr,
        pair_row: &[i32],
        pair_slot: &[i32],
        pair_wt: &[f32],
        tile_slot: &[i32],
        tile_off: &[i32],
        tile_cnt: &[i32],
    ) -> Result<()> {
        self.run_prefill_wave_inner(
            stream,
            v,
            sc,
            buf_idx,
            x_ptr,
            x_stride,
            out_ptr,
            pair_row,
            pair_slot,
            pair_wt,
            tile_slot,
            tile_off,
            tile_cnt,
            None,
        )
    }

    /// REAP calibration sibling of [`Self::run_prefill_wave`]: produces identical `out_ptr`
    /// while returning exact per-pair unweighted `(||f_e(t)||_2, max_d f_e(t)_d)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_wave_reap(
        &self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        v: &Exl3ExpertsView,
        sc: &mut Exl3PrefillScratch,
        buf_idx: usize,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        out_ptr: CuDevicePtr,
        pair_row: &[i32],
        pair_slot: &[i32],
        pair_wt: &[f32],
        tile_slot: &[i32],
        tile_off: &[i32],
        tile_cnt: &[i32],
        out_l2: &mut Vec<f32>,
        out_max: &mut Vec<f32>,
    ) -> Result<()> {
        let p = pair_row.len();
        out_l2.clear();
        out_max.clear();
        if p == 0 || tile_slot.is_empty() {
            return Ok(());
        }
        if p > sc.max_pairs || tile_slot.len() > sc.max_tiles {
            return Err(crate::CudaError {
                op: "run_prefill_wave_reap",
                code: 1,
                msg: format!(
                    "REAP prefill wave exceeds scratch capacity: pairs={p}/{} tiles={}/{}",
                    sc.max_pairs,
                    tile_slot.len(),
                    sc.max_tiles
                ),
            });
        }
        let (sq_ptr, max_ptr) = sc.ensure_reap_bufs(ctx)?;
        stream.memset_d32_async(sq_ptr, 0, p)?;
        stream.memset_d32_async(max_ptr, 0, p)?;
        self.run_prefill_wave_inner(
            stream,
            v,
            sc,
            buf_idx,
            x_ptr,
            x_stride,
            out_ptr,
            pair_row,
            pair_slot,
            pair_wt,
            tile_slot,
            tile_off,
            tile_cnt,
            Some((sq_ptr, max_ptr)),
        )?;
        let mut h_sq = vec![0.0f32; p];
        let mut h_ord = vec![0u32; p];
        unsafe {
            stream.dtoh_async(h_sq.as_mut_ptr() as *mut u8, sq_ptr, p * 4)?;
            stream.dtoh_async(h_ord.as_mut_ptr() as *mut u8, max_ptr, p * 4)?;
        }
        stream.synchronize()?;
        out_l2.reserve(p);
        out_max.reserve(p);
        for i in 0..p {
            out_l2.push(h_sq[i].max(0.0).sqrt());
            out_max.push(Self::decode_ordered_f32(h_ord[i]));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_wave_inner(
        &self,
        stream: &Stream,
        v: &Exl3ExpertsView,
        sc: &mut Exl3PrefillScratch,
        buf_idx: usize,
        x_ptr: CuDevicePtr,
        x_stride: usize,
        out_ptr: CuDevicePtr,
        pair_row: &[i32],
        pair_slot: &[i32],
        pair_wt: &[f32],
        tile_slot: &[i32],
        tile_off: &[i32],
        tile_cnt: &[i32],
        reap_ptrs: Option<(CuDevicePtr, CuDevicePtr)>,
    ) -> Result<()> {
        let p = pair_row.len();
        let n_tiles = tile_slot.len();
        if p == 0 || n_tiles == 0 {
            return Ok(());
        }
        assert!(p <= sc.max_pairs, "run_prefill_wave pairs={p} > max_pairs={}", sc.max_pairs);
        assert!(n_tiles <= sc.max_tiles, "run_prefill_wave tiles={n_tiles} > max_tiles={}", sc.max_tiles);
        assert_eq!(pair_slot.len(), p);
        assert_eq!(pair_wt.len(), p);
        assert_eq!(tile_off.len(), n_tiles);
        assert_eq!(tile_cnt.len(), n_tiles);
        assert_eq!(v.dims % 128, 0);
        assert_eq!(v.inter % 128, 0);
        let inters = v.inters.unwrap_or(0);

        let b = buf_idx & 1;
        if sc.meta_armed[b] {
            sc.meta_done[b].synchronize()?;
            sc.meta_armed[b] = false;
        }
        sc.h_pair_row[b].as_i32_mut()[..p].copy_from_slice(pair_row);
        sc.h_pair_slot[b].as_i32_mut()[..p].copy_from_slice(pair_slot);
        sc.h_pair_wt[b].as_f32_mut()[..p].copy_from_slice(pair_wt);
        sc.h_tile_slot[b].as_i32_mut()[..n_tiles].copy_from_slice(tile_slot);
        sc.h_tile_off[b].as_i32_mut()[..n_tiles].copy_from_slice(tile_off);
        sc.h_tile_cnt[b].as_i32_mut()[..n_tiles].copy_from_slice(tile_cnt);
        unsafe {
            stream.htod_async(sc.d_pair_row.ptr(), sc.h_pair_row[b].as_ptr(), p * 4)?;
            stream.htod_async(sc.d_pair_slot.ptr(), sc.h_pair_slot[b].as_ptr(), p * 4)?;
            stream.htod_async(sc.d_pair_wt.ptr(), sc.h_pair_wt[b].as_ptr(), p * 4)?;
            stream.htod_async(sc.d_tile_slot.ptr(), sc.h_tile_slot[b].as_ptr(), n_tiles * 4)?;
            stream.htod_async(sc.d_tile_off.ptr(), sc.h_tile_off[b].as_ptr(), n_tiles * 4)?;
            stream.htod_async(sc.d_tile_cnt.ptr(), sc.h_tile_cnt[b].as_ptr(), n_tiles * 4)?;
        }
        sc.meta_done[b].record(stream)?;
        sc.meta_armed[b] = true;

        // 1. Hadamard input rotation for gate (z=0) and up (z=1)
        {
            let mut xa = x_ptr;
            let mut xs = x_stride as i32;
            let mut pr = sc.d_pair_row.ptr();
            let mut ps = sc.d_pair_slot.ptr();
            let mut su0 = v.suh_g;
            let mut su1 = v.suh_u;
            let mut o0 = sc.xg.ptr();
            let mut o1 = sc.xu.ptr();
            let mut k_i = v.dims as i32;
            let mut args: [*mut c_void; 9] = [
                &mut xa as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut su0 as *mut _ as *mut c_void,
                &mut su1 as *mut _ as *mut c_void,
                &mut o0 as *mut _ as *mut c_void,
                &mut o1 as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.pf_rot_in.launch(
                    (p as u32, (v.dims / 128) as u32, 2),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        let pf_gemm_fn = match v.codebook {
            Codebook::Mcg => &self.pf_gemm_mcg,
            Codebook::Mul1 => &self.pf_gemm_mul1,
        };

        // 2. Flat-tile EXL3 Tensor Core GEMM for Gate + Up (mats = 2, sk = 1)
        {
            let mut x0 = sc.xg.ptr();
            let mut x1 = sc.xu.ptr();
            let mut tp0 = v.gt_ptrs;
            let mut tp1 = v.ut_ptrs;
            let mut k20 = v.k2_g;
            let mut k21 = v.k2_u;
            let mut tslot = sc.d_tile_slot.ptr();
            let mut toff = sc.d_tile_off.ptr();
            let mut tcnt = sc.d_tile_cnt.ptr();
            let mut z = sc.z.ptr();
            let mut k_i = v.dims as i32;
            let mut n_i = v.inter as i32;
            let mut p_i = p as i32;
            let (mut n_of, mut k_of) = (inters, 0u64);
            let mut args: [*mut c_void; 15] = [
                &mut x0 as *mut _ as *mut c_void,
                &mut x1 as *mut _ as *mut c_void,
                &mut tp0 as *mut _ as *mut c_void,
                &mut tp1 as *mut _ as *mut c_void,
                &mut k20 as *mut _ as *mut c_void,
                &mut k21 as *mut _ as *mut c_void,
                &mut tslot as *mut _ as *mut c_void,
                &mut toff as *mut _ as *mut c_void,
                &mut tcnt as *mut _ as *mut c_void,
                &mut z as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut p_i as *mut _ as *mut c_void,
                &mut n_of as *mut _ as *mut c_void,
                &mut k_of as *mut _ as *mut c_void,
            ];
            unsafe {
                pf_gemm_fn.launch(
                    (n_tiles as u32, (v.inter / 128) as u32, 2),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        // 3. Fused Gate+Up Epilogue (reuses exact m3tis_exl3_gateup_epilogue with pick = d_pair_slot, sk = 1!)
        {
            let mut z = sc.z.ptr();
            let mut pa = sc.d_pair_slot.ptr();
            let mut svg = v.svh_g;
            let mut svu = v.svh_u;
            let mut sud = v.suh_d;
            let mut xd = sc.xd.ptr();
            let mut p_i = p as i32;
            let mut n_i = v.inter as i32;
            let mut sk_i = 1i32;
            let mut exp_i = v.experts as i32;
            let mut lim = v.swiglu_limit;
            let mut up_lim = v.up_limit;
            let mut am = v.act_mode;
            let mut n_of = inters;
            let mut args: [*mut c_void; 14] = [
                &mut z as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut svg as *mut _ as *mut c_void,
                &mut svu as *mut _ as *mut c_void,
                &mut sud as *mut _ as *mut c_void,
                &mut xd as *mut _ as *mut c_void,
                &mut p_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut sk_i as *mut _ as *mut c_void,
                &mut exp_i as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
                &mut up_lim as *mut _ as *mut c_void,
                &mut am as *mut _ as *mut c_void,
                &mut n_of as *mut _ as *mut c_void,
            ];
            unsafe {
                self.gateup_epilogue.launch(
                    (p as u32, (v.inter / 128) as u32, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        // 4. Flat-tile EXL3 MCG Tensor Core GEMM for Down (mats = 1, sk = 1)
        {
            let mut x0 = sc.xd.ptr();
            let mut x1 = sc.xd.ptr();
            let mut tp0 = v.dt_ptrs;
            let mut tp1 = v.dt_ptrs;
            let mut k20 = v.k2_d;
            let mut k21 = v.k2_d;
            let mut tslot = sc.d_tile_slot.ptr();
            let mut toff = sc.d_tile_off.ptr();
            let mut tcnt = sc.d_tile_cnt.ptr();
            let mut z = sc.z.ptr();
            let mut k_i = v.inter as i32;
            let mut n_i = v.dims as i32;
            let mut p_i = p as i32;
            let (mut n_of, mut k_of) = (0u64, inters);
            let mut args: [*mut c_void; 15] = [
                &mut x0 as *mut _ as *mut c_void,
                &mut x1 as *mut _ as *mut c_void,
                &mut tp0 as *mut _ as *mut c_void,
                &mut tp1 as *mut _ as *mut c_void,
                &mut k20 as *mut _ as *mut c_void,
                &mut k21 as *mut _ as *mut c_void,
                &mut tslot as *mut _ as *mut c_void,
                &mut toff as *mut _ as *mut c_void,
                &mut tcnt as *mut _ as *mut c_void,
                &mut z as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut p_i as *mut _ as *mut c_void,
                &mut n_of as *mut _ as *mut c_void,
                &mut k_of as *mut _ as *mut c_void,
            ];
            unsafe {
                pf_gemm_fn.launch(
                    (n_tiles as u32, (v.dims / 128) as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        // 5. Fused Down Epilogue + Weighted Scatter-Add directly into `out_ptr[B, dims]`
        if let Some((mut sq_ptr, mut max_ptr)) = reap_ptrs {
            let mut z = sc.z.ptr();
            let mut pr = sc.d_pair_row.ptr();
            let mut ps = sc.d_pair_slot.ptr();
            let mut pw = sc.d_pair_wt.ptr();
            let mut svd = v.svh_d;
            let mut oa = out_ptr;
            let mut d_i = v.dims as i32;
            let mut args: [*mut c_void; 9] = [
                &mut z as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut svd as *mut _ as *mut c_void,
                &mut oa as *mut _ as *mut c_void,
                &mut sq_ptr as *mut _ as *mut c_void,
                &mut max_ptr as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.pf_down_scatter_reap.launch(
                    (p as u32, (v.dims / 128) as u32, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        } else {
            let mut z = sc.z.ptr();
            let mut pr = sc.d_pair_row.ptr();
            let mut ps = sc.d_pair_slot.ptr();
            let mut pw = sc.d_pair_wt.ptr();
            let mut svd = v.svh_d;
            let mut oa = out_ptr;
            let mut d_i = v.dims as i32;
            let mut args: [*mut c_void; 7] = [
                &mut z as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut svd as *mut _ as *mut c_void,
                &mut oa as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.pf_down_scatter.launch(
                    (p as u32, (v.dims / 128) as u32, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::exl3_ref::{
        Exl3Codebook, f32_to_bf16, reference_exl3_expert_mlp, reference_exl3_expert_mlp_cb,
        reference_exl3_matvec_cb,
    };

    fn make_f16_one() -> u16 {
        0x3C00 // 1.0 in IEEE fp16
    }

    fn make_f16_scale(i: usize) -> u16 {
        // Alternate +0.25 (0x3400) and -0.25 (0xB400) and +0.125 (0x3000) to keep activations well-scaled
        match i % 3 {
            0 => 0x3400,
            1 => 0xB400,
            _ => 0x3000,
        }
    }

    fn gen_trellis(seed: u64, kt: usize, nt: usize, k2: usize) -> Vec<u8> {
        let mut s = seed;
        let n_u32 = kt * nt * 4 * k2;
        let mut out = Vec::with_capacity(n_u32 * 4);
        for _ in 0..n_u32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.extend_from_slice(&(s as u32).to_le_bytes());
        }
        out
    }

    #[test]
    fn gpu_exl3_mcg_mixed_widths_match_cpu_reference() {
        check_mcg_mixed([4, 6, 8]);
        check_mcg_mixed([5, 6, 4]);
        check_mcg_mixed([7, 6, 8]);
    }

    fn check_mcg_mixed(k2s: [usize; 3]) {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let kernels = Exl3MoeKernels::load(&ctx).expect("load exl3_moe.cubin");

        let dims = 256usize;
        let inter = 256usize;
        let rows = 2usize;
        let slots = 4usize; // 3 routed experts + 1 skipped shared slot
        let n_experts = 3usize;

        // Build trellises for all 3 experts (gate, up, down)
        let mut gt_host = Vec::new();
        let mut ut_host = Vec::new();
        let mut dt_host = Vec::new();
        let mut gt_dev = Vec::new();
        let mut ut_dev = Vec::new();
        let mut dt_dev = Vec::new();
        for e in 0..n_experts {
            let g = gen_trellis(100 + e as u64 * 17, dims / 16, inter / 16, k2s[e]);
            let u = gen_trellis(200 + e as u64 * 31, dims / 16, inter / 16, k2s[e]);
            let d = gen_trellis(300 + e as u64 * 43, inter / 16, dims / 16, k2s[e]);
            let dg = ctx.alloc_device(g.len()).unwrap();
            let du = ctx.alloc_device(u.len()).unwrap();
            let dd = ctx.alloc_device(d.len()).unwrap();
            unsafe {
                stream.htod_async(dg.ptr(), g.as_ptr(), g.len()).unwrap();
                stream.htod_async(du.ptr(), u.as_ptr(), u.len()).unwrap();
                stream.htod_async(dd.ptr(), d.as_ptr(), d.len()).unwrap();
            }
            gt_host.push(g);
            ut_host.push(u);
            dt_host.push(d);
            gt_dev.push(dg);
            ut_dev.push(du);
            dt_dev.push(dd);
        }

        let gt_ptrs_h: Vec<u64> = gt_dev.iter().map(|b| b.ptr()).collect();
        let ut_ptrs_h: Vec<u64> = ut_dev.iter().map(|b| b.ptr()).collect();
        let dt_ptrs_h: Vec<u64> = dt_dev.iter().map(|b| b.ptr()).collect();
        let k2_i32: Vec<i32> = k2s.iter().map(|&x| x as i32).collect();

        let d_gt_ptrs = ctx.alloc_device(n_experts * 8).unwrap();
        let d_ut_ptrs = ctx.alloc_device(n_experts * 8).unwrap();
        let d_dt_ptrs = ctx.alloc_device(n_experts * 8).unwrap();
        let d_k2 = ctx.alloc_device(n_experts * 4).unwrap();
        unsafe {
            stream.htod_async(d_gt_ptrs.ptr(), gt_ptrs_h.as_ptr() as *const u8, n_experts * 8).unwrap();
            stream.htod_async(d_ut_ptrs.ptr(), ut_ptrs_h.as_ptr() as *const u8, n_experts * 8).unwrap();
            stream.htod_async(d_dt_ptrs.ptr(), dt_ptrs_h.as_ptr() as *const u8, n_experts * 8).unwrap();
            stream.htod_async(d_k2.ptr(), k2_i32.as_ptr() as *const u8, n_experts * 4).unwrap();
        }

        // Scales [n_experts, dims/inter] fp16
        let suh_g_h: Vec<u16> = (0..n_experts * dims).map(make_f16_scale).collect();
        let suh_u_h: Vec<u16> = (0..n_experts * dims).map(|i| make_f16_scale(i + 1)).collect();
        let svh_g_h: Vec<u16> = (0..n_experts * inter).map(|_| make_f16_one()).collect();
        let svh_u_h: Vec<u16> = (0..n_experts * inter).map(|_| make_f16_one()).collect();
        let suh_d_h: Vec<u16> = (0..n_experts * inter).map(make_f16_scale).collect();
        let svh_d_h: Vec<u16> = (0..n_experts * dims).map(|_| make_f16_one()).collect();

        let upload_u16 = |v: &[u16]| -> DeviceBuf {
            let b = ctx.alloc_device(v.len() * 2).unwrap();
            unsafe {
                stream.htod_async(b.ptr(), v.as_ptr() as *const u8, v.len() * 2).unwrap();
            }
            b
        };
        let d_suh_g = upload_u16(&suh_g_h);
        let d_suh_u = upload_u16(&suh_u_h);
        let d_svh_g = upload_u16(&svh_g_h);
        let d_svh_u = upload_u16(&svh_u_h);
        let d_suh_d = upload_u16(&suh_d_h);
        let d_svh_d = upload_u16(&svh_d_h);

        // Input BF16 activations [rows, dims]
        let mut x_f32 = vec![0.0f32; rows * dims];
        let mut x_bf16 = vec![0u16; rows * dims];
        for i in 0..rows * dims {
            let val = (((i * 37 + 11) % 200) as f32 - 100.0) * 0.01;
            let b16 = f32_to_bf16(val);
            x_bf16[i] = b16;
            x_f32[i] = f32::from_bits((b16 as u32) << 16);
        }
        let d_x = upload_u16(&x_bf16);

        // Expert 3 is the skipped slot in both rows.
        let picks_h: [i32; 8] = [0, 1, 2, 3, 2, 0, 1, 3];
        let wts_h: [f32; 8] = [0.5, 1.2, 0.8, 0.0, 0.9, 0.6, 1.0, 0.0];
        let d_picks = ctx.alloc_device(8 * 4).unwrap();
        let d_wts = ctx.alloc_device(8 * 4).unwrap();
        let d_out_ahead = ctx.alloc_device(rows * dims * 4).unwrap();
        let d_out_plain = ctx.alloc_device(rows * dims * 4).unwrap();
        unsafe {
            stream.htod_async(d_picks.ptr(), picks_h.as_ptr() as *const u8, 8 * 4).unwrap();
            stream.htod_async(d_wts.ptr(), wts_h.as_ptr() as *const u8, 8 * 4).unwrap();
        }

        let sc = Exl3MoeScratch::alloc(&ctx, rows, slots, dims, inter, 4).unwrap();
        stream.memset_d32_async(sc.slot_y.ptr(), 0, rows * slots * dims).unwrap();

        let view = Exl3ExpertsView {
            gt_ptrs: d_gt_ptrs.ptr(),
            ut_ptrs: d_ut_ptrs.ptr(),
            dt_ptrs: d_dt_ptrs.ptr(),
            k2_g: d_k2.ptr(),
            k2_u: d_k2.ptr(),
            k2_d: d_k2.ptr(),
            suh_g: d_suh_g.ptr(),
            suh_u: d_suh_u.ptr(),
            svh_g: d_svh_g.ptr(),
            svh_u: d_svh_u.ptr(),
            suh_d: d_suh_d.ptr(),
            svh_d: d_svh_d.ptr(),
            experts: n_experts,
            dims,
            inter,
            inters: None,
            swiglu_limit: 10.0,
            up_limit: 0.0,
            act_mode: 0,
            codebook: Codebook::Mcg,
        };

        kernels
            .run_moe(&stream, &view, &sc, d_x.ptr(), dims, InputDType::Bf16, d_picks.ptr(), d_wts.ptr(), d_out_ahead.ptr(), rows, slots, true)
            .unwrap();
        kernels
            .run_moe(&stream, &view, &sc, d_x.ptr(), dims, InputDType::Bf16, d_picks.ptr(), d_wts.ptr(), d_out_plain.ptr(), rows, slots, false)
            .unwrap();

        let mut out_ahead = vec![0.0f32; rows * dims];
        let mut out_plain = vec![0.0f32; rows * dims];
        unsafe {
            stream.dtoh_async(out_ahead.as_mut_ptr() as *mut u8, d_out_ahead.ptr(), rows * dims * 4).unwrap();
            stream.dtoh_async(out_plain.as_mut_ptr() as *mut u8, d_out_plain.ptr(), rows * dims * 4).unwrap();
        }
        stream.synchronize().unwrap();

        // 1. AHEAD vs PLAIN must be 100% BIT-EXACT
        for i in 0..rows * dims {
            assert_eq!(
                out_ahead[i].to_bits(),
                out_plain[i].to_bits(),
                "AHEAD != PLAIN at index {i}: {} vs {}",
                out_ahead[i],
                out_plain[i]
            );
        }

        // 2. Compare against clean-room CPU FP64 EXL3 oracle
        let mut max_abs = 0.0f32;
        let mut err_sq = 0.0f64;
        let mut dot = 0.0f64;
        let mut n_gpu = 0.0f64;
        let mut n_ref = 0.0f64;
        for r in 0..rows {
            let mut ref_row = vec![0.0f32; dims];
            for s in 0..slots {
                let e = picks_h[r * slots + s] as usize;
                let w = wts_h[r * slots + s];
                if e >= n_experts || w == 0.0 {
                    continue;
                }
                let y = reference_exl3_expert_mlp(
                    &x_f32[r * dims..(r + 1) * dims],
                    &gt_host[e],
                    &ut_host[e],
                    &dt_host[e],
                    k2s[e],
                    k2s[e],
                    k2s[e],
                    &suh_g_h[e * dims..(e + 1) * dims],
                    &suh_u_h[e * dims..(e + 1) * dims],
                    &svh_g_h[e * inter..(e + 1) * inter],
                    &svh_u_h[e * inter..(e + 1) * inter],
                    &suh_d_h[e * inter..(e + 1) * inter],
                    &svh_d_h[e * dims..(e + 1) * dims],
                    dims,
                    inter,
                    10.0,
                );
                for j in 0..dims {
                    ref_row[j] += w * y[j];
                }
            }
            for j in 0..dims {
                let g = out_ahead[r * dims + j];
                let rf = ref_row[j];
                let diff = (g - rf) as f64;
                max_abs = max_abs.max(diff.abs() as f32);
                err_sq += diff * diff;
                dot += (g as f64) * (rf as f64);
                n_gpu += (g as f64) * (g as f64);
                n_ref += (rf as f64) * (rf as f64);
            }
        }
        let rel_l2 = (err_sq / n_ref.max(1e-30)).sqrt();
        let cos = dot / (n_gpu.sqrt() * n_ref.sqrt());
        println!(
            "[RTX 3090 EXL3 MCG k2={k2s:?} mixed parity] rel_L2={rel_l2:.6} max_abs={max_abs:.6} cos_sim={cos:.8} (AHEAD==PLAIN BIT-EXACT)"
        );
        assert!(cos > 0.99995, "cosine similarity too low: {cos}");
        assert!(rel_l2 < 0.005, "rel_L2 too high: {rel_l2}");

        // 3. Verify Milestone 5B flat-tile Expert-Major Prefill kernel matches AHEAD across 2 waves (cos_sim > 0.999999!)
        let mut pf_sc = Exl3PrefillScratch::alloc(&ctx, 64, 32, dims, inter).unwrap();
        let d_out_pf = ctx.alloc_device(rows * dims * 4).unwrap();
        stream.memset_d32_async(d_out_pf.ptr(), 0, rows * dims).unwrap();
        // Split experts across 2 independent waves ([0, 1] then [2]) to exercise atomicAdd scatter across waves!
        for (wave_idx, exp_group) in [&[0usize, 1usize][..], &[2usize][..]].iter().enumerate() {
            let mut p_row = Vec::new();
            let mut p_slot = Vec::new();
            let mut p_wt = Vec::new();
            let mut t_slot = Vec::new();
            let mut t_off = Vec::new();
            let mut t_cnt = Vec::new();
            for &e in *exp_group {
                let start = p_row.len();
                for r in 0..rows {
                    for s in 0..slots {
                        if picks_h[r * slots + s] as usize == e && wts_h[r * slots + s] != 0.0 {
                            p_row.push(r as i32);
                            p_slot.push(e as i32);
                            p_wt.push(wts_h[r * slots + s]);
                        }
                    }
                }
                let tot = p_row.len() - start;
                let mut off = 0usize;
                while off < tot {
                    let c = (tot - off).min(16);
                    t_slot.push(e as i32);
                    t_off.push((start + off) as i32);
                    t_cnt.push(c as i32);
                    off += c;
                }
            }
            kernels
                .run_prefill_wave(
                    &stream,
                    &view,
                    &mut pf_sc,
                    wave_idx,
                    d_x.ptr(),
                    dims,
                    d_out_pf.ptr(),
                    &p_row,
                    &p_slot,
                    &p_wt,
                    &t_slot,
                    &t_off,
                    &t_cnt,
                )
                .unwrap();
        }
        let mut out_pf = vec![0.0f32; rows * dims];
        unsafe {
            stream
                .dtoh_async(out_pf.as_mut_ptr() as *mut u8, d_out_pf.ptr(), rows * dims * 4)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let mut pf_max_abs = 0.0f32;
        let mut pf_dot = 0.0f64;
        let mut pf_na = 0.0f64;
        let mut pf_nb = 0.0f64;
        let mut pf_err_sq = 0.0f64;
        for i in 0..rows * dims {
            let a = out_ahead[i];
            let b = out_pf[i];
            let d = (a - b) as f64;
            pf_max_abs = pf_max_abs.max(d.abs() as f32);
            pf_err_sq += d * d;
            pf_dot += (a as f64) * (b as f64);
            pf_na += (a as f64) * (a as f64);
            pf_nb += (b as f64) * (b as f64);
        }
        let pf_cos = pf_dot / (pf_na.sqrt() * pf_nb.sqrt());
        let pf_rel_l2 = (pf_err_sq / pf_na.max(1e-30)).sqrt();
        println!("[RTX 3090 EXL3 5B Prefill Wave vs AHEAD] max_abs={pf_max_abs:.6} rel_L2={pf_rel_l2:.7} cos_sim={pf_cos:.8}");
        assert!(pf_cos > 0.999999, "prefill wave cos_sim too low: {pf_cos}");
        assert!(pf_rel_l2 < 1e-4 && pf_max_abs < 5e-3, "prefill wave error too high: max_abs={pf_max_abs} rel_L2={pf_rel_l2}");
    }

    #[test]
    fn gpu_inkling2_small_mcg_situ_decode_and_prefill_fp64() {
        use crate::tests::{read, upload};
        use m3tis_format::exl3_ref::reference_exl3_matvec;

        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let kernels = Exl3MoeKernels::load(&ctx).unwrap();
        let (dims, inter) = (4608, 2304);
        let widths = [[4, 4, 6], [6, 6, 6]]; // gate, up, down for each expert
        let x: Vec<_> = (0..dims).map(|i| f32_to_bf16(((i * 73 % 193) as f32 - 96.0) / 64.0)).collect();
        let xf: Vec<_> = x.iter().map(|&b| f32::from_bits(u32::from(b) << 16)).collect();
        let dx = upload(&ctx, &stream, &x.repeat(3));
        let input: Vec<_> = (0..dims).map(make_f16_scale).collect();
        let gate = vec![0x3c00u16; inter]; // 1
        let up = vec![0x4000u16; inter]; // 2
        let down_in: Vec<_> = (0..inter).map(make_f16_scale).collect();
        let down_out = vec![0x2000u16; dims]; // 1/128
        let mut trellises = Vec::new();
        let mut expected = Vec::new();
        for (e, &[kg, ku, kd]) in widths.iter().enumerate() {
            let seed = (e as u64 + 1) * 173;
            let gt = gen_trellis(seed, dims / 16, inter / 16, kg);
            let ut = gen_trellis(seed + 1, dims / 16, inter / 16, ku);
            let dt = gen_trellis(seed + 2, inter / 16, dims / 16, kd);
            let g = reference_exl3_matvec(&xf, &gt, kg, &input, &gate, dims, inter);
            let u = reference_exl3_matvec(&xf, &ut, ku, &input, &up, dims, inter);
            assert!(g.iter().any(|&v| v < -4.0) && g.iter().any(|&v| v > 4.0));
            assert!(u.iter().any(|v| v.abs() > 25.0));
            let act: Vec<_> = g
                .iter()
                .zip(u)
                .map(|(&g, u)| {
                    let (g, u) = (f64::from(g), f64::from(u));
                    (4.0 * (g / 4.0).tanh() / (1.0 + (-g).exp()) * 25.0 * (u / 25.0).tanh()) as f32
                })
                .collect();
            expected.push(reference_exl3_matvec(&act, &dt, kd, &down_in, &down_out, inter, dims));
            trellises.push([
                upload(&ctx, &stream, &gt),
                upload(&ctx, &stream, &ut),
                upload(&ctx, &stream, &dt),
            ]);
        }
        let ptrs = [0, 1, 2].map(|p| upload(&ctx, &stream, &[trellises[0][p].ptr(), trellises[1][p].ptr()]));
        let k2 = [0, 1, 2].map(|p| upload(&ctx, &stream, &[widths[0][p] as i32, widths[1][p] as i32]));
        let scale = |v: &[u16]| upload(&ctx, &stream, &v.repeat(2));
        let (di, dg, du, ddi, ddo) =
            (scale(&input), scale(&gate), scale(&up), scale(&down_in), scale(&down_out));
        let view = Exl3ExpertsView {
            gt_ptrs: ptrs[0].ptr(),
            ut_ptrs: ptrs[1].ptr(),
            dt_ptrs: ptrs[2].ptr(),
            k2_g: k2[0].ptr(),
            k2_u: k2[1].ptr(),
            k2_d: k2[2].ptr(),
            suh_g: di.ptr(),
            suh_u: di.ptr(),
            svh_g: dg.ptr(),
            svh_u: du.ptr(),
            suh_d: ddi.ptr(),
            svh_d: ddo.ptr(),
            experts: 2,
            dims,
            inter,
            inters: None,
            swiglu_limit: 4.0,
            up_limit: 25.0,
            act_mode: 2,
            codebook: Codebook::Mcg,
        };

        // Check each bit allocation independently, then combine the two in the third row.
        let picks = upload(&ctx, &stream, &[0, -1, -1, 1, -1, -1, 0, 1, -1]);
        let weights = upload(&ctx, &stream, &[1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.75, 0.25, 0.0]);
        let combined = expected[0].iter().zip(&expected[1]).map(|(a, b)| 0.75 * a + 0.25 * b).collect();
        expected.push(combined);
        let sc = Exl3MoeScratch::alloc(&ctx, 1, 3, dims, inter, 4).unwrap();
        // A disabled shared slot must contribute zero even if its scratch contains NaN.
        stream.memset_d32_async(sc.slot_y.ptr(), f32::NAN.to_bits(), 3 * dims).unwrap();
        let decode = ctx.alloc_device(3 * dims * 4).unwrap();
        for r in 0..3 {
            kernels
                .run_moe(
                    &stream,
                    &view,
                    &sc,
                    dx.at(r * dims * 2),
                    dims,
                    InputDType::Bf16,
                    picks.at(r * 3 * 4),
                    weights.at(r * 3 * 4),
                    decode.at(r * dims * 4),
                    1,
                    3,
                    true,
                )
                .unwrap();
        }
        let prefill = ctx.alloc_device(3 * dims * 4).unwrap();
        stream.memset_d32_async(prefill.ptr(), 0, 3 * dims).unwrap();
        let mut pf = Exl3PrefillScratch::alloc(&ctx, 4, 2, dims, inter).unwrap();
        kernels
            .run_prefill_wave(
                &stream,
                &view,
                &mut pf,
                0,
                dx.ptr(),
                dims,
                prefill.ptr(),
                &[0, 2, 1, 2],
                &[0, 0, 1, 1],
                &[1.0, 0.75, 1.0, 0.25],
                &[0, 1],
                &[0, 2],
                &[2, 2],
            )
            .unwrap();

        for (name, result) in [("decode", decode), ("prefill", prefill)] {
            for (r, row) in read::<f32>(&stream, &result).chunks_exact(dims).enumerate() {
                let (mut dot, mut aa, mut bb, mut max_abs) = (0.0, 0.0, 0.0, 0.0f64);
                for (&a, &b) in row.iter().zip(&expected[r]) {
                    let (a, b) = (f64::from(a), f64::from(b));
                    dot += a * b;
                    aa += a * a;
                    bb += b * b;
                    max_abs = max_abs.max((a - b).abs());
                }
                let cosine = dot / (aa * bb).sqrt();
                let peak = expected[r].iter().map(|v| v.abs()).fold(0.0, f32::max);
                println!("Inkling-2 MCG {name} row {r}: cos={cosine:.9} max_abs={max_abs:.6} peak={peak:.6}");
                assert!(
                    cosine > 0.99999 && max_abs < 0.015,
                    "{name} row {r} cos={cosine}, max_abs={max_abs}"
                );
            }
        }
    }

    #[test]
    fn gpu_inkling2_small_situ_packed_epilogue_fp64() {
        use crate::tests::{read, upload};
        use m3tis_format::exl3_ref::f16_to_f32;

        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let kernels = Exl3MoeKernels::load(&ctx).unwrap();
        let (rows, n) = (16, 128);
        let root_n = (n as f64).sqrt();
        // A DC impulse gives a constant gate/up after the first FWHT. The final FWHT
        // returns one nonzero element per row, including rows with a negative gate.
        let mut z = vec![0.0f32; 2 * rows * n];
        for r in 0..rows {
            z[r * n] = ((r as f64 - 7.5) * root_n * 2.0) as f32;
            z[(rows + r) * n] = ((r as f64 - 5.0) * root_n * 3.0) as f32;
        }
        let dz = upload(&ctx, &stream, &z);
        let ids = upload(&ctx, &stream, &[0]);
        let members = upload(&ctx, &stream, &(0..rows as i32).collect::<Vec<_>>());
        let (sg, su, sd) = (0x3800u16, 0x4000u16, 0x3400u16); // 0.5, 2, 0.25
        let scales = [sg, su, sd].map(|s| upload(&ctx, &stream, &vec![s; n]));
        let output = ctx.alloc_device(rows * n * 2).unwrap();
        for (mut limit, mut up_limit) in [(4.0f32, 25.0f32), (0.0, 25.0), (4.0, 0.0)] {
            let (mut zp, mut uid, mut mem) = (dz.ptr(), ids.ptr(), members.ptr());
            let [mut g, mut u, mut d] = scales.each_ref().map(|s| s.ptr());
            let (mut out, mut nr, mut cols, mut experts, mut mode) =
                (output.ptr(), rows as i32, n as i32, 1i32, 2i32);
            let mut n_of = 0u64;
            let mut args = [
                (&raw mut zp).cast(),
                (&raw mut uid).cast(),
                (&raw mut mem).cast(),
                (&raw mut g).cast(),
                (&raw mut u).cast(),
                (&raw mut d).cast(),
                (&raw mut out).cast(),
                (&raw mut nr).cast(),
                (&raw mut cols).cast(),
                (&raw mut experts).cast(),
                (&raw mut limit).cast(),
                (&raw mut up_limit).cast(),
                (&raw mut mode).cast(),
                (&raw mut n_of).cast(),
            ];
            unsafe {
                kernels.gateup_epilogue_items.launch((1, 1, 1), (128, 1, 1), 0, &stream, &mut args).unwrap()
            };
            let packed = read::<u16>(&stream, &output);
            for r in 0..rows {
                let gg = f64::from(z[r * n]) * 0.5 / root_n;
                let uu = f64::from(z[(rows + r) * n]) * 2.0 / root_n;
                let cap = |v: f64, l: f32| if l > 0.0 { f64::from(l) * (v / f64::from(l)).tanh() } else { v };
                let expected = cap(gg, limit) / (1.0 + (-gg).exp()) * cap(uu, up_limit) * 0.25 * root_n;
                // In the first MMA fragment, column 0 of row r is in lane 4*(r%8),
                // in the low half of its first (rows 0..7) or second (rows 8..15) register.
                let index = 4 * (r % 8) * 8 + (r / 8) * 2;
                let actual = f64::from(f16_to_f32(packed[index]));
                assert!(
                    (actual - expected).abs() < expected.abs() * 0.0005 + 1e-6,
                    "row {r}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn gpu_exl3_relu2_resident_fp64() {
        use crate::nemotron_h_ops::test_device::{read, timing, upload};
        use m3tis_format::exl3_ref::{decode_exl3_tile_16x16, f16_to_f32, fwht128_scaled};

        // Decode the exact MUL1 values once. Keep both basis changes, matvecs,
        // activation and the final weighted sum in f64 throughout the reference.
        let decode = |bytes: &[u8], k2: usize| -> Vec<[f32; 256]> {
            bytes
                .chunks_exact(16 * k2)
                .map(|tile| {
                    let words: Vec<_> =
                        tile.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
                    decode_exl3_tile_16x16(&words, k2, Exl3Codebook::Mul1)
                })
                .collect()
        };
        let matvec = |x: &[f64], tiles: &[[f32; 256]], su: &[u16], sv: &[u16]| {
            let mut h: Vec<_> = x.iter().zip(su).map(|(&x, &w)| x * f16_to_f32(w) as f64).collect();
            fwht128_scaled(&mut h);
            let mut y = vec![0f64; sv.len()];
            for (ki, stripe) in tiles.chunks_exact(sv.len() / 16).enumerate() {
                for (tile, dst) in stripe.iter().zip(y.chunks_exact_mut(16)) {
                    for (r, line) in tile.chunks_exact(16).enumerate() {
                        for (v, &a) in dst.iter_mut().zip(line) {
                            *v += h[ki * 16 + r] * a as f64;
                        }
                    }
                }
            }
            fwht128_scaled(&mut y);
            for (v, &w) in y.iter_mut().zip(sv) {
                *v *= f16_to_f32(w) as f64;
            }
            y
        };

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Exl3MoeKernels::load(&ctx).unwrap();
        let (dims, inter, slots) = (256, 1920, 3);
        let up = [7i32, 8, 10];
        let down = [10i32, 7, 8];
        let mut devices = Vec::new();
        let mut matrices = Vec::new();
        for (i, k2) in up.into_iter().chain(down).enumerate() {
            let (k, n) = if i < slots { (dims, inter) } else { (inter, dims) };
            let t = gen_trellis(430 + i as u64 * 13, k / 16, n / 16, k2 as usize);
            devices.push(upload(&ctx, &s, &t));
            matrices.push(decode(&t, k2 as usize));
        }
        let tables = upload(&ctx, &s, &devices.iter().map(DeviceBuf::ptr).collect::<Vec<_>>());
        let ku = upload(&ctx, &s, &up);
        let kd = upload(&ctx, &s, &down);
        let scales = |n, offset| (0..slots * n).map(|i| make_f16_scale(i + offset)).collect::<Vec<_>>();
        let su = scales(dims, 1);
        let sv = scales(inter, 2);
        let du = scales(inter, 0);
        let dv = scales(dims, 2);
        let suh_u = upload(&ctx, &s, &su);
        let svh_u = upload(&ctx, &s, &sv);
        let suh_d = upload(&ctx, &s, &du);
        let svh_d = upload(&ctx, &s, &dv);
        let v = Exl3ExpertsView {
            gt_ptrs: 0,
            ut_ptrs: tables.ptr(),
            dt_ptrs: tables.at(slots * 8),
            k2_g: 0,
            k2_u: ku.ptr(),
            k2_d: kd.ptr(),
            suh_g: 0,
            svh_g: 0,
            suh_u: suh_u.ptr(),
            svh_u: svh_u.ptr(),
            suh_d: suh_d.ptr(),
            svh_d: svh_d.ptr(),
            experts: slots,
            dims,
            inter,
            inters: None,
            swiglu_limit: 0.1,
            up_limit: 0.1,
            act_mode: 0,
            codebook: Codebook::Mul1,
        };
        let sc = Exl3MoeScratch::alloc(&ctx, 128, slots, dims, inter, 4).unwrap();
        for (rows, logical) in [(1, Some(1856)), (4, Some(1856)), (8, None), (32, Some(1856)), (128, Some(1856))] {
            let stride = dims + 16;
            let input: Vec<_> =
                (0..rows * stride).map(|i| f32_to_bf16(((i * 71 + 43) % 317) as f32 / 80. - 2.)).collect();
            let picks: Vec<_> = (0..rows * slots).map(|i| ((i + i / slots) % slots) as i32).collect();
            let weights: Vec<_> = [0.45f32, 0.87, 1.18].into_iter().cycle().take(rows * slots).collect();
            let x = upload(&ctx, &s, &input);
            let ids = upload(&ctx, &s, &picks);
            let wt = upload(&ctx, &s, &weights);
            let out = ctx.alloc_device(rows * dims * 4).unwrap();
            let run = || {
                kernels
                    .run_moe_relu2_resident(
                        &s,
                        &v,
                        &sc,
                        x.ptr(),
                        stride,
                        InputDType::Bf16,
                        ids.ptr(),
                        wt.ptr(),
                        out.ptr(),
                        rows,
                        slots,
                        logical,
                    )
                    .unwrap()
            };
            run();
            let got = read::<f32>(&s, &out);
            if rows <= 8 {
                s.begin_capture().unwrap();
                run();
                let graph = s.end_capture_instantiate().unwrap();
                s.memset_d32_async(out.ptr(), 0x7fc00000, rows * dims).unwrap();
                graph.launch(&s).unwrap();
                assert_eq!(read::<f32>(&s, &out), got);
                // Replay with new device picks and compare with an uncaptured launch.
                let mut shifted = picks.clone();
                for id in &mut shifted {
                    *id = (*id + 1) % slots as i32;
                }
                let alt = upload(&ctx, &s, &shifted);
                s.dtod_async(ids.ptr(), alt.ptr(), ids.len()).unwrap();
                graph.launch(&s).unwrap();
                let replay = read::<f32>(&s, &out);
                run();
                assert_ne!(got, replay);
                assert_eq!(read::<f32>(&s, &out), replay);
            }
            let mut expected = vec![0.; rows * dims];
            for r in 0..rows {
                let x: Vec<_> = input[r * stride..r * stride + dims]
                    .iter()
                    .map(|&u| f32::from_bits((u as u32) << 16) as f64)
                    .collect();
                for j in r * slots..(r + 1) * slots {
                    let e = picks[j] as usize;
                    let h = e * dims..(e + 1) * dims;
                    let m = e * inter..(e + 1) * inter;
                    let mut y = matvec(&x, &matrices[e], &su[h.clone()], &sv[m.clone()]);
                    for (col, u) in y.iter_mut().enumerate() {
                        *u = if col < logical.unwrap_or(inter) { u.max(0.).powi(2) } else { 0. };
                    }
                    let z = matvec(&y, &matrices[slots + e], &du[m], &dv[h]);
                    for (i, v) in z.into_iter().enumerate() {
                        expected[r * dims + i] += v * weights[j] as f64;
                    }
                }
            }
            let (mut aa, mut ab, mut bb, mut err) = (0., 0., 0., 0.);
            for (&a, &b) in got.iter().zip(&expected) {
                let a = a as f64;
                aa += a * a;
                ab += a * b;
                bb += b * b;
                err += (a - b).powi(2);
            }
            let cos = ab / (aa * bb).sqrt();
            let rel = (err / bb).sqrt();
            println!("EXL3 ReLU2 rows={rows} k2={up:?} logical={logical:?} cos={cos:.9} rel_l2={rel:.8}");
            assert!(cos >= 0.99995 && rel < 0.005);
            timing(&s, &format!("EXL3 ReLU2 256x1920 rows={rows}"), 8, run);
        }
    }

    /// Synthetic MUL1 experts whose tiles sit in one buffer, `k2s[e % len]` wide.
    struct SynthMoe {
        view: Exl3ExpertsView,
        _bufs: Vec<DeviceBuf>,
    }

    fn synth_mul1(ctx: &Arc<CudaContext>, s: &Stream, experts: usize, dims: usize, inter: usize, k2s: &[usize]) -> SynthMoe {
        use crate::nemotron_h_ops::test_device::upload;
        let widths: Vec<i32> = (0..experts).map(|e| k2s[e % k2s.len()] as i32).collect();
        let mut bufs = Vec::new();
        let ptrs = |bufs: &mut Vec<DeviceBuf>, seed: u64, kt: usize, nt: usize| -> CuDevicePtr {
            let tiles = |k2: usize| kt * nt * 16 * k2;
            let mut offs = Vec::new();
            let mut bytes = Vec::new();
            for (e, &k2) in widths.iter().enumerate() {
                offs.push(bytes.len() as u64);
                bytes.extend(gen_trellis(seed + e as u64 * 41, kt, nt, k2 as usize));
                assert_eq!(bytes.len() as u64 - offs[e], tiles(k2 as usize) as u64);
            }
            bufs.push(upload(ctx, s, &bytes));
            let base = bufs.last().unwrap().ptr();
            let table: Vec<u64> = offs.iter().map(|o| base + o).collect();
            bufs.push(upload(ctx, s, &table));
            bufs.last().unwrap().ptr()
        };
        let gt = ptrs(&mut bufs, 1_000, dims / 16, inter / 16);
        let ut = ptrs(&mut bufs, 2_000, dims / 16, inter / 16);
        let dt = ptrs(&mut bufs, 3_000, inter / 16, dims / 16);
        let mut scales = |width: usize, phase: usize| -> CuDevicePtr {
            let h: Vec<u16> = (0..experts * width).map(|i| make_f16_scale(i / 5 + phase)).collect();
            bufs.push(upload(ctx, s, &h));
            bufs.last().unwrap().ptr()
        };
        let (suh_g, suh_u, suh_d) = (scales(dims, 0), scales(dims, 1), scales(inter, 2));
        let (svh_g, svh_u, svh_d) = (scales(inter, 1), scales(inter, 2), scales(dims, 0));
        bufs.push(upload(ctx, s, &widths));
        let k2 = bufs.last().unwrap().ptr();
        let view = Exl3ExpertsView {
            gt_ptrs: gt, ut_ptrs: ut, dt_ptrs: dt, k2_g: k2, k2_u: k2, k2_d: k2,
            suh_g, suh_u, svh_g, svh_u, suh_d, svh_d, experts, dims, inter, inters: None,
            swiglu_limit: 0.0, up_limit: 0.0, act_mode: 0, codebook: Codebook::Mul1,
        };
        SynthMoe { view, _bufs: bufs }
    }

    fn xorshift(s: &mut u64) -> usize {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 11) as usize
    }

    /// `rows x slots` picks over exactly `unique` of `experts`, no expert twice in a row.
    fn synth_picks(seed: &mut u64, rows: usize, slots: usize, experts: usize, unique: usize) -> Vec<i32> {
        assert!(slots <= unique && unique <= experts.min(rows * slots));
        let mut ids: Vec<i32> = (0..experts as i32).collect();
        for i in (1..ids.len()).rev() {
            ids.swap(i, xorshift(seed) % (i + 1));
        }
        (0..rows * slots).map(|p| ids[p % unique]).collect()
    }

    #[test]
    fn gpu_exl3_fast_group_matches_plain_group() {
        use crate::nemotron_h_ops::test_device::{read, upload};
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let s = ctx.stream().unwrap();
        let kern = Exl3MoeKernels::load(&ctx).unwrap();
        let mut seed = 0x6a09_e667_f3bc_c908u64;
        let mut cases = 0;
        for rows in (2..=8).chain([16, 25, 32]) {
            for slots in [1, 4, 8, 10, 32] {
                let p = rows * slots;
                if p > 256 {
                    continue;
                }
                let bufs: Vec<DeviceBuf> = [p, 1, p * rows, p, 1, p * rows].iter()
                    .map(|n| ctx.alloc_device(n * 4).unwrap()).collect();
                // Repeats inside a row, skipped picks, one shared expert, and nothing to group.
                for (experts, spread) in [(6usize, 9usize), (40, 48), (300, 300), (1, 1), (4, 0)] {
                    let picks: Vec<i32> = (0..p).map(|_| match spread {
                        0 => if xorshift(&mut seed) % 2 == 0 { -1 } else { experts as i32 },
                        _ => (xorshift(&mut seed) % (spread + 1)) as i32 - i32::from(spread > 1),
                    }).collect();
                    let d_picks = upload(&ctx, &s, &picks);
                    for buf in &bufs {
                        s.memset_d32_async(buf.ptr(), 0x5555_5555, buf.len() / 4).unwrap();
                    }
                    for (fast, out) in [(false, &bufs[..3]), (true, &bufs[3..])] {
                        let (mut pk, mut u, mut c, mut m) = (d_picks.ptr(), out[0].ptr(), out[1].ptr(), out[2].ptr());
                        let (mut r, mut k, mut e, mut mm) = (rows as i32, slots as i32, experts as i32, rows as i32);
                        let mut args = [(&raw mut pk).cast(), (&raw mut u).cast(), (&raw mut c).cast(), (&raw mut m).cast(),
                            (&raw mut r).cast(), (&raw mut k).cast(), (&raw mut e).cast(), (&raw mut mm).cast()];
                        let (f, shmem) = if fast { (&kern.group_fast, 0) } else { (&kern.group, p as u32 * 4) };
                        unsafe { f.launch((1, 1, 1), (256, 1, 1), shmem, &s, &mut args).unwrap() };
                    }
                    for i in 0..3 {
                        assert_eq!(read::<i32>(&s, &bufs[i]), read::<i32>(&s, &bufs[i + 3]),
                            "rows={rows} slots={slots} experts={experts} output {i}");
                    }
                    cases += 1;
                }
            }
        }
        println!("fast group: {cases} cases identical");
    }

    /// The folded `down` and the fast grouping against the plain kernels: every compiled width,
    /// several inner widths, 2 to 8 rows, waves with and without weights, eager and from a graph.
    #[test]
    fn gpu_exl3_folded_down_matches_plain_bitwise() {
        use crate::nemotron_h_ops::test_device::{read, upload};
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let s = ctx.stream().unwrap();
        let mut kern = Exl3MoeKernels::load(&ctx).unwrap();
        const WIDTHS: [usize; 10] = [2, 4, 5, 6, 7, 8, 10, 12, 14, 16];
        let (experts, slots) = (40, 8);
        let mut seed = 0xbb67_ae85_84ca_a73bu64;
        let (mut cases, mut folded) = (0, 0);
        // Widths below 1,024 with a `down` that splits in four fold; 640 splits in two and must not.
        for (dims, inter) in [(384, 256), (256, 768), (384, 1024), (256, 640)] {
            let sk = Exl3MoeKernels::pick_sk(inter, 8, 1, 4);
            let moe = synth_mul1(&ctx, &s, experts, dims, inter, &WIDTHS);
            let sc = Exl3MoeScratch::alloc(&ctx, 8, slots, dims, inter, 4).unwrap();
            for rows in 2..=8usize {
                let p = rows * slots;
                let x: Vec<f32> = (0..rows * dims).map(|_| (xorshift(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                let w: Vec<f32> = (0..p).map(|i| if i % 11 == 3 { 0.0 } else { (xorshift(&mut seed) % 1000) as f32 / 4000.0 }).collect();
                let mut picks = synth_picks(&mut seed, rows, slots, experts, (p * 3 / 4).clamp(slots, experts));
                // Picks of another wave: read from `slot_y` with weights, left alone without.
                for i in (5..p).step_by(9) {
                    picks[i] = if i % 2 == 0 { -1 } else { experts as i32 + 3 };
                }
                let (d_x, d_w, d_picks) = (upload(&ctx, &s, &x), upload(&ctx, &s, &w), upload(&ctx, &s, &picks));
                let base: Vec<f32> = (0..rows * dims).map(|i| i as f32 * 1e-3).collect();
                let slot_y: Vec<f32> = (0..8 * slots * dims).map(|i| (i % 97) as f32 * 1e-2 - 0.4).collect();
                for (weighted, accum) in [(true, false), (true, true), (false, false)] {
                    let mut want: Option<(Vec<u32>, Vec<u32>)> = None;
                    for (fold, graph) in [(false, false), (true, false), (true, true)] {
                        (kern.fold_groups, kern.group_masks) = (if fold { FOLD_MIN_GROUPS } else { usize::MAX }, fold);
                        let out = upload(&ctx, &s, &base);
                        unsafe { s.htod_async(sc.slot_y.ptr(), slot_y.as_ptr().cast(), sc.slot_y.len()).unwrap() };
                        // A plane the folded kernel leaves unwritten must not be read.
                        s.memset_d32_async(sc.z.ptr(), 0x7fc0_0000, sc.z.len() / 4).unwrap();
                        let run = || kern.run_moe_ext(&s, &moe.view, &sc, d_x.ptr(), dims, InputDType::F32, d_picks.ptr(),
                            if weighted { d_w.ptr() } else { 0 }, out.ptr(), rows, slots, true, p, accum).unwrap();
                        if graph {
                            s.begin_capture().unwrap();
                            run();
                            s.end_capture_instantiate().unwrap().launch(&s).unwrap();
                            s.synchronize().unwrap();
                        } else {
                            run();
                        }
                        let got = (read::<u32>(&s, &out), read::<u32>(&s, &sc.slot_y));
                        match &want {
                            None => want = Some(got),
                            Some(want) => {
                                let diffs = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(a, b)| a != b).count();
                                assert_eq!((diffs(&got.0, &want.0), diffs(&got.1, &want.1)), (0, 0),
                                    "inter={inter} rows={rows} weighted={weighted} accum={accum} graph={graph}");
                                cases += 1;
                                folded += usize::from(kern.folds(rows, p.min(experts), sk));
                            }
                        }
                    }
                }
            }
        }
        println!("folded down: {cases} waves ({folded} folded), 0 bit diffs");
        assert!(folded * 2 > cases, "most cases fell back to the plain kernel");
    }

    /// One expert as a ragged pack stores it: `inter` wide, with scales just as long.
    struct RaggedExpert {
        inter: usize,
        k2: usize,
        /// gate, up, down
        tiles: [Vec<u8>; 3],
        /// suh_g, suh_u, svh_g, svh_u, suh_d, svh_d
        scales: [Vec<u16>; 6],
    }

    struct RaggedMoe {
        experts: Vec<RaggedExpert>,
        /// Tiles packed back to back, NaN in the scale slots past each width.
        ragged: Exl3ExpertsView,
        /// The same experts at the nominal width: other tiles past each width, zeros in the scales.
        padded: Exl3ExpertsView,
        _bufs: Vec<DeviceBuf>,
    }

    /// Experts of `shapes` = `(inter_e, k2)`. Each tile buffer ends with the last byte of the last expert.
    fn ragged_moe(ctx: &Arc<CudaContext>, s: &Stream, shapes: &[(usize, usize)], dims: usize, inter: usize,
            codebook: Codebook, act_mode: i32) -> RaggedMoe {
        use crate::nemotron_h_ops::test_device::upload;
        let experts: Vec<RaggedExpert> = shapes.iter().enumerate().map(|(e, &(n, k2))| {
            let tiles = |seed: u64, kt: usize, nt: usize| gen_trellis(seed + e as u64 * 41, kt, nt, k2);
            let scale = |phase: usize, len: usize| (0..len).map(|i| make_f16_scale((e * 7 + i) / 5 + phase)).collect();
            RaggedExpert {
                inter: n,
                k2,
                tiles: [tiles(1_000, dims / 16, n / 16), tiles(2_000, dims / 16, n / 16), tiles(3_000, n / 16, dims / 16)],
                scales: [scale(0, dims), scale(1, dims), scale(1, n), scale(2, n), scale(2, n), scale(0, dims)],
            }
        }).collect();
        let widen = |x: &RaggedExpert, c: usize| -> Vec<u8> {
            let (kt, nt, own) = if c < 2 { (dims / 16, inter / 16, x.inter / 16) } else { (inter / 16, dims / 16, dims / 16) };
            let mut all = gen_trellis(9_000 + c as u64, kt, nt, x.k2);
            let tile = 16 * x.k2;
            for (row, src) in all.chunks_exact_mut(nt * tile).zip(x.tiles[c].chunks_exact(own * tile)) {
                row[..src.len()].copy_from_slice(src);
            }
            all
        };
        let mut bufs = Vec::new();
        let mut keep = |buf: DeviceBuf| -> CuDevicePtr {
            bufs.push(buf);
            bufs.last().unwrap().ptr()
        };
        let k2 = keep(upload(ctx, s, &shapes.iter().map(|x| x.1 as i32).collect::<Vec<_>>()));
        let inters = keep(upload(ctx, s, &shapes.iter().map(|x| x.0 as i32).collect::<Vec<_>>()));
        let mut view = |wide: bool| -> Exl3ExpertsView {
            let [gt_ptrs, ut_ptrs, dt_ptrs] = [0, 1, 2].map(|c| {
                let (mut bytes, mut table) = (Vec::new(), Vec::new());
                for x in &experts {
                    table.push(bytes.len() as u64);
                    bytes.extend(if wide { widen(x, c) } else { x.tiles[c].clone() });
                }
                let base = keep(upload(ctx, s, &bytes));
                table.iter_mut().for_each(|at| *at += base);
                keep(upload(ctx, s, &table))
            });
            let [suh_g, suh_u, svh_g, svh_u, suh_d, svh_d] = [dims, dims, inter, inter, inter, dims].into_iter().enumerate()
                .map(|(i, stride)| {
                    let mut all = vec![if wide { 0u16 } else { 0x7e00 }; experts.len() * stride];
                    for (slot, x) in all.chunks_exact_mut(stride).zip(&experts) {
                        slot[..x.scales[i].len()].copy_from_slice(&x.scales[i]);
                    }
                    keep(upload(ctx, s, &all))
                }).collect::<Vec<_>>().try_into().unwrap();
            Exl3ExpertsView {
                gt_ptrs, ut_ptrs, dt_ptrs, k2_g: k2, k2_u: k2, k2_d: k2, suh_g, suh_u, svh_g, svh_u, suh_d, svh_d,
                experts: experts.len(), dims, inter, inters: (!wide).then_some(inters),
                swiglu_limit: 0.0, up_limit: 0.0, act_mode, codebook,
            }
        };
        let (ragged, padded) = (view(false), view(true));
        RaggedMoe { experts, ragged, padded, _bufs: bufs }
    }

    /// NaN as one f32 and as two f16: whatever a kernel should not read or write starts as this.
    const POISON: u32 = 0x7fff_7fff;

    /// One launch path over some `(input row, expert)` pairs, with the output of each pair on its own.
    struct RaggedRun {
        name: String,
        pairs: Vec<(usize, usize)>,
        out: Vec<f32>,
    }

    /// Inputs whose values are exact in bf16, f16 and f32.
    fn ragged_inputs(rows: usize, dims: usize) -> Vec<f32> {
        (0..rows * dims).map(|i| ((i * 29 + i / dims * 13 + 7) % 129) as f32 / 64.0 - 1.0).collect()
    }

    /// Runs `v` through every path the models launch: decode, verify (plain and folded `down`, split-K,
    /// eager and from a graph), the wide group kernels, prefill waves, and the compact and packed ones.
    fn ragged_runs(ctx: &Arc<CudaContext>, s: &Stream, kern: &mut Exl3MoeKernels, v: &Exl3ExpertsView) -> Vec<RaggedRun> {
        use crate::nemotron_h_ops::test_device::{read, upload};
        const ROWS: usize = 64;
        let (dims, inter, experts) = (v.dims, v.inter, v.experts);
        let x = ragged_inputs(ROWS, dims);
        let d_x = upload(ctx, s, &x);
        let d_x16 = upload(ctx, s, &x.iter().map(|&a| f32_to_bf16(a)).collect::<Vec<_>>());
        let scratch = |bytes: usize| -> DeviceBuf {
            let buf = ctx.alloc_device(bytes).unwrap();
            s.memset_d32_async(buf.ptr(), POISON, bytes / 4).unwrap();
            buf
        };
        let clear = |sc: &Exl3MoeScratch| {
            for buf in [&sc.xg, &sc.xu, &sc.xd, &sc.z, &sc.slot_y] {
                s.memset_d32_async(buf.ptr(), POISON, buf.len() / 4).unwrap();
            }
        };
        let mut runs = Vec::new();

        let slots = experts.min(4);
        let expert_of = |r: usize, k: usize| (r * 9 + k * 5) % experts;
        let mut wave = |name: String, first: usize, rows: usize, ahead: bool, fold: bool, graph: bool| -> RaggedRun {
            let sc = Exl3MoeScratch::alloc(ctx, rows, slots, dims, inter, 4).unwrap();
            clear(&sc);
            let pairs: Vec<_> = (0..rows * slots).map(|p| (first + p / slots, expert_of(first + p / slots, p % slots))).collect();
            let picks = upload(ctx, s, &pairs.iter().map(|p| p.1 as i32).collect::<Vec<_>>());
            kern.fold_groups = if fold { 1 } else { usize::MAX };
            let run = || kern.run_moe_ext(s, v, &sc, d_x.at(first * dims * 4), dims, InputDType::F32, picks.ptr(), 0, 0,
                rows, slots, ahead, rows * slots, false).unwrap();
            if graph {
                s.begin_capture().unwrap();
                run();
                s.end_capture_instantiate().unwrap().launch(s).unwrap();
                s.synchronize().unwrap();
            } else {
                run();
            }
            RaggedRun { name, pairs, out: read(s, &sc.slot_y) }
        };
        for rows in [2, 5, 8] {
            runs.push(wave(format!("verify {rows}"), 0, rows, true, false, false));
            runs.push(wave(format!("verify {rows} folded"), 0, rows, true, true, false));
        }
        runs.push(wave("verify 8 folded graph".into(), 0, 8, true, true, true));
        runs.push(wave("verify 8 plain kernel".into(), 0, 8, false, false, false));
        runs.push(wave("rows 9".into(), 0, 9, true, false, false));
        runs.push(wave("rows 32".into(), 0, 32, true, false, false));
        runs.push(wave("rows 32 plain kernel".into(), 0, 32, false, false, false));
        let mut decode = RaggedRun { name: "decode".into(), pairs: Vec::new(), out: Vec::new() };
        for r in 0..8 {
            let one = wave(String::new(), r, 1, true, false, false);
            decode.pairs.extend(one.pairs);
            decode.out.extend(one.out);
        }
        runs.push(decode);

        // One expert per row from here on. The last one takes 40 rows, so it fills several tiles.
        let pairs: Vec<_> = (0..ROWS).map(|r| (r, if r < 40 { experts - 1 } else { r % experts })).collect();
        let rows_of: Vec<Vec<i32>> =
            (0..experts).map(|e| pairs.iter().filter(|p| p.1 == e).map(|p| p.0 as i32).collect()).collect();
        // `(expert, rows)` of each work item, in expert order.
        let items = |size: usize| -> Vec<(i32, &[i32])> {
            rows_of.iter().enumerate().flat_map(|(e, rows)| rows.chunks(size).map(move |c| (e as i32, c))).collect()
        };
        let picks = upload(ctx, s, &pairs.iter().map(|p| p.1 as i32).collect::<Vec<_>>());
        let ones = upload(ctx, s, &[1f32; ROWS]);
        {
            let tiles = items(16);
            let mut sc = Exl3PrefillScratch::alloc(ctx, ROWS, tiles.len(), dims, inter).unwrap();
            for buf in [&sc.xg, &sc.xu, &sc.xd, &sc.z] {
                s.memset_d32_async(buf.ptr(), POISON, buf.len() / 4).unwrap();
            }
            let out = ctx.alloc_device(ROWS * dims * 4).unwrap();
            s.memset_d32_async(out.ptr(), 0, ROWS * dims).unwrap();
            let pair_row: Vec<i32> = tiles.iter().flat_map(|t| t.1.iter().copied()).collect();
            let pair_slot: Vec<i32> = pair_row.iter().map(|&r| pairs[r as usize].1 as i32).collect();
            let count: Vec<i32> = tiles.iter().map(|t| t.1.len() as i32).collect();
            let offset: Vec<i32> = count.iter().scan(0, |at, n| Some(std::mem::replace(at, *at + n))).collect();
            kern.run_prefill_wave(s, v, &mut sc, 0, d_x16.ptr(), dims, out.ptr(), &pair_row, &pair_slot, &[1.0; ROWS],
                &tiles.iter().map(|t| t.0).collect::<Vec<_>>(), &offset, &count).unwrap();
            runs.push(RaggedRun { name: "prefill".into(), pairs: pairs.clone(), out: read(s, &out) });
        }
        if v.codebook == Codebook::Mul1 {
            // Members are `row << 5 | slot`, and the only slot of a row is 0.
            let members = |items: &[(i32, &[i32])], size: usize| -> Vec<i32> {
                items.iter().flat_map(|t| (0..size).map(|m| t.1.get(m).map_or(-1, |r| r << 5))).collect()
            };
            let tiles = items(16);
            let sc = Exl3MoeScratch::alloc(ctx, ROWS, 1, dims, inter, 1).unwrap();
            clear(&sc);
            let uids: Vec<i32> = tiles.iter().map(|t| t.0).collect();
            let (mem, count) = (members(&tiles, 16), [tiles.len() as i32]);
            unsafe {
                s.htod_async(sc.uids.ptr(), uids.as_ptr().cast(), uids.len() * 4).unwrap();
                s.htod_async(sc.members.ptr(), mem.as_ptr().cast(), mem.len() * 4).unwrap();
                s.htod_async(sc.ucount.ptr(), count.as_ptr().cast(), 4).unwrap();
            }
            let out = scratch(ROWS * dims * 4);
            kern.run_moe_compact(s, v, &sc, d_x.ptr(), picks.ptr(), ones.ptr(), out.ptr(), ROWS, 1, tiles.len()).unwrap();
            runs.push(RaggedRun { name: "compact".into(), pairs: pairs.clone(), out: read(s, &out) });

            let packed = items(32);
            let uids = upload(ctx, s, &packed.iter().map(|t| t.0).collect::<Vec<_>>());
            let mem = upload(ctx, s, &members(&packed, 32));
            let count = upload(ctx, s, &[packed.len() as i32]);
            // Several passes and column chunks: three items and 128 columns at a time.
            let (batch, cols) = (3 * 32, 128);
            let (xg, xu, xd) = (scratch(batch * dims * 2), scratch(batch * dims * 2), scratch(packed.len() * 32 * inter * 2));
            let (z_gu, z_d, out) = (scratch(2 * batch * inter * 4), scratch(ROWS * cols * 4), scratch(ROWS * dims * 4));
            let b = Exl3PackedMoe {
                uids: uids.ptr(), ucount: count.ptr(), members: mem.ptr(), batch_items: 3, xg: xg.ptr(), xu: xu.ptr(),
                xd: xd.ptr(), z_gu: z_gu.ptr(), down_cols: cols, z_d: z_d.ptr(),
            };
            kern.run_moe_packed(s, v, &b, d_x.ptr(), picks.ptr(), ones.ptr(), out.ptr(), ROWS, 1, packed.len()).unwrap();
            runs.push(RaggedRun { name: "packed".into(), pairs, out: read(s, &out) });
        }
        runs
    }

    /// Every width with every `k2`, narrowest last so that it sits at the end of the tile buffers.
    fn ragged_shapes() -> Vec<(usize, usize)> {
        (0..12).map(|e| ([1024, 768, 512, 256][e % 4], [6, 8, 10][e / 4])).collect()
    }

    fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
        let err: f64 = got.iter().zip(want).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum();
        (err / want.iter().map(|&b| (b as f64).powi(2)).sum::<f64>()).sqrt()
    }

    /// Carved experts against `exl3_ref` on tiles and scales of their own width, one pair at a time.
    #[test]
    fn gpu_exl3_ragged_matches_cpu_reference() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let s = ctx.stream().unwrap();
        let mut kern = Exl3MoeKernels::load(&ctx).unwrap();
        let dims = 256;
        let x = ragged_inputs(64, dims);
        for (codebook, reference) in [(Codebook::Mul1, Exl3Codebook::Mul1), (Codebook::Mcg, Exl3Codebook::Mcg)] {
            let moe = ragged_moe(&ctx, &s, &ragged_shapes(), dims, 1024, codebook, 0);
            let mut want = std::collections::HashMap::new();
            for run in ragged_runs(&ctx, &s, &mut kern, &moe.ragged) {
                let mut worst = 0f64;
                for (&(r, e), got) in run.pairs.iter().zip(run.out.chunks_exact(dims)) {
                    let want = want.entry((r, e)).or_insert_with(|| {
                        let RaggedExpert { inter, k2, tiles: [g, u, d], scales: [sg, su, vg, vu, sd, vd] } = &moe.experts[e];
                        reference_exl3_expert_mlp_cb(&x[r * dims..][..dims], g, u, d, *k2, *k2, *k2,
                            sg, su, vg, vu, sd, vd, dims, *inter, 0.0, reference)
                    });
                    let rel = rel_l2(got, want);
                    assert!(rel < 0.005, "{codebook:?} {}: row {r} expert {e} {:?} rel_l2={rel}", run.name, ragged_shapes()[e]);
                    worst = worst.max(rel);
                }
                println!("ragged {codebook:?} {:22} {:3} pairs, worst rel_l2 vs reference {worst:.2e}", run.name, run.pairs.len());
            }
        }
    }

    /// Carved experts against the same experts zero-padded to the nominal width. `down` splits K by the
    /// expert's width, so a narrow expert adds up in another order; a full-width one must match in every bit.
    #[test]
    fn gpu_exl3_ragged_matches_zero_padded() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let s = ctx.stream().unwrap();
        let mut kern = Exl3MoeKernels::load(&ctx).unwrap();
        let (dims, shapes) = (384, ragged_shapes());
        let bits = |v: &[f32]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
        for codebook in [Codebook::Mul1, Codebook::Mcg] {
            let moe = ragged_moe(&ctx, &s, &shapes, dims, 1024, codebook, 1);
            let ragged = ragged_runs(&ctx, &s, &mut kern, &moe.ragged);
            let padded = ragged_runs(&ctx, &s, &mut kern, &moe.padded);
            for (run, want) in ragged.iter().zip(&padded) {
                let mut worst = 0f64;
                for ((&(r, e), got), want) in run.pairs.iter().zip(run.out.chunks_exact(dims)).zip(want.out.chunks_exact(dims)) {
                    let rel = rel_l2(got, want);
                    assert!(rel < 1e-5, "{codebook:?} {}: row {r} expert {e} {:?} rel_l2={rel}", run.name, shapes[e]);
                    assert!(shapes[e].0 < 1024 || bits(got) == bits(want), "{codebook:?} {}: full-width expert {e} changed", run.name);
                    worst = worst.max(rel);
                }
                println!("ragged {codebook:?} {:22} worst rel_l2 vs padded {worst:.2e}", run.name);
            }
            // Greedy decoding and drafted verification must agree, so these paths share every bit.
            let out = |name: &str| bits(&ragged.iter().find(|run| run.name == name).unwrap().out);
            let verify = out("verify 8");
            for name in ["decode", "verify 8 folded", "verify 8 folded graph", "verify 8 plain kernel"] {
                assert!(out(name) == verify, "{codebook:?} {name} differs from verify 8");
            }
            for rows in [2, 5] {
                let n = rows * 4 * dims;
                assert!(out(&format!("verify {rows}")) == verify[..n], "{codebook:?} verify {rows} differs from verify 8");
                assert!(out(&format!("verify {rows} folded")) == verify[..n], "{codebook:?} folded {rows} differs from verify 8");
            }
            if codebook == Codebook::Mul1 {
                assert!(out("packed") == out("compact"), "packed differs from compact");
            }
        }
    }

    /// The narrowest expert at the very end of its tile buffers, on every path: run under `memcheck` to
    /// see reads past them. Columns past its width must stay as they were in the scratch planes.
    #[test]
    fn gpu_exl3_ragged_stays_inside_its_width() {
        use crate::nemotron_h_ops::test_device::{read, upload};
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let s = ctx.stream().unwrap();
        let mut kern = Exl3MoeKernels::load(&ctx).unwrap();
        let (dims, inter) = (256, 1024);
        for codebook in [Codebook::Mul1, Codebook::Mcg] {
            for k2 in [6, 8, 10] {
                let moe = ragged_moe(&ctx, &s, &[(1024, k2), (512, k2), (256, k2)], dims, inter, codebook, 1);
                for run in ragged_runs(&ctx, &s, &mut kern, &moe.ragged) {
                    assert!(run.out.iter().all(|v| v.is_finite()), "{codebook:?} k2={k2} {}", run.name);
                }
                for rows in [1, 4, 9] {
                    let sc = Exl3MoeScratch::alloc(&ctx, rows, 3, dims, inter, 4).unwrap();
                    s.memset_d32_async(sc.xd.ptr(), POISON, sc.xd.len() / 4).unwrap();
                    let x = upload(&ctx, &s, &ragged_inputs(rows, dims));
                    let picks: Vec<i32> = (0..rows * 3).map(|p| ((p + p / 3) % 3) as i32).collect();
                    let d_picks = upload(&ctx, &s, &picks);
                    kern.run_moe_ext(&s, &moe.ragged, &sc, x.ptr(), dims, InputDType::F32, d_picks.ptr(), 0, 0,
                        rows, 3, true, rows * 3, false).unwrap();
                    for (row, &e) in read::<u16>(&s, &sc.xd).chunks_exact(inter).zip(&picks) {
                        let (live, past) = row.split_at(moe.experts[e as usize].inter);
                        assert!(live.iter().all(|&h| h & 0x7c00 != 0x7c00), "{codebook:?} k2={k2} rows={rows} expert {e}: column missing");
                        assert!(past.iter().all(|&h| h == 0x7fff), "{codebook:?} k2={k2} rows={rows} expert {e}: wrote past its width");
                    }
                }
            }
        }
    }

    /// Whole-wave time with the plain and folded `down` over expert counts, for `FOLD_MIN_GROUPS`.
    /// `eager` sizes the grid by the experts in the wave, `graph` by every pick, as a captured
    /// wave must.
    #[test]
    #[ignore = "GPU microbenchmark of the folded down GEMM and the fast grouping"]
    fn gpu_exl3_fold_bench() {
        use crate::nemotron_h_ops::test_device::upload;
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let s = ctx.stream().unwrap();
        let mut kern = Exl3MoeKernels::load(&ctx).unwrap();
        let mut seed = 0x3c6e_f372_fe94_f82bu64;
        for (label, dims, inter, k2, slots) in [("Ornith", 3072, 1024, 6, 8), ("Flash-Next", 2560, 640, 5, 10)] {
            let experts = 64;
            let moe = synth_mul1(&ctx, &s, experts, dims, inter, &[k2]);
            let sc = Exl3MoeScratch::alloc(&ctx, 8, slots, dims, inter, 4).unwrap();
            let x = upload(&ctx, &s, &vec![0.5f32; 8 * dims]);
            let w = upload(&ctx, &s, &vec![0.1f32; 8 * slots]);
            let out = ctx.alloc_device(8 * dims * 4).unwrap();
            for rows in 2..=8usize {
                let p = rows * slots;
                for unique in [2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64] {
                    if unique > p {
                        continue;
                    }
                    // Below `slots` experts the rest of each row belongs to another wave.
                    let mut picks = vec![-1; p];
                    if unique >= slots {
                        picks = synth_picks(&mut seed, rows, slots, experts, unique);
                    } else {
                        for (i, pick) in picks.iter_mut().enumerate().filter(|(i, _)| i % slots < unique) {
                            *pick = (i % slots) as i32;
                        }
                    }
                    let d_picks = upload(&ctx, &s, &picks);
                    let mut time = |fold: bool, masks: bool, grid: usize| -> f64 {
                        (kern.fold_groups, kern.group_masks) = (if fold { 1 } else { usize::MAX }, masks);
                        let run = |n: usize| {
                            for _ in 0..n {
                                kern.run_moe_ext(&s, &moe.view, &sc, x.ptr(), dims, InputDType::F32, d_picks.ptr(), w.ptr(),
                                    out.ptr(), rows, slots, true, grid, false).unwrap();
                            }
                            s.synchronize().unwrap();
                        };
                        run(20);
                        let mut us: Vec<f64> = (0..7).map(|_| {
                            let t = std::time::Instant::now();
                            run(60);
                            t.elapsed().as_secs_f64() * 1e6 / 60.0
                        }).collect();
                        us.sort_by(f64::total_cmp);
                        us[3]
                    };
                    let plain = [time(false, false, unique), time(false, false, p)];
                    let masks = [time(false, true, unique), time(false, true, p)];
                    let fold = [time(true, true, unique), time(true, true, p)];
                    println!("{label:10} rows={rows} experts={unique:2}: eager {:6.1} group {:6.1} +fold {:6.1} ({:+5.1}) | graph {:6.1} group {:6.1} +fold {:6.1} ({:+5.1})",
                        plain[0], masks[0], fold[0], fold[0] - masks[0], plain[1], masks[1], fold[1], fold[1] - masks[1]);
                }
            }
        }
    }

    /// The GPU decodes every 16-bit MUL1 state to the bits of `decode_mul1_state`, the reference the
    /// CPU expert kernel is held to as well (`cpu_mul1` in m3tis-cache).
    #[test]
    fn gpu_exl3_mul1_decoder_matches_reference_on_every_state() {
        use crate::nemotron_h_ops::test_device::{read, upload};
        use m3tis_format::exl3_ref::{decode_exl3_tile_16x16, decode_mul1_state, Exl3Codebook};
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let s = ctx.stream().unwrap();
        let kern = Exl3MoeKernels::load(&ctx).unwrap();
        // Two million random windows leave none of the 65,536 states out.
        let (k, n, k2) = (2048usize, 1024usize, 6usize);
        let mut seed = 0x510e_527f_ade6_82d1u64;
        let trellis: Vec<u32> = (0..k / 16 * (n / 16) * 4 * k2).map(|_| xorshift(&mut seed) as u32).collect();
        let (d_t, tmp) = (upload(&ctx, &s, &trellis), ctx.alloc_device(k * n * 4).unwrap());
        let (mut t, mut o) = (d_t.ptr(), tmp.ptr());
        let (mut nt, mut n0, mut nc, mut w, mut cb) = ((n / 16) as i32, 0i32, n as i32, k2 as i32, Codebook::Mul1 as i32);
        let mut args = [(&raw mut t).cast(), (&raw mut o).cast(), (&raw mut nt).cast(), (&raw mut n0).cast(),
            (&raw mut nc).cast(), (&raw mut w).cast(), (&raw mut cb).cast()];
        unsafe { kern.dequant_tiles_chunk.launch(((n / 16) as u32, (k / 16) as u32, 1), (32, 1, 1), 0, &s, &mut args).unwrap() };
        let got = read::<f32>(&s, &tmp);
        let mut seen = std::collections::HashSet::new();
        let mut diffs = 0;
        for (i, tile) in trellis.chunks_exact(4 * k2).enumerate() {
            let want = decode_exl3_tile_16x16(tile, k2, Exl3Codebook::Mul1);
            for (j, w) in want.iter().enumerate() {
                let (row, col) = (i / (n / 16) * 16 + j / 16, i % (n / 16) * 16 + j % 16);
                diffs += usize::from(got[row * n + col].to_bits() != w.to_bits());
            }
            for end in (1..=256usize).map(|p| p * k2 / 2) {
                let at = |bit: usize| trellis[i * 4 * k2 + bit / 32 % (4 * k2)] >> (31 - bit % 32) & 1;
                let bits = 128 * k2;
                seen.insert((0..16).fold(0u32, |st, b| st << 1 | at((end + bits - 16 + b) % bits)));
            }
        }
        let values: std::collections::HashSet<u32> = (0..65536).map(|st| decode_mul1_state(st).to_bits()).collect();
        println!("MUL1 decoder: {} states, {} values, {diffs} diffs in {} weights", seen.len(), values.len(), k * n);
        assert_eq!((seen.len(), diffs), (65536, 0));
    }

    #[test]
    fn gpu_exl3_mul1_mixed_widths_match_cpu_reference() {
        check_mul1_mixed(2, [[4, 6, 8, 10]; 3]);
        for rows in [1, 2, 9] {
            check_mul1_mixed(rows, [[5, 6, 4, 16], [6, 5, 16, 4], [4, 16, 5, 6]]);
            check_mul1_mixed(rows, [[7, 6, 7, 8], [7, 7, 6, 8], [7, 8, 7, 6]]);
        }
    }

    fn check_mul1_mixed(rows: usize, k2s: [[usize; 4]; 3]) {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let kernels = Exl3MoeKernels::load(&ctx).expect("load exl3_moe.cubin");

        let dims = 256usize;
        let inter = 256usize;
        let slots = 4usize;
        let n_experts = 4usize;

        let mut gt_host = Vec::new();
        let mut ut_host = Vec::new();
        let mut dt_host = Vec::new();
        let mut gt_dev = Vec::new();
        let mut ut_dev = Vec::new();
        let mut dt_dev = Vec::new();
        for e in 0..n_experts {
            let g = gen_trellis(500 + e as u64 * 19, dims / 16, inter / 16, k2s[0][e]);
            let u = gen_trellis(600 + e as u64 * 29, dims / 16, inter / 16, k2s[1][e]);
            let d = gen_trellis(700 + e as u64 * 37, inter / 16, dims / 16, k2s[2][e]);
            let dg = ctx.alloc_device(g.len()).unwrap();
            let du = ctx.alloc_device(u.len()).unwrap();
            let dd = ctx.alloc_device(d.len()).unwrap();
            unsafe {
                stream.htod_async(dg.ptr(), g.as_ptr(), g.len()).unwrap();
                stream.htod_async(du.ptr(), u.as_ptr(), u.len()).unwrap();
                stream.htod_async(dd.ptr(), d.as_ptr(), d.len()).unwrap();
            }
            gt_host.push(g);
            ut_host.push(u);
            dt_host.push(d);
            gt_dev.push(dg);
            ut_dev.push(du);
            dt_dev.push(dd);
        }

        let gt_ptrs_h: Vec<u64> = gt_dev.iter().map(|b| b.ptr()).collect();
        let ut_ptrs_h: Vec<u64> = ut_dev.iter().map(|b| b.ptr()).collect();
        let dt_ptrs_h: Vec<u64> = dt_dev.iter().map(|b| b.ptr()).collect();
        let k2_i32 = k2s.map(|projection| projection.map(|k2| k2 as i32));

        let d_gt_ptrs = ctx.alloc_device(n_experts * 8).unwrap();
        let d_ut_ptrs = ctx.alloc_device(n_experts * 8).unwrap();
        let d_dt_ptrs = ctx.alloc_device(n_experts * 8).unwrap();
        let d_k2 = ctx.alloc_device(std::mem::size_of_val(&k2_i32)).unwrap();
        unsafe {
            stream.htod_async(d_gt_ptrs.ptr(), gt_ptrs_h.as_ptr() as *const u8, n_experts * 8).unwrap();
            stream.htod_async(d_ut_ptrs.ptr(), ut_ptrs_h.as_ptr() as *const u8, n_experts * 8).unwrap();
            stream.htod_async(d_dt_ptrs.ptr(), dt_ptrs_h.as_ptr() as *const u8, n_experts * 8).unwrap();
            stream.htod_async(d_k2.ptr(), k2_i32.as_ptr() as *const u8, d_k2.len()).unwrap();
        }

        let suh_g_h: Vec<u16> = (0..n_experts * dims).map(make_f16_scale).collect();
        let suh_u_h: Vec<u16> = (0..n_experts * dims).map(|i| make_f16_scale(i + 1)).collect();
        let svh_g_h: Vec<u16> = (0..n_experts * inter).map(|_| make_f16_one()).collect();
        let svh_u_h: Vec<u16> = (0..n_experts * inter).map(|_| make_f16_one()).collect();
        let suh_d_h: Vec<u16> = (0..n_experts * inter).map(make_f16_scale).collect();
        let svh_d_h: Vec<u16> = (0..n_experts * dims).map(|_| make_f16_one()).collect();

        let upload_u16 = |v: &[u16]| -> DeviceBuf {
            let b = ctx.alloc_device(v.len() * 2).unwrap();
            unsafe {
                stream.htod_async(b.ptr(), v.as_ptr() as *const u8, v.len() * 2).unwrap();
            }
            b
        };
        let d_suh_g = upload_u16(&suh_g_h);
        let d_suh_u = upload_u16(&suh_u_h);
        let d_svh_g = upload_u16(&svh_g_h);
        let d_svh_u = upload_u16(&svh_u_h);
        let d_suh_d = upload_u16(&suh_d_h);
        let d_svh_d = upload_u16(&svh_d_h);

        let mut x_f32 = vec![0.0f32; rows * dims];
        let mut x_bf16 = vec![0u16; rows * dims];
        for i in 0..rows * dims {
            let val = (((i * 29 + 7) % 200) as f32 - 100.0) * 0.01;
            let b16 = f32_to_bf16(val);
            x_bf16[i] = b16;
            x_f32[i] = f32::from_bits((b16 as u32) << 16);
        }
        let d_x = upload_u16(&x_bf16);

        let picks_h: Vec<i32> = [0, 1, 2, 3, 3, 2, 1, 0].into_iter().cycle().take(rows * slots).collect();
        let wts_h: Vec<f32> = [0.25, 0.35, 0.2, 0.2, 0.4, 0.3, 0.2, 0.1]
            .into_iter().cycle().take(rows * slots).collect();
        let d_picks = ctx.alloc_device(rows * slots * 4).unwrap();
        let d_wts = ctx.alloc_device(rows * slots * 4).unwrap();
        let d_out_ahead = ctx.alloc_device(rows * dims * 4).unwrap();
        let d_out_plain = ctx.alloc_device(rows * dims * 4).unwrap();
        unsafe {
            stream.htod_async(d_picks.ptr(), picks_h.as_ptr() as *const u8, d_picks.len()).unwrap();
            stream.htod_async(d_wts.ptr(), wts_h.as_ptr() as *const u8, d_wts.len()).unwrap();
        }

        let sc = Exl3MoeScratch::alloc(&ctx, rows, slots, dims, inter, 4).unwrap();
        stream.memset_d32_async(sc.slot_y.ptr(), 0, rows * slots * dims).unwrap();

        let view = Exl3ExpertsView {
            gt_ptrs: d_gt_ptrs.ptr(),
            ut_ptrs: d_ut_ptrs.ptr(),
            dt_ptrs: d_dt_ptrs.ptr(),
            k2_g: d_k2.ptr(),
            k2_u: d_k2.at(n_experts * 4),
            k2_d: d_k2.at(2 * n_experts * 4),
            suh_g: d_suh_g.ptr(),
            suh_u: d_suh_u.ptr(),
            svh_g: d_svh_g.ptr(),
            svh_u: d_svh_u.ptr(),
            suh_d: d_suh_d.ptr(),
            svh_d: d_svh_d.ptr(),
            experts: n_experts,
            dims,
            inter,
            inters: None,
            swiglu_limit: 0.0,
            up_limit: 0.0,
            act_mode: 0,
            codebook: Codebook::Mul1,
        };

        kernels
            .run_moe(&stream, &view, &sc, d_x.ptr(), dims, InputDType::Bf16, d_picks.ptr(), d_wts.ptr(), d_out_ahead.ptr(), rows, slots, true)
            .unwrap();
        kernels
            .run_moe(&stream, &view, &sc, d_x.ptr(), dims, InputDType::Bf16, d_picks.ptr(), d_wts.ptr(), d_out_plain.ptr(), rows, slots, false)
            .unwrap();

        let mut out_ahead = vec![0.0f32; rows * dims];
        let mut out_plain = vec![0.0f32; rows * dims];
        unsafe {
            stream.dtoh_async(out_ahead.as_mut_ptr() as *mut u8, d_out_ahead.ptr(), rows * dims * 4).unwrap();
            stream.dtoh_async(out_plain.as_mut_ptr() as *mut u8, d_out_plain.ptr(), rows * dims * 4).unwrap();
        }
        stream.synchronize().unwrap();

        for i in 0..rows * dims {
            assert_eq!(out_ahead[i].to_bits(), out_plain[i].to_bits(), "MUL1 AHEAD != PLAIN at {i}");
        }

        let mut err_sq = 0.0f64;
        let mut dot = 0.0f64;
        let mut n_gpu = 0.0f64;
        let mut n_ref = 0.0f64;
        for r in 0..rows {
            let mut ref_row = vec![0.0f32; dims];
            for s in 0..slots {
                let e = picks_h[r * slots + s] as usize;
                let w = wts_h[r * slots + s];
                let y = reference_exl3_expert_mlp_cb(
                    &x_f32[r * dims..(r + 1) * dims],
                    &gt_host[e],
                    &ut_host[e],
                    &dt_host[e],
                    k2s[0][e],
                    k2s[1][e],
                    k2s[2][e],
                    &suh_g_h[e * dims..(e + 1) * dims],
                    &suh_u_h[e * dims..(e + 1) * dims],
                    &svh_g_h[e * inter..(e + 1) * inter],
                    &svh_u_h[e * inter..(e + 1) * inter],
                    &suh_d_h[e * inter..(e + 1) * inter],
                    &svh_d_h[e * dims..(e + 1) * dims],
                    dims,
                    inter,
                    0.0,
                    Exl3Codebook::Mul1,
                );
                for j in 0..dims {
                    ref_row[j] += w * y[j];
                }
            }
            for j in 0..dims {
                let g = out_ahead[r * dims + j] as f64;
                let rf = ref_row[j] as f64;
                let diff = g - rf;
                err_sq += diff * diff;
                dot += g * rf;
                n_gpu += g * g;
                n_ref += rf * rf;
            }
        }
        let rel_l2 = (err_sq / n_ref.max(1e-30)).sqrt();
        let cos = dot / (n_gpu.sqrt() * n_ref.sqrt());
        println!("[RTX 3090 EXL3 MUL1 rows={rows} k2={k2s:?} parity] rel_L2={rel_l2:.6} cos_sim={cos:.8}");
        assert!(cos > 0.99995, "MUL1 cos_sim too low: {cos}");
        assert!(rel_l2 < 0.005, "MUL1 rel_L2 too high: {rel_l2}");

        // Also check MUL1 prefill wave matches AHEAD
        let mut pf_sc = Exl3PrefillScratch::alloc(&ctx, 64, 32, dims, inter).unwrap();
        let d_out_pf = ctx.alloc_device(rows * dims * 4).unwrap();
        stream.memset_d32_async(d_out_pf.ptr(), 0, rows * dims).unwrap();
        let mut p_row = Vec::new();
        let mut p_slot = Vec::new();
        let mut p_wt = Vec::new();
        let mut t_slot = Vec::new();
        let mut t_off = Vec::new();
        let mut t_cnt = Vec::new();
        for e in 0..n_experts {
            let start = p_row.len();
            for r in 0..rows {
                for s in 0..slots {
                    if picks_h[r * slots + s] as usize == e {
                        p_row.push(r as i32);
                        p_slot.push(e as i32);
                        p_wt.push(wts_h[r * slots + s]);
                    }
                }
            }
            let tot = p_row.len() - start;
            t_slot.push(e as i32);
            t_off.push(start as i32);
            t_cnt.push(tot as i32);
        }
        kernels
            .run_prefill_wave(
                &stream,
                &view,
                &mut pf_sc,
                0,
                d_x.ptr(),
                dims,
                d_out_pf.ptr(),
                &p_row,
                &p_slot,
                &p_wt,
                &t_slot,
                &t_off,
                &t_cnt,
            )
            .unwrap();
        let mut out_pf = vec![0.0f32; rows * dims];
        unsafe {
            stream.dtoh_async(out_pf.as_mut_ptr() as *mut u8, d_out_pf.ptr(), rows * dims * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let mut pf_dot = 0.0f64;
        let mut pf_na = 0.0f64;
        let mut pf_nb = 0.0f64;
        for i in 0..rows * dims {
            let a = out_ahead[i] as f64;
            let b = out_pf[i] as f64;
            pf_dot += a * b;
            pf_na += a * a;
            pf_nb += b * b;
        }
        let pf_cos = pf_dot / (pf_na.sqrt() * pf_nb.sqrt());
        assert!(pf_cos > 0.999999, "MUL1 prefill wave cos_sim too low: {pf_cos}");
    }

    #[test]
    fn gpu_exl3_dequant_to_bf16_matches_cpu_reference_mcg_and_mul1() {
        let ctx = CudaContext::new(0).expect("RTX 3090");
        let stream = ctx.stream().unwrap();
        let kernels = Exl3MoeKernels::load(&ctx).expect("load exl3_moe.cubin");

        let k_dim = 256usize;
        let n_dim = 512usize;
        let n_chunk = 256usize;
        let d_tmp = ctx.alloc_device(k_dim * n_chunk * 4).unwrap();
        let d_out = ctx.alloc_device(n_chunk * k_dim * 2).unwrap();

        let suh_h: Vec<u16> = (0..k_dim).map(make_f16_scale).collect();
        let svh_h: Vec<u16> = (0..n_dim).map(|i| make_f16_scale(i + 2)).collect();
        let d_suh = ctx.alloc_device(k_dim * 2).unwrap();
        let d_svh = ctx.alloc_device(n_dim * 2).unwrap();
        unsafe {
            stream.htod_async(d_suh.ptr(), suh_h.as_ptr() as *const u8, k_dim * 2).unwrap();
            stream.htod_async(d_svh.ptr(), svh_h.as_ptr() as *const u8, n_dim * 2).unwrap();
        }
        let x: Vec<f32> = (0..k_dim)
            .map(|i| (((i * 41 + 13) % 200) as f32 - 100.0) * 0.01)
            .collect();

        for (cb_gpu, cb_ref) in [
            (Codebook::Mcg, Exl3Codebook::Mcg),
            (Codebook::Mul1, Exl3Codebook::Mul1),
        ] {
            for k2 in 2..=16 {
                let trellis = gen_trellis(900 + k2 as u64 * 101 + (cb_gpu as u64), k_dim / 16, n_dim / 16, k2);
                let d_tr = ctx.alloc_device(trellis.len()).unwrap();
                unsafe {
                    stream.htod_async(d_tr.ptr(), trellis.as_ptr(), trellis.len()).unwrap();
                }

                let mut w_full_bf16 = vec![0u16; n_dim * k_dim];
                let mut n0 = 0usize;
                while n0 < n_dim {
                    kernels
                        .dequant_to_bf16_chunk(
                            &stream,
                            d_tr.ptr(),
                            d_suh.ptr(),
                            d_svh.ptr(),
                            d_tmp.ptr(),
                            d_out.ptr(),
                            k_dim,
                            n_dim,
                            n0,
                            n_chunk,
                            k2,
                            cb_gpu,
                        )
                        .unwrap();
                    unsafe {
                        stream
                            .dtoh_async(
                                w_full_bf16[n0 * k_dim..(n0 + n_chunk) * k_dim].as_mut_ptr() as *mut u8,
                                d_out.ptr(),
                                n_chunk * k_dim * 2,
                            )
                            .unwrap();
                    }
                    stream.synchronize().unwrap();
                    n0 += n_chunk;
                }

                // Compare y = x @ W_dequant^T against exact CPU FP64 EXL3 matvec reference
                let y_ref = reference_exl3_matvec_cb(&x, &trellis, k2, &suh_h, &svh_h, k_dim, n_dim, cb_ref);
                let mut err_sq = 0.0f64;
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for n in 0..n_dim {
                    let mut acc = 0.0f64;
                    for k in 0..k_dim {
                        let w = f32::from_bits((w_full_bf16[n * k_dim + k] as u32) << 16) as f64;
                        acc += (x[k] as f64) * w;
                    }
                    let rf = y_ref[n] as f64;
                    let d = acc - rf;
                    err_sq += d * d;
                    dot += acc * rf;
                    na += acc * acc;
                    nb += rf * rf;
                }
                let rel_l2 = (err_sq / nb.max(1e-30)).sqrt();
                let cos = dot / (na.sqrt() * nb.sqrt());
                assert!(
                    cos > 0.99995 && rel_l2 < 0.005,
                    "dequant cb={cb_gpu:?} k2={k2}: cos={cos:.8} rel_L2={rel_l2:.6}"
                );
            }
        }
        println!("[RTX 3090 EXL3 dequant_to_bf16] MCG and MUL1 passed at every half-bit width from 1 to 8 bpw");
    }

    #[test]
    fn gpu_exl3_prefill_wave_reap_matches_cpu_l2_and_max_activation() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let stream = ctx.stream().expect("stream");
        let kernels = Exl3MoeKernels::load(&ctx).expect("load EXL3 kernels");
        let (dims, inter, experts, rows) = (256usize, 256usize, 2usize, 3usize);
        let k2 = 6usize;
        let t_elems = (dims / 16) * (inter / 16) * (k2 * 8);

        let mut gt = Vec::new();
        let mut ut = Vec::new();
        let mut dt = Vec::new();
        let mut suh_g = Vec::new();
        let mut svh_g = Vec::new();
        let mut suh_u = Vec::new();
        let mut svh_u = Vec::new();
        let mut suh_d = Vec::new();
        let mut svh_d = Vec::new();
        for e in 0..experts {
            let mk = |seed: usize| -> Vec<u16> {
                (0..t_elems)
                    .map(|i| (((i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)) >> 8) & 0xFFFF) as u16)
                    .collect()
            };
            gt.push(mk(10 + e * 7));
            ut.push(mk(20 + e * 7));
            dt.push(mk(30 + e * 7));
            suh_g.push((0..dims).map(|i| make_f16_scale(i + e)).collect::<Vec<_>>());
            svh_g.push((0..inter).map(|i| make_f16_scale(i + 1 + e)).collect::<Vec<_>>());
            suh_u.push((0..dims).map(|i| make_f16_scale(i + 2 + e)).collect::<Vec<_>>());
            svh_u.push((0..inter).map(|i| make_f16_scale(i + 3 + e)).collect::<Vec<_>>());
            suh_d.push((0..inter).map(|i| make_f16_scale(i + 4 + e)).collect::<Vec<_>>());
            svh_d.push((0..dims).map(|i| make_f16_scale(i + 5 + e)).collect::<Vec<_>>());
        }

        let upload_u16 = |data: &[u16]| -> DeviceBuf {
            let b = ctx.alloc_device(data.len() * 2).unwrap();
            unsafe { stream.htod_async(b.ptr(), data.as_ptr() as *const u8, data.len() * 2).unwrap() };
            b
        };
        let gt_bufs: Vec<_> = gt.iter().map(|v| upload_u16(v)).collect();
        let ut_bufs: Vec<_> = ut.iter().map(|v| upload_u16(v)).collect();
        let dt_bufs: Vec<_> = dt.iter().map(|v| upload_u16(v)).collect();
        let up_ptrs = |bs: &[DeviceBuf]| -> DeviceBuf {
            let ps: Vec<u64> = bs.iter().map(|b| b.ptr()).collect();
            let d = ctx.alloc_device(ps.len() * 8).unwrap();
            unsafe { stream.htod_async(d.ptr(), ps.as_ptr() as *const u8, ps.len() * 8).unwrap() };
            d
        };
        let d_gtp = up_ptrs(&gt_bufs);
        let d_utp = up_ptrs(&ut_bufs);
        let d_dtp = up_ptrs(&dt_bufs);
        let d_k2 = {
            let ks = vec![k2 as i32; experts];
            let d = ctx.alloc_device(ks.len() * 4).unwrap();
            unsafe { stream.htod_async(d.ptr(), ks.as_ptr() as *const u8, ks.len() * 4).unwrap() };
            d
        };
        let flat = |vv: &[Vec<u16>]| -> DeviceBuf {
            let f: Vec<u16> = vv.iter().flat_map(|v| v.iter().copied()).collect();
            upload_u16(&f)
        };
        let d_suhg = flat(&suh_g);
        let d_svhg = flat(&svh_g);
        let d_suhu = flat(&suh_u);
        let d_svhu = flat(&svh_u);
        let d_suhd = flat(&suh_d);
        let d_svhd = flat(&svh_d);

        let view = Exl3ExpertsView {
            gt_ptrs: d_gtp.ptr(),
            ut_ptrs: d_utp.ptr(),
            dt_ptrs: d_dtp.ptr(),
            k2_g: d_k2.ptr(),
            k2_u: d_k2.ptr(),
            k2_d: d_k2.ptr(),
            suh_g: d_suhg.ptr(),
            suh_u: d_suhu.ptr(),
            svh_g: d_svhg.ptr(),
            svh_u: d_svhu.ptr(),
            suh_d: d_suhd.ptr(),
            svh_d: d_svhd.ptr(),
            experts,
            dims,
            inter,
            inters: None,
            swiglu_limit: 0.0,
            up_limit: 0.0,
            act_mode: 1,
            codebook: Codebook::Mul1,
        };

        let mut x_bf16 = vec![0u16; rows * dims];
        let mut x_f32 = vec![0.0f32; rows * dims];
        for i in 0..rows * dims {
            let v = (((i * 37 + 13) % 41) as f32 - 20.0) * 0.04;
            let b = f32_to_bf16(v);
            x_bf16[i] = b;
            x_f32[i] = f32::from_bits((b as u32) << 16);
        }
        let d_x = upload_u16(&x_bf16);
        let d_out_std = ctx.alloc_device(rows * dims * 4).unwrap();
        let d_out_reap = ctx.alloc_device(rows * dims * 4).unwrap();
        stream.memset_d32_async(d_out_std.ptr(), 0, rows * dims).unwrap();
        stream.memset_d32_async(d_out_reap.ptr(), 0, rows * dims).unwrap();

        let pair_row = [0i32, 1, 2, 0, 2];
        let pair_slot = [0i32, 0, 0, 1, 1];
        let pair_wt = [0.6f32, 1.0, 0.25, 0.4, 0.75];
        let tile_slot = [0i32, 1];
        let tile_off = [0i32, 3];
        let tile_cnt = [3i32, 2];

        let mut sc = Exl3PrefillScratch::alloc(&ctx, 16, 4, dims, inter).unwrap();
        kernels
            .run_prefill_wave(
                &stream, &view, &mut sc, 0, d_x.ptr(), dims, d_out_std.ptr(),
                &pair_row, &pair_slot, &pair_wt, &tile_slot, &tile_off, &tile_cnt,
            )
            .unwrap();
        let mut l2s = Vec::new();
        let mut mxs = Vec::new();
        kernels
            .run_prefill_wave_reap(
                &ctx, &stream, &view, &mut sc, 1, d_x.ptr(), dims, d_out_reap.ptr(),
                &pair_row, &pair_slot, &pair_wt, &tile_slot, &tile_off, &tile_cnt,
                &mut l2s, &mut mxs,
            )
            .unwrap();

        let mut out_std = vec![0.0f32; rows * dims];
        let mut out_reap = vec![0.0f32; rows * dims];
        unsafe {
            stream.dtoh_async(out_std.as_mut_ptr() as *mut u8, d_out_std.ptr(), rows * dims * 4).unwrap();
            stream.dtoh_async(out_reap.as_mut_ptr() as *mut u8, d_out_reap.ptr(), rows * dims * 4).unwrap();
        }
        stream.synchronize().unwrap();
        for i in 0..rows * dims {
            assert!((out_std[i] - out_reap[i]).abs() <= 1e-5, "output diff at {i}: {} vs {}", out_std[i], out_reap[i]);
        }

        // Verify exact unweighted L2 norm and max activation against CPU FP64 EXL3 reference.
        let as_bytes = |v: &[u16]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
        };
        for p in 0..pair_row.len() {
            let r = pair_row[p] as usize;
            let e = pair_slot[p] as usize;
            let y = reference_exl3_expert_mlp_cb(
                &x_f32[r * dims..(r + 1) * dims],
                as_bytes(&gt[e]),
                as_bytes(&ut[e]),
                as_bytes(&dt[e]),
                k2,
                k2,
                k2,
                &suh_g[e],
                &suh_u[e],
                &svh_g[e],
                &svh_u[e],
                &suh_d[e],
                &svh_d[e],
                dims,
                inter,
                0.0,
                Exl3Codebook::Mul1,
            );
            let ref_l2 = y.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
            let ref_max = y.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (l2s[p] - ref_l2).abs() <= 1e-2 * ref_l2.max(1e-3) + 1e-4,
                "pair {p} L2 mismatch: gpu={} ref={ref_l2}",
                l2s[p]
            );
            assert!(
                (mxs[p] - ref_max).abs() <= 1e-2 * ref_max.abs().max(1e-3) + 1e-4,
                "pair {p} max mismatch: gpu={} ref={ref_max}",
                mxs[p]
            );
        }
    }

    #[test]
    fn gpu_exl3_run_moe_ext_reap_matches_cpu_l2_and_max_activation() {
        let ctx = CudaContext::new(0).expect("CUDA ctx");
        let stream = ctx.stream().expect("stream");
        let kernels = Exl3MoeKernels::load(&ctx).expect("load Exl3MoeKernels");

        let (rows, slots, dims, inter, experts, k2) = (3usize, 2usize, 256usize, 256usize, 4usize, 6usize);
        let p = rows * slots;
        let sc = Exl3MoeScratch::alloc(&ctx, rows, slots, dims, inter, 8).unwrap();

        let mk_trellis = |k: usize, n: usize, seed: u64| -> Vec<u16> {
            let mut s = seed;
            (0..(k / 16) * (n / 16) * k2 * 8)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (s >> 48) as u16
                })
                .collect()
        };
        let f32_to_f16 = |x: f32| -> u16 {
            let b = x.to_bits();
            let sign = ((b >> 16) & 0x8000) as u16;
            let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
            let mant = (b >> 13) & 0x03ff;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7c00
            } else {
                sign | ((exp as u16) << 10) | (mant as u16)
            }
        };
        let mk_scale = |len: usize, seed: u64, scale: f32| -> Vec<u16> {
            let mut s = seed;
            (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                    f32_to_f16(u * scale)
                })
                .collect()
        };

        let mut gt = Vec::new();
        let mut ut = Vec::new();
        let mut dt = Vec::new();
        let mut suh_g = Vec::new();
        let mut suh_u = Vec::new();
        let mut svh_g = Vec::new();
        let mut svh_u = Vec::new();
        let mut suh_d = Vec::new();
        let mut svh_d = Vec::new();
        for e in 0..experts {
            gt.push(mk_trellis(dims, inter, 101 + e as u64));
            ut.push(mk_trellis(dims, inter, 202 + e as u64));
            dt.push(mk_trellis(inter, dims, 303 + e as u64));
            suh_g.push(mk_scale(dims, 404 + e as u64, 0.25));
            suh_u.push(mk_scale(dims, 505 + e as u64, 0.25));
            svh_g.push(mk_scale(inter, 606 + e as u64, 0.25));
            svh_u.push(mk_scale(inter, 707 + e as u64, 0.25));
            suh_d.push(mk_scale(inter, 808 + e as u64, 0.25));
            svh_d.push(mk_scale(dims, 909 + e as u64, 0.25));
        }
        let upload_u16 = |v: &[u16]| -> DeviceBuf {
            let b = ctx.alloc_device(v.len() * 2).unwrap();
            unsafe { stream.htod_async(b.ptr(), v.as_ptr() as *const u8, v.len() * 2).unwrap(); }
            b
        };
        let upload_cat = |vs: &[Vec<u16>]| -> DeviceBuf {
            let flat: Vec<u16> = vs.iter().flat_map(|v| v.iter().copied()).collect();
            upload_u16(&flat)
        };
        let d_gt: Vec<DeviceBuf> = gt.iter().map(|v| upload_u16(v)).collect();
        let d_ut: Vec<DeviceBuf> = ut.iter().map(|v| upload_u16(v)).collect();
        let d_dt: Vec<DeviceBuf> = dt.iter().map(|v| upload_u16(v)).collect();
        let upload_ptrs = |bs: &[DeviceBuf]| -> DeviceBuf {
            let ptrs: Vec<u64> = bs.iter().map(DeviceBuf::ptr).collect();
            let b = ctx.alloc_device(ptrs.len() * 8).unwrap();
            unsafe { stream.htod_async(b.ptr(), ptrs.as_ptr() as *const u8, ptrs.len() * 8).unwrap(); }
            b
        };
        let d_gt_p = upload_ptrs(&d_gt);
        let d_ut_p = upload_ptrs(&d_ut);
        let d_dt_p = upload_ptrs(&d_dt);
        let k2s = vec![k2 as i32; experts];
        let d_k2 = ctx.alloc_device(experts * 4).unwrap();
        unsafe { stream.htod_async(d_k2.ptr(), k2s.as_ptr() as *const u8, experts * 4).unwrap(); }
        let d_suh_g = upload_cat(&suh_g);
        let d_suh_u = upload_cat(&suh_u);
        let d_svh_g = upload_cat(&svh_g);
        let d_svh_u = upload_cat(&svh_u);
        let d_suh_d = upload_cat(&suh_d);
        let d_svh_d = upload_cat(&svh_d);

        // Make row 0 and row 1 have identical input & expert 0 with gate weights 1.0 vs 0.0 to
        // prove unweighted FP32 REAP stats are invariant to gate weight (even weight == 0.0!).
        let mut x_f32 = vec![0.0f32; rows * dims];
        for c in 0..dims {
            let v0 = ((c * 19 % 97) as f32 - 48.0) * 0.02;
            let v2 = ((c * 31 % 89) as f32 - 44.0) * 0.02;
            x_f32[0 * dims + c] = v0;
            x_f32[1 * dims + c] = v0;
            x_f32[2 * dims + c] = v2;
        }
        let picks: Vec<i32> = vec![0, 1, 0, 2, 3, 1];
        let weights: Vec<f32> = vec![1.0, 0.35, 0.0, 0.65, 0.4, 0.6];

        let d_x = ctx.alloc_device(x_f32.len() * 4).unwrap();
        let d_picks = ctx.alloc_device(p * 4).unwrap();
        let d_wts = ctx.alloc_device(p * 4).unwrap();
        let d_out_std = ctx.alloc_device(rows * dims * 4).unwrap();
        let d_out_reap = ctx.alloc_device(rows * dims * 4).unwrap();
        let d_sq = ctx.alloc_device(p * 4).unwrap();
        let d_ord = ctx.alloc_device(p * 4).unwrap();
        unsafe {
            stream.htod_async(d_x.ptr(), x_f32.as_ptr() as *const u8, x_f32.len() * 4).unwrap();
            stream.htod_async(d_picks.ptr(), picks.as_ptr() as *const u8, p * 4).unwrap();
            stream.htod_async(d_wts.ptr(), weights.as_ptr() as *const u8, p * 4).unwrap();
        }
        stream.memset_d32_async(d_sq.ptr(), 0, p).unwrap();
        stream.memset_d32_async(d_ord.ptr(), 0, p).unwrap();

        let view = Exl3ExpertsView {
            dims,
            inter,
            inters: None,
            experts,
            gt_ptrs: d_gt_p.ptr(),
            ut_ptrs: d_ut_p.ptr(),
            dt_ptrs: d_dt_p.ptr(),
            k2_g: d_k2.ptr(),
            k2_u: d_k2.ptr(),
            k2_d: d_k2.ptr(),
            suh_g: d_suh_g.ptr(),
            svh_g: d_svh_g.ptr(),
            suh_u: d_suh_u.ptr(),
            svh_u: d_svh_u.ptr(),
            suh_d: d_suh_d.ptr(),
            svh_d: d_svh_d.ptr(),
            swiglu_limit: 0.0,
            up_limit: 0.0,
            act_mode: 1,
            codebook: Codebook::Mul1,
        };
        kernels
            .run_moe_ext(&stream, &view, &sc, d_x.ptr(), dims, InputDType::F32, d_picks.ptr(), d_wts.ptr(), d_out_std.ptr(), rows, slots, true, experts, false)
            .unwrap();
        kernels
            .run_moe_ext_reap(&stream, &view, &sc, d_x.ptr(), dims, InputDType::F32, d_picks.ptr(), d_wts.ptr(), d_out_reap.ptr(), d_sq.ptr(), d_ord.ptr(), rows, slots, true, experts, false)
            .unwrap();

        let mut out_std = vec![0.0f32; rows * dims];
        let mut out_reap = vec![0.0f32; rows * dims];
        let mut h_sq = vec![0.0f32; p];
        let mut h_ord = vec![0u32; p];
        unsafe {
            stream.dtoh_async(out_std.as_mut_ptr() as *mut u8, d_out_std.ptr(), rows * dims * 4).unwrap();
            stream.dtoh_async(out_reap.as_mut_ptr() as *mut u8, d_out_reap.ptr(), rows * dims * 4).unwrap();
            stream.dtoh_async(h_sq.as_mut_ptr() as *mut u8, d_sq.ptr(), p * 4).unwrap();
            stream.dtoh_async(h_ord.as_mut_ptr() as *mut u8, d_ord.ptr(), p * 4).unwrap();
        }
        stream.synchronize().unwrap();

        assert_eq!(
            out_std.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_reap.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "run_moe_ext_reap output must be bit-identical to run_moe_ext"
        );
        let l2s: Vec<f32> = h_sq.iter().map(|&v| v.max(0.0).sqrt()).collect();
        let mxs: Vec<f32> = h_ord.iter().map(|&o| Exl3MoeKernels::decode_ordered_f32(o)).collect();
        // Pair 0 (row 0, expert 0, weight=1.0) vs Pair 2 (row 1, expert 0, weight=0.0): exact match!
        assert!((l2s[0] - l2s[2]).abs() <= 1e-5, "zero-gate L2 invariance failed: {:?}", l2s);
        assert_eq!(mxs[0].to_bits(), mxs[2].to_bits(), "zero-gate max invariance failed");

        let as_bytes = |v: &[u16]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
        };
        for pair in 0..p {
            let r = pair / slots;
            let e = picks[pair] as usize;
            let y = reference_exl3_expert_mlp_cb(
                &x_f32[r * dims..(r + 1) * dims],
                as_bytes(&gt[e]),
                as_bytes(&ut[e]),
                as_bytes(&dt[e]),
                k2, k2, k2,
                &suh_g[e], &suh_u[e], &svh_g[e], &svh_u[e], &suh_d[e], &svh_d[e],
                dims, inter, 0.0, Exl3Codebook::Mul1,
            );
            let ref_l2 = y.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
            let ref_max = y.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (l2s[pair] - ref_l2).abs() <= 1e-2 * ref_l2.max(1e-3) + 1e-4,
                "pair {pair} L2 mismatch: gpu={} ref={ref_l2}", l2s[pair]
            );
            assert!(
                (mxs[pair] - ref_max).abs() <= 1e-2 * ref_max.abs().max(1e-3) + 1e-4,
                "pair {pair} max mismatch: gpu={} ref={ref_max}", mxs[pair]
            );
        }
    }
}

/// Device buffers for `Exl3MoeKernels::run_moe_packed`. Items come from
/// `q4_compact_members` with 32-pair items; X buffers are in MMA fragment order.
pub struct Exl3PackedMoe {
    pub uids: CuDevicePtr,
    pub ucount: CuDevicePtr,
    pub members: CuDevicePtr,
    /// Items per gate/up pass; `xg`, `xu` and `z_gu` hold one pass.
    pub batch_items: usize,
    /// `[batch_items * 32, dims]` f16 each, fragment order.
    pub xg: CuDevicePtr,
    pub xu: CuDevicePtr,
    /// `[items * 32, inter]` f16, fragment order, for every item of the run.
    pub xd: CuDevicePtr,
    /// `[2, batch_items * 32, inter]` f32 gate/up outputs at item positions.
    pub z_gu: CuDevicePtr,
    /// Output columns per down GEMM + combine chunk: a multiple of 128 that divides `dims`.
    pub down_cols: usize,
    /// `[P, down_cols]` f32 down outputs of one column chunk. May alias the gate/up buffers
    /// and the input rows, which are dead by then.
    pub z_d: CuDevicePtr,
}

impl Exl3MoeKernels {
    /// Routed MUL1 MoE over 32-pair work items for layer-major prefill. Gate/up passes of
    /// at most `batch_items` items run `rot_in_items -> packed GEMM -> epilogue_items`. Items
    /// are in expert order, so each expert's weights are still read about once per run.
    /// Then, for each chunk of `down_cols` output columns, one down GEMM over all items and
    /// `down_combine_cols`. Per-pair arithmetic matches `run_moe_compact` bit for bit; every
    /// pair must map to a valid expert slot.
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_packed(&self, stream: &Stream, v: &Exl3ExpertsView, b: &Exl3PackedMoe,
            x: CuDevicePtr, mapped_picks: CuDevicePtr, weights: CuDevicePtr, out: CuDevicePtr,
            rows: usize, slots: usize, items: usize) -> Result<()> {
        assert!(v.codebook == Codebook::Mul1 && items > 0 && b.batch_items > 0);
        assert!(b.down_cols > 0 && b.down_cols % 128 == 0 && v.dims % b.down_cols == 0);
        assert!(v.dims % 128 == 0 && v.inter % 128 == 0 && (v.dims / 16) % 4 == 0 && (v.inter / 16) % 4 == 0);
        let p = rows * slots;
        let (mut p_i, mut slots_i, mut exp_i) = (p as i32, slots as i32, v.experts as i32);
        let (mut dims_i, mut inter_i) = (v.dims as i32, v.inter as i32);
        let (mut inters, mut nominal) = (v.inters.unwrap_or(0), 0u64);
        let mut zrows_i = (b.batch_items * 32) as i32;
        let mut pa = mapped_picks;
        macro_rules! args { ($($a:expr),* $(,)?) => { [$((&raw mut $a).cast::<c_void>()),*] }; }
        unsafe {
            let mut first = 0;
            while first < items {
                let count = (items - first).min(b.batch_items);
                let (mut uids, mut ucnt, mut mem, mut z) =
                    (b.uids + (first * 4) as u64, b.ucount, b.members + (first * 32 * 4) as u64, b.z_gu);
                let (mut xa, mut xs, mut su0, mut su1, mut o0, mut o1) =
                    (x, v.dims as i32, v.suh_g, v.suh_u, b.xg, b.xu);
                self.rot_in_items.launch(((count * 2) as u32, (v.dims / 128) as u32, 1), (128, 1, 1), 0, stream,
                    &mut args!(xa, xs, uids, mem, su0, su1, o0, o1, dims_i, exp_i))?;

                let (mut x0, mut x1, mut t0, mut t1, mut k0, mut k1) = (b.xg, b.xu, v.gt_ptrs, v.ut_ptrs, v.k2_g, v.k2_u);
                let (mut zpack, mut col0, mut zn) = (1i32, 0i32, inter_i);
                self.compact_packed_mul1.launch(((v.inter / 64) as u32, count as u32, 2), (128, 1, 1), 0, stream,
                    &mut args!(x0, x1, t0, t1, k0, k1, uids, ucnt, mem, z, dims_i, inter_i, zrows_i, slots_i, zpack, col0, zn,
                        inters, nominal))?;

                let (mut svg, mut svu, mut sud) = (v.svh_g, v.svh_u, v.suh_d);
                let mut xd = b.xd + (first * 32 * v.inter * 2) as u64;
                let (mut lim, mut up_lim, mut am) = (v.swiglu_limit, v.up_limit, v.act_mode);
                self.gateup_epilogue_items.launch(((count * 2) as u32, (v.inter / 128) as u32, 1), (128, 1, 1), 0, stream,
                    &mut args!(z, uids, mem, svg, svu, sud, xd, zrows_i, inter_i, exp_i, lim, up_lim, am, inters))?;
                first += count;
            }

            let (mut x0, mut x1, mut t0, mut t1, mut k0, mut k1) = (b.xd, b.xd, v.dt_ptrs, v.dt_ptrs, v.k2_d, v.k2_d);
            // Down GEMM and combine per column chunk, so `z_d` holds `down_cols` columns.
            let (mut uids, mut ucnt, mut mem, mut zd, mut zpack) = (b.uids, b.ucount, b.members, b.z_d, 0i32);
            let (mut svd, mut wa, mut oa, mut zn) = (v.svh_d, weights, out, b.down_cols as i32);
            for c0 in (0..v.dims).step_by(b.down_cols) {
                let mut col0 = c0 as i32;
                self.compact_packed_mul1.launch(((b.down_cols / 64) as u32, items as u32, 1), (128, 1, 1), 0, stream,
                    &mut args!(x0, x1, t0, t1, k0, k1, uids, ucnt, mem, zd, inter_i, dims_i, p_i, slots_i, zpack, col0, zn,
                        nominal, inters))?;
                self.down_combine_cols.launch((rows as u32, (b.down_cols / 128) as u32, 1), ((slots * 32) as u32, 1, 1), 0,
                    stream, &mut args!(zd, pa, svd, wa, oa, zn, col0, dims_i, exp_i, slots_i))?;
            }
        }
        Ok(())
    }
}
