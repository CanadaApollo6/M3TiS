use crate::tiered_kv::TieredKvF16View;
use crate::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, Result, Stream};
use std::sync::Arc;

/// Epilogue for half-weight, fp32-accumulated projections.
#[repr(i32)]
#[derive(Clone, Copy)]
pub enum Projection {
    Plain,
    HcDown,
    HcInject,
    /// PLE key/value projections take fp16 inputs and round their fp32 sum to fp16.
    Ple,
}

/// One-row decode selects use a radix select in one block (512 threads at capacity 1024
/// and 2048, 1,024 at 4096 and 8192), which emits the same IDs as the sorting selects
/// (`M3TIS_QWEN4_INDEX_RADIX=0`: the sorts).
pub fn one_row_radix() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_INDEX_RADIX").map_or(true, |v| v != "0"))
}

/// Two- to eight-row selects (MTP and DFlash2 verify) run the same radix select, one block per row
/// (`M3TIS_QWEN4_INDEX_RADIX_ROWS=0`: the sorts).
pub fn multi_row_radix() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_INDEX_RADIX_ROWS").map_or(true, |v| v != "0"))
}

pub struct Qwen4ExpOps {
    _module: CudaModule,
    d: usize,
    r: usize,
    e: usize,
    top_k: usize,
    nh_v: usize,
    expand: CudaFunction,
    publish_routes: CudaFunction,
    wait_routes: CudaFunction,
    wait_flag: CudaFunction,
    /// Verify graph route rows (q4_publish_rows, q4_wait_rows, and split-wave variants).
    publish_rows: CudaFunction,
    wait_rows: CudaFunction,
    publish_rows_split: CudaFunction,
    wait_rows_split: CudaFunction,
    compact_counts: CudaFunction,
    compact_members: CudaFunction,
    norm: CudaFunction,
    linear: CudaFunction,
    linear_k: CudaFunction,
    linear_k_rows: CudaFunction,
    linear_tile2: CudaFunction,
    linear_tile8: CudaFunction,
    linear_tile8_half: CudaFunction,
    project_rows8: CudaFunction,
    project_ple_rows4: CudaFunction,
    pack_hc: CudaFunction,
    small_projection: CudaFunction,
    hc_vec: CudaFunction,
    hc_tile: CudaFunction,
    up_mix: CudaFunction,
    up_mix_rows: CudaFunction,
    /// FP32 inputs as a hi/lo pair, then FP16 inputs (`q4_hc_down_tc_h`).
    hc_down_tc: [CudaFunction; 2],
    hc_down_reduce: CudaFunction,
    hc_inject_rows: CudaFunction,
    hc_up_tc: [CudaFunction; 2],
    sparse_prefill_tc: CudaFunction,
    expand_prefill_kv: CudaFunction,
    sparse_prefill_tc_tiered: [CudaFunction; 3],
    mix: CudaFunction,
    apply: CudaFunction,
    ple_gate: CudaFunction,
    ple_conv: CudaFunction,
    ngram: CudaFunction,
    index_stage: CudaFunction,
    index_pool: CudaFunction,
    index_freqs: CudaFunction,
    gdn_conv_step: CudaFunction,
    mtp_combine: CudaFunction,
    index_stage_tab: CudaFunction,
    index_pool_tab: CudaFunction,
    index_stage_batched: CudaFunction,
    index_pool_batched: CudaFunction,
    index_pool_rows_tab: CudaFunction,
    index_scores: CudaFunction,
    index_select: CudaFunction,
    compact_index: [CudaFunction; 3],
    one_row_index: [CudaFunction; 4],
    hc8_quantize: CudaFunction,
    hc8_dequant: CudaFunction,
    hc8_norm_down: CudaFunction,
    hc8_norm_down_apply: CudaFunction,
    hc8_norm_down_apply_sr: CudaFunction,
    hc8_norm_up_mix: CudaFunction,
    hc8_norm_up_mix_apply: CudaFunction,
    gdn_prep: CudaFunction,
    gdn_prefill: CudaFunction,
    project_exact_f16: CudaFunction,
    project_exact_packed: CudaFunction,
    /// FP32 then FP16 normalized streams.
    hc_norm_inject: [CudaFunction; 2],
    router_tc: CudaFunction,
    hc8_norm_up_mix_apply_sr: CudaFunction,
    /// Multi-row (grid y = rows) entry points of the six kernels above, in the order down, down apply, down apply_sr, up_mix, up_mix apply, up_mix apply_sr.
    hc8_rows: [CudaFunction; 6],
    tap_copy_bf16: CudaFunction,
}

/// One layer's expanded Q4 history. Start fresh when reusing storage for another layer.
pub struct Q4PrefillKv<'a> {
    storage: &'a crate::DeviceBuf,
    cold_end: usize,
}

impl<'a> Q4PrefillKv<'a> {
    // K and V each have two heads of 256 FP16 values per token.
    pub const TOKEN_BYTES: usize = 2 * 2 * 256 * 2;

    pub fn new(storage: &'a crate::DeviceBuf) -> Self {
        Self { storage, cold_end: 0 }
    }
}

impl Qwen4ExpOps {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        Self::load_for_dim(ctx, 2560)
    }

    /// Load Qwen4 CUDA ops specialized for `dim = 2560` (`qwen4_exp` 125B) or `dim = 2048` (`qwen4_moe` 35B-A3B).
    pub fn load_for_dim(ctx: &Arc<CudaContext>, dim: usize) -> Result<Self> {
        let default_top_k = match dim {
            2560 => 10,
            2048 => 8,
            _ => {
                return Err(crate::CudaError {
                    op: "Qwen4ExpOps::load_for_dim",
                    code: -1,
                    msg: format!("unsupported Qwen4 hidden dim: {dim}"),
                });
            }
        };
        Self::load_for_dim_with_top_k(ctx, dim, default_top_k)
    }

    /// Load Qwen4 CUDA ops specialized for `dim` and an active MoE `top_k` (`1..=16`).
    pub fn load_for_dim_with_top_k(ctx: &Arc<CudaContext>, dim: usize, top_k: usize) -> Result<Self> {
        if !(1..=16).contains(&top_k) {
            return Err(crate::CudaError {
                op: "Qwen4ExpOps::load_for_dim_with_top_k",
                code: -1,
                msg: format!("unsupported Qwen4 top_k: {top_k} (expected 1..=16)"),
            });
        }
        let (d, r, e, nh_v, d_suf, r_suf, _e_suf, k_suf, h_suf, v_suf, ng_suf, rtr_tc) = match dim {
            2560 => (2560, 320, 512, 48, "", "", "", "", "", "", "", "q4_router_tc"),
            2048 => (2048, 256, 256, 32, "_d2048", "_r256", "_e256", "_k2048", "_h16", "_v32", "_128", "q4_router_tc_k2048_n256"),
            _ => return Err(crate::CudaError {
                op: "Qwen4ExpOps::load_for_dim_with_top_k",
                code: -1,
                msg: format!("unsupported Qwen4 hidden dim: {dim}"),
            }),
        };
        let m = ctx.load_module(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/qwen4_exp_ops.cubin"
        )))?;
        let f = |name: String| m.function(&name);
        Ok(Self {
            d,
            r,
            e,
            top_k,
            nh_v,
            expand: m.function("q4_expand")?,
            publish_routes: m.function("q4_publish_routes_topk")?,
            wait_routes: m.function("q4_wait_routes_topk")?,
            wait_flag: m.function("q4_wait_flag")?,
            publish_rows: m.function("q4_publish_rows")?,
            wait_rows: m.function("q4_wait_rows")?,
            publish_rows_split: m.function("q4_publish_rows_split")?,
            wait_rows_split: m.function("q4_wait_rows_split")?,
            compact_counts: m.function("q4_compact_counts")?,
            compact_members: m.function("q4_compact_members")?,
            norm: m.function("q4_norm")?,
            linear: m.function("q4_linear")?,
            linear_k: f(format!("q4_linear_k{d}"))?,
            linear_k_rows: f(format!("q4_linear_k{d}_rows"))?,
            linear_tile2: m.function("q4_linear_tile2")?,
            linear_tile8: m.function("q4_linear_tile8")?,
            linear_tile8_half: m.function("q4_linear_tile8_half")?,
            project_rows8: f(format!("q4_project_rows8{k_suf}"))?,
            project_ple_rows4: f(format!("q4_project_ple_rows4{k_suf}"))?,
            pack_hc: m.function("q4_pack_hc")?,
            small_projection: f(format!("q4_small_projections{k_suf}"))?,
            hc_vec: f(format!("q4_hc_vec{d_suf}"))?,
            hc_tile: f(format!("q4_hc_tile{d_suf}"))?,
            up_mix: f(format!("q4_up_mix{r_suf}"))?,
            up_mix_rows: f(format!("q4_hc_up_rows{r_suf}"))?,
            hc_down_tc: [f(format!("q4_hc_down_tc{d_suf}"))?, f(format!("q4_hc_down_tc_h{d_suf}"))?],
            hc_down_reduce: m.function("q4_hc_down_reduce")?,
            hc_inject_rows: f(format!("q4_hc_inject_rows{d_suf}"))?,
            hc_up_tc: [f(format!("q4_hc_up_tc{r_suf}"))?, f(format!("q4_hc_up_tc_h{r_suf}"))?],
            sparse_prefill_tc: f(format!("q4_sparse_prefill_tc{h_suf}"))?,
            expand_prefill_kv: m.function("q4_expand_prefill_kv")?,
            sparse_prefill_tc_tiered: [
                f(format!("q4_sparse_prefill_tc_tiered_q4{h_suf}"))?,
                f(format!("q4_sparse_prefill_tc_tiered_int8{h_suf}"))?,
                f(format!("q4_sparse_prefill_tc_tiered_kvarn2{h_suf}"))?,
            ],
            mix: m.function("q4_mix")?,
            apply: m.function("q4_apply")?,
            ple_gate: m.function("q4_ple_gate")?,
            ple_conv: m.function("q4_ple_conv")?,
            ngram: f(format!("q4_ngram{ng_suf}"))?,
            index_stage: m.function("q4_index_stage")?,
            index_pool: m.function("q4_index_pool")?,
            index_freqs: m.function("q4_index_freqs")?,
            gdn_conv_step: f(format!("q4_gdn_conv_step{v_suf}"))?,
            mtp_combine: m.function("q4_mtp_combine")?,
            index_stage_tab: m.function("q4_index_stage_tab")?,
            index_pool_tab: m.function("q4_index_pool_tab")?,
            index_stage_batched: m.function("q4_index_stage_batched")?,
            index_pool_batched: m.function("q4_index_pool_batched")?,
            index_pool_rows_tab: m.function("q4_index_pool_rows_tab")?,
            index_scores: m.function("q4_index_scores")?,
            index_select: m.function("q4_index_select")?,
            compact_index: [m.function("q4_index_1024")?, m.function("q4_index_2048")?,
                            m.function("q4_index_4096")?],
            one_row_index: [m.function("q4_index1_1024")?, m.function("q4_index1_2048")?,
                            m.function("q4_index1_4096")?, m.function("q4_index1_8192")?],
            hc8_quantize: m.function("q4_hc8_quantize")?,
            hc8_dequant: m.function("q4_hc8_dequant")?,
            hc8_norm_down: f(format!("q4_hc8_norm_down{d_suf}"))?,
            hc8_norm_down_apply: f(format!("q4_hc8_norm_down_apply{d_suf}"))?,
            hc8_norm_down_apply_sr: f(format!("q4_hc8_norm_down_apply_sr{d_suf}"))?,
            hc8_norm_up_mix: f(format!("q4_hc8_norm_up_mix{d_suf}"))?,
            hc8_norm_up_mix_apply: f(format!("q4_hc8_norm_up_mix_apply{d_suf}"))?,
            gdn_prep: m.function("q4_gdn_prep")?,
            gdn_prefill: m.function("q4_gdn_prefill")?,
            project_exact_f16: f(format!("q4_project_exact_f16{k_suf}"))?,
            project_exact_packed: f(format!("q4_project_exact_packed{k_suf}"))?,
            hc_norm_inject: [f(format!("q4_hc_norm_inject{d_suf}"))?, f(format!("q4_hc_norm_inject_h{d_suf}"))?],
            router_tc: m.function(rtr_tc)?,
            hc8_norm_up_mix_apply_sr: f(format!("q4_hc8_norm_up_mix_apply_sr{d_suf}"))?,
            hc8_rows: [
                f(format!("q4_hc8_norm_down_rows{d_suf}"))?,
                f(format!("q4_hc8_norm_down_apply_rows{d_suf}"))?,
                f(format!("q4_hc8_norm_down_apply_sr_rows{d_suf}"))?,
                f(format!("q4_hc8_norm_up_mix_rows{d_suf}"))?,
                f(format!("q4_hc8_norm_up_mix_apply_rows{d_suf}"))?,
                f(format!("q4_hc8_norm_up_mix_apply_sr_rows{d_suf}"))?,
            ],
            tap_copy_bf16: m.function("q4_tap_copy_bf16")?,
            _module: m,
        })
    }
    /// Build work items from the already resident routes so metadata uploads cannot queue
    /// behind the following layer's expert transfers. Each item holds up to `tile` (16 or 32)
    /// (row, slot) pairs of one expert in `members[item * tile + m]`, padded with -1. A
    /// nonzero `pos` receives each pair's position `item * tile + m`.
    #[allow(clippy::too_many_arguments)]
    pub fn compact_groups(&self, stream: &Stream, mut picks: CuDevicePtr, mut map: CuDevicePtr,
        mut mapped: CuDevicePtr, mut offsets: CuDevicePtr, mut count: CuDevicePtr,
        mut uids: CuDevicePtr, mut members: CuDevicePtr, pairs: usize, tile: usize,
        mut pos: CuDevicePtr) -> Result<()> {
        assert!(tile == 16 || tile == 32);
        let mut pairs = pairs as i32;
        let mut tile = tile as i32;
        let mut num_experts = self.e as i32;
        let mut top_k = self.top_k as i32;
        let mut histogram = [(&raw mut picks).cast(), (&raw mut map).cast(), (&raw mut mapped).cast(),
            (&raw mut offsets).cast(), (&raw mut count).cast(), (&raw mut pairs).cast(), (&raw mut tile).cast(),
            (&raw mut num_experts).cast()];
        let mut fill = [(&raw mut picks).cast(), (&raw mut map).cast(), (&raw mut offsets).cast(),
            (&raw mut uids).cast(), (&raw mut members).cast(), (&raw mut pairs).cast(), (&raw mut tile).cast(),
            (&raw mut pos).cast(), (&raw mut top_k).cast()];
        unsafe {
            self.compact_counts.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut histogram)?;
            self.compact_members.launch((self.e as u32, 1, 1), (256, 1, 1), 0, stream, &mut fill)
        }
    }

    pub fn publish_routes(&self, stream: &Stream, mut ids: CuDevicePtr, mut map: CuDevicePtr,
                          mut row: CuDevicePtr, mut miss: CuDevicePtr, groups: Option<[CuDevicePtr; 4]>) -> Result<()> {
        let [mut mapped, mut uids, mut count, mut members] = groups.unwrap_or([0; 4]);
        let mut num_experts = self.e as i32;
        let mut top_k = self.top_k as i32;
        let mut args = [(&raw mut ids).cast(), (&raw mut map).cast(), (&raw mut row).cast(), (&raw mut miss).cast(),
            (&raw mut mapped).cast(), (&raw mut uids).cast(), (&raw mut count).cast(), (&raw mut members).cast(),
            (&raw mut num_experts).cast(), (&raw mut top_k).cast()];
        unsafe { self.publish_routes.launch((1,1,1), (32,1,1), 0, stream, &mut args) }
    }
    /// Resolve the singleton graph's slot IDs after the host has serviced any misses.
    /// A wait longer than `timeout_ns` sets the mapped `fault` word, and later waits that
    /// see it stop waiting; the host must read `fault` after the replay.
    #[allow(clippy::too_many_arguments)]
    pub fn wait_routes(&self, stream: &Stream, mut row: CuDevicePtr, mut miss: CuDevicePtr,
                       mut picks: CuDevicePtr, mut map: CuDevicePtr, slots: usize, mut mapped: CuDevicePtr,
                       mut uids: CuDevicePtr, mut count: CuDevicePtr, mut members: CuDevicePtr,
                       miss_only: bool, mut fault: CuDevicePtr, mut timeout_ns: u64) -> Result<()> {
        let mut size = slots as i32;
        let mut filter = i32::from(miss_only);
        let mut num_experts = self.e as i32;
        let mut top_k = self.top_k as i32;
        let mut args = [(&raw mut row).cast(), (&raw mut miss).cast(), (&raw mut picks).cast(),
            (&raw mut map).cast(), (&raw mut size).cast(), (&raw mut mapped).cast(), (&raw mut uids).cast(),
            (&raw mut count).cast(), (&raw mut members).cast(), (&raw mut filter).cast(),
            (&raw mut fault).cast(), (&raw mut timeout_ns).cast(),
            (&raw mut num_experts).cast(), (&raw mut top_k).cast()];
        unsafe { self.wait_routes.launch((1, 1, 1), (32, 1, 1), 0, stream, &mut args) }
    }

    /// Verify graph: copy `count` routed expert IDs (up to 128) to the layer's
    /// mapped `row` and release its status word (1, or 2 when `map` has no slot for one);
    /// `missing` keeps whether any expert was missing for `wait_rows`.
    pub fn publish_rows(&self, stream: &Stream, mut picks: CuDevicePtr, mut map: CuDevicePtr,
                        mut row: CuDevicePtr, mut missing: CuDevicePtr, count: usize) -> Result<()> {
        assert!(count <= 128);
        let mut count = count as i32;
        let mut num_experts = self.e as i32;
        let mut args = [(&raw mut picks).cast(), (&raw mut map).cast(), (&raw mut row).cast(),
            (&raw mut missing).cast(), (&raw mut count).cast(), (&raw mut num_experts).cast()];
        unsafe { self.publish_rows.launch((1, 1, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    /// Verify graph: when `publish_rows` found a missing expert, spin until the mapped `grant`
    /// word is nonzero, bounded by `timeout_ns` like `wait_routes`.
    pub fn wait_rows(&self, stream: &Stream, mut grant: CuDevicePtr, mut missing: CuDevicePtr,
                     mut fault: CuDevicePtr, mut timeout_ns: u64) -> Result<()> {
        let mut args = [(&raw mut grant).cast(), (&raw mut missing).cast(), (&raw mut fault).cast(),
            (&raw mut timeout_ns).cast()];
        unsafe { self.wait_rows.launch((1, 1, 1), (1, 1, 1), 0, stream, &mut args) }
    }

    /// Split-wave verify publish: writes mapped hit slots (`-1` on miss) and miss flags alongside
    /// the mapped host route row so resident experts run in parallel with RAM->VRAM demand transfers.
    #[allow(clippy::too_many_arguments)]
    pub fn publish_rows_split(
        &self, stream: &Stream, mut picks: CuDevicePtr, mut map: CuDevicePtr,
        mut row: CuDevicePtr, mut missing: CuDevicePtr, mut hit_slots: CuDevicePtr,
        mut miss_flags: CuDevicePtr, vram_slots: usize, count: usize,
    ) -> Result<()> {
        assert!(count <= 128);
        let (mut slots_i, mut count_i, mut num_experts) = (vram_slots as i32, count as i32, self.e as i32);
        let mut args = [
            (&raw mut picks).cast(), (&raw mut map).cast(), (&raw mut row).cast(),
            (&raw mut missing).cast(), (&raw mut hit_slots).cast(), (&raw mut miss_flags).cast(),
            (&raw mut slots_i).cast(), (&raw mut count_i).cast(), (&raw mut num_experts).cast(),
        ];
        unsafe { self.publish_rows_split.launch((1, 1, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    /// Split-wave verify wait: waits on `grant` when `*missing != 0`, then maps only the picks
    /// flagged by `publish_rows_split` into `miss_slots` (leaving hits as `-1`).
    #[allow(clippy::too_many_arguments)]
    pub fn wait_rows_split(
        &self, stream: &Stream, mut grant: CuDevicePtr, mut missing: CuDevicePtr,
        mut picks: CuDevicePtr, mut map: CuDevicePtr, mut miss_flags: CuDevicePtr,
        mut miss_slots: CuDevicePtr, vram_slots: usize, count: usize,
        mut fault: CuDevicePtr, mut timeout_ns: u64,
    ) -> Result<()> {
        assert!(count <= 128);
        let (mut slots_i, mut count_i, mut num_experts) = (vram_slots as i32, count as i32, self.e as i32);
        let mut args = [
            (&raw mut grant).cast(), (&raw mut missing).cast(), (&raw mut picks).cast(),
            (&raw mut map).cast(), (&raw mut miss_flags).cast(), (&raw mut miss_slots).cast(),
            (&raw mut slots_i).cast(), (&raw mut count_i).cast(), (&raw mut num_experts).cast(),
            (&raw mut fault).cast(), (&raw mut timeout_ns).cast(),
        ];
        unsafe { self.wait_rows_split.launch((1, 1, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    /// Router logits (`d x e`, FP16 weights) of 1 to 8 verify rows, each bit-identical to
    /// the singleton router; the weights are read once for all rows.
    pub fn router_rows(&self, stream: &Stream, mut x: CuDevicePtr, mut w: CuDevicePtr, mut y: CuDevicePtr,
                       rows: usize) -> Result<()> {
        assert!((1..=8).contains(&rows));
        let mut outputs = self.e as i32;
        let mut rows = rows as i32;
        let mut args = [(&raw mut x).cast(), (&raw mut w).cast(), (&raw mut y).cast(),
            (&raw mut outputs).cast(), (&raw mut rows).cast()];
        unsafe { self.linear_k_rows.launch(((self.e / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    /// Spin until the mapped `flag` word is nonzero, bounded by `timeout_ns` like `wait_routes`.
    pub fn wait_flag(&self, stream: &Stream, mut flag: CuDevicePtr, mut fault: CuDevicePtr, mut timeout_ns: u64) -> Result<()> {
        let mut args = [(&raw mut flag).cast(), (&raw mut fault).cast(), (&raw mut timeout_ns).cast()];
        unsafe { self.wait_flag.launch((1, 1, 1), (1, 1, 1), 0, stream, &mut args) }
    }

    /// Split fp16 [rows, 5, 128], append the raw keys, then pool newly complete blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn index_update(
        &self,
        stream: &Stream,
        qk: CuDevicePtr,
        qw: CuDevicePtr,
        kw: CuDevicePtr,
        queries: CuDevicePtr,
        raw: CuDevicePtr,
        pooled: CuDevicePtr,
        position: usize,
        rows: usize,
    ) -> Result<()> {
        self.index_update_ctrl(stream, qk, qw, kw, queries, raw, pooled, position, rows, 0, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn index_update_ctrl(
        &self,
        stream: &Stream,
        mut qk: CuDevicePtr,
        mut qw: CuDevicePtr,
        mut kw: CuDevicePtr,
        mut queries: CuDevicePtr,
        mut raw: CuDevicePtr,
        mut pooled: CuDevicePtr,
        position: usize,
        rows: usize,
        mut control: CuDevicePtr,
        mut freqs: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut pos = position as i32;
        let mut args = [
            (&raw mut qk).cast(),
            (&raw mut qw).cast(),
            (&raw mut queries).cast(),
            (&raw mut raw).cast(),
            (&raw mut pos).cast(),
            (&raw mut control).cast(),
            (&raw mut freqs).cast(),
        ];
        let (stage, n) = if freqs != 0 { (&self.index_stage_tab, 7) } else { (&self.index_stage, 6) };
        unsafe {
            stage.launch((rows as u32, 5, 1), (32, 1, 1), 0, stream, &mut args[..n])?;
        }
        if control != 0 && rows > 1 {
            // Verify graph rows: the kernel finds the blocks they complete from the device position.
            assert!(freqs != 0, "multi-row device-position index pooling needs the frequency table");
            let mut rows = rows as i32;
            let mut args = [(&raw mut raw).cast(), (&raw mut kw).cast(), (&raw mut pooled).cast(),
                (&raw mut rows).cast(), (&raw mut control).cast(), (&raw mut freqs).cast()];
            let grid = (rows as u32 + 3) / 4;
            return unsafe { self.index_pool_rows_tab.launch((grid, 1, 1), (32, 1, 1), 0, stream, &mut args) };
        }
        let mut first = (position / 4) as i32;
        let count = (position + rows) / 4 - position / 4;
        if count > 0 || control != 0 {
            let mut args = [
                (&raw mut raw).cast(),
                (&raw mut kw).cast(),
                (&raw mut pooled).cast(),
                (&raw mut first).cast(),
                (&raw mut control).cast(),
                (&raw mut freqs).cast(),
            ];
            let (pool, n) = if freqs != 0 { (&self.index_pool_tab, 6) } else { (&self.index_pool, 5) };
            unsafe {
                pool.launch((count.max(1) as u32, 1, 1), (32, 1, 1), 0, stream, &mut args[..n])?;
            }
        }
        Ok(())
    }

    /// Batched QSA indexer stage + pool across `batch` independent lockstep branches.
    #[allow(clippy::too_many_arguments)]
    pub fn index_update_batched(
        &self,
        stream: &Stream,
        mut qk: CuDevicePtr,
        mut qw: CuDevicePtr,
        mut kw: CuDevicePtr,
        mut queries: CuDevicePtr,
        mut branch_raw: CuDevicePtr,
        mut branch_pooled: CuDevicePtr,
        mut slot_map: CuDevicePtr,
        mut row_pos: CuDevicePtr,
        batch: usize,
        raw_base_pos: usize,
        raw_cap: usize,
        pooled_cap: usize,
        mut freqs: CuDevicePtr,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let mut base_i = raw_base_pos as i32;
        let mut rcap_i = raw_cap as i32;
        let mut pcap_i = pooled_cap as i32;
        let mut stage_args = [
            (&raw mut qk).cast(),
            (&raw mut qw).cast(),
            (&raw mut queries).cast(),
            (&raw mut branch_raw).cast(),
            (&raw mut slot_map).cast(),
            (&raw mut row_pos).cast(),
            (&raw mut base_i).cast(),
            (&raw mut rcap_i).cast(),
            (&raw mut freqs).cast(),
        ];
        unsafe {
            self.index_stage_batched.launch(
                (batch as u32, 5, 1),
                (32, 1, 1),
                0,
                stream,
                &mut stage_args,
            )?;
        }
        let mut pool_args = [
            (&raw mut branch_raw).cast(),
            (&raw mut kw).cast(),
            (&raw mut branch_pooled).cast(),
            (&raw mut slot_map).cast(),
            (&raw mut row_pos).cast(),
            (&raw mut base_i).cast(),
            (&raw mut rcap_i).cast(),
            (&raw mut pcap_i).cast(),
            (&raw mut freqs).cast(),
        ];
        unsafe {
            self.index_pool_batched.launch(
                (batch as u32, 1, 1),
                (32, 1, 1),
                0,
                stream,
                &mut pool_args,
            )
        }
    }

    /// Score visible complete blocks for each row and emit the winning IDs in ascending order.
    #[allow(clippy::too_many_arguments)]
    pub fn index_select(
        &self,
        stream: &Stream,
        queries: CuDevicePtr,
        pooled: CuDevicePtr,
        scores: CuDevicePtr,
        ids: CuDevicePtr,
        position: usize,
        rows: usize,
    ) -> Result<()> {
        self.index_select_ctrl(stream, queries, pooled, scores, ids, position, rows, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn index_select_ctrl(
        &self,
        stream: &Stream,
        queries: CuDevicePtr,
        pooled: CuDevicePtr,
        scores: CuDevicePtr,
        ids: CuDevicePtr,
        position: usize,
        rows: usize,
        control: CuDevicePtr,
    ) -> Result<()> {
        let radix = if rows == 1 { one_row_radix() } else { rows <= 8 && multi_row_radix() };
        self.index_select_with(stream, queries, pooled, scores, ids, position, rows, control, radix)
    }

    /// `radix` picks between the radix and the sorting selects, which emit the same IDs.
    #[allow(clippy::too_many_arguments)]
    fn index_select_with(
        &self,
        stream: &Stream,
        mut queries: CuDevicePtr,
        mut pooled: CuDevicePtr,
        mut scores: CuDevicePtr,
        mut ids: CuDevicePtr,
        position: usize,
        rows: usize,
        mut control: CuDevicePtr,
        radix: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let blocks = (position + rows) / 4;
        let mut stride = blocks as i32;
        let mut pos = position as i32;
        let mut args = [
            (&raw mut queries).cast(),
            (&raw mut pooled).cast(),
            (&raw mut scores).cast(),
            (&raw mut pos).cast(),
            (&raw mut stride).cast(),
            (&raw mut control).cast(),
        ];
        if blocks > 0 {
            unsafe {
                self.index_scores.launch(
                    (blocks.div_ceil(8) as u32, rows as u32, 1),
                    (32, 8, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }
        let mut args = [
            (&raw mut scores).cast(),
            (&raw mut ids).cast(),
            (&raw mut pos).cast(),
            (&raw mut stride).cast(),
            (&raw mut control).cast(),
        ];
        let (kernel, threads) = match blocks {
            513..=1024 if radix => (&self.one_row_index[0], 512),
            1025..=2048 if radix => (&self.one_row_index[1], 512),
            2049..=4096 if radix => (&self.one_row_index[2], 1024),
            4097..=8192 if radix => (&self.one_row_index[3], 1024),
            513..=1024 => (&self.compact_index[0], 256),
            1025..=2048 => (&self.compact_index[1], 256),
            2049..=4096 => (&self.compact_index[2], 256),
            _ => (&self.index_select, 128),
        };
        unsafe { kernel.launch((rows as u32, 1, 1), (threads, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn expand(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut streams: CuDevicePtr,
        dim: usize,
        count: usize,
    ) -> Result<()> {
        let grid = (count.div_ceil(256) as u32, 1, 1);
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let mut dim = dim as i32;
        let mut count = count as i32;
        let mut args = [
            std::ptr::addr_of_mut!(x).cast(),
            std::ptr::addr_of_mut!(streams).cast(),
            std::ptr::addr_of_mut!(dim).cast(),
            std::ptr::addr_of_mut!(count).cast(),
        ];
        unsafe { self.expand.launch(grid, (256, 1, 1), 0, stream, &mut args) }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn norm(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut y: CuDevicePtr,
        dim: usize,
        groups: usize,
    ) -> Result<()> {
        let grid = (groups as u32, 1, 1);
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let mut dim = dim as i32;
        let mut args = [
            std::ptr::addr_of_mut!(x).cast(),
            std::ptr::addr_of_mut!(w).cast(),
            std::ptr::addr_of_mut!(y).cast(),
            std::ptr::addr_of_mut!(dim).cast(),
        ];
        unsafe { self.norm.launch(grid, (256, 1, 1), 0, stream, &mut args) }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        stream: &Stream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut y: CuDevicePtr,
        inputs: usize,
        outputs: usize,
        rows: usize,
        mode: Projection,
    ) -> Result<()> {
        if outputs == 0 || rows == 0 {
            return Ok(());
        }
        let tiled = rows.is_multiple_of(4) && outputs >= 256;
        let scatter = inputs == self.d && rows.is_multiple_of(8) && outputs.is_multiple_of(32);
        let ple = matches!(mode, Projection::Ple) && (outputs == self.d || outputs == 4 * self.d);
        let router = matches!(mode, Projection::Plain) && outputs == self.e;
        let (kernel, columns, groups, threads) = if scatter && rows >= 128 && (ple || router) {
            (&self.project_rows8, 16, rows / 8, 128)
        } else if scatter && rows >= 16 && ple {
            (&self.project_ple_rows4, 32, rows / 4, 128)
        } else if tiled && matches!(mode, Projection::Ple) && outputs.is_multiple_of(8) {
            (&self.linear_tile8_half, 32, rows / 4, 128)
        } else if tiled && outputs == self.r {
            (&self.linear_tile2, 8, rows / 4, 128)
        } else if tiled && outputs.is_multiple_of(8) {
            (&self.linear_tile8, 32, rows / 4, 128)
        } else if rows == 1 && inputs == self.d && router {
            (&self.linear_k, 4, 1, 128)
        } else {
            (&self.linear, 8, rows, 256)
        };
        let grid = (outputs.div_ceil(columns) as u32, groups as u32, 1);
        let mut inputs = inputs as i32;
        let mut outputs = outputs as i32;
        let mut mode = mode as i32;
        let mut args = [
            std::ptr::addr_of_mut!(x).cast(),
            std::ptr::addr_of_mut!(w).cast(),
            std::ptr::addr_of_mut!(y).cast(),
            std::ptr::addr_of_mut!(inputs).cast(),
            std::ptr::addr_of_mut!(outputs).cast(),
            std::ptr::addr_of_mut!(mode).cast(),
        ];
        unsafe { kernel.launch(grid, (threads, 1, 1), 0, stream, &mut args) }
    }
    /// Permute each complete 256-weight segment in place before the first dot product.
    pub fn pack_projection(&self, stream: &Stream, buffer: &crate::DeviceBuf) -> Result<()> {
        assert!(buffer.len().is_multiple_of(256 * 2));
        let mut weights = buffer.ptr();
        let mut args = [(&raw mut weights).cast()];
        let tiles = buffer.len() / (256 * 2);
        unsafe { self.pack_hc.launch((tiles as u32, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    pub fn small_projections(
        &self, stream: &Stream, mut x: CuDevicePtr, mut weights: [CuDevicePtr; 2],
        mut outputs: [CuDevicePtr; 2], channels: usize, rows: usize,
    ) -> Result<()> {
        let columns = channels * if weights[1] == 0 { 1 } else { 2 };
        let mut channels = channels as i32;
        let mut args = [(&raw mut x).cast(), (&raw mut weights[0]).cast(), (&raw mut weights[1]).cast(),
            (&raw mut outputs[0]).cast(), (&raw mut outputs[1]).cast(), (&raw mut channels).cast()];
        unsafe { self.small_projection.launch((columns.div_ceil(4) as u32, rows as u32, 1),
                                              (128, 1, 1), 0, stream, &mut args) }
    }

    /// Router logits `y [rows][512]` for prefill rows from FP32 `x [rows][2560]` and the row-major
    /// FP16 router, on tensor cores (rounding-level change against `linear`).
    pub fn router_tc(&self, stream: &Stream, mut x: CuDevicePtr, mut w: CuDevicePtr, mut y: CuDevicePtr,
                     rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut count = rows as i32;
        let mut args = [(&raw mut x).cast(), (&raw mut w).cast(), (&raw mut y).cast(), (&raw mut count).cast()];
        unsafe { self.router_tc.launch(((self.e / 64) as u32, rows.div_ceil(32) as u32, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    /// One HC site's `apply` (when `pending` = (post, sub)), `norm` (streams `x` -> `y`, D = 2560)
    /// and, with `inject`, the `hc_inject_rows` dots into `post`, bit-identical to those kernels.
    /// `half` stores `y` rounded to FP16 for the `half` tensor-core projections.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_norm_inject(&self, stream: &Stream, mut x: CuDevicePtr, pending: Option<(CuDevicePtr, CuDevicePtr)>,
                          mut w: CuDevicePtr, mut y: CuDevicePtr, mut inject: CuDevicePtr, mut post: CuDevicePtr,
                          rows: usize, half: bool) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pending_post, mut pending_sub) = pending.unwrap_or((0, 0));
        let mut args = [(&raw mut x).cast(), (&raw mut pending_post).cast(), (&raw mut pending_sub).cast(),
                        (&raw mut w).cast(), (&raw mut y).cast(), (&raw mut inject).cast(), (&raw mut post).cast()];
        unsafe { self.hc_norm_inject[usize::from(half)].launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    /// `linear` for the PLE key/value projections on prefill rows (`rows >= 16`, a multiple of 8),
    /// bit-identical to the `q4_project_rows8` / `q4_project_ple_rows4` it replaces there.
    pub fn ple_project_prefill(&self, stream: &Stream, mut x: CuDevicePtr, mut w: CuDevicePtr, mut y: CuDevicePtr,
                               outputs: usize, rows: usize) -> Result<()> {
        assert!(outputs.is_multiple_of(16));
        let (mut r, mut n, mut mode) = (rows as i32, outputs as i32, Projection::Ple as i32);
        let mut args = [(&raw mut x).cast(), (&raw mut w).cast(), (&raw mut y).cast(), (&raw mut r).cast(),
                        (&raw mut n).cast(), (&raw mut mode).cast()];
        unsafe {
            self.project_exact_f16.launch((rows.div_ceil(16) as u32, (outputs / 16) as u32, 1), (128, 1, 1), 0,
                                          stream, &mut args)
        }
    }

    /// `small_projections` with both matrices (GDN a/b) for prefill rows, bit-identical to it.
    /// Faster from about 64 rows; slower below 32.
    #[allow(clippy::too_many_arguments)]
    pub fn small_projections_prefill(
        &self, stream: &Stream, mut x: CuDevicePtr, mut weights: [CuDevicePtr; 2],
        mut outputs: [CuDevicePtr; 2], channels: usize, rows: usize,
    ) -> Result<()> {
        assert!(weights[1] != 0 && channels.is_multiple_of(16));
        let (mut r, mut n) = (rows as i32, channels as i32);
        let mut args = [(&raw mut x).cast(), (&raw mut weights[0]).cast(), (&raw mut weights[1]).cast(),
            (&raw mut outputs[0]).cast(), (&raw mut outputs[1]).cast(), (&raw mut r).cast(), (&raw mut n).cast()];
        unsafe {
            self.project_exact_packed.launch((rows.div_ceil(16) as u32, (2 * channels / 16) as u32, 1), (128, 1, 1),
                                             0, stream, &mut args)
        }
    }

    /// Prefill GatedDeltaNet over `rows` tokens, bit-identical to `Qwen35Ops::gdn_step` (same
    /// grid, same arithmetic in the same order) but with the state-independent work done by a
    /// parallel pass first. `scratch` holds `rows * (nh_k * 256 + nh_v * 2)` f32.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_prefill(
        &self, stream: &Stream, mut qkv_conv: CuDevicePtr, mut a: CuDevicePtr, mut b: CuDevicePtr,
        mut a_log: CuDevicePtr, mut dt_bias: CuDevicePtr, mut state: CuDevicePtr, mut out: CuDevicePtr,
        scratch: CuDevicePtr, rows: usize, nh_k: usize, nh_v: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(nh_v % nh_k == 0 && nh_v / nh_k <= 128);
        let (mut qk, mut gates) = (scratch, scratch + (rows * nh_k * 256 * 4) as CuDevicePtr);
        let (mut count, mut nk, mut nv, mut stride) = (rows as i32, nh_k as i32, nh_v as i32, nh_v as i32);
        let mut prep = [(&raw mut qkv_conv).cast(), (&raw mut a).cast(), (&raw mut b).cast(),
            (&raw mut a_log).cast(), (&raw mut dt_bias).cast(), (&raw mut qk).cast(), (&raw mut gates).cast(),
            (&raw mut nk).cast(), (&raw mut nv).cast(), (&raw mut stride).cast()];
        let mut s_out = state;
        let mut step = [(&raw mut qkv_conv).cast(), (&raw mut qk).cast(), (&raw mut gates).cast(),
            (&raw mut state).cast(), (&raw mut s_out).cast(), (&raw mut out).cast(), (&raw mut count).cast(),
            (&raw mut nk).cast(), (&raw mut nv).cast()];
        unsafe {
            self.gdn_prep.launch((rows as u32, nh_k as u32, 1), (128, 1, 1), 0, stream, &mut prep)?;
            self.gdn_prefill.launch((nh_v as u32, 4, 1), (32, 4, 1), 0, stream, &mut step)
        }
    }

    /// Both matrices use the same 256-feature lane permutation. The final mixer has no inject.
    pub fn hc_down(
        &self, stream: &Stream, mut inputs: CuDevicePtr, mut down: CuDevicePtr,
        mut inject: CuDevicePtr, mut low: CuDevicePtr, mut post: CuDevicePtr, rows: usize,
    ) -> Result<()> {
        let side = u32::from(inject != 0);
        let mut count = rows as i32;
        let mut args = [(&raw mut inputs).cast(), (&raw mut down).cast(), (&raw mut inject).cast(),
            (&raw mut low).cast(), (&raw mut post).cast(), (&raw mut count).cast()];
        if rows <= 16 {
            unsafe { self.hc_vec.launch(((self.r / 8) as u32 + side, rows as u32, 1), (256, 1, 1), 0, stream, &mut args) }
        } else {
            unsafe { self.hc_tile.launch(((self.r / 16) as u32 + 8 * side, rows.div_ceil(8) as u32, 1), (128, 1, 1), 0, stream, &mut args) }
        }
    }

    pub fn up_mix_rows(&self, stream: &Stream, mut low: CuDevicePtr, mut up: CuDevicePtr,
                       mut norm: CuDevicePtr, mut mixed: CuDevicePtr, dim: usize, rows: usize) -> Result<()> {
        assert!(rows.is_multiple_of(8) && dim.is_multiple_of(4));
        let mut size = dim as i32;
        let mut args = [(&raw mut low).cast(), (&raw mut up).cast(), (&raw mut norm).cast(),
                        (&raw mut mixed).cast(), (&raw mut size).cast()];
        unsafe { self.up_mix_rows.launch(((dim / 4) as u32, (rows / 8) as u32, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    /// K slices of the tensor-core down projection; `hc_down_tc_scratch` sizes its partial sums.
    pub const HC_TC_SPLITS: usize = 8;
    pub fn hc_down_tc_scratch(rows: usize) -> usize {
        Self::hc_down_tc_scratch_for(rows, 320)
    }
    pub fn hc_down_tc_scratch_for(rows: usize, lowrank: usize) -> usize {
        Self::HC_TC_SPLITS * rows.next_multiple_of(128) * lowrank * 4
    }
    pub fn hc_down_tc_scratch_bytes(&self, rows: usize) -> usize {
        Self::hc_down_tc_scratch_for(rows, self.r)
    }

    /// Tensor-core prefill down projection with row-major FP16 `down` `[r, 4*d]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_down_tc(
        &self, stream: &Stream, mut inputs: CuDevicePtr, mut down: CuDevicePtr, mut inject: CuDevicePtr,
        mut part: CuDevicePtr, mut low: CuDevicePtr, mut post: CuDevicePtr, rows: usize, half: bool,
    ) -> Result<()> {
        assert!(!half || inject == 0, "the inject dots need FP32 inputs");
        // Row tiles: 64 for the hi/lo kernel, 128 for the FP16 one.
        let tile = if half { 128 } else { 64 };
        let padded = rows.next_multiple_of(tile);
        let splits = Self::HC_TC_SPLITS;
        let (mut count, mut pad, mut kslice, mut nsplit, mut lowrank) =
            (rows as i32, padded as i32, (4 * self.d / splits) as i32, splits as i32, self.r as i32);
        let mut args = [(&raw mut inputs).cast(), (&raw mut down).cast(), (&raw mut part).cast(),
            (&raw mut count).cast(), (&raw mut pad).cast(), (&raw mut kslice).cast()];
        unsafe {
            self.hc_down_tc[usize::from(half)].launch(((self.r / 64) as u32, (padded / tile) as u32, splits as u32),
                                                      (if half { 256 } else { 128 }, 1, 1), 0, stream, &mut args)?;
        }
        let mut args = [(&raw mut part).cast(), (&raw mut low).cast(), (&raw mut count).cast(),
            (&raw mut pad).cast(), (&raw mut nsplit).cast(), (&raw mut lowrank).cast()];
        unsafe { self.hc_down_reduce.launch(((rows * self.r).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)? };
        if inject != 0 {
            let mut args = [(&raw mut inputs).cast(), (&raw mut inject).cast(), (&raw mut post).cast()];
            unsafe { self.hc_inject_rows.launch((rows as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)? };
        }
        Ok(())
    }

    /// Tensor-core `up_mix_rows` with row-major FP16 `up` [4 x dim, 320]; matches it to rounding.
    /// `half` reads FP16 `norm` and rounds `low` to FP16 (one MMA per step instead of hi/lo).
    #[allow(clippy::too_many_arguments)]
    pub fn up_mix_tc(&self, stream: &Stream, mut low: CuDevicePtr, mut up: CuDevicePtr,
                     mut norm: CuDevicePtr, mut mixed: CuDevicePtr, dim: usize, rows: usize, half: bool) -> Result<()> {
        assert!(dim.is_multiple_of(64));
        let (mut size, mut count) = (dim as i32, rows as i32);
        let mut args = [(&raw mut low).cast(), (&raw mut up).cast(), (&raw mut norm).cast(),
                        (&raw mut mixed).cast(), (&raw mut size).cast(), (&raw mut count).cast()];
        let tile = if half { 64 } else { 32 };
        unsafe {
            self.hc_up_tc[usize::from(half)].launch(((dim / 64) as u32, rows.div_ceil(tile) as u32, 1), (256, 1, 1), 0,
                                                    stream, &mut args)
        }
    }

    /// Tensor-core sparse-index attention for prefill rows (see `q4_sparse_prefill_tc`): same
    /// operands as `Qwen35Ops::sparse_gqa`, 24 query heads over 2 KV heads of 256 features.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_prefill_tc(&self, stream: &Stream, mut q: CuDevicePtr, mut gate: CuDevicePtr, mut k: CuDevicePtr,
                             mut v: CuDevicePtr, mut out: CuDevicePtr, mut blocks: CuDevicePtr, rows: usize,
                             pos: usize, capacity: usize) -> Result<()> {
        let (mut p, mut c) = (pos as i32, capacity as i32);
        let mut args = [(&raw mut q).cast(), (&raw mut gate).cast(), (&raw mut k).cast(), (&raw mut v).cast(),
                        (&raw mut out).cast(), (&raw mut blocks).cast(), (&raw mut p).cast(), (&raw mut c).cast()];
        unsafe { self.sparse_prefill_tc.launch((rows as u32, 2, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    /// Reuse the expanded prefix on the same stream across consecutive tiles.
    /// Refresh from the *previous* frontier: newly evicted keys must now use Q4
    /// rounding, not the hot FP16 values used by the preceding tile.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_prefill_tc_expanded(
        &self, stream: &Stream, q: CuDevicePtr, gate: CuDevicePtr,
        mut view: TieredKvF16View, out: CuDevicePtr, blocks: CuDevicePtr,
        rows: usize, pos: usize, history: &mut Q4PrefillKv<'_>,
    ) -> Result<()> {
        let capacity = history.storage.len() / Q4PrefillKv::TOKEN_BYTES;
        assert_eq!(view.cold_fmt, crate::tiered_kv::ColdKvFormat::WhtQ4);
        assert!(history.cold_end <= view.cold_end as usize && view.cold_end as usize <= pos);
        assert!(rows > 0 && pos + rows <= capacity);
        let mut k = history.storage.ptr();
        let mut v = history.storage.at(capacity * (Q4PrefillKv::TOKEN_BYTES / 2));
        let mut first = history.cold_end as i32;
        let mut end = (pos + rows) as i32;
        let mut args = [
            (&raw mut view).cast(), (&raw mut k).cast(), (&raw mut v).cast(),
            (&raw mut first).cast(), (&raw mut end).cast(),
        ];
        let grid = (pos + rows - history.cold_end).div_ceil(4) as u32;
        unsafe { self.expand_prefill_kv.launch((grid, 2, 1), (32, 4, 1), 0, stream, &mut args)? };
        history.cold_end = view.cold_end as usize;
        self.sparse_prefill_tc(stream, q, gate, k, v, out, blocks, rows, pos, capacity)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_prefill_tc_tiered(
        &self, stream: &Stream, mut q: CuDevicePtr, mut gate: CuDevicePtr,
        mut view: TieredKvF16View, mut out: CuDevicePtr, mut blocks: CuDevicePtr,
        rows: usize, pos: usize, mut control: CuDevicePtr,
    ) -> Result<()> {
        if rows == 0 { return Ok(()); }
        let mut pos = pos as i32;
        let mut args = [
            (&raw mut q).cast(), (&raw mut gate).cast(), (&raw mut out).cast(),
            (&raw mut blocks).cast(), (&raw mut pos).cast(), (&raw mut view).cast(),
            (&raw mut control).cast(),
        ];
        unsafe { view.kernel(&self.sparse_prefill_tc_tiered).launch(
            (rows as u32, 2, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    /// Quantize a row-major FP16 `[rows, k]` matrix to INT8 with one FP16 scale per 64 inputs.
    /// `tiled` selects the singleton up-projection layout (`rows == 4 * d`, `k == r`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc8_quantize(&self, stream: &Stream, mut w: CuDevicePtr, mut q: CuDevicePtr, mut scales: CuDevicePtr,
                        rows: usize, k: usize, tiled: bool) -> Result<()> {
        assert!(k.is_multiple_of(64) && (!tiled || (rows == 4 * self.d && k == self.r)));
        let warps = rows * k / 64;
        let (mut r, mut kk, mut t) = (rows as i32, k as i32, i32::from(tiled));
        let mut args = [(&raw mut w).cast(), (&raw mut q).cast(), (&raw mut scales).cast(),
                        (&raw mut r).cast(), (&raw mut kk).cast(), (&raw mut t).cast()];
        unsafe { self.hc8_quantize.launch((warps.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    /// Expand an INT8 matrix from `hc8_quantize` into FP16. `layout` 0 keeps row-major order,
    /// 1 reads the tiled up-projection layout, 2 writes the `pack_projection` order.
    #[allow(clippy::too_many_arguments)]
    pub fn hc8_dequant(&self, stream: &Stream, mut q: CuDevicePtr, mut scales: CuDevicePtr, mut w: CuDevicePtr,
                       rows: usize, k: usize, layout: i32) -> Result<()> {
        assert!(matches!(layout, 0 | 1) || (layout == 2 && k.is_multiple_of(256)));
        let (mut r, mut kk, mut t) = (rows as i32, k as i32, layout);
        let mut args = [(&raw mut q).cast(), (&raw mut scales).cast(), (&raw mut w).cast(),
                        (&raw mut r).cast(), (&raw mut kk).cast(), (&raw mut t).cast()];
        unsafe { self.hc8_dequant.launch(((rows * k).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    /// Singleton INT8 down projection with the site's RMS norm folded in: reads the residual
    /// streams `x` and norm weight `nw`, writes per-stream partial sums `[4, 320]`, the four
    /// inverse RMS values to `inv`, and with `inject` the 32 inject chain sums to `isum`, all
    /// for `hc8_norm_up_mix`. `pending` = (post, sub) of an `apply` not yet run on `x`: the
    /// kernel reads the updated streams and `hc8_norm_up_mix` with the same `pending` stores them.
    /// `shared` = (shared, gate logit) of a `shared_residual_add` not yet run on `sub`
    /// (only with `pending`); both kernels then fold it into their `sub` reads.
    /// `rows` > 1 runs the one-row arithmetic once per row on row-strided buffers (streams,
    /// partial sums, `inv`, `isum`, `pending` and `shared`), reading the weights once.
    #[allow(clippy::too_many_arguments)]
    pub fn hc8_norm_down(&self, stream: &Stream, mut x: CuDevicePtr, mut nw: CuDevicePtr, mut q: CuDevicePtr,
                         mut scales: CuDevicePtr, mut inject: CuDevicePtr, mut partial: CuDevicePtr,
                         mut isum: CuDevicePtr, mut inv: CuDevicePtr,
                         pending: Option<(CuDevicePtr, CuDevicePtr)>,
                         shared: Option<(CuDevicePtr, CuDevicePtr)>, rows: usize) -> Result<()> {
        let (mut pre_post, mut pre_sub) = pending.unwrap_or((0, 0));
        let (mut pre_shared, mut pre_gate) = shared.unwrap_or((0, 0));
        let mut args = [(&raw mut x).cast(), (&raw mut nw).cast(), (&raw mut q).cast(), (&raw mut scales).cast(),
                        (&raw mut inject).cast(), (&raw mut partial).cast(), (&raw mut isum).cast(),
                        (&raw mut inv).cast(), (&raw mut pre_post).cast(), (&raw mut pre_sub).cast(),
                        (&raw mut pre_shared).cast(), (&raw mut pre_gate).cast()];
        let (f, args) = match (pending, shared) {
            (Some(_), Some(_)) => (if rows > 1 { &self.hc8_rows[2] } else { &self.hc8_norm_down_apply_sr }, &mut args[..]),
            (Some(_), None) => (if rows > 1 { &self.hc8_rows[1] } else { &self.hc8_norm_down_apply }, &mut args[..10]),
            (None, _) => (if rows > 1 { &self.hc8_rows[0] } else { &self.hc8_norm_down }, &mut args[..8]),
        };
        unsafe { f.launch((((self.r / 16) * 4) as u32, rows as u32, 1), (256, 1, 1), 0, stream, args) }
    }

    /// Singleton INT8 up projection and four-stream mix from `hc8_norm_down` partial sums;
    /// rebuilds the normalized streams from `x`, `nw` and `inv`. A non-zero `isum` also turns
    /// the inject chain sums into the four gates at `post`. With `pending` it stores the
    /// updated streams to `x`. `rows` as for `hc8_norm_down`; `mixed` and `post` are row-strided.
    #[allow(clippy::too_many_arguments)]
    pub fn hc8_norm_up_mix(&self, stream: &Stream, mut partial: CuDevicePtr, mut q: CuDevicePtr,
                           mut scales: CuDevicePtr, mut x: CuDevicePtr, mut nw: CuDevicePtr,
                           mut inv: CuDevicePtr, mut mixed: CuDevicePtr, mut isum: CuDevicePtr,
                           mut post: CuDevicePtr, pending: Option<(CuDevicePtr, CuDevicePtr)>,
                           shared: Option<(CuDevicePtr, CuDevicePtr)>, rows: usize) -> Result<()> {
        let (mut pre_post, mut pre_sub) = pending.unwrap_or((0, 0));
        let (mut pre_shared, mut pre_gate) = shared.unwrap_or((0, 0));
        let mut args = [(&raw mut partial).cast(), (&raw mut q).cast(), (&raw mut scales).cast(),
                        (&raw mut x).cast(), (&raw mut nw).cast(), (&raw mut inv).cast(), (&raw mut mixed).cast(),
                        (&raw mut isum).cast(), (&raw mut post).cast(), (&raw mut pre_post).cast(),
                        (&raw mut pre_sub).cast(), (&raw mut pre_shared).cast(), (&raw mut pre_gate).cast()];
        let (f, args) = match (pending, shared) {
            (Some(_), Some(_)) => (if rows > 1 { &self.hc8_rows[5] } else { &self.hc8_norm_up_mix_apply_sr }, &mut args[..]),
            (Some(_), None) => (if rows > 1 { &self.hc8_rows[4] } else { &self.hc8_norm_up_mix_apply }, &mut args[..11]),
            (None, _) => (if rows > 1 { &self.hc8_rows[3] } else { &self.hc8_norm_up_mix }, &mut args[..9]),
        };
        unsafe { f.launch(((self.d / 32) as u32, rows as u32, 1), (128, 1, 1), 0, stream, args) }
    }

    /// Fill the 32-entry index rotary frequency table that `index_update_ctrl` takes as `freqs`.
    pub fn index_freqs(&self, stream: &Stream, mut freqs: CuDevicePtr) -> Result<()> {
        let mut args = [(&raw mut freqs).cast()];
        unsafe { self.index_freqs.launch((1, 1, 1), (32, 1, 1), 0, stream, &mut args) }
    }

    /// One-row GatedDeltaNet step with its causal conv: `Qwen35Ops::conv1d_silu` (rows 1,
    /// update_state) then `gdn_step` (rows 1, 16 key and 48 value heads) in one launch, same
    /// outputs and state. `raw` is the 10,240-channel QKV row, `s` the recurrent state (updated
    /// in place), `done` 16 zeroed u32 that each launch leaves at zero.
    /// MTP input streams from per-stream `h` `[rows, 4, dim]` and one `e` `[rows, dim]` per row:
    /// `h + e` per stream, or (`mean`) the stream mean of `h` plus `e` in every stream.
    pub fn mtp_combine(&self, stream: &Stream, mut h: CuDevicePtr, mut e: CuDevicePtr,
                       mut streams: CuDevicePtr, dim: usize, rows: usize, mean: bool) -> Result<()> {
        let count = rows * 4 * dim;
        let grid = (count.div_ceil(256) as u32, 1, 1);
        let (mut dim, mut count, mut mean) = (dim as i32, count as i32, mean as i32);
        let mut args = [
            std::ptr::addr_of_mut!(h).cast(),
            std::ptr::addr_of_mut!(e).cast(),
            std::ptr::addr_of_mut!(streams).cast(),
            std::ptr::addr_of_mut!(dim).cast(),
            std::ptr::addr_of_mut!(count).cast(),
            std::ptr::addr_of_mut!(mean).cast(),
        ];
        unsafe { self.mtp_combine.launch(grid, (256, 1, 1), 0, stream, &mut args) }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv_step(&self, stream: &Stream, mut raw: CuDevicePtr, mut conv_w: CuDevicePtr,
                         mut conv_state: CuDevicePtr, mut a: CuDevicePtr, mut b: CuDevicePtr,
                         mut a_log: CuDevicePtr, mut dt_bias: CuDevicePtr, mut s: CuDevicePtr,
                         mut out: CuDevicePtr, mut done: CuDevicePtr) -> Result<()> {
        let mut args = [(&raw mut raw).cast(), (&raw mut conv_w).cast(), (&raw mut conv_state).cast(),
                        (&raw mut a).cast(), (&raw mut b).cast(), (&raw mut a_log).cast(),
                        (&raw mut dt_bias).cast(), (&raw mut s).cast(), (&raw mut out).cast(),
                        (&raw mut done).cast()];
        unsafe { self.gdn_conv_step.launch((self.nh_v as u32, 4, 1), (32, 4, 1), 0, stream, &mut args) }
    }

    /// Apply the 320-wide hyper-connection up projection and mix its four streams.
    pub fn up_mix(&self, stream: &Stream, mut low: CuDevicePtr, mut up: CuDevicePtr,
                  mut norm: CuDevicePtr, mut mixed: CuDevicePtr, dim: usize) -> Result<()> {
        let grid = (dim.div_ceil(2) as u32, 1, 1);
        let mut d = dim as i32;
        let mut args = [(&raw mut low).cast(), (&raw mut up).cast(), (&raw mut norm).cast(),
                        (&raw mut mixed).cast(), (&raw mut d).cast()];
        unsafe { self.up_mix.launch(grid, (256, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mix(
        &self,
        stream: &Stream,
        mut norm: CuDevicePtr,
        mut logits: CuDevicePtr,
        mut mixed: CuDevicePtr,
        dim: usize,
        count: usize,
    ) -> Result<()> {
        let grid = (count.div_ceil(256) as u32, 1, 1);
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let mut dim = dim as i32;
        let mut count = count as i32;
        let mut args = [
            std::ptr::addr_of_mut!(norm).cast(),
            std::ptr::addr_of_mut!(logits).cast(),
            std::ptr::addr_of_mut!(mixed).cast(),
            std::ptr::addr_of_mut!(dim).cast(),
            std::ptr::addr_of_mut!(count).cast(),
        ];
        unsafe { self.mix.launch(grid, (256, 1, 1), 0, stream, &mut args) }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        stream: &Stream,
        mut streams: CuDevicePtr,
        mut post: CuDevicePtr,
        mut sub: CuDevicePtr,
        dim: usize,
        count: usize,
    ) -> Result<()> {
        let grid = (count.div_ceil(256) as u32, 1, 1);
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let mut dim = dim as i32;
        let mut count = count as i32;
        let mut args = [
            std::ptr::addr_of_mut!(streams).cast(),
            std::ptr::addr_of_mut!(post).cast(),
            std::ptr::addr_of_mut!(sub).cast(),
            std::ptr::addr_of_mut!(dim).cast(),
            std::ptr::addr_of_mut!(count).cast(),
        ];
        unsafe { self.apply.launch(grid, (256, 1, 1), 0, stream, &mut args) }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate(
        &self,
        stream: &Stream,
        mut q: CuDevicePtr,
        mut k: CuDevicePtr,
        mut value: CuDevicePtr,
        mut gated: CuDevicePtr,
        dim: usize,
        groups: usize,
    ) -> Result<()> {
        let grid = (groups as u32, 1, 1);
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let mut dim = dim as i32;
        let mut args = [
            std::ptr::addr_of_mut!(q).cast(),
            std::ptr::addr_of_mut!(k).cast(),
            std::ptr::addr_of_mut!(value).cast(),
            std::ptr::addr_of_mut!(gated).cast(),
            std::ptr::addr_of_mut!(dim).cast(),
        ];
        unsafe {
            self.ple_gate
                .launch(grid, (256, 1, 1), 0, stream, &mut args)
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv(
        &self,
        stream: &Stream,
        mut streams: CuDevicePtr,
        mut gated: CuDevicePtr,
        mut norm: CuDevicePtr,
        mut w: CuDevicePtr,
        mut state: CuDevicePtr,
        channels: usize,
        rows: usize,
    ) -> Result<()> {
        let grid = (channels.div_ceil(256) as u32, 1, 1);
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let mut channels = channels as i32;
        let mut rows = rows as i32;
        let mut args = [
            std::ptr::addr_of_mut!(streams).cast(),
            std::ptr::addr_of_mut!(gated).cast(),
            std::ptr::addr_of_mut!(norm).cast(),
            std::ptr::addr_of_mut!(w).cast(),
            std::ptr::addr_of_mut!(state).cast(),
            std::ptr::addr_of_mut!(channels).cast(),
            std::ptr::addr_of_mut!(rows).cast(),
        ];
        unsafe {
            self.ple_conv
                .launch(grid, (256, 1, 1), 0, stream, &mut args)
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ngram(
        &self,
        stream: &Stream,
        mut packed: CuDevicePtr,
        mut bias: CuDevicePtr,
        mut emb: CuDevicePtr,
        head_rows: usize,
    ) -> Result<()> {
        let grid = (head_rows as u32, 1, 1);
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }

        let mut args = [
            std::ptr::addr_of_mut!(packed).cast(),
            std::ptr::addr_of_mut!(bias).cast(),
            std::ptr::addr_of_mut!(emb).cast(),
        ];
        unsafe { self.ngram.launch(grid, (256, 1, 1), 0, stream, &mut args) }
    }

    /// Copy/reduce one DFlash2 hidden-state tap slot (`[rows, d]` BF16) into `dst[row, slot, :]`.
    /// `mode`: 0 = direct `[rows, d]` f32, 1 = 4-stream mean, 2 = stream 0, 3 = 4-stream sum.
    #[allow(clippy::too_many_arguments)]
    pub fn tap_copy_bf16(
        &self,
        stream: &Stream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        rows: usize,
        d: usize,
        n_taps: usize,
        slot: usize,
        mode: i32,
    ) -> Result<()> {
        let total = rows * d;
        let grid = (total.div_ceil(256) as u32, 1, 1);
        if grid.0 == 0 {
            return Ok(());
        }
        let mut rows = rows as i32;
        let mut d = d as i32;
        let mut n_taps = n_taps as i32;
        let mut slot = slot as i32;
        let mut mode = mode;
        let mut args = [
            std::ptr::addr_of_mut!(src).cast(),
            std::ptr::addr_of_mut!(dst).cast(),
            std::ptr::addr_of_mut!(rows).cast(),
            std::ptr::addr_of_mut!(d).cast(),
            std::ptr::addr_of_mut!(n_taps).cast(),
            std::ptr::addr_of_mut!(slot).cast(),
            std::ptr::addr_of_mut!(mode).cast(),
        ];
        unsafe { self.tap_copy_bf16.launch(grid, (256, 1, 1), 0, stream, &mut args) }
    }
}

#[cfg(test)]
mod tests;
