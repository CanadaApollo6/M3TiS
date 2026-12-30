use crate::dflash_gen::{is_dflash_dir, DFlashGenDrafter};
use crate::engine::{
    ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions, ModelArch,
};
use crate::glm53::{GenerateResult, LoadSummary};
use crate::qwen35_moe::{EmbedTable, MoeRuntime, upload_direct_exl3_weight, upload_f32_tensor};
use crate::weight_cache::PinnedUploader;
use m3tis_cache::ddr5_kv::{DDR5_KV_GRANT_TIMEOUT_NS, Ddr5KvPool, Ddr5KvPoolConfig};
use m3tis_cache::kv_pool::{GlobalSparseKvPool, SparseKvPoolConfig, SparseKvPoolStats};
use m3tis_cache::{TieredExpertPool, scales::Exl3ScaleBank};
use m3tis_cuda::ark_gdn::{
    ArkGdnForceMode, ArkGdnLayerState, ArkGdnLayerWeights, ArkGdnOps, ArkGdnParams, ArkGdnScratch,
    ArkGdnVerifyBufs,
};
use m3tis_cuda::dice::{dice_sample_host_f32, DiceOpsKernels};
use m3tis_cuda::exl3::{Codebook, Exl3MoeKernels, Exl3MoeScratch, InputDType, MoePart};
use m3tis_cuda::exl3_dense::{Exl3DenseKernels, Exl3DenseScratch, Exl3Weight, SmallProjections};
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::qwen4_exp_ops::{Projection, Q4PrefillKv, Qwen4ExpOps};
use m3tis_cuda::qwen35_ops::{GdnCommitLayerDesc, Qwen35Ops};
use m3tis_cuda::sparse_kv_pool::{KV_DOORBELL_MAX_MISSES, PagedKvF16View};
use m3tis_cuda::tiered_kv::{ColdKvFormat, TieredKvConfig, TieredKvKernels, TieredKvLayer};
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, Event, PinnedHostBuf, RouterRemapKernels, Stream};
use m3tis_format::{
    ark_gdn::ArkGdnAdapter,
    json::{JsonVal, parse_json},
    lora::PeftLoraAdapter,
    safetensors::SafetensorsIndex,
};
use std::collections::HashSet;
use std::time::Instant;
use std::{cell::RefCell, error::Error, path::{Path, PathBuf}, sync::{Arc, Weak}};

mod batch;
mod compact_moe;
use compact_moe::{CompactMoe, EXPERT_ROWS};
mod decode_graph;
use decode_graph::{DecodeGraphs, MAX_VERIFY_GRAPH_ROWS};
mod ngram;
mod pack_identity;
mod prefix_cache;
mod scratch;
use scratch::{Scratch, Temporary};
mod weight_cache;
use ngram::NgramStore;
#[cfg(test)]
mod parity;
mod mtp;
mod spec;
pub use mtp::MtpAcceptance;
pub use mtp::mtp_enabled;
pub use spec::LayerDrift;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const SELECTED_VALUE_BYTES: usize = 2 * 128 * 2080 * 4;
const PREFIX: &str = "model.language_model.";
const PLE: &str = "model.language_model.layers.1.ple";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Qwen4Dims {
    pub arch: ModelArch,
    pub model_type: &'static str,
    pub d: usize,
    pub hd: usize,
    pub hc_lowrank: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub k_train: usize,
    pub top_k: usize,
    pub norm_k: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub attn_heads: usize,
    pub q_dim: usize,
    pub qg_dim: usize,
    pub gdn_v_heads: usize,
    pub gdn_v_dim: usize,
    pub ngram_head_dim: usize,
    pub ngram_row_words: usize,
    pub ngram_row_bytes: usize,
    pub ngram_token_bytes: usize,
    pub compact_down_cols: usize,
}
impl Qwen4Dims {
    pub const EXP_125B: Self = Self {
        arch: ModelArch::Qwen4Exp,
        model_type: "qwen4_exp_text",
        d: 2560,
        hd: 10240,
        hc_lowrank: 320,
        num_layers: 48,
        num_experts: 512,
        k_train: 10,
        top_k: 10,
        norm_k: 0,
        moe_inter: 640,
        shared_inter: 640,
        attn_heads: 24,
        q_dim: 6144,
        qg_dim: 12288,
        gdn_v_heads: 48,
        gdn_v_dim: 6144,
        ngram_head_dim: 160,
        ngram_row_words: 81,
        ngram_row_bytes: 162,
        ngram_token_bytes: 16 * 162,
        compact_down_cols: 640,
    };

    pub const MOE_35B: Self = Self {
        arch: ModelArch::Qwen4Moe,
        model_type: "qwen4_moe_text",
        d: 2048,
        hd: 8192,
        hc_lowrank: 256,
        num_layers: 40,
        num_experts: 256,
        k_train: 8,
        top_k: 8,
        norm_k: 0,
        moe_inter: 512,
        shared_inter: 512,
        attn_heads: 16,
        q_dim: 4096,
        qg_dim: 8192,
        gdn_v_heads: 32,
        gdn_v_dim: 4096,
        ngram_head_dim: 128,
        ngram_row_words: 65,
        ngram_row_bytes: 130,
        ngram_token_bytes: 16 * 130,
        compact_down_cols: 512,
    };

    fn with_routed_inter(mut self, inter: usize) -> Self {
        self.moe_inter = inter;
        // The compact down GEMM chunks the output dimension, which must divide evenly.
        self.compact_down_cols = (1..=inter / 128).rev().map(|b| b * 128)
            .find(|cols| self.d % cols == 0).unwrap();
        self
    }

    #[inline]
    pub const fn uses_default_routing(self) -> bool {
        self.top_k == self.k_train && self.norm_k == 0
    }
}
// Arithmetic kernels retain the unit-4 tile shape. A prefill batch keeps several tiles'
// residual streams resident while visiting each layer once.
const CHUNK: usize = 64;
const MIXER_ROWS: usize = 256;
pub const PREFILL_BATCH: usize = 8192;
const DENSE_LIMIT: usize = 2051;
const VRAM_HEADROOM: usize = (1536 + 128) << 20;
const KV_BLOCK_TOKENS: usize = 4;
const KV_BLOCK_BYTES: usize = 8192;
const KV_TOP_K: usize = 512;
const KV_TAIL_WINDOW: usize = 512;
const KV_GRANT_TIMEOUT_NS: u64 = 30_000_000_000;

fn default_kv_offload_dir() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").filter(|p| !p.is_empty())
        .ok_or("HOME is unset; specify --kv-offload-dir")?;
    Ok(PathBuf::from(home).join(".cache/m3tis/kv-offload"))
}

fn open_kv_pool(
    ctx: &Arc<CudaContext>,
    opts: &LoadOptions,
    n_layers: usize,
) -> Result<Option<RefCell<GlobalSparseKvPool>>> {
    if opts.kv_offload_mib == 0 || opts.max_ctx <= DENSE_LIMIT || n_layers == 0 {
        return Ok(None);
    }
    let pool_slots = opts.kv_offload_mib.checked_mul((1 << 20) / KV_BLOCK_BYTES)
        .filter(|&slots| (KV_DOORBELL_MAX_MISSES..=i32::MAX as usize).contains(&slots))
        .ok_or("--kv-offload-mib must provide at least 32 MiB (4096 slots) and fit the KV block table")?;
    let max_blocks_per_layer = opts.max_ctx.div_ceil(KV_BLOCK_TOKENS);
    // At most one live state and one incoming disk import besides the retained prefixes.
    let max_nvme_bytes = opts.prefix_cache_slots.checked_add(2)
        .and_then(|n| n.checked_mul(n_layers)?.checked_mul(max_blocks_per_layer)?.checked_mul(KV_BLOCK_BYTES))
        .ok_or("KV offload backing capacity overflow")? as u64;
    let offload_dir = match opts.kv_offload_dir.as_ref().filter(|p| !p.as_os_str().is_empty()) {
        Some(path) => path.clone(),
        None => default_kv_offload_dir()?,
    };
    let pool = GlobalSparseKvPool::new(ctx, SparseKvPoolConfig {
        n_layers,
        max_blocks_per_layer,
        block_tokens: KV_BLOCK_TOKENS,
        block_bytes: KV_BLOCK_BYTES,
        pool_slots,
        offload_dir,
        max_nvme_bytes,
        write_max_inflight: 0,
    })?;
    Ok(Some(RefCell::new(pool)))
}

fn open_ddr5_kv(
    ctx: &Arc<CudaContext>,
    opts: &LoadOptions,
    tiered_kv: TieredKvConfig,
    n_layers: usize,
) -> Result<Option<RefCell<Ddr5KvPool>>> {
    if tiered_kv.cold_fmt != ColdKvFormat::CpuDdr5 {
        return Ok(None);
    }
    if opts.kv_offload_mib > 0 {
        return Err("--kv-tier ddr5 cannot be combined with --kv-offload-mib".into());
    }
    if opts.ark_gdn_dir.is_some() {
        return Err("--kv-tier ddr5 cannot be combined with --ark-gdn".into());
    }
    if tiered_kv.n_sink % KV_BLOCK_TOKENS != 0
        || tiered_kv.flush_block == 0
        || tiered_kv.flush_block % KV_BLOCK_TOKENS != 0
    {
        return Err("--kv-tier ddr5 requires 4-token-aligned --kv-sink and flush_block".into());
    }
    if !tiered_kv.is_active_for(opts.max_ctx) || n_layers == 0 {
        return Ok(None);
    }
    let max_blocks_per_layer = opts.max_ctx.div_ceil(KV_BLOCK_TOKENS);
    let pool = Ddr5KvPool::new(
        ctx,
        Ddr5KvPoolConfig {
            n_layers,
            max_blocks_per_layer,
            requested_threads: 0,
        },
    )?;
    Ok(Some(RefCell::new(pool)))
}


/// The one-row router as a single fused launch (`M3TIS_QWEN4_FUSED_ROUTE=0`: two launches).
fn fused_route() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_FUSED_ROUTE").map_or(true, |v| v != "0"))
}
/// One-row GDN mixers run the causal conv inside the recurrent step's launch
/// (`M3TIS_QWEN4_FUSED_GDN=0`: separate `conv1d_silu` and `gdn_step`).
fn fused_gdn() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_FUSED_GDN").map_or(true, |v| v != "0"))
}
/// The decode graph folds a layer's shared-expert residual add into the next layer's
/// first HC site (`M3TIS_QWEN4_FOLD_RESIDUAL=0`: separate `shared_residual_add`).
fn fold_residual() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_FOLD_RESIDUAL").map_or(true, |v| v != "0"))
}
/// Split-position decode attention for one to eight rows (both the decode graph and DFlash
/// verify, so their greedy paths agree). `M3TIS_QWEN4_FLASH=0` restores the serial paths.
fn flash_decode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_FLASH").map_or(true, |v| v != "0"))
}
pub const MAX_CONTEXT: usize = 256 * 1024;
const VOCAB: usize = 248320;
// The packed weights occupy 36.33 GiB; the remaining space covers the pinned read-ahead ring.
pub const MAX_AUTO_RAM_GIB: f64 = 38.;
/// Packed layout argument of `Qwen4ExpOps::hc8_dequant` for the down projection.
const HC8_PACKED: i32 = 2;
/// Tiled up-projection layout argument of `Qwen4ExpOps::hc8_dequant`.
const HC8_TILED: i32 = 1;

/// INT8 hyper-connection mix weights unless `M3TIS_QWEN4_EXACT` asks for the FP16 reference.
/// Unit tests default to the FP16 path; `M3TIS_QWEN4_EXACT=0` selects INT8 there too.
fn hc_int8() -> bool {
    match std::env::var("M3TIS_QWEN4_EXACT").as_deref() {
        Ok("0") => true,
        Ok(_) => false,
        Err(_) => !cfg!(test),
    }
}

/// Tensor-core prefill HC projections for INT8 sites (rounding-level change); `M3TIS_QWEN4_HC_TC=0`
/// keeps the CUDA-core kernels. `M3TIS_QWEN4_EXACT` selects FP16 sites, which never use them.
fn hc_tc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_HC_TC").as_deref() != Ok("0"))
}

/// Tensor-core sparse-index attention for prefill rows (rounding-level change), on with the
/// INT8 sites (`hc_int8`); `M3TIS_QWEN4_ATTN_TC=0` keeps `m3tis_qwen4_sparse_prefill`.
fn attn_tc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hc_int8() && std::env::var("M3TIS_QWEN4_ATTN_TC").as_deref() != Ok("0"))
}

/// Dense prefill attention (every row within `DENSE_LIMIT` tokens) also runs
/// `q4_sparse_prefill_tc`, whose token map is the identity there: the same rounding-level change
/// as `attn_tc`, which it requires. `M3TIS_QWEN4_DENSE_TC=0` keeps `gqa_attend_gated`.
fn dense_tc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| attn_tc() && std::env::var("M3TIS_QWEN4_DENSE_TC").as_deref() != Ok("0"))
}

/// Router logits for prefill tiles of 128+ rows run `Qwen4ExpOps::router_tc` (rounding-level
/// change, about 2e-6 against a double reference vs 8e-7 for `q4_project_rows8`), on with the
/// INT8 sites (`hc_int8`); `M3TIS_QWEN4_ROUTER_TC=0` keeps `q4_project_rows8`.
fn router_tc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hc_int8() && std::env::var("M3TIS_QWEN4_ROUTER_TC").as_deref() != Ok("0"))
}

/// Verify rows (`Device::exact_rows`) route through `Qwen4ExpOps::router_rows`, one weight read
/// for all rows; `M3TIS_QWEN4_VERIFY_ROUTER=0` keeps the per-row q4_linear launch. Exact either way.
fn verify_router() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_VERIFY_ROUTER").as_deref() != Ok("0"))
}

/// Multi-row GDN runs `Qwen4ExpOps::gdn_prefill`, which matches `gdn_step` bit for bit;
/// `M3TIS_QWEN4_GDN_PREFILL=0` keeps `gdn_step`. Single rows (decode) always use `gdn_step`.
fn gdn_prefill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_GDN_PREFILL").as_deref() != Ok("0"))
}

/// Prefill PLE key/value and GDN a/b projections run `Qwen4ExpOps::ple_project_prefill` and
/// `small_projections_prefill`, which match the old kernels bit for bit;
/// `M3TIS_QWEN4_PROJ_PREFILL=0` keeps the old kernels.
fn proj_prefill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_PROJ_PREFILL").as_deref() != Ok("0"))
}

/// Fused tensor-core HC sites store the normalized streams in FP16 and run the FP16 down and up
/// projections (one MMA per step instead of an FP32 hi/lo pair; rounding-level change), on with
/// the INT8 sites (`hc_int8`); `M3TIS_QWEN4_HC_HALF=0` keeps the hi/lo kernels.
fn hc_half() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hc_int8() && std::env::var("M3TIS_QWEN4_HC_HALF").as_deref() != Ok("0"))
}

/// Tensor-core HC sites fold the pending `apply`, the `norm` and the inject dots into
/// `Qwen4ExpOps::hc_norm_inject`, bit-identical to the separate kernels;
/// `M3TIS_QWEN4_HC_FUSE=0` keeps them separate.
fn hc_fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_HC_FUSE").as_deref() != Ok("0"))
}

/// Prefill keeps the GPU queued across its per-layer host fences. Layer one's n-gram rows go
/// up on a side stream once layer zero's MoE is queued, ahead of layer one's expert copies
/// (or in one copy at layer one if the worker is still reading), instead of one synchronous
/// upload per tile behind those copies. The route read waits on an event while the first
/// `PRE_SHARED` tiles' shared experts run. Same kernels on the same inputs, only queued
/// earlier; `M3TIS_QWEN4_OVERLAP=0` restores the old order.
const PRE_SHARED: usize = 6;
fn overlap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_OVERLAP").as_deref() != Ok("0"))
}

/// A layer-major prefill leaves each tile's MoE `apply` for the next layer's attention HC site,
/// whose norm kernel already reads the streams (the same fold decode uses), instead of one
/// more pass over them. Layer zero, the last layer, and layers with completed-output taps
/// apply at once. `M3TIS_QWEN4_DEFER_APPLY=0` applies every layer at once.
fn defer_apply() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M3TIS_QWEN4_DEFER_APPLY").as_deref() != Ok("0"))
}

/// `M3TIS_QWEN4_ROUTE_DUMP=<path>` appends each layer's routed expert IDs as little-endian
/// i32 records `[phase (0 prefill, 1 decode), layer, count, ids...]`, for expert pool studies.
fn dump_routes(phase: i32, layer: usize, ids: &[i32]) {
    use std::io::Write;
    static FILE: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let Some(file) = FILE.get_or_init(|| std::env::var_os("M3TIS_QWEN4_ROUTE_DUMP").map(|path| {
        std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(path)
            .expect("open M3TIS_QWEN4_ROUTE_DUMP"))
    })) else { return };
    let mut record = Vec::with_capacity(12 + ids.len() * 4);
    for v in [phase, layer as i32, ids.len() as i32].iter().chain(ids) {
        record.extend_from_slice(&v.to_le_bytes());
    }
    file.lock().unwrap().write_all(&record).expect("write M3TIS_QWEN4_ROUTE_DUMP");
}

/// `M3TIS_QWEN4_PREGATE_DUMP=1` with the route dump and `M3TIS_NO_GRAPH`: each decode
/// layer also writes the f32 logits (as i32 bits) of the routers one and two layers ahead
/// on its MoE input, as phases 11 and 12 under the target layer.
fn pregate_dump() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("M3TIS_QWEN4_PREGATE_DUMP").is_some())
}

/// A tile's MoE output, not yet applied to its streams with `PrefillTile::post`.
struct Deferred {
    sub: CuDevicePtr,
    /// A remainder tile's routed output, kept until the next layer folds it in.
    _keep: Option<Temporary>,
}

/// Layer one's n-gram embedding rows during a layer-major prefill.
enum NgramRows {
    None,
    /// Still on the n-gram worker thread.
    Gathering(ngram::Pending),
    /// On the device, copied on `Qwen4ExpModel::ple_side`'s stream; its event marks the copy done.
    Device(DeviceBuf),
}

/// The decode settings in effect, for the serve startup log. Split, pre-gate and the miss
/// branch count only where a captured graph runs them: not with `M3TIS_NO_GRAPH`, with
/// `M3TIS_QWEN4_LAYER_GRAPHS`, or with nothing to stage (`M3TIS_QWEN4_PREGATE_RANKS=0`).
fn decode_settings(
    graphs: Option<&DecodeGraphs>,
    has_mtp: bool,
    dflash_block: Option<usize>,
    paged_kv: bool,
    lora_label: Option<&str>,
    ark_gdn_desc: Option<&str>,
) -> String {
    use m3tis_cuda::qwen4_exp_ops::{multi_row_radix, one_row_radix};
    let on = |b: bool| if b { "on" } else { "off" };
    let draft_desc = if let Some(block) = dflash_block {
        format!("dflash2=on, block={block} (greedy+stochastic)")
    } else if has_mtp {
        format!("mtp=on, k={} (greedy+stochastic)", spec::drafts_per_round())
    } else {
        "mtp=off".to_owned()
    };
    let lora_desc = lora_label
        .map(|l| format!(" lora={l}"))
        .unwrap_or_default();
    let ark_desc = ark_gdn_desc
        .map(|a| format!(" ark_gdn={a}"))
        .unwrap_or_default();
    let split = graphs.and_then(DecodeGraphs::split_use);
    if split.is_some_and(|s| s.resident) {
        let graph = if paged_kv { "paged KV" } else { "zero-sync graph" };
        return format!(
            "resident=on ({graph}) radix={}/{} (1 row/2-8 rows) hc={} {draft_desc}{lora_desc}{ark_desc}",
            on(one_row_radix()),
            on(multi_row_radix()),
            if hc_int8() { "int8" } else { "fp16" },
        );
    }
    let scope = match split {
        Some(s) if s.short => "all positions".to_owned(),
        Some(s) if s.long => format!("from {DENSE_LIMIT}"),
        _ => "off".to_owned(),
    };
    let pregate = split.map_or(0, |s| s.pregate);
    format!(
        "split={scope} pregate={} miss_branch={} radix={}/{} (1 row/2-8 rows) hc={} {draft_desc}{lora_desc}{ark_desc}",
        if pregate == 0 { "off".to_owned() } else { pregate.to_string() },
        on(split.is_some_and(|s| s.miss_branch)),
        on(one_row_radix()),
        on(multi_row_radix()),
        if hc_int8() { "int8" } else { "fp16" },
    )
}

pub(crate) fn preflight_cpu(
    dir: &Path,
    st: &SafetensorsIndex,
    pack: &Path,
    opts: &LoadOptions,
) -> Result<()> {
    let cfg = Qwen4ExpConfig::load(dir)?;
    let mut dims = cfg.dims;
    let (active_top_k, norm_k) =
        crate::engine::resolve_moe_routing(dims.k_train, dims.num_experts, opts)?;
    dims.top_k = active_top_k;
    dims.norm_k = norm_k;
    let catalog = m3tis_format::PackCatalog::open_exl3(pack)
        .map_err(|e| format!("{}: {e}", pack.display()))?;
    let idx_raw = pack_identity::read_index_bytes(dir)?;
    pack_identity::check_with_index_bytes(dir, st, &catalog, pack, idx_raw.as_deref(), dims)?;
    if let Some(ark_dir) = opts.ark_gdn_dir.as_deref() {
        if opts.kv_offload_mib > 0 {
            return Err("--ark-gdn cannot be combined with --kv-offload-mib on qwen4_exp".into());
        }
        let ad = ArkGdnAdapter::open(ark_dir)?;
        let full_attn_mask: Vec<bool> = (0..cfg.num_layers).map(|i| (i + 1) % 4 == 0).collect();
        ad.validate_against_qwen4_model(
            cfg.num_layers,
            dims.d,
            dims.attn_heads,
            2,
            256,
            64,
            VOCAB,
            4,
            &full_attn_mask,
        )?;
        crate::engine::validate_ark_gdn_kernel_limits(&ad.config)?;
    }
    Ok(())
}

pub fn default_ram_gib() -> f64 {
    // The embed, scale bank, host-side streamer and desktop share MemAvailable.
    crate::glm53::read_mem_available_gib().map_or(2., |free| (free - 10.).clamp(2., MAX_AUTO_RAM_GIB))
}

pub struct Qwen4ExpConfig {
    pub(super) dims: Qwen4Dims,
    pub num_layers: usize,
    pub eos: i32,
    /// Streaming digest of the exact `config.json` bytes parsed to construct this config.
    pub config_digest: u64,
}
impl Qwen4ExpConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(dir.join("config.json"))?)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        let mut h = crate::prefix_disk::StreamingHasher::new();
        h.update(raw);
        let config_digest = h.finish();
        let root = parse_json(raw)?;
        let t = root.get("text_config").ok_or("missing text_config")?;
        let dims = match t.get_str("model_type") {
            Some("qwen4_exp_text") => Qwen4Dims::EXP_125B,
            Some("qwen4_moe_text") => Qwen4Dims::MOE_35B,
            other => return Err(format!("unsupported qwen4 text_config.model_type: {other:?}").into()),
        };
        for (name, value) in [
            ("hidden_size", dims.d),
            ("hc_count", 4),
            ("hc_lowrank", dims.hc_lowrank),
            ("num_hidden_layers", dims.num_layers),
            ("num_experts", dims.num_experts),
            ("num_experts_per_tok", dims.k_train),
            ("moe_intermediate_size", dims.moe_inter),
            ("shared_expert_intermediate_size", dims.shared_inter),
            ("num_attention_heads", dims.attn_heads),
            ("num_key_value_heads", 2),
            ("head_dim", 256),
            ("indexer_n_heads", 4),
            ("indexer_kv_heads", 1),
            ("indexer_head_dim", 128),
            ("indexer_compress_ratio", 4),
            ("indexer_budget", 2048),
            ("full_attention_interval", 4),
            ("linear_num_key_heads", 16),
            ("linear_num_value_heads", dims.gdn_v_heads),
            ("linear_key_head_dim", 128),
            ("linear_value_head_dim", 128),
            ("linear_conv_kernel_dim", 4),
            ("ngram_size", 3),
            ("heads_per_ngram", 8),
            ("split_ngram_parts", 128),
            ("ple_conv_kernel_size", 4),
            ("ple_embed_dim", dims.d),
            ("vocab_size", VOCAB),
        ] {
            if t.get_f64(name) != Some(value as f64) {
                return Err(format!("unsupported {} {name}, expected {value}", dims.arch.as_str()).into());
            }
        }
        let types = t
            .get("layer_types")
            .and_then(JsonVal::as_arr)
            .ok_or("missing layer_types")?;
        let rope = t.get("rope_parameters").ok_or("missing rope_parameters")?;
        if t.get_str("model_type") != Some(dims.model_type)
            || t.get_str("output_gate_type") != Some("sigmoid")
            || t.get_f64("rms_norm_eps") != Some(1e-6)
            || rope.get_f64("partial_rotary_factor") != Some(0.25)
            || rope.get_f64("rope_theta") != Some(1e7)
            || types.len() != dims.num_layers
            || types.iter().enumerate().any(|(i, x)| {
                x.as_str()
                    != Some(if i % 4 == 3 {
                        "full_attention"
                    } else {
                        "linear_attention"
                    })
            })
            || !matches!(t.get("ple_layer_ids").and_then(JsonVal::as_arr),Some([id]) if id.as_i64()==Some(2))
        {
            return Err(format!("unsupported {} attention, PLE or stream geometry", dims.arch.as_str()).into());
        }
        Ok(Self {
            dims,
            num_layers: types.len(),
            eos: i32::try_from(t.get_i64("eos_token_id").ok_or("missing eos_token_id")?)?,
            config_digest,
        })
    }
}

struct HcSite {
    weights: HcWeights,
    inject: Option<DeviceBuf>,
    norm: DeviceBuf,
}
enum HcWeights {
    /// FP16 down `[320, HD]` in `pack_projection` order and row-major up `[HD, 320]`.
    Half { down: DeviceBuf, up: DeviceBuf },
    /// INT8 with one FP16 scale per 64 inputs: down row-major, up in the tiled layout that
    /// `q4_hc8_norm_up_mix` reads. Multi-row calls expand both to FP16 scratch first.
    Int8 { down: DeviceBuf, down_scales: DeviceBuf, up: DeviceBuf, up_scales: DeviceBuf },
}
impl HcSite {
    /// Replace the FP16 projections with INT8 copies; the FP16 buffers go to `retired`
    /// so the caller can free them after the quantize kernels finish.
    fn quantize(&mut self, dev: &Device, retired: &mut Vec<DeviceBuf>) -> Result<()> {
        let HcWeights::Half { down, up } = &self.weights else { return Ok(()) };
        let int8 = |w: &DeviceBuf, rows: usize, k: usize, tiled: bool| -> Result<(DeviceBuf, DeviceBuf)> {
            let q = dev.ctx.alloc_device(rows * k)?;
            let scales = dev.ctx.alloc_device(rows * k / 64 * 2)?;
            dev.op.hc8_quantize(&dev.s, w.ptr(), q.ptr(), scales.ptr(), rows, k, tiled)?;
            Ok((q, scales))
        };
        let (down, down_scales) = int8(down, dev.dims.hc_lowrank, dev.dims.hd, false)?;
        let (up, up_scales) = int8(up, dev.dims.hd, dev.dims.hc_lowrank, true)?;
        let int8 = HcWeights::Int8 { down, down_scales, up, up_scales };
        if let HcWeights::Half { down, up } = std::mem::replace(&mut self.weights, int8) {
            retired.extend([down, up]);
        }
        Ok(())
    }
    fn bytes(&self) -> usize {
        match &self.weights {
            HcWeights::Half { down, up } => down.len() + up.len(),
            HcWeights::Int8 { down, down_scales, up, up_scales } =>
                down.len() + down_scales.len() + up.len() + up_scales.len(),
        }
    }
}
struct Gdn {
    qkv: Exl3Weight,
    z: Exl3Weight,
    a: DeviceBuf,
    b: DeviceBuf,
    conv: DeviceBuf,
    a_log: DeviceBuf,
    dt: DeviceBuf,
    norm: DeviceBuf,
    out: Exl3Weight,
}
struct Indexer {
    projection: Exl3Weight,
    query_norm: DeviceBuf,
    key_norm: DeviceBuf,
}
struct LoraBranch {
    a: DeviceBuf,   // [rank, K] row-major F32
    b_t: DeviceBuf, // [rank, N] row-major F32 (pre-scaled by alpha / rank and transposed)
    rank: usize,
    k: usize,
    n: usize,
}
struct AttnLora {
    q: Option<LoraBranch>,
    k: Option<LoraBranch>,
    v: Option<LoraBranch>,
    out: Option<LoraBranch>,
}
struct LoadedQwen4Lora {
    per_layer: Vec<Option<Box<AttnLora>>>,
    digest: u64,
    vram_bytes: usize,
    pair_count: usize,
    max_rank: usize,
    label: String,
}
fn load_qwen4_attn_loras(
    ctx: &Arc<CudaContext>,
    stream: &Stream,
    dir: &Path,
    depth: usize,
    dims: Qwen4Dims,
) -> Result<LoadedQwen4Lora> {
    let mut adapter = PeftLoraAdapter::open(dir)?;
    if adapter.fan_in_fan_out {
        return Err("PEFT LoRA with fan_in_fan_out=true is not supported on Qwen4".into());
    }
    adapter.enable_content_digest();

    let mut matched = HashSet::new();
    let mut per_layer = Vec::with_capacity(depth);
    let mut vram_bytes = 0usize;
    let mut pair_count = 0usize;
    let mut max_rank = 0usize;

    let mut upload_branch = |base_name: &str, expect_n: usize, expect_k: usize| -> Result<Option<LoraBranch>> {
        let Some(pair) = adapter.find_for_weight(base_name) else {
            return Ok(None);
        };
        if pair.out_features != expect_n || pair.in_features != expect_k {
            return Err(format!(
                "LoRA shape mismatch for {base_name}: adapter=({}, {}), base=({expect_n}, {expect_k})",
                pair.out_features, pair.in_features
            )
            .into());
        }
        let (a_f32, b_f32) = adapter.read_ab_f32(pair)?;
        let rank = pair.rank;
        let scale = pair.scale;
        let mut b_t_f32 = vec![0.0f32; rank * expect_n];
        for row in 0..expect_n {
            for r in 0..rank {
                b_t_f32[r * expect_n + row] = b_f32[row * rank + r] * scale;
            }
        }
        let d_a = ctx.alloc_device(a_f32.len() * 4)?;
        let d_b_t = ctx.alloc_device(b_t_f32.len() * 4)?;
        unsafe {
            stream.htod_async(d_a.ptr(), a_f32.as_ptr() as *const u8, a_f32.len() * 4)?;
            stream.htod_async(d_b_t.ptr(), b_t_f32.as_ptr() as *const u8, b_t_f32.len() * 4)?;
        }
        // Synchronize before dropping host staging vectors `a_f32` / `b_t_f32`.
        stream.synchronize()?;
        vram_bytes += d_a.len() + d_b_t.len();
        pair_count += 1;
        max_rank = max_rank.max(rank);
        matched.insert(pair.module_key.clone());
        Ok(Some(LoraBranch {
            a: d_a,
            b_t: d_b_t,
            rank,
            k: expect_k,
            n: expect_n,
        }))
    };

    for i in 0..depth {
        if i % 4 != 3 {
            per_layer.push(None);
            continue;
        }
        let att = format!("{PREFIX}layers.{i}.self_attn");
        let q = upload_branch(&format!("{att}.q_proj"), dims.qg_dim, dims.d)?;
        let k = upload_branch(&format!("{att}.k_proj"), 512, dims.d)?;
        let v = upload_branch(&format!("{att}.v_proj"), 512, dims.d)?;
        let out = upload_branch(&format!("{att}.o_proj"), dims.d, dims.q_dim)?;
        if q.is_some() || k.is_some() || v.is_some() || out.is_some() {
            per_layer.push(Some(Box::new(AttnLora { q, k, v, out })));
        } else {
            per_layer.push(None);
        }
    }

    let unmatched = adapter.unmatched_keys(&matched);
    if !unmatched.is_empty() {
        let sample: Vec<&str> = unmatched.iter().take(4).map(String::as_str).collect();
        return Err(format!(
            "LoRA adapter {} has {} unmatched module(s) for Qwen4 attention (e.g. {:?})",
            dir.display(),
            unmatched.len(),
            sample
        )
        .into());
    }
    if pair_count == 0 {
        return Err(format!(
            "LoRA adapter {} matched 0 Qwen4 attention projections",
            dir.display()
        )
        .into());
    }
    let label = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("lora")
        .to_owned();
    Ok(LoadedQwen4Lora {
        per_layer,
        digest: adapter.content_digest(),
        vram_bytes,
        pair_count,
        max_rank,
        label,
    })
}
struct Attn {
    indexer: Indexer,
    q: Exl3Weight,
    k: Exl3Weight,
    v: Exl3Weight,
    qn: DeviceBuf,
    kn: DeviceBuf,
    out: Exl3Weight,
    lora: Option<Box<AttnLora>>,
}
enum Mixer {
    Gdn(Gdn),
    Attn(Attn),
}
struct Moe {
    router: DeviceBuf,
    sg: DeviceBuf,
    gate: Exl3Weight,
    up: Exl3Weight,
    down: Exl3Weight,
}
struct Layer {
    attn_site: HcSite,
    mixer: Mixer,
    mlp_site: HcSite,
    moe: Moe,
}
struct Ple {
    key: DeviceBuf,
    value: DeviceBuf,
    nk: DeviceBuf,
    nq: DeviceBuf,
    nc: DeviceBuf,
    conv: DeviceBuf,
    bias: DeviceBuf,
}
enum MixerState {
    Gdn {
        conv: DeviceBuf,
        recurrent: DeviceBuf,
    },
    Attn {
        kv: TieredKvLayer,
        index: Option<IndexPlanes>,
        ddr5_layer: Option<u16>,
    },
    ArkGdn {
        layer_idx: usize,
        state: ArkGdnLayerState,
        verify: ArkGdnVerifyBufs,
    },
}
struct IndexPlanes {
    raw: DeviceBuf,
    pooled: DeviceBuf,
    selected: DeviceBuf,
    paging: Option<PagedIndex>,
}

struct PagedIndex {
    layer: u16,
    tail_counts: DeviceBuf,
    tail_start: Option<usize>,
}
pub struct Qwen4ExpState {
    kv_session: Option<Arc<u64>>,
    last_tail_warmup: Vec<(u16, u32)>,
    mixers: Vec<MixerState>,
    ple_conv: DeviceBuf,
    history: [i32; 2],
    position: usize,
    rope_delta: i32,
    max_ctx: usize,
    /// Worst-case committing steps guaranteed to fit in every Ark-GDN global KV pool without growth.
    ark_pool_safe_steps: usize,
    /// Monotonic counter incremented immediately whenever ANY Ark-GDN layer reallocates its KV pool.
    ark_pool_gen: u64,
}

impl MixerState {
    fn paging_mut(&mut self) -> Option<&mut PagedIndex> {
        match self {
            Self::Attn { index: Some(index), .. } => index.paging.as_mut(),
            _ => None,
        }
    }

    fn commit_kv(&mut self, kernels: &TieredKvKernels, s: &Stream, pos: usize, rows: usize) -> Result<()> {
        if let Self::Attn { kv, .. } = self {
            kv.on_kv_written(kernels, s, pos, rows)?;
            kv.maybe_evict(kernels, s, pos + rows)?;
        }
        Ok(())
    }

    fn commit_trunk_kv(&mut self, d: &Device, session: Option<u64>, pos: usize, rows: usize) -> Result<()> {
        if let Self::Attn { kv, ddr5_layer: Some(layer), .. } = self {
            kv.on_kv_written(&d.tkv, &d.s, pos, rows)?;
            if let Some((start, count, end)) = kv.pending_evict_range(pos + rows) {
                d.ddr5_kv.as_ref().expect("DDR5 KV pool").borrow_mut().evict_from_hot_ring(
                    &d.s,
                    *layer as usize,
                    kv.hot_k_ptr(),
                    kv.hot_v_ptr(),
                    kv.hot_cap,
                    start,
                    count / KV_BLOCK_TOKENS,
                )?;
                kv.advance_cold_end(end);
            }
            return Ok(());
        }
        if let Self::Attn { kv, index: Some(index), .. } = self && let Some(paging) = &index.paging {
            kv.on_kv_written(&d.tkv, &d.s, pos, rows)?;
            if let Some((start, count, end)) = kv.pending_evict_range(pos + rows) {
                d.kv_pool.as_ref().expect("paged KV pool").borrow_mut().ingest_evicted_f16_blocks(
                    &d.s, session.ok_or("no active paged KV session")?, paging.layer, kv.hot_k_ptr(), kv.hot_v_ptr(),
                    kv.hot_cap, start, count / KV_BLOCK_TOKENS, true,
                )?;
                kv.advance_cold_end(end);
            }
            return Ok(());
        }
        self.commit_kv(&d.tkv, &d.s, pos, rows)
    }
}

impl Qwen4ExpState {
    fn first_kv(&self) -> Option<&TieredKvLayer> {
        self.mixers.iter().find_map(|state| match state {
            MixerState::Attn { kv, .. } => Some(kv),
            _ => None,
        })
    }

    fn tile_rows(&self, pos: usize, rows: usize) -> usize {
        self.first_kv().and_then(|kv| kv.next_eviction_boundary(pos))
            .map_or(rows, |end| rows.min(end - pos))
    }

    fn commit_kv(&mut self, d: &Device, pos: usize, rows: usize) -> Result<()> {
        if self.first_kv().is_some_and(TieredKvLayer::has_eviction) {
            let session = self.kv_session.as_deref().copied();
            for mixer in &mut self.mixers {
                mixer.commit_trunk_kv(d, session, pos, rows)?;
            }
        }
        Ok(())
    }

    fn ensure_ark_pool_headroom(&mut self, d: &Device, extra_tokens: usize) -> Result<bool> {
        let Some(ark) = d.ark_gdn.as_deref() else {
            return Ok(false);
        };
        self.ensure_ark_pool_headroom_with(
            ark.params.kv_block_size,
            ark.params.nh_kv,
            extra_tokens,
            |_layer_idx, state, extra_blocks| Ok(state.ensure_pool_blocks(&d.ctx, &d.s, extra_blocks)?),
        )
    }

    fn ensure_ark_pool_headroom_with(
        &mut self,
        kv_block_size: usize,
        nh_kv: usize,
        extra_tokens: usize,
        mut grow_layer: impl FnMut(usize, &mut ArkGdnLayerState, usize) -> Result<bool>,
    ) -> Result<bool> {
        if extra_tokens == 0 || self.ark_pool_safe_steps >= extra_tokens {
            return Ok(false);
        }
        let target_steps = extra_tokens.max(512);
        let extra_blocks = ((target_steps + kv_block_size - 1) / kv_block_size + 1) * nh_kv;
        let mut grew = false;
        for mixer in &mut self.mixers {
            if let MixerState::ArkGdn { layer_idx, state, .. } = mixer
                && grow_layer(*layer_idx, state, extra_blocks)?
            {
                // Bump immediately before attempting the next layer so a later-layer OOM
                // always invalidates any cached CUDA graph holding the old buffer pointer.
                self.ark_pool_gen = self.ark_pool_gen.wrapping_add(1);
                grew = true;
            }
        }
        self.ark_pool_safe_steps = target_steps;
        Ok(grew)
    }

    fn start_prefill_tail(&mut self, model: &mut Qwen4ExpModel, prompt_len: usize) -> Result<()> {
        if self.kv_session.is_none() {
            return Ok(());
        }
        let trunk = self.mixers.iter_mut().map(|m| (m, prompt_len));
        let mtp = model.mtp.as_mut().and_then(|m| m.state_mut())
            .map(|m| (m, prompt_len.saturating_sub(1) + mtp::position_shift()));
        for (mixer, len) in trunk.chain(mtp) {
            if let Some(paging) = mixer.paging_mut() {
                paging.tail_start = (len > DENSE_LIMIT).then(|| len.saturating_sub(KV_TAIL_WINDOW));
                if paging.tail_start.is_some() {
                    model.dev.s.memset_d32_async(paging.tail_counts.ptr(), 0, paging.tail_counts.len() / 4)?;
                }
            }
        }
        Ok(())
    }

    fn clear_prefill_tail(&mut self, model: &mut Qwen4ExpModel) {
        let mtp = model.mtp.as_mut().and_then(|m| m.state_mut());
        for paging in self.mixers.iter_mut().chain(mtp).filter_map(MixerState::paging_mut) {
            paging.tail_start = None;
        }
    }

    fn finish_prefill_tail(&mut self, model: &mut Qwen4ExpModel) -> Result<()> {
        let Some(pool) = &model.dev.kv_pool else { return Ok(()) };
        let pool = pool.borrow();
        let max_blocks = pool.config().max_blocks_per_layer;
        let mut ranked = Vec::new();
        let mtp = model.mtp.as_mut().and_then(|m| m.state_mut());
        for paging in self.mixers.iter_mut().chain(mtp).filter_map(MixerState::paging_mut) {
            if paging.tail_start.take().is_some() {
                let counts = model.dev.read::<u32>(&paging.tail_counts)?;
                for (id, &hits) in counts[..max_blocks].iter().enumerate() {
                    if hits != 0 {
                        ranked.push((std::cmp::Reverse(counts[max_blocks + id]),
                            std::cmp::Reverse(hits), paging.layer, id as u32));
                    }
                }
            }
        }
        ranked.sort_unstable();
        let limit = (pool.config().pool_slots * 3 / 4).min(pool.config().n_layers * KV_TOP_K);
        self.last_tail_warmup = ranked.into_iter().take(limit)
            .map(|(_, _, layer, block)| (layer, block)).collect();
        Ok(())
    }

    fn write_graph_position(&self, s: &Stream, control: &DeviceBuf) -> Result<()> {
        s.memset_d32_async(control.ptr(), self.position as u32, 1)?;
        if let Some(kv) = self.first_kv().filter(|kv| kv.has_eviction()) {
            s.memset_d32_async(control.at(4), kv.cold_len() as u32, 1)?;
            s.memset_d32_async(control.at(8), kv.cold_end() as u32, 1)?;
            s.memset_d32_async(control.at(12), kv.cfg.n_sink as u32, 1)?;
        }
        s.memset_d32_async(control.at(20), self.rope_delta as u32, 1)?;
        Ok(())
    }
}

struct Loader<'a> {
    dims: Qwen4Dims,
    ctx: &'a Arc<CudaContext>,
    s: &'a Stream,
    st: &'a SafetensorsIndex,
    u: PinnedUploader,
    resident: usize,
}
impl Loader<'_> {
    fn tensor(&mut self, name: &str, shape: &[usize], dtype: &str) -> Result<DeviceBuf> {
        let loc = self.st.get(name)?;
        if loc.shape != shape || loc.dtype != dtype {
            return Err(format!("invalid {name}: {:?} {}", loc.shape, loc.dtype).into());
        }
        let buf = self.u.upload_tensor(self.ctx, self.s, self.st, name)?;
        self.resident += buf.len();
        Ok(buf)
    }
    fn floats(&mut self, name: &str, size: usize) -> Result<DeviceBuf> {
        if self.st.get(name)?.shape != [size] {
            return Err(format!("wrong size for {name}").into());
        }
        let buf = upload_f32_tensor(self.ctx, self.s, self.st, &mut self.u, name)?;
        self.resident += buf.len();
        Ok(buf)
    }
    fn dense(&mut self, name: &str, n: usize, k: usize) -> Result<Exl3Weight> {
        let w = upload_direct_exl3_weight(self.ctx, self.s, self.st, &mut self.u, name, n, k)?;
        if w.cb != Codebook::Mul1 {
            return Err(format!("expected mul1 for {name}").into());
        }
        self.resident += w.vram_bytes();
        Ok(w)
    }
    fn site(&mut self, name: &str, inject: bool) -> Result<HcSite> {
        let dims = self.dims;
        Ok(HcSite {
            weights: HcWeights::Half {
                down: self.tensor(&format!("{name}.input_mix_weight_down.weight"), &[dims.hc_lowrank, dims.hd], "F16")?,
                up: self.tensor(&format!("{name}.input_mix_weight_up.weight"), &[dims.hd, dims.hc_lowrank], "F16")?,
            },
            inject: if inject {
                Some(self.tensor(
                    &format!("{name}.block_inject_weight.weight"),
                    &[4, dims.hd],
                    "F16",
                )?)
            } else {
                None
            },
            norm: self.floats(&format!("{name}.hc_norm.weight"), dims.hd)?,
        })
    }
    fn layer(&mut self, i: usize) -> Result<Layer> {
        self.block_weights(&format!("{PREFIX}layers.{i}"), i % 4 == 3)
    }
    /// One decoder block's weights under `base` (QSA attention if `attn`, else GDN).
    fn block_weights(&mut self, base: &str, attn: bool) -> Result<Layer> {
        let dims = self.dims;
        let lin = format!("{base}.linear_attn");
        let att = format!("{base}.self_attn");
        let mlp = format!("{base}.mlp");
        let shared = format!("{mlp}.shared_expert");
        let mixer = if attn {
            let index = format!("{att}.indexer");
            Mixer::Attn(Attn {
                indexer: Indexer {
                    projection: self.dense(&format!("{index}.index_qk_proj"), 640, dims.d)?,
                    query_norm: self.floats(&format!("{index}.q_layernorm.weight"), 128)?,
                    key_norm: self.floats(&format!("{index}.k_layernorm.weight"), 128)?,
                },
                q: self.dense(&format!("{att}.q_proj"), dims.qg_dim, dims.d)?,
                k: self.dense(&format!("{att}.k_proj"), 512, dims.d)?,
                v: self.dense(&format!("{att}.v_proj"), 512, dims.d)?,
                qn: self.tensor(&format!("{att}.q_norm.weight"), &[256], "BF16")?,
                kn: self.tensor(&format!("{att}.k_norm.weight"), &[256], "BF16")?,
                out: self.dense(&format!("{att}.o_proj"), dims.d, dims.q_dim)?,
                lora: None,
            })
        } else {
            Mixer::Gdn(Gdn {
                qkv: self.dense(&format!("{lin}.in_proj_qkv"), dims.hd, dims.d)?,
                z: self.dense(&format!("{lin}.in_proj_z"), dims.gdn_v_dim, dims.d)?,
                a: self.tensor(&format!("{lin}.in_proj_a.weight"), &[dims.gdn_v_heads, dims.d], "F16")?,
                b: self.tensor(&format!("{lin}.in_proj_b.weight"), &[dims.gdn_v_heads, dims.d], "F16")?,
                conv: self.tensor(&format!("{lin}.conv1d.weight"), &[dims.hd, 1, 4], "BF16")?,
                a_log: self.floats(&format!("{lin}.A_log"), dims.gdn_v_heads)?,
                dt: self.floats(&format!("{lin}.dt_bias"), dims.gdn_v_heads)?,
                norm: self.tensor(&format!("{lin}.norm.weight"), &[128], "BF16")?,
                out: self.dense(&format!("{lin}.out_proj"), dims.d, dims.gdn_v_dim)?,
            })
        };
        Ok(Layer {
            mixer,
            attn_site: self.site(&format!("{base}.attn_hyper_connection"), true)?,
            mlp_site: self.site(&format!("{base}.mlp_hyper_connection"), true)?,
            moe: Moe {
                router: self.tensor(&format!("{mlp}.gate.weight"), &[dims.num_experts, dims.d], "F16")?,
                sg: self.tensor(&format!("{mlp}.shared_expert_gate.weight"), &[1, dims.d], "F16")?,
                gate: self.dense(&format!("{shared}.gate_proj"), dims.shared_inter, dims.d)?,
                up: self.dense(&format!("{shared}.up_proj"), dims.shared_inter, dims.d)?,
                down: self.dense(&format!("{shared}.down_proj"), dims.d, dims.shared_inter)?,
            },
        })
    }
}

// Device readbacks use only scalar types for which every bit pattern is valid.
trait DeviceScalar: Copy + Default {}
impl DeviceScalar for f32 {}
impl DeviceScalar for i32 {}
impl DeviceScalar for u32 {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TapSource {
    NextAttnMix,
    CompletedHcMean,
}

impl TapSource {
    pub(super) fn for_arch(arch: ModelArch) -> Self {
        match arch {
            ModelArch::Qwen4Moe => Self::NextAttnMix,
            ModelArch::Qwen4Exp => Self::CompletedHcMean,
            _ => unreachable!("DFlash tap source is only defined here for Qwen4 models"),
        }
    }

    pub(super) fn fingerprint_tag(self) -> u8 {
        match self {
            Self::NextAttnMix => 0,
            Self::CompletedHcMean => 1,
        }
    }

    fn capture_layer(self, target_layer: usize) -> Option<usize> {
        match self {
            Self::NextAttnMix => target_layer.checked_add(1),
            Self::CompletedHcMean => Some(target_layer),
        }
    }

    fn kernel_mode(self) -> i32 {
        match self {
            Self::NextAttnMix => 0,
            Self::CompletedHcMean => 1,
        }
    }
}

struct DFlashTaps {
    layers: Vec<usize>,
    source: TapSource,
}

impl DFlashTaps {
    fn new(layers: Vec<usize>, source: TapSource, depth: usize) -> Result<Self> {
        for (i, &layer) in layers.iter().enumerate() {
            if !source.capture_layer(layer).is_some_and(|l| l < depth) {
                return Err(format!(
                    "drafter target_layer_id={layer} out of range for depth={depth} ({source:?})"
                ).into());
            }
            if layers[..i].contains(&layer) {
                return Err(format!("drafter target_layer_ids contains duplicate layer {layer}").into());
            }
        }
        Ok(Self { layers, source })
    }
}

/// Active DFlash2 capture destination and per-layer slots in checkpoint order.
pub(super) struct TapCapture {
    dst: CuDevicePtr,
    n_taps: usize,
    source: TapSource,
    slots: Vec<Option<usize>>,
}

impl TapCapture {
    fn new(dst: CuDevicePtr, taps: &DFlashTaps, num_layers: usize) -> Self {
        let mut slots = vec![None; num_layers];
        for (slot, &tid) in taps.layers.iter().enumerate() {
            let layer = taps.source.capture_layer(tid).expect("validated tap layer");
            slots[layer] = Some(slot);
        }
        Self {
            dst,
            n_taps: taps.layers.len(),
            source: taps.source,
            slots,
        }
    }

    fn slot(&self, source: TapSource, layer_idx: usize) -> Option<usize> {
        if self.source != source {
            return None;
        }
        self.slots.get(layer_idx).copied().flatten()
    }
}

#[cfg(test)]
mod tap_tests {
    use super::*;

    #[test]
    fn tap_source_and_slots_match_the_checkpoint_architecture() {
        let cases = [
            (ModelArch::Qwen4Moe, TapSource::NextAttnMix, [None, None, Some(1), Some(0)]),
            (ModelArch::Qwen4Exp, TapSource::CompletedHcMean, [None, Some(1), Some(0), None]),
        ];
        for (arch, source, slots) in cases {
            assert_eq!(TapSource::for_arch(arch), source);
            let taps = DFlashTaps::new(vec![2, 1], source, 4).unwrap();
            let capture = TapCapture::new(0, &taps, 4);
            assert_eq!(capture.n_taps, 2);
            for (layer, slot) in slots.into_iter().enumerate() {
                assert_eq!(capture.slot(source, layer), slot);
                let other = match source {
                    TapSource::NextAttnMix => TapSource::CompletedHcMean,
                    TapSource::CompletedHcMean => TapSource::NextAttnMix,
                };
                assert_eq!(capture.slot(other, layer), None);
            }
        }
    }

    #[test]
    fn tap_bounds_allow_the_last_layer_only_for_completed_outputs() {
        let completed = TapSource::CompletedHcMean;
        let next_attn = TapSource::NextAttnMix;
        assert!(DFlashTaps::new(vec![47], completed, 48).is_ok());
        assert!(DFlashTaps::new(vec![48], completed, 48).is_err());
        assert!(DFlashTaps::new(vec![46], next_attn, 48).is_ok());
        assert!(DFlashTaps::new(vec![47], next_attn, 48).is_err());
        assert!(DFlashTaps::new(vec![usize::MAX], next_attn, 48).is_err());
        assert!(DFlashTaps::new(vec![5, 5], completed, 48).is_err());
    }
}

/// Device pointers filled during `VerifyGraph::capture` so partial MTP acceptance can replay
/// only the 36 GDN + 1 PLE recurrent updates instead of re-running all 48 layers of the trunk.
pub(super) struct ReplayCapture {
    pub ple_norm: CuDevicePtr,
    pub gdn_raw: Vec<CuDevicePtr>,
    pub gdn_cv: Vec<CuDevicePtr>,
    pub gdn_a: Vec<CuDevicePtr>,
    pub gdn_b: Vec<CuDevicePtr>,
    pub gdn_cursor: usize,
}

/// RAII guard restoring `Device::mrope_pos` to zero on scope exit (including early error returns).
pub(super) struct MropeGuard<'a>(&'a std::cell::Cell<CuDevicePtr>);
impl<'a> MropeGuard<'a> {
    pub(super) fn set(cell: &'a std::cell::Cell<CuDevicePtr>, ptr: CuDevicePtr) -> Self {
        cell.set(ptr);
        Self(cell)
    }
}
impl Drop for MropeGuard<'_> {
    fn drop(&mut self) {
        self.0.set(0);
    }
}

struct ArkGdnRuntime {
    ops: ArkGdnOps,
    params: ArkGdnParams,
    /// Indexed by trunk `attn_idx` (`0..depth/4`): `Some(w)` on adapted layers, `None` on kept Readers.
    weights: Vec<Option<ArkGdnLayerWeights>>,
    /// Global decoder layer indices kept as uncompressed Reader attention layers.
    keep_reader_layers: Vec<usize>,
    scratch: ArkGdnScratch,
    threshold_scale: f32,
    adapter_digest: u64,
    initial_blocks: usize,
    weights_bytes: usize,
    desc: String,
}

struct Device {
    reap_trace_dir: Option<PathBuf>,
    kv_pool: Option<RefCell<GlobalSparseKvPool>>,
    ddr5_kv: Option<RefCell<Ddr5KvPool>>,
    // Weak owners let snapshots retire on eviction without doing I/O in Drop.
    kv_sessions: RefCell<Vec<(u64, Weak<u64>)>>,
    tkv: TieredKvKernels,
    dims: Qwen4Dims,
    // Nonzero only while recording graph kernels that read the current decode position.
    decode_position: CuDevicePtr,
    /// Nonzero only during a multimodal prefill tile (`[rows, 3]` i32 `(t, h, w)` device buffer).
    mrope_pos: std::cell::Cell<CuDevicePtr>,
    /// 1D RoPE delta applied to eager attention (`decode_position == 0` and `mrope_pos == 0`).
    rope_delta: std::cell::Cell<i32>,
    /// Zeroed u32 that `q4_route_one` launches on `s` share (each leaves it at zero).
    route_counter: DeviceBuf,
    /// Optional `[depth, num_experts]` u8 live-expert mask uploaded when a REAP-pruned pack is loaded.
    live_masks: Option<DeviceBuf>,
    /// Index rotary frequency table for the decode-path index kernels.
    index_freqs: DeviceBuf,
    /// Zeroed per-key-head counters that `q4_gdn_conv_step` launches share (each leaves them at zero).
    gdn_done: DeviceBuf,
    ctx: Arc<CudaContext>,
    s: Stream,
    q: Qwen35Ops,
    op: Qwen4ExpOps,
    dense: Exl3DenseKernels,
    ds: Exl3DenseScratch,
    linear: LinearKernels,
    experts: Exl3MoeKernels,
    es: Exl3MoeScratch,
    remap: RouterRemapKernels,
    dice: DiceOpsKernels,
    scratch: Scratch,
    /// FP16 expansions of the two most recent INT8 sites used with more than one row,
    /// keyed by site address, so a prefill layer expands each site once for all tiles.
    hc_expanded: RefCell<Vec<(usize, Temporary, Temporary)>>,
    /// Set during speculative verify forwards: INT8 hyper-connection sites with up to
    /// `EXACT_ROWS` rows run the one-row kernels per row, so each row matches decode bit for bit.
    exact_rows: std::cell::Cell<bool>,
    /// Active only during `VerifyGraph::capture` to tee GDN/PLE inputs into replay buffers.
    replay_capture: RefCell<Option<ReplayCapture>>,
    /// Active during DFlash2 prefill, eager verify, and graph capture to tee target layer taps.
    tap_capture: RefCell<Option<TapCapture>>,
    /// Dedicated fixed-address scratch for runtime PEFT LoRA intermediate `[rows, max_rank]` F32
    /// so CUDA graphs never depend on `Scratch::for_graph` having a rank-specific byte size.
    lora_mid: Option<DeviceBuf>,
    /// Optional Block-Exit Ark-GDN runtime replacing QSA on all full-attention trunk layers.
    ark_gdn: Option<Box<ArkGdnRuntime>>,
    /// True during multi-row speculative verify so Ark-GDN runs read-only and stages `verify` bufs.
    ark_verify_mode: std::cell::Cell<bool>,
    /// True while capturing a short-context (`pos + 1 <= min_evict_pos`) 1-token Ark-GDN decode graph.
    ark_short_ctx_capture: std::cell::Cell<bool>,
    /// True during HybridSpec `VerifyGraph::capture` so GDN runs read-only (zero 115 MiB snapshot DtoD).
    gdn_readonly_verify: std::cell::Cell<bool>,
}

/// Widest verify forward whose INT8 hyper-connection sites run per row (see `Device::exact_rows`).
const EXACT_ROWS: usize = 8;
pub struct Qwen4ExpModel {
    tiered_kv: TieredKvConfig,
    compact: CompactMoe,
    cfg: Qwen4ExpConfig,
    dev: Device,
    embed: EmbedTable,
    layers: Vec<Layer>,
    ple: Ple,
    store: NgramStore,
    moe: MoeRuntime,
    final_site: HcSite,
    head: Exl3Weight,
    mtp: Option<mtp::MtpHead>,
    dflash_taps: Option<DFlashTaps>,
    dense_bytes: usize,
    mtp_bytes: usize,
    prewarm_loaded: usize,
    prewarm_ram_loaded: usize,
    prewarm_secs: f64,
    /// Pinned landing buffer and completion event for the prefill route read (see `overlap`).
    route_host: Option<(PinnedHostBuf, Event)>,
    /// Side stream, pinned staging and completion event for the early n-gram upload.
    ple_side: Option<(Stream, PinnedHostBuf, Event)>,
    /// File metadata captured when the expert pool opened, for TOCTOU-checked prefix cache keys.
    pack_meta: Option<std::fs::Metadata>,
    /// Pre-load safetensors shard metadata digest captured before the first tensor read.
    shards_meta_digest: u64,
    /// Pre-load `model.safetensors.index.json` digest captured before loading dense weights.
    index_digest: Option<u64>,
    /// Content digest of the loaded PEFT LoRA adapter (included in disk prefix-cache fingerprints).
    lora_digest: Option<u64>,
    /// Short label for the active PEFT LoRA adapter (for startup logs and `decode_settings`).
    lora_label: Option<String>,
    /// Number of loaded LoRA `(A, B)` pairs and their total GPU VRAM footprint.
    lora_pairs: usize,
    lora_bytes: usize,
    /// Active REAP calibration profile & lazy per-tile device accumulators (`(reap_sq, reap_max_ord)`).
    reap_profile: Option<m3tis_format::reap::ReapProfile>,
    reap_bufs: Option<(DeviceBuf, DeviceBuf)>,
}
impl Qwen4ExpModel {
    fn load(
        ctx: &Arc<CudaContext>,
        dir: &Path,
        pack: &Path,
        opts: &LoadOptions,
        depth: Option<usize>,
    ) -> Result<(Self, Qwen4ExpState, Option<crate::vision::VisionSpec>, Option<DFlashGenDrafter>)> {
        let hash_bytes = |raw: &[u8]| -> u64 {
            let mut h = crate::prefix_disk::StreamingHasher::new();
            h.update(raw);
            h.finish()
        };
        // Read config.json once and reuse the exact buffer for config parsing, vision detection,
        // and cache fingerprinting so no rollback window can feed different bytes to validation.
        let cfg_raw = std::fs::read(dir.join("config.json"))?;
        let mut cfg = Qwen4ExpConfig::from_bytes(&cfg_raw)?;
        let (active_top_k, norm_k) =
            crate::engine::resolve_moe_routing(cfg.dims.k_train, cfg.dims.num_experts, opts)?;
        cfg.dims.top_k = active_top_k;
        cfg.dims.norm_k = norm_k;
        let dims = cfg.dims;
        if !dims.uses_default_routing() {
            eprintln!(
                "[{}] MoE routing override: top_k={}/{} (norm_calibration={})",
                dims.arch.as_str(),
                dims.top_k,
                dims.k_train,
                opts.moe_topk_norm_calibration.as_str()
            );
        }
        let depth = depth.unwrap_or(cfg.num_layers);
        if depth == 0 || depth > cfg.num_layers {
            return Err("invalid Qwen4 trunk depth".into());
        }
        let st = SafetensorsIndex::open_dir(dir)?;
        // Pin checkpoint shard and index bytes before the first tensor read (embed/ngram/dense/scales).
        let st_meta_pre = st.shards_meta_digest()?;
        let idx_raw = pack_identity::read_index_bytes(dir)?;
        let idx_digest = idx_raw.as_deref().map(hash_bytes);
        let verify_unchanged = || -> Result<()> {
            let cur_idx_digest = pack_identity::read_index_bytes(dir)?.as_deref().map(hash_bytes);
            let cur_cfg_digest = hash_bytes(&std::fs::read(dir.join("config.json"))?);
            if st.shards_meta_digest()? != st_meta_pre
                || cur_idx_digest != idx_digest
                || cur_cfg_digest != cfg.config_digest
            {
                return Err(format!(
                    "checkpoint files in {} changed while loading",
                    dir.display()
                )
                .into());
            }
            Ok(())
        };
        // Tie the pack to the checkpoint's expert scales using the exact same index buffer.
        let catalog = m3tis_format::PackCatalog::open_exl3(pack).map_err(|e| format!("{}: {e}", pack.display()))?;
        let block_map = pack_identity::check_with_index_bytes(dir, &st, &catalog, pack, idx_raw.as_deref(), dims)?;
        let mut dims = dims;
        // The scale cache and the prefix cache both depend on the specific kept blocks.
        let mut cache_digest = idx_digest;
        if let Some(map) = &block_map {
            dims = dims.with_routed_inter(map.kept_inter);
            cfg.dims = dims;
            cache_digest = idx_digest.map(|id| {
                let mut bytes = id.to_le_bytes().to_vec();
                bytes.extend(map.masks.iter().flat_map(|m| m.to_le_bytes()));
                hash_bytes(&bytes)
            });
        }
        let catalog_bytes = catalog.file_bytes;
        let live_mask_host = catalog.has_pruned().then(|| {
            let n = depth * dims.num_experts;
            let mut m = vec![1u8; n];
            for (k, entry) in catalog.entries.iter().take(n).enumerate() {
                if entry.is_pruned() {
                    m[k] = 0;
                }
            }
            m
        });
        drop(catalog);
        // Detect vision from the already-parsed config buffer and open shard index (zero path reopens).
        let vision = crate::vision::detect_vision_spec_from_loaded(dir, &cfg_raw, &st)?;
        let t_load0 = Instant::now();
        let timing = std::env::var_os("M3TIS_QWEN4_LOAD_TIMING").is_some();
        let s = ctx.stream()?;
        // Load & validate any PEFT LoRA early (before kv_pool / expert-budget sizing) so
        // bad adapters fail immediately and VRAM budgeting accounts for the LoRA buffers.
        let loaded_lora = match opts.lora_dir.as_deref() {
            Some(lora_dir) => Some(load_qwen4_attn_loras(ctx, &s, lora_dir, depth, dims)?),
            None => None,
        };
        let embed = EmbedTable::load(&st, PREFIX, VOCAB, dims.d)?;
        let store = NgramStore::open(&st, dir, cfg.eos, dims)?;
        if timing {
            eprintln!("[load-timing] embed+ngram: {:.2}s", t_load0.elapsed().as_secs_f64());
        }
        let t_dev = Instant::now();
        let int8 = hc_int8();
        let dflash_dir = if opts.disable_drafter {
            None
        } else {
            opts.drafter_dir.as_deref().filter(|d| is_dflash_dir(d))
        };
        let with_mtp = !opts.disable_drafter && dflash_dir.is_none() && mtp_enabled();
        let wgt_store = weight_cache::open_store(
            dims,
            cfg.config_digest,
            cache_digest,
            st_meta_pre,
            depth,
            int8,
            with_mtp,
            opts.weight_cache_dir.as_deref(),
            opts.weight_cache_max_gib,
        );
        let expert_rows = opts.prefill_batch.clamp(CHUNK, EXPERT_ROWS);
        let compact = CompactMoe::new(ctx, dims, expert_rows)?;
        let route_counter = ctx.alloc_device(4)?;
        s.memset_d32_async(route_counter.ptr(), 0, 1)?;
        let op = Qwen4ExpOps::load_for_dim_with_top_k(ctx, dims.d, dims.top_k)?;
        let index_freqs = ctx.alloc_device(32 * 4)?;
        op.index_freqs(&s, index_freqs.ptr())?;
        let gdn_done = ctx.alloc_device(16 * 4)?;
        s.memset_d32_async(gdn_done.ptr(), 0, 16)?;
        let tiered_kv = opts.tiered_kv.with_fp16().with_min_hot_window(2048);
        let ark_gdn: Option<Box<ArkGdnRuntime>> = match opts.ark_gdn_dir.as_deref() {
            Some(ark_dir) => {
                if opts.kv_offload_mib > 0 {
                    return Err("--ark-gdn cannot be combined with --kv-offload-mib on qwen4_exp".into());
                }
                let ad = ArkGdnAdapter::open(ark_dir)?;
                let adapter_digest = {
                    let mut h = crate::prefix_disk::StreamingHasher::new();
                    h.update(b"M3TIS_ARK_GDN_ADAPTER_V1");
                    let cfg_d = crate::prefix_disk::digest_file_full(&ark_dir.join("adapter_config.json"))?;
                    let w_d = crate::prefix_disk::digest_file_full(&ark_dir.join("ark_gdn_adapter.safetensors"))?;
                    h.update(&cfg_d.to_le_bytes());
                    h.update(&w_d.to_le_bytes());
                    h.finish()
                };
                let full_attn_mask: Vec<bool> = (0..cfg.num_layers).map(|i| (i + 1) % 4 == 0).collect();
                ad.validate_against_qwen4_model(
                    cfg.num_layers,
                    dims.d,
                    dims.attn_heads,
                    2,
                    256,
                    64,
                    VOCAB,
                    4,
                    &full_attn_mask,
                )?;
                crate::engine::validate_ark_gdn_kernel_limits(&ad.config)?;
                let ops = ArkGdnOps::load(ctx)?;
                let ac = &ad.config;
                let params = ArkGdnParams {
                    hidden_size: dims.d,
                    nh_q: dims.attn_heads,
                    nh_kv: 2,
                    head_dim: 256,
                    sink_tokens: ac.sink_tokens,
                    local_window: ac.local_window,
                    block_span: ac.block_span,
                    kv_block_size: ac.kv_block_size,
                    r_q: ac.gdn_q_lora_rank,
                    r_k: ac.gdn_k_lora_rank,
                    r_v: ac.gdn_v_lora_rank,
                    rope_theta: 1e7,
                    rope_linear_factor: ac.rope_linear_factor,
                    rms_norm_eps: 1e-6,
                    attn_scale: ac.attn_scale.unwrap_or(1.0 / 16.0),
                    qk_norm: true,
                    add_one_norm: true,
                    router_sem_zscore: ac.router_sem_zscore,
                    router_sem_scale: ac.router_sem_scale,
                    router_hnov_scale: ac.router_hnov_scale,
                    rotary_dim: 64,
                    attn_output_gate: true,
                    mrope_h: 11,
                    mrope_w: 10,
                    min_evict_pos: opts.ark_gdn_min_evict_pos,
                    router_mlp_rank: ac.router_mlp_rank,
                    router_prior_count: ac.router_prior_count,
                    router_block_carry: ac.router_block_carry,
                    allow_neg_eigval: ac.allow_neg_eigval,
                };
                let mut weights: Vec<Option<ArkGdnLayerWeights>> = Vec::with_capacity(depth / 4);
                let mut keep_reader_layers: Vec<usize> = Vec::new();
                let mut weights_bytes = 0usize;
                for i in 0..depth {
                    if (i + 1) % 4 == 0 {
                        if ac.is_layer_adapted(i) {
                            let lt = ad.read_layer(i)?;
                            let w = ArkGdnLayerWeights::upload_v5(
                                ctx,
                                &s,
                                &lt.q_rec_lora_a_bf16,
                                &lt.q_rec_lora_b_t_bf16,
                                &lt.k_rec_lora_a_bf16,
                                &lt.k_rec_lora_b_t_bf16,
                                &lt.v_rec_lora_a_bf16,
                                &lt.v_rec_lora_b_t_bf16,
                                lt.q_norm_rec_bf16.as_deref(),
                                lt.k_norm_rec_bf16.as_deref(),
                                &lt.a_proj_bf16,
                                &lt.a_log_f32,
                                &lt.dt_bias_f32,
                                &lt.b_proj_bf16,
                                &lt.b_proj_bias_f32,
                                &lt.gdn_scale_f32,
                                &lt.router_proj_bf16,
                                &lt.router_proj_bias_f32,
                                &lt.router_stat_weights_f32,
                                &lt.router_threshold_f32,
                                &lt.mass_proj_bf16,
                                &lt.mass_proj_bias_f32,
                                &lt.raw_mass_scale_f32,
                                lt.router_mlp_a_bf16.as_deref(),
                                lt.router_mlp_b_bf16.as_deref(),
                                lt.router_blk_prior_mean_f32.as_deref(),
                                lt.router_blk_prior_std_f32.as_deref(),
                            )?;
                            weights_bytes += w.vram_bytes();
                            weights.push(Some(w));
                        } else {
                            weights.push(None);
                            keep_reader_layers.push(i);
                        }
                    }
                }
                let adapted_cnt = weights.iter().flatten().count();
                let total_full = weights.len();
                let max_chunk = expert_rows.min(MIXER_ROWS).max(MAX_VERIFY_GRAPH_ROWS);
                let scratch = ArkGdnScratch::new(ctx, &params, max_chunk)?;
                let scale = opts.ark_gdn_threshold_scale.clamp(0.5, 2.0);
                let est_frac = ((ac.target_global_kv_budget / scale) * 1.5).clamp(0.20, 0.40);
                let min_keep = params.min_evict_pos.min(opts.max_ctx);
                let est_toks = (((opts.max_ctx as f32) * est_frac).ceil() as usize).max(min_keep);
                let max_blocks_per_head = (opts.max_ctx + params.kv_block_size - 1) / params.kv_block_size;
                let blocks_per_head = ((est_toks + params.kv_block_size - 1) / params.kv_block_size)
                    .min(max_blocks_per_head);
                let initial_blocks = (blocks_per_head * params.nh_kv).max(params.nh_kv * 4);
                let readers_desc = if keep_reader_layers.is_empty() {
                    String::new()
                } else {
                    format!(" readers={keep_reader_layers:?}")
                };
                let desc = format!(
                    "on ({adapted_cnt}/{total_full}L{readers_desc} S={} W={} span={} thr={:.2} min_evict={} sem={}/hnov={:.2})",
                    params.sink_tokens,
                    params.local_window,
                    params.block_span,
                    opts.ark_gdn_threshold_scale,
                    params.min_evict_pos,
                    if params.router_sem_zscore { "zscore" } else { "tanh" },
                    params.router_hnov_scale,
                );
                eprintln!(
                    "[{}] Block-Exit Ark-GDN active on {adapted_cnt}/{total_full} full-attn layers{readers_desc} (adapter {:.1} MiB, S={} W={} span={} bs={}, thr_scale={:.2}, min_evict={}, sem={}/hnov={:.2}, init_pool={} blks/layer)",
                    dims.arch.as_str(),
                    weights_bytes as f64 / (1024.0 * 1024.0),
                    params.sink_tokens,
                    params.local_window,
                    params.block_span,
                    params.kv_block_size,
                    opts.ark_gdn_threshold_scale,
                    params.min_evict_pos,
                    if params.router_sem_zscore { "zscore" } else { "tanh" },
                    params.router_hnov_scale,
                    initial_blocks,
                );
                Some(Box::new(ArkGdnRuntime {
                    ops,
                    params,
                    weights,
                    keep_reader_layers,
                    scratch,
                    threshold_scale: opts.ark_gdn_threshold_scale,
                    adapter_digest,
                    initial_blocks,
                    weights_bytes,
                    desc,
                }))
            }
            None => None,
        };
        // The checkpoint already validated the GDN/GDN/GDN/QSA layer layout.
        // Allocate the pool before either expert-budget path reads free VRAM.
        let kv_pool = if ark_gdn.is_some() {
            None
        } else {
            open_kv_pool(ctx, opts, depth / 4 + usize::from(with_mtp))?
        };
        let ddr5_kv = open_ddr5_kv(ctx, opts, tiered_kv, depth / 4 + usize::from(with_mtp))?;
        let mtp_layer = (kv_pool.is_some() || ddr5_kv.is_some()).then_some((depth / 4) as u16);
        if let Some(pool) = &kv_pool {
            eprintln!("[load {}] kv_offload={} MiB ({} slots)", dims.arch.as_str(),
                opts.kv_offload_mib, pool.borrow().config().pool_slots);
        } else if let Some(pool) = &ddr5_kv {
            let p = pool.borrow();
            eprintln!(
                "[tiered-kv] ddr5 FP16 (0 MiB cold VRAM, {} CPU AVX2 threads, sinks={} hot_window={} flush_block={}, stage={:.1} MiB VRAM)",
                p.num_threads(),
                tiered_kv.n_sink,
                tiered_kv.hot_window,
                tiered_kv.flush_block,
                p.vram_bytes() as f64 / (1024.0 * 1024.0),
            );
        } else if (ark_gdn.is_none()
            || ark_gdn
                .as_deref()
                .is_some_and(|a| !a.keep_reader_layers.is_empty()))
            && tiered_kv.is_active_for(opts.max_ctx)
        {
            let scope = if let Some(a) = ark_gdn.as_deref() {
                format!(" on {} kept-Reader layer(s)", a.keep_reader_layers.len())
            } else {
                String::new()
            };
            eprintln!("[tiered-kv] {} FP16{scope} sinks={} hot_window={} flush_block={}",
                tiered_kv.cold_fmt.as_str(), tiered_kv.n_sink, tiered_kv.hot_window, tiered_kv.flush_block);
        }
        let lora_mid = match loaded_lora.as_ref() {
            Some(ll) => {
                let max_r = expert_rows.min(MIXER_ROWS).max(MAX_VERIFY_GRAPH_ROWS);
                Some(ctx.alloc_device(max_r * ll.max_rank * 4)?)
            }
            None => None,
        };
        let live_masks = match live_mask_host {
            Some(mask) => {
                let buf = ctx.alloc_device(mask.len())?;
                unsafe { s.htod_async(buf.ptr(), mask.as_ptr(), mask.len())?; }
                s.synchronize()?;
                Some(buf)
            }
            None => None,
        };
        let dev = Device {
            reap_trace_dir: None,
            kv_pool,
            ddr5_kv,
            kv_sessions: RefCell::new(Vec::new()),
            tkv: TieredKvKernels::load(ctx)?,
            dims,
            decode_position: 0,
            mrope_pos: std::cell::Cell::new(0),
            rope_delta: std::cell::Cell::new(0),
            route_counter,
            live_masks,
            index_freqs,
            gdn_done,
            q: Qwen35Ops::load_fp16_attention_heads(ctx, dims.attn_heads)?,
            op,
            dense: Exl3DenseKernels::load(ctx)?,
            ds: Exl3DenseScratch::alloc(ctx, expert_rows.min(MIXER_ROWS), dims.q_dim.max(dims.gdn_v_dim))?,
            linear: LinearKernels::load(ctx)?,
            experts: Exl3MoeKernels::load(ctx)?,
            // Routed tiles outside the compact path have at most MIXER_ROWS rows.
            // The optional MTP head reuses this scratch for its own unsliced experts.
            es: Exl3MoeScratch::alloc(ctx, expert_rows.min(MIXER_ROWS), dims.top_k, dims.d,
                if with_mtp { dims.shared_inter } else { dims.moe_inter }, 16)?,
            remap: RouterRemapKernels::load(ctx)?,
            dice: DiceOpsKernels::load(ctx)?,
            scratch: Scratch::default(),
            hc_expanded: RefCell::new(Vec::new()),
            exact_rows: std::cell::Cell::new(false),
            replay_capture: RefCell::new(None),
            tap_capture: RefCell::new(None),
            lora_mid,
            ark_gdn,
            ark_verify_mode: std::cell::Cell::new(false),
            ark_short_ctx_capture: std::cell::Cell::new(false),
            gdn_readonly_verify: std::cell::Cell::new(false),
            ctx: ctx.clone(),
            s,
        };
        if timing {
            eprintln!("[load-timing] cuda_modules+scratch: {:.2}s", t_dev.elapsed().as_secs_f64());
        }

        // Load optional external DFlash / DFlash2 drafter BEFORE TieredExpertPool so expert VRAM
        // budgeting automatically accounts for the drafter's weights and KV rings.
        let drafter = match dflash_dir {
            Some(dr_dir) => {
                let mut dr = DFlashGenDrafter::load(
                    ctx,
                    &dev.s,
                    &dev.linear,
                    dr_dir,
                    opts.pack_drafter_q4,
                    opts.pack_drafter_q3,
                    opts.max_ctx,
                    CHUNK,
                    opts.weight_cache_dir.as_deref(),
                    opts.weight_cache_max_gib,
                )?;
                if dr.cfg.hidden_size != dims.d {
                    return Err(format!(
                        "drafter hidden_size={} does not match target hidden_size={}",
                        dr.cfg.hidden_size, dims.d
                    )
                    .into());
                }
                if dr.cfg.vocab_size != VOCAB {
                    return Err(format!(
                        "drafter vocab_size={} does not match target vocab_size={VOCAB}",
                        dr.cfg.vocab_size
                    )
                    .into());
                }
                dr.set_valid_vocab_size(VOCAB);
                Some(dr)
            }
            None => None,
        };
        let dflash_taps = drafter.as_ref().map(|d| {
            DFlashTaps::new(d.cfg.target_layer_ids.clone(), TapSource::for_arch(dims.arch), depth)
        }).transpose()?;

        let open_pool_and_scales = || -> Result<(TieredExpertPool, Option<std::fs::Metadata>, Exl3ScaleBank)> {
            let t_pool = Instant::now();
            let vram_gib = match opts.vram_gib {
                Some(explicit) if dev.kv_pool.is_none() => explicit,
                requested => {
                    let (free, _) = ctx.mem_info()?;
                    // Dense weights, CUDA modules, operator scratch and KV already exist. Leave
                    // 1.5 GiB for the desktop plus the activation tiles, scales and slot tables.
                    let batch = opts.prefill_batch.clamp(CHUNK, PREFILL_BATCH).min(opts.max_ctx);
                    let available = free.saturating_sub(VRAM_HEADROOM + batch * ((dims.hd + dims.d) * 4 + 136));
                    // Per expert: scale bytes plus pointers. Budget against the smaller trellis.
                    let gib = available as f64 / (1u64 << 30) as f64 / 1.013;
                    if gib < 2.0 {
                        return Err("insufficient free VRAM for Qwen4 expert slabs and desktop headroom".into());
                    }
                    requested.map_or(gib, |limit| limit.min(gib))
                }
            };
            let pool = TieredExpertPool::open_layer_lru_with_io_priority(
                ctx,
                pack,
                vram_gib,
                opts.ram_gib,
                opts.ram_policy,
                opts.sqpoll,
                dims.top_k,
                dev.kv_pool.is_some(),
            )?;
            pool.catalog.require_exl3()?;
            if let Some(map) = &block_map {
                map.validate_pack(&pool.catalog, dims.d, dims.shared_inter)?;
            }
            let pack_meta = std::fs::metadata(format!("/proc/self/fd/{}", pool.pack_fd())).ok();
            if pool.catalog.file_bytes != catalog_bytes {
                return Err(format!("{} changed while loading", pack.display()).into());
            }
            let scales = Exl3ScaleBank::alloc(ctx, depth * dims.num_experts, pool.vram_slots(), dims.d, dims.moe_inter)?;
            if timing {
                eprintln!("[load-timing] open_pool_and_scales: {:.2}s", t_pool.elapsed().as_secs_f64());
            }
            Ok((pool, pack_meta, scales))
        };

        let warm_loaded = if let Some(ref store) = wgt_store {
            match store.open_reader(ctx) {
                Ok(Some(mut reader)) => {
                    let flen = reader.file_len();
                    let (rdev, rino) = reader.file_identity();
                    let warm_res = (|| -> Result<_> {
                        let t_d = Instant::now();
                        let mut dense = weight_cache::read_dense(&mut reader, &dev, depth, int8, with_mtp)?;
                        let dense_secs = t_d.elapsed().as_secs_f64();
                        if let Some(m) = &mut dense.mtp {
                            m.finish(&dev, opts.max_ctx, tiered_kv, mtp_layer)?;
                            dense.mtp_bytes += m.extra_weight_bytes();
                        }
                        let state = Self::allocate_state(&dev, &dense.layers, cfg.eos, opts.max_ctx, tiered_kv)?;
                        let (pool, pack_meta, mut scales) = open_pool_and_scales()?;
                        let t_sc = Instant::now();
                        weight_cache::read_scales(&mut reader, &mut scales)?;
                        reader.finish_verify(&dev.s)?;
                        let scales_secs = t_sc.elapsed().as_secs_f64();
                        Ok((dense, state, pool, pack_meta, scales, dense_secs + scales_secs))
                    })();
                    match warm_res {
                        Ok((dense, state, pool, pack_meta, scales, cache_io_secs)) => {
                            drop(reader);
                            verify_unchanged()?;
                            eprintln!(
                                "[weight-cache] HIT {} ({:.1} MiB in {:.2}s)",
                                store.filename(),
                                flen as f64 / (1024.0 * 1024.0),
                                cache_io_secs,
                            );
                            Some((dense, state, pool, pack_meta, scales))
                        }
                        Err(e) => {
                            if crate::weight_cache::is_cache_data_error(e.as_ref()) {
                                eprintln!(
                                    "[weight-cache] invalid entry {} ({e}); rebuilding from safetensors",
                                    store.filename()
                                );
                                store.invalidate_if_same(rdev, rino);
                            } else {
                                eprintln!(
                                    "[weight-cache] warm load aborted by runtime error ({e}); falling back without deleting cache"
                                );
                            }
                            drop(reader);
                            None
                        }
                    }
                }
                Ok(None) => None,
                Err(e) => {
                    eprintln!("[weight-cache] open failed ({e}); loading cold from safetensors");
                    None
                }
            }
        } else {
            None
        };

        let (mut layers, ple, final_site, head, mut mtp, mut dense_bytes, mtp_bytes, state, mut pool, pack_meta, mut scales) =
            if let Some((dense, state, pool, pack_meta, scales)) = warm_loaded {
                (
                    dense.layers,
                    dense.ple,
                    dense.final_site,
                    dense.head,
                    dense.mtp,
                    dense.dense_bytes,
                    dense.mtp_bytes,
                    state,
                    pool,
                    pack_meta,
                    scales,
                )
            } else {
                let t_cold_dense = Instant::now();
                let mut l = Loader {
                    dims,
                    ctx,
                    s: &dev.s,
                    st: &st,
                    u: PinnedUploader::new(ctx)?,
                    resident: 0,
                };
                let mut layers = (0..depth).map(|i| l.layer(i)).collect::<Result<Vec<_>>>()?;
                let ple = Ple {
                    key: l.tensor(&format!("{PLE}.key_proj.weight"), &[dims.hd, dims.d], "F16")?,
                    value: l.tensor(&format!("{PLE}.value_proj.weight"), &[dims.d, dims.d], "F16")?,
                    nk: l.floats(&format!("{PLE}.norm_key.weight"), dims.hd)?,
                    nq: l.floats(&format!("{PLE}.norm_query.weight"), dims.hd)?,
                    nc: l.floats(&format!("{PLE}.norm_conv.weight"), dims.hd)?,
                    conv: l.tensor(&format!("{PLE}.conv1d.weight"), &[dims.hd, 1, 4], "F16")?,
                    bias: l.tensor(
                        &format!("{PLE}.{}.head_bias", ngram::TABLE),
                        &[16, dims.ngram_head_dim],
                        "F16",
                    )?,
                };
                let mut final_site = l.site(&format!("{PREFIX}hyper_connection_mixer"), false)?;
                let head = l.dense("lm_head", VOCAB, dims.d)?;
                let before_mtp = l.resident;
                let mut mtp = if with_mtp { Some(mtp::MtpHead::load(&mut l)?) } else { None };
                let mut mtp_bytes = l.resident - before_mtp;
                l.u.sync(&dev.s)?;
                let mut dense_bytes = before_mtp;
                drop(l);
                let mut retired = Vec::new();
                for site in layers.iter_mut().flat_map(|layer| [&mut layer.attn_site, &mut layer.mlp_site])
                    .chain(std::iter::once(&mut final_site))
                {
                    let before = site.bytes();
                    if int8 {
                        site.quantize(&dev, &mut retired)?;
                    } else if let HcWeights::Half { down, .. } = &site.weights {
                        dev.op.pack_projection(&dev.s, down)?;
                    }
                    dense_bytes = dense_bytes + site.bytes() - before;
                    if let Some(inject) = &site.inject {
                        dev.op.pack_projection(&dev.s, inject)?;
                    }
                }
                if let Some(m) = &mut mtp {
                    for site in [&mut m.layer.attn_site, &mut m.layer.mlp_site, &mut m.final_site] {
                        let before = site.bytes();
                        if int8 {
                            site.quantize(&dev, &mut retired)?;
                        } else if let HcWeights::Half { down, .. } = &site.weights {
                            dev.op.pack_projection(&dev.s, down)?;
                        }
                        mtp_bytes = mtp_bytes + site.bytes() - before;
                        if let Some(inject) = &site.inject {
                            dev.op.pack_projection(&dev.s, inject)?;
                        }
                    }
                }
                dev.s.synchronize()?;
                drop(retired);
                for layer in &layers {
                    if let Mixer::Gdn(gdn) = &layer.mixer {
                        dev.op.pack_projection(&dev.s, &gdn.a)?;
                        dev.op.pack_projection(&dev.s, &gdn.b)?;
                    }
                    dev.op.pack_projection(&dev.s, &layer.moe.sg)?;
                }
                if let Some(m) = &mut mtp {
                    dev.op.pack_projection(&dev.s, &m.layer.moe.sg)?;
                    m.finish(&dev, opts.max_ctx, tiered_kv, mtp_layer)?;
                    mtp_bytes += m.extra_weight_bytes();
                }
                let state = Self::allocate_state(&dev, &layers, cfg.eos, opts.max_ctx, tiered_kv)?;
                if timing {
                    eprintln!("[load-timing] cold_dense+quant+state: {:.2}s", t_cold_dense.elapsed().as_secs_f64());
                }
                let (pool, pack_meta, mut scales) = open_pool_and_scales()?;
                let t_cold_sc = Instant::now();
                let mut scratch = vec![0; block_map.as_ref().map_or(0, |m| m.orig_inter * 2)];
                for i in 0..depth {
                    for e in 0..dims.num_experts {
                        scales.load_expert_masked(&st, PREFIX, i, e, i * dims.num_experts + e,
                            block_map.as_ref(), &mut scratch)?;
                    }
                }
                dev.s.synchronize()?;
                if timing {
                    eprintln!("[load-timing] cold_scales: {:.2}s", t_cold_sc.elapsed().as_secs_f64());
                }
                verify_unchanged()?;
                if let Some(ref store) = wgt_store {
                    let t_save = Instant::now();
                    match weight_cache::save(
                        store,
                        &dev,
                        depth,
                        int8,
                        &layers,
                        &ple,
                        &final_site,
                        &head,
                        mtp.as_ref(),
                        &scales,
                        st_meta_pre,
                    ) {
                        Ok((true, total_bytes)) => {
                            eprintln!(
                                "[weight-cache] SAVED {} ({:.1} MiB in {:.2}s)",
                                store.filename(),
                                total_bytes as f64 / (1024.0 * 1024.0),
                                t_save.elapsed().as_secs_f64(),
                            );
                        }
                        Ok((false, needed)) => {
                            eprintln!(
                                "[weight-cache] skipped {} ({:.1} MiB exceeds {:.1} GiB quota)",
                                store.filename(),
                                needed as f64 / (1024.0 * 1024.0),
                                opts.weight_cache_max_gib,
                            );
                        }
                        Err(e) => {
                            eprintln!("[weight-cache] warning: save failed ({e})");
                        }
                    }
                }
                (
                    layers,
                    ple,
                    final_site,
                    head,
                    mtp,
                    dense_bytes,
                    mtp_bytes,
                    state,
                    pool,
                    pack_meta,
                    scales,
                )
            };
        if let Some(ref ark) = dev.ark_gdn {
            dense_bytes += ark.weights_bytes;
        }
        let (lora_digest, lora_label, lora_pairs, lora_bytes) = if let Some(loaded) = loaded_lora {
            for (layer, al) in layers.iter_mut().zip(loaded.per_layer) {
                if let (Mixer::Attn(a), Some(al)) = (&mut layer.mixer, al) {
                    a.lora = Some(al);
                }
            }
            dense_bytes += loaded.vram_bytes;
            (
                Some(loaded.digest),
                Some(loaded.label),
                loaded.pair_count,
                loaded.vram_bytes,
            )
        } else {
            (None, None, 0, 0)
        };
        if let Some(head) = &mut mtp && mtp::position_shift() > 0 {
            dev.activate_kv_session(&state)?;
            head.zero_shifted_prefix(&dev)?;
        }
        let (exl3_ptr_tables, _) = pool.build_exl3_slot_tables(ctx, &dev.s, 6)?;
        dev.s.synchronize()?;
        let live_in_depth = (0..depth * dims.num_experts)
            .filter(|&k| !pool.catalog.entries[k].is_pruned())
            .count();
        let all_fit_vram = pool.vram_slots() >= live_in_depth;
        let (prewarm_loaded, prewarm_ram_loaded, prewarm_secs) = if opts.prewarm_vram && depth == cfg.num_layers {
            pool.prewarm_vram(&dev.s, &mut scales, true, opts.prewarm_ram && !all_fit_vram)?
        } else {
            let warm = Instant::now();
            let count = pool.prewarm_first_layer(&dev.s, &mut scales)?;
            (count, 0, if count == 0 { 0. } else { warm.elapsed().as_secs_f64() })
        };
        pool.flush_dev_map_if_dirty(&dev.s)?;
        dev.s.synchronize()?;
        // Final shared check after prewarming and weight-cache save across both warm and cold paths.
        verify_unchanged()?;
        Ok((Self {
            tiered_kv,
            compact,
            cfg,
            dev,
            embed,
            layers,
            ple,
            store,
            moe: MoeRuntime {
                pool,
                scales,
                exl3_ptr_tables,
            },
            final_site,
            head,
            mtp,
            dflash_taps,
            dense_bytes,
            mtp_bytes,
            prewarm_loaded,
            prewarm_ram_loaded,
            prewarm_secs,
            route_host: None,
            ple_side: None,
            pack_meta,
            shards_meta_digest: st_meta_pre,
            index_digest: cache_digest,
            lora_digest,
            lora_label,
            lora_pairs,
            lora_bytes,
            reap_profile: None,
            reap_bufs: None,
        }, state, vision, drafter))
    }
    pub(super) fn all_experts_vram_resident(&self) -> bool {
        let total = self.layers.len() * self.cfg.dims.num_experts;
        let live = (0..total)
            .filter(|&k| !self.moe.pool.catalog.entries[k].is_pruned())
            .count();
        self.moe.pool.vram_slots() >= live
            && (0..total).all(|k| {
                self.moe.pool.catalog.entries[k].is_pruned()
                    || self.moe.pool.vram_cache.peek(k).is_some()
            })
    }
    #[cfg(test)]
    fn new_state(&self, max_ctx: usize) -> Result<Qwen4ExpState> {
        Self::allocate_state(&self.dev, &self.layers, self.cfg.eos, max_ctx, self.tiered_kv)
    }
    fn attn_state_with_paging(
        d: &Device,
        max_ctx: usize,
        mut cfg: TieredKvConfig,
        paged_layer: Option<u16>,
    ) -> Result<MixerState> {
        let chunk = d.ds.max_rows.max(decode_graph::MAX_VERIFY_GRAPH_ROWS);
        let (kv, paging, ddr5_layer) = if let Some(layer) = paged_layer {
            cfg.hot_window = cfg.hot_window.max(2048);
            let kv = TieredKvLayer::alloc_paged(&d.ctx, cfg, max_ctx, 2, 256, chunk)?;
            if let Some(kv_pool) = d.kv_pool.as_ref() {
                let max_blocks = kv_pool.borrow().config().max_blocks_per_layer;
                let paging = PagedIndex {
                    layer,
                    tail_counts: d.ctx.alloc_device(max_blocks * 8)?,
                    tail_start: None,
                };
                (kv, Some(paging), None)
            } else {
                (kv, None, Some(layer))
            }
        } else {
            let eff_cfg = if cfg.cold_fmt == ColdKvFormat::CpuDdr5 {
                TieredKvConfig::fp16()
            } else {
                cfg
            };
            (TieredKvLayer::alloc(&d.ctx, eff_cfg, max_ctx, 2, 256, chunk)?, None, None)
        };
        Ok(MixerState::Attn {
            kv,
            index: if max_ctx > DENSE_LIMIT {
                Some(IndexPlanes {
                    raw: d.ctx.alloc_device(max_ctx * 128 * 2)?,
                    pooled: d.ctx.alloc_device(max_ctx / 4 * 128 * 2)?,
                    selected: d.ctx.alloc_device(d.ds.max_rows * KV_TOP_K * 4)?,
                    paging,
                })
            } else {
                None
            },
            ddr5_layer,
        })
    }
    fn allocate_state(d: &Device, layers: &[Layer], eos: i32, max_ctx: usize, tiered_kv: TieredKvConfig) -> Result<Qwen4ExpState> {
        if !(1..=MAX_CONTEXT).contains(&max_ctx) {
            return Err(format!("Flash-Next context must be in 1..={MAX_CONTEXT}").into());
        }
        let dims = d.dims;
        let mut mixers = Vec::new();
        let mut attn = 0u16;
        for layer in layers {
            mixers.push(match &layer.mixer {
                Mixer::Gdn(_) => MixerState::Gdn {
                    conv: d.zeros(3 * dims.hd * 2)?,
                    recurrent: d.zeros(dims.gdn_v_heads * 128 * 128 * 4)?,
                },
                Mixer::Attn(_) => {
                    let attn_idx = attn as usize;
                    attn += 1;
                    if let Some(ark) = d.ark_gdn.as_deref()
                        && ark.weights.get(attn_idx).and_then(Option::as_ref).is_some()
                    {
                        // Adapted trunk full-attention layers allocate zero TieredKvLayer and zero QSA IndexPlanes.
                        MixerState::ArkGdn {
                            layer_idx: attn_idx,
                            state: ArkGdnLayerState::new(
                                &d.ctx,
                                &d.s,
                                &ark.params,
                                max_ctx,
                                ark.initial_blocks,
                            )?,
                            verify: ArkGdnVerifyBufs::new(&d.ctx, &ark.params, d.max_verify_rows())?,
                        }
                    } else {
                        let paged_layer = (d.kv_pool.is_some() || d.ddr5_kv.is_some()).then_some(attn_idx as u16);
                        Self::attn_state_with_paging(d, max_ctx, tiered_kv, paged_layer)?
                    }
                }
            });
        }
        Ok(Qwen4ExpState {
            kv_session: d.new_kv_session(),
            last_tail_warmup: Vec::new(),
            mixers,
            ple_conv: d.zeros(dims.hd * 9 * 2)?,
            history: [eos; 2],
            position: 0,
            rope_delta: 0,
            max_ctx,
            ark_pool_safe_steps: 0,
            ark_pool_gen: 0,
        })
    }
}

impl Device {
    #[inline]
    pub(super) fn is_ark_gdn(&self) -> bool {
        self.ark_gdn.is_some()
    }

    #[inline]
    pub(super) fn has_kept_readers(&self) -> bool {
        self.ark_gdn
            .as_deref()
            .is_some_and(|a| !a.keep_reader_layers.is_empty())
    }

    #[inline]
    pub(super) fn has_attn_kv(&self) -> bool {
        !self.is_ark_gdn() || self.has_kept_readers()
    }

    #[inline]
    pub(super) fn max_verify_rows(&self) -> usize {
        match self.ark_gdn.as_deref() {
            Some(ark) => MAX_VERIFY_GRAPH_ROWS
                .min(ark.params.local_window.saturating_sub(ark.params.block_span))
                .max(1),
            None => MAX_VERIFY_GRAPH_ROWS,
        }
    }

    fn own_kv_session(&self, id: u64) -> Arc<u64> {
        let owner = Arc::new(id);
        self.kv_sessions.borrow_mut().push((id, Arc::downgrade(&owner)));
        owner
    }

    fn new_kv_session(&self) -> Option<Arc<u64>> {
        self.kv_pool.as_ref().map(|pool| self.own_kv_session(pool.borrow_mut().new_session()))
    }

    fn reap_kv_sessions(&self) -> Result<()> {
        let Some(pool) = &self.kv_pool else { return Ok(()) };
        let mut pool = pool.borrow_mut();
        let mut sessions = self.kv_sessions.borrow_mut();
        if let Err(e) = pool.check_ready() {
            sessions.retain(|(_, owner)| owner.strong_count() != 0);
            return Err(e);
        }
        let mut i = 0;
        while i < sessions.len() {
            if sessions[i].1.strong_count() == 0 {
                if pool.has_session(sessions[i].0) {
                    pool.invalidate_session(&self.s, sessions[i].0)?;
                }
                sessions.swap_remove(i);
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    fn activate_kv_session(&self, state: &Qwen4ExpState) -> Result<()> {
        if let Some(id) = &state.kv_session {
            let mut pool = self.kv_pool.as_ref().expect("paged KV pool").borrow_mut();
            if pool.active_session() != **id {
                pool.activate_session_with_warmup(&self.s, **id, &state.last_tail_warmup)?;
            }
        }
        Ok(())
    }

    fn active_kv_session(&self) -> Option<u64> {
        self.kv_pool.as_ref().map(|p| p.borrow().active_session()).filter(|&id| id != 0)
    }

    fn warmup_kv_session(&self, state: &Qwen4ExpState) -> Result<()> {
        if let Some(id) = &state.kv_session {
            self.kv_pool.as_ref().unwrap().borrow_mut()
                .activate_session_with_warmup(&self.s, **id, &state.last_tail_warmup)?;
        }
        Ok(())
    }

    fn check_kv_fault(&self) -> Result<()> {
        if let Some(pool) = &self.kv_pool {
            pool.borrow().check_fault()?;
        }
        if let Some(ddr5) = &self.ddr5_kv {
            ddr5.borrow().check_fault()?;
        }
        Ok(())
    }

    fn zeros(&self, bytes: usize) -> Result<DeviceBuf> {
        let b = self.ctx.alloc_device(bytes)?;
        self.s.memset_d32_async(b.ptr(), 0, bytes / 4)?;
        Ok(b)
    }
    fn upload<T: Copy>(&self, v: &[T]) -> Result<DeviceBuf> {
        let b = self.ctx.alloc_device(std::mem::size_of_val(v))?;
        unsafe {
            self.s.htod_async(b.ptr(), v.as_ptr().cast(), b.len())?;
        }
        self.s.synchronize()?;
        Ok(b)
    }
    fn read<T: DeviceScalar>(&self, b: &DeviceBuf) -> Result<Vec<T>> {
        assert!(b.len().is_multiple_of(std::mem::size_of::<T>()));
        let mut host = vec![T::default(); b.len() / std::mem::size_of::<T>()];
        unsafe {
            self.s
                .dtoh_async(host.as_mut_ptr().cast(), b.ptr(), b.len())?;
        }
        self.s.synchronize()?;
        Ok(host)
    }
    fn temp(&self, bytes: usize) -> Result<Temporary> {
        self.scratch.take(&self.ctx, bytes)
    }

    fn ple_from_device(&self, x: &DeviceBuf, p: &Ple, packed: CuDevicePtr,
                       conv: CuDevicePtr, r: usize) -> Result<()> {
        let d = self;
        let dims = d.dims;
        let e = d.temp(r * dims.d * 2)?;
        d.op.ngram(&d.s, packed, p.bias.ptr(), e.ptr(), r * 16)?;
        let k = d.project(&e, &p.key, dims.d, dims.hd, r, Projection::Ple)?;
        let v = d.project(&e, &p.value, dims.d, dims.d, r, Projection::Ple)?;
        let key = d.norm(&k, &p.nk, r)?;
        let query = d.norm(x, &p.nq, r)?;
        let gated = d.temp(r * dims.hd * 4)?;
        d.op.ple_gate(&d.s, query.ptr(), key.ptr(), v.ptr(), gated.ptr(), dims.d, r * 4)?;
        let norm = d.norm(&gated, &p.nc, r)?;
        if let Some(rc) = d.replay_capture.borrow().as_ref() {
            if rc.ple_norm != 0 {
                d.s.dtod_async(rc.ple_norm, norm.ptr(), r * dims.hd * 4)?;
            }
        }
        d.op.ple_conv(
            &d.s,
            x.ptr(),
            gated.ptr(),
            norm.ptr(),
            p.conv.ptr(),
            conv,
            dims.hd,
            r,
        )?;
        Ok(())
    }

    fn project(
        &self,
        x: &DeviceBuf,
        w: &DeviceBuf,
        k: usize,
        n: usize,
        r: usize,
        mode: Projection,
    ) -> Result<Temporary> {
        let dims = self.dims;
        let out = self.temp(r * n * 4)?;
        // The cases where `linear` picks q4_project_rows8 / q4_project_ple_rows4 for PLE.
        let ple_scatter = matches!(mode, Projection::Ple) && k == dims.d && (n == dims.d || n == dims.hd)
            && r >= 16 && r.is_multiple_of(8);
        if ple_scatter && proj_prefill() {
            self.op.ple_project_prefill(&self.s, x.ptr(), w.ptr(), out.ptr(), n, r)?;
        } else {
            self.op
                .linear(&self.s, x.ptr(), w.ptr(), out.ptr(), k, n, r, mode)?;
        }
        Ok(out)
    }
    fn exl(
        &self,
        x: CuDevicePtr,
        dtype: InputDType,
        w: &Exl3Weight,
        r: usize,
        output: InputDType,
    ) -> Result<Temporary> {
        let out = self.temp(r * w.n * if output == InputDType::F32 { 4 } else { 2 })?;
        self.dense.linear_exl3_typed(
            &self.s,
            &self.ds,
            x,
            w.k,
            dtype,
            w,
            out.ptr(),
            w.n,
            r,
            output,
        )?;
        Ok(out)
    }
    /// Singleton projections of one input in one launch.
    /// `small` runs in the same launch when it fits, else as its own launch after it.
    fn exl_multi<const P: usize>(&self, x: CuDevicePtr, dtype: InputDType, weights: [&Exl3Weight; P],
                                 output: InputDType, small: Option<&SmallProjections>) -> Result<[Temporary; P]> {
        let bytes = if output == InputDType::F32 { 4 } else { 2 };
        let outs = weights.map(|w| self.temp(w.n * bytes));
        let outs = outs.into_iter().collect::<Result<Vec<_>>>()?;
        let ptrs: Vec<CuDevicePtr> = outs.iter().map(|o| o.ptr()).collect();
        let folded = self.dense.linear_multi(&self.s, &self.ds, x, dtype, &weights, &ptrs, output, small)?;
        if let Some(s) = small.filter(|_| !folded) {
            self.op.small_projections(&self.s, x, s.weights, s.outputs, s.channels, 1)?;
        }
        Ok(outs.try_into().unwrap_or_else(|_| unreachable!()))
    }
    fn exl_pair(&self, x: &DeviceBuf, a: &Exl3Weight, b: &Exl3Weight, rows: usize,
                output: InputDType) -> Result<(Temporary, Temporary)> {
        let bytes = if output == InputDType::F32 { 4 } else { 2 };
        let first = self.temp(rows * a.n * bytes)?;
        let second = self.temp(rows * b.n * bytes)?;
        self.dense.linear_pair(&self.s, &self.ds, x.ptr(), [a, b], [first.ptr(), second.ptr()], rows, output)?;
        Ok((first, second))
    }
    fn apply_lora_branch(
        &self,
        x: CuDevicePtr,
        x_is_f16: bool,
        lora: Option<&LoraBranch>,
        y: CuDevicePtr,
        y_is_f16: bool,
        r: usize,
    ) -> Result<()> {
        let Some(lb) = lora else {
            return Ok(());
        };
        let need_bytes = r * lb.rank * 4;
        let mid_buf = self
            .lora_mid
            .as_ref()
            .ok_or("missing preallocated lora_mid scratch buffer")?;
        if mid_buf.len() < need_bytes {
            return Err(format!(
                "lora_mid scratch too small: need {need_bytes} bytes for rows={r}, rank={}, have {}",
                lb.rank,
                mid_buf.len()
            )
            .into());
        }
        self.linear.lora_add_inplace(
            &self.s,
            x,
            x_is_f16,
            lb.a.ptr(),
            lb.b_t.ptr(),
            mid_buf.ptr(),
            y,
            y_is_f16,
            r,
            lb.k,
            lb.n,
            lb.rank,
        )?;
        Ok(())
    }
    fn apply_attn_qkv_lora(
        &self,
        x: CuDevicePtr,
        a: &Attn,
        qg: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        r: usize,
    ) -> Result<()> {
        if let Some(lora) = a.lora.as_deref() {
            self.apply_lora_branch(x, false, lora.q.as_ref(), qg, true, r)?;
            self.apply_lora_branch(x, false, lora.k.as_ref(), k, true, r)?;
            self.apply_lora_branch(x, false, lora.v.as_ref(), v, true, r)?;
        }
        Ok(())
    }
    fn project_attn_qkv(&self, x: &DeviceBuf, a: &Attn, r: usize) -> Result<[Temporary; 3]> {
        let [qg, k, v] = if r == 1 {
            self.exl_multi(x.ptr(), InputDType::F32, [&a.q, &a.k, &a.v], InputDType::F16, None)?
        } else {
            let qg = self.exl(x.ptr(), InputDType::F32, &a.q, r, InputDType::F16)?;
            let (k, v) = self.exl_pair(x, &a.k, &a.v, r, InputDType::F16)?;
            [qg, k, v]
        };
        self.apply_attn_qkv_lora(x.ptr(), a, qg.ptr(), k.ptr(), v.ptr(), r)?;
        Ok([qg, k, v])
    }
    fn project_attn_out(&self, out: CuDevicePtr, a: &Attn, r: usize) -> Result<Temporary> {
        let res = self.exl(out, InputDType::F16, &a.out, r, InputDType::F32)?;
        if let Some(lora) = a.lora.as_deref() {
            self.apply_lora_branch(out, true, lora.out.as_ref(), res.ptr(), false, r)?;
        }
        Ok(res)
    }
    fn project_attn_qkv_bf16(&self, x: &DeviceBuf, a: &Attn, r: usize) -> Result<[Temporary; 3]> {
        if let Some(lora) = a.lora.as_deref()
            && (lora.q.is_some() || lora.k.is_some() || lora.v.is_some())
        {
            let dims = self.dims;
            let [qg_f32, k_f32, v_f32] = if r == 1 {
                self.exl_multi(x.ptr(), InputDType::F32, [&a.q, &a.k, &a.v], InputDType::F32, None)?
            } else {
                let qg = self.exl(x.ptr(), InputDType::F32, &a.q, r, InputDType::F32)?;
                let (k, v) = self.exl_pair(x, &a.k, &a.v, r, InputDType::F32)?;
                [qg, k, v]
            };
            self.apply_lora_branch(x.ptr(), false, lora.q.as_ref(), qg_f32.ptr(), false, r)?;
            self.apply_lora_branch(x.ptr(), false, lora.k.as_ref(), k_f32.ptr(), false, r)?;
            self.apply_lora_branch(x.ptr(), false, lora.v.as_ref(), v_f32.ptr(), false, r)?;
            let qg = self.temp(r * dims.qg_dim * 2)?;
            let k = self.temp(r * 2 * 256 * 2)?;
            let v = self.temp(r * 2 * 256 * 2)?;
            self.q.f32_to_bf16(&self.s, qg_f32.ptr(), qg.ptr(), r * dims.qg_dim)?;
            self.q.f32_to_bf16(&self.s, k_f32.ptr(), k.ptr(), r * 2 * 256)?;
            self.q.f32_to_bf16(&self.s, v_f32.ptr(), v.ptr(), r * 2 * 256)?;
            return Ok([qg, k, v]);
        }
        if r == 1 {
            self.exl_multi(x.ptr(), InputDType::F32, [&a.q, &a.k, &a.v], InputDType::Bf16, None)
        } else {
            let qg = self.exl(x.ptr(), InputDType::F32, &a.q, r, InputDType::Bf16)?;
            let (k, v) = self.exl_pair(x, &a.k, &a.v, r, InputDType::Bf16)?;
            Ok([qg, k, v])
        }
    }
    fn project_attn_out_bf16(&self, out_bf16: CuDevicePtr, a: &Attn, r: usize) -> Result<Temporary> {
        let res = self.exl(out_bf16, InputDType::Bf16, &a.out, r, InputDType::F32)?;
        if let Some(lora) = a.lora.as_deref()
            && lora.out.is_some()
        {
            let out_f32 = self.temp(r * self.dims.q_dim * 4)?;
            self.q
                .bf16_to_f32(&self.s, out_bf16, out_f32.ptr(), r * self.dims.q_dim)?;
            self.apply_lora_branch(out_f32.ptr(), false, lora.out.as_ref(), res.ptr(), false, r)?;
        }
        Ok(res)
    }
    fn norm(&self, x: &DeviceBuf, w: &DeviceBuf, r: usize) -> Result<Temporary> {
        let dims = self.dims;
        let out = self.temp(r * dims.hd * 4)?;
        self.op
            .norm(&self.s, x.ptr(), w.ptr(), out.ptr(), dims.d, r * 4)?;
        Ok(out)
    }
    fn mix(&self, x: &DeviceBuf, h: &HcSite, r: usize) -> Result<(Temporary, Option<Temporary>)> {
        self.mix_after(x, h, r, None, None)
    }
    /// `pending` = (post, sub) of the previous site's `apply`, not yet run on `x`. The
    /// singleton INT8 kernels fold it in and store the updated streams; other paths run it first.
    /// `shared` = (shared, gate) of a one-row `shared_residual_add` not yet run on `sub`.
    fn mix_after(&self, x: &DeviceBuf, h: &HcSite, r: usize, pending: Option<(CuDevicePtr, CuDevicePtr)>,
                 shared: Option<(CuDevicePtr, CuDevicePtr)>) -> Result<(Temporary, Option<Temporary>)> {
        debug_assert!(shared.is_none() || pending.is_some());
        let dims = self.dims;
        let inject = h.inject.as_ref().map_or(0, |w| w.ptr());
        let per_row = r == 1 || (r <= EXACT_ROWS && self.exact_rows.get());
        if let (true, HcWeights::Int8 { down, down_scales, up, up_scales }) = (per_row, &h.weights) {
            // The norm runs inside both kernels; the result matches the separate q4_norm bit for bit.
            let partial = self.temp(r * 4 * dims.hc_lowrank * 4)?;
            let post = h.inject.as_ref().map(|_| self.temp(r * 4 * 4)).transpose()?;
            let isum = h.inject.as_ref().map(|_| self.temp(r * 4 * 8 * 4)).transpose()?;
            let isum = isum.as_ref().map_or(0, |sums| sums.ptr());
            let inv = self.temp(r * 4 * 4)?;
            self.op.hc8_norm_down(&self.s, x.ptr(), h.norm.ptr(), down.ptr(), down_scales.ptr(), inject,
                partial.ptr(), isum, inv.ptr(), pending, shared, r)?;
            let mixed = self.temp(r * dims.d * 4)?;
            self.op.hc8_norm_up_mix(&self.s, partial.ptr(), up.ptr(), up_scales.ptr(), x.ptr(), h.norm.ptr(),
                inv.ptr(), mixed.ptr(), isum, post.as_ref().map_or(0, |out| out.ptr()), pending, shared, r)?;
            return Ok((mixed, post));
        }
        let tc = r > 16 && matches!(h.weights, HcWeights::Int8 { .. }) && hc_tc();
        let fuse = tc && hc_fuse();
        let half = fuse && hc_half();
        // A carried shared residual exists only for one row, which never takes the fused path.
        if let (Some((_, sub)), Some((sh, gate))) = (pending, shared) {
            self.q.shared_residual_add(&self.s, sub, sh, gate, r, dims.d)?;
        }
        if let (false, Some((post, sub))) = (fuse, pending) {
            self.op.apply(&self.s, x.ptr(), post, sub, dims.d, r * dims.hd)?;
        }
        let nf = if fuse { self.temp(r * dims.hd * if half { 2 } else { 4 })? } else { self.norm(x, &h.norm, r)? };
        let (down, up) = match &h.weights {
            HcWeights::Half { down, up } => (down.ptr(), up.ptr()),
            HcWeights::Int8 { .. } => self.expand_hc(h, tc)?,
        };
        let low = self.temp(r * dims.hc_lowrank * 4)?;
        let post = h.inject.as_ref().map(|_| self.temp(r * 4 * 4)).transpose()?;
        let post_ptr = post.as_ref().map_or(0, |out| out.ptr());
        if fuse {
            self.op.hc_norm_inject(&self.s, x.ptr(), pending, h.norm.ptr(), nf.ptr(), inject, post_ptr, r, half)?;
        }
        if tc {
            let part = self.temp(self.op.hc_down_tc_scratch_bytes(r))?;
            self.op.hc_down_tc(&self.s, nf.ptr(), down, if fuse { 0 } else { inject }, part.ptr(), low.ptr(),
                post_ptr, r, half)?;
        } else {
            self.op.hc_down(&self.s, nf.ptr(), down, inject, low.ptr(), post_ptr, r)?;
        }
        let mixed = self.temp(r * dims.d * 4)?;
        if tc {
            self.op.up_mix_tc(&self.s, low.ptr(), up, nf.ptr(), mixed.ptr(), dims.d, r, half)?;
        } else if r == 1 {
            self.op.up_mix(&self.s, low.ptr(), up, nf.ptr(), mixed.ptr(), dims.d)?;
        } else if r >= 16 && r.is_multiple_of(8) {
            self.op.up_mix_rows(&self.s, low.ptr(), up, nf.ptr(), mixed.ptr(), dims.d, r)?;
        } else {
            let logits = self.temp(r * dims.hd * 4)?;
            self.op.linear(&self.s, low.ptr(), up, logits.ptr(), dims.hc_lowrank, dims.hd, r, Projection::Plain)?;
            self.op.mix(&self.s, nf.ptr(), logits.ptr(), mixed.ptr(), dims.d, r * dims.d)?;
        }
        Ok((mixed, post))
    }
    /// FP16 down and up pointers for an INT8 site, expanded at most once per layer of a
    /// multi-tile prefill. Down is row-major for the tensor-core kernels (`rows`) and packed
    /// otherwise. Buffers stay cached until two other expansions replace them.
    fn expand_hc(&self, h: &HcSite, rows: bool) -> Result<(CuDevicePtr, CuDevicePtr)> {
        let HcWeights::Int8 { down, down_scales, up, up_scales } = &h.weights else {
            unreachable!("expand_hc on FP16 site")
        };
        let dims = self.dims;
        let key = std::ptr::from_ref(h) as usize | usize::from(rows);
        let mut cache = self.hc_expanded.borrow_mut();
        if let Some((_, d, u)) = cache.iter().find(|entry| entry.0 == key) {
            return Ok((d.ptr(), u.ptr()));
        }
        let (d, u) = (
            self.temp(dims.hc_lowrank * dims.hd * 2)?,
            self.temp(dims.hd * dims.hc_lowrank * 2)?,
        );
        let layout = if rows { 0 } else { HC8_PACKED };
        self.op.hc8_dequant(&self.s, down.ptr(), down_scales.ptr(), d.ptr(), dims.hc_lowrank, dims.hd, layout)?;
        self.op.hc8_dequant(&self.s, up.ptr(), up_scales.ptr(), u.ptr(), dims.hd, dims.hc_lowrank, HC8_TILED)?;
        let ptrs = (d.ptr(), u.ptr());
        if cache.len() == 2 {
            cache.remove(0);
        }
        cache.push((key, d, u));
        Ok(ptrs)
    }
    fn select_blocks(
        &self,
        x: &DeviceBuf,
        w: &Indexer,
        planes: Option<&IndexPlanes>,
        pos: usize,
        rows: usize,
    ) -> Result<Option<CuDevicePtr>> {
        let Some(planes) = planes else {
            return Ok(None);
        };
        let qk = self.exl(
            x.ptr(),
            InputDType::F32,
            &w.projection,
            rows,
            InputDType::F16,
        )?;
        let queries = self.temp(rows * 4 * 128 * 2)?;
        self.op.index_update_ctrl(
            &self.s,
            qk.ptr(),
            w.query_norm.ptr(),
            w.key_norm.ptr(),
            queries.ptr(),
            planes.raw.ptr(),
            planes.pooled.ptr(),
            pos,
            rows,
            self.decode_position,
            // Decode and verify rows take the frequency table (same output as the table-free kernels).
            if rows <= 8 { self.index_freqs.ptr() } else { 0 },
        )?;
        if pos + rows <= DENSE_LIMIT {
            return Ok(None);
        }
        let scores = self.temp(rows * ((pos + rows) / 4).next_power_of_two() * 4)?;
        self.op.index_select_ctrl(
            &self.s,
            queries.ptr(),
            planes.pooled.ptr(),
            scores.ptr(),
            planes.selected.ptr(),
            pos,
            rows,
            self.decode_position,
        )?;
        Ok(Some(planes.selected.ptr()))
    }

    fn mixer(
        &self,
        x: &DeviceBuf,
        m: &Mixer,
        st: &mut MixerState,
        r: usize,
        pos: usize,
        expanded: Option<&mut Q4PrefillKv<'_>>,
    ) -> Result<Temporary> {
        let dims = self.dims;
        match (m, st) {
            (Mixer::Gdn(g), MixerState::Gdn { conv, recurrent }) => {
                let a = self.temp(r * dims.gdn_v_heads * 4)?;
                let b = self.temp(r * dims.gdn_v_heads * 4)?;
                let [raw, z] = if r == 1 {
                    let ab = SmallProjections {
                        weights: [g.a.ptr(), g.b.ptr()],
                        outputs: [a.ptr(), b.ptr()],
                        channels: dims.gdn_v_heads,
                    };
                    self.exl_multi(x.ptr(), InputDType::F32, [&g.qkv, &g.z], InputDType::Bf16, Some(&ab))?
                } else {
                    let qkv = self.exl(x.ptr(), InputDType::F32, &g.qkv, r, InputDType::Bf16)?;
                    let z = self.exl(x.ptr(), InputDType::F32, &g.z, r, InputDType::Bf16)?;
                    if r >= 64 && proj_prefill() {
                        self.op.small_projections_prefill(&self.s, x.ptr(), [g.a.ptr(), g.b.ptr()],
                            [a.ptr(), b.ptr()], dims.gdn_v_heads, r)?;
                    } else {
                        self.op.small_projections(&self.s, x.ptr(), [g.a.ptr(), g.b.ptr()],
                            [a.ptr(), b.ptr()], dims.gdn_v_heads, r)?;
                    }
                    [qkv, z]
                };
                if r == 1 && fused_gdn() {
                    let o = self.temp(dims.gdn_v_dim * 4)?;
                    self.op.gdn_conv_step(&self.s, raw.ptr(), g.conv.ptr(), conv.ptr(), a.ptr(), b.ptr(),
                        g.a_log.ptr(), g.dt.ptr(), recurrent.ptr(), o.ptr(), self.gdn_done.ptr())?;
                    let gated = self.temp(dims.gdn_v_dim * 2)?;
                    self.q.rmsnorm_gated_mode(&self.s, o.ptr(), z.ptr(), g.norm.ptr(), gated.ptr(),
                        dims.gdn_v_heads, dims.gdn_v_heads, dims.gdn_v_dim, 1e-6, true)?;
                    return self.exl(gated.ptr(), InputDType::Bf16, &g.out, 1, InputDType::F32);
                }
                let readonly_gdn = self.gdn_readonly_verify.get();
                let replay_gi = if let Some(rc) = self.replay_capture.borrow_mut().as_mut() {
                    let gi = rc.gdn_cursor;
                    rc.gdn_cursor += 1;
                    self.s.dtod_async(rc.gdn_raw[gi], raw.ptr(), r * dims.hd * 2)?;
                    self.s.dtod_async(rc.gdn_a[gi], a.ptr(), r * dims.gdn_v_heads * 4)?;
                    self.s.dtod_async(rc.gdn_b[gi], b.ptr(), r * dims.gdn_v_heads * 4)?;
                    Some(gi)
                } else {
                    None
                };
                let cv = self.temp(r * dims.hd * 2)?;
                self.q.conv1d_silu(
                    &self.s,
                    raw.ptr(),
                    g.conv.ptr(),
                    conv.ptr(),
                    cv.ptr(),
                    r,
                    dims.hd,
                    !readonly_gdn,
                )?;
                if readonly_gdn {
                    if let (Some(gi), Some(rc)) = (replay_gi, self.replay_capture.borrow().as_ref()) {
                        if let Some(&cv_dst) = rc.gdn_cv.get(gi) {
                            self.s.dtod_async(cv_dst, cv.ptr(), r * dims.hd * 2)?;
                        }
                    }
                }
                let o = self.temp(r * dims.gdn_v_dim * 4)?;
                if readonly_gdn {
                    if crate::hybridspec::hybridspec_wy_enabled() {
                        self.q.gdn_verify_wy(
                            &self.s,
                            cv.ptr(),
                            a.ptr(),
                            b.ptr(),
                            g.a_log.ptr(),
                            g.dt.ptr(),
                            recurrent.ptr(),
                            0,
                            o.ptr(),
                            r,
                            16,
                            dims.gdn_v_heads,
                            dims.gdn_v_heads,
                            0,
                        )?;
                    } else {
                        self.q.gdn_step(
                            &self.s,
                            cv.ptr(),
                            a.ptr(),
                            b.ptr(),
                            g.a_log.ptr(),
                            g.dt.ptr(),
                            recurrent.ptr(),
                            0,
                            o.ptr(),
                            r,
                            16,
                            dims.gdn_v_heads,
                        )?;
                    }
                } else if r > 1 && gdn_prefill() {
                    let scratch = self.temp(r * (16 * 256 + dims.gdn_v_heads * 2) * 4)?;
                    self.op.gdn_prefill(&self.s, cv.ptr(), a.ptr(), b.ptr(), g.a_log.ptr(), g.dt.ptr(),
                        recurrent.ptr(), o.ptr(), scratch.ptr(), r, 16, dims.gdn_v_heads)?;
                } else {
                    self.q.gdn_step(
                        &self.s,
                        cv.ptr(),
                        a.ptr(),
                        b.ptr(),
                        g.a_log.ptr(),
                        g.dt.ptr(),
                        recurrent.ptr(),
                        recurrent.ptr(),
                        o.ptr(),
                        r,
                        16,
                        dims.gdn_v_heads,
                    )?;
                }
                let gated = self.temp(r * dims.gdn_v_dim * 2)?;
                self.q.rmsnorm_gated_mode(
                    &self.s,
                    o.ptr(),
                    z.ptr(),
                    g.norm.ptr(),
                    gated.ptr(),
                    r * dims.gdn_v_heads,
                    dims.gdn_v_heads,
                    dims.gdn_v_dim,
                    1e-6,
                    true,
                )?;
                self.exl(gated.ptr(), InputDType::Bf16, &g.out, r, InputDType::F32)
            }
            (Mixer::Attn(a), MixerState::Attn { kv, index, ddr5_layer }) => {
                let paging = index.as_ref().and_then(|p| p.paging.as_ref());
                let paged_sparse = paging.is_some() && pos + r > DENSE_LIMIT;
                let mut selection = None;
                if paged_sparse {
                    selection = self.select_blocks(x, &a.indexer, index.as_ref(), pos, r)?;
                    if self.decode_position != 0 {
                        let pool = self.kv_pool.as_ref().expect("paged KV pool").borrow();
                        let layer = paging.unwrap().layer as usize;
                        pool.kernels().issue_misses(
                            &self.s, selection.expect("sparse graph selection"),
                            pool.block_table_layer_ptr(layer), pool.doorbell_layer_dev_ptr(layer),
                            pool.fault_dev_ptr(), r as i32, KV_TOP_K as i32, KV_BLOCK_TOKENS as i32,
                            pool.config().max_blocks_per_layer as i32, pos as i32,
                            kv.cfg.n_sink as i32, kv.cold_end() as i32, self.decode_position,
                            KV_DOORBELL_MAX_MISSES as i32,
                        )?;
                    }
                }
                let [qg, k, v] = self.project_attn_qkv(x, a, r)?;
                let q = self.temp(r * dims.q_dim * 2)?;
                let out = self.temp(r * dims.q_dim * 2)?;
                let mrope_ptr = self.mrope_pos.get();
                if mrope_ptr != 0 {
                    self.q.qkv_prep_mrope_kv_strided(
                        &self.s,
                        qg.ptr(),
                        k.ptr(),
                        v.ptr(),
                        a.qn.ptr(),
                        a.kn.ptr(),
                        mrope_ptr,
                        q.ptr(),
                        kv.hot_k.ptr(),
                        kv.hot_v.ptr(),
                        r,
                        dims.attn_heads,
                        2,
                        64,
                        pos,
                        kv.hot_cap,
                        1e7,
                        1e-6,
                        dims.qg_dim,
                        2 * 256,
                        11,
                        10,
                    )?;
                } else {
                    self.q.qkv_prep_rope_kv_strided_ctrl_delta(
                        &self.s,
                        qg.ptr(),
                        k.ptr(),
                        v.ptr(),
                        a.qn.ptr(),
                        a.kn.ptr(),
                        q.ptr(),
                        kv.hot_k.ptr(),
                        kv.hot_v.ptr(),
                        r,
                        dims.attn_heads,
                        2,
                        64,
                        pos,
                        kv.hot_cap,
                        1e7,
                        1e-6,
                        dims.qg_dim,
                        2 * 256,
                        self.decode_position,
                        self.rope_delta.get(),
                    )?;
                }
                if !paged_sparse {
                    selection = self.select_blocks(x, &a.indexer, index.as_ref(), pos, r)?;
                }
                if let Some(layer) = *ddr5_layer
                    && (kv.cold_len() != 0 || self.decode_position != 0)
                {
                    self.attend_ddr5(
                        kv,
                        layer as usize,
                        q.ptr(),
                        qg.ptr(),
                        out.ptr(),
                        selection.unwrap_or(0),
                        r,
                        pos,
                    )?;
                    return self.project_attn_out(out.ptr(), a, r);
                }
                if let (Some(paging), Some(blocks)) = (paging, selection)
                    && (kv.cold_len() != 0 || self.decode_position != 0)
                {
                    self.attend_paged(kv, paging, q.ptr(), qg.ptr(), out.ptr(), blocks, r, pos)?;
                    return self.project_attn_out(out.ptr(), a, r);
                }
                let tiered = kv.f16_view().filter(|v| v.cold_end > 0 || self.decode_position != 0);
                if let (Some(view), Some(blocks)) = (tiered, selection) {
                    if r <= 8 && flash_decode() {
                        let scratch = self.temp(self.q.q4_flash_scratch_bytes_for(r))?;
                        self.q.q4_flash_decode_tiered(&self.s, q.ptr(), qg.ptr(), view, out.ptr(),
                            blocks, scratch.ptr(), r, pos, self.decode_position)?;
                    } else if let Some(history) = expanded
                        && r >= 16 && view.cold_fmt == ColdKvFormat::WhtQ4
                    {
                        self.op.sparse_prefill_tc_expanded(&self.s, q.ptr(), qg.ptr(), view,
                            out.ptr(), blocks, r, pos, history)?;
                    } else if r >= 16 && attn_tc() {
                        self.op.sparse_prefill_tc_tiered(&self.s, q.ptr(), qg.ptr(), view, out.ptr(),
                            blocks, r, pos, self.decode_position)?;
                    } else {
                        self.q.sparse_gqa_tiered(&self.s, q.ptr(), qg.ptr(), view, out.ptr(),
                            blocks, r, pos, self.decode_position)?;
                    }
                } else if r <= 8 && flash_decode() {
                    let scratch = self.temp(self.q.q4_flash_scratch_bytes_for(r))?;
                    self.q.q4_flash_decode(&self.s, q.ptr(), qg.ptr(), kv.hot_k.ptr(), kv.hot_v.ptr(), out.ptr(),
                        selection.unwrap_or(0), scratch.ptr(), r, pos, kv.hot_cap, self.decode_position)?;
                } else if let Some(blocks) = selection {
                    if r <= 8 {
                        let scores = self.temp(r * dims.attn_heads * 2052 * 12)?;
                        let values = (r == 1).then(|| self.temp(SELECTED_VALUE_BYTES)).transpose()?;
                        self.q.sparse_gqa_with_value_scratch(
                            &self.s, q.ptr(), qg.ptr(), kv.hot_k.ptr(), kv.hot_v.ptr(),
                            out.ptr(), blocks, scores.ptr(), r, pos, kv.hot_cap, self.decode_position,
                            values.as_ref().map_or(0, |v| v.ptr()),
                        )?;
                    } else if r >= 16 && attn_tc() {
                        self.op.sparse_prefill_tc(&self.s, q.ptr(), qg.ptr(), kv.hot_k.ptr(), kv.hot_v.ptr(),
                            out.ptr(), blocks, r, pos, kv.hot_cap)?;
                    } else {
                        self.q.sparse_gqa(
                            &self.s,
                            q.ptr(),
                            qg.ptr(),
                            kv.hot_k.ptr(),
                            kv.hot_v.ptr(),
                            out.ptr(),
                            blocks,
                            r,
                            pos,
                            kv.hot_cap,
                        )?;
                    }
                } else if self.decode_position != 0 {
                    self.q.q4_dense_one(&self.s, q.ptr(), qg.ptr(), kv.hot_k.ptr(), kv.hot_v.ptr(),
                        out.ptr(), self.decode_position, kv.hot_cap)?;
                } else if r >= 16 && pos + r <= DENSE_LIMIT && dense_tc() {
                    self.op.sparse_prefill_tc(&self.s, q.ptr(), qg.ptr(), kv.hot_k.ptr(), kv.hot_v.ptr(),
                        out.ptr(), 0, r, pos, kv.hot_cap)?;
                } else {
                    self.q.gqa_attend_gated(
                        &self.s,
                        q.ptr(),
                        qg.ptr(),
                        kv.hot_k.ptr(),
                        kv.hot_v.ptr(),
                        out.ptr(),
                        r,
                        dims.attn_heads,
                        2,
                        pos,
                        kv.hot_cap,
                        1. / 16.,
                    )?;
                }
                self.project_attn_out(out.ptr(), a, r)
            }
            (Mixer::Attn(a), MixerState::ArkGdn { layer_idx, state, verify }) => {
                let ark = self
                    .ark_gdn
                    .as_deref()
                    .ok_or("MixerState::ArkGdn active without ArkGdnRuntime")?;
                let x_bf16 = self.temp(r * dims.d * 2)?;
                self.q.f32_to_bf16(&self.s, x.ptr(), x_bf16.ptr(), r * dims.d)?;
                let [qg, k, v] = self.project_attn_qkv_bf16(x, a, r)?;
                let out_bf16 = self.temp(r * dims.q_dim * 2)?;
                let w = ark
                    .weights
                    .get(*layer_idx)
                    .and_then(Option::as_ref)
                    .ok_or("missing Ark-GDN weights for adapted layer")?;
                let mrope_ptr = self.mrope_pos.get();
                if self.ark_verify_mode.get() {
                    ark.ops.forward_ark_gdn_verify_d256(
                        &self.linear,
                        &self.s,
                        &ark.params,
                        w,
                        state,
                        &ark.scratch,
                        verify,
                        x_bf16.ptr(),
                        qg.ptr(),
                        k.ptr(),
                        v.ptr(),
                        dims.qg_dim,
                        2 * 256,
                        a.qn.ptr(),
                        a.kn.ptr(),
                        out_bf16.ptr(),
                        r,
                        pos,
                        self.rope_delta.get(),
                        ArkGdnForceMode::Learned,
                        ark.threshold_scale,
                        self.decode_position,
                    )?;
                } else if r == 1 && mrope_ptr == 0 {
                    let skip_gdn_override = if self.decode_position != 0 {
                        Some(self.ark_short_ctx_capture.get())
                    } else {
                        None
                    };
                    ark.ops.forward_ark_gdn_decode_d256_ex(
                        &self.linear,
                        &self.s,
                        &ark.params,
                        w,
                        state,
                        &ark.scratch,
                        x_bf16.ptr(),
                        qg.ptr(),
                        k.ptr(),
                        v.ptr(),
                        dims.qg_dim,
                        2 * 256,
                        a.qn.ptr(),
                        a.kn.ptr(),
                        out_bf16.ptr(),
                        pos,
                        self.rope_delta.get(),
                        ArkGdnForceMode::Learned,
                        ark.threshold_scale,
                        self.decode_position,
                        skip_gdn_override,
                    )?;
                } else {
                    ark.ops.forward_ark_gdn_prefill_chunk_d256(
                        &self.linear,
                        &self.s,
                        &ark.params,
                        w,
                        state,
                        &ark.scratch,
                        x_bf16.ptr(),
                        qg.ptr(),
                        k.ptr(),
                        v.ptr(),
                        dims.qg_dim,
                        2 * 256,
                        a.qn.ptr(),
                        a.kn.ptr(),
                        mrope_ptr,
                        out_bf16.ptr(),
                        r,
                        pos,
                        self.rope_delta.get(),
                        ArkGdnForceMode::Learned,
                        ark.threshold_scale,
                    )?;
                }
                self.project_attn_out_bf16(out_bf16.ptr(), a, r)
            }
            _ => Err("mixer state belongs to a different layer".into()),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn attend_paged(
        &self,
        kv: &TieredKvLayer,
        paging: &PagedIndex,
        q: CuDevicePtr,
        gate: CuDevicePtr,
        out: CuDevicePtr,
        blocks: CuDevicePtr,
        rows: usize,
        pos: usize,
    ) -> Result<()> {
        let mut pool = self.kv_pool.as_ref().expect("paged KV pool").borrow_mut();
        let layer = paging.layer as usize;
        let (sink_k, sink_v) = kv.sink_ptrs();
        let view: PagedKvF16View = pool.paged_f16_view(layer, kv.hot_k_ptr(), kv.hot_v_ptr(),
            sink_k, sink_v, kv.hot_cap, kv.cfg.n_sink, kv.cold_end());
        if self.decode_position != 0 {
            pool.kernels().finish_wait(&self.s, pool.doorbell_layer_dev_ptr(layer),
                pool.fault_dev_ptr(), KV_GRANT_TIMEOUT_NS)?;
        } else if let Some(tail_start) = paging.tail_start.filter(|&start| pos + rows > start) {
            let max_blocks = pool.config().max_blocks_per_layer;
            pool.kernels().collect_tail_union(
                &self.s, blocks, rows as i32, tail_start.saturating_sub(pos) as i32, KV_TOP_K as i32,
                KV_BLOCK_TOKENS as i32, pos as i32, kv.cfg.n_sink as i32, kv.cold_end() as i32,
                max_blocks as i32, paging.tail_counts.ptr(), paging.tail_counts.at(max_blocks * 4),
            )?;
        }
        let flash = rows <= MAX_VERIFY_GRAPH_ROWS && flash_decode();
        let session = pool.active_session();
        // The doorbell holds the union of up to eight rows. Keep the original
        // QKV/Top-K tile and page independent attention row groups in sequence.
        for start in (0..rows).step_by(MAX_VERIFY_GRAPH_ROWS) {
            let count = (rows - start).min(MAX_VERIFY_GRAPH_ROWS);
            let at = pos + start;
            let selected = blocks + (start * KV_TOP_K * 4) as u64;
            if self.decode_position == 0 {
                pool.ensure_blocks_eager(&self.s, session, layer, selected, count, KV_TOP_K,
                    at, kv.cfg.n_sink, kv.cold_end())?;
            }
            let q_row = (start * self.dims.q_dim * 2) as u64;
            let gate = gate + (start * self.dims.qg_dim * 2) as u64;
            if flash {
                let scratch = self.temp(self.q.q4_flash_scratch_bytes_for(count))?;
                self.q.q4_flash_decode_paged(&self.s, q + q_row, gate, view, out + q_row,
                    selected, scratch.ptr(), count, at, self.decode_position)?;
            } else {
                self.q.sparse_gqa_paged(&self.s, q + q_row, gate, view, out + q_row,
                    selected, count, at, self.decode_position)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_ddr5(
        &self,
        kv: &TieredKvLayer,
        layer: usize,
        q: CuDevicePtr,
        gate: CuDevicePtr,
        out: CuDevicePtr,
        blocks: CuDevicePtr,
        rows: usize,
        pos: usize,
    ) -> Result<()> {
        if rows <= MAX_VERIFY_GRAPH_ROWS {
            let pool = self.ddr5_kv.as_ref().expect("DDR5 KV pool").borrow();
            let _guard = (self.decode_position == 0)
                .then(|| pool.prepare_graph_replay())
                .transpose()?;
            let scratch = self.temp(self.q.q4_flash_scratch_bytes_for(rows))?;
            self.q.q4_flash_decode_ddr5(
                &self.s,
                q,
                gate,
                kv.ddr5_hotsink_view(),
                out,
                blocks,
                scratch.ptr(),
                pool.doorbell_layer_dev_ptr(layer),
                pool.fault_dev_ptr(),
                DDR5_KV_GRANT_TIMEOUT_NS,
                rows,
                pos,
                self.decode_position,
            )?;
            return Ok(());
        }
        let mut pool = self.ddr5_kv.as_ref().expect("DDR5 KV pool").borrow_mut();
        let (sink_k, sink_v) = kv.sink_ptrs();
        let q_dim = self.dims.q_dim;
        let qg_dim = self.dims.qg_dim;
        pool.run_prefill_staged(
            &self.s,
            layer,
            kv.hot_k_ptr(),
            kv.hot_v_ptr(),
            sink_k,
            sink_v,
            kv.hot_cap,
            kv.cfg.n_sink,
            kv.cold_end(),
            blocks,
            rows,
            pos,
            |r0, r1, view| {
                let count = r1 - r0;
                let q_row = (r0 * q_dim * 2) as u64;
                let g_row = (r0 * qg_dim * 2) as u64;
                let sel = if blocks != 0 {
                    blocks + (r0 * KV_TOP_K * 4) as u64
                } else {
                    0
                };
                self.q.sparse_gqa_paged(
                    &self.s,
                    q + q_row,
                    gate + g_row,
                    view,
                    out + q_row,
                    sel,
                    count,
                    pos + r0,
                    0,
                )?;
                Ok(())
            },
        )
    }

    fn maybe_capture_attn_tap(
        &self,
        layer_idx: usize,
        mixed: CuDevicePtr,
        row_offset: usize,
        r: usize,
    ) -> Result<()> {
        self.maybe_capture_tap(TapSource::NextAttnMix, layer_idx, mixed, row_offset, r)
    }

    fn captures_completed_tap(&self, layer_idx: usize) -> bool {
        self.tap_capture.borrow().as_ref()
            .and_then(|tc| tc.slot(TapSource::CompletedHcMean, layer_idx))
            .is_some()
    }

    fn maybe_capture_completed_tap(
        &self,
        layer_idx: usize,
        x: CuDevicePtr,
        row_offset: usize,
        r: usize,
    ) -> Result<()> {
        self.maybe_capture_tap(TapSource::CompletedHcMean, layer_idx, x, row_offset, r)
    }

    fn maybe_capture_tap(
        &self,
        source: TapSource,
        layer_idx: usize,
        src: CuDevicePtr,
        row_offset: usize,
        r: usize,
    ) -> Result<()> {
        let tc_ref = self.tap_capture.borrow();
        let Some(tc) = tc_ref.as_ref() else {
            return Ok(());
        };
        let Some(slot) = tc.slot(source, layer_idx) else {
            return Ok(());
        };
        let d = self.dims.d;
        let dst = tc.dst + (row_offset * tc.n_taps * d * 2) as u64;
        self.op
            .tap_copy_bf16(&self.s, src, dst, r, d, tc.n_taps, slot, source.kernel_mode())?;
        Ok(())
    }

    fn mlp_input(&self, x: &DeviceBuf, layer: &Layer, state: &mut MixerState, pos: usize, r: usize)
        -> Result<(Temporary, Temporary)> {
        self.mlp_input_after_layer(x, layer, usize::MAX, 0, state, pos, r, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn mlp_input_layer(
        &self,
        x: &DeviceBuf,
        layer: &Layer,
        layer_idx: usize,
        tap_row_offset: usize,
        state: &mut MixerState,
        pos: usize,
        r: usize,
    ) -> Result<(Temporary, Temporary)> {
        self.mlp_input_after_layer(x, layer, layer_idx, tap_row_offset, state, pos, r, None, None, None)
    }

    /// `pending` carries the previous layer's MLP `apply` into this layer's first HC site,
    /// and `shared` that layer's shared-expert residual add (see `mix_after`).
    /// The mixer's own `apply` always folds into the MLP site.
    #[allow(clippy::too_many_arguments)]
    fn mlp_input_after_layer(
        &self,
        x: &DeviceBuf,
        layer: &Layer,
        layer_idx: usize,
        tap_row_offset: usize,
        state: &mut MixerState,
        pos: usize,
        r: usize,
        pending: Option<(CuDevicePtr, CuDevicePtr)>,
        shared: Option<(CuDevicePtr, CuDevicePtr)>,
        expanded: Option<&mut Q4PrefillKv<'_>>,
    ) -> Result<(Temporary, Temporary)> {
        let (mixed, post) = self.mix_after(x, &layer.attn_site, r, pending, shared)?;
        self.maybe_capture_attn_tap(layer_idx, mixed.ptr(), tap_row_offset, r)?;
        let out = self.mixer(&mixed, &layer.mixer, state, r, pos, expanded)?;
        let post = post.unwrap();
        let (mixed, next) = self.mix_after(x, &layer.mlp_site, r, Some((post.ptr(), out.ptr())), None)?;
        Ok((mixed, next.unwrap()))
    }

    /// Device pointer to `layer`'s `[num_experts] u8` REAP live-expert mask, or `0` if unpruned.
    #[inline]
    pub(super) fn layer_live_mask(&self, layer: usize) -> CuDevicePtr {
        self.live_masks
            .as_ref()
            .map_or(0, |b| b.at(layer * self.dims.num_experts))
    }

    /// `miss` = (layer map, mask): also store which picks the map has no slot for (r == 1).
    /// `layer = Some(l)` applies `l`'s REAP live-expert mask if pruned; `None` is for standalone MTP.
    #[allow(clippy::too_many_arguments)]
    fn route(&self, x: &DeviceBuf, m: &Moe, layer: Option<usize>, picks: &DeviceBuf, weights: &DeviceBuf, r: usize,
             miss: Option<(CuDevicePtr, CuDevicePtr)>) -> Result<()> {
        let dims = self.dims;
        let live_mask = layer.map_or(0, |l| self.layer_live_mask(l));
        if let (1, Some((map, missing)), true) = (r, miss, dims.uses_default_routing() && fused_route()) {
            let logits = self.temp(dims.num_experts * 4)?;
            self.q.q4_route_one(&self.s, x.ptr(), m.router.ptr(), logits.ptr(), picks.ptr(),
                weights.ptr(), map, missing, self.route_counter.ptr(), None, live_mask)?;
            return Ok(());
        }
        let logits = if r >= 128 && router_tc() {
            let out = self.temp(r * dims.num_experts * 4)?;
            self.op.router_tc(&self.s, x.ptr(), m.router.ptr(), out.ptr(), r)?;
            out
        } else if r > 1 && r <= EXACT_ROWS && self.exact_rows.get() && verify_router() {
            // Verify rows: one router weight read for all rows, each row as the one-row router.
            let out = self.temp(r * dims.num_experts * 4)?;
            self.op.router_rows(&self.s, x.ptr(), m.router.ptr(), out.ptr(), r)?;
            out
        } else {
            self.project(x, &m.router, dims.d, dims.num_experts, r, Projection::Plain)?
        };
        if live_mask != 0 {
            self.q.mask_router_logits(
                &self.s, logits.ptr(), live_mask, r, dims.num_experts, dims.num_experts,
            )?;
        }
        self.q.softmax_topk_missing_calibrated(
            &self.s, logits.ptr(), picks.ptr(), weights.ptr(), r, dims.num_experts, dims.top_k, dims.norm_k, miss)?;
        Ok(())
    }

    /// One-row `route` followed by `publish_routes(.., row, missing, Some(groups))`.
    #[allow(clippy::too_many_arguments)]
    fn route_publish(&self, x: &DeviceBuf, m: &Moe, layer: usize, picks: &DeviceBuf, weights: &DeviceBuf, map: CuDevicePtr,
                     missing: CuDevicePtr, row: CuDevicePtr, groups: [CuDevicePtr; 4]) -> Result<()> {
        let dims = self.dims;
        if dims.uses_default_routing() && fused_route() {
            let logits = self.temp(dims.num_experts * 4)?;
            self.q.q4_route_one(&self.s, x.ptr(), m.router.ptr(), logits.ptr(), picks.ptr(),
                weights.ptr(), map, missing, self.route_counter.ptr(), Some((row, groups)),
                self.layer_live_mask(layer))?;
            return Ok(());
        }
        self.route(x, m, Some(layer), picks, weights, 1, None)?;
        self.op.publish_routes(&self.s, picks.ptr(), map, row, missing, Some(groups))?;
        Ok(())
    }

    fn trace_routes(&self, layer: usize, x: &DeviceBuf, ids: &[i32], weights: &DeviceBuf) -> Result<()> {
        let Some(dir) = &self.reap_trace_dir else { return Ok(()) };
        let hidden = self.read::<f32>(x)?;
        let mut bf16 = vec![0; ids.len() / self.dims.top_k * self.dims.d];
        let n = bf16.len();
        m3tis_format::exl3_ref::f32_slice_to_bf16(&hidden[..n], &mut bf16);
        let weights = self.read::<f32>(weights)?;
        let mut out = std::fs::OpenOptions::new().create(true).append(true)
            .open(dir.join(format!("layer_{layer:02}.bin")))?;
        m3tis_format::reap::write_trace_frame(&mut out, layer, self.dims.d, self.dims.top_k,
            &bf16, ids, &weights[..ids.len()])?;
        Ok(())
    }

    fn demand(&self, runtime: &mut MoeRuntime, i: usize, ids: &[i32]) -> Result<usize> {
        let e = self.dims.num_experts;
        let base = i * e;
        // Release records the last use of each expert in row order.
        let mut seen = [false; 512];
        let mut keys = Vec::with_capacity(ids.len().min(e));
        for &id in ids.iter().rev() {
            if !(0..e as i32).contains(&id) {
                return Err(format!("Qwen4 router produced out-of-range expert ID {id} in layer {i}").into());
            }
            let expert = id as usize;
            if runtime.pool.catalog.entries[base + expert].is_pruned() {
                return Err(format!("Qwen4 router selected pruned expert {expert} in layer {i}").into());
            }
            if !std::mem::replace(&mut seen[expert], true) {
                keys.push(base + expert);
            }
        }
        keys.reverse();
        runtime
            .pool
            .demand_with_scales(&self.s, base, e, &keys, &mut runtime.scales)?;
        runtime.pool.flush_dev_map_if_dirty(&self.s)?;
        Ok(keys.len())
    }

    fn routed(&self, x: &DeviceBuf, runtime: &MoeRuntime, i: usize, picks: &DeviceBuf,
              weights: &DeviceBuf, r: usize, unique: usize) -> Result<Temporary> {
        self.routed_inner(x, runtime, i, picks, weights, r, unique, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn routed_reap(
        &self,
        x: &DeviceBuf,
        runtime: &MoeRuntime,
        i: usize,
        picks: &DeviceBuf,
        weights: &DeviceBuf,
        r: usize,
        unique: usize,
        ids: &[i32],
        reap_bufs: &mut Option<(DeviceBuf, DeviceBuf)>,
        profile: &mut m3tis_format::reap::ReapProfile,
    ) -> Result<Temporary> {
        self.routed_inner(x, runtime, i, picks, weights, r, unique, Some((ids, reap_bufs, profile)))
    }

    #[allow(clippy::too_many_arguments)]
    fn routed_inner(
        &self,
        x: &DeviceBuf,
        runtime: &MoeRuntime,
        i: usize,
        picks: &DeviceBuf,
        weights: &DeviceBuf,
        r: usize,
        unique: usize,
        reap: Option<(&[i32], &mut Option<(DeviceBuf, DeviceBuf)>, &mut m3tis_format::reap::ReapProfile)>,
    ) -> Result<Temporary> {
        let dims = self.dims;
        let p = r * dims.top_k;
        let slots = self.temp(p * 4)?;
        self.remap.remap_i32(
            &self.s,
            picks.ptr(),
            slots.ptr(),
            runtime.pool.dev_map_ptr() + (i * dims.num_experts * 4) as u64,
            p as i32,
            dims.num_experts as i32,
            dims.num_experts as i32,
            runtime.pool.vram_slots() as i32,
        )?;
        let routed = self.temp(r * dims.d * 4)?;
        let view = runtime.view(dims.d, dims.moe_inter, Codebook::Mul1);
        if let Some((ids, reap_bufs, profile)) = reap {
            debug_assert_eq!(ids.len(), p);
            let need_bytes = p * 4;
            let realloc = reap_bufs
                .as_ref()
                .is_none_or(|(sq, ord)| sq.len() < need_bytes || ord.len() < need_bytes);
            if realloc {
                *reap_bufs = Some((self.ctx.alloc_device(need_bytes)?, self.ctx.alloc_device(need_bytes)?));
            }
            let (d_sq, d_ord) = reap_bufs.as_ref().unwrap();
            self.s.memset_d32_async(d_sq.ptr(), 0, p)?;
            self.s.memset_d32_async(d_ord.ptr(), 0, p)?;
            self.experts.run_moe_ext_reap(
                &self.s,
                &view,
                &self.es,
                x.ptr(),
                dims.d,
                InputDType::F32,
                slots.ptr(),
                weights.ptr(),
                routed.ptr(),
                d_sq.ptr(),
                d_ord.ptr(),
                r,
                dims.top_k,
                true,
                unique,
                false,
            )?;
            let mut h_sq = vec![0.0f32; p];
            let mut h_ord = vec![0u32; p];
            let mut h_wts = vec![0.0f32; p];
            unsafe {
                self.s.dtoh_async(h_sq.as_mut_ptr() as *mut u8, d_sq.ptr(), need_bytes)?;
                self.s.dtoh_async(h_ord.as_mut_ptr() as *mut u8, d_ord.ptr(), need_bytes)?;
                self.s.dtoh_async(h_wts.as_mut_ptr() as *mut u8, weights.ptr(), need_bytes)?;
            }
            self.s.synchronize()?;
            let base = i * dims.num_experts;
            for idx in 0..p {
                let l2 = h_sq[idx].max(0.0).sqrt();
                let mx = Exl3MoeKernels::decode_ordered_f32(h_ord[idx]);
                profile.observe(base + ids[idx] as usize, h_wts[idx], l2, mx);
            }
        } else {
            self.experts.run_moe_ext(
                &self.s,
                &view,
                &self.es,
                x.ptr(),
                dims.d,
                InputDType::F32,
                slots.ptr(),
                weights.ptr(),
                routed.ptr(),
                r,
                dims.top_k,
                true,
                unique,
                false,
            )?;
        }
        Ok(routed)
    }

    fn shared(&self, x: &DeviceBuf, m: &Moe, r: usize) -> Result<(Temporary, Temporary)> {
        let dims = self.dims;
        let (gate, up) = self.exl_pair(x, &m.gate, &m.up, r, InputDType::Bf16)?;
        let inter = self.temp(r * dims.shared_inter * 2)?;
        self.linear
            .swiglu_bf16(&self.s, gate.ptr(), up.ptr(), inter.ptr(), r, dims.shared_inter, 0.)?;
        let shared = self.exl(inter.ptr(), InputDType::Bf16, &m.down, r, InputDType::F32)?;
        let sg = self.temp(r * 4)?;
        self.op.small_projections(&self.s, x.ptr(), [m.sg.ptr(), 0], [sg.ptr(), 0], 1, r)?;
        Ok((shared, sg))
    }

    fn moe(&self, x: &DeviceBuf, m: &Moe, runtime: &mut MoeRuntime, i: usize, r: usize)
        -> Result<(Temporary, Vec<i32>)> {
        self.moe_inner(x, m, runtime, i, r, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_reap(
        &self,
        x: &DeviceBuf,
        m: &Moe,
        runtime: &mut MoeRuntime,
        i: usize,
        r: usize,
        reap_bufs: &mut Option<(DeviceBuf, DeviceBuf)>,
        profile: &mut m3tis_format::reap::ReapProfile,
    ) -> Result<(Temporary, Vec<i32>)> {
        self.moe_inner(x, m, runtime, i, r, Some((reap_bufs, profile)))
    }

    fn moe_inner(
        &self,
        x: &DeviceBuf,
        m: &Moe,
        runtime: &mut MoeRuntime,
        i: usize,
        r: usize,
        reap: Option<(&mut Option<(DeviceBuf, DeviceBuf)>, &mut m3tis_format::reap::ReapProfile)>,
    ) -> Result<(Temporary, Vec<i32>)> {
        let dims = self.dims;
        let picks = self.temp(r * dims.top_k * 4)?;
        let weights = self.temp(r * dims.top_k * 4)?;
        self.route(x, m, Some(i), &picks, &weights, r, None)?;
        let ids = self.read::<i32>(&picks)?;
        self.trace_routes(i, x, &ids, &weights)?;
        dump_routes(0, i, &ids);
        let unique = self.demand(runtime, i, &ids)?;
        let routed = match reap {
            Some((reap_bufs, profile)) => {
                self.routed_reap(x, runtime, i, &picks, &weights, r, unique, &ids, reap_bufs, profile)?
            }
            None => self.routed(x, runtime, i, &picks, &weights, r, unique)?,
        };
        runtime.pool.mark_compute_done(&self.s)?;
        let (shared, sg) = self.shared(x, m, r)?;
        self.q.shared_residual_add(&self.s, routed.ptr(), shared.ptr(), sg.ptr(), r, dims.d)?;
        Ok((routed, ids))
    }
}
impl Qwen4ExpModel {
    fn embedding(&self, tokens: &[i32]) -> Result<DeviceBuf> {
        self.embedding_with_vision(tokens, 0, &[])
    }
    fn embedding_with_vision(
        &self,
        tokens: &[i32],
        pos0: usize,
        vision_spans: &[crate::vision::VisionEmbedSpan<'_>],
    ) -> Result<DeviceBuf> {
        let d = self.dev.dims.d;
        if tokens.is_empty()
            || tokens.len() > self.dev.ds.max_rows
            || tokens.iter().any(|&i| !(0..VOCAB as i32).contains(&i))
        {
            return Err("invalid Qwen4 token or chunk size".into());
        }
        let mut x = vec![0.; tokens.len() * d];
        self.embed.gather_f32(tokens, &mut x);
        if !vision_spans.is_empty() {
            let end = pos0 + tokens.len();
            for sp in vision_spans {
                let sp_end = sp.token_start + sp.token_len;
                let lo = pos0.max(sp.token_start);
                let hi = end.min(sp_end);
                if lo < hi {
                    for tok in lo..hi {
                        let dst_off = (tok - pos0) * d;
                        let src_off = (tok - sp.token_start) * d;
                        for j in 0..d {
                            x[dst_off + j] = crate::vision::bf16_to_f32(sp.embeds_bf16[src_off + j]);
                        }
                    }
                }
            }
        }
        self.dev.upload(&x)
    }
    fn expand(&self, x: &DeviceBuf, r: usize) -> Result<DeviceBuf> {
        let d = &self.dev;
        let dims = d.dims;
        let out = d.ctx.alloc_device(r * dims.hd * 4)?;
        d.op.expand(&d.s, x.ptr(), out.ptr(), dims.d, r * dims.hd)?;
        Ok(out)
    }
    #[cfg(test)]
    fn apply_ple(&self, x: &DeviceBuf, tokens: &[i32], st: &mut Qwen4ExpState) -> Result<()> {
        let bytes = self.store.gather(tokens, &mut st.history)?;
        self.apply_ple_rows(x, &bytes, st)
    }
    fn apply_ple_rows(&self, x: &DeviceBuf, bytes: &[u8], st: &mut Qwen4ExpState) -> Result<()> {
        let d = &self.dev;
        let p = &self.ple;
        let r = bytes.len() / d.dims.ngram_token_bytes;
        let packed = d.upload(bytes)?;
        d.ple_from_device(x, p, packed.ptr(), st.ple_conv.ptr(), r)
    }
    fn block(
        &mut self,
        x: &DeviceBuf,
        st: &mut Qwen4ExpState,
        i: usize,
        pos: usize,
        r: usize,
        row_offset: usize,
    ) -> Result<Vec<i32>> {
        let d = &self.dev;
        let dims = d.dims;
        let l = &self.layers[i];
        let (y, post) = d.mlp_input_layer(x, l, i, row_offset, &mut st.mixers[i], pos, r)?;
        if r == 1 && pregate_dump() {
            // Study only: the next layers' routers on this layer's MoE input.
            for lead in 1..=2 {
                if let Some(next) = self.layers.get(i + lead) {
                    let logits = d.project(&y, &next.moe.router, dims.d, dims.num_experts, 1, Projection::Plain)?;
                    let bits: Vec<i32> = d.read::<f32>(&logits)?.iter().map(|v| v.to_bits() as i32).collect();
                    dump_routes(10 + lead as i32, i + lead, &bits);
                }
            }
        }
        let (o, routes) = if let Some(ref mut profile) = self.reap_profile {
            d.moe_reap(&y, &l.moe, &mut self.moe, i, r, &mut self.reap_bufs, profile)?
        } else {
            d.moe(&y, &l.moe, &mut self.moe, i, r)?
        };
        d.op.apply(&d.s, x.ptr(), post.ptr(), o.ptr(), dims.d, r * dims.hd)?;
        d.maybe_capture_completed_tap(i, x.ptr(), row_offset, r)?;
        Ok(routes)
    }
    fn forward(&mut self, st: &mut Qwen4ExpState, tokens: &[i32]) -> Result<DeviceBuf> {
        self.forward_with_routes(st, tokens, |_, _| {})
    }
    fn forward_multimodal(
        &mut self,
        st: &mut Qwen4ExpState,
        tokens: &[i32],
        vision_spans: &[crate::vision::VisionEmbedSpan<'_>],
        mrope_pos: Option<&[i32]>,
    ) -> Result<DeviceBuf> {
        self.forward_inner(st, tokens, vision_spans, mrope_pos, true, |_, _| {})
    }
    fn forward_with_routes(
        &mut self,
        st: &mut Qwen4ExpState,
        tokens: &[i32],
        observe: impl FnMut(usize, &[i32]),
    ) -> Result<DeviceBuf> {
        self.forward_inner(st, tokens, &[], None, true, observe)
    }

    fn forward_inner(
        &mut self, st: &mut Qwen4ExpState, tokens: &[i32],
        vision_spans: &[crate::vision::VisionEmbedSpan<'_>], mrope_pos: Option<&[i32]>,
        commit_kv: bool, mut observe: impl FnMut(usize, &[i32]),
    ) -> Result<DeviceBuf> {
        let r = tokens.len();
        if !(1..=CHUNK).contains(&r) {
            return Err(format!("Flash-Next chunk must be in 1..={CHUNK}").into());
        }
        if st.position + r > st.max_ctx {
            return Err("Qwen4 context exceeded".into());
        }
        if !self.dev.ark_verify_mode.get() {
            st.ensure_ark_pool_headroom(&self.dev, r)?;
        }
        self.dev.activate_kv_session(st)?;
        let d_mrope = mrope_pos.map(|mp| self.dev.upload(mp)).transpose()?;
        let width = |st: &Qwen4ExpState, remaining| {
            if commit_kv { st.tile_rows(st.position, remaining) } else { remaining }
        };
        let split = width(st, r) < r;
        let output = split.then(|| self.dev.ctx.alloc_device(r * self.dev.dims.hd * 4)).transpose()?;
        let mut routes_by_layer = if split { vec![Vec::new(); self.layers.len()] } else { Vec::new() };
        let mut offset = 0;
        while offset < r {
            let n = width(st, r - offset);
            let pos = st.position;
            let part = &tokens[offset..offset + n];
            let mut pending = if self.layers.len() > 1 { Some(self.store.start(part, st.history)?) } else { None };
            let x = self.expand(&self.embedding_with_vision(part, pos, vision_spans)?, n)?;
            for i in 0..self.layers.len() {
                if i == 1 {
                    let packed = pending.take().expect("layer one n-grams").finish(&mut st.history)?;
                    self.apply_ple_rows(&x, &packed, st)?;
                }
                self.dev.mrope_pos.set(d_mrope.as_ref().map_or(0, |b| b.at(offset * 12)));
                let routes = self.block(&x, st, i, pos, n, offset);
                self.dev.mrope_pos.set(0);
                if split { routes_by_layer[i].extend(routes?); } else { observe(i, &routes?); }
            }
            if commit_kv { st.commit_kv(&self.dev, pos, n)?; }
            if !self.dev.ark_verify_mode.get() && self.dev.is_ark_gdn() {
                st.ark_pool_safe_steps = st.ark_pool_safe_steps.saturating_sub(n);
            }
            st.position += n;
            let Some(dest) = &output else {
                if let Some(ref mut prof) = self.reap_profile {
                    prof.add_tokens(r as u64);
                }
                return Ok(x);
            };
            self.dev.s.dtod_async(dest.at(offset * self.dev.dims.hd * 4), x.ptr(), x.len())?;
            offset += n;
        }
        if let Some(ref mut prof) = self.reap_profile {
            prof.add_tokens(r as u64);
        }
        for (layer, routes) in routes_by_layer.iter().enumerate() { observe(layer, routes); }
        Ok(output.expect("split forward output"))
    }
    /// Submit every router in the layer before reading its decisions. The mixer and MoE
    /// keep their original row geometry. One host fence now serves all tiles in this layer.
    /// `carry` holds the previous layer's deferred applies per tile and receives this layer's.
    #[allow(clippy::too_many_arguments)]
    fn prefill_layer(&mut self, st: &mut Qwen4ExpState, streams: &[DeviceBuf],
                     workspace: &[PrefillTile], all_picks: &DeviceBuf, layer: usize, ngram_rows: &mut NgramRows, plan: Option<&m3tis_cache::LayerPrefetchPlan>,
                     carry: &mut [Option<Deferred>], d_mrope: Option<&DeviceBuf>, kv_storage: Option<&DeviceBuf>) -> Result<()> {
        let mut expanded = kv_storage.map(Q4PrefillKv::new);
        let mut packed = None;
        let mut uploaded = None;
        if layer == 1 {
            match std::mem::replace(ngram_rows, NgramRows::None) {
                NgramRows::Gathering(pending) => {
                    let bytes = pending.finish(&mut st.history)?;
                    if overlap() { uploaded = Some(self.dev.upload(&bytes)?); }
                    packed = Some(bytes);
                }
                NgramRows::Device(rows) => {
                    let (_, _, done) = self.ple_side.as_ref().expect("n-gram side stream");
                    self.dev.s.wait(done)?;
                    *ngram_rows = NgramRows::Device(rows);
                }
                NgramRows::None => {}
            }
        }
        let on_device = match (&uploaded, &*ngram_rows) {
            (Some(rows), _) | (None, NgramRows::Device(rows)) if layer == 1 => Some(rows.ptr()),
            _ => None,
        };
        let dims = self.dev.dims;
        let tb = dims.ngram_token_bytes;
        for ((x, tile), pending) in streams.iter().zip(workspace).zip(carry.iter_mut()) {
            let rows = tile.rows;
            let pending = pending.take();
            if let Some(base) = on_device {
                let at = base + (tile.start * tb) as CuDevicePtr;
                self.dev.ple_from_device(x, &self.ple, at, st.ple_conv.ptr(), rows)?;
            } else if let Some(packed) = &packed {
                let start = tile.start * tb;
                self.apply_ple_rows(x, &packed[start..start + rows * tb], st)?;
            }
            let d = &self.dev;
            let l = &self.layers[layer];
            let (mixed, post) = {
                let _mr = MropeGuard::set(
                    &d.mrope_pos,
                    d_mrope.map_or(0, |mr| mr.at(tile.start * 3 * 4)),
                );
                d.mlp_input_after_layer(x, l, layer, tile.start, &mut st.mixers[layer], st.position + tile.start, rows,
                    pending.as_ref().map(|p| (tile.post.ptr(), p.sub)), None, expanded.as_mut())?
            };
            st.mixers[layer].commit_trunk_kv(d, st.kv_session.as_deref().copied(), st.position + tile.start, rows)?;
            drop(pending);
            d.s.dtod_async(tile.mixed.ptr(), mixed.ptr(), tile.mixed.len())?;
            d.s.dtod_async(tile.post.ptr(), post.ptr(), tile.post.len())?;
            d.route(&tile.mixed, &l.moe, Some(layer), &tile.picks, &tile.weights, rows, None)?;
            d.s.dtod_async(all_picks.at(tile.start * dims.top_k * 4), tile.picks.ptr(), tile.picks.len())?;
        }
        let d = &self.dev;
        let pre_count = if overlap() { workspace.len().min(PRE_SHARED) } else { 0 };
        let mut pre = Vec::with_capacity(pre_count);
        let ids = if pre_count > 0 {
            if self.route_host.as_ref().is_none_or(|(host, _)| host.len() < all_picks.len()) {
                self.route_host = Some((d.ctx.alloc_pinned(all_picks.len())?, d.ctx.event()?));
            }
            let (host, done) = self.route_host.as_mut().expect("route landing buffer");
            unsafe { d.s.dtoh_async(host.as_mut_ptr(), all_picks.ptr(), all_picks.len())? };
            done.record(&d.s)?;
            for tile in &workspace[..pre_count] {
                pre.push(Some(d.shared(&tile.mixed, &self.layers[layer].moe, tile.rows)?));
            }
            done.synchronize()?;
            host.as_slice()[..all_picks.len()].chunks_exact(4)
                .map(|b| i32::from_ne_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<_>>()
        } else {
            d.read::<i32>(all_picks)?
        };
        dump_routes(0, layer, &ids);
        let lease_layer = self.moe.pool.can_lease_layer(layer);
        let next = all_picks.len() >= 2048 * dims.top_k * 4 && layer + 1 < self.layers.len();
        let tap_completed = d.captures_completed_tap(layer);
        let defer = defer_apply() && layer >= 1 && layer + 1 < self.layers.len() && !tap_completed;
        if lease_layer {
            d.demand(&mut self.moe, layer, &ids)?;
        }
        // Leave the final partial 64-row tile on its original split-K path.
        // Bypass `CompactMoe` during REAP calibration so every tile records exact unweighted FP32 stats.
        let mut first = 0;
        while lease_layer && self.reap_profile.is_none() && d.reap_trace_dir.is_none() && first < workspace.len() {
            let begin = workspace[first].start;
            let count = workspace[first..].iter().take_while(|tile|
                tile.rows.is_multiple_of(CHUNK) && tile.start + tile.rows - begin <= self.compact.rows()
            ).count();
            if count == 0 { break; }
            let end = first + count;
            let limit = workspace[end - 1].start + workspace[end - 1].rows;
            if limit - begin < CHUNK * 2 { break; }
            // This run overwrites `compact.output`, so apply what an earlier run left behind.
            for ((x, tile), pending) in streams.iter().zip(workspace).zip(carry.iter_mut()) {
                if let Some(p) = pending.take() {
                    d.op.apply(&d.s, x.ptr(), tile.post.ptr(), p.sub, dims.d, tile.rows * dims.hd)?;
                }
            }
            self.compact.run(d, &self.moe, layer, &workspace[first..end],
                &ids[begin * dims.top_k..limit * dims.top_k], all_picks.at(begin * dims.top_k * 4))?;
            for (index, (x, tile)) in streams[first..end].iter().zip(&workspace[first..end]).enumerate() {
                let out = self.compact.output.at((tile.start - begin) * dims.d * 4);
                let (shared, sg) = match pre.get_mut(first + index).and_then(Option::take) {
                    Some(done) => done,
                    None => d.shared(&tile.mixed, &self.layers[layer].moe, tile.rows)?,
                };
                d.q.shared_residual_add(&d.s, out, shared.ptr(), sg.ptr(), tile.rows, dims.d)?;
                if defer {
                    carry[first + index] = Some(Deferred { sub: out, _keep: None });
                } else {
                    d.op.apply(&d.s, x.ptr(), tile.post.ptr(), out, dims.d, tile.rows * dims.hd)?;
                    d.maybe_capture_completed_tap(layer, x.ptr(), tile.start, tile.rows)?;
                }
            }
            first = end;
        }
        for (index, (x, tile)) in streams[first..].iter().zip(&workspace[first..]).enumerate() {
            let rows = tile.rows;
            let route = &ids[tile.start * dims.top_k..(tile.start + rows) * dims.top_k];
            d.trace_routes(layer, &tile.mixed, route, &tile.weights)?;
            let unique = if lease_layer {
                let mut seen = [false; 512];
                route.iter().filter(|&&e| !std::mem::replace(&mut seen[e as usize], true)).count()
            } else { d.demand(&mut self.moe, layer, route)? };
            let out = if let Some(ref mut profile) = self.reap_profile {
                d.routed_reap(
                    &tile.mixed,
                    &self.moe,
                    layer,
                    &tile.picks,
                    &tile.weights,
                    rows,
                    unique,
                    route,
                    &mut self.reap_bufs,
                    profile,
                )?
            } else {
                d.routed(&tile.mixed, &self.moe, layer, &tile.picks, &tile.weights, rows, unique)?
            };
            let (shared, sg) = match pre.get_mut(first + index).and_then(Option::take) {
                Some(done) => done,
                None => d.shared(&tile.mixed, &self.layers[layer].moe, rows)?,
            };
            d.q.shared_residual_add(&d.s, out.ptr(), shared.ptr(), sg.ptr(), rows, dims.d)?;
            if defer {
                carry[first + index] = Some(Deferred { sub: out.ptr(), _keep: Some(out) });
            } else {
                d.op.apply(&d.s, x.ptr(), tile.post.ptr(), out.ptr(), dims.d, rows * dims.hd)?;
                d.maybe_capture_completed_tap(layer, x.ptr(), tile.start, rows)?;
            }
            if !lease_layer { self.moe.pool.mark_compute_done(&d.s)?; }
        }
        if layer == 0 && overlap() { self.upload_ngram_early(ngram_rows, st)?; }
        // Stage the next layer only after this layer's MoE kernels are queued. Issuing its
        // ~320 expert copies takes the host 1-2 ms, which would otherwise idle the GPU. The
        // copies still wait for the previous layer's `mark_compute_done`, as before.
        if lease_layer && next {
            self.moe.pool.stage_next_prefill_layer(layer, layer + 1, &mut self.moe.scales)?;
        }
        if next && let Some(plan) = plan {
            // Current-layer kernels are already queued before the first wait for next-layer disk I/O.
            self.moe.pool.accept_prefetched_layer(plan, layer + 1)?;
            if lease_layer {
                self.moe.pool.stage_next_prefill_layer(layer, layer + 1, &mut self.moe.scales)?;
            }
        }
        Ok(())
    }

    /// Copy layer one's n-gram rows up on the side stream if the worker has finished. Runs after
    /// layer zero's MoE is queued (the host copy into pinned memory overlaps it) and before
    /// layer one's expert copies, which would otherwise queue ahead of it on the copy engine.
    fn upload_ngram_early(&mut self, ngram_rows: &mut NgramRows, st: &mut Qwen4ExpState) -> Result<()> {
        let NgramRows::Gathering(pending) = std::mem::replace(ngram_rows, NgramRows::None) else { return Ok(()) };
        let bytes = match pending.try_finish(&mut st.history)? {
            Ok(bytes) => bytes,
            Err(pending) => {
                *ngram_rows = NgramRows::Gathering(pending);
                return Ok(());
            }
        };
        if self.ple_side.as_ref().is_none_or(|(_, host, _)| host.len() < bytes.len()) {
            let ctx = &self.dev.ctx;
            self.ple_side = Some((ctx.stream()?, ctx.alloc_pinned(bytes.len())?, ctx.event()?));
        }
        let (side, host, done) = self.ple_side.as_mut().expect("n-gram side stream");
        host.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
        let rows = self.dev.ctx.alloc_device(bytes.len())?;
        unsafe { side.htod_async(rows.ptr(), host.as_mut_ptr(), bytes.len())? };
        done.record(side)?;
        *ngram_rows = NgramRows::Device(rows);
        Ok(())
    }

    /// Visit all tiles in token order within each layer. Each recurrent, KV and PLE state sees
    /// exactly the same rows as in successive calls to forward(). Only residuals span tiles.
    fn prefill_batch(&mut self, st: &mut Qwen4ExpState, tokens: &[i32]) -> Result<DeviceBuf> {
        self.prefill_batch_multimodal(st, tokens, &[], None)
    }

    fn prefill_batch_multimodal(
        &mut self,
        st: &mut Qwen4ExpState,
        tokens: &[i32],
        vision_spans: &[crate::vision::VisionEmbedSpan<'_>],
        mrope_pos: Option<&[i32]>,
    ) -> Result<DeviceBuf> {
        if tokens.len() <= CHUNK {
            return self.forward_multimodal(st, tokens, vision_spans, mrope_pos);
        }
        let streams = self.prefill_streams_multimodal(st, tokens, vision_spans, mrope_pos)?;
        self.prefill_tail(streams, tokens.len())
    }

    fn prefill_tail(&self, mut tiles: Vec<DeviceBuf>, rows: usize) -> Result<DeviceBuf> {
        let mut remaining = ((rows - 1) % CHUNK + 1) * self.dev.dims.hd * 4;
        if tiles.last().is_some_and(|t| t.len() == remaining) { return Ok(tiles.pop().unwrap()); }
        let tail = self.dev.ctx.alloc_device(remaining)?;
        for tile in tiles.iter().rev() {
            let len = remaining.min(tile.len());
            remaining -= len;
            self.dev.s.dtod_async(tail.at(remaining), tile.at(tile.len() - len), len)?;
            if remaining == 0 { break; }
        }
        Ok(tail)
    }

    /// Run a multi-tile prefill and return every tile's residual streams in token order.
    fn prefill_streams(&mut self, st: &mut Qwen4ExpState, tokens: &[i32]) -> Result<Vec<DeviceBuf>> {
        self.prefill_streams_multimodal(st, tokens, &[], None)
    }

    fn prefill_streams_multimodal(
        &mut self,
        st: &mut Qwen4ExpState,
        tokens: &[i32],
        vision_spans: &[crate::vision::VisionEmbedSpan<'_>],
        mrope_pos: Option<&[i32]>,
    ) -> Result<Vec<DeviceBuf>> {
        if tokens.len() > PREFILL_BATCH || tokens.len() > st.max_ctx - st.position {
            return Err("Flash-Next prefill batch exceeds capacity".into());
        }
        st.ensure_ark_pool_headroom(&self.dev, tokens.len())?;
        self.dev.activate_kv_session(st)?;
        let d_mrope = match mrope_pos {
            Some(mp) => Some(self.dev.upload(mp)?),
            None => None,
        };
        // Declared before `_wide` so the early n-gram buffer is freed after the trim's device wait.
        let mut ngram_rows = if self.layers.len() > 1 {
            NgramRows::Gathering(self.store.start(tokens, st.history)?)
        } else { NgramRows::None };
        let _wide = self.dev.scratch.widen();
        let width = if (0..self.layers.len()).all(|i| self.moe.pool.can_lease_layer(i)) {
            self.dev.ds.max_rows / CHUNK * CHUNK
        } else { CHUNK };
        let mut streams = Vec::with_capacity(tokens.len().div_ceil(width) + 1);
        let mut workspace = Vec::with_capacity(streams.capacity());
        let mut start = 0;
        while start < tokens.len() {
            let remaining = tokens.len() - start;
            let rows = if remaining < CHUNK { remaining } else { remaining.min(width) / CHUNK * CHUNK };
            let rows = st.tile_rows(st.position + start, rows);
            streams.push(self.expand(
                &self.embedding_with_vision(&tokens[start..start + rows], st.position + start, vision_spans)?,
                rows,
            )?);
            workspace.push(PrefillTile::new(&self.dev, start, rows)?);
            start += rows;
        }
        let all_picks = self.dev.temp(tokens.len() * self.dev.dims.top_k * 4)?;
        let mut carry: Vec<Option<Deferred>> = workspace.iter().map(|_| None).collect();
        // Amortize Q4 expansion over a large batch. Reuse one allocation across
        // layers, without taking space reserved for the desktop and activations.
        let end = st.position + tokens.len();
        let bytes = end * Q4PrefillKv::TOKEN_BYTES;
        let kv_storage = if tokens.len() >= 2048 && end > DENSE_LIMIT
            && self.dev.dims.attn_heads == 16 && self.dev.decode_position == 0 && attn_tc()
            && self.dev.kv_pool.is_none() && self.dev.ddr5_kv.is_none()
            && st.first_kv().and_then(TieredKvLayer::f16_view).is_some_and(|v| v.cold_fmt == ColdKvFormat::WhtQ4)
            && self.dev.ctx.mem_info()?.0 >= VRAM_HEADROOM + bytes
        {
            match self.dev.ctx.alloc_device(bytes) {
                Ok(buf) => Some(buf),
                Err(e) if e.code == 2 => None, // CUDA_ERROR_OUT_OF_MEMORY: use tiered attention.
                Err(e) => return Err(e.into()),
            }
        } else { None };
        let plan = if tokens.len() >= 2048 {
            self.moe.pool.start_layer_prefetch(self.layers.len())
        } else { None };
        let result = (|| -> Result<()> {
            if let Some(plan) = &plan { self.moe.pool.accept_prefetched_layer(plan, 0)?; }
            for i in 0..self.layers.len() {
                self.prefill_layer(st, &streams, &workspace, &all_picks, i, &mut ngram_rows, plan.as_ref(),
                    &mut carry, d_mrope.as_ref(), kv_storage.as_ref())?;
                self.moe.pool.mark_compute_done(&self.dev.s)?;
            }
            Ok(())
        })();
        if plan.is_some() { self.moe.pool.finish_layer_prefetch(); }
        result?;
        if self.dev.is_ark_gdn() {
            st.ark_pool_safe_steps = st.ark_pool_safe_steps.saturating_sub(tokens.len());
        }
        if let Some(ref mut prof) = self.reap_profile {
            prof.add_tokens(tokens.len() as u64);
        }
        st.position += tokens.len();
        Ok(streams)
    }
    fn prefill_batch_multimodal_with_taps(
        &mut self,
        st: &mut Qwen4ExpState,
        tokens: &[i32],
        vision_spans: &[crate::vision::VisionEmbedSpan<'_>],
        mrope_pos: Option<&[i32]>,
    ) -> Result<(DeviceBuf, DeviceBuf)> {
        let capture = self
            .dflash_taps
            .as_ref()
            .ok_or("prefill_batch_multimodal_with_taps called without DFlash target layers")?;
        let taps = self
            .dev
            .ctx
            .alloc_device(tokens.len() * capture.layers.len() * self.dev.dims.d * 2)?;
        *self.dev.tap_capture.borrow_mut() = Some(TapCapture::new(
            taps.ptr(),
            capture,
            self.layers.len(),
        ));
        let res = self.prefill_batch_multimodal(st, tokens, vision_spans, mrope_pos);
        *self.dev.tap_capture.borrow_mut() = None;
        Ok((res?, taps))
    }

    fn last_device_logits(&self, x: &DeviceBuf, r: usize) -> Result<Temporary> {
        let (mixed, _) = self.dev.mix(x, &self.final_site, r)?;
        self.device_logits_row(&mixed, r - 1)
    }

    #[cfg(test)]
    fn last_logits(&self, x: &DeviceBuf, r: usize) -> Result<Vec<f32>> {
        let scores = self.last_device_logits(x, r)?;
        self.dev.read(&scores)
    }

    #[cfg(test)]
    fn logits_row(&self, mixed: &DeviceBuf, row: usize) -> Result<Vec<f32>> {
        let scores = self.device_logits_row(mixed, row)?;
        self.dev.read(&scores)
    }

    fn device_logits_row(&self, mixed: &DeviceBuf, row: usize) -> Result<Temporary> {
        let d = &self.dev;
        d.exl(
            mixed.at(row * d.dims.d * 4),
            InputDType::F32,
            &self.head,
            1,
            InputDType::F32,
        )
    }
}

struct PrefillTile {
    start: usize,
    rows: usize,
    mixed: DeviceBuf,
    post: DeviceBuf,
    picks: DeviceBuf,
    weights: DeviceBuf,
}

impl PrefillTile {
    fn new(d: &Device, start: usize, rows: usize) -> Result<Self> {
        let dims = d.dims;
        Ok(Self {
            start, rows,
            mixed: d.ctx.alloc_device(rows * dims.d * 4)?,
            post: d.ctx.alloc_device(rows * 4 * 4)?,
            picks: d.ctx.alloc_device(rows * dims.top_k * 4)?,
            weights: d.ctx.alloc_device(rows * dims.top_k * 4)?,
        })
    }
}

enum SamplerInput {
    Greedy(i32),
    Scores(Vec<f32>),
}

pub struct Qwen4ExpEngine {
    graphs: Option<DecodeGraphs>,
    model: Qwen4ExpModel,
    state: Qwen4ExpState,
    summary: LoadSummary,
    chunk: usize,
    ckpt_dir: PathBuf,
    vision: Option<crate::vision::VisionSpec>,
    /// Pre-gate counters at the last log line (serve is stopped by a signal, so the
    /// graph's drop-time line never prints there).
    pregate_logged: [u64; 4],
    /// generate_mtp / generate_dflash rollback snapshot, allocated once at load when a drafter is present.
    mtp_snapshot: Option<spec::Snapshot>,
    /// Optional external DFlash / DFlash2 standalone speculative drafter.
    drafter: Option<DFlashGenDrafter>,
    /// Rolling host-RAM BF16 fused context log for instant DFlash2 prefix-cache restore.
    drafter_ctx_log: Vec<u16>,
    /// Live, host-RAM, and persistent NVMe prefix cache.
    prefix_cache: prefix_cache::PrefixCache,
    /// Persistent trigram lookup index with warm forward cursor (`M3TIS_DISABLE_NGRAM=1` disables).
    ngram_index: crate::ngram_index::FlatNgramIndex,
    use_ngram_lookup: bool,
}
impl Qwen4ExpEngine {
    pub fn load(
        ctx: &Arc<CudaContext>,
        dir: &Path,
        pack: &Path,
        opts: &LoadOptions,
    ) -> Result<Self> {
        opts.reject_weight_patch()?;
        let start = Instant::now();
        if !opts.disable_drafter
            && let Some(ref d) = opts.drafter_dir
            && !is_dflash_dir(d)
        {
            return Err("Flash-Next only supports DFlash / DFlash2 standalone drafters".into());
        }
        if !(1..=MAX_CONTEXT).contains(&opts.max_ctx) {
            return Err(format!("Flash-Next context must be in 1..={MAX_CONTEXT}").into());
        }
        let (model, state, vision, drafter) = Qwen4ExpModel::load(ctx, dir, pack, opts, None)?;
        if let Some(ref label) = model.lora_label {
            eprintln!(
                "[lora] loaded {} ({} attention pairs, {:.1} MiB F32 runtime side-branch)",
                label,
                model.lora_pairs,
                model.lora_bytes as f64 / (1024.0 * 1024.0),
            );
        }
        if let Some(ref v) = vision {
            eprintln!("[vision] detected {} (0 MiB idle VRAM)", v.arch_name());
        }
        if let Some(ref dr) = drafter {
            eprintln!(
                "[dflash2] loaded {} ({:.1} MiB VRAM, block={}, layers={:?})",
                if dr.cfg.is_dflash2 { "DFlash2" } else { "DFlash" },
                dr.vram_bytes as f64 / (1024.0 * 1024.0),
                dr.cfg.block_size,
                dr.cfg.target_layer_ids,
            );
        }
        let vision_tag = vision
            .as_ref()
            .map(crate::vision::VisionSpec::fingerprint_tag)
            .unwrap_or_default();
        let dflash_id = drafter.as_ref().zip(model.dflash_taps.as_ref()).map(|(d, taps)| {
            (d.cfg.config_digest, d.content_digest, d.pack_mode, taps.source.fingerprint_tag())
        });
        let disk = prefix_cache::open_disk_store(
            pack,
            model.pack_meta.as_ref(),
            &model,
            opts.max_ctx,
            opts.prefix_cache_dir.as_deref(),
            opts.prefix_cache_max_gib,
            &vision_tag,
            dflash_id,
        );
        Self::from_parts(model, state, opts, start, disk, dir.to_path_buf(), vision, drafter)
    }
    #[cfg(test)]
    fn from_model(model: Qwen4ExpModel, opts: &LoadOptions, start: Instant) -> Result<Self> {
        let state = model.new_state(opts.max_ctx)?;
        Self::from_parts(model, state, opts, start, None, PathBuf::new(), None, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        mut model: Qwen4ExpModel,
        mut state: Qwen4ExpState,
        opts: &LoadOptions,
        start: Instant,
        disk: Option<crate::prefix_disk::DiskPrefixStore>,
        ckpt_dir: PathBuf,
        vision: Option<crate::vision::VisionSpec>,
        drafter: Option<DFlashGenDrafter>,
    ) -> Result<Self> {
        let graphs = if std::env::var_os("M3TIS_NO_GRAPH").is_some() {
            None
        } else {
            Some(DecodeGraphs::capture(&mut model, &mut state)?)
        };
        let mtp_snapshot = if model.mtp.is_some() || drafter.is_some() {
            Some(spec::Snapshot::new(&model.dev, &state)?)
        } else {
            None
        };
        let pager_bytes = model.dev.kv_pool.as_ref().map_or(0, |pool| pool.borrow().vram_bytes())
            + model.dev.ddr5_kv.as_ref().map_or(0, |pool| pool.borrow().vram_bytes());
        let ark_scratch_bytes = model
            .dev
            .ark_gdn
            .as_deref()
            .map_or(0, |ark| ark.scratch.vram_bytes());
        let state_bytes = state.ple_conv.len()
            + pager_bytes
            + ark_scratch_bytes
            + state
                .mixers
                .iter()
                .map(|m| match m {
                    MixerState::Gdn { conv, recurrent } => conv.len() + recurrent.len(),
                    MixerState::Attn { kv, index, .. } => {
                        kv.vram_bytes()
                            + index
                                .as_ref()
                                .map_or(0, |p| p.raw.len() + p.pooled.len() + p.selected.len()
                                    + p.paging.as_ref().map_or(0, |paging| paging.tail_counts.len()))
                    }
                    MixerState::ArkGdn { state, verify, .. } => state.vram_bytes() + verify.vram_bytes(),
                })
                .sum::<usize>();
        let pool = &model.moe.pool;
        let (vram_hot_slots, vram_cold_slots) = pool.vram_hot_cold_slots();
        let (ram_hot_slots, ram_cold_slots) = pool.ram_hot_cold_slots();
        let mib = 1024. * 1024.;
        let summary = LoadSummary {
            load_secs: start.elapsed().as_secs_f64(),
            dense_vram_mib: model.dense_bytes as f64 / mib,
            state_vram_mib: state_bytes as f64 / mib,
            expert_vram_mib: pool.expert_vram_bytes() as f64 / mib,
            drafter_vram_mib: (model.mtp_bytes + drafter.as_ref().map_or(0, |d| d.vram_bytes)) as f64 / mib,
            vram_slots: pool.vram_slots(),
            vram_hot_slots,
            vram_cold_slots,
            ram_slots: ram_hot_slots + ram_cold_slots,
            ram_hot_slots,
            ram_cold_slots,
            direct_io: pool.is_direct(),
            fixed_io: pool.is_registered_bufs(),
            prewarm_loaded: model.prewarm_loaded,
            prewarm_ram_loaded: model.prewarm_ram_loaded,
            prewarm_secs: model.prewarm_secs,
        };
        let chunk = if opts.prefill_batch == 0 {
            CHUNK
        } else {
            let rows = opts.prefill_batch.min(PREFILL_BATCH);
            // Preserve the original tile boundaries for non-multiple batch limits.
            if rows < CHUNK { rows } else { rows / CHUNK * CHUNK }
        };
        let pfx_slots = opts.prefix_cache_slots;
        let pfx_disk = disk;
        Ok(Self {
            graphs,
            model,
            state,
            summary,
            chunk,
            ckpt_dir,
            vision,
            pregate_logged: [0; 4],
            mtp_snapshot,
            drafter,
            drafter_ctx_log: Vec::new(),
            prefix_cache: prefix_cache::PrefixCache::new(pfx_slots, pfx_disk),
            ngram_index: crate::ngram_index::FlatNgramIndex::new(),
            use_ngram_lookup: !crate::ngram_index::ngram_disabled_from_env(),
        })
    }
    #[inline]
    pub fn is_ark_gdn(&self) -> bool {
        self.model.dev.is_ark_gdn()
    }
    /// Drop cached graphs ONLY when an Ark-GDN global KV pool reallocation invalidated a captured pointer.
    /// Safe to call inside `commit_verified` because pool headroom is reserved before verify, so
    /// `ark_pool_gen` does not change and live `VerifyGraph::x` pointers stay valid for MTP/DFlash drafts.
    #[inline]
    fn drop_stale_graphs(&mut self) {
        if self
            .graphs
            .as_ref()
            .is_some_and(|g| g.ark_pool_gen != self.state.ark_pool_gen)
        {
            self.drop_graphs_synced();
        }
    }
    #[inline]
    fn drop_graphs_synced(&mut self) {
        // Ensure any async graph consumers (e.g. DFlash tap ingest) finish before freeing graph buffers,
        // and evict DFlash ingest graphs keyed by retired tap buffer addresses.
        let _ = self.model.dev.s.synchronize();
        if let Some(ref mut dr) = self.drafter {
            dr.clear_ingest_graphs();
        }
        self.graphs = None;
    }
    /// True when cached graphs must be recaptured before the next step/verify.
    /// When `exact_short_match` is true (between prefill and timed decode), also transitions a full
    /// graph back to a zero-tax short-context graph on a short prompt after an earlier long request.
    #[inline]
    fn graphs_need_ark_refresh(&self, exact_short_match: bool) -> bool {
        let want_short = self.model.dev.ark_gdn.as_deref().is_some_and(|ark| {
            ark.params.min_evict_pos > 0 && self.state.position + 1 <= ark.params.min_evict_pos
        });
        self.graphs.as_ref().is_some_and(|g| {
            g.ark_pool_gen != self.state.ark_pool_gen
                || (g.ark_short_ctx_graph && !want_short)
                || (exact_short_match && g.ark_short_ctx_graph != want_short)
        })
    }
    fn ensure_ark_pool_headroom(&mut self, extra_tokens: usize) -> Result<()> {
        let res = self.state.ensure_ark_pool_headroom(&self.model.dev, extra_tokens);
        // Drop stale graphs immediately even on partial-growth OOM so no freed pointer can survive.
        self.drop_stale_graphs();
        let _ = res?;
        Ok(())
    }
    fn ensure_graphs_fresh(&mut self) -> Result<()> {
        if self.graphs_need_ark_refresh(false) {
            self.drop_graphs_synced();
        }
        if self.graphs.is_none() && std::env::var_os("M3TIS_NO_GRAPH").is_none() {
            self.graphs = Some(DecodeGraphs::capture(&mut self.model, &mut self.state)?);
        }
        Ok(())
    }
    fn refresh_ark_graphs_after_prefill(&mut self, verify_width: Option<usize>, prepare_up_to: bool) -> Result<()> {
        if !self.is_ark_gdn() || !self.graphs_need_ark_refresh(true) {
            return Ok(());
        }
        self.drop_graphs_synced();
        match verify_width {
            Some(w) if prepare_up_to => self.prepare_verify(w),
            Some(w) => self.prepare_verify_width(w),
            None => self.ensure_graphs_fresh(),
        }
    }
    fn commit_ark_gdn_verify(&mut self, pos: usize, accept_len: usize) -> Result<()> {
        if accept_len == 0 || !self.is_ark_gdn() {
            return Ok(());
        }
        self.ensure_ark_pool_headroom(accept_len)?;
        let d = &self.model.dev;
        let ark = d.ark_gdn.as_deref().expect("is_ark_gdn");
        for mixer in &self.state.mixers {
            if let MixerState::ArkGdn { layer_idx, state, verify } = mixer {
                let w = ark
                    .weights
                    .get(*layer_idx)
                    .and_then(Option::as_ref)
                    .ok_or("missing Ark-GDN weights for adapted layer")?;
                ark.ops.commit_ark_gdn_verify_d256(
                    &d.s,
                    &ark.params,
                    w,
                    state,
                    &ark.scratch,
                    verify,
                    accept_len,
                    pos,
                    ArkGdnForceMode::Learned,
                    ark.threshold_scale,
                    0,
                )?;
            }
        }
        self.state.ark_pool_safe_steps = self.state.ark_pool_safe_steps.saturating_sub(accept_len);
        Ok(())
    }
    fn decode_device_logits(&mut self, token: i32) -> Result<Temporary> {
        if self.is_ark_gdn() {
            self.ensure_ark_pool_headroom(1)?;
        }
        if self.model.reap_profile.is_none() && self.model.dev.reap_trace_dir.is_none() {
            self.ensure_graphs_fresh()?;
            if let Some(graphs) = &mut self.graphs {
                let logits = graphs.step(&mut self.model, &mut self.state, token)?;
                if self.model.dev.is_ark_gdn() {
                    self.state.ark_pool_safe_steps = self.state.ark_pool_safe_steps.saturating_sub(1);
                }
                return Ok(logits);
            }
        }
        let x = self.model.forward(&mut self.state, &[token])?;
        self.model.last_device_logits(&x, 1)
    }
    #[cfg(test)]
    fn decode_logits(&mut self, token: i32) -> Result<Vec<f32>> {
        let scores = self.decode_device_logits(token)?;
        let logits = self.model.dev.read(&scores)?;
        self.check_decode()?;
        Ok(logits)
    }
    /// Valid once the last decode step's output has been read back.
    fn check_decode(&self) -> Result<()> {
        self.graphs.as_ref().map_or_else(|| self.model.dev.check_kv_fault(),
            |graphs| graphs.check(&self.model.dev))
    }

    fn sampler_input(&self, logits: &DeviceBuf, greedy: bool) -> Result<SamplerInput> {
        let d = &self.model.dev;
        if greedy {
            let values = d.temp(32 * 4)?;
            let indices = d.temp(32 * 4)?;
            let winner = d.temp(4)?;
            d.q.argmax_f32(&d.s, logits.ptr(), values.ptr(), indices.ptr(), winner.ptr(), 1, VOCAB)?;
            let id = d.read::<i32>(&winner)?[0];
            Ok(SamplerInput::Greedy(if (0..VOCAB as i32).contains(&id) { id } else { 0 }))
        } else {
            Ok(SamplerInput::Scores(d.read(logits)?))
        }
    }
    fn arm_next_ngram_prefetch(
        &self,
        cur_tokens: &[i32],
        next_tokens: Option<&[i32]>,
    ) -> ngram::DeferredPrefetchGuard {
        if self.model.layers.len() > 1 {
            self.model
                .store
                .arm_next_prefetch(self.state.history, cur_tokens, next_tokens)
        } else {
            ngram::DeferredPrefetchGuard::empty()
        }
    }

    /// Consume completed diagnostic tiles before allocating the next prefill batch.
    fn visit_prefill_tiles(&mut self, tokens: &[i32],
        mut visit: impl FnMut(&mut Self, usize, &DeviceBuf, usize) -> Result<()>,
    ) -> Result<()> {
        let row_bytes = self.model.dev.dims.hd * 4;
        let mut start = 0;
        let mut chunks = tokens.chunks(PREFILL_BATCH).peekable();
        while let Some(batch) = chunks.next() {
            let _ngram_pf = self.arm_next_ngram_prefetch(batch, chunks.peek().copied());
            let tiles = if batch.len() <= CHUNK {
                vec![self.model.forward(&mut self.state, batch)?]
            } else {
                self.model.prefill_streams(&mut self.state, batch)?
            };
            for tile in tiles {
                let rows = tile.len() / row_bytes;
                visit(self, start, &tile, rows)?;
                start += rows;
            }
        }
        Ok(())
    }

    /// Teacher-forced next-token logits for quality checks. Prefills `tokens[..split]`
    /// and reports the logits of every prompt row `p` with `p % stride == stride - 1`
    /// (row `p` predicts token `p + 1`). Then feeds `tokens[split..]` one at a time through the
    /// decode path and reports the logits after each. `on_logits(p, logits, decode_path)`.
    pub fn teacher_forced(&mut self, tokens: &[i32], split: usize, stride: usize,
                          on_logits: &mut dyn FnMut(usize, &[f32], bool) -> Result<()>) -> Result<()> {
        if split == 0 || split > tokens.len() || stride == 0 || tokens.len() > self.max_ctx()
            || tokens.iter().any(|&id| !(0..VOCAB as i32).contains(&id)) {
            return Err("invalid teacher-forced request".into());
        }
        self.reset()?;
        self.visit_prefill_tiles(&tokens[..split], |engine, start, x, rows| {
            let (mixed, _) = engine.model.dev.mix(x, &engine.model.final_site, rows)?;
            for row in 0..rows {
                let p = start + row;
                if p % stride == stride - 1 {
                    let scores = engine.model.device_logits_row(&mixed, row)?;
                    let logits = engine.model.dev.read::<f32>(&scores)?;
                    engine.model.dev.check_kv_fault()?;
                    on_logits(p, &logits, false)?;
                }
            }
            Ok(())
        })?;
        let rows = spec::verify_rows();
        if rows > 0 {
            return self.teacher_forced_verify(tokens, split, rows, on_logits);
        }
        for (p, &token) in tokens.iter().enumerate().skip(split) {
            let scores = self.decode_device_logits(token)?;
            let logits = self.model.dev.read::<f32>(&scores)?;
            self.check_decode()?;
            on_logits(p, &logits, true)?;
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.prefix_cache.invalidate_live();
        self.state.clear_prefill_tail(&mut self.model);
        if self.state.kv_session.is_some() {
            self.state.kv_session = self.model.dev.new_kv_session();
            self.state.last_tail_warmup.clear();
            self.model.dev.activate_kv_session(&self.state)?;
            self.model.dev.reap_kv_sessions()?;
        }
        if let Some(ddr5) = &self.model.dev.ddr5_kv {
            let p = ddr5.borrow();
            if p.check_fault().is_err() {
                p.recover_from_fault(&self.model.dev.s)?;
            }
        }
        let s = &self.model.dev.s;
        let clear = |b: &DeviceBuf| s.memset_d32_async(b.ptr(), 0, b.len() / 4);
        clear(&self.state.ple_conv)?;
        for mixer in &mut self.state.mixers {
            match mixer {
                MixerState::Gdn { conv, recurrent } => { clear(conv)?; clear(recurrent)?; }
                MixerState::Attn { kv, .. } => kv.reset(),
                MixerState::ArkGdn { state, .. } => state.reset(s)?,
            }
        }
        self.state.ark_pool_safe_steps = 0;
        self.drop_stale_graphs();
        self.state.position = 0;
        self.state.rope_delta = 0;
        self.model.dev.rope_delta.set(0);
        self.state.history = [self.model.cfg.eos; 2];
        if let Some(m) = &mut self.model.mtp {
            m.reset_kv(&self.model.dev)?;
        }
        if let Some(ref mut dr) = self.drafter {
            dr.reset(0);
        }
        self.drafter_ctx_log.clear();
        Ok(())
    }
}
impl InferenceEngine for Qwen4ExpEngine {
    fn arch(&self) -> ModelArch {
        self.model.cfg.dims.arch
    }
    fn chat_template(&self) -> ChatTemplateKind {
        self.arch().default_chat_template()
    }
    fn load_summary(&self) -> &LoadSummary {
        &self.summary
    }
    fn decode_settings(&self) -> Option<String> {
        Some(decode_settings(
            self.graphs.as_ref(),
            self.model.mtp.is_some(),
            self.drafter.as_ref().map(|d| d.cfg.block_size),
            self.model.dev.kv_pool.is_some(),
            self.model.lora_label.as_deref(),
            self.model.dev.ark_gdn.as_deref().map(|a| a.desc.as_str()),
        ))
    }
    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }
    fn has_drafter(&self) -> bool {
        self.drafter.is_some() || self.model.mtp.is_some()
    }
    fn pool_stats(&self) -> m3tis_cache::PoolStats {
        self.model.moe.pool.stats
    }
    fn kv_pool_stats(&self) -> Option<SparseKvPoolStats> {
        self.model.dev.kv_pool.as_ref().map(|pool| pool.borrow().stats())
    }
    fn expert_hits(&self) -> &[u64] {
        &self.model.moe.pool.zipf_hits
    }
    fn set_reap_trace_dir(&mut self, dir: Option<&Path>) -> Result<()> {
        if let Some(dir) = dir { std::fs::create_dir_all(dir)?; }
        self.model.dev.reap_trace_dir = dir.map(Path::to_owned);
        Ok(())
    }

    fn set_reap_calibration(&mut self, enable: bool) -> Result<()> {
        if enable {
            self.model.reap_profile = Some(
                m3tis_format::reap::ReapProfile::new(
                    self.model.moe.pool.catalog.layers,
                    self.model.moe.pool.catalog.experts_per_layer,
                )
                .with_top_k(self.model.cfg.dims.top_k),
            );
        } else {
            self.model.reap_profile = None;
            self.model.reap_bufs = None;
        }
        Ok(())
    }
    fn take_reap_profile(&mut self) -> Option<m3tis_format::reap::ReapProfile> {
        self.model.reap_bufs = None;
        self.model.reap_profile.take()
    }
    fn health(&self) -> EngineHealth {
        let p = &self.model.moe.pool;
        EngineHealth {
            arch: self.arch().as_str(),
            pure_attention: false,
            drafter: self.has_drafter(),
            vision: self.vision.is_some(),
            max_ctx: self.max_ctx(),
            vram_slots: self.summary.vram_slots,
            ram_slots: self.summary.ram_slots,
            vram_am_pinned: p.vram_cache.protected_count(),
            ram_am_pinned: p.ram_cache.protected_count(),
            address_protected_layers: m3tis_format::moe_guardrail::MoEAddressGuardrail::for_num_layers(
                self.model.cfg.num_layers,
            )
            .effective_protected_layers(&p.catalog, 0),
        }
    }
    fn vision_spec(&self) -> Option<crate::vision::VisionSpec> {
        self.vision.clone()
    }
    fn encode_images(
        &mut self,
        images: &[m3tis_format::image::DecodedImage],
    ) -> Result<Vec<crate::vision::EncodedImage>> {
        let Some(ref spec) = self.vision else {
            return Err("Flash-Next checkpoint has no vision tower weights".into());
        };
        crate::vision::encode_images_on_demand(
            spec,
            &self.model.dev.ctx,
            &self.model.dev.s,
            &self.model.dev.linear,
            Some(&self.model.dev.experts),
            &self.ckpt_dir,
            images,
        )
    }
    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((248068, 248069))
    }
    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult> {
        let traffic = std::env::var_os("M3TIS_QWEN4_TRAFFIC").is_some();
        // Benchmark only: `M3TIS_QWEN4_FORCE_TOKENS=<file>` (little-endian i32) replaces the
        // sampled tokens with these, so builds with different numerics decode the same text
        // and route the same experts. Each step still samples, so the timing is unchanged.
        let forced: Vec<i32> = match std::env::var_os("M3TIS_QWEN4_FORCE_TOKENS") {
            Some(path) => std::fs::read(path)?
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            None => Vec::new(),
        };
        let writeback_start = self.model.moe.pool.layer_writeback_bytes;
        let initial = self.pool_stats();
        let prompt = req.prompt_tokens;
        if prompt.is_empty()
            || prompt.len() > self.max_ctx()
            || prompt.iter().any(|&id| !(0..VOCAB as i32).contains(&id))
        {
            return Err("invalid Flash-Next prompt length or token id".into());
        }
        let mrope_all: Option<(Vec<i32>, i32)> = if !req.vision_spans.is_empty() {
            let Some(crate::vision::VisionSpec::Qwen3Vl(ref vcfg)) = self.vision else {
                return Err("Flash-Next checkpoint has no vision tower weights".into());
            };
            crate::vision::validate_vision_spans(prompt.len(), self.model.dev.dims.d, req.vision_spans)?;
            crate::vision::qwen3_vl::validate_qwen3_vision_span_grids(
                req.vision_spans,
                vcfg.spatial_merge_size,
            )?;
            Some(crate::vision::qwen3_vl::compute_qwen3_mrope_positions(
                prompt.len(),
                req.vision_spans,
                vcfg.spatial_merge_size,
            ))
        } else {
            None
        };
        let mut result = GenerateResult {
            prompt_tokens: prompt.len(),
            finish_reason: "length",
            ..Default::default()
        };
        let limit = req.max_tokens.min(self.max_ctx() - prompt.len());
        let reap_active = self.model.reap_profile.is_some() || self.model.dev.reap_trace_dir.is_some();
        if limit == 0 && !reap_active {
            return Ok(result);
        }
        let greedy = crate::dice::is_effective_greedy(req.temperature, req.top_p);
        let dice_seed = if req.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            req.seed
        };
        let dice_cfg = crate::dice::dice_config(dice_seed, req.temperature, req.top_p);
        if !reap_active
            && req.max_drafts > 0
            && self.drafter.is_some()
            && forced.is_empty()
            && self.model.dev.max_verify_rows() >= 2
        {
            let res = self.generate_dflash(
                prompt,
                req.vision_spans,
                mrope_all.as_ref(),
                limit,
                req.max_drafts,
                req.conf_threshold,
                req.temperature,
                req.top_p,
                req.seed,
                on_token,
                &mut result,
            );
            if res.is_err() {
                self.drop_stale_graphs();
                self.state.clear_prefill_tail(&mut self.model);
                self.prefix_cache.invalidate_live();
            }
            res?;
            return Ok(result);
        }
        if !reap_active
            && req.max_drafts > 0
            && self.model.mtp.is_some()
            && forced.is_empty()
            && self.model.dev.max_verify_rows() >= 2
        {
            let res = self.generate_mtp(
                prompt,
                req.vision_spans,
                mrope_all.as_ref(),
                limit,
                req.max_drafts,
                req.fwd_opts.mtp_tau,
                req.temperature,
                req.top_p,
                req.seed,
                on_token,
                &mut result,
            );
            if res.is_err() {
                self.drop_stale_graphs();
                self.state.clear_prefill_tail(&mut self.model);
                self.prefix_cache.invalidate_live();
            }
            res?;
            return Ok(result);
        }
        let use_cache = !reap_active && forced.is_empty() && self.prefix_cache.enabled();
        let req_vision_keys: Vec<crate::vision::VisionSpanKey> = req
            .vision_spans
            .iter()
            .map(crate::vision::VisionSpanKey::from_span)
            .collect();
        let start = Instant::now();
        let run_res: Result<()> = (|| {
            let hit = if use_cache {
                self.prefix_cache.prepare_prefix(
                    &mut self.model,
                    &mut self.state,
                    prompt,
                    req.vision_spans,
                    prefix_cache::DrafterNeed::None,
                )?
            } else {
                prefix_cache::PrefixHit {
                    cached_len: 0,
                    from_disk: false,
                    rope_delta: 0,
                    last_logits: None,
                    last_stack: None,
                    dflash: None,
                }
            };
            result.prefix_cached_tokens = hit.cached_len;
            result.prefix_from_disk = hit.from_disk;
            let final_rope_delta = if hit.cached_len == prompt.len() {
                hit.rope_delta
            } else {
                mrope_all.as_ref().map_or(0, |(_, d)| *d)
            };
            let mut input = if hit.cached_len == prompt.len() {
                self.state.rope_delta = final_rope_delta;
                self.model.dev.rope_delta.set(final_rope_delta);
                let logits = hit.last_logits.expect("exact prefix hit must include last_logits");
                if greedy {
                    SamplerInput::Greedy(argmax_host(&logits))
                } else if let Some(dcfg) = dice_cfg {
                    SamplerInput::Greedy(dice_sample_host_f32(
                        &logits,
                        VOCAB,
                        dcfg.seed,
                        prompt.len() as u64,
                        dcfg.temperature,
                        dcfg.top_p,
                        0.0,
                    ))
                } else {
                    SamplerInput::Scores(logits)
                }
            } else {
                if hit.cached_len == 0 {
                    self.reset()?;
                } else {
                    self.prefix_cache.invalidate_live();
                    self.state.rope_delta = hit.rope_delta;
                    self.model.dev.rope_delta.set(hit.rope_delta);
                }
                let mut first = None;
                self.state.start_prefill_tail(&mut self.model, prompt.len())?;
                let suffix = &prompt[hit.cached_len..];
                let mut base = hit.cached_len;
                let mut chunks = suffix.chunks(self.chunk).peekable();
                while let Some(tokens) = chunks.next() {
                    let _ngram_pf = self.arm_next_ngram_prefetch(tokens, chunks.peek().copied());
                    let chunk_mr = mrope_all
                        .as_ref()
                        .map(|(mp, _)| &mp[base * 3..(base + tokens.len()) * 3]);
                    let x = self.model.prefill_batch_multimodal(
                        &mut self.state,
                        tokens,
                        req.vision_spans,
                        chunk_mr,
                    )?;
                    base += tokens.len();
                    if self.state.position == prompt.len() {
                        self.state.finish_prefill_tail(&mut self.model)?;
                        self.state.rope_delta = final_rope_delta;
                        self.model.dev.rope_delta.set(final_rope_delta);
                        if limit == 0 {
                            self.model.dev.check_kv_fault()?;
                            result.prefill_secs = start.elapsed().as_secs_f64();
                            return Ok(());
                        }
                        let last_rows = (tokens.len() - 1) % CHUNK + 1;
                        let scores = self.model.last_device_logits(&x, last_rows)?;
                        if use_cache {
                            let host_logits = self.model.dev.read::<f32>(&scores)?;
                            first = Some(if greedy {
                                SamplerInput::Greedy(argmax_host(&host_logits))
                            } else if let Some(dcfg) = dice_cfg {
                                SamplerInput::Greedy(dice_sample_host_f32(
                                    &host_logits,
                                    VOCAB,
                                    dcfg.seed,
                                    prompt.len() as u64,
                                    dcfg.temperature,
                                    dcfg.top_p,
                                    0.0,
                                ))
                            } else {
                                SamplerInput::Scores(host_logits.clone())
                            });
                            self.model.dev.check_kv_fault()?;
                            self.prefix_cache.record_live_after_prefill(
                                prompt,
                                &req_vision_keys,
                                final_rope_delta,
                                Some(host_logits.clone()),
                                None,
                                None,
                                None,
                            );
                            self.prefix_cache.save_current(
                                &self.model,
                                &self.state,
                                prompt,
                                &req_vision_keys,
                                final_rope_delta,
                                Some(host_logits),
                                None,
                                None,
                                None,
                            )?;
                        } else if let Some(dcfg) = dice_cfg {
                            first = Some(SamplerInput::Greedy(self.model.dice_pick(
                                &scores,
                                prompt.len() as u64,
                                dcfg,
                            )?));
                        } else {
                            first = Some(self.sampler_input(&scores, greedy)?);
                        }
                        self.model.dev.check_kv_fault()?;
                    }
                }
                first.expect("nonempty Flash-Next prompt")
            };
            result.prefill_secs = start.elapsed().as_secs_f64();
            self.refresh_ark_graphs_after_prefill(None, false)?;
            let after_prefill = self.pool_stats();
            let start = Instant::now();
            let mut rng = if req.seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                req.seed
            };
            loop {
                let sampled = match &input {
                    SamplerInput::Greedy(id) => *id,
                    SamplerInput::Scores(logits) => {
                        crate::qwen35_moe::sample_next_token(logits, req.temperature, req.top_p, &mut rng)
                    }
                };
                let token = forced.get(result.generated_tokens.len()).copied().unwrap_or(sampled);
                if token == self.model.cfg.eos || token == 248046 {
                    result.finish_reason = "stop";
                    break;
                }
                result.generated_tokens.push(token);
                if !on_token(token) {
                    result.finish_reason = "stop";
                    break;
                }
                if result.generated_tokens.len() == limit {
                    break;
                }
                let scores = self.decode_device_logits(token)?;
                input = if let Some(dcfg) = dice_cfg {
                    SamplerInput::Greedy(self.model.dice_pick(
                        &scores,
                        self.state.position as u64,
                        dcfg,
                    )?)
                } else {
                    self.sampler_input(&scores, greedy)?
                };
                self.check_decode()?;
                if use_cache {
                    self.prefix_cache.push_live_token(token);
                }
                result.decode_steps += 1;
            }
            if use_cache
                && self.prefix_cache.live_is_exact
                && self.prefix_cache.live_tokens.len() > prompt.len()
            {
                let live_toks = self.prefix_cache.live_tokens.clone();
                let live_vis = self.prefix_cache.live_vision.clone();
                let live_rd = self.prefix_cache.live_rope_delta;
                let _ = self.prefix_cache.save_current(
                    &self.model,
                    &self.state,
                    &live_toks,
                    &live_vis,
                    live_rd,
                    None,
                    None,
                    None,
                    None,
                );
            }
            result.decode_secs = start.elapsed().as_secs_f64();
            if traffic {
                let writeback = self.model.moe.pool.layer_writeback_bytes - writeback_start;
                eprintln!("[qwen4 traffic prefill writeback] dtoh_bytes={writeback}");
                for (phase, end, begin) in [
                    ("prefill", after_prefill, initial),
                    ("decode", self.pool_stats(), after_prefill),
                ] {
                    let delta = crate::engine::pool_stats_delta(end, begin);
                    eprintln!("[qwen4 traffic {phase}] hits={} misses={} ram={} disk={} htod_bytes={} disk_bytes={}",
                        delta.vram_hits, delta.vram_misses, delta.ram_hits, delta.disk_misses,
                        delta.htod_bytes, delta.disk_bytes);
                }
            }
            // Requests that reached the sparse graph log the running pre-gate counters.
            if let Some(stats) = self.graphs.as_ref().and_then(|g| g.pregate_stats())
                && stats != self.pregate_logged
            {
                let [hinted, staged, used, missed] = stats;
                eprintln!("[qwen4 pregate so far] hint layers with non-resident picks={hinted} staged={staged} staged-then-used={used} layers still missing={missed}");
                self.pregate_logged = stats;
            }
            Ok(())
        })();
        if run_res.is_err() {
            self.drop_stale_graphs();
            self.state.clear_prefill_tail(&mut self.model);
            self.prefix_cache.invalidate_live();
        }
        run_res?;
        Ok(result)
    }
    fn generate_batch_shared_prefix(
        &mut self,
        req: &crate::engine::SharedPrefixBatchRequest<'_>,
        on_event: &mut dyn FnMut(crate::engine::BatchEvent<'_>) -> bool,
    ) -> Result<crate::engine::SharedPrefixBatchResult> {
        self.generate_batch_shared_prefix_impl(req, on_event)
    }
}

pub(self) fn argmax_host(logits: &[f32]) -> i32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as i32
}

#[cfg(test)]
mod lora_tests {
    use super::*;

    fn write_f32_safetensors(path: &Path, tensors: &[(&str, &[usize], &[f32])]) {
        let mut header_entries = Vec::with_capacity(tensors.len());
        let mut offset = 0usize;
        let mut data = Vec::new();
        for &(name, shape, vals) in tensors {
            let nbytes = vals.len() * 4;
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{},{}]}}",
                offset,
                offset + nbytes
            ));
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            offset += nbytes;
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let mut raw = Vec::with_capacity(8 + header.len() + data.len());
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(&data);
        std::fs::write(path, raw).unwrap();
    }

    #[test]
    fn qwen4_lora_loader_validates_shapes_keys_and_gpu_output() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let dims = Qwen4Dims::MOE_35B; // Qwen4-35B-A3B: d=2048, q_dim=4096, qg_dim=8192
        let base_dir = std::env::temp_dir().join(format!("m3tis_qwen4_lora_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&base_dir).unwrap();

        let rank = 16usize;
        let alpha = 32.0f32;
        let cfg = format!(
            "{{\"peft_type\":\"LORA\",\"r\":{rank},\"lora_alpha\":{alpha},\"fan_in_fan_out\":false,\"target_modules\":[\"q_proj\",\"k_proj\",\"v_proj\",\"o_proj\"]}}"
        );
        std::fs::write(base_dir.join("adapter_config.json"), &cfg).unwrap();

        let k_a: Vec<f32> = (0..rank * dims.d)
            .map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let k_b: Vec<f32> = (0..512 * rank)
            .map(|i| (((i * 17 + 3) % 89) as f32 - 44.0) * 0.01)
            .collect();
        let o_a: Vec<f32> = (0..rank * dims.q_dim)
            .map(|i| (((i * 11 + 7) % 83) as f32 - 41.0) * 0.01)
            .collect();
        let o_b: Vec<f32> = (0..dims.d * rank)
            .map(|i| (((i * 19 + 1) % 79) as f32 - 39.0) * 0.01)
            .collect();

        write_f32_safetensors(
            &base_dir.join("adapter_model.safetensors"),
            &[
                ("base_model.model.model.language_model.layers.3.self_attn.k_proj.lora_A.weight", &[rank, dims.d], &k_a),
                ("base_model.model.model.language_model.layers.3.self_attn.k_proj.lora_B.weight", &[512, rank], &k_b),
                ("base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_A.weight", &[rank, dims.q_dim], &o_a),
                ("base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_B.weight", &[dims.d, rank], &o_b),
            ],
        );

        let loaded = load_qwen4_attn_loras(&ctx, &stream, &base_dir, 40, dims).unwrap();
        assert_eq!(loaded.pair_count, 2);
        assert_eq!(loaded.max_rank, rank);
        let l3 = loaded.per_layer[3].as_ref().expect("layer 3 LoRA");
        assert!(l3.q.is_none() && l3.v.is_none());
        let lb_o = l3.out.as_ref().expect("o_proj LoRA");

        // Verify GPU lora_add_inplace matches host `y + (alpha/r) * (x @ A^T) @ B^T`
        let x: Vec<f32> = (0..dims.q_dim).map(|i| ((i % 41) as f32 - 20.0) * 0.02).collect();
        let y0: Vec<f32> = (0..dims.d).map(|i| ((i % 37) as f32 - 18.0) * 0.03).collect();
        let scale = alpha / rank as f32;
        let mut mid_ref = vec![0.0f64; rank];
        for r in 0..rank {
            for j in 0..dims.q_dim {
                mid_ref[r] += (x[j] as f64) * (o_a[r * dims.q_dim + j] as f64);
            }
        }
        let mut y_ref = vec![0.0f32; dims.d];
        for n in 0..dims.d {
            let mut s = y0[n] as f64;
            for r in 0..rank {
                s += mid_ref[r] * (o_b[n * rank + r] as f64) * (scale as f64);
            }
            y_ref[n] = s as f32;
        }
        let d_x = ctx.alloc_device(x.len() * 4).unwrap();
        let d_y = ctx.alloc_device(y0.len() * 4).unwrap();
        let d_mid = ctx.alloc_device(rank * 4).unwrap();
        unsafe {
            stream.htod_async(d_x.ptr(), x.as_ptr() as *const u8, x.len() * 4).unwrap();
            stream.htod_async(d_y.ptr(), y0.as_ptr() as *const u8, y0.len() * 4).unwrap();
        }
        linear
            .lora_add_inplace(
                &stream, d_x.ptr(), false, lb_o.a.ptr(), lb_o.b_t.ptr(), d_mid.ptr(),
                d_y.ptr(), false, 1, lb_o.k, lb_o.n, lb_o.rank,
            )
            .unwrap();
        let mut y_gpu = vec![0.0f32; dims.d];
        unsafe {
            stream.dtoh_async(y_gpu.as_mut_ptr() as *mut u8, d_y.ptr(), y_gpu.len() * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let max_err = y_gpu.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "qwen4 LoRA o_proj drift: {max_err}");

        // Reject unmatched extra tensor (e.g. a non-attention module)
        write_f32_safetensors(
            &base_dir.join("adapter_model.safetensors"),
            &[
                ("base_model.model.model.language_model.layers.3.self_attn.k_proj.lora_A.weight", &[rank, dims.d], &k_a),
                ("base_model.model.model.language_model.layers.3.self_attn.k_proj.lora_B.weight", &[512, rank], &k_b),
                ("base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", &[rank, dims.d], &k_a),
                ("base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", &[512, rank], &k_b),
            ],
        );
        let err = load_qwen4_attn_loras(&ctx, &stream, &base_dir, 40, dims)
            .err()
            .expect("must reject unmatched non-attention LoRA module");
        assert!(err.to_string().contains("unmatched"), "unexpected error: {err}");

        // Reject shape mismatch
        write_f32_safetensors(
            &base_dir.join("adapter_model.safetensors"),
            &[
                ("base_model.model.model.language_model.layers.3.self_attn.k_proj.lora_A.weight", &[rank, dims.d], &k_a),
                ("base_model.model.model.language_model.layers.3.self_attn.k_proj.lora_B.weight", &[256, rank], &k_b[..256 * rank]),
            ],
        );
        let err = load_qwen4_attn_loras(&ctx, &stream, &base_dir, 40, dims)
            .err()
            .expect("must reject shape mismatch");
        assert!(err.to_string().contains("shape mismatch"), "unexpected error: {err}");

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    #[ignore = "set M3TIS_QWEN4_LORA_DIR to harness-hub/Qwen4-35B-A3B-pi-adapted"]
    fn load_real_qwen4_35b_pi_adapted_lora() {
        let dir = std::env::var("M3TIS_QWEN4_LORA_DIR")
            .expect("M3TIS_QWEN4_LORA_DIR must point to Qwen4-35B-A3B-pi-adapted");
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let loaded = load_qwen4_attn_loras(&ctx, &stream, Path::new(&dir), 40, Qwen4Dims::MOE_35B)
            .expect("load real Qwen4-35B-A3B-pi-adapted LoRA");
        assert_eq!(loaded.pair_count, 40, "expected 10 attention layers x 4 projections");
        assert_eq!(loaded.max_rank, 32);
        for i in 0..40 {
            if i % 4 == 3 {
                let al = loaded.per_layer[i].as_ref().expect("attn layer must have LoRA");
                assert!(al.q.is_some() && al.k.is_some() && al.v.is_some() && al.out.is_some());
            } else {
                assert!(loaded.per_layer[i].is_none());
            }
        }
    }
}

#[cfg(test)]
mod ark_gdn_tests {
    use super::*;
    use m3tis_format::ark_gdn::ArkGdnAdapterConfig;

    fn make_qwen4_adapter_json_with_readers(
        dims: Qwen4Dims,
        hc_count: usize,
        vocab_size: usize,
        keep_reader_layers: &[usize],
        use_integral_state: bool,
    ) -> String {
        let mut lt = Vec::with_capacity(dims.num_layers);
        for i in 0..dims.num_layers {
            lt.push(if (i + 1) % 4 == 0 {
                "\"full_attention\""
            } else {
                "\"linear_attention\""
            });
        }
        let readers_json: String = keep_reader_layers
            .iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{
                "adapter_type": "block_exit_ark_gdn",
                "m3tis_adapter_version": 2,
                "vocab_size": {vocab_size},
                "hidden_size": {},
                "intermediate_size": {},
                "num_hidden_layers": {},
                "num_heads": {},
                "num_kv_heads": 2,
                "head_dim": 256,
                "rotary_dim": 64,
                "attn_output_gate": true,
                "hc_count": {hc_count},
                "layer_types": [{}],
                "sink_tokens": 4,
                "local_window": 64,
                "block_span": 16,
                "target_global_kv_budget": 0.10,
                "router_sem_mode": "zscore",
                "router_sem_scale": 0.6,
                "router_hnov_scale": 0.5,
                "gdn_q_lora_rank": 64,
                "gdn_k_lora_rank": 64,
                "gdn_v_lora_rank": 32,
                "kv_block_size": 32,
                "keep_reader_layers": [{readers_json}],
                "use_integral_state": {use_integral_state}
            }}"#,
            dims.d,
            dims.moe_inter,
            dims.num_layers,
            dims.attn_heads,
            lt.join(","),
        )
    }

    fn make_qwen4_adapter_json(dims: Qwen4Dims, hc_count: usize, vocab_size: usize) -> String {
        make_qwen4_adapter_json_with_readers(dims, hc_count, vocab_size, &[], false)
    }

    #[test]
    fn qwen4_ark_gdn_adapter_validation_checks_dims_hc_and_layers() {
        for dims in [Qwen4Dims::EXP_125B, Qwen4Dims::MOE_35B] {
            let mask: Vec<bool> = (0..dims.num_layers).map(|i| (i + 1) % 4 == 0).collect();
            let cfg = ArkGdnAdapterConfig::parse_json_str(&make_qwen4_adapter_json(dims, 4, VOCAB))
                .expect("parse valid Qwen4 Ark-GDN config");
            assert_eq!(cfg.adapted_layer_count(), dims.num_layers / 4);
            assert_eq!(cfg.hc_count, 4);
            assert!(cfg.router_sem_zscore);
            cfg.validate_against_qwen4_model(
                dims.num_layers,
                dims.d,
                dims.attn_heads,
                2,
                256,
                64,
                VOCAB,
                4,
                &mask,
            )
            .expect("valid Qwen4 adapter must pass");

            // Reject non-HC (hc_count=1) adapter on Qwen4.
            let wrong_hc = ArkGdnAdapterConfig::parse_json_str(&make_qwen4_adapter_json(dims, 1, VOCAB))
                .expect("parse hc_count=1");
            let err = wrong_hc
                .validate_against_qwen4_model(
                    dims.num_layers,
                    dims.d,
                    dims.attn_heads,
                    2,
                    256,
                    64,
                    VOCAB,
                    4,
                    &mask,
                )
                .unwrap_err();
            assert!(err.to_string().contains("hc_count"), "unexpected err: {err}");

            // Reject wrong vocab_size.
            let wrong_vocab =
                ArkGdnAdapterConfig::parse_json_str(&make_qwen4_adapter_json(dims, 4, 151936))
                    .expect("parse wrong vocab");
            let err = wrong_vocab
                .validate_against_qwen4_model(
                    dims.num_layers,
                    dims.d,
                    dims.attn_heads,
                    2,
                    256,
                    64,
                    VOCAB,
                    4,
                    &mask,
                )
                .unwrap_err();
            assert!(err.to_string().contains("vocab_size"), "unexpected err: {err}");

            // Accept partial keep_reader_layers targeting trunk full_attention slots.
            let readers = [dims.num_layers - 1, dims.num_layers - 5];
            let reader_cfg = ArkGdnAdapterConfig::parse_json_str(
                &make_qwen4_adapter_json_with_readers(dims, 4, VOCAB, &readers, false),
            )
            .expect("parse Qwen4 Ark-GDN config with keep_reader_layers");
            assert_eq!(reader_cfg.adapted_layer_count(), dims.num_layers / 4 - 2);
            assert!(reader_cfg.is_layer_kept_reader(dims.num_layers - 1));
            assert!(!reader_cfg.is_layer_adapted(dims.num_layers - 1));
            assert!(reader_cfg.is_layer_adapted(3));
            reader_cfg
                .validate_against_qwen4_model(
                    dims.num_layers,
                    dims.d,
                    dims.attn_heads,
                    2,
                    256,
                    64,
                    VOCAB,
                    4,
                    &mask,
                )
                .expect("valid Qwen4 kept-Reader adapter must pass");
            crate::engine::validate_ark_gdn_kernel_limits(&reader_cfg)
                .expect("valid Qwen4 kept-Reader adapter must pass kernel limits");

            // Reject keep_reader_layers targeting a linear_attention (GDN) slot.
            assert!(
                ArkGdnAdapterConfig::parse_json_str(&make_qwen4_adapter_json_with_readers(
                    dims,
                    4,
                    VOCAB,
                    &[0],
                    false,
                ))
                .is_err()
            );

            // Reject use_integral_state=true via CUDA kernel limits.
            let int_cfg = ArkGdnAdapterConfig::parse_json_str(
                &make_qwen4_adapter_json_with_readers(dims, 4, VOCAB, &readers, true),
            )
            .expect("parse integral config");
            let int_err = crate::engine::validate_ark_gdn_kernel_limits(&int_cfg).unwrap_err();
            assert!(int_err.to_string().contains("use_integral_state"), "{int_err}");
        }
    }

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let round = 0x7FFF + ((bits >> 16) & 1);
        ((bits.wrapping_add(round)) >> 16) as u16
    }

    fn make_synth_bf16(len: usize, seed: usize, scale: f32) -> Vec<u16> {
        (0..len)
            .map(|i| {
                let x = ((((i.wrapping_mul(37).wrapping_add(seed * 13 + 7)) % 199) as f32) - 99.0) * scale;
                f32_to_bf16_bits(x)
            })
            .collect()
    }

    fn make_synth_weights(ctx: &Arc<CudaContext>, stream: &Stream, p: &ArkGdnParams) -> ArkGdnLayerWeights {
        let h = p.hidden_size;
        let hq = p.nh_q;
        let hkv = p.nh_kv;
        let d = p.head_dim;
        ArkGdnLayerWeights::upload(
            ctx,
            stream,
            &make_synth_bf16(p.r_q * h, 1, 0.002),
            &make_synth_bf16(p.r_q * hq * d, 2, 0.002),
            &make_synth_bf16(p.r_k * h, 3, 0.002),
            &make_synth_bf16(p.r_k * hkv * d, 4, 0.002),
            &make_synth_bf16(p.r_v * h, 5, 0.002),
            &make_synth_bf16(p.r_v * hkv * d, 6, 0.002),
            Some(&vec![f32_to_bf16_bits(0.0); d]),
            Some(&vec![f32_to_bf16_bits(0.0); d]),
            &make_synth_bf16(hkv * h, 7, 0.002),
            &vec![-1.5f32; hkv],
            &vec![-2.0f32; hkv],
            &make_synth_bf16(hkv * h, 8, 0.002),
            &vec![-0.5f32; hkv],
            &vec![0.15f32; hq * d],
            &make_synth_bf16(hkv * h, 9, 0.003),
            &vec![0.1f32; hkv],
            &vec![0.5f32; hkv * 3],
            &vec![0.25f32; hkv],
            &make_synth_bf16(hq * h, 10, 0.002),
            &vec![-0.2f32; hq],
            &vec![0.5f32; hq],
        )
        .expect("upload synthetic Qwen4 Ark-GDN layer weights")
    }

    #[test]
    fn qwen4_ark_gdn_d256_prefill_decode_and_verify_commit_parity() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let linear = LinearKernels::load(&ctx).unwrap();
        let ops = ArkGdnOps::load(&ctx).unwrap();
        let dims = Qwen4Dims::EXP_125B;
        let params = ArkGdnParams {
            hidden_size: dims.d,
            nh_q: dims.attn_heads,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 64,
            block_span: 16,
            kv_block_size: 32,
            r_q: 32,
            r_k: 32,
            r_v: 16,
            rope_theta: 1e7,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 1.0 / 16.0,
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
        let w = make_synth_weights(&ctx, &stream, &params);
        let scratch = ArkGdnScratch::new(&ctx, &params, 128).unwrap();

        let total = 97usize;
        let split = 80usize;
        let x_all = make_synth_bf16(total * dims.d, 11, 0.01);
        let qg_all = make_synth_bf16(total * dims.qg_dim, 12, 0.01);
        let k_all = make_synth_bf16(total * 2 * 256, 13, 0.01);
        let v_all = make_synth_bf16(total * 2 * 256, 14, 0.01);
        let qn_host = vec![f32_to_bf16_bits(0.0); 256];
        let kn_host = vec![f32_to_bf16_bits(0.0); 256];

        let upload_u16 = |vals: &[u16]| -> DeviceBuf {
            let b = ctx.alloc_device(vals.len() * 2).unwrap();
            unsafe { stream.htod_async(b.ptr(), vals.as_ptr().cast(), vals.len() * 2).unwrap() };
            b
        };
        let d_x = upload_u16(&x_all);
        let d_qg = upload_u16(&qg_all);
        let d_k = upload_u16(&k_all);
        let d_v = upload_u16(&v_all);
        let d_qn = upload_u16(&qn_host);
        let d_kn = upload_u16(&kn_host);

        let read_bf16_as_f32 = |buf: &DeviceBuf, n: usize| -> Vec<f32> {
            let mut raw = vec![0u16; n];
            unsafe { stream.dtoh_async(raw.as_mut_ptr().cast(), buf.ptr(), n * 2).unwrap() };
            stream.synchronize().unwrap();
            raw.into_iter()
                .map(|b| f32::from_bits((b as u32) << 16))
                .collect()
        };
        let read_i32 = |buf: &DeviceBuf, n: usize| -> Vec<i32> {
            let mut raw = vec![0i32; n];
            unsafe { stream.dtoh_async(raw.as_mut_ptr().cast(), buf.ptr(), n * 4).unwrap() };
            stream.synchronize().unwrap();
            raw
        };
        let read_f32 = |buf: &DeviceBuf, n: usize| -> Vec<f32> {
            let mut raw = vec![0f32; n];
            unsafe { stream.dtoh_async(raw.as_mut_ptr().cast(), buf.ptr(), n * 4).unwrap() };
            stream.synchronize().unwrap();
            raw
        };

        // Path A: pure serial decode 0..97.
        let st_a = ArkGdnLayerState::new(&ctx, &stream, &params, 256, 32).unwrap();
        let d_out_a = ctx.alloc_device(total * dims.q_dim * 2).unwrap();
        for pos in 0..total {
            ops.forward_ark_gdn_decode_d256(
                &linear,
                &stream,
                &params,
                &w,
                &st_a,
                &scratch,
                d_x.at(pos * dims.d * 2),
                d_qg.at(pos * dims.qg_dim * 2),
                d_k.at(pos * 2 * 256 * 2),
                d_v.at(pos * 2 * 256 * 2),
                dims.qg_dim,
                2 * 256,
                d_qn.ptr(),
                d_kn.ptr(),
                d_out_a.at(pos * dims.q_dim * 2),
                pos,
                0,
                ArkGdnForceMode::Learned,
                1.0,
                0,
            )
            .unwrap();
        }
        let out_a = read_bf16_as_f32(&d_out_a, total * dims.q_dim);
        let lens_a = read_i32(&st_a.kv_lens, params.nh_kv);
        let gdn_a = read_f32(&st_a.gdn_state, params.nh_kv * 256 * 256);

        // Path B: prefill 0..80 + verify/commit (partial 5 of 8, full 8 of 8, tail 3 of 3) + serial 96.
        let st_b = ArkGdnLayerState::new(&ctx, &stream, &params, 256, 32).unwrap();
        let verify_b = ArkGdnVerifyBufs::new(&ctx, &params, MAX_VERIFY_GRAPH_ROWS).unwrap();
        let d_out_b = ctx.alloc_device(total * dims.q_dim * 2).unwrap();
        ops.forward_ark_gdn_prefill_chunk_d256(
            &linear,
            &stream,
            &params,
            &w,
            &st_b,
            &scratch,
            d_x.ptr(),
            d_qg.ptr(),
            d_k.ptr(),
            d_v.ptr(),
            dims.qg_dim,
            2 * 256,
            d_qn.ptr(),
            d_kn.ptr(),
            0,
            d_out_b.ptr(),
            split,
            0,
            0,
            ArkGdnForceMode::Learned,
            1.0,
        )
        .unwrap();

        let mut cursor = split;
        for &(verify_rows, accept_rows) in &[(8usize, 5usize), (8usize, 8usize), (3usize, 3usize)] {
            let lens_before = read_i32(&st_b.kv_lens, params.nh_kv);
            let deff_before = read_f32(&st_b.d_eff, params.nh_kv);
            let tmp_v = ctx.alloc_device(verify_rows * dims.q_dim * 2).unwrap();
            ops.forward_ark_gdn_verify_d256(
                &linear,
                &stream,
                &params,
                &w,
                &st_b,
                &scratch,
                &verify_b,
                d_x.at(cursor * dims.d * 2),
                d_qg.at(cursor * dims.qg_dim * 2),
                d_k.at(cursor * 2 * 256 * 2),
                d_v.at(cursor * 2 * 256 * 2),
                dims.qg_dim,
                2 * 256,
                d_qn.ptr(),
                d_kn.ptr(),
                tmp_v.ptr(),
                verify_rows,
                cursor,
                0,
                ArkGdnForceMode::Learned,
                1.0,
                0,
            )
            .unwrap();
            // Verify MUST be read-only on Ark-GDN state before commit.
            assert_eq!(read_i32(&st_b.kv_lens, params.nh_kv), lens_before);
            assert_eq!(read_f32(&st_b.d_eff, params.nh_kv), deff_before);
            stream
                .dtod_async(
                    d_out_b.at(cursor * dims.q_dim * 2),
                    tmp_v.ptr(),
                    accept_rows * dims.q_dim * 2,
                )
                .unwrap();
            ops.commit_ark_gdn_verify_d256(
                &stream,
                &params,
                &w,
                &st_b,
                &scratch,
                &verify_b,
                accept_rows,
                cursor,
                ArkGdnForceMode::Learned,
                1.0,
                0,
            )
            .unwrap();
            cursor += accept_rows;
        }
        assert_eq!(cursor, total - 1);
        ops.forward_ark_gdn_decode_d256(
            &linear,
            &stream,
            &params,
            &w,
            &st_b,
            &scratch,
            d_x.at(cursor * dims.d * 2),
            d_qg.at(cursor * dims.qg_dim * 2),
            d_k.at(cursor * 2 * 256 * 2),
            d_v.at(cursor * 2 * 256 * 2),
            dims.qg_dim,
            2 * 256,
            d_qn.ptr(),
            d_kn.ptr(),
            d_out_b.at(cursor * dims.q_dim * 2),
            cursor,
            0,
            ArkGdnForceMode::Learned,
            1.0,
            0,
        )
        .unwrap();

        let out_b = read_bf16_as_f32(&d_out_b, total * dims.q_dim);
        let lens_b = read_i32(&st_b.kv_lens, params.nh_kv);
        let gdn_b = read_f32(&st_b.gdn_state, params.nh_kv * 256 * 256);

        assert_eq!(lens_b, lens_a, "kv_lens mismatch between serial decode and prefill+verify+commit");
        let max_gdn_err = gdn_a
            .iter()
            .zip(gdn_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_gdn_err < 1e-4, "gdn_state drift after prefill+verify+commit: {max_gdn_err}");
        let max_out_err = out_a
            .iter()
            .zip(out_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_out_err < 5e-3, "output drift across prefill/verify/commit/decode: {max_out_err}");

        // Verify Scratch::for_graph allocates cleanly for both Qwen4 architectures with/without
        // kept Readers and with/without LoRA.
        for d_cfg in [Qwen4Dims::EXP_125B, Qwen4Dims::MOE_35B] {
            for has_attn_kv in [false, true] {
                let _ = Scratch::for_graph(&ctx, d_cfg, 262_144, true, has_attn_kv, false).unwrap();
                let _ = Scratch::for_graph(&ctx, d_cfg, 262_144, true, has_attn_kv, true).unwrap();
            }
        }
    }

    #[test]
    fn qwen4_ark_gdn_pool_growth_bumps_generation_and_resets() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let dims = Qwen4Dims::EXP_125B;
        let params = ArkGdnParams {
            hidden_size: dims.d,
            nh_q: dims.attn_heads,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 64,
            block_span: 16,
            kv_block_size: 32,
            r_q: 16,
            r_k: 16,
            r_v: 16,
            rope_theta: 1e7,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 1.0 / 16.0,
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
        let st0 = ArkGdnLayerState::new(&ctx, &stream, &params, 4096, 4).unwrap();
        let st1 = ArkGdnLayerState::new(&ctx, &stream, &params, 4096, 4).unwrap();
        let v0 = ArkGdnVerifyBufs::new(&ctx, &params, MAX_VERIFY_GRAPH_ROWS).unwrap();
        let v1 = ArkGdnVerifyBufs::new(&ctx, &params, MAX_VERIFY_GRAPH_ROWS).unwrap();
        let mut qstate = Qwen4ExpState {
            kv_session: None,
            last_tail_warmup: Vec::new(),
            mixers: vec![
                MixerState::ArkGdn { layer_idx: 0, state: st0, verify: v0 },
                MixerState::ArkGdn { layer_idx: 1, state: st1, verify: v1 },
            ],
            ple_conv: ctx.alloc_device(16).unwrap(),
            history: [0, 0],
            position: 0,
            rope_delta: 0,
            max_ctx: 4096,
            ark_pool_safe_steps: 0,
            ark_pool_gen: 0,
        };

        // 1. Production headroom growth bumps `ark_pool_gen` on every grown layer and sets safe steps.
        let grew = qstate
            .ensure_ark_pool_headroom_with(params.kv_block_size, params.nh_kv, 64, |_idx, st, extra| {
                Ok(st.ensure_pool_blocks(&ctx, &stream, extra)?)
            })
            .unwrap();
        assert!(grew, "both layers must grow from 4 initial blocks");
        assert_eq!(qstate.ark_pool_gen, 2);
        assert_eq!(qstate.ark_pool_safe_steps, 512);

        // 2. Fast-path skip when `ark_pool_safe_steps >= extra_tokens`.
        let grew_again = qstate
            .ensure_ark_pool_headroom_with(params.kv_block_size, params.nh_kv, 64, |_idx, _st, _extra| {
                panic!("fast-path must not invoke layer growth")
            })
            .unwrap();
        assert!(!grew_again);
        assert_eq!(qstate.ark_pool_gen, 2);

        // 3. Partial-growth OOM invariant: layer 0 grows, layer 1 fails -> `ark_pool_gen` MUST have
        //    bumped past `cached_graph_gen` so stale CUDA graphs are dropped immediately, and
        //    `ark_pool_safe_steps` stays 0.
        let cached_graph_gen = qstate.ark_pool_gen;
        qstate.ark_pool_safe_steps = 0;
        let oom_res = qstate.ensure_ark_pool_headroom_with(
            params.kv_block_size,
            params.nh_kv,
            2048,
            |idx, st, extra| {
                if idx == 0 {
                    Ok(st.ensure_pool_blocks(&ctx, &stream, extra)?)
                } else {
                    Err("injected CUDA_ERROR_OUT_OF_MEMORY on layer 1".into())
                }
            },
        );
        assert!(oom_res.is_err());
        assert_ne!(
            qstate.ark_pool_gen, cached_graph_gen,
            "partial pool growth must invalidate cached graphs immediately"
        );
        assert_eq!(qstate.ark_pool_safe_steps, 0);

        if let MixerState::ArkGdn { state, .. } = &qstate.mixers[0] {
            state.reset(&stream).unwrap();
            let mut lens = [99i32; 2];
            unsafe { stream.dtoh_async(lens.as_mut_ptr().cast(), state.kv_lens.ptr(), 8).unwrap() };
            stream.synchronize().unwrap();
            assert_eq!(lens, [0, 0]);
        }
    }

    #[test]
    fn qwen4_ark_gdn_mixed_kept_reader_state_eviction_and_graph_scratch() {
        use m3tis_cuda::tiered_kv::{ColdKvFormat, KvHotDtype};
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let tkv = TieredKvKernels::load(&ctx).unwrap();
        let dims = Qwen4Dims::MOE_35B;
        let params = ArkGdnParams {
            hidden_size: dims.d,
            nh_q: dims.attn_heads,
            nh_kv: 2,
            head_dim: 256,
            sink_tokens: 4,
            local_window: 64,
            block_span: 16,
            kv_block_size: 32,
            r_q: 16,
            r_k: 16,
            r_v: 16,
            rope_theta: 1e7,
            rope_linear_factor: 1.0,
            rms_norm_eps: 1e-6,
            attn_scale: 1.0 / 16.0,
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
        let max_ctx = 4096usize;
        let tiered_cfg = TieredKvConfig {
            cold_fmt: ColdKvFormat::WhtQ4,
            n_sink: 4,
            hot_window: 2048,
            flush_block: 128,
            hot_dtype: KvHotDtype::Fp16,
        };
        let st_ark = ArkGdnLayerState::new(&ctx, &stream, &params, max_ctx, 4).unwrap();
        let vb_ark = ArkGdnVerifyBufs::new(&ctx, &params, MAX_VERIFY_GRAPH_ROWS).unwrap();
        let reader_kv = TieredKvLayer::alloc(&ctx, tiered_cfg, max_ctx, 2, 256, 64).unwrap();
        let reader_index = IndexPlanes {
            raw: ctx.alloc_device(max_ctx * 128 * 2).unwrap(),
            pooled: ctx.alloc_device(max_ctx / 4 * 128 * 2).unwrap(),
            selected: ctx.alloc_device(64 * KV_TOP_K * 4).unwrap(),
            paging: None,
        };
        let mut qstate = Qwen4ExpState {
            kv_session: None,
            last_tail_warmup: Vec::new(),
            mixers: vec![
                MixerState::Gdn {
                    conv: ctx.alloc_device(16).unwrap(),
                    recurrent: ctx.alloc_device(16).unwrap(),
                },
                MixerState::ArkGdn {
                    layer_idx: 0,
                    state: st_ark,
                    verify: vb_ark,
                },
                MixerState::Attn {
                    kv: reader_kv,
                    index: Some(reader_index),
                    ddr5_layer: None,
                },
            ],
            ple_conv: ctx.alloc_device(16).unwrap(),
            history: [0, 0],
            position: 0,
            rope_delta: -5,
            max_ctx,
            ark_pool_safe_steps: 0,
            ark_pool_gen: 0,
        };

        // 1. Mixed state discovers the kept Reader's TieredKvLayer for tile clamping & graph control.
        assert!(qstate.first_kv().is_some_and(|kv| kv.is_tiered()));
        // Eviction boundary is n_sink(4) + hot_window(2048) + flush_block(128) = 2180.
        assert_eq!(qstate.tile_rows(2170, 16), 10);
        assert_eq!(qstate.tile_rows(2160, 16), 16);

        // 2. Committing KV across sink (pos 0..4) and first eviction boundary (pos 2180)
        //    updates ONLY the kept Reader layer (`mixers[2]`) without touching Ark-GDN.
        qstate.mixers[2].commit_kv(&tkv, &stream, 0, 4).unwrap();
        assert_eq!(qstate.first_kv().unwrap().cold_len(), 0);
        qstate.mixers[2].commit_kv(&tkv, &stream, 2176, 4).unwrap();
        assert_eq!(qstate.first_kv().unwrap().cold_len(), 128);
        assert_eq!(qstate.first_kv().unwrap().cold_end(), 132);

        // 3. `write_graph_position` publishes kept-Reader `(cold_len, cold_end, n_sink)` + `rope_delta`.
        qstate.position = 2180;
        let ctrl = ctx.alloc_device(6 * 4).unwrap();
        stream.memset_d32_async(ctrl.ptr(), 0, 6).unwrap();
        qstate.write_graph_position(&stream, &ctrl).unwrap();
        let mut ctrl_host = [0i32; 6];
        unsafe { stream.dtoh_async(ctrl_host.as_mut_ptr().cast(), ctrl.ptr(), 24).unwrap() };
        stream.synchronize().unwrap();
        assert_eq!(ctrl_host[0], 2180);
        assert_eq!(ctrl_host[1], 128);
        assert_eq!(ctrl_host[2], 132);
        assert_eq!(ctrl_host[3], 4);
        assert_eq!(ctrl_host[5], -5);

        // 4. Pool headroom growth touches ONLY `MixerState::ArkGdn` (1 layer -> gen bumps by 1, not 2).
        let mut touched_layers = Vec::new();
        let grew = qstate
            .ensure_ark_pool_headroom_with(params.kv_block_size, params.nh_kv, 64, |idx, st, extra| {
                touched_layers.push(idx);
                Ok(st.ensure_pool_blocks(&ctx, &stream, extra)?)
            })
            .unwrap();
        assert!(grew);
        assert_eq!(touched_layers, vec![0]);
        assert_eq!(qstate.ark_pool_gen, 1);

        // 5. Mixed fixed graph scratch (`is_ark_gdn=true, has_attn_kv=true`) serves every single
        //    sparse QSA, flash-decode, Ark-GDN, and LoRA temporary size without error.
        for d_cfg in [Qwen4Dims::EXP_125B, Qwen4Dims::MOE_35B] {
            let sc = Scratch::for_graph(&ctx, d_cfg, max_ctx, true, true, true).unwrap();
            let flash = m3tis_cuda::qwen35_ops::Qwen35Ops::q4_flash_scratch_bytes_for_heads(1, d_cfg.attn_heads);
            let _t_flash = sc.take(&ctx, flash).unwrap();
            let _t_sel = sc.take(&ctx, SELECTED_VALUE_BYTES).unwrap();
            let _t_gqa = sc.take(&ctx, d_cfg.attn_heads * 2052 * 12).unwrap();
            let _t_idx = sc.take(&ctx, (max_ctx / 4).next_power_of_two() * 4).unwrap();
            let _t_lora_k = sc.take(&ctx, 2048).unwrap();
            let _t_lora_q = sc.take(&ctx, d_cfg.q_dim * 4).unwrap();
            let _t_lora_qg = sc.take(&ctx, d_cfg.qg_dim * 4).unwrap();
        }

        // 6. Reset clears both kept Reader TieredKvLayer and Ark-GDN layer state cleanly.
        for mixer in &mut qstate.mixers {
            match mixer {
                MixerState::Attn { kv, .. } => kv.reset(),
                MixerState::ArkGdn { state, .. } => state.reset(&stream).unwrap(),
                MixerState::Gdn { .. } => {}
            }
        }
        stream.synchronize().unwrap();
        assert_eq!(qstate.first_kv().unwrap().cold_len(), 0);
    }

    #[test]
    #[ignore = "requires local Qwen4 checkpoint (M3TIS_QWEN4_DIR) and GPU"]
    fn qwen4_ark_gdn_end_to_end_mixed_reader_graphs_and_verify() -> Result<()> {
        use m3tis_cuda::tiered_kv::ColdKvFormat;
        use std::io::Write;
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEQ: AtomicUsize = AtomicUsize::new(0);

        let dir = PathBuf::from(std::env::var_os("M3TIS_QWEN4_DIR").unwrap_or_else(|| {
            PathBuf::from("/mnt/models/m3tis/CanadaApollo6--Qwen4-35B-A3B-M3TiS-v2").into_os_string()
        }));
        let cfg = Qwen4ExpConfig::load(&dir)?;
        let dims = cfg.dims;

        // Build a synthetic mixed Ark-GDN adapter for this checkpoint where layer 7 (the second
        // trunk full-attention layer in `depth = 8`) is a kept Reader and layer 3 is adapted.
        let ad_dir = std::env::temp_dir().join(format!(
            "m3tis_qwen4_e2e_reader_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&ad_dir);
        std::fs::create_dir_all(&ad_dir)?;
        let readers = [7usize];
        let mut lt = Vec::with_capacity(dims.num_layers);
        for i in 0..dims.num_layers {
            lt.push(if (i + 1) % 4 == 0 {
                "\"full_attention\""
            } else {
                "\"linear_attention\""
            });
        }
        let cfg_json = format!(
            r#"{{
                "adapter_type": "block_exit_ark_gdn",
                "m3tis_adapter_version": 2,
                "vocab_size": {VOCAB},
                "hidden_size": {},
                "intermediate_size": {},
                "num_hidden_layers": {},
                "num_heads": {},
                "num_kv_heads": 2,
                "head_dim": 256,
                "rotary_dim": 64,
                "attn_output_gate": true,
                "hc_count": 4,
                "layer_types": [{}],
                "sink_tokens": 4,
                "local_window": 64,
                "block_span": 16,
                "target_global_kv_budget": 0.10,
                "router_sem_mode": "zscore",
                "router_sem_scale": 0.6,
                "router_hnov_scale": 0.5,
                "gdn_q_lora_rank": 16,
                "gdn_k_lora_rank": 16,
                "gdn_v_lora_rank": 8,
                "kv_block_size": 32,
                "keep_reader_layers": [7]
            }}"#,
            dims.d,
            dims.moe_inter,
            dims.num_layers,
            dims.attn_heads,
            lt.join(","),
        );
        std::fs::write(ad_dir.join("adapter_config.json"), cfg_json)?;

        struct StBuilder {
            headers: Vec<String>,
            data: Vec<u8>,
        }
        impl StBuilder {
            fn add_bf16(&mut self, name: String, shape: Vec<usize>, seed: usize, scale: f32, bias: f32) {
                let n: usize = shape.iter().product();
                let start = self.data.len();
                for i in 0..n {
                    let x = ((((i.wrapping_mul(37).wrapping_add(seed * 13 + 7)) % 199) as f32) - 99.0)
                        * scale
                        + bias;
                    self.data.extend_from_slice(&f32_to_bf16_bits(x).to_le_bytes());
                }
                let end = self.data.len();
                let shape_s: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
                self.headers.push(format!(
                    "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                    shape_s.join(",")
                ));
            }
            fn add_f32(&mut self, name: String, shape: Vec<usize>, vals: Vec<f32>) {
                let start = self.data.len();
                for v in vals {
                    self.data.extend_from_slice(&v.to_le_bytes());
                }
                let end = self.data.len();
                let shape_s: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
                self.headers.push(format!(
                    "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                    shape_s.join(",")
                ));
            }
        }
        let mut st = StBuilder {
            headers: Vec::new(),
            data: Vec::new(),
        };
        for l in 0..dims.num_layers {
            if (l + 1) % 4 != 0 || readers.contains(&l) {
                continue;
            }
            let p = format!("layers.{l}.mixer");
            st.add_bf16(format!("{p}.q_rec_lora_a.weight"), vec![16, dims.d], l + 1, 0.002, 0.0);
            st.add_bf16(format!("{p}.q_rec_lora_b.weight"), vec![dims.attn_heads * 256, 16], l + 2, 0.002, 0.0);
            st.add_bf16(format!("{p}.k_rec_lora_a.weight"), vec![16, dims.d], l + 3, 0.002, 0.0);
            st.add_bf16(format!("{p}.k_rec_lora_b.weight"), vec![512, 16], l + 4, 0.002, 0.0);
            st.add_bf16(format!("{p}.v_rec_lora_a.weight"), vec![8, dims.d], l + 5, 0.002, 0.0);
            st.add_bf16(format!("{p}.v_rec_lora_b.weight"), vec![512, 8], l + 6, 0.002, 0.0);
            st.add_bf16(format!("{p}.q_norm_rec.weight"), vec![256], l + 7, 0.0005, 0.0);
            st.add_bf16(format!("{p}.k_norm_rec.weight"), vec![256], l + 8, 0.0005, 0.0);
            st.add_bf16(format!("{p}.a_proj.weight"), vec![2, dims.d], l + 9, 0.002, 0.0);
            st.add_f32(format!("{p}.A_log"), vec![2], vec![-1.5, -1.5]);
            st.add_f32(format!("{p}.dt_bias"), vec![2], vec![-2.0, -2.0]);
            st.add_bf16(format!("{p}.b_proj.weight"), vec![2, dims.d], l + 10, 0.002, 0.0);
            st.add_f32(format!("{p}.b_proj.bias"), vec![2], vec![-0.5, -0.5]);
            st.add_f32(format!("{p}.gdn_scale"), vec![1, dims.attn_heads, 1, 256], vec![0.15; dims.attn_heads * 256]);
            st.add_bf16(format!("{p}.router_proj.weight"), vec![2, dims.d], l + 11, 0.003, 0.0);
            st.add_f32(format!("{p}.router_proj.bias"), vec![2], vec![0.1, 0.1]);
            st.add_f32(format!("{p}.router_stat_weights"), vec![2, 3], vec![0.5; 6]);
            st.add_f32(format!("{p}.router_threshold"), vec![2], vec![0.25, 0.25]);
            st.add_bf16(format!("{p}.mass_proj.weight"), vec![dims.attn_heads, dims.d], l + 12, 0.002, 0.0);
            st.add_f32(format!("{p}.mass_proj.bias"), vec![dims.attn_heads], vec![-0.2; dims.attn_heads]);
            st.add_f32(format!("{p}.raw_mass_scale"), vec![dims.attn_heads], vec![0.5; dims.attn_heads]);
        }
        let hdr = format!("{{{}}}", st.headers.join(","));
        {
            let mut f = std::fs::File::create(ad_dir.join("ark_gdn_adapter.safetensors"))?;
            f.write_all(&(hdr.len() as u64).to_le_bytes())?;
            f.write_all(hdr.as_bytes())?;
            f.write_all(&st.data)?;
        }

        let tiered = TieredKvConfig::tiered(ColdKvFormat::WhtQ4, 64, 2048);
        let opts = LoadOptions {
            max_ctx: 4096,
            prefill_batch: 256,
            vram_gib: Some(2.0),
            ram_gib: 1.0,
            tiered_kv: tiered,
            ark_gdn_dir: Some(ad_dir.clone()),
            ark_gdn_min_evict_pos: 84,
            ..Default::default()
        };
        let ctx = CudaContext::new(0)?;
        let (model, _, _, _) =
            Qwen4ExpModel::load(&ctx, &dir, &dir.join("experts.m3tis"), &opts, Some(8))?;
        assert!(model.dev.is_ark_gdn());
        assert!(model.dev.has_kept_readers());
        assert!(model.dev.has_attn_kv());
        let mut engine = Qwen4ExpEngine::from_model(model, &opts, Instant::now())?;
        assert!(
            engine.graphs.as_ref().is_some_and(|g| g.ark_short_ctx_graph),
            "expected initial DecodeGraphs capture at pos=0 to use zero-tax short-ctx graph"
        );
        assert!(matches!(engine.state.mixers[3], MixerState::ArkGdn { .. }));
        assert!(matches!(engine.state.mixers[7], MixerState::Attn { index: Some(_), .. }));
        // Snapshot is required for `commit_verified` partial-accept rollback.
        if engine.mtp_snapshot.is_none() {
            engine.mtp_snapshot = Some(spec::Snapshot::new(&engine.model.dev, &engine.state)?);
        }

        // 1. Dense regime (pos = 80 > S+W=68, < DENSE_LIMIT=2048): verify_rows + commit_verified
        //    (partial accept 2/4 and full accept 4/4) matches serial DecodeGraph logits.
        let dense_prompt: Vec<i32> = (0..80).map(|i| 100 + (i % 500) as i32).collect();
        let suffix: [i32; 6] = [201, 302, 403, 504, 605, 706];
        engine.reset()?;
        engine.model.prefill_batch(&mut engine.state, &dense_prompt)?;
        let mut serial_dense = Vec::new();
        for &tok in &suffix {
            serial_dense = engine.decode_logits(tok)?;
        }
        assert!(serial_dense.iter().all(|v| v.is_finite()));

        engine.reset()?;
        engine.model.prefill_batch(&mut engine.state, &dense_prompt)?;
        engine.refresh_ark_graphs_after_prefill(Some(4), true)?;
        assert!(
            engine.graphs.as_ref().is_some_and(|g| g.ark_short_ctx_graph),
            "Round A/B must start with ark_short_ctx_graph=true to exercise min_evict_pos crossing inside commit_verified"
        );
        // Round A: verify 4, accept 2 (partial accept).
        let pos_a = engine.state.position;
        let rows_a = [suffix[0], suffix[1], 999, 998];
        engine.mtp_snapshot.as_mut().unwrap().save(&engine.model.dev, &engine.state)?;
        let x_a = engine.verify_rows(&rows_a)?;
        engine.check_decode()?;
        let g_a = matches!(x_a, spec::Stacks::Graph(_));
        assert!(g_a, "expected VerifyGraph in dense regime");
        engine.commit_verified(pos_a, &rows_a, 2, g_a)?;
        assert_eq!(engine.state.position, 82);
        // Round B: verify 4, accept 4 (full accept) crossing ark_gdn_min_evict_pos=84 (82 -> 86).
        // VerifyGraph::x MUST stay alive after commit_verified so MTP/DFlash can read x_b.ptr()!
        let pos_b = engine.state.position;
        let rows_b = [suffix[2], suffix[3], suffix[4], suffix[5]];
        engine.mtp_snapshot.as_mut().unwrap().save(&engine.model.dev, &engine.state)?;
        let x_b = engine.verify_rows(&rows_b)?;
        let scores_b = engine.model.row_scores(x_b.ptr(), 3)?;
        let spec_dense = engine.model.dev.read::<f32>(&scores_b)?;
        engine.check_decode()?;
        let g_b = matches!(x_b, spec::Stacks::Graph(_));
        engine.commit_verified(pos_b, &rows_b, 4, g_b)?;
        assert_eq!(engine.state.position, 86);
        assert!(
            engine.graphs.is_some(),
            "commit_verified crossing min_evict_pos must NOT drop graphs while x_b.ptr() is live"
        );
        // Simulate MTP reading x_b.ptr() AFTER commit_verified (would UAF/segfault if graphs were dropped).
        let scores_b_post = engine.model.row_scores(x_b.ptr(), 3)?;
        let spec_dense_post = engine.model.dev.read::<f32>(&scores_b_post)?;
        assert_eq!(spec_dense, spec_dense_post, "x_b.ptr() must remain valid and unchanged after commit_verified");
        engine.check_decode()?;
        // Next refresh before the following step must transition out of ark_short_ctx_graph.
        engine.ensure_graphs_fresh()?;
        assert!(
            engine.graphs.as_ref().is_some_and(|g| !g.ark_short_ctx_graph),
            "ensure_graphs_fresh past min_evict_pos must recapture full GDN decode graph"
        );
        let dense_diff = serial_dense
            .iter()
            .zip(spec_dense.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            dense_diff < 5e-2,
            "Qwen4 mixed Ark+Reader dense verify+commit drift vs serial DecodeGraph: {dense_diff}"
        );

        // 2. Sparse regime (> DENSE_LIMIT=2048) crossing the kept Reader's tiered-KV eviction
        //    boundary (64 + 2048 + 128 = 2240) through DecodeGraph AND VerifyGraph!
        let boundary = tiered.n_sink + tiered.hot_window + tiered.flush_block;
        assert_eq!(boundary, 2240);
        let long_prompt: Vec<i32> = (0..(boundary - 2)).map(|i| 100 + (i % 700) as i32).collect();
        engine.reset()?;
        for chunk in long_prompt.chunks(256) {
            engine.model.prefill_batch(&mut engine.state, chunk)?;
        }
        assert_eq!(engine.state.position, boundary - 2);
        assert_eq!(engine.state.first_kv().unwrap().cold_end(), 0);
        assert_eq!(engine.state.tile_rows(boundary - 2, 8), 2);

        // Sparse DecodeGraph steps crossing 2238 -> 2239 -> 2240 -> 2241.
        for step in 0..3 {
            let logits = engine.decode_logits(150 + step)?;
            assert!(logits.iter().all(|v| v.is_finite()), "non-finite sparse decode logits at step {step}");
        }
        assert_eq!(engine.state.position, boundary + 1);
        assert_eq!(
            engine.state.first_kv().unwrap().cold_len(),
            tiered.flush_block,
            "sparse DecodeGraph step must evict kept Reader KV at boundary {boundary}"
        );

        // Sparse VerifyGraph capture + partial accept (2/4) + full accept (4/4) with active cold KV!
        let pos_s1 = engine.state.position;
        let rows_s1 = [310, 311, 912, 913];
        engine.mtp_snapshot.as_mut().unwrap().save(&engine.model.dev, &engine.state)?;
        let x_s1 = engine.verify_rows(&rows_s1)?;
        let sc_s1 = engine.model.row_scores(x_s1.ptr(), 1)?;
        let logits_s1 = engine.model.dev.read::<f32>(&sc_s1)?;
        engine.check_decode()?;
        assert!(logits_s1.iter().all(|v| v.is_finite()));
        let g_s1 = matches!(x_s1, spec::Stacks::Graph(_));
        assert!(g_s1, "expected sparse VerifyGraph capture past DENSE_LIMIT");
        engine.commit_verified(pos_s1, &rows_s1, 2, g_s1)?;
        assert_eq!(engine.state.position, pos_s1 + 2);

        let pos_s2 = engine.state.position;
        let rows_s2 = [312, 313, 314, 315];
        engine.mtp_snapshot.as_mut().unwrap().save(&engine.model.dev, &engine.state)?;
        let x_s2 = engine.verify_rows(&rows_s2)?;
        let sc_s2 = engine.model.row_scores(x_s2.ptr(), 3)?;
        let logits_s2 = engine.model.dev.read::<f32>(&sc_s2)?;
        engine.check_decode()?;
        assert!(logits_s2.iter().all(|v| v.is_finite()));
        let g_s2 = matches!(x_s2, spec::Stacks::Graph(_));
        engine.commit_verified(pos_s2, &rows_s2, 4, g_s2)?;
        assert_eq!(engine.state.position, pos_s2 + 4);

        // Compare final sparse DecodeGraph step against fresh reset + verify clean reset of both states.
        let sparse_post = engine.decode_logits(316)?;
        assert!(sparse_post.iter().all(|v| v.is_finite()));
        engine.reset()?;
        assert_eq!(engine.state.first_kv().unwrap().cold_len(), 0);
        if let MixerState::ArkGdn { state, .. } = &engine.state.mixers[3] {
            let lens = state.read_kv_lens(&engine.model.dev.s)?;
            assert_eq!(lens, vec![0, 0]);
        }
        // Post-prefill refresh on a new short prompt after a long request must reclaim short-ctx graph.
        engine.model.prefill_batch(&mut engine.state, &dense_prompt[..16])?;
        engine.refresh_ark_graphs_after_prefill(None, false)?;
        assert!(
            engine.graphs.as_ref().is_some_and(|g| g.ark_short_ctx_graph),
            "refresh_ark_graphs_after_prefill on short prompt must restore zero-tax short-ctx graph"
        );

        let _ = std::fs::remove_dir_all(&ad_dir);
        Ok(())
    }
}


#[test]
fn exl3_blocks_keep_shared_inter() {
    for base in [Qwen4Dims::EXP_125B, Qwen4Dims::MOE_35B] {
        for width in (128..=base.moe_inter).step_by(128) {
            let dims = base.with_routed_inter(width);
            assert_eq!(dims.shared_inter, base.moe_inter);
            assert_eq!(dims.moe_inter, width);
            assert_eq!(dims.d % dims.compact_down_cols, 0);
            assert!(dims.compact_down_cols <= width && dims.compact_down_cols % 128 == 0);
        }
    }
}

#[test]
#[ignore = "requires CUDA and M3TIS_QWEN4_DIR with a Flash-Next checkpoint and experts.m3tis"]
fn gpu_qwen4_reap_block_trace() -> Result<()> {
    let opts = LoadOptions { vram_gib: Some(1.8), ram_gib: 2., ..Default::default() };
    let (mut model, _) = parity::load_model_with(2, opts)?;
    let dir = crate::wsp_probe::tests::TempDir::new("qwen4-trace");
    model.dev.reap_trace_dir = Some(dir.0.clone());
    let dims = model.dev.dims;
    let mut state = model.new_state(64)?;
    let mut routes = [Vec::new(), Vec::new()];
    for tokens in [&[1, 2, 3][..], &[4, 5]] {
        model.forward_with_routes(&mut state, tokens, |i, ids| routes[i].extend_from_slice(ids))?;
    }
    for (l, ids) in routes.iter().enumerate() {
        let raw = std::fs::read(dir.0.join(format!("layer_{l:02}.bin")))?;
        let t = m3tis_format::reap::ReapTrace::read(&raw, l)?;
        assert_eq!((t.lat, t.topk), (dims.d, dims.top_k));
        assert_eq!(t.latent_in.len(), 5 * dims.d);
        assert!(t.latent_in.iter().any(|&x| x != 0));
        assert_eq!(&t.tags, ids);
        assert!(t.weights.iter().all(|w| w.is_finite()));
    }
    Ok(())
}
