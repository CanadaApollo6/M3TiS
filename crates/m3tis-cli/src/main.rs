//! M3TiS CLI — clean-room Rust + CUDA/PTX 3-tier MoE inference engine.
//!
//! Subcommands:
//! - `info <pack.m3tis>`        : Inspect `.m3tis` pack catalog, GPU VRAM, and Linux `io_uring`.
//! - `bench-io <pack.m3tis>`    : Raw zero-copy `O_DIRECT` `io_uring` benchmark directly into CUDA pinned RAM.
//! - `bench-pool <pack.m3tis>`  : Full 3-tier `VRAM <- Pinned RAM <- Dual-Ring NVMe` replay benchmark.
//! - `bench-moe <dir> [pack]`   : Hardware parity + latency gate for EXL3 MoE kernels.
//! - `forward-check <dir> [pack]`: End-to-end forward/decode benchmark and parity check.
//! - `serve <dir> [pack]`       : OpenAI-compatible HTTP/1.1 + SSE inference server.
//! - `pack-v2 <in> <out>`       : Mixed-bitwidth (`3b` hot / `2b` cold) Zipf `.m3tis` v2 packer.

mod exl3_pack;
mod pack_v2;
mod reap_cmd;
mod launcher;
mod live_stats;
mod pi;
mod picker;
mod registry;
mod style;
mod server;

use m3tis_cache::scales::Exl3ScaleBank;
use m3tis_cache::{EvictionPolicy, TieredExpertPool};
use m3tis_cuda::exl3::{Codebook, Exl3ExpertsView, Exl3MoeKernels, Exl3MoeScratch, InputDType};
use m3tis_cuda::tiered_kv::{ColdKvFormat, TieredKvConfig};
use m3tis_cuda::{CudaContext, RouterRemapKernels};
use m3tis_format::chat::{
    format_inkling2_messages, format_inkling2_messages_segments, format_nemotron_h_messages_segments,
    format_qwen35_messages, format_qwen35_messages_segments, format_qwen38_messages,
    format_qwen38_messages_segments, format_qwen4_messages_segments, ChatContentPart,
    RichChatMessage,
};
use m3tis_format::exl3_ref::{f32_to_bf16, reference_exl3_expert_mlp};
use m3tis_format::image::{decode_image_file, DecodedImage};
use m3tis_format::safetensors::SafetensorsIndex;
use m3tis_format::tokenizer::{BpeTokenizer, ChatMessage};
use m3tis_format::PackCatalog;
use m3tis_io::{DirectFile, IoRing, IoStats, ReadOp};
use m3tis_models::engine::{
    derive_branch_seed, detect_model_arch, open_engine, validate_lora_arch, validate_moe_routing_arch, BatchSeqSpec,
    ChatTemplateKind, DsaSelectorMode, GenerateRequest, LoadOptions, ModelArch, MoeTopkNormCalibration,
    SharedPrefixBatchRequest, MAX_MOE_TOP_K, MAX_SHARED_PREFIX_BATCH,
};
use m3tis_models::glm53::{DenseExl3Mode, ForwardOpts, Glm53LoadOptions, Glm53Model};
use m3tis_models::vision::{EncodedImage, VisionEmbedSpan, VisionImageLayout};
use std::env;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 && !picker::interactive() {
        print_usage();
        std::process::exit(2);
    }
    let res = match args.get(1).map_or("pick", String::as_str) {
        "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        "tool" => m3tis_acp::run_tool_cli(&args[2..]),
        "acp" => cmd_acp(&args[2..]),
        "pick" => launcher::run(args.get(2..).unwrap_or(&[])),
        "models" => {
            registry::print_models_catalog();
            Ok(())
        }
        "ls" => registry::print_model_sizes(),
        "rm" => cmd_rm(&args[2..]),
        "pull" => cmd_pull(&args[2..]),
        "run" => cmd_serve(&args[2..], true),
        "serve" => cmd_serve(&args[2..], false),
        "pi" => cmd_pi(&args[2..]),
        "info" => cmd_info(&args[2..]),
        "patch" => cmd_patch(&args[2..]),
        "bench-io" => cmd_bench_io(&args[2..]),
        "bench-pool" => cmd_bench_pool(&args[2..]),
        "bench-moe" => cmd_bench_moe(&args[2..]),
        "bench" | "forward-check" => cmd_forward_check(&args[2..]),
        "pack" => cmd_pack(&args[2..]),
        "pack-v2" => cmd_pack_v2(&args[2..]),
        "reap" => reap_cmd::run(&args[2..]),
        _ => {
            print_usage();
            std::process::exit(2);
        }
    };
    if let Err(e) = res {
        eprintln!("m3tis error: {e}");
        std::process::exit(1);
    }
}

fn print_usage() {
    eprintln!(
        "M3TiS v{} (Rust + CUDA sm_86 + Linux dual-io_uring)",
        env!("CARGO_PKG_VERSION")
    );
    eprintln!("Usage:");
    eprintln!(
        "  metis | m3tis              (in a terminal: pick a catalog model, start it, and chat in Pi with live stats)"
    );
    eprintln!("  m3tis pick [serve flags]   (the same, with serve flags such as --preset warp or --port 8090)");
    eprintln!("  m3tis models | ls");
    eprintln!("  m3tis rm <model> [--companions] [--yes]");
    eprintln!(
        "  m3tis pull <model|owner/repo[@rev]> [--revision <rev>] [--no-drafter] [--no-lora] [--force] [--plain]"
    );
    eprintln!("  m3tis run <model|owner/repo|dir> [--engram-dir <PATH>] [--host 127.0.0.1] [--port 8080] [--preset warp] [--kv-offload-mib <MiB>] [--kv-offload-dir <dir>]");
    eprintln!("  m3tis serve <model|owner/repo|dir> [pack.m3tis] [--preset exact|balanced|turbo|ludicrous|warp] [--drafter <dir> | --no-drafter] [--engram-dir <PATH>] [--solospec <dir>] [--lora <dir|repo> | --no-lora] [--ark-gdn <dir>] [--ark-gdn-threshold-scale <f>] [--ark-gdn-min-evict-pos <N>] [--moe-top-k <1..=16>] [--moe-topk-norm-calibration none|token_alpha]");
    eprintln!("      [--host 127.0.0.1] [--port 8080] [--model-name <id>] [--max-ctx 131072] [--prefill-batch 8192]");
    eprintln!("      [--dsa-selector native|dosa-plus|auto] [--dsa-min-keys N] (opt-in DoSA++ screening; N in index keys, default 24576 or ~49152/ratio)");
    eprintln!("      [--kv-int8 | --no-kv-int8] [--kv-tier q4|kvarn2|int8|bf16|ddr5] [--kv-sink 64] [--kv-window 2048]");
    eprintln!("      [--kv-offload-mib <0 or >=32>] [--kv-offload-dir <dir>] (Qwen4, context >2051)");
    eprintln!("      [--prefix-cache-slots 4] [--prefix-cache-dir <dir> | --no-prefix-cache-dir] [--prefix-cache-max-gib 8.0]");
    eprintln!("      [--dense-exl3 | --no-dense-exl3] [--weight-cache-dir <dir> | --no-weight-cache] [--weight-cache-max-gib 32.0]");
    eprintln!("      [--weight-patch <patch.safetensors>] (run and serve, Qwen3 or GLM-5.3)");
    eprintln!("      [--ram-gib 28] [--thinking | --no-thinking] [--thinking-budget <N>] (0 = unlimited)");
    eprintln!("  m3tis acp [stop|status] [--url http://127.0.0.1:8080] [--model <id>] [--preset <p>] [--ark-gdn <dir>] [--dsa-selector native|dosa-plus|auto] [--dsa-min-keys N] [--runtime bash|python|both] [--mode code|ask|yolo] [--no-spawn] [--stop-on-exit] [-- <serve flags...>]");
    eprintln!("  m3tis tool [list|search|schema|call] ...  (MCP control-plane CLI used inside `m3tis acp` sessions)");
    eprintln!("  m3tis pi [setup|launch|status] [--url http://127.0.0.1:8080/v1] [--model glm-5.3-flash] [-- <pi args...>]");
    eprintln!("  m3tis pack <checkpoint_dir> [out.m3tis | out_dir/] [--v2] [--force] [--prune-dead] [--prune-dead-exp <1..=254>]");
    eprintln!("      (build an expert pack for EXL3, DeepSeek V4/V4.1 MXFP4 or MXFP8, ERNIE-5.5 MXFP4, or Mistral 5 MXFP4 with optional per-expert dead-neuron pruning)");
    eprintln!("  m3tis info <pack.m3tis>");
    eprintln!("  m3tis patch info <patch.safetensors>");
    eprintln!("  m3tis bench-io <pack.m3tis> [--qd 24] [--gb 12] [--fixed] [--sqpoll]");
    eprintln!("  m3tis bench-pool <pack.m3tis> [--ram-gib 20] [--vram-gib 4.5] [--rounds 25] [--spec 3] [--policy 2q|clock]");
    eprintln!("  m3tis bench-moe <checkpoint_dir> [pack.m3tis] [--iters 50]");
    eprintln!("  m3tis forward-check (alias bench) <model|checkpoint_dir> [pack.m3tis] (--tokens <csv> | --prompt <text> | --prompt-file <path>) [--image <path> ...]");
    eprintln!("      [--preset exact|balanced|turbo|ludicrous|warp] [--drafter <dir>] [--engram-dir <PATH>] [--solospec <dir>] [--ark-gdn <dir>] [--ark-gdn-threshold-scale <f>] [--ark-gdn-min-evict-pos <N>] [--moe-top-k <1..=16>] [--moe-topk-norm-calibration none|token_alpha] [--max-tokens 64] [--max-ctx 2048] [--prefill-batch 2048]");
    eprintln!("      [--dsa-selector native|dosa-plus|auto] [--dsa-min-keys N] (opt-in DoSA++ screening; N in index keys, default 24576 or ~49152/ratio)");
    eprintln!("      [--kv-int8 | --no-kv-int8] [--kv-tier q4|kvarn2|int8|bf16|ddr5] [--kv-sink 64] [--kv-window 2048]");
    eprintln!("      [--kv-offload-mib <0 or >=32>] [--kv-offload-dir <dir>] (Qwen4, context >2051)");
    eprintln!("      [--prefix-cache-dir <dir>] [--prefix-cache-max-gib 8.0]");
    eprintln!("      [--dense-exl3 | --no-dense-exl3] [--weight-cache-dir <dir> | --no-weight-cache] [--weight-cache-max-gib 32.0]");
    eprintln!("      [--weight-patch <patch.safetensors>] [--wsp-probe <dir>] (use --max-tokens 0 for prefill only)");
    eprintln!("      [--wsp-probe-moe-rows <N>] capture the first N prompt rows with --wsp-probe (GLM-5.3 only, default 0)");
    eprintln!("      [--ram-gib 10] [--vram-gib <f>] [--prewarm | --no-prewarm] [--prewarm-ram | --no-prewarm-ram]");
    eprintln!("      [--spec 4] [--lookahead 1] [--residency-bias 0.0] [--nvme-budget 0] [--nvme-mass 0.0] [--nvme-prune-prob 0.0]");
    eprintln!("      [--max-drafts 7] [--draft-conf 0.7] [--batch 1..=8] [--temp 0.0] [--suffixes \"a|b\"] [--warm-runs 1] [--save-zipf <path>]");
    eprintln!("      [--adaptive-draft] adapt width for GLM-5.3 DFlash2, ERNIE-5.5 and DeepSeek-V4 DSpark, or Mistral 5 MTP. M3TIS_REFLEX=1 or 0 overrides the flag.");
    eprintln!("  m3tis pack-v2 <hot_3b.m3tis> <out_v2.m3tis> (--cold-pack <2b.m3tis> | --requant-cold-2b) [--zipf <hits.bin>] [--hot-frac 0.30] [--dense-prefix 0] [--protect-address-layers | --no-protect-address-layers] [--force]");
    eprintln!("  m3tis reap <calibrate|prune|prune-neurons|re-rank|info> ...  (REAP++ for Mistral 5, ERNIE-5.5, DeepSeek-V4/V4.1 and INTELLECT-4)");
    eprintln!("  m3tis reap calibrate <model> --corpus <file> --out <profile> [--traces-dir <dir>]");
    eprintln!(
        "  m3tis reap prune-neurons <in.m3tis> <traces_dir> <out.m3tis> --ratio <0.0..1.0> [--out-format auto|mxfp4|mxfp8] [--eval-holdout]"
    );
    eprintln!(
        "  m3tis reap prune-neurons <in.m3tis> <traces_dir> --ratio <0.0..1.0> --eval-holdout-only"
    );
}

fn resolve_ckpt_and_pack(args: &[String]) -> Result<(PathBuf, PathBuf), Box<dyn std::error::Error>> {
    // Diagnostics run on the pack as it is: they never build one.
    let resolved = registry::resolve_model_target_no_build(args)?;
    Ok((resolved.ckpt_dir, resolved.pack_path))
}

pub(crate) struct DrafterChoice {
    disabled: bool,
    explicit: Option<PathBuf>,
    qwen4_mtp: bool,
}

impl DrafterChoice {
    pub(crate) fn from_args(
        args: &[String],
        qwen4_mtp: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let disabled = has_flag(args, "--no-drafter");
        let explicit = if !disabled && has_flag(args, "--drafter") {
            let path: String = parse_flag_checked(args, "--drafter", String::new())?;
            if path.trim().is_empty() {
                return Err("missing value for --drafter".into());
            }
            Some(PathBuf::from(path))
        } else {
            None
        };
        Ok(Self {
            disabled,
            explicit,
            qwen4_mtp,
        })
    }

    fn prefers_mtp(&self, is_flash_next: bool) -> bool {
        is_flash_next && self.qwen4_mtp && !self.disabled && self.explicit.is_none()
    }

    pub(crate) fn allow_catalog(&self, entry: &registry::CatalogEntry) -> bool {
        !self.disabled
            && self.explicit.is_none()
            && !self.prefers_mtp(matches!(
                entry.id,
                "qwen3.8-flash-next" | "qwen3.8-flash-next-uncensored"
            ))
    }

    fn dir(
        &self,
        arch: Option<ModelArch>,
        ckpt_dir: &Path,
        catalog_dir: impl FnOnce() -> Option<PathBuf>,
    ) -> Option<PathBuf> {
        if self.disabled || self.prefers_mtp(arch == Some(ModelArch::Qwen4Exp)) {
            return None;
        }
        self.explicit.clone().or_else(catalog_dir).or_else(|| {
            (!arch.is_some_and(ModelArch::is_qwen4) && ckpt_dir.join("mtp.safetensors").exists())
                .then(|| ckpt_dir.to_path_buf())
        })
    }
}

fn parse_solospec_dir(
    args: &[String],
    drafter: &DrafterChoice,
) -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let raw: String = parse_flag_checked(args, "--solospec", String::new())?;
    let trimmed = raw.trim();
    if has_flag(args, "--solospec") && trimmed.is_empty() {
        return Err("missing value for --solospec".into());
    }
    let dir = (!trimmed.is_empty()).then(|| PathBuf::from(trimmed));
    if dir.is_some() {
        if drafter.disabled {
            return Err(
                "--solospec cannot be combined with --no-drafter (--solospec already disables external drafters)"
                    .into(),
            );
        }
        if has_flag(args, "--drafter") {
            return Err("--solospec cannot be combined with --drafter".into());
        }
    }
    Ok(dir)
}

fn parse_dense_exl3_mode(args: &[String]) -> Result<DenseExl3Mode, Box<dyn std::error::Error>> {
    let force = has_flag(args, "--dense-exl3");
    let off = has_flag(args, "--no-dense-exl3");
    if force && off {
        return Err("cannot specify both --dense-exl3 and --no-dense-exl3".into());
    }
    if force {
        Ok(DenseExl3Mode::Force)
    } else if off {
        Ok(DenseExl3Mode::Off)
    } else {
        Ok(DenseExl3Mode::Auto)
    }
}

fn parse_weight_cache_opts(args: &[String]) -> Result<(Option<PathBuf>, f64), Box<dyn std::error::Error>> {
    let disable = has_flag(args, "--no-weight-cache");
    let has_dir_flag = has_flag(args, "--weight-cache-dir");
    let dir_str: String = parse_flag_checked(args, "--weight-cache-dir", String::new())?;
    if disable && has_dir_flag {
        return Err("cannot specify both --weight-cache-dir and --no-weight-cache".into());
    }
    if has_dir_flag && dir_str.trim().is_empty() {
        return Err("invalid --weight-cache-dir '' (expected non-empty path)".into());
    }
    let max_gib: f64 = parse_flag_checked(args, "--weight-cache-max-gib", 32.0)?;
    if !max_gib.is_finite() || max_gib < 0.0 {
        return Err(format!("invalid --weight-cache-max-gib '{max_gib}' (expected >= 0.0)").into());
    }
    if disable || max_gib == 0.0 {
        return Ok((None, max_gib));
    }
    let dir = if has_dir_flag {
        Some(PathBuf::from(dir_str))
    } else {
        Some(registry::default_weight_cache_dir())
    };
    Ok((dir, max_gib))
}

fn parse_max_ctx(args: &[String], arch: Option<ModelArch>, default: usize) -> Result<usize, Box<dyn std::error::Error>> {
    if arch == Some(ModelArch::Qwen4Moe) {
        parse_flag_checked(args, "--max-ctx", default)
    } else {
        Ok(parse_flag(args, "--max-ctx", default))
    }
}

fn parse_tiered_kv(args: &[String]) -> Result<TieredKvConfig, Box<dyn std::error::Error>> {
    let tier_str: String = parse_flag(args, "--kv-tier", "q4".to_string());
    let cold_fmt = ColdKvFormat::parse(&tier_str).ok_or_else(|| {
        format!("unknown --kv-tier '{tier_str}' (expected q4|kvarn2|int8|bf16|ddr5)")
    })?;
    let n_sink: usize = parse_flag(args, "--kv-sink", 64);
    let hot_window: usize = parse_flag(args, "--kv-window", 2048);
    Ok(TieredKvConfig::tiered(cold_fmt, n_sink, hot_window))
}

fn parse_kv_offload(args: &[String]) -> Result<(usize, Option<PathBuf>), Box<dyn std::error::Error>> {
    let mib = parse_flag_checked(args, "--kv-offload-mib", 0usize)?;
    if mib != 0 && !(32..=(i32::MAX as usize / 128)).contains(&mib) {
        return Err("--kv-offload-mib must be 0 (off) or at least 32 MiB and fit the KV block table".into());
    }
    let dir = parse_flag_checked(args, "--kv-offload-dir", String::new())?;
    Ok((mib, (!dir.is_empty()).then(|| PathBuf::from(dir))))
}

fn parse_dsa_opts(args: &[String]) -> Result<(DsaSelectorMode, usize), Box<dyn std::error::Error>> {
    let mut mode = DsaSelectorMode::Native;
    let mut min_keys = 0;
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        let (flag, inline) = arg.split_once('=').map_or((arg, None), |(k, v)| (k, Some(v)));
        if !matches!(flag, "--dsa-selector" | "--dsa-min-keys") {
            continue;
        }
        let value = inline.or_else(|| args.next()).ok_or_else(|| format!("missing value for {flag}"))?;
        if flag == "--dsa-selector" {
            mode = match value {
                "native" => DsaSelectorMode::Native,
                "dosa-plus" => DsaSelectorMode::DosaPlus,
                "auto" => DsaSelectorMode::Auto,
                _ => return Err(format!("invalid --dsa-selector '{value}' (expected native|dosa-plus|auto)").into()),
            };
        } else {
            min_keys = value.parse::<usize>().ok().filter(|n| (1..=i32::MAX as usize).contains(n))
                .ok_or_else(|| format!("invalid --dsa-min-keys '{value}' (expected a positive 32-bit count)"))?;
        }
    }
    Ok((mode, min_keys))
}

fn parse_moe_routing_opts(
    args: &[String],
) -> Result<(Option<usize>, MoeTopkNormCalibration), Box<dyn std::error::Error>> {
    let mut moe_top_k: Option<usize> = None;
    let mut cal = MoeTopkNormCalibration::None;
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k == "--moe-top-k" || k == "--moe-topk-norm-calibration" => (k, Some(v)),
            _ => (arg, None),
        };
        match flag {
            "--moe-top-k" => {
                let (raw, step) = if let Some(v) = inline_val {
                    if v.is_empty() {
                        return Err("missing value for --moe-top-k".into());
                    }
                    (v, 1usize)
                } else {
                    let v = args
                        .get(i + 1)
                        .ok_or("missing value for --moe-top-k")?
                        .as_str();
                    if is_known_cli_flag(v) {
                        return Err(format!("missing value for --moe-top-k (got option '{v}')").into());
                    }
                    (v, 2usize)
                };
                let k: usize = raw
                    .parse()
                    .map_err(|e| format!("invalid value '{raw}' for --moe-top-k: {e}"))?;
                if k == 0 || k > MAX_MOE_TOP_K {
                    return Err(format!(
                        "invalid --moe-top-k {k}: expected 1..={MAX_MOE_TOP_K}"
                    )
                    .into());
                }
                moe_top_k = Some(k);
                i += step;
            }
            "--moe-topk-norm-calibration" => {
                let (raw, step) = if let Some(v) = inline_val {
                    if v.is_empty() {
                        return Err("missing value for --moe-topk-norm-calibration".into());
                    }
                    (v, 1usize)
                } else {
                    let v = args
                        .get(i + 1)
                        .ok_or("missing value for --moe-topk-norm-calibration")?
                        .as_str();
                    if is_known_cli_flag(v) {
                        return Err(format!(
                            "missing value for --moe-topk-norm-calibration (got option '{v}')"
                        )
                        .into());
                    }
                    (v, 2usize)
                };
                cal = MoeTopkNormCalibration::parse(raw)?;
                i += step;
            }
            _ => {
                i += 1;
            }
        }
    }
    Ok((moe_top_k, cal))
}

fn parse_flag<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    for i in 0..args.len().saturating_sub(1) {
        if args[i] == name {
            if let Ok(v) = args[i + 1].parse::<T>() {
                return v;
            }
        }
    }
    default
}

const DEFAULT_ARK_GDN_MIN_EVICT_POS: usize = 2048;

const KNOWN_CLI_FLAGS: &[&str] = &[
    "--adaptive-draft",
    "--ark-gdn",
    "--ark-gdn-min-evict-pos",
    "--ark-gdn-threshold-scale",
    "--auto-pull",
    "--batch",
    "--bf16-dense",
    "--bf16-drafter",
    "--bf16-head",
    "--chunk-rows",
    "--codebook",
    "--cold-pack",
    "--context",
    "--cpu-hybrid",
    "--cpu-hybrid-always",
    "--decode-text",
    "--dense-exl3",
    "--dense-prefix",
    "--dense-q3",
    "--dense-q3-moe",
    "--draft-conf",
    "--drafter",
    "--dry-run",
    "--engram-dir",
    "--drafter-q3",
    "--dsa-selector",
    "--dsa-min-keys",
    "--dyn-mass",
    "--dyn-min-k",
    "--dyn-topk",
    "--dyn-topk-min",
    "--fixed",
    "--force",
    "--gb",
    "--gpu-ms",
    "--host",
    "--hot-frac",
    "--image",
    "--iters",
    "--kv-int8",
    "--kv-offload-dir",
    "--kv-offload-mib",
    "--kv-sink",
    "--kv-tier",
    "--kv-window",
    "--lookahead",
    "--lora",
    "--max-ctx",
    "--max-drafts",
    "--mtp-tau",
    "--max-tokens",
    "--model",
    "--model-name",
    "--models-json",
    "--moe-top-k",
    "--moe-topk-norm-calibration",
    "--no-adaptive-draft",
    "--no-dense-exl3",
    "--no-dense-q3",
    "--no-drafter",
    "--no-drafter-q3",
    "--no-kv-int8",
    "--no-lora",
    "--no-prefix-cache-dir",
    "--no-prewarm",
    "--no-prewarm-ram",
    "--no-protect-address-layers",
    "--no-thinking",
    "--no-tree",
    "--no-tree-verify",
    "--no-weight-cache",
    "--nvme-budget",
    "--nvme-mass",
    "--nvme-prune-prob",
    "--nvme-prune-row",
    "--nvme-strict-k",
    "--nvme-tail-row",
    "--plain",
    "--policy",
    "--port",
    "--prefill-batch",
    "--prefix-cache-dir",
    "--prefix-cache-max-gib",
    "--prefix-cache-slots",
    "--preset",
    "--prompt",
    "--prompt-file",
    "--prewarm",
    "--prewarm-ram",
    "--protect-address-layers",
    "--qd",
    "--ram-gib",
    "--requant-cold-2b",
    "--residency-bias",
    "--residency-strict-k",
    "--revision",
    "--rounds",
    "--save-zipf",
    "--self-spec",
    "--self-spec-conf",
    "--solospec",
    "--spec",
    "--sqpoll",
    "--suffixes",
    "--temp",
    "--thinking",
    "--thinking-budget",
    "--tokens",
    "--tree-verify",
    "--url",
    "--vram-gib",
    "--warm-runs",
    "--weight-cache-dir",
    "--weight-cache-max-gib",
    "--weight-patch",
    "--wsp-probe",
    "--wsp-probe-moe-rows",
    "--zero-stall",
    "--zero-stall-mass",
    "--zipf",
];

fn is_known_cli_flag(s: &str) -> bool {
    KNOWN_CLI_FLAGS.contains(&s)
}

fn parse_flag_checked<T: std::str::FromStr>(
    args: &[String],
    name: &str,
    default: T,
) -> Result<T, Box<dyn std::error::Error>>
where
    T::Err: std::fmt::Display,
{
    for i in 0..args.len() {
        if args[i] == name {
            let raw = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value for {name}"))?;
            if is_known_cli_flag(raw) {
                return Err(format!("missing value for {name} (got option '{raw}')").into());
            }
            return raw
                .parse::<T>()
                .map_err(|e| format!("invalid value '{raw}' for {name}: {e}").into());
        }
    }
    Ok(default)
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

struct DecodeTuning {
    fwd: ForwardOpts,
    max_drafts: usize,
    draft_conf: f64,
    prewarm_vram: bool,
    prewarm_ram: bool,
    dense_q3: bool,
    dense_q3_moe: bool,
    drafter_q3: bool,
}

/// Resolve `--preset exact|balanced|turbo|ludicrous|warp` defaults, then apply explicit CLI overrides.
fn parse_decode_tuning(
    args: &[String],
    default_preset: &str,
    is_qwen4_exp: bool,
) -> Result<DecodeTuning, Box<dyn std::error::Error>> {
    let preset: String = parse_flag(args, "--preset", default_preset.to_string());
    let mut t = match preset.as_str() {
        "" | "exact" => DecodeTuning {
            fwd: ForwardOpts {
                spec_prefetch_p: 4,
                lookahead_depth: 1,
                dyn_topk_mass: 0.0,
                dyn_topk_min_k: 4,
                residency_bias: 0.0,
                residency_strict_k: 3,
                nvme_strict_k: 0,
                nvme_mass: 0.0,
                nvme_tail_row: 0,
                nvme_prune_row: 0,
                nvme_prune_prob: 0.0,
                zero_stall_mass: 0.0,
                self_spec_k: 0,
                self_spec_conf: 0.70,
                cpu_hybrid_max: 0,
                cpu_hybrid_always: false,
                adaptive_draft: false,
                tree_verify: true,
                mtp_tau: 0.0,
            },
            max_drafts: 7,
            draft_conf: 0.7,
            prewarm_vram: false,
            prewarm_ram: false,
            dense_q3: false,
            dense_q3_moe: false,
            drafter_q3: false,
        },
        "balanced" => DecodeTuning {
            fwd: ForwardOpts {
                spec_prefetch_p: 0,
                lookahead_depth: 1,
                dyn_topk_mass: 0.0,
                dyn_topk_min_k: 4,
                residency_bias: 0.04,
                residency_strict_k: 3,
                nvme_strict_k: 3,
                nvme_mass: 0.0,
                nvme_tail_row: 0,
                nvme_prune_row: 0,
                nvme_prune_prob: 0.0,
                zero_stall_mass: 0.0,
                self_spec_k: 0,
                self_spec_conf: 0.70,
                cpu_hybrid_max: 0,
                cpu_hybrid_always: false,
                adaptive_draft: false,
                tree_verify: true,
                mtp_tau: 0.0,
            },
            max_drafts: 4,
            draft_conf: 0.75,
            prewarm_vram: false,
            prewarm_ram: false,
            dense_q3: false,
            dense_q3_moe: false,
            drafter_q3: false,
        },
        "turbo" => DecodeTuning {
            fwd: ForwardOpts {
                spec_prefetch_p: 0,
                lookahead_depth: 1,
                dyn_topk_mass: 0.0,
                dyn_topk_min_k: 4,
                residency_bias: 0.05,
                residency_strict_k: 2,
                nvme_strict_k: 1,
                nvme_mass: 0.65,
                nvme_tail_row: 0,
                nvme_prune_row: 0,
                nvme_prune_prob: 0.0,
                zero_stall_mass: 0.0,
                self_spec_k: 0,
                self_spec_conf: 0.70,
                cpu_hybrid_max: 0,
                cpu_hybrid_always: false,
                adaptive_draft: false,
                tree_verify: true,
                mtp_tau: 0.0,
            },
            max_drafts: 4,
            draft_conf: 0.75,
            prewarm_vram: false,
            prewarm_ram: false,
            dense_q3: false,
            dense_q3_moe: false,
            drafter_q3: false,
        },
        "ludicrous" => DecodeTuning {
            fwd: ForwardOpts {
                spec_prefetch_p: 0,
                lookahead_depth: 1,
                dyn_topk_mass: 0.0,
                dyn_topk_min_k: 4,
                residency_bias: 0.06,
                residency_strict_k: 2,
                nvme_strict_k: 1,
                nvme_mass: 0.50,
                nvme_tail_row: 0,
                nvme_prune_row: 0,
                nvme_prune_prob: 0.0,
                zero_stall_mass: 0.0,
                self_spec_k: 0,
                self_spec_conf: 0.70,
                cpu_hybrid_max: 0,
                cpu_hybrid_always: false,
                adaptive_draft: false,
                tree_verify: true,
                mtp_tau: 0.0,
            },
            max_drafts: 4,
            draft_conf: 0.75,
            prewarm_vram: false,
            prewarm_ram: false,
            dense_q3: false,
            dense_q3_moe: false,
            drafter_q3: false,
        },
        "warp" => DecodeTuning {
            fwd: ForwardOpts {
                spec_prefetch_p: 0,
                lookahead_depth: 1,
                dyn_topk_mass: 0.0,
                dyn_topk_min_k: 4,
                residency_bias: 0.05,
                residency_strict_k: 2,
                nvme_strict_k: 1,
                nvme_mass: 0.45,
                nvme_tail_row: 0,
                nvme_prune_row: 0,
                nvme_prune_prob: 0.65,
                zero_stall_mass: 0.0,
                self_spec_k: 0,
                self_spec_conf: 0.70,
                cpu_hybrid_max: 0,
                cpu_hybrid_always: false,
                adaptive_draft: false,
                tree_verify: false,
                mtp_tau: 0.0,
            },
            max_drafts: 7,
            draft_conf: 0.45,
            prewarm_vram: true,
            prewarm_ram: true,
            dense_q3: false,
            dense_q3_moe: false,
            drafter_q3: false,
        },
        other => {
            return Err(format!(
                "unknown --preset '{other}' (expected exact|balanced|turbo|ludicrous|warp)"
            )
            .into());
        }
    };
    t.fwd.spec_prefetch_p = parse_flag(args, "--spec", t.fwd.spec_prefetch_p);
    t.fwd.lookahead_depth = parse_flag(args, "--lookahead", t.fwd.lookahead_depth);
    t.fwd.dyn_topk_mass = parse_flag(args, "--dyn-mass", t.fwd.dyn_topk_mass);
    t.fwd.dyn_topk_min_k = parse_flag(args, "--dyn-min-k", t.fwd.dyn_topk_min_k);
    t.fwd.residency_bias = parse_flag(args, "--residency-bias", t.fwd.residency_bias);
    t.fwd.residency_strict_k = parse_flag(args, "--residency-strict-k", t.fwd.residency_strict_k);
    let nvme_budget = parse_flag_checked(args, "--nvme-budget", t.fwd.nvme_strict_k)?;
    t.fwd.nvme_strict_k = parse_flag_checked(args, "--nvme-strict-k", nvme_budget)?;
    t.fwd.nvme_mass = parse_flag(args, "--nvme-mass", t.fwd.nvme_mass);
    t.fwd.nvme_tail_row = parse_flag(args, "--nvme-tail-row", t.fwd.nvme_tail_row);
    t.fwd.nvme_prune_row = parse_flag(args, "--nvme-prune-row", t.fwd.nvme_prune_row);
    t.fwd.nvme_prune_prob = parse_flag(args, "--nvme-prune-prob", t.fwd.nvme_prune_prob);
    t.fwd.zero_stall_mass = parse_flag(args, "--zero-stall", t.fwd.zero_stall_mass);
    t.fwd.self_spec_k = parse_flag(args, "--self-spec", t.fwd.self_spec_k);
    t.fwd.self_spec_conf = parse_flag(args, "--self-spec-conf", t.fwd.self_spec_conf);
    t.fwd.cpu_hybrid_max = parse_flag(args, "--cpu-hybrid", t.fwd.cpu_hybrid_max);
    if has_flag(args, "--cpu-hybrid-always") {
        t.fwd.cpu_hybrid_always = true;
    }
    if has_flag(args, "--adaptive-draft") {
        t.fwd.adaptive_draft = true;
    }
    if has_flag(args, "--no-adaptive-draft") {
        t.fwd.adaptive_draft = false;
    }
    if has_flag(args, "--tree-verify") {
        t.fwd.tree_verify = true;
    }
    if has_flag(args, "--no-tree-verify") {
        t.fwd.tree_verify = false;
    }
    t.max_drafts = parse_flag(args, "--max-drafts", t.max_drafts);
    t.draft_conf = parse_flag(args, "--draft-conf", t.draft_conf);
    t.fwd.mtp_tau = parse_flag_checked(args, "--mtp-tau", t.fwd.mtp_tau)?;
    if is_qwen4_exp {
        t.prewarm_vram = true;
        t.prewarm_ram = true;
    }
    if has_flag(args, "--prewarm") {
        t.prewarm_vram = true;
    }
    if has_flag(args, "--no-prewarm") {
        t.prewarm_vram = false;
        t.prewarm_ram = false;
    }
    if has_flag(args, "--prewarm-ram") {
        t.prewarm_vram = true;
        t.prewarm_ram = true;
    }
    if has_flag(args, "--no-prewarm-ram") {
        t.prewarm_ram = false;
    }
    if has_flag(args, "--dense-q3") {
        t.dense_q3 = true;
    }
    if has_flag(args, "--no-dense-q3") {
        t.dense_q3 = false;
        t.dense_q3_moe = false;
    }
    if has_flag(args, "--dense-q3-moe") {
        t.dense_q3_moe = true;
    }
    if has_flag(args, "--drafter-q3") {
        t.drafter_q3 = true;
    }
    if has_flag(args, "--no-drafter-q3") {
        t.drafter_q3 = false;
    }
    Ok(t)
}

fn cmd_info(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let path = PathBuf::from(args.first().ok_or("missing <pack.m3tis>")?);
    let cat = PackCatalog::open(&path)?;
    let ctx = CudaContext::new(0)?;
    let (free, total) = ctx.mem_info()?;
    println!("M3TiS v{} Hardware & Pack Info", env!("CARGO_PKG_VERSION"));
    println!(
        "  GPU : {} (sm_{}{}) | VRAM {:.2} GiB free / {:.2} GiB total",
        ctx.name,
        ctx.sm_major,
        ctx.sm_minor,
        free as f64 / (1u64 << 30) as f64,
        total as f64 / (1u64 << 30) as f64
    );
    println!(
        "  Pack: {:?} | {} layers x {} experts ({} total) | strides {:?} | {:.2} GiB",
        cat.version,
        cat.layers,
        cat.experts_per_layer,
        cat.total_experts(),
        cat.max_strides,
        cat.file_bytes as f64 / (1u64 << 30) as f64
    );
    if cat.has_pruned() {
        let live = cat.live_experts();
        let total = cat.total_experts();
        let pruned = total - live;
        println!(
            "  REAP: {}/{} live ({} pruned, {:.2}%) | mask_hash={:016x}",
            live,
            total,
            pruned,
            100.0 * pruned as f64 / total.max(1) as f64,
            cat.pruned_mask_hash()
        );
    }
    Ok(())
}

fn cmd_bench_io(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let path = PathBuf::from(args.first().ok_or("missing <pack.m3tis>")?);
    let qd: usize = parse_flag(args, "--qd", 24);
    let target_gb: f64 = parse_flag(args, "--gb", 12.0);
    let use_fixed = has_flag(args, "--fixed");
    let use_sqpoll = has_flag(args, "--sqpoll");

    let cat = PackCatalog::open(&path)?;
    let df = DirectFile::open(&path)?;
    let ctx = CudaContext::new(0)?;

    let comp_bytes = cat.max_strides[0]; // 3 MiB per trellis
    let buf_bytes = qd * comp_bytes;
    let mut pinned = ctx.alloc_pinned(buf_bytes)?;
    let mut ring = IoRing::new(64, use_sqpoll)?;
    if use_fixed {
        if let Err(e) = ring.register_buffers(&[(pinned.as_mut_ptr(), buf_bytes)]) {
            eprintln!("[bench-io] note: register_buffers unavailable ({e}); falling back to direct O_DIRECT read");
        }
    }

    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let total_experts = cat.total_experts();
    let target_bytes = (target_gb * 1e9) as u64;
    let mut stats = IoStats::default();
    let mut ops = Vec::with_capacity(qd);
    let mut batches = 0u64;

    let t0 = Instant::now();
    while stats.bytes < target_bytes {
        ops.clear();
        for i in 0..qd {
            let key = (rng.next_u64() as usize) % total_experts;
            let comp = &cat.entries[key].components[i % 3];
            let dst = unsafe { pinned.as_mut_ptr().add(i * comp_bytes) };
            ops.push(ReadOp {
                fd: df.fd(),
                offset: comp.offset,
                dst,
                len: comp.aligned_len,
                user_data: i as u64,
                fixed_buf_idx: if use_fixed { 0 } else { -1 },
            });
        }
        ring.read_batch_sync(&ops, &mut stats)?;
        batches += 1;
    }
    let dt = t0.elapsed().as_secs_f64();
    let gbps = (stats.bytes as f64) / 1e9 / dt;
    println!(
        "[bench-io] O_DIRECT={} fixed_buf={} sqpoll={} qd={} | {:.2} GB in {:.2}s ({} batches) => {:.2} GB/s",
        df.direct,
        ring.registered_bufs,
        ring.sqpoll,
        qd,
        stats.bytes as f64 / 1e9,
        dt,
        batches,
        gbps
    );
    Ok(())
}

/// Build a Zipf CDF matching GLM-5.3's empirically measured distribution (top 30% = ~73% mass).
fn build_zipf_cdf(n: usize, alpha: f64) -> Vec<f64> {
    let mut cdf = Vec::with_capacity(n);
    let mut sum = 0.0;
    for r in 1..=n {
        sum += 1.0 / (r as f64).powf(alpha);
        cdf.push(sum);
    }
    for v in &mut cdf {
        *v /= sum;
    }
    cdf
}

fn sample_zipf(cdf: &[f64], u: f64) -> usize {
    match cdf.binary_search_by(|x| x.partial_cmp(&u).unwrap()) {
        Ok(i) => i,
        Err(i) => i.min(cdf.len() - 1),
    }
}

fn cpu_file_xor_checksum(path: &PathBuf, entry: &m3tis_format::ExpertEntry) -> Result<u32, Box<dyn std::error::Error>> {
    let mut f = File::open(path)?;
    let mut acc = 0u32;
    let mut buf = vec![0u8; entry.components[0].len];
    for p in 0..3 {
        let c = entry.components[p];
        if buf.len() != c.len {
            buf.resize(c.len, 0);
        }
        f.seek(SeekFrom::Start(c.offset))?;
        f.read_exact(&mut buf)?;
        for chunk in buf.chunks_exact(4) {
            acc ^= u32::from_le_bytes(chunk.try_into().unwrap());
        }
    }
    Ok(acc)
}

fn cmd_bench_pool(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let path = PathBuf::from(args.first().ok_or("missing <pack.m3tis>")?);
    let ram_gib: f64 = parse_flag(args, "--ram-gib", 20.0);
    let vram_gib: f64 = parse_flag(args, "--vram-gib", 4.5);
    let rounds: usize = parse_flag(args, "--rounds", 20);
    let spec_p: usize = parse_flag(args, "--spec", 3);
    let gpu_ms: f64 = parse_flag(args, "--gpu-ms", 4.5);
    let policy_str: String = parse_flag(args, "--policy", "2q".to_string());
    let policy = match policy_str.as_str() {
        "clock" => EvictionPolicy::PlainClock,
        _ => EvictionPolicy::TwoQLfu,
    };

    let ctx = CudaContext::new(0)?;
    let compute_stream = ctx.stream()?;
    let kernels = RouterRemapKernels::load(&ctx)?;
    let mut pool = TieredExpertPool::open(&ctx, &path, vram_gib, ram_gib, policy, false)?;

    let layers = pool.catalog.layers;
    let e_per = pool.catalog.experts_per_layer;
    // alpha=0.92 matches GLM-5.3 measured top10%=43%, top30%=73%, top50%=88%
    let cdf = build_zipf_cdf(e_per, 0.92);
    let mut rng = Rng(0x517c_c1b7_2722_0a95);

    // Pre-generate deterministic Zipf DFlash2 verify batches (~20 unique experts/layer)
    // and 82%-accurate speculative next-layer lookahead lists.
    let mut round_keys: Vec<Vec<Vec<usize>>> = Vec::with_capacity(rounds);
    let mut round_specs: Vec<Vec<Vec<usize>>> = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let mut l_keys = Vec::with_capacity(layers);
        for li in 0..layers {
            let base = li * e_per;
            let mut ks = Vec::with_capacity(20);
            while ks.len() < 20 {
                let k = base + sample_zipf(&cdf, rng.next_f64());
                if !ks.contains(&k) {
                    ks.push(k);
                }
            }
            l_keys.push(ks);
        }
        let mut l_specs = Vec::with_capacity(layers);
        for li in 0..layers {
            if li + 1 >= layers {
                l_specs.push(Vec::new());
                continue;
            }
            let next_base = (li + 1) * e_per;
            let next_real = &l_keys[li + 1];
            let mut pred = Vec::with_capacity(20);
            for &rk in next_real {
                if rng.next_f64() < 0.82 {
                    pred.push(rk);
                } else {
                    pred.push(next_base + sample_zipf(&cdf, rng.next_f64()));
                }
            }
            l_specs.push(pred);
        }
        round_keys.push(l_keys);
        round_specs.push(l_specs);
    }

    // Phase 1: Warm-up rounds (first half)
    let half = rounds / 2;
    let mut demand_wall = Duration::ZERO;
    let mut total_wall = Duration::ZERO;

    let run_round = |pool: &mut TieredExpertPool,
                     r_idx: usize,
                     demand_wall: &mut Duration,
                     total_wall: &mut Duration|
     -> Result<(), Box<dyn std::error::Error>> {
        let rt0 = Instant::now();
        for li in 0..layers {
            let dt0 = Instant::now();
            pool.demand(&compute_stream, li * e_per, e_per, &round_keys[r_idx][li])?;
            *demand_wall += dt0.elapsed();
            pool.mark_compute_done(&compute_stream)?;
            if spec_p > 0 && li + 1 < layers {
                pool.start_spec_prefetch(&round_specs[r_idx][li], spec_p)?;
            }
            // Simulate GPU routed EXL3 + next-layer KDA/DSA mixer window overlapping prefetch_ring!
            if gpu_ms > 0.0 {
                let spin_until = Instant::now() + Duration::from_secs_f64(gpu_ms / 1000.0);
                while Instant::now() < spin_until {
                    std::hint::spin_loop();
                }
            }
        }
        *total_wall += rt0.elapsed();
        Ok(())
    };

    for r in 0..half {
        run_round(&mut pool, r, &mut demand_wall, &mut total_wall)?;
    }

    // Phase 2: Inject a disruptive 1-shot prefill scan (120 cold experts/layer = 5,040 experts)
    // right in the middle to stress-test 2Q/LFU scan shielding vs Plain CLOCK!
    for li in 0..layers {
        let base = li * e_per;
        let scan_keys: Vec<usize> = (160..280).map(|e| base + e).collect();
        pool.demand(&compute_stream, base, e_per, &scan_keys)?;
        pool.mark_compute_done(&compute_stream)?;
    }

    // Reset post-prefill decode stats so we measure the EXACT post-prefill recovery speed!
    let pre_hits = pool.stats.vram_hits + pool.stats.ram_hits;
    let pre_misses = pool.stats.disk_misses;
    let pre_disk = pool.stats.disk_bytes;
    let pre_spec_sub = pool.stats.spec_submitted;
    let pre_spec_hit = pool.stats.spec_hits;
    let pre_spec_early = pool.stats.spec_ready_early;
    demand_wall = Duration::ZERO;
    total_wall = Duration::ZERO;

    for r in half..rounds {
        run_round(&mut pool, r, &mut demand_wall, &mut total_wall)?;
    }

    // End-to-end RTX 3090 bit-exact GPU XOR checksum verification on the last layer's resident expert!
    let check_key = round_keys[rounds - 1][layers - 1][0];
    let gpu_xor = pool.vram_xor_checksum(&ctx, &compute_stream, &kernels, check_key)?;
    let cpu_xor = cpu_file_xor_checksum(&path, &pool.catalog.entries[check_key])?;
    assert_eq!(
        gpu_xor, cpu_xor,
        "GPU VRAM checksum mismatch for expert {check_key}: gpu={gpu_xor:#x} vs cpu={cpu_xor:#x}"
    );

    let post_hits = (pool.stats.vram_hits + pool.stats.ram_hits) - pre_hits;
    let post_misses = pool.stats.disk_misses - pre_misses;
    let post_tot = (post_hits + post_misses).max(1);
    let post_disk = pool.stats.disk_bytes - pre_disk;
    let eff_bw = (post_disk as f64) / 1e9 / demand_wall.as_secs_f64().max(1e-6);
    let sub = pool.stats.spec_submitted - pre_spec_sub;
    let sh = pool.stats.spec_hits - pre_spec_hit;
    let se = pool.stats.spec_ready_early - pre_spec_early;
    // Assume 3.0 tokens/verify-round (our measured DFlash2 average)
    let sim_tps = ((rounds - half) as f64 * 3.0) / total_wall.as_secs_f64();

    println!(
        "[bench-pool policy={:?} spec={} ram={:.1}G vram={:.1}G] post-prefill hit={:.1}% (am_pinned={}) | disk={:.2}GB in demand={:.2}s => eff_BW={:.2} GB/s | spec={}/{} ({:.1}% hit, {:.1}% early) | sim_decode={:.2} tok/s | GPU_XOR_CHECK=BIT-EXACT ({:#010x})",
        policy,
        spec_p,
        ram_gib,
        vram_gib,
        100.0 * post_hits as f64 / post_tot as f64,
        pool.ram_cache.protected_count(),
        post_disk as f64 / 1e9,
        demand_wall.as_secs_f64(),
        eff_bw,
        sh,
        sub,
        100.0 * sh as f64 / sub.max(1) as f64,
        100.0 * se as f64 / sub.max(1) as f64,
        sim_tps,
        gpu_xor
    );
    Ok(())
}

/// Milestone 2 hardware parity + latency gate on REAL GLM-5.3-Flash 3.0bpw routed experts:
/// Streams real Layer-3 experts through `TieredExpertPool` (`O_DIRECT` -> Pinned RAM -> VRAM),
/// loads their real fp16 `suh`/`svh` scales from safetensors, validates GPU Tensor Core outputs
/// against our clean-room CPU FP64 EXL3 oracle, and benchmarks `AHEAD` vs `PLAIN` latency across
/// decode (`rows=1`) and DFlash2 verify (`rows=4, 8, 16`) batch sizes!
fn cmd_bench_moe(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let (ckpt_dir, pack_path) = resolve_ckpt_and_pack(args)?;
    let iters: usize = parse_flag(args, "--iters", 40);
    if detect_model_arch(&ckpt_dir)? == ModelArch::DeepseekV4 {
        // This family has no GLM-specific layer-3 checkpoint or fixed set of eight experts.
        // Benchmark actual routing through its full forward and decode paths.
        let mut bench = args.to_vec();
        if !["--tokens", "--prompt", "--prompt-file"]
            .iter()
            .any(|k| has_flag(args, k))
        {
            bench.extend(["--tokens".into(), "0,3,4,5".into()]);
        }
        if !has_flag(args, "--max-tokens") {
            bench.extend(["--max-tokens".into(), iters.to_string()]);
        }
        return cmd_forward_check(&bench);
    }
    PackCatalog::open_exl3(&pack_path)?;

    let ctx = CudaContext::new(0)?;
    let stream = ctx.stream()?;
    let remap_k = RouterRemapKernels::load(&ctx)?;
    let moe_k = Exl3MoeKernels::load(&ctx)?;

    let t0 = Instant::now();
    let st = SafetensorsIndex::open_dir(&ckpt_dir)?;
    println!(
        "[bench-moe] indexed {} safetensors shards ({} tensors) in {:.2}s",
        st.shards.len(),
        st.tensors.len(),
        t0.elapsed().as_secs_f64()
    );

    // Small 1 GiB VRAM / 2 GiB RAM pool for fast kernel gate
    let mut pool = TieredExpertPool::open(&ctx, &pack_path, 1.0, 2.0, EvictionPolicy::TwoQLfu, false)?;
    pool.catalog.require_exl3()?;
    let dims = 4096usize;
    let inter = 2048usize;
    let e_per = pool.catalog.experts_per_layer; // 288
    let vram_slots = pool.vram_slots();
    let ([d_gt_ptrs, d_ut_ptrs, d_dt_ptrs], _d_k2) = pool.build_exl3_slot_tables(&ctx, &stream, 6)?;

    // Allocate compact scale bank just for layer 0 (model layer 3, 288 experts)
    let mut scales = Exl3ScaleBank::alloc(&ctx, e_per, vram_slots, dims, inter)?;

    // Pick 8 real GLM-5.3 Layer-3 experts to stream from glm53_3bpw.m3tis and verify bit-for-bit!
    let test_experts: [usize; 8] = [0, 7, 19, 42, 88, 127, 201, 287];
    for &e in &test_experts {
        scales.load_expert_from_safetensors(&st, "model.language_model.", 3, e, e)?;
    }

    // Stream those 8 real experts from NVMe (.m3tis) -> Pinned RAM -> RTX 3090 VRAM
    pool.demand(&stream, 0, e_per, &test_experts)?;
    for &e in &test_experts {
        let vslot = pool.vram_cache.peek(e).ok_or("expert not in VRAM")?;
        scales.sync_slot_async(&pool.copy_stream, e, vslot)?;
    }
    pool.copy_stream.synchronize()?;
    stream.synchronize()?;

    // Build realistic BF16 input row (x ~ N(0, 0.25))
    let max_rows = 16usize;
    let slots = 9usize; // top-8 + 1 skipped shared slot
    let mut x_bf16 = vec![0u16; max_rows * dims];
    let mut x_f32 = vec![0.0f32; max_rows * dims];
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    for i in 0..max_rows * dims {
        let u = (rng.next_f64() * 2.0 - 1.0) as f32 * 0.35;
        let b16 = f32_to_bf16(u);
        x_bf16[i] = b16;
        x_f32[i] = f32::from_bits((b16 as u32) << 16);
    }
    let d_x = ctx.alloc_device(max_rows * dims * 2)?;
    unsafe {
        stream.htod_async(d_x.ptr(), x_bf16.as_ptr() as *const u8, max_rows * dims * 2)?;
    }

    // Logical picks [max_rows, 9] -> remap via our sm_86 FSR remap kernel -> mapped VRAM slots
    let mut log_picks = vec![e_per as i32; max_rows * slots];
    let mut wts_h = vec![0.0f32; max_rows * slots];
    let base_wts = [0.60f32, 0.45, 0.38, 0.31, 0.25, 0.20, 0.17, 0.14];
    for r in 0..max_rows {
        for k in 0..8 {
            log_picks[r * slots + k] = test_experts[(k + r) % 8] as i32;
            wts_h[r * slots + k] = base_wts[k];
        }
        log_picks[r * slots + 8] = e_per as i32; // shared skipped
        wts_h[r * slots + 8] = 0.0;
    }
    let d_log_picks = ctx.alloc_device(max_rows * slots * 4)?;
    let d_mapped = ctx.alloc_device(max_rows * slots * 4)?;
    let d_wts = ctx.alloc_device(max_rows * slots * 4)?;
    let d_out_ahead = ctx.alloc_device(max_rows * dims * 4)?;
    let d_out_plain = ctx.alloc_device(max_rows * dims * 4)?;
    unsafe {
        stream.htod_async(d_log_picks.ptr(), log_picks.as_ptr() as *const u8, max_rows * slots * 4)?;
        stream.htod_async(d_wts.ptr(), wts_h.as_ptr() as *const u8, max_rows * slots * 4)?;
    }
    remap_k.remap_i32(
        &stream,
        d_log_picks.ptr(),
        d_mapped.ptr(),
        pool.dev_map_ptr(),
        (max_rows * slots) as i32,
        e_per as i32,
        e_per as i32,
        vram_slots as i32,
    )?;

    let scratch = Exl3MoeScratch::alloc(&ctx, max_rows, slots, dims, inter, 4)?;
    stream.memset_d32_async(scratch.slot_y.ptr(), 0, max_rows * slots * dims)?;

    let view = Exl3ExpertsView {
        gt_ptrs: d_gt_ptrs.ptr(),
        ut_ptrs: d_ut_ptrs.ptr(),
        dt_ptrs: d_dt_ptrs.ptr(),
        k2_g: pool.vram_k2_ptr(0),
        k2_u: pool.vram_k2_ptr(1),
        k2_d: pool.vram_k2_ptr(2),
        suh_g: scales.vram_ptr(0),
        suh_u: scales.vram_ptr(1),
        svh_g: scales.vram_ptr(2),
        svh_u: scales.vram_ptr(3),
        suh_d: scales.vram_ptr(4),
        svh_d: scales.vram_ptr(5),
        experts: vram_slots,
        dims,
        inter,
        inters: None,
        swiglu_limit: 10.0,
        up_limit: 0.0,
        act_mode: 0,
        codebook: Codebook::Mcg,
    };

    // 1. REAL GLM-5.3 PARITY CHECK (rows = 1, all 8 real 3.0bpw Layer-3 experts combined!)
    moe_k.run_moe(&stream, &view, &scratch, d_x.ptr(), dims, InputDType::Bf16, d_mapped.ptr(), d_wts.ptr(), d_out_ahead.ptr(), 1, slots, true)?;
    moe_k.run_moe(&stream, &view, &scratch, d_x.ptr(), dims, InputDType::Bf16, d_mapped.ptr(), d_wts.ptr(), d_out_plain.ptr(), 1, slots, false)?;
    let mut gpu_ahead = vec![0.0f32; dims];
    let mut gpu_plain = vec![0.0f32; dims];
    unsafe {
        stream.dtoh_async(gpu_ahead.as_mut_ptr() as *mut u8, d_out_ahead.ptr(), dims * 4)?;
        stream.dtoh_async(gpu_plain.as_mut_ptr() as *mut u8, d_out_plain.ptr(), dims * 4)?;
    }
    stream.synchronize()?;

    let mut bit_diffs = 0usize;
    for j in 0..dims {
        if gpu_ahead[j].to_bits() != gpu_plain[j].to_bits() {
            bit_diffs += 1;
        }
    }
    assert_eq!(bit_diffs, 0, "AHEAD vs PLAIN had {bit_diffs} bit differences!");

    // Compute clean-room CPU FP64 reference directly from glm53_3bpw.m3tis + safetensors scales
    let mut pf = File::open(&pack_path)?;
    let mut ref_row = vec![0.0f32; dims];
    for (k_idx, &e) in test_experts.iter().enumerate() {
        let entry = &pool.catalog.entries[e];
        let mut comp_bytes = [Vec::new(), Vec::new(), Vec::new()];
        for p in 0..3 {
            let c = entry.components[p];
            comp_bytes[p].resize(c.len, 0);
            pf.seek(SeekFrom::Start(c.offset))?;
            pf.read_exact(&mut comp_bytes[p])?;
        }
        let y = reference_exl3_expert_mlp(
            &x_f32[0..dims],
            &comp_bytes[0],
            &comp_bytes[1],
            &comp_bytes[2],
            entry.components[0].k2 as usize,
            entry.components[1].k2 as usize,
            entry.components[2].k2 as usize,
            &scales.ram_scale_u16(0, e),
            &scales.ram_scale_u16(1, e),
            &scales.ram_scale_u16(2, e),
            &scales.ram_scale_u16(3, e),
            &scales.ram_scale_u16(4, e),
            &scales.ram_scale_u16(5, e),
            dims,
            inter,
            10.0,
        );
        let w = base_wts[k_idx];
        for j in 0..dims {
            ref_row[j] += w * y[j];
        }
    }

    let mut max_abs = 0.0f32;
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut gpu_sq = 0.0f64;
    for j in 0..dims {
        let g = gpu_ahead[j];
        let rf = ref_row[j];
        let d = (g - rf) as f64;
        max_abs = max_abs.max(d.abs() as f32);
        err_sq += d * d;
        ref_sq += (rf as f64) * (rf as f64);
        gpu_sq += (g as f64) * (g as f64);
        dot += (g as f64) * (rf as f64);
    }
    let rel_l2 = (err_sq / ref_sq.max(1e-30)).sqrt();
    let cos = dot / (gpu_sq.sqrt() * ref_sq.sqrt()).max(1e-30);
    println!(
        "[REAL GLM-5.3 Layer-3 8-Expert Parity] AHEAD==PLAIN: BIT-EXACT (0/{dims} diffs) | vs CPU FP64: max_abs={max_abs:.6} rel_L2={rel_l2:.6} cos_sim={cos:.8}"
    );
    assert!(cos > 0.9995, "Real GLM-5.3 parity failed: cos={cos}");

    // 2. RTX 3090 KERNEL LATENCY BENCHMARK (AHEAD vs PLAIN across decode/verify batch sizes)
    println!("\n=== RTX 3090 sm_86 EXL3 MoE Kernel Latency (dims=4096, inter=2048, 8 experts, 3.0bpw) ===");
    for &rows in &[1usize, 4, 8, 16] {
        // Warmup
        for _ in 0..5 {
            moe_k.run_moe(&stream, &view, &scratch, d_x.ptr(), dims, InputDType::Bf16, d_mapped.ptr(), d_wts.ptr(), d_out_ahead.ptr(), rows, slots, true)?;
        }
        stream.synchronize()?;

        let t_a = Instant::now();
        for _ in 0..iters {
            moe_k.run_moe(&stream, &view, &scratch, d_x.ptr(), dims, InputDType::Bf16, d_mapped.ptr(), d_wts.ptr(), d_out_ahead.ptr(), rows, slots, true)?;
        }
        stream.synchronize()?;
        let us_ahead = t_a.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t_p = Instant::now();
        for _ in 0..iters {
            moe_k.run_moe(&stream, &view, &scratch, d_x.ptr(), dims, InputDType::Bf16, d_mapped.ptr(), d_wts.ptr(), d_out_plain.ptr(), rows, slots, false)?;
        }
        stream.synchronize()?;
        let us_plain = t_p.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // 8 experts * 3 mats * 2 * rows * 4096 * 2048 FLOPs
        let flops = 8.0 * 3.0 * 2.0 * (rows as f64) * (dims as f64) * (inter as f64);
        let tflops_a = flops / (us_ahead * 1e-6) / 1e12;
        let bytes_8exp = 8.0 * 9.0 * 1024.0 * 1024.0; // 72 MiB of 3.0bpw trellises
        let eff_bw_a = bytes_8exp / (us_ahead * 1e-6) / 1e9;
        println!(
            "  rows={rows:2} | AHEAD={us_ahead:7.1} us ({eff_bw_a:6.1} GB/s, {tflops_a:5.2} TFLOP/s) | PLAIN={us_plain:7.1} us | speedup={:.2}x",
            us_plain / us_ahead
        );
    }
    Ok(())
}

fn optional_path(args: &[String], flag: &str) -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    if !has_flag(args, flag) {
        return Ok(None);
    }
    let value = parse_flag_checked(args, flag, String::new())?;
    if value.is_empty() {
        return Err(format!("expected a non-empty path for {flag}").into());
    }
    Ok(Some(PathBuf::from(value)))
}

fn cmd_patch(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use m3tis_format::weight_patch::{FORMAT, WeightPatch, sha256_hex};
    let [command, file] = args else { return Err("usage: m3tis patch info <file>".into()) };
    if command != "info" {
        return Err("usage: m3tis patch info <file>".into());
    }
    let patch = WeightPatch::load(Path::new(file))?;
    println!("format={FORMAT} arch={} sha256={} ops={}", patch.target_arch.as_deref().unwrap_or("any"),
        sha256_hex(&patch.sha256), patch.ops.len());
    if let Some(desc) = patch.description {
        println!("description={desc}");
    }
    for (i, op) in patch.ops.iter().enumerate() {
        let multiplier = if op.name() == "scale" { "factor" } else { "alpha" };
        println!("[{i}] {} {} {multiplier}={} keep_bf16={} {}", op.tensor, op.name(), op.alpha,
            op.keep_bf16, op.details());
    }
    Ok(())
}

/// Milestone 3A/3B end-to-end GLM-5.3-Flash 320B-A18B forward & decode verification on RTX 3090.
fn cmd_forward_check(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let (dsa_selector, dsa_min_keys) = parse_dsa_opts(args)?;
    let moe_rows: usize = parse_flag_checked(args, "--wsp-probe-moe-rows", 0)?;
    if moe_rows > 0 && !has_flag(args, "--wsp-probe") {
        return Err("--wsp-probe-moe-rows requires --wsp-probe".into());
    }
    let (kv_offload_mib, kv_offload_dir) = parse_kv_offload(args)?;
    let resolved = registry::resolve_model_target_no_build(args)?;
    let (ckpt_dir, pack_path) = (resolved.ckpt_dir, resolved.pack_path);
    let tokens_csv: String = parse_flag(args, "--tokens", String::new());
    let prompt_file: String = parse_flag(args, "--prompt-file", String::new());
    let prompt_text: String = if !prompt_file.is_empty() {
        std::fs::read_to_string(&prompt_file)?
    } else {
        parse_flag(args, "--prompt", String::new())
    };
    let mut image_paths: Vec<PathBuf> = Vec::new();
    let mut ai = 0usize;
    while ai < args.len() {
        if args[ai] == "--image" && ai + 1 < args.len() {
            image_paths.push(PathBuf::from(&args[ai + 1]));
            ai += 2;
        } else {
            ai += 1;
        }
    }
    let decoded_images: Vec<DecodedImage> = image_paths
        .iter()
        .map(|p| decode_image_file(p))
        .collect::<Result<Vec<_>, _>>()?;
    let thinking = has_flag(args, "--thinking");
    let tokenizer = if !prompt_text.is_empty() || !decoded_images.is_empty() || has_flag(args, "--decode-text") {
        Some(BpeTokenizer::from_path(&ckpt_dir)?)
    } else {
        None
    };
    let arch = detect_model_arch(&ckpt_dir)?;
    if moe_rows > 0 && arch != ModelArch::Glm5Next {
        return Err(format!("--wsp-probe-moe-rows is unsupported for {}", arch.as_str()).into());
    }
    if kv_offload_mib > 0 && !arch.is_qwen4() {
        return Err("--kv-offload-mib is supported by Qwen4 models".into());
    }
    if !decoded_images.is_empty() && !tokens_csv.is_empty() {
        return Err("--image cannot be combined with raw --tokens; pass --prompt <text>".into());
    }
    if !decoded_images.is_empty() && arch == ModelArch::Glm5Next {
        return Err("GLM-5.3 checkpoint has no vision encoder".into());
    }
    let mut prompt_tokens: Vec<i32> = if !tokens_csv.is_empty() {
        tokens_csv
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<i32>())
            .collect::<Result<_, _>>()?
    } else if !decoded_images.is_empty() {
        // Defer multimodal tokenization until engine reports its exact VisionSpec & token counts.
        Vec::new()
    } else if !prompt_text.is_empty() {
        let tok = tokenizer.as_ref().unwrap();
        if arch == ModelArch::DeepseekV4 {
            let mut cfg = m3tis_models::deepseek_v4::DeepseekV4Config::parse(&std::fs::read(
                ckpt_dir.join("config.json"),
            )?)?;
            let messages = [RichChatMessage {
                role: "user".to_string(),
                content: prompt_text.clone(),
                content_parts: vec![],
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            }];
            let effort: String = parse_flag(args, "--reasoning-effort", String::new());
            let effort = (!effort.is_empty()).then_some(effort.as_str());
            let segs = match cfg.chat_template(&ckpt_dir)? {
                ChatTemplateKind::Intellect4 => {
                    m3tis_format::chat::format_intellect4_messages_segments(&messages, &[], effort)?
                }
                ChatTemplateKind::DeepseekV41 => {
                    m3tis_format::chat::format_deepseek_v41_messages_segments(
                        &messages,
                        &[],
                        thinking,
                        effort,
                    )?
                }
                ChatTemplateKind::DeepseekV4Unsupported => {
                    return Err(
                        "DeepSeek-V4 chat formatting is not supported on non-INTELLECT-4 checkpoints; use --tokens"
                            .into(),
                    );
                }
                _ => unreachable!(),
            };
            server::tokenize_prompt_segments(tok, &segs, &[], 0).0
        } else if arch.default_chat_template() == ChatTemplateKind::ChatMlQwen4 {
            let segs = format_qwen4_messages_segments(
                &[RichChatMessage {
                    role: "user".to_string(),
                    content: prompt_text.clone(),
                    content_parts: vec![],
                    reasoning_content: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                }],
                &[],
                thinking,
                None,
            )?;
            server::tokenize_prompt_segments(tok, &segs, &[], 0).0
        } else if arch.default_chat_template() == ChatTemplateKind::NemotronH {
            let segs = format_nemotron_h_messages_segments(
                &[RichChatMessage {
                    role: "user".to_string(),
                    content: prompt_text.clone(),
                    content_parts: vec![],
                    reasoning_content: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                }],
                &[],
                thinking,
            )?;
            server::tokenize_prompt_segments(tok, &segs, &[], 0).0
        } else {
            let formatted = match arch.default_chat_template() {
                ChatTemplateKind::Glm5 => tok.format_glm53_chat(
                    &[ChatMessage {
                        role: "user".to_string(),
                        content: prompt_text.clone(),
                    }],
                    thinking,
                    None,
                ),
                ChatTemplateKind::ChatMl => format_qwen35_messages(
                    &[RichChatMessage {
                        role: "user".to_string(),
                        content: prompt_text.clone(),
                        content_parts: vec![],
                        reasoning_content: None,
                        tool_calls: vec![],
                        tool_call_id: None,
                    }],
                    &[],
                    thinking,
                ),
                ChatTemplateKind::ChatMlQwen38 => format_qwen38_messages(
                    &[RichChatMessage {
                        role: "user".to_string(),
                        content: prompt_text.clone(),
                        content_parts: vec![],
                        reasoning_content: None,
                        tool_calls: vec![],
                        tool_call_id: None,
                    }],
                    &[],
                    thinking,
                    None,
                ),
                ChatTemplateKind::Inkling2 => format_inkling2_messages(
                    &[RichChatMessage {
                        role: "user".to_string(),
                        content: prompt_text.clone(),
                        content_parts: vec![],
                        reasoning_content: None,
                        tool_calls: vec![],
                        tool_call_id: None,
                    }],
                    &[],
                    thinking,
                    None,
                ),
                ChatTemplateKind::ChatMlQwen4
                | ChatTemplateKind::NemotronH
                | ChatTemplateKind::DeepseekV41
                | ChatTemplateKind::Intellect4
                | ChatTemplateKind::DeepseekV4Unsupported => unreachable!(),
                ChatTemplateKind::Ernie55 => {
                    use m3tis_format::chat::{format_ernie55_messages_segments, PromptSegment};
                    let segs = format_ernie55_messages_segments(
                        &[RichChatMessage {
                            role: "user".to_string(),
                            content: prompt_text.clone(),
                            content_parts: vec![],
                            reasoning_content: None,
                            tool_calls: vec![],
                            tool_call_id: None,
                        }],
                        &[],
                        thinking,
                        None,
                        true,
                    )?;
                    let text: String = segs
                        .iter()
                        .map(|seg| match seg {
                            PromptSegment::Text(t) | PromptSegment::LiteralText(t) => t.as_str(),
                            PromptSegment::ImagePlaceholder { .. } => "",
                        })
                        .collect();
                    // The shared `tok.encode` below would turn markers typed in the prompt into
                    // control tokens, so refuse those prompts.
                    if tok.encode(&text) != server::tokenize_prompt_segments(tok, &segs, &[], 0).0 {
                        return Err("--prompt contains ERNIE-5.5 control markers; pass --tokens instead".into());
                    }
                    text
                }
                ChatTemplateKind::Mistral5 => {
                    use m3tis_format::chat::{format_mistral5_messages_segments, PromptSegment};
                    let effort_opt: String = parse_flag(args, "--reasoning-effort", String::new());
                    let effort_ref = (!effort_opt.trim().is_empty()).then_some(effort_opt.as_str());
                    let segs = format_mistral5_messages_segments(
                        &[RichChatMessage {
                            role: "user".to_string(),
                            content: prompt_text.clone(),
                            content_parts: vec![],
                            reasoning_content: None,
                            tool_calls: vec![],
                            tool_call_id: None,
                        }],
                        &[],
                        thinking,
                        effort_ref,
                    )?;
                    let text: String = segs
                        .iter()
                        .map(|seg| match seg {
                            PromptSegment::Text(t) | PromptSegment::LiteralText(t) => t.as_str(),
                            PromptSegment::ImagePlaceholder { .. } => "",
                        })
                        .collect();
                    let seg_ids = server::tokenize_prompt_segments(tok, &segs, &[], 0).0;
                    if tok.encode(&text) != seg_ids {
                        return Err("--prompt contains Mistral 5 control markers; pass --tokens instead".into());
                    }
                    text
                }
                ChatTemplateKind::MuseGlimmer => {
                    use m3tis_format::chat::{format_muse_glimmer_messages_segments, PromptSegment};
                    let effort_opt: String = parse_flag(args, "--reasoning-effort", String::new());
                    let effort_ref = (!effort_opt.trim().is_empty()).then_some(effort_opt.as_str());
                    let segs = format_muse_glimmer_messages_segments(
                        &[RichChatMessage {
                            role: "user".to_string(),
                            content: prompt_text.clone(),
                            content_parts: vec![],
                            reasoning_content: None,
                            tool_calls: vec![],
                            tool_call_id: None,
                        }],
                        &[],
                        thinking,
                        effort_ref,
                    )?;
                    let text: String = segs
                        .iter()
                        .map(|seg| match seg {
                            PromptSegment::Text(t) | PromptSegment::LiteralText(t) => t.as_str(),
                            PromptSegment::ImagePlaceholder { .. } => "",
                        })
                        .collect();
                    let seg_ids = server::tokenize_prompt_segments(tok, &segs, &[], 0).0;
                    if tok.encode(&text) != seg_ids {
                        return Err("--prompt contains Muse-Glimmer control markers; pass --tokens instead".into());
                    }
                    text
                }
            };
            tok.encode(&formatted)
        }
    } else {
        return Err("missing --tokens <csv>, --prompt <text>, or --prompt-file <path>".into());
    };
    let max_tokens: usize = parse_flag_checked(args, "--max-tokens", 32)?;
    let probe = optional_path(args, "--wsp-probe")?;
    if probe.is_some() && !matches!(arch, ModelArch::Qwen3 | ModelArch::Glm5Next) {
        return Err(format!("--wsp-probe is unsupported for {}", arch.as_str()).into());
    }
    let max_ctx = parse_max_ctx(args, Some(arch), 2048)?;
    let batch_size: usize = parse_flag_checked(args, "--batch", 1)?;
    if batch_size == 0 || batch_size > MAX_SHARED_PREFIX_BATCH {
        return Err(format!("--batch must be in 1..={MAX_SHARED_PREFIX_BATCH} (got {batch_size})").into());
    }
    let temperature: f32 = parse_flag_checked(args, "--temp", 0.0)?;
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(format!("--temp must be a finite number >= 0 (got {temperature})").into());
    }
    let default_min_p = if arch == ModelArch::Mistral5 && temperature > 1e-5 {
        0.005f32
    } else {
        0.0f32
    };
    let min_p: f32 = parse_flag_checked(args, "--min-p", default_min_p)?;
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err(format!("--min-p must be in 0..=1 (got {min_p})").into());
    }
    let suffixes_raw: String = parse_flag_checked(args, "--suffixes", String::new())?;
    if probe.is_some() && batch_size > 1 {
        return Err("--wsp-probe writes one prompt per directory, use --batch 1".into());
    }
    let suffix_token_lists: Vec<Vec<i32>> = if suffixes_raw.is_empty() {
        vec![Vec::new(); batch_size]
    } else {
        let tok = tokenizer
            .as_ref()
            .ok_or("--suffixes requires a tokenizer (pass --prompt or --decode-text)")?;
        let parts: Vec<&str> = suffixes_raw.split('|').collect();
        if parts.len() != batch_size {
            return Err(format!(
                "--suffixes provided {} entries, expected --batch={batch_size}",
                parts.len()
            )
            .into());
        }
        parts.iter().map(|s| tok.encode(s)).collect()
    };
    let prefill_batch: usize = parse_flag(args, "--prefill-batch", if arch.is_qwen4() {
        m3tis_models::qwen4_exp::PREFILL_BATCH
    } else if arch == ModelArch::Ernie55 {
        m3tis_models::ernie55::PREFILL_BATCH
    } else { 2048 });
    let chunk_rows: usize = parse_flag(
        args,
        "--chunk-rows",
        if arch == ModelArch::DeepseekV4 {
            8.min(max_ctx)
        } else if prefill_batch > 0 {
            256.min(max_ctx)
        } else if max_ctx > 2051 {
            256
        } else {
            16
        },
    );
    let save_zipf: String = parse_flag(args, "--save-zipf", String::new());
    let warm_runs: usize = parse_flag(args, "--warm-runs", 1).max(1);
    let default_ram = match arch {
        ModelArch::Qwen4Exp => m3tis_models::qwen4_exp::default_ram_gib(),
        ModelArch::Qwen4Moe | ModelArch::Inkling2 | ModelArch::MuseGlimmer | ModelArch::NemotronH => 0.0,
        ModelArch::Ernie55 | ModelArch::DeepseekV4 => resolved.catalog.map_or(32.0, |entry| entry.default_ram_gib),
        ModelArch::Mistral5 => resolved.catalog.map_or(32.0, |entry| entry.default_ram_gib),
        _ => 10.0,
    };
    let ram_gib: f64 = parse_flag(args, "--ram-gib", default_ram);
    let vram_gib_opt: f64 = parse_flag(args, "--vram-gib", -1.0);
    let default_preset = if matches!(arch, ModelArch::Inkling2 | ModelArch::Ernie55 | ModelArch::DeepseekV4) {
        resolved.catalog.map_or("warp", |entry| entry.default_preset)
    } else {
        ""
    };
    let tuning = parse_decode_tuning(args, default_preset, arch.is_qwen4())?;
    let (fwd_opts, max_drafts, draft_conf) = (tuning.fwd, tuning.max_drafts, tuning.draft_conf);
    let policy_str: String = parse_flag(args, "--policy", "2q".to_string());
    let ram_policy = match policy_str.as_str() {
        "clock" => EvictionPolicy::PlainClock,
        _ => EvictionPolicy::TwoQLfu,
    };
    let drafter = DrafterChoice::from_args(args, m3tis_models::qwen4_exp::mtp_enabled())?;
    let no_drafter = drafter.disabled;
    let solospec_dir = parse_solospec_dir(args, &drafter)?;
    let drafter_dir = if solospec_dir.is_some() {
        None
    } else {
        drafter.dir(Some(arch), &ckpt_dir, || {
            if arch.is_qwen4() || arch.is_inkling2() {
                resolved.catalog
                    .and_then(|c| c.drafter_hf_repo)
                    .and_then(registry::find_local_repo_dir)
            } else {
                None
            }
        })
    };
    let lora_str: String = parse_flag(args, "--lora", String::new());
    let lora_dir = if has_flag(args, "--no-lora") {
        None
    } else if !lora_str.is_empty() {
        Some(registry::resolve_lora_spec(&lora_str, false)?)
    } else {
        registry::lookup_catalog_by_dir(&ckpt_dir)
            .and_then(|c| c.default_lora_hf_repo)
            .and_then(registry::find_local_repo_dir)
    };
    let ark_gdn_str: String = parse_flag_checked(args, "--ark-gdn", String::new())?;
    let ark_gdn_dir = (!ark_gdn_str.trim().is_empty()).then(|| PathBuf::from(ark_gdn_str));
    let ark_gdn_threshold_scale: f32 = parse_flag_checked(args, "--ark-gdn-threshold-scale", 1.0f32)?;
    if !ark_gdn_threshold_scale.is_finite() || ark_gdn_threshold_scale <= 0.0 {
        return Err(format!("invalid --ark-gdn-threshold-scale '{ark_gdn_threshold_scale}'").into());
    }
    let ark_gdn_min_evict_pos: usize =
        parse_flag_checked(args, "--ark-gdn-min-evict-pos", DEFAULT_ARK_GDN_MIN_EVICT_POS)?;
    let (moe_top_k, moe_topk_norm_calibration) = parse_moe_routing_opts(args)?;
    let pfx_dir_str: String = parse_flag(args, "--prefix-cache-dir", String::new());
    let prefix_cache_dir = if pfx_dir_str.is_empty() {
        None
    } else {
        Some(PathBuf::from(pfx_dir_str))
    };
    let prefix_cache_slots: usize = parse_flag(args, "--prefix-cache-slots", 4);
    let prefix_cache_max_gib: f64 = parse_flag(args, "--prefix-cache-max-gib", 8.0);

    let bf16_dense = has_flag(args, "--bf16-dense");
    let dense_exl3 = parse_dense_exl3_mode(args)?;
    let (weight_cache_dir, weight_cache_max_gib) = parse_weight_cache_opts(args)?;
    let kv_int8 = if has_flag(args, "--no-kv-int8") {
        false
    } else if has_flag(args, "--kv-int8") {
        true
    } else {
        max_ctx >= 65536
    };
    let tiered_kv = parse_tiered_kv(args)?;
    if tiered_kv.cold_fmt == ColdKvFormat::CpuDdr5 {
        if !arch.is_qwen4() {
            return Err("--kv-tier ddr5 is supported by Qwen4 models".into());
        }
        if kv_offload_mib > 0 {
            return Err("--kv-tier ddr5 cannot be combined with --kv-offload-mib".into());
        }
        if ark_gdn_dir.is_some() {
            return Err("--kv-tier ddr5 cannot be combined with --ark-gdn".into());
        }
    }
    let load_opts = Glm53LoadOptions {
        dsa_selector,
        dsa_min_keys,
        engram_dir: optional_path(args, "--engram-dir")?,
        weight_patch_path: optional_path(args, "--weight-patch")?,
        pack_dense_q4: !bf16_dense,
        pack_dense_q3: tuning.dense_q3 && !bf16_dense,
        pack_dense_q3_moe: tuning.dense_q3_moe && !bf16_dense,
        pack_head_q4: !has_flag(args, "--bf16-head"),
        dense_exl3,
        weight_cache_dir,
        weight_cache_max_gib,
        pack_drafter_q4: !has_flag(args, "--bf16-drafter"),
        pack_drafter_q3: tuning.drafter_q3 && !has_flag(args, "--bf16-drafter"),
        vram_gib: if vram_gib_opt > 0.0 { Some(vram_gib_opt) } else { None },
        ram_gib,
        max_ctx,
        kv_int8,
        tiered_kv,
        kv_offload_mib,
        kv_offload_dir,
        max_chunk_rows: chunk_rows,
        prefill_batch,
        ram_policy,
        sqpoll: has_flag(args, "--sqpoll"),
        drafter_dir,
        disable_drafter: no_drafter,
        lora_dir,
        solospec_dir,
        ark_gdn_dir,
        ark_gdn_threshold_scale,
        ark_gdn_min_evict_pos,
        moe_top_k,
        moe_topk_norm_calibration,
        prefix_cache_slots,
        prefix_cache_dir: prefix_cache_dir.clone(),
        prefix_cache_max_gib,
        prewarm_vram: tuning.prewarm_vram,
        prewarm_ram: tuning.prewarm_ram,
        ..Glm53LoadOptions::default()
    };
    validate_moe_routing_arch(arch, &load_opts)?;
    validate_lora_arch(arch, &load_opts)?;

    let ctx = CudaContext::new(0)?;
    let (free0, tot0) = ctx.mem_info()?;
    let builtin_mtp = arch.is_qwen4() && !no_drafter && load_opts.drafter_dir.is_none()
        && drafter.qwen4_mtp;
    println!(
        "[m3tis forward-check] GPU={} | start VRAM {:.2}/{:.2} GiB free | dense={} q4_head={} drafter={}{} lora={} adapt={} cpu_hyb={}/{} prewarm={}/{} ram={:.1}G spec={} la={} dyn={:.2}/{} rbias={:.3}/{} nvme_strict={} nvme_mass={:.2} tail_row={}",
        ctx.name,
        free0 as f64 / (1u64 << 30) as f64,
        tot0 as f64 / (1u64 << 30) as f64,
        if arch == ModelArch::DeepseekV4 { "deepseek-v4" } else if arch == ModelArch::Ernie55 { m3tis_models::ernie55::dense_format(&load_opts) } else if arch == ModelArch::Mistral5 { m3tis_models::mistral5::dense_format(&load_opts) } else if arch == ModelArch::MuseGlimmer { "fq4" } else if arch == ModelArch::NemotronH { "exl3/bf16" } else if load_opts.pack_dense_q3 { "q3" } else if load_opts.pack_dense_q3_moe { "q3-moe" } else if load_opts.pack_dense_q4 { "q4" } else { "bf16" },
        load_opts.pack_head_q4,
        if builtin_mtp { "MTP" } else if load_opts.solospec_dir.is_some() { "SoloSpec" } else if matches!(arch, ModelArch::Ernie55 | ModelArch::DeepseekV4) && !no_drafter { "DSpark auto" } else if arch == ModelArch::Mistral5 && !no_drafter { "MTP auto" } else if arch == ModelArch::MuseGlimmer && !no_drafter && load_opts.drafter_dir.is_none() { "DFlash2 auto" } else if load_opts.drafter_dir.is_some() { "external" } else { "off" },
        if load_opts.drafter_dir.is_some() && load_opts.pack_drafter_q3 { "(q3)" } else { "" },
        load_opts.lora_dir.is_some(),
        fwd_opts.adaptive_draft,
        fwd_opts.cpu_hybrid_max,
        fwd_opts.cpu_hybrid_always,
        load_opts.prewarm_vram,
        load_opts.prewarm_ram,
        load_opts.ram_gib,
        fwd_opts.spec_prefetch_p,
        fwd_opts.lookahead_depth,
        fwd_opts.dyn_topk_mass,
        fwd_opts.dyn_topk_min_k,
        fwd_opts.residency_bias,
        fwd_opts.residency_strict_k,
        fwd_opts.nvme_strict_k,
        fwd_opts.nvme_mass,
        fwd_opts.nvme_tail_row
    );

    if arch != ModelArch::Glm5Next
        || probe.is_some()
        || batch_size > 1
        || !suffixes_raw.is_empty()
        || temperature > 1e-5
    {
        let mut engine = open_engine(&ctx, &ckpt_dir, &pack_path, &load_opts)?;
        engine.set_wsp_probe(probe)?;
        engine.set_wsp_probe_moe_rows(moe_rows)?;
        let ls = engine.load_summary().clone();
        let (free1, _) = ctx.mem_info()?;
        let eff_max_drafts = if load_opts.solospec_dir.is_some() {
            if has_flag(args, "--max-drafts") {
                max_drafts
            } else {
                31
            }
        } else if no_drafter {
            0
        } else if has_flag(args, "--max-drafts")
            || matches!(engine.arch(), ModelArch::Glm5Next | ModelArch::DeepseekV4)
        {
            max_drafts
        } else if engine.arch().is_qwen4() && engine.has_drafter() {
            if load_opts.drafter_dir.is_some() { 7 } else { 2 }
        } else if matches!(engine.arch(), ModelArch::Inkling2 | ModelArch::Ernie55) && engine.has_drafter() {
            max_drafts
        } else if engine.arch() == ModelArch::Mistral5 && engine.has_drafter() {
            3
        } else if engine.arch() == ModelArch::MuseGlimmer && engine.has_drafter() {
            31
        } else if engine.arch() == ModelArch::Qwen35Moe && engine.has_drafter() && ls.prewarm_ram_loaded == 0 {
            5
        } else if engine.has_drafter() {
            7
        } else {
            0
        };
        let eff_draft_conf = if has_flag(args, "--draft-conf")
            || fwd_opts.residency_bias > 0.0
            || matches!(engine.arch(), ModelArch::Glm5Next | ModelArch::Inkling2 | ModelArch::Ernie55 | ModelArch::DeepseekV4)
        {
            draft_conf
        } else if engine.arch().is_inkling2() && engine.has_drafter() {
            0.45
        } else if ls.prewarm_ram_loaded > 0 {
            0.85
        } else {
            0.0
        };
        println!(
            "[load {}] {:.2}s (prewarm={}+{} in {:.2}s) | dense={:.1} MiB | drafter={:.1} MiB | state+kv={:.1} MiB | experts={:.1} MiB ({} VRAM [{}+{}], {} RAM [{}+{}]) | VRAM left={:.2} GiB",
            engine.arch().as_str(),
            ls.load_secs,
            ls.prewarm_loaded,
            ls.prewarm_ram_loaded,
            ls.prewarm_secs,
            ls.dense_vram_mib,
            ls.drafter_vram_mib,
            ls.state_vram_mib,
            ls.expert_vram_mib,
            ls.vram_slots,
            ls.vram_hot_slots,
            ls.vram_cold_slots,
            ls.ram_slots,
            ls.ram_hot_slots,
            ls.ram_cold_slots,
            free1 as f64 / (1u64 << 30) as f64
        );
        let mut encoded_images: Vec<EncodedImage> = Vec::new();
        let mut planned_spans: Vec<server::PlannedImageSpan> = Vec::new();
        if !decoded_images.is_empty() {
            let vspec = engine
                .vision_spec()
                .ok_or("this model checkpoint does not have a vision encoder")?;
            let layouts: Vec<VisionImageLayout> = decoded_images
                .iter()
                .map(|im| vspec.plan_image(im))
                .collect::<Result<Vec<_>, _>>()?;
            let mut parts: Vec<ChatContentPart> = (0..decoded_images.len())
                .map(ChatContentPart::Image)
                .collect();
            let user_text = if prompt_text.is_empty() {
                "Describe this image.".to_owned()
            } else {
                prompt_text.clone()
            };
            parts.push(ChatContentPart::Text(user_text.clone()));
            let msgs = vec![RichChatMessage {
                role: "user".to_owned(),
                content: user_text,
                content_parts: parts,
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            }];
            let segs = match engine.chat_template() {
                ChatTemplateKind::ChatMl => format_qwen35_messages_segments(&msgs, &[], thinking)?,
                ChatTemplateKind::ChatMlQwen38 => {
                    format_qwen38_messages_segments(&msgs, &[], thinking, None)?
                }
                ChatTemplateKind::ChatMlQwen4 => {
                    format_qwen4_messages_segments(&msgs, &[], thinking, None)?
                }
                ChatTemplateKind::Inkling2 => {
                    format_inkling2_messages_segments(&msgs, &[], thinking, None)?
                }
                ChatTemplateKind::Mistral5 => {
                    let effort_opt: String = parse_flag(args, "--reasoning-effort", String::new());
                    let effort_ref = (!effort_opt.trim().is_empty()).then_some(effort_opt.as_str());
                    m3tis_format::chat::format_mistral5_messages_segments(
                        &msgs,
                        &[],
                        thinking,
                        effort_ref,
                    )?
                }
                ChatTemplateKind::MuseGlimmer => {
                    let effort_opt: String = parse_flag(args, "--reasoning-effort", String::new());
                    let effort_ref = (!effort_opt.trim().is_empty()).then_some(effort_opt.as_str());
                    m3tis_format::chat::format_muse_glimmer_messages_segments(
                        &msgs,
                        &[],
                        thinking,
                        effort_ref,
                    )?
                }
                ChatTemplateKind::DeepseekV41 => {
                    let effort: String = parse_flag(args, "--reasoning-effort", String::new());
                    m3tis_format::chat::format_deepseek_v41_messages_segments(
                        &msgs, &[], thinking, (!effort.trim().is_empty()).then_some(effort.as_str()),
                    )?
                }
                ChatTemplateKind::Glm5
                | ChatTemplateKind::Ernie55
                | ChatTemplateKind::NemotronH
                | ChatTemplateKind::Intellect4
                | ChatTemplateKind::DeepseekV4Unsupported => {
                    return Err("this model does not support image inputs".into());
                }
            };
            let tok = tokenizer.as_ref().unwrap();
            let (toks, spans) = server::tokenize_prompt_segments_for_vision(
                tok,
                &segs,
                &layouts,
                vspec.image_token_id(),
                Some(&vspec),
            );
            prompt_tokens = toks;
            planned_spans = spans;
            if prompt_tokens.is_empty() || prompt_tokens.len() >= engine.max_ctx() {
                return Err(format!(
                    "prompt {} tokens out of range 1..{}",
                    prompt_tokens.len(),
                    engine.max_ctx()
                )
                .into());
            }

            let t_vis = Instant::now();
            encoded_images = engine.encode_images(&decoded_images)?;
            let (free_post_vis, _) = ctx.mem_info()?;
            let total_vis_toks: usize = encoded_images.iter().map(|e| e.token_count).sum();
            println!(
                "[vision {}] encoded {} image(s) -> {} tokens in {:.1} ms | VRAM left={:.2} GiB (delta {:+.1} MiB)",
                vspec.arch_name(),
                encoded_images.len(),
                total_vis_toks,
                t_vis.elapsed().as_secs_f64() * 1e3,
                free_post_vis as f64 / (1u64 << 30) as f64,
                (free_post_vis as f64 - free1 as f64) / (1024.0 * 1024.0),
            );
        }
        let vision_spans: Vec<VisionEmbedSpan<'_>> = planned_spans
            .iter()
            .map(|sp| {
                let img = &encoded_images[sp.image_idx];
                VisionEmbedSpan {
                    token_start: sp.token_start,
                    token_len: sp.token_len,
                    grid_thw: img.grid_thw,
                    embeds_bf16: &img.embeds_bf16,
                    content_sha256: img.content_sha256,
                }
            })
            .collect();

        for run_idx in 0..warm_runs {
            let tag = if run_idx == 0 { "cold" } else { "warm" };
            let pre_stats = engine.pool_stats();
            let pre_kv = engine.kv_pool_stats();
            let top_p = if temperature > 1e-5 {
                if arch == ModelArch::Mistral5 { 1.0 } else { 0.95 }
            } else {
                1.0
            };
            if batch_size > 1 || !suffixes_raw.is_empty() {
                let (free_pre_b, _) = ctx.mem_info()?;
                let seqs: Vec<BatchSeqSpec<'_>> = (0..batch_size)
                    .map(|i| BatchSeqSpec {
                        suffix_tokens: &suffix_token_lists[i],
                        max_tokens,
                        temperature,
                        top_p,
                        min_p,
                        seed: derive_branch_seed(42, i),
                    })
                    .collect();
                let breq = SharedPrefixBatchRequest {
                    shared_prefix_tokens: &prompt_tokens,
                    shared_vision_spans: &vision_spans,
                    seqs: &seqs,
                    max_drafts: eff_max_drafts,
                    conf_threshold: eff_draft_conf,
                    fwd_opts,
                };
                let bres = engine.generate_batch_shared_prefix(&breq, &mut |_| true)?;
                let (free_post_b, _) = ctx.mem_info()?;
                let post_stats = engine.pool_stats();
                let v_hits = post_stats.vram_hits - pre_stats.vram_hits;
                let v_miss = post_stats.vram_misses - pre_stats.vram_misses;
                let r_hits = post_stats.ram_hits - pre_stats.ram_hits;
                let d_miss = post_stats.disk_misses - pre_stats.disk_misses;
                let tot_gen: usize = bres.seqs.iter().map(|s| s.generated_tokens.len()).sum();
                let tot_dec_steps: usize = bres.seqs.iter().map(|s| s.executed_steps).sum();
                let agg_tps = if bres.decode_secs > 0.0 {
                    tot_dec_steps as f64 / bres.decode_secs
                } else {
                    0.0
                };
                let per_seq_tps = agg_tps / batch_size as f64;
                let pf_tps = if bres.prefill_secs > 0.0 {
                    bres.prefill_tokens as f64 / bres.prefill_secs
                } else {
                    0.0
                };
                let vram_delta_mib = (free_post_b as f64 - free_pre_b as f64) / (1024.0 * 1024.0);
                let disk_note = if bres.prefix_from_disk { " disk=true" } else { "" };
                println!(
                    "[run #{run_idx} {tag} batch={batch_size} native={} waves={}] prefill={} tok ({:.2} tok/s, cached={}{disk_note}) | decode={} steps ({} gen) in {:.2}s ({:.2} agg tok/s, {:.2} tok/s/seq) | VRAM delta={:+.1} MiB | VRAM={}/{} RAM={} NVMe={}",
                    bres.native_batched,
                    bres.wave_count,
                    bres.prefill_tokens,
                    pf_tps,
                    bres.prefix_cached_tokens,
                    tot_dec_steps,
                    tot_gen,
                    bres.decode_secs,
                    agg_tps,
                    per_seq_tps,
                    vram_delta_mib,
                    v_hits,
                    v_hits + v_miss,
                    r_hits,
                    d_miss,
                );
                for (bi, s) in bres.seqs.iter().enumerate() {
                    println!("[tokens #{run_idx}.{bi} finish={}] {:?}", s.finish_reason, s.generated_tokens);
                    if let Some(tok) = &tokenizer {
                        println!("[text #{run_idx}.{bi}] {}", tok.decode(&s.generated_tokens, false));
                    }
                }
            } else {
                let req = GenerateRequest {
                    prompt_tokens: &prompt_tokens,
                    vision_spans: &vision_spans,
                    max_tokens,
                    max_drafts: eff_max_drafts,
                    conf_threshold: eff_draft_conf,
                    temperature,
                    top_p,
                    min_p,
                    seed: 42,
                    fwd_opts,
                };
                let res = engine.generate_stream(&req, &mut |_| true)?;
                let post_stats = engine.pool_stats();
                let dec_steps = res.decode_steps;
                let v_hits = post_stats.vram_hits - pre_stats.vram_hits;
                let v_miss = post_stats.vram_misses - pre_stats.vram_misses;
                let r_hits = post_stats.ram_hits - pre_stats.ram_hits;
                let d_miss = post_stats.disk_misses - pre_stats.disk_misses;
                let spec_note = if res.spec_stats.rounds > 0 {
                    let tok_rd = (res.spec_stats.rounds + res.spec_stats.total_accepted) as f64
                        / res.spec_stats.rounds as f64;
                    let acc_pct = 100.0 * res.spec_stats.total_accepted as f64 / res.spec_stats.total_drafted.max(1) as f64;
                    let spec_name = if matches!(arch, ModelArch::Ernie55 | ModelArch::DeepseekV4) && engine.has_drafter() {
                        "DSpark"
                    } else if arch == ModelArch::DeepseekV4 {
                        "n-gram"
                    } else if builtin_mtp || arch == ModelArch::Mistral5 {
                        "MTP"
                    } else if load_opts.solospec_dir.is_some() {
                        "SoloSpec"
                    } else {
                        "DFlash"
                    };
                    format!(
                        " | {spec_name}={tok_rd:.2} tok/rd ({acc_pct:.1}% acc, {} rds, draft={:.2}ms verify={:.2}ms commit={:.2}ms)",
                        res.spec_stats.rounds,
                        res.spec_stats.draft_secs * 1000.,
                        res.spec_stats.verify_secs * 1000.,
                        res.spec_stats.commit_secs * 1000.,
                    )
                } else {
                    String::new()
                };
                let pf_toks = if res.prefill_secs > 0.0 { res.prompt_tokens } else { 0 };
                let pf_tps = if res.prefill_secs > 0.0 {
                    pf_toks as f64 / res.prefill_secs
                } else {
                    0.0
                };
                let generated = res.generated_tokens.len();
                let (decode_count, decode_note) = if arch == ModelArch::Ernie55 {
                    let skipped = post_stats.nvme_tail_skipped - pre_stats.nvme_tail_skipped;
                    (generated, format!(" ({dec_steps} steps, {skipped} NVMe routes skipped)"))
                } else if matches!(arch, ModelArch::Mistral5 | ModelArch::MuseGlimmer | ModelArch::DeepseekV4) {
                    (generated, format!(" ({dec_steps} steps)"))
                } else {
                    (dec_steps, String::new())
                };
                let dec_tps = if res.decode_secs > 0.0 {
                    decode_count as f64 / res.decode_secs
                } else {
                    0.0
                };
                let disk_note = if res.prefix_from_disk { " disk=true" } else { "" };
                println!(
                    "[run #{run_idx} {tag}] prefill={} tok ({:.2} tok/s, cached={}{disk_note}) | decode={} tok{decode_note} in {:.2}s ({:.2} tok/s){spec_note} | finish={} | VRAM={}/{} RAM={} NVMe={}",
                    pf_toks,
                    pf_tps,
                    res.prefix_cached_tokens,
                    decode_count,
                    res.decode_secs,
                    dec_tps,
                    res.finish_reason,
                    v_hits,
                    v_hits + v_miss,
                    r_hits,
                    d_miss,
                );
                println!("[tokens #{run_idx}] {:?}", res.generated_tokens);
                if let Some(tok) = &tokenizer {
                    println!("[text #{run_idx}] {}", tok.decode(&res.generated_tokens, false));
                }
            }
            if let (Some(before), Some(after)) = (pre_kv, engine.kv_pool_stats()) {
                println!(
                    "kv_pool hits={} misses={} nvme_rd={} B ({} ops) warmup={}",
                    after.vram_hits - before.vram_hits,
                    after.vram_misses - before.vram_misses,
                    after.nvme_read_bytes - before.nvme_read_bytes,
                    after.nvme_read_ops - before.nvme_read_ops,
                    after.warmup_blocks_loaded - before.warmup_blocks_loaded,
                );
            }
        }
        if !save_zipf.is_empty() {
            let hits = engine.expert_hits();
            let mut bytes = Vec::with_capacity(hits.len() * 8);
            for &c in hits {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
            std::fs::write(&save_zipf, &bytes)?;
            let active = hits.iter().filter(|&&c| c > 0).count();
            println!(
                "[zipf] saved {} expert routing counts ({active} active) to {save_zipf}",
                hits.len()
            );
        }
        return Ok(());
    }

    let (mut model, mut state) = Glm53Model::load(&ctx, &ckpt_dir, &pack_path, &load_opts)?;
    let ls = &model.load_summary;
    let (free1, _) = ctx.mem_info()?;
    println!(
        "[load] {:.2}s (prewarm={}+{} in {:.2}s) | dense={:.1} MiB | drafter={:.1} MiB | state+kv={:.1} MiB | experts={:.1} MiB ({} VRAM [{}+{}], {} RAM [{}+{}], O_DIRECT={}, fixed_io={}) | VRAM left={:.2} GiB",
        ls.load_secs,
        ls.prewarm_loaded,
        ls.prewarm_ram_loaded,
        ls.prewarm_secs,
        ls.dense_vram_mib,
        ls.drafter_vram_mib,
        ls.state_vram_mib,
        ls.expert_vram_mib,
        ls.vram_slots,
        ls.vram_hot_slots,
        ls.vram_cold_slots,
        ls.ram_slots,
        ls.ram_hot_slots,
        ls.ram_cold_slots,
        ls.direct_io,
        ls.fixed_io,
        free1 as f64 / (1u64 << 30) as f64
    );

    for run_idx in 0..warm_runs {
        if run_idx > 0 {
            model.reset_sequence(&mut state)?;
        }
        let tag = if run_idx == 0 { "cold" } else { "warm" };
        // 1. Prefill (using Persistent Disk Prefix Cache when `--prefix-cache-dir` is enabled!)
        let t_pf = Instant::now();
        let (first_logits, cached_toks, from_disk) = if prefix_cache_dir.is_some() {
            model.prefill_with_prefix_cache(&mut state, &prompt_tokens, fwd_opts)?
        } else {
            (model.forward(&mut state, &prompt_tokens, fwd_opts)?, 0, false)
        };
        let pf_dt = t_pf.elapsed().as_secs_f64();

        let mut top5: Vec<(usize, f32)> = first_logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v))
            .collect();
        top5.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        top5.truncate(5);
        let cache_note = if cached_toks > 0 {
            format!(" [cached={cached_toks} disk={from_disk}]")
        } else {
            String::new()
        };
        println!(
            "[prefill #{run_idx} {tag}] {} tokens in {:.2}s ({:.2} tok/s){cache_note} | first top5: {:?}",
            prompt_tokens.len(),
            pf_dt,
            prompt_tokens.len() as f64 / pf_dt.max(1e-6),
            top5
        );

        if max_tokens == 0 {
            continue;
        }
        // 2. Greedy decode (DFlash2 speculative, OR Zero-NVMe Resident Self-Spec, OR serial)
        let first_tok = top5[0].0 as i32;
        model.reset_decode_prof();
        let pre_stats = model.pool_stats();
        let t_dec = Instant::now();
        let (generated, spec_stats) = if model.drafter.is_some() {
            model.generate_greedy_dflash2(&mut state, first_tok, max_tokens, max_drafts, draft_conf, fwd_opts)?
        } else if fwd_opts.self_spec_k > 0 {
            model.generate_greedy_self_spec(&mut state, first_tok, max_tokens, fwd_opts.self_spec_k, fwd_opts)?
        } else {
            let mut out_toks = Vec::with_capacity(max_tokens);
            let mut next_tok = first_tok;
            out_toks.push(next_tok);
            while out_toks.len() < max_tokens
                && state.pos + 1 < state.max_ctx
                && !model.cfg.eos_tokens.contains(&next_tok)
            {
                next_tok = model.forward_greedy_id(&mut state, next_tok, fwd_opts)?;
                out_toks.push(next_tok);
            }
            (out_toks, Default::default())
        };
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let dec_steps = generated.len().saturating_sub(1);
        let post_stats = model.pool_stats();

        let v_hits = post_stats.vram_hits - pre_stats.vram_hits;
        let v_miss = post_stats.vram_misses - pre_stats.vram_misses;
        let r_hits = post_stats.ram_hits - pre_stats.ram_hits;
        let c_hits = post_stats.cpu_hits - pre_stats.cpu_hits;
        let d_miss = post_stats.disk_misses - pre_stats.disk_misses;
        let tot_exp = (v_hits + v_miss + c_hits).max(1);
        let s_sub = post_stats.spec_submitted - pre_stats.spec_submitted;
        let s_hit = post_stats.spec_hits - pre_stats.spec_hits;
        let s_early = post_stats.spec_ready_early - pre_stats.spec_ready_early;
        let n_skip = post_stats.nvme_tail_skipped - pre_stats.nvme_tail_skipped;
        let d_gb = (post_stats.disk_bytes - pre_stats.disk_bytes) as f64 / 1e9;

        if spec_stats.rounds > 0 {
            let avg_tok_round = (spec_stats.rounds + spec_stats.total_accepted) as f64
                / spec_stats.rounds as f64;
            let acc_pct = 100.0 * spec_stats.total_accepted as f64 / spec_stats.total_drafted.max(1) as f64;
            let tag_spec = if model.drafter.is_some() { "DFlash2" } else { "SelfSpec" };
            let tree_note = if spec_stats.tree_b_wins > 0 {
                format!(" treeB={}wins/+{}tok", spec_stats.tree_b_wins, spec_stats.tree_b_accepted)
            } else {
                String::new()
            };
            println!(
                "[decode #{run_idx} {tag}] {} tokens ({} steps, {} rounds, {:.2} tok/rd, accept={}/{}={:.1}%{tree_note}) in {:.2}s => {:.2} tok/s ({tag_spec} draft={:.2}s verify={:.2}s commit={:.2}s)",
                generated.len(),
                dec_steps,
                spec_stats.rounds,
                avg_tok_round,
                spec_stats.total_accepted,
                spec_stats.total_drafted,
                acc_pct,
                dec_dt,
                dec_steps as f64 / dec_dt.max(1e-6),
                spec_stats.draft_secs,
                spec_stats.verify_secs,
                spec_stats.commit_secs
            );
        } else {
            println!(
                "[decode #{run_idx} {tag}] {} tokens ({} steps) in {:.2}s => {:.2} tok/s (serial, no drafter)",
                generated.len(),
                dec_steps,
                dec_dt,
                dec_steps as f64 / dec_dt.max(1e-6)
            );
        }
        println!(
            "[3-tier decode stats] vram_hit={:.1}% ({}/{}) | cpu_hit={} | ram_hit={} | disk_miss={} ({:.2} GB) | tail_skip={} | spec={}/{} ({:.1}% hit, {:.1}% early) | vram_am={} ram_am={}",
            100.0 * v_hits as f64 / tot_exp as f64,
            v_hits,
            tot_exp,
            c_hits,
            r_hits,
            d_miss,
            d_gb,
            n_skip,
            s_hit,
            s_sub,
            100.0 * s_hit as f64 / s_sub.max(1) as f64,
            100.0 * s_early as f64 / s_sub.max(1) as f64,
            model.pool.vram_cache.protected_count(),
            model.pool.ram_cache.protected_count()
        );
        if model.decode_prof.calls > 0 {
            let p = model.decode_prof;
            let c = p.calls as f64;
            println!(
                "[decode profile] calls={} avg_rows={:.2} | per-call ms: attn={:.2} dense_ffn={:.2} picks_sync={:.2} demand={:.2} exl3={:.2} spec={:.2} head={:.2} | cold_r0: row0={} tail={} (gated={})",
                p.calls,
                p.total_rows as f64 / c,
                p.attn_secs * 1e3 / c,
                p.dense_ffn_secs * 1e3 / c,
                p.picks_sync_secs * 1e3 / c,
                p.demand_secs * 1e3 / c,
                p.exl3_secs * 1e3 / c,
                p.spec_secs * 1e3 / c,
                p.head_secs * 1e3 / c,
                p.row0_cold_rank0,
                p.tail_cold_rank0,
                p.tail_cold_skipped,
            );
        }
        if let Some(tok) = tokenizer.as_ref() {
            println!("TEXT:\n{}", tok.decode(&generated, true));
        }
        let ids_csv: Vec<String> = generated.iter().map(|t| t.to_string()).collect();
        println!("TOKENS_CSV={}", ids_csv.join(","));
    }
    if !save_zipf.is_empty() {
        let mut bytes = Vec::with_capacity(model.pool.expert_hits.len() * 8);
        for &c in &model.pool.expert_hits {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        std::fs::write(&save_zipf, &bytes)?;
        let active = model.pool.expert_hits.iter().filter(|&&c| c > 0).count();
        println!(
            "[zipf] saved {} expert routing counts ({active} active) to {save_zipf}",
            model.pool.expert_hits.len()
        );
    }
    Ok(())
}

/// Build an expert pack (`experts.m3tis`) from safetensors shards (`m3tis pack`).
fn cmd_pack(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: m3tis pack <checkpoint_dir> [out.m3tis | out_dir/] [--v2] [--force] [--prune-dead] [--prune-dead-exp <1..=254>]";
    let mut force_indexed = false;
    let mut force = false;
    let mut prune_dead = false;
    let mut prune_dead_exp: Option<u8> = None;
    let mut paths: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--v2" => force_indexed = true,
            "--force" => force = true,
            "--prune-dead" => prune_dead = true,
            "--prune-dead-exp" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| format!("missing value for --prune-dead-exp\n{usage}"))?;
                let v: u8 = raw.parse().map_err(|_| {
                    format!("invalid --prune-dead-exp '{raw}': expected integer 1..=254\n{usage}")
                })?;
                if !(1..=254).contains(&v) {
                    return Err(format!(
                        "invalid --prune-dead-exp {v}: expected integer 1..=254 (default {})\n{usage}",
                        exl3_pack::DEFAULT_PRUNE_DEAD_EXP
                    )
                    .into());
                }
                prune_dead_exp = Some(v);
                i += 1;
            }
            a if a.starts_with('-') => {
                return Err(format!("unexpected pack argument: {a}\n{usage}").into());
            }
            p => paths.push(p),
        }
        i += 1;
    }
    let dir = PathBuf::from(*paths.first().ok_or(usage)?);
    if paths.len() > 2 {
        return Err(format!("unexpected pack argument: {}\n{usage}", paths[2]).into());
    }
    let out = exl3_pack::pack_path(&dir, paths.get(1).copied());
    let eff_prune = prune_dead_exp.or_else(|| prune_dead.then_some(exl3_pack::DEFAULT_PRUNE_DEAD_EXP));
    exl3_pack::build_with_options(&dir, &out, force_indexed, force, eff_prune)?;
    Ok(())
}

fn cmd_pack_v2(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let hot_pack = PathBuf::from(args.first().ok_or("missing <hot_3b.m3tis>")?);
    let out_path = PathBuf::from(args.get(1).ok_or("missing <out_v2.m3tis>")?);
    let cold_str: String = parse_flag_checked(args, "--cold-pack", String::new())?;
    let zipf_str: String = parse_flag_checked(args, "--zipf", String::new())?;
    let hot_frac: f64 = parse_flag_checked(args, "--hot-frac", 0.30)?;
    let dense_prefix: usize = parse_flag_checked(args, "--dense-prefix", 0)?;
    let requant_cold_2b = has_flag(args, "--requant-cold-2b");
    let flag_protect = has_flag(args, "--protect-address-layers");
    let flag_no_protect = has_flag(args, "--no-protect-address-layers");
    if flag_protect && flag_no_protect {
        return Err("cannot pass both --protect-address-layers and --no-protect-address-layers".into());
    }
    let protect_address_layers = !flag_no_protect;
    let cb_str: String = parse_flag_checked(args, "--codebook", "auto".to_string())?;
    let codebook = match cb_str.to_ascii_lowercase().as_str() {
        "mcg" => Codebook::Mcg,
        "mul1" => Codebook::Mul1,
        "auto" => {
            // Auto-detect MUL1 vs MCG from sibling checkpoint safetensors index if present
            let mut detected = Codebook::Mcg;
            if let Some(dir) = hot_pack.parent() {
                if let Ok(st) = SafetensorsIndex::open_dir(dir) {
                    if st.tensors.keys().any(|k| k.ends_with(".mul1")) {
                        detected = Codebook::Mul1;
                    }
                }
            }
            detected
        }
        other => return Err(format!("unknown --codebook '{other}' (expected mcg, mul1, or auto)").into()),
    };
    pack_v2::run_pack_v2(&pack_v2::PackV2Opts {
        hot_pack,
        cold_pack: if cold_str.is_empty() { None } else { Some(PathBuf::from(cold_str)) },
        out_path,
        zipf_path: if zipf_str.is_empty() { None } else { Some(PathBuf::from(zipf_str)) },
        hot_frac,
        requant_cold_2b,
        codebook,
        protect_address_layers,
        dense_prefix,
        force: has_flag(args, "--force"),
    })
}

fn parse_optional_revision(args: &[String]) -> Result<Option<&str>, Box<dyn std::error::Error>> {
    let Some(pos) = args.iter().position(|a| a == "--revision") else {
        return Ok(None);
    };
    let val = args
        .get(pos + 1)
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('-'))
        .ok_or("--revision requires a non-empty branch, tag, or commit name")?;
    Ok(Some(val))
}

fn cmd_rm(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut target = None;
    for arg in args {
        match arg.as_str() {
            "--companions" | "--yes" => {}
            model if !model.starts_with('-') && target.is_none() => target = Some(model),
            _ => return Err(format!("unexpected rm argument: {arg}").into()),
        }
    }
    let model = target.ok_or("usage: m3tis rm <model> [--companions] [--yes]")?;
    registry::remove_model(
        model,
        has_flag(args, "--companions"),
        has_flag(args, "--yes"),
    )
}

fn cmd_pull(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let revision = parse_optional_revision(args)?;
    let mut target = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--revision" => {
                iter.next();
            }
            "--plain" | "--no-drafter" | "--no-lora" | "--force" => {}
            model if !model.starts_with('-') && target.is_none() => target = Some(model),
            _ => return Err(format!("unexpected pull argument: {arg}").into()),
        }
    }
    let target = target.ok_or("usage: m3tis pull <model|owner/repo[@rev]> [--revision <rev>] [--no-drafter] [--no-lora] [--force] [--plain]")?;
    let include_drafter = !has_flag(args, "--no-drafter");
    let include_lora = !has_flag(args, "--no-lora");
    let force = has_flag(args, "--force");
    let res = registry::pull_target(
        target,
        revision,
        include_drafter,
        include_lora,
        force,
        has_flag(args, "--plain"),
        registry::PackPlan::Warn,
    )?;
    // The download itself succeeded: a pack that cannot be built here (low disk, a busy
    // directory) is a warning with the way forward, not a failed pull.
    match exl3_pack::ensure_pack_with_drafter(&res.model_dir, include_drafter) {
        Ok(_) => println!("[m3tis pull] ready: {}", res.model_dir.display()),
        Err(e) => {
            eprintln!("[m3tis pull] warning: the expert pack is not ready: {e}");
            println!("[m3tis pull] downloaded: {}", res.model_dir.display());
        }
    }
    if let Some(dr) = res.drafter_dir {
        println!("[m3tis pull] drafter: {}", dr.display());
    }
    if let Some(lr) = res.lora_dir {
        println!("[m3tis pull] LoRA: {}", lr.display());
    }
    if let Some(cat) = res.catalog {
        println!("[m3tis pull] next: m3tis serve {}", cat.id);
    } else if res.model_dir.join("adapter_config.json").is_file() {
        println!("[m3tis pull] use with: --lora {}", res.model_dir.display());
    } else {
        println!("[m3tis pull] next: m3tis serve {}", res.model_dir.display());
    }
    Ok(())
}

fn build_pi_setup_opts(
    flag_args: &[String],
) -> Result<(pi::PiSetupOpts, String, Option<usize>, Option<usize>, bool), Box<dyn std::error::Error>>
{
    let explicit_url = has_flag(flag_args, "--url");
    let explicit_ctx = has_flag(flag_args, "--context");
    let explicit_max_tokens = has_flag(flag_args, "--max-tokens");
    let base_url: String =
        parse_flag_checked(flag_args, "--url", pi::DEFAULT_BASE_URL.to_string())?;
    let model_id: String =
        parse_flag_checked(flag_args, "--model", registry::CATALOG[0].id.to_string())?;
    let context_window: usize = parse_flag_checked(flag_args, "--context", 131_072)?;
    let max_tokens: usize = parse_flag_checked(flag_args, "--max-tokens", 16_384)?;
    if explicit_ctx && context_window == 0 {
        return Err("--context must be >= 1".into());
    }
    if explicit_max_tokens && max_tokens == 0 {
        return Err("--max-tokens must be >= 1".into());
    }
    let models_json_str: String = parse_flag_checked(flag_args, "--models-json", String::new())?;
    let models_json_path = if models_json_str.is_empty() {
        pi::default_pi_models_json_path()
    } else {
        PathBuf::from(models_json_str)
    };
    let active_model_id = registry::lookup_catalog(&model_id)
        .map_or_else(|| model_id.clone(), |entry| entry.id.to_string());

    let opts = pi::PiSetupOpts {
        models_json_path,
        base_url,
        extra_model_id: Some(active_model_id.clone()),
        context_window,
        max_tokens,
    };
    Ok((
        opts,
        active_model_id,
        explicit_ctx.then_some(context_window),
        explicit_max_tokens.then_some(max_tokens),
        explicit_url,
    ))
}

fn cmd_pi(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let sub = args.first().map(String::as_str).unwrap_or("status");
    let rest = if args.is_empty() { &[][..] } else { &args[1..] };

    let (flag_args, extra_pi_args) = match rest.iter().position(|a| a == "--") {
        Some(idx) => (&rest[..idx], &rest[idx + 1..]),
        None => (rest, &[][..]),
    };

    let (opts, model_id, explicit_ctx, explicit_max_tokens, explicit_url) =
        build_pi_setup_opts(flag_args)?;
    let base_url = opts.base_url.clone();

    match sub {
        "setup" => pi::run_pi_setup(&opts),
        "status" => {
            pi::run_pi_status(&opts.models_json_path, &base_url);
            Ok(())
        }
        "launch" | "run" => pi::run_pi_launch(
            &opts,
            &model_id,
            explicit_ctx,
            explicit_max_tokens,
            explicit_url,
            extra_pi_args,
        ),
        other => Err(format!(
            "unknown 'm3tis pi' subcommand '{other}' (expected setup|launch|status)"
        )
        .into()),
    }
}

fn reject_probe_flags(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    for flag in ["--wsp-probe", "--wsp-probe-moe-rows"] {
        if has_flag(args, flag) {
            return Err(format!("{flag} is available on forward-check only").into());
        }
    }
    Ok(())
}

/// OpenAI-compatible HTTP/1.1 + SSE server (`m3tis serve` / `m3tis run`).
fn cmd_serve(args: &[String], auto_pull_default: bool) -> Result<(), Box<dyn std::error::Error>> {
    let (dsa_selector, dsa_min_keys) = parse_dsa_opts(args)?;
    reject_probe_flags(args)?;
    let (kv_offload_mib, kv_offload_dir) = parse_kv_offload(args)?;
    let auto_pull = auto_pull_default || has_flag(args, "--auto-pull");
    let drafter = DrafterChoice::from_args(args, m3tis_models::qwen4_exp::mtp_enabled())?;
    let no_drafter = drafter.disabled;
    let solospec_dir = parse_solospec_dir(args, &drafter)?;
    let no_lora = has_flag(args, "--no-lora");
    let lora_str: String = parse_flag(args, "--lora", String::new());
    let resolved = registry::resolve_model_target(
        args,
        auto_pull,
        |entry| solospec_dir.is_none() && drafter.allow_catalog(entry),
        !no_drafter && solospec_dir.is_none(),
        !no_lora && lora_str.is_empty(),
    )?;
    let ckpt_dir = resolved.ckpt_dir;
    let pack_path = resolved.pack_path;
    let cat = resolved.catalog;
    // Pick architecture-specific defaults here and let engine load report unreadable configs.
    let detected_arch = detect_model_arch(&ckpt_dir).ok();
    let is_qwen4 = detected_arch.is_some_and(ModelArch::is_qwen4);
    if kv_offload_mib > 0 && detected_arch.is_some() && !is_qwen4 {
        return Err("--kv-offload-mib is supported by Qwen4 models".into());
    }

    let host: String = parse_flag(args, "--host", "127.0.0.1".to_string());
    let port: u16 = parse_flag(args, "--port", 8080);
    let model_name: String = parse_flag(args, "--model-name", resolved.default_model_name);
    let ram_gib: f64 = parse_flag(
        args,
        "--ram-gib",
        match detected_arch {
            Some(ModelArch::Qwen4Exp) => m3tis_models::qwen4_exp::default_ram_gib(),
            Some(ModelArch::Qwen4Moe | ModelArch::Inkling2) => 0.0,
            _ => cat.map_or(18.0, |c| c.default_ram_gib),
        },
    );
    let vram_gib_opt: f64 = parse_flag(args, "--vram-gib", -1.0);
    let max_ctx = parse_max_ctx(args, detected_arch, cat.map_or(2048, |c| c.default_max_ctx))?;
    let prefill_batch: usize = parse_flag(
        args,
        "--prefill-batch",
        if is_qwen4 { m3tis_models::qwen4_exp::PREFILL_BATCH }
        else if detected_arch == Some(ModelArch::Ernie55) { m3tis_models::ernie55::PREFILL_BATCH }
        else { cat.map_or(2048, |c| c.default_prefill_batch) },
    );
    let chunk_rows: usize = parse_flag(
        args,
        "--chunk-rows",
        if detected_arch == Some(ModelArch::DeepseekV4) {
            8.min(max_ctx)
        } else if prefill_batch > 0 {
            256.min(max_ctx)
        } else if max_ctx > 2051 {
            256
        } else {
            16
        },
    );
    let prefix_cache_slots: usize = parse_flag(args, "--prefix-cache-slots", 4);
    let pfx_dir_str: String = parse_flag(args, "--prefix-cache-dir", String::new());
    let prefix_cache_dir = if has_flag(args, "--no-prefix-cache-dir") {
        None
    } else if !pfx_dir_str.is_empty() {
        Some(PathBuf::from(pfx_dir_str))
    } else {
        Some(registry::default_prefix_cache_dir())
    };
    let prefix_cache_max_gib: f64 = parse_flag(args, "--prefix-cache-max-gib", 8.0);
    let default_preset = cat.map_or(
        if matches!(
            detected_arch,
            Some(ModelArch::Inkling2 | ModelArch::Ernie55 | ModelArch::DeepseekV4)
        ) {
            "warp"
        } else {
            ""
        },
        |c| c.default_preset,
    );
    let tuning = parse_decode_tuning(args, default_preset, is_qwen4)?;
    let (fwd_opts, max_drafts, draft_conf) = (tuning.fwd, tuning.max_drafts, tuning.draft_conf);
    let default_thinking = if has_flag(args, "--no-thinking") {
        false
    } else if has_flag(args, "--thinking") {
        true
    } else {
        cat.map_or(false, |c| c.default_thinking)
    };
    let thinking_budget = parse_flag_checked(args, "--thinking-budget", 0usize)?;
    let drafter_dir = if solospec_dir.is_some() {
        None
    } else {
        drafter.dir(detected_arch, &ckpt_dir, || resolved.auto_drafter)
    };
    let lora_dir = if no_lora {
        None
    } else if !lora_str.is_empty() {
        Some(registry::resolve_lora_spec(&lora_str, auto_pull)?)
    } else {
        resolved.auto_lora
    };

    let ark_gdn_str: String = parse_flag_checked(args, "--ark-gdn", String::new())?;
    let ark_gdn_dir = (!ark_gdn_str.trim().is_empty()).then(|| PathBuf::from(ark_gdn_str));
    let ark_gdn_threshold_scale: f32 = parse_flag_checked(args, "--ark-gdn-threshold-scale", 1.0f32)?;
    if !ark_gdn_threshold_scale.is_finite() || ark_gdn_threshold_scale <= 0.0 {
        return Err(format!("invalid --ark-gdn-threshold-scale '{ark_gdn_threshold_scale}'").into());
    }
    let ark_gdn_min_evict_pos: usize =
        parse_flag_checked(args, "--ark-gdn-min-evict-pos", DEFAULT_ARK_GDN_MIN_EVICT_POS)?;
    let (moe_top_k, moe_topk_norm_calibration) = parse_moe_routing_opts(args)?;

    let t_tok = Instant::now();
    let tokenizer = BpeTokenizer::from_path(&ckpt_dir)?;
    println!(
        "[m3tis serve] loaded zero-dep BPE tokenizer ({} tokens) in {:.2}s",
        tokenizer.vocab_size(),
        t_tok.elapsed().as_secs_f64()
    );

    let bf16_dense = has_flag(args, "--bf16-dense");
    let dense_exl3 = parse_dense_exl3_mode(args)?;
    let (weight_cache_dir, weight_cache_max_gib) = parse_weight_cache_opts(args)?;
    let kv_int8 = if has_flag(args, "--no-kv-int8") {
        false
    } else if has_flag(args, "--kv-int8") {
        true
    } else {
        cat.map_or(max_ctx >= 65536, |c| c.default_kv_int8 || max_ctx >= 65536)
    };
    let tiered_kv = parse_tiered_kv(args)?;
    if tiered_kv.cold_fmt == ColdKvFormat::CpuDdr5 {
        if detected_arch.is_some() && !is_qwen4 {
            return Err("--kv-tier ddr5 is supported by Qwen4 models".into());
        }
        if kv_offload_mib > 0 {
            return Err("--kv-tier ddr5 cannot be combined with --kv-offload-mib".into());
        }
        if ark_gdn_dir.is_some() {
            return Err("--kv-tier ddr5 cannot be combined with --ark-gdn".into());
        }
    }
    let load_opts = LoadOptions {
        dsa_selector,
        dsa_min_keys,
        engram_dir: optional_path(args, "--engram-dir")?,
        weight_patch_path: optional_path(args, "--weight-patch")?,
        pack_dense_q4: !bf16_dense,
        pack_dense_q3: tuning.dense_q3 && !bf16_dense,
        pack_dense_q3_moe: tuning.dense_q3_moe && !bf16_dense,
        pack_head_q4: !has_flag(args, "--bf16-head"),
        dense_exl3,
        weight_cache_dir,
        weight_cache_max_gib,
        pack_drafter_q4: !has_flag(args, "--bf16-drafter"),
        pack_drafter_q3: tuning.drafter_q3 && !has_flag(args, "--bf16-drafter"),
        vram_gib: if vram_gib_opt > 0.0 { Some(vram_gib_opt) } else { None },
        ram_gib,
        max_ctx,
        kv_int8,
        tiered_kv,
        kv_offload_mib,
        kv_offload_dir,
        max_chunk_rows: chunk_rows,
        prefill_batch,
        prefix_cache_slots,
        prefix_cache_dir,
        prefix_cache_max_gib,
        ram_policy: EvictionPolicy::TwoQLfu,
        sqpoll: has_flag(args, "--sqpoll"),
        drafter_dir,
        disable_drafter: no_drafter,
        lora_dir,
        solospec_dir,
        ark_gdn_dir,
        ark_gdn_threshold_scale,
        ark_gdn_min_evict_pos,
        moe_top_k,
        moe_topk_norm_calibration,
        prewarm_vram: tuning.prewarm_vram,
        prewarm_ram: tuning.prewarm_ram,
        ..LoadOptions::default()
    };
    let ctx = CudaContext::new(0)?;
    let mut engine = open_engine(&ctx, &ckpt_dir, &pack_path, &load_opts)?;
    let ls = engine.load_summary();
    if engine.arch().is_qwen4() {
        println!(
            "[m3tis serve] loaded {} ({}) in {:.2}s (prewarm={}+{} in {:.2}s) | dense={:.1} MiB | drafter={:.1} MiB | experts={:.1} MiB ({} VRAM [{}+{}] / {} RAM [{}+{}] slots, O_DIRECT={}) | {}",
            model_name,
            engine.arch().as_str(),
            ls.load_secs,
            ls.prewarm_loaded,
            ls.prewarm_ram_loaded,
            ls.prewarm_secs,
            ls.dense_vram_mib,
            ls.drafter_vram_mib,
            ls.expert_vram_mib,
            ls.vram_slots,
            ls.vram_hot_slots,
            ls.vram_cold_slots,
            ls.ram_slots,
            ls.ram_hot_slots,
            ls.ram_cold_slots,
            ls.direct_io,
            engine.decode_settings().unwrap_or_default(),
        );
    } else {
        println!(
            "[m3tis serve] loaded {} ({}) in {:.2}s (prewarm={}+{} in {:.2}s) | dense={:.1} MiB ({}) | drafter={:.1} MiB | experts={:.1} MiB ({} VRAM [{}+{}] / {} RAM [{}+{}] slots, O_DIRECT={}) | spec={} dyn={:.2}/{} rbias={:.3}/{} nvme_strict={} nvme_mass={:.2} zero_stall={:.2} self_spec={}/{:.2}",
            model_name,
            engine.arch().as_str(),
            ls.load_secs,
            ls.prewarm_loaded,
            ls.prewarm_ram_loaded,
            ls.prewarm_secs,
            ls.dense_vram_mib,
            if engine.arch() == ModelArch::DeepseekV4 { "deepseek-v4" } else if engine.arch() == ModelArch::Ernie55 { m3tis_models::ernie55::dense_format(&load_opts) } else if engine.arch() == ModelArch::Mistral5 { m3tis_models::mistral5::dense_format(&load_opts) } else if engine.arch() == ModelArch::MuseGlimmer { "fq4" } else if engine.arch() == ModelArch::NemotronH { "exl3/bf16" } else if load_opts.pack_dense_q3 { "q3" } else if load_opts.pack_dense_q4 { "q4" } else { "bf16" },
            ls.drafter_vram_mib,
            ls.expert_vram_mib,
            ls.vram_slots,
            ls.vram_hot_slots,
            ls.vram_cold_slots,
            ls.ram_slots,
            ls.ram_hot_slots,
            ls.ram_cold_slots,
            ls.direct_io,
            fwd_opts.spec_prefetch_p,
            fwd_opts.dyn_topk_mass,
            fwd_opts.dyn_topk_min_k,
            fwd_opts.residency_bias,
            fwd_opts.residency_strict_k,
            fwd_opts.nvme_strict_k,
            fwd_opts.nvme_mass,
            fwd_opts.zero_stall_mass,
            fwd_opts.self_spec_k,
            fwd_opts.self_spec_conf
        );
    }

    let eff_max_drafts = if load_opts.solospec_dir.is_some() {
        if has_flag(args, "--max-drafts") {
            max_drafts
        } else {
            31
        }
    } else if no_drafter {
        0
    } else if has_flag(args, "--max-drafts") {
        max_drafts
    } else if engine.arch().is_qwen4() {
        if engine.has_drafter() {
            if load_opts.drafter_dir.is_some() { 7 } else { 2 }
        } else {
            0
        }
    } else if engine.arch().is_inkling2() {
        match (engine.arch(), engine.has_drafter()) {
            (_, false) => 0,
            (ModelArch::Inkling2, true) => max_drafts,
            (_, true) => 7,
        }
    } else if engine.arch() == ModelArch::Qwen35Dense {
        7
    } else if engine.arch() == ModelArch::Qwen35Moe {
        if ls.prewarm_ram_loaded == 0 { 5 } else { 7 }
    } else if engine.arch() == ModelArch::Ernie55 {
        if engine.has_drafter() { max_drafts } else { 0 }
    } else if engine.arch() == ModelArch::Mistral5 {
        if engine.has_drafter() { 3 } else { 0 }
    } else if engine.arch() == ModelArch::MuseGlimmer {
        if engine.has_drafter() { 31 } else { 0 }
    } else {
        max_drafts
    };
    let eff_draft_conf = if has_flag(args, "--draft-conf")
        || matches!(engine.arch(), ModelArch::Inkling2 | ModelArch::Ernie55 | ModelArch::DeepseekV4)
    {
        draft_conf
    } else if engine.arch().is_inkling2() {
        0.45
    } else if matches!(engine.arch(), ModelArch::Qwen35Dense | ModelArch::MuseGlimmer) {
        0.0
    } else if engine.arch() == ModelArch::Qwen35Moe {
        if fwd_opts.residency_bias > 0.0 {
            draft_conf
        } else if ls.ram_slots > 0 && ls.prewarm_ram_loaded > 0 {
            0.85
        } else {
            0.0
        }
    } else {
        draft_conf
    };
    let srv_cfg = server::ServerConfig {
        host,
        port,
        model_name,
        fwd_opts,
        max_drafts: eff_max_drafts,
        draft_conf: eff_draft_conf,
        default_thinking,
        default_thinking_budget: (thinking_budget > 0).then_some(thinking_budget),
    };
    server::run_server(engine.as_mut(), &tokenizer, &srv_cfg)
}

fn discover_local_ark_gdn_dir(model_id: &str, local_dir: Option<&Path>) -> Option<PathBuf> {
    discover_local_ark_gdn_dir_with_cache(
        model_id,
        local_dir,
        &registry::home_dir().join(".cache/m3tis/ark-gdn"),
    )
}

fn discover_local_ark_gdn_dir_with_cache(
    model_id: &str,
    local_dir: Option<&Path>,
    cache_root: &Path,
) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dir) = local_dir {
        candidates.push(dir.join("ark-gdn"));
        candidates.push(dir.join("ark_gdn"));
    }
    candidates.push(cache_root.join(model_id));
    candidates
        .into_iter()
        .find(|d| m3tis_acp::daemon::is_valid_ark_gdn_dir(d))
}

fn build_acp_catalog() -> Vec<m3tis_acp::CatalogModelInfo> {
    registry::CATALOG
        .iter()
        .map(|entry| {
            let local_dir = registry::find_local_repo_dir_rev(entry.hf_repo, entry.hf_revision);
            let ark_gdn_dir = discover_local_ark_gdn_dir(entry.id, local_dir.as_deref());
            m3tis_acp::CatalogModelInfo {
                id: entry.id.to_owned(),
                display_name: entry.display_name.to_owned(),
                default_preset: entry.default_preset.to_owned(),
                default_max_ctx: entry.default_max_ctx,
                default_thinking: entry.default_thinking,
                supports_vision: entry.supports_vision,
                max_output_tokens: entry.max_output_tokens,
                on_disk: local_dir.is_some(),
                local_dir,
                ark_gdn_dir,
            }
        })
        .collect()
}

fn cmd_acp(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let state_dir = registry::home_dir().join(".cache/m3tis");
    match args.first().map(String::as_str) {
        Some("stop") => {
            let mut port: u16 = 8080;
            let rest = &args[1..];
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "-h" | "--help" | "help" => {
                        eprintln!("Usage: m3tis acp stop [--port <1..=65535>]");
                        return Ok(());
                    }
                    "--port" => {
                        let v = rest.get(i + 1).ok_or("missing value for --port")?;
                        port = v
                            .parse::<u16>()
                            .ok()
                            .filter(|&p| p > 0)
                            .ok_or_else(|| format!("invalid --port '{v}' (expected 1..=65535)"))?;
                        i += 2;
                    }
                    s if s.starts_with("--port=") => {
                        let v = &s["--port=".len()..];
                        port = v
                            .parse::<u16>()
                            .ok()
                            .filter(|&p| p > 0)
                            .ok_or_else(|| format!("invalid --port '{v}' (expected 1..=65535)"))?;
                        i += 1;
                    }
                    other => {
                        return Err(format!(
                            "unknown `m3tis acp stop` option '{other}' (expected --port <port> or --help)"
                        )
                        .into());
                    }
                }
            }
            if m3tis_acp::daemon::stop_managed_daemon(&state_dir, port)? {
                eprintln!("Stopped managed m3tis serve on port {port}.");
            } else {
                eprintln!("No managed m3tis serve found on port {port}.");
            }
            return Ok(());
        }
        Some("status") => {
            let mut url = "http://127.0.0.1:8080".to_owned();
            let rest = &args[1..];
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "-h" | "--help" | "help" => {
                        eprintln!("Usage: m3tis acp status [--url http://127.0.0.1:8080]");
                        return Ok(());
                    }
                    "--url" => {
                        url = rest.get(i + 1).ok_or("missing value for --url")?.clone();
                        i += 2;
                    }
                    s if s.starts_with("--url=") => {
                        url = s["--url=".len()..].to_owned();
                        i += 1;
                    }
                    other => {
                        return Err(format!(
                            "unknown `m3tis acp status` option '{other}' (expected --url <url> or --help)"
                        )
                        .into());
                    }
                }
            }
            let (norm, host, port) = m3tis_acp::daemon::parse_http_base_url(&url)?;
            match m3tis_acp::daemon::probe_health_url(&host, port) {
                Some(h) => {
                    println!(
                        "running\t{norm}\tmodel={}\tarch={}\tmax_ctx={}\tvision={}\tdrafter={}",
                        h.model,
                        h.arch,
                        h.max_ctx,
                        h.vision,
                        h.drafter.as_deref().unwrap_or("none")
                    );
                }
                None => {
                    println!("stopped\t{norm}");
                }
            }
            return Ok(());
        }
        Some("-h" | "--help" | "help") => {
            eprintln!("Usage:");
            eprintln!("  m3tis acp [--url http://127.0.0.1:8080] [--model <id>] [--preset <p>] [--ark-gdn <dir>]");
            eprintln!("            [--dsa-selector native|dosa-plus|auto] [--dsa-min-keys N] [--runtime bash|python|both] [--mode code|ask|yolo] [--no-spawn] [--stop-on-exit] [-- <serve flags...>]");
            eprintln!("  m3tis acp status [--url http://127.0.0.1:8080]");
            eprintln!("  m3tis acp stop [--port 8080]");
            return Ok(());
        }
        _ => {}
    }

    let (acp_args, mut extra_serve_args) = match args.iter().position(|a| a == "--") {
        Some(idx) => (&args[..idx], args[idx + 1..].to_vec()),
        None => (args, Vec::new()),
    };

    let mut server_url = "http://127.0.0.1:8080".to_owned();
    let mut default_model: Option<String> = None;
    let mut default_preset: Option<String> = None;
    let mut ark_gdn_dir: Option<PathBuf> = None;
    let mut default_runtime = m3tis_acp::RuntimeMode::Bash;
    let mut default_mode = m3tis_acp::PermissionMode::Code;
    let mut no_spawn = false;
    let mut stop_on_exit = false;
    let mut llm_timeout_secs: u64 = 600;

    let mut i = 0;
    while i < acp_args.len() {
        let arg = acp_args[i].as_str();
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v)),
            _ => (arg, None),
        };
        let next_val = |idx: &mut usize, name: &str| -> Result<String, Box<dyn std::error::Error>> {
            if let Some(v) = inline_val {
                *idx += 1;
                Ok(v.to_owned())
            } else {
                let v = acp_args
                    .get(*idx + 1)
                    .ok_or_else(|| format!("missing value for {name}"))?;
                *idx += 2;
                Ok(v.clone())
            }
        };
        match flag {
            "-h" | "--help" => {
                eprintln!("Usage:");
                eprintln!("  m3tis acp [--url http://127.0.0.1:8080] [--model <id>] [--preset <p>] [--ark-gdn <dir>]");
                eprintln!("            [--dsa-selector native|dosa-plus|auto] [--dsa-min-keys N] [--runtime bash|python|both] [--mode code|ask|yolo] [--no-spawn] [--stop-on-exit] [-- <serve flags...>]");
                return Ok(());
            }
            "--dsa-selector" | "--dsa-min-keys" => {
                extra_serve_args.push(flag.to_owned());
                extra_serve_args.push(next_val(&mut i, flag)?);
            }
            "--url" => {
                server_url = next_val(&mut i, "--url")?;
            }
            "--model" => {
                let raw = next_val(&mut i, "--model")?;
                let resolved = registry::lookup_catalog(&raw)
                    .map(|e| e.id.to_owned())
                    .unwrap_or(raw);
                default_model = Some(resolved);
            }
            "--preset" => {
                let v = next_val(&mut i, "--preset")?.to_ascii_lowercase();
                if !matches!(v.as_str(), "auto" | "exact" | "balanced" | "turbo" | "ludicrous" | "warp") {
                    return Err(format!("unknown --preset '{v}'").into());
                }
                default_preset = Some(v);
            }
            "--ark-gdn" => {
                ark_gdn_dir = Some(PathBuf::from(next_val(&mut i, "--ark-gdn")?));
            }
            "--runtime" => {
                let v = next_val(&mut i, "--runtime")?;
                default_runtime = m3tis_acp::RuntimeMode::parse(&v)
                    .ok_or_else(|| format!("invalid --runtime '{v}' (expected bash|python|both)"))?;
            }
            "--mode" => {
                let v = next_val(&mut i, "--mode")?;
                default_mode = m3tis_acp::PermissionMode::parse(&v)
                    .ok_or_else(|| format!("invalid --mode '{v}' (expected code|ask|yolo)"))?;
            }
            "--timeout-secs" => {
                let v = next_val(&mut i, "--timeout-secs")?;
                llm_timeout_secs = v.parse()?;
            }
            "--no-spawn" if inline_val.is_none() => {
                no_spawn = true;
                i += 1;
            }
            "--stop-on-exit" if inline_val.is_none() => {
                stop_on_exit = true;
                i += 1;
            }
            other => {
                return Err(format!("unknown `m3tis acp` option '{other}' (put extra serve flags after `--`)").into());
            }
        }
    }

    // Validate URL scheme and forwarded MoE routing flags eagerly before starting the ACP transport.
    let (norm_url, _, _) = m3tis_acp::daemon::parse_http_base_url(&server_url)?;
    parse_dsa_opts(&extra_serve_args)?;
    let _ = parse_moe_routing_opts(&extra_serve_args)?;
    reject_probe_flags(&extra_serve_args)?;
    optional_path(&extra_serve_args, "--weight-patch")?;

    // Real serving-path prerequisite check run before stopping a healthy running daemon (S7).
    // Validates the exact effective serve argument list using cmd_serve's own flag parsers and
    // m3tis-models' CPU preflight_engine_cpu (architecture, config, pack, and adapter rules).
    let preflight_target: m3tis_acp::PreflightTargetFn =
        std::sync::Arc::new(|dir: &Path, serve_args: &[String]| {
            let (kv_offload_mib, kv_offload_dir) = parse_kv_offload(serve_args)
                .map_err(|e| format!("model preflight failed: {e}"))?;
            let _ = parse_flag_checked(serve_args, "--thinking-budget", 0usize)
                .map_err(|e| format!("model preflight failed: {e}"))?;
            let drafter =
                DrafterChoice::from_args(serve_args, m3tis_models::qwen4_exp::mtp_enabled())
                    .map_err(|e| format!("model preflight failed: {e}"))?;
            let no_lora = has_flag(serve_args, "--no-lora");
            let lora_str: String = parse_flag(serve_args, "--lora", String::new());
            let arch = detect_model_arch(dir).map_err(|e| {
                format!(
                    "model preflight failed: unsupported config in {}: {e}",
                    dir.display()
                )
            })?;
            if kv_offload_mib > 0 && !arch.is_qwen4() {
                return Err(
                    "model preflight failed: --kv-offload-mib is supported by Qwen4 models"
                        .to_owned(),
                );
            }
            if !matches!(
                arch,
                ModelArch::Glm5Next
                    | ModelArch::Qwen3
                    | ModelArch::Ernie55
                    | ModelArch::Mistral5
                    | ModelArch::MuseGlimmer
                    | ModelArch::NemotronH
                    | ModelArch::DeepseekV4
                    | ModelArch::Qwen35Dense
                    | ModelArch::Qwen35Moe
                    | ModelArch::Qwen4Exp
                    | ModelArch::Qwen4Moe
                    | ModelArch::Inkling2Loop
                    | ModelArch::Inkling2
            ) {
                return Err(format!(
                    "model preflight failed: detected architecture '{}' from config.json, which is not yet wired into this build of M3TiS",
                    arch.as_str()
                ));
            }
            let resolved = registry::resolve_model_target_no_build(serve_args)
                .map_err(|e| format!("model preflight failed: {e}"))?;
            let default_preset = resolved.catalog.map_or(
                if matches!(
                    arch,
                    ModelArch::Inkling2 | ModelArch::Ernie55 | ModelArch::DeepseekV4
                ) {
                    "warp"
                } else {
                    ""
                },
                |c| c.default_preset,
            );
            let _ = parse_decode_tuning(serve_args, default_preset, arch.is_qwen4())
                .map_err(|e| format!("model preflight failed: {e}"))?;
            let dense_exl3 = parse_dense_exl3_mode(serve_args)
                .map_err(|e| format!("model preflight failed: {e}"))?;
            let (weight_cache_dir, weight_cache_max_gib) = parse_weight_cache_opts(serve_args)
                .map_err(|e| format!("model preflight failed: {e}"))?;
            let tiered_kv = parse_tiered_kv(serve_args)
                .map_err(|e| format!("model preflight failed: {e}"))?;
            let ark_gdn_str: String = parse_flag_checked(serve_args, "--ark-gdn", String::new())
                .map_err(|e| format!("model preflight failed: {e}"))?;
            let ark_gdn_dir =
                (!ark_gdn_str.trim().is_empty()).then(|| PathBuf::from(ark_gdn_str.trim()));
            if tiered_kv.cold_fmt == ColdKvFormat::CpuDdr5 {
                if !arch.is_qwen4() {
                    return Err(
                        "model preflight failed: --kv-tier ddr5 is supported by Qwen4 models"
                            .to_owned(),
                    );
                }
                if kv_offload_mib > 0 {
                    return Err(
                        "model preflight failed: --kv-tier ddr5 cannot be combined with --kv-offload-mib"
                            .to_owned(),
                    );
                }
                if ark_gdn_dir.is_some() {
                    return Err(
                        "model preflight failed: --kv-tier ddr5 cannot be combined with --ark-gdn"
                            .to_owned(),
                    );
                }
            }
            let ark_scale: f32 =
                parse_flag_checked(serve_args, "--ark-gdn-threshold-scale", 1.0f32)
                    .map_err(|e| format!("model preflight failed: {e}"))?;
            if !ark_scale.is_finite() || ark_scale <= 0.0 {
                return Err(format!(
                    "model preflight failed: invalid --ark-gdn-threshold-scale '{ark_scale}'"
                ));
            }
            let ark_min_evict: usize = parse_flag_checked(
                serve_args,
                "--ark-gdn-min-evict-pos",
                DEFAULT_ARK_GDN_MIN_EVICT_POS,
            )
            .map_err(|e| format!("model preflight failed: {e}"))?;
            let (dsa_selector, dsa_min_keys) = parse_dsa_opts(serve_args)
                .map_err(|e| format!("model preflight failed: {e}"))?;
            let (moe_top_k, moe_topk_norm_calibration) = parse_moe_routing_opts(serve_args)
                .map_err(|e| format!("model preflight failed: {e}"))?;
            if let Some(ref explicit_drafter) = drafter.explicit {
                m3tis_format::safetensors::SafetensorsIndex::open_dir(explicit_drafter).map_err(
                    |e| {
                        format!(
                            "model preflight failed: invalid --drafter {}: {e}",
                            explicit_drafter.display()
                        )
                    },
                )?;
            }
            let lora_dir = if !no_lora && !lora_str.is_empty() {
                let lora_dir = registry::resolve_lora_spec(&lora_str, false).map_err(|e| {
                    format!("model preflight failed: invalid --lora '{lora_str}': {e}")
                })?;
                m3tis_format::lora::PeftLoraAdapter::open(&lora_dir).map_err(|e| {
                    format!(
                        "model preflight failed: invalid LoRA adapter {}: {e}",
                        lora_dir.display()
                    )
                })?;
                Some(lora_dir)
            } else {
                None
            };
            let solospec_dir = parse_solospec_dir(serve_args, &drafter)
                .map_err(|e| format!("model preflight failed: {e}"))?;
            let drafter_dir = if solospec_dir.is_some() {
                None
            } else {
                drafter.dir(Some(arch), &resolved.ckpt_dir, || resolved.auto_drafter)
            };
            let load_opts = LoadOptions {
                max_ctx: parse_max_ctx(serve_args, Some(arch), resolved.catalog.map_or(2048, |c| c.default_max_ctx))
                    .map_err(|e| format!("model preflight failed: {e}"))?,
                dsa_selector,
                dsa_min_keys,
                engram_dir: optional_path(serve_args, "--engram-dir")
                    .map_err(|e| format!("model preflight failed: {e}"))?,
                weight_patch_path: optional_path(serve_args, "--weight-patch")
                    .map_err(|e| format!("model preflight failed: {e}"))?,
                dense_exl3,
                weight_cache_dir,
                weight_cache_max_gib,
                tiered_kv,
                kv_offload_mib,
                kv_offload_dir,
                drafter_dir,
                disable_drafter: drafter.disabled,
                lora_dir,
                solospec_dir,
                ark_gdn_dir,
                ark_gdn_threshold_scale: ark_scale,
                ark_gdn_min_evict_pos: ark_min_evict,
                moe_top_k,
                moe_topk_norm_calibration,
                ..LoadOptions::default()
            };
            m3tis_models::engine::preflight_engine_cpu(
                &resolved.ckpt_dir,
                &resolved.pack_path,
                &load_opts,
            )
            .map_err(|e| format!("model preflight failed: {e}"))?;
            BpeTokenizer::from_path(&resolved.ckpt_dir).map_err(|e| {
                format!(
                    "model preflight failed: tokenizer load failed in {}: {e}",
                    resolved.ckpt_dir.display()
                )
            })?;
            Ok(())
        });

    let cfg = m3tis_acp::AcpConfig {
        server_url: norm_url,
        default_model,
        default_preset,
        ark_gdn_dir,
        extra_serve_args,
        m3tis_bin: env::current_exe()?,
        catalog: build_acp_catalog(),
        preflight_target: Some(preflight_target),
        no_spawn,
        stop_on_exit,
        state_dir,
        default_runtime,
        default_mode,
        llm_timeout_secs,
    };
    m3tis_acp::run_acp(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsa_selector_flags() {
        use DsaSelectorMode::*;
        let args = |s: &str| s.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        assert_eq!(parse_dsa_opts(&[]).unwrap(), (Native, 0));
        assert_eq!(LoadOptions::default().dsa_selector, Native);
        assert_eq!(LoadOptions::default().dsa_min_keys, 0);
        for (value, mode) in [("native", Native), ("dosa-plus", DosaPlus), ("auto", Auto)] {
            let a = args(&format!("--dsa-min-keys 32768 --dsa-selector {value}"));
            assert_eq!(parse_dsa_opts(&a).unwrap(), (mode, 32768));
        }
        assert_eq!(parse_dsa_opts(&args("--dsa-selector=auto --dsa-min-keys=512")).unwrap(), (Auto, 512));
        for bad in ["--dsa-selector", "--dsa-selector invalid", "--dsa-selector=",
                    "--dsa-min-keys", "--dsa-min-keys -1", "--dsa-min-keys 0",
                    "--dsa-min-keys 2147483648", "--dsa-min-keys --dsa-selector"] {
            assert!(parse_dsa_opts(&args(bad)).is_err(), "{bad}");
        }
        let bad = args("--dsa-selector invalid");
        assert!(cmd_forward_check(&bad).unwrap_err().to_string().contains("--dsa-selector"));
        assert!(cmd_serve(&bad, false).unwrap_err().to_string().contains("--dsa-selector"));
        assert!(cmd_acp(&bad).unwrap_err().to_string().contains("--dsa-selector"));
        assert!(cmd_acp(&args("-- --dsa-min-keys 0")).unwrap_err().to_string().contains("--dsa-min-keys"));
    }

    #[test]
    fn parses_wsp_paths_and_rejects_missing_values() {
        let s = |args: &[&str]| args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
        let args = s(&["--weight-patch", "edit.safetensors", "--wsp-probe", "out"]);
        assert_eq!(optional_path(&args, "--weight-patch").unwrap(), Some("edit.safetensors".into()));
        assert_eq!(optional_path(&args, "--wsp-probe").unwrap(), Some("out".into()));
        assert_eq!(optional_path(&[], "--weight-patch").unwrap(), None);
        for flag in ["--weight-patch", "--wsp-probe"] {
            for value in ["", "--max-tokens", "--weight-patch", "--wsp-probe", "--wsp-probe-moe-rows"] {
                assert!(optional_path(&s(&[flag, value]), flag).is_err());
            }
            assert!(optional_path(&s(&[flag]), flag).is_err());
        }
        assert!(cmd_patch(&s(&["unknown", "x"])).is_err());
        let rows = s(&["--wsp-probe-moe-rows", "2"]);
        assert!(cmd_forward_check(&rows).unwrap_err().to_string().contains("requires --wsp-probe"));
        for auto_pull in [false, true] {
            assert!(cmd_serve(&rows, auto_pull).unwrap_err().to_string().contains("forward-check only"));
        }
        assert!(cmd_acp(&s(&["--", "--wsp-probe-moe-rows", "0"])).unwrap_err().to_string().contains("forward-check only"));
    }

    #[test]
    fn qwen4_explicit_capacity_must_parse() {
        let parse = |s: &str| parse_max_ctx(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>(),
                                           Some(ModelArch::Qwen4Moe), 65_536);
        assert_eq!(parse("").unwrap(), 65_536);
        assert_eq!(parse("--max-ctx 393216").unwrap(), 393_216);
        for bad in ["--max-ctx", "--max-ctx 384K", "--max-ctx -1", "--max-ctx 18446744073709551616"] {
            assert!(parse(bad).is_err());
        }
    }

    #[test]
    fn parses_qwen4_kv_offload_flags() {
        let parse = |args: &[&str]| parse_kv_offload(
            &args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>(),
        );
        assert!(is_known_cli_flag("--kv-offload-mib"));
        assert!(is_known_cli_flag("--kv-offload-dir"));
        assert_eq!(parse(&[]).unwrap(), (0, None));
        assert_eq!(parse(&["--kv-offload-mib", "32", "--kv-offload-dir", "/tmp/kv"]).unwrap(),
            (32, Some(PathBuf::from("/tmp/kv"))));
        assert_eq!(parse(&["--kv-offload-mib", "256", "--kv-offload-dir", ""]).unwrap(),
            (256, None));
        for value in ["-1", "31", "2.5", "abc", "16777216", "--kv-offload-dir"] {
            assert!(parse(&["--kv-offload-mib", value]).is_err());
        }
        assert!(parse(&["--kv-offload-mib"]).is_err());
        assert!(parse(&["--kv-offload-dir", "--warm-runs"]).is_err());
    }

    #[test]
    fn parses_moe_routing_flags() {
        let parse = |args: &[&str]| {
            parse_moe_routing_opts(&args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>())
        };
        assert!(is_known_cli_flag("--moe-top-k"));
        assert!(is_known_cli_flag("--moe-topk-norm-calibration"));
        assert_eq!(parse(&[]).unwrap(), (None, MoeTopkNormCalibration::None));
        assert_eq!(
            parse(&["--moe-top-k", "4", "--moe-topk-norm-calibration", "token_alpha"]).unwrap(),
            (Some(4), MoeTopkNormCalibration::TokenAlpha)
        );
        assert_eq!(
            parse(&["--moe-top-k", "16", "--moe-topk-norm-calibration", "token-alpha"]).unwrap(),
            (Some(16), MoeTopkNormCalibration::TokenAlpha)
        );
        assert_eq!(
            parse(&["--moe-top-k=4", "--moe-topk-norm-calibration=token_alpha"]).unwrap(),
            (Some(4), MoeTopkNormCalibration::TokenAlpha)
        );
        assert_eq!(
            parse(&["--moe-top-k", "4", "--moe-top-k", "12"]).unwrap(),
            (Some(12), MoeTopkNormCalibration::None)
        );
        for bad in ["0", "17", "-1", "abc", "--moe-topk-norm-calibration"] {
            assert!(parse(&["--moe-top-k", bad]).is_err(), "expected err for --moe-top-k {bad}");
        }
        for bad in ["--moe-top-k=", "--moe-top-k=0", "--moe-top-k=17", "--moe-topk-norm-calibration=", "--moe-topk-norm-calibration=global_alpha"] {
            assert!(parse(&[bad]).is_err(), "expected err for {bad}");
        }
        assert!(parse(&["--moe-top-k"]).is_err());
        assert!(parse(&["--moe-topk-norm-calibration"]).is_err());
        assert!(parse(&["--moe-topk-norm-calibration", "global_alpha"]).is_err());
        assert!(parse(&["--moe-topk-norm-calibration", "--moe-top-k"]).is_err());
        assert!(parse(&["--moe-top-k", "4", "--moe-top-k", "0"]).is_err());
    }

    #[test]
    fn inkling_small_drafter_defaults_to_the_checkpoint_and_honors_no_drafter() {
        let ckpt = tempfile::tempdir().unwrap();
        std::fs::write(ckpt.path().join("mtp.safetensors"), []).unwrap();
        let arch = Some(ModelArch::Inkling2);
        let auto = DrafterChoice::from_args(&[], true).unwrap();
        assert_eq!(auto.dir(arch, ckpt.path(), || None).as_deref(), Some(ckpt.path()));
        let disabled = DrafterChoice::from_args(&["--no-drafter".to_owned()], true).unwrap();
        assert!(disabled.dir(arch, ckpt.path(), || None).is_none());
        let override_args = ["--nvme-budget".to_owned(), "2".to_owned()];
        assert_eq!(parse_decode_tuning(&override_args, "warp", false).unwrap().fwd.nvme_strict_k, 2);
    }

    #[test]
    fn flash_next_drafter_precedence() {
        let ckpt = tempfile::tempdir().unwrap();
        std::fs::write(ckpt.path().join("mtp.safetensors"), []).unwrap();
        let entry = registry::lookup_catalog("flash-next").unwrap();
        let moe = registry::lookup_catalog("qwen4-35b-a3b").unwrap();
        let local = PathBuf::from("Qwen3.8-Flash-Next-DFlash2");
        let cases: &[(&[&str], bool, bool, Option<&Path>)] = &[
            (&["--no-drafter", "--drafter", "manual"], true, false, None),
            (&["--drafter", "manual"], true, false, Some(Path::new("manual"))),
            (&[], true, false, None),
            (&[], false, true, Some(&local)),
        ];
        for &(flags, mtp, allow_catalog, want) in cases {
            let args = flags.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            let choice = DrafterChoice::from_args(&args, mtp).unwrap();
            assert_eq!(choice.disabled, flags.contains(&"--no-drafter"));
            assert_eq!(choice.allow_catalog(entry), allow_catalog);
            let dir = choice.dir(Some(ModelArch::Qwen4Exp), ckpt.path(), || {
                assert!(allow_catalog);
                Some(local.clone())
            });
            assert_eq!(dir.as_deref(), want);
        }
        let mtp = DrafterChoice::from_args(&[], true).unwrap();
        assert!(mtp.allow_catalog(moe));
        assert_eq!(
            mtp.dir(Some(ModelArch::Qwen4Moe), ckpt.path(), || Some(PathBuf::from("moe-drafter"))),
            Some(PathBuf::from("moe-drafter"))
        );
        let auto = DrafterChoice::from_args(&[], false).unwrap();
        assert_eq!(auto.dir(Some(ModelArch::Qwen4Exp), ckpt.path(), || None), None);
        assert_eq!(
            auto.dir(Some(ModelArch::Glm5Next), ckpt.path(), || None).as_deref(),
            Some(ckpt.path())
        );

        for bad in [
            &["--drafter"][..],
            &["--drafter", "--plain"][..],
            &["--drafter", "--port", "8080"][..],
            &["--drafter", "   "][..],
        ] {
            let args = bad.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            let err = DrafterChoice::from_args(&args, false).err().unwrap();
            assert!(err.to_string().contains("missing value"), "unexpected err for {bad:?}: {err}");
        }
        let no_dr_trailing = DrafterChoice::from_args(
            &["--no-drafter".into(), "--drafter".into()],
            false,
        )
        .unwrap();
        assert!(no_dr_trailing.disabled);
        assert!(!no_dr_trailing.allow_catalog(entry));

        let models = registry::catalog_models(|e| mtp.allow_catalog(e), false);
        for id in ["qwen3.8-flash-next", "qwen3.8-flash-next-uncensored"] {
            let flash_model = models.iter().find(|m| m.entry.id == id).unwrap();
            assert_eq!(
                flash_model.parts.len(),
                1,
                "MTP mode must omit {id}'s DFlash2 companion"
            );
        }
        let moe_model = models.iter().find(|m| m.entry.id == "qwen4-35b-a3b").unwrap();
        assert_eq!(moe_model.parts.len(), 2, "MTP mode must still include Qwen4-35B's DFlash2 companion");
    }

    #[test]
    fn parse_flag_checked_rejects_missing_and_tuning_flag_values() {
        let s = |xs: &[&str]| xs.iter().map(|v| (*v).to_owned()).collect::<Vec<_>>();
        for bad_opt in ["--thinking", "--thinking-budget", "--dense-q3", "--no-tree-verify", "--no-adaptive-draft"] {
            let err = parse_flag_checked::<String>(&s(&["--prompt", "hi", "--suffixes", bad_opt]), "--suffixes", String::new())
                .unwrap_err();
            assert!(err.to_string().contains("missing value"), "expected missing value for {bad_opt}, got: {err}");
        }
        assert!(parse_flag_checked::<String>(&s(&["--suffixes"]), "--suffixes", String::new()).is_err());
        assert!(parse_flag_checked::<usize>(&s(&["--batch", "-1"]), "--batch", 1).is_err());
        assert!(parse_flag_checked::<usize>(&s(&["--batch", "bogus"]), "--batch", 1).is_err());
        assert_eq!(parse_flag_checked::<usize>(&s(&["--dense-prefix", "3"]), "--dense-prefix", 0).unwrap(), 3);
        for bad_dp in [
            vec!["--dense-prefix"],
            vec!["--dense-prefix", "--force"],
            vec!["--dense-prefix", "--protect-address-layers"],
            vec!["--dense-prefix", "3x"],
            vec!["--dense-prefix", "-3"],
            vec!["--dense-prefix", ""],
        ] {
            assert!(
                parse_flag_checked::<usize>(&s(&bad_dp), "--dense-prefix", 0).is_err(),
                "expected error for {bad_dp:?}"
            );
        }
        assert_eq!(
            parse_flag_checked::<String>(&s(&["--suffixes", "France?|Japan?"]), "--suffixes", String::new()).unwrap(),
            "France?|Japan?"
        );
        assert!(parse_flag_checked::<String>(&s(&["--solospec"]), "--solospec", String::new()).is_err());
        assert!(parse_flag_checked::<String>(&s(&["--solospec", "--no-lora"]), "--solospec", String::new()).is_err());
        assert_eq!(
            parse_flag_checked::<String>(&s(&["--solospec", "/tmp/ss"]), "--solospec", String::new()).unwrap(),
            "/tmp/ss"
        );
    }

    #[test]
    fn parse_milestone5_dense_exl3_and_weight_cache_flags() {
        let s = |xs: &[&str]| xs.iter().map(|v| (*v).to_owned()).collect::<Vec<_>>();
        assert_eq!(parse_dense_exl3_mode(&s(&[])).unwrap(), DenseExl3Mode::Auto);
        assert_eq!(parse_dense_exl3_mode(&s(&["--dense-exl3"])).unwrap(), DenseExl3Mode::Force);
        assert_eq!(parse_dense_exl3_mode(&s(&["--no-dense-exl3"])).unwrap(), DenseExl3Mode::Off);
        assert!(parse_dense_exl3_mode(&s(&["--dense-exl3", "--no-dense-exl3"])).is_err());

        let (dir_default, cap_default) = parse_weight_cache_opts(&s(&[])).unwrap();
        assert!(dir_default.is_some());
        assert_eq!(cap_default, 32.0);

        let (dir_off, _) = parse_weight_cache_opts(&s(&["--no-weight-cache"])).unwrap();
        assert!(dir_off.is_none());

        let (dir_custom, cap_custom) = parse_weight_cache_opts(&s(&[
            "--weight-cache-dir",
            "/tmp/custom-wgt",
            "--weight-cache-max-gib",
            "12.5",
        ]))
        .unwrap();
        assert_eq!(dir_custom, Some(PathBuf::from("/tmp/custom-wgt")));
        assert_eq!(cap_custom, 12.5);

        assert!(parse_weight_cache_opts(&s(&["--weight-cache-dir", "--no-lora"])).is_err());
        assert!(parse_weight_cache_opts(&s(&["--weight-cache-dir", "/tmp/x", "--no-weight-cache"])).is_err());
        assert!(parse_weight_cache_opts(&s(&["--weight-cache-dir", "", "--no-weight-cache"])).is_err());
        assert!(parse_weight_cache_opts(&s(&["--weight-cache-dir", ""])).is_err());
        assert!(parse_weight_cache_opts(&s(&["--weight-cache-max-gib", "-1.0"])).is_err());
        let (dir_zero, cap_zero) = parse_weight_cache_opts(&s(&["--weight-cache-max-gib", "0"])).unwrap();
        assert!(dir_zero.is_none());
        assert_eq!(cap_zero, 0.0);
    }

    #[test]
    fn pi_setup_opts_always_tags_active_default_or_explicit_model() {
        let s = |xs: &[&str]| xs.iter().map(|v| (*v).to_owned()).collect::<Vec<_>>();
        let (opts, model_id, exp_ctx, exp_max, exp_url) =
            build_pi_setup_opts(&s(&["--context", "512", "--max-tokens", "128"])).unwrap();
        assert_eq!(model_id, registry::CATALOG[0].id);
        assert_eq!(opts.extra_model_id.as_deref(), Some(registry::CATALOG[0].id));
        assert_eq!((exp_ctx, exp_max, exp_url), (Some(512), Some(128), false));
        let json = pi::build_m3tis_provider_json(&opts);
        let def = json
            .get("models")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .find(|m| m.get_str("id") == Some(registry::CATALOG[0].id))
            .unwrap();
        assert_eq!(def.get_i64("contextWindow"), Some(512));
        assert_eq!(def.get_i64("maxTokens"), Some(128));

        let (alias_opts, alias_launch_id, _, _, _) =
            build_pi_setup_opts(&s(&["--model", "inkling2-mini", "--context", "512", "--max-tokens", "128"]))
                .unwrap();
        assert_eq!(alias_launch_id, "inkling-2-mini");
        assert_eq!(alias_opts.extra_model_id.as_deref(), Some("inkling-2-mini"));
        let alias_json = pi::build_m3tis_provider_json(&alias_opts);
        let mini = alias_json
            .get("models")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .find(|m| m.get_str("id") == Some("inkling-2-mini"))
            .unwrap();
        assert_eq!(mini.get_i64("contextWindow"), Some(512));
        assert_eq!(mini.get_i64("maxTokens"), Some(128));

        assert!(build_pi_setup_opts(&s(&["--context", "oops"])).is_err());
        assert!(build_pi_setup_opts(&s(&["--context", "0"])).is_err());
        assert!(build_pi_setup_opts(&s(&["--max-tokens", "oops"])).is_err());
        assert!(build_pi_setup_opts(&s(&["--max-tokens", "0"])).is_err());
    }

    #[test]
    fn discover_local_ark_gdn_dir_prefers_hyphen_and_falls_back() {
        let mk_valid = |d: &Path| {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join("adapter_config.json"), "{}").unwrap();
            std::fs::write(d.join("ark_gdn_adapter.safetensors"), b"").unwrap();
        };

        let tmp = tempfile::tempdir().unwrap();
        let cache_root = tmp.path().join("cache");
        let model_dir = tmp.path().join("model");
        std::fs::create_dir_all(&model_dir).unwrap();

        // Nothing present -> None.
        assert_eq!(
            discover_local_ark_gdn_dir_with_cache("ornith-1.5-122b", Some(&model_dir), &cache_root),
            None
        );

        // Cache fallback works when model dir has no bundled adapter.
        let cached = cache_root.join("ornith-1.5-122b");
        mk_valid(&cached);
        assert_eq!(
            discover_local_ark_gdn_dir_with_cache("ornith-1.5-122b", Some(&model_dir), &cache_root),
            Some(cached.clone())
        );

        // Legacy underscore dir in model bundle overrides cache.
        let under = model_dir.join("ark_gdn");
        mk_valid(&under);
        assert_eq!(
            discover_local_ark_gdn_dir_with_cache("ornith-1.5-122b", Some(&model_dir), &cache_root),
            Some(under.clone())
        );

        // Partial/invalid hyphen dir falls through cleanly to valid underscore dir.
        let hyphen = model_dir.join("ark-gdn");
        std::fs::create_dir_all(&hyphen).unwrap();
        std::fs::write(hyphen.join("adapter_config.json"), "{}").unwrap();
        assert_eq!(
            discover_local_ark_gdn_dir_with_cache("ornith-1.5-122b", Some(&model_dir), &cache_root),
            Some(under)
        );

        // Valid hyphen dir (HF bundle layout) wins over underscore and cache.
        mk_valid(&hyphen);
        assert_eq!(
            discover_local_ark_gdn_dir_with_cache("ornith-1.5-122b", Some(&model_dir), &cache_root),
            Some(hyphen)
        );
    }

    #[test]
    fn parse_solospec_dir_trims_and_rejects_conflicts() {
        let s = |v: &[&str]| v.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();
        let args = s(&["--solospec", "  /tmp/ss  "]);
        let dr = DrafterChoice::from_args(&args, false).unwrap();
        assert_eq!(
            parse_solospec_dir(&args, &dr).unwrap(),
            Some(PathBuf::from("/tmp/ss"))
        );

        let args_nodr = s(&["--solospec", "/tmp/ss", "--no-drafter"]);
        let dr_no = DrafterChoice::from_args(&args_nodr, false).unwrap();
        let err = parse_solospec_dir(&args_nodr, &dr_no).unwrap_err();
        assert!(err.to_string().contains("--no-drafter"), "{err}");

        let args_dr = s(&["--solospec", "/tmp/ss", "--drafter", "/tmp/dr"]);
        let dr_ex = DrafterChoice::from_args(&args_dr, false).unwrap();
        let err = parse_solospec_dir(&args_dr, &dr_ex).unwrap_err();
        assert!(err.to_string().contains("--drafter"), "{err}");

        let args_empty = s(&["--solospec", "   "]);
        let dr_empty = DrafterChoice::from_args(&args_empty, false).unwrap();
        assert!(parse_solospec_dir(&args_empty, &dr_empty).is_err());
    }
}
