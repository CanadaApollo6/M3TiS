//! `m3tis reap` — calibration-based structural MoE expert pruning (Cerebras REAP).
//!
//! Subcommands:
//! - `m3tis reap calibrate <model|dir> [pack.m3tis] (--corpus <file> ... | --episodes <path.jsonl>) --out <reap.bin>`
//! - `m3tis reap prune <in.m3tis> <reap.bin> <out.m3tis> --ratio <0.25> [opts]`
//! - `m3tis reap prune-neurons <in.m3tis> <traces_dir> <out.m3tis> --ratio <0.0..1.0>`
//! - `m3tis reap re-rank <pack.m3tis> <profile.reap> [--dry-run]`
//! - `m3tis reap info <reap.bin> [--ratio <0.25> ...]`

mod episodes;
mod exl3_blocks;
mod export_hf;
mod neurons;

use crate::{parse_dense_exl3_mode, parse_weight_cache_opts, registry};
use m3tis_cache::EvictionPolicy;
use m3tis_cuda::CudaContext;
use m3tis_format::reap::{ReapMetric, ReapPlanOpts, ReapProfile};
use m3tis_format::tokenizer::BpeTokenizer;
use m3tis_format::PackCatalog;
use m3tis_models::engine::{open_engine, LoadOptions, ModelArch};
use std::error::Error;
use std::fs;
use std::io::{BufWriter, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

const CALIBRATE_USAGE: &str = "\
usage: m3tis reap calibrate <model|checkpoint_dir> [pack.m3tis] (--corpus <file> ... | --episodes <path.jsonl>) --out <reap.bin>
       [--traces-dir <dir>] [--engram-dir <PATH>] [--max-tokens 32768] [--chunk <1..32768>] [--ram-gib 12.0] [--vram-gib <f>]
       [--macro-batch-tokens <N>] [--prewarm] [--prewarm-ram] [--dense-exl3 | --no-dense-exl3]
       [--weight-cache-dir <dir> | --no-weight-cache] [--weight-cache-max-gib 32.0] [--force]
       REAP++ traces support Qwen4Exp, GLM-5.3, Inkling-2, Nemotron-H, Mistral 5, ERNIE-5.5 and DeepSeek-V4/V4.1/INTELLECT-4.
       --chunk defaults to 2048 for --corpus and 32768 for --episodes.
       --macro-batch-tokens caps Mistral 5 batches of independent episodes (default auto, 0 disables).
       --traces-dir saves row-aligned tokens, episode IDs, splits, weights and a v2 manifest.";

const PRUNE_USAGE: &str = "\
usage: m3tis reap prune <in.m3tis> <reap.bin> <out.m3tis> --ratio <0.0..1.0>
       [--metric reap|weighted_ean|ean_mean|frequency] [--min-live 8]
       [--no-preserve-super] [--preserve-outliers]
       [--protect-address-layers] [--dense-prefix 0]
       [--skip-layers <a,b..c>] [--global] [--allow-unvisited-layers] [--force]";

const RE_RANK_USAGE: &str = "usage: m3tis reap re-rank <pack.m3tis> <profile.reap> [--dry-run]";

const INFO_USAGE: &str = "\
usage: m3tis reap info <reap.bin> [--ratio <0.0..1.0>]
       [--metric reap|weighted_ean|ean_mean|frequency] [--min-live 8]
       [--no-preserve-super] [--preserve-outliers]
       [--protect-address-layers] [--dense-prefix 0]
       [--skip-layers <a,b..c>] [--global]";

pub fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    match args.first().map(String::as_str) {
        Some("calibrate") => cmd_calibrate(&args[1..]),
        Some("export-hf") => export_hf::run(&args[1..]),
        Some("prune-exl3") => exl3_blocks::run(&args[1..]),
        Some("prune-neurons") => neurons::run(&args[1..]),
        Some("prune") => cmd_prune(&args[1..]),
        Some("re-rank") => cmd_re_rank(&args[1..]),
        Some("info") => cmd_info(&args[1..]),
        Some("--help" | "-h" | "help") | None => {
            eprintln!("REAP (Router-weighted Expert Activation Pruning) commands:");
            eprintln!("  {CALIBRATE_USAGE}");
            eprintln!("  {PRUNE_USAGE}");
            eprintln!("  {}", exl3_blocks::USAGE);
            eprintln!("  {}", neurons::USAGE);
            eprintln!("  {}", export_hf::USAGE);
            eprintln!("  {RE_RANK_USAGE}");
            eprintln!("  {INFO_USAGE}");
            if args.is_empty() {
                return Err("missing reap subcommand (expected calibrate, prune, prune-exl3, prune-neurons, re-rank, export-hf, or info)".into());
            }
            Ok(())
        }
        Some(other) => Err(format!(
            "unknown reap subcommand '{other}' (expected calibrate, prune, prune-exl3, prune-neurons, re-rank, export-hf, or info)"
        )
        .into()),
    }
}

/// A zero disk size marks a tombstone. Unvisited experts follow all positive counts.
fn hit_ranks(
    experts: impl ExactSizeIterator<Item = (u64, usize)>,
) -> Result<Vec<u32>, Box<dyn Error>> {
    use std::cmp::Reverse;
    let mut ranks = vec![u32::MAX; experts.len()];
    let mut live: Vec<_> = experts
        .enumerate()
        .filter(|&(_, (_, bytes))| bytes > 0)
        .map(|(key, (count, bytes))| (Reverse(count), Reverse(bytes), key))
        .collect();
    u32::try_from(live.len())?;
    live.sort_unstable();
    for (rank, (_, _, key)) in live.into_iter().enumerate() {
        ranks[key] = rank as u32;
    }
    Ok(ranks)
}

/// Ranks for a pruned pack. They decide which experts prewarm in VRAM, so they follow routed
/// traffic whatever saliency `metric` chose the live set (as `re-rank` and `prune-neurons` do).
/// A profile without a hit on any live expert has no traffic to rank by and keeps `metric`.
fn traffic_ranks(profile: &ReapProfile, live_mask: &[bool], metric: ReapMetric) -> Vec<u32> {
    let visited = profile.stats.iter().zip(live_mask).any(|(s, &live)| live && s.count > 0);
    profile.zipf_ranks(if visited { ReapMetric::Frequency } else { metric })
}

fn cmd_re_rank(args: &[String]) -> Result<(), Box<dyn Error>> {
    use m3tis_format::{PackVersion, SECTOR_BYTES};
    use std::os::{fd::AsRawFd, unix::fs::FileExt};

    if matches!(args.first().map(String::as_str), Some("--help" | "-h")) {
        eprintln!("{RE_RANK_USAGE}");
        return Ok(());
    }
    let (pack, profile, dry_run) = match args {
        [pack, profile] => (pack, profile, false),
        [pack, profile, flag] if flag == "--dry-run" => (pack, profile, true),
        _ => return Err(RE_RANK_USAGE.into()),
    };
    let file = fs::OpenOptions::new()
        .read(true)
        .write(!dry_run)
        .open(pack)?;
    if !dry_run {
        file.try_lock()?;
    }
    // Validate the same inode we will patch, even if the pack path is replaced.
    let cat = PackCatalog::open(Path::new(&format!("/proc/self/fd/{}", file.as_raw_fd())))?;
    match cat.version {
        PackVersion::V1Uniform => return Err("re-rank requires an indexed V2–V5 pack".into()),
        PackVersion::V2MixedZipf
        | PackVersion::V3HalfBit
        | PackVersion::V4Mxfp4
        | PackVersion::V5Mxfp8 => {}
    }
    let profile = ReapProfile::load(Path::new(profile))?;
    if profile.experts_per_layer != cat.experts_per_layer {
        return Err(format!(
            "experts_per_layer mismatch: profile has {}, pack has {}",
            profile.experts_per_layer, cat.experts_per_layer
        )
        .into());
    }
    if profile.layers != cat.layers {
        eprintln!(
            "warning: profile has {} layers, pack has {} layers (unmatched layers ranked last)",
            profile.layers, cat.layers
        );
    }
    let mut offset = [0; 8];
    file.read_exact_at(&mut offset, 16)?;
    let toc = u64::from_le_bytes(offset);
    // parse_indexed checks TOC length and bounds for all versions, but only
    // enforces disjoint header, TOC and payload ranges for native MX.
    let end = toc + cat.total_experts() as u64 * 64;
    if toc < SECTOR_BYTES as u64
        || cat
            .entries
            .iter()
            .flat_map(|e| &e.components)
            .any(|c| c.offset < end && c.offset + c.aligned_len as u64 > toc)
    {
        return Err("indexed TOC overlaps header or expert payload".into());
    }

    let hits = |key: usize| profile.stats.get(key).map_or(0, |s| s.count);
    let total_hits: u128 = cat
        .entries
        .iter()
        .filter(|e| !e.is_pruned())
        .map(|e| hits(e.key) as u128)
        .sum();
    if total_hits == 0 {
        return Err("re-rank profile has 0 hits across all live experts; refusing to overwrite ranks".into());
    }
    let ranks = hit_ranks(
        cat.entries
            .iter()
            .map(|e| (hits(e.key), e.total_disk_bytes())),
    )?;
    let live = cat.live_experts();
    let top = live.div_ceil(10);
    let mut top_hits = 0u128;
    for (e, &rank) in cat.entries.iter().zip(&ranks) {
        if !e.is_pruned() && (rank as usize) < top {
            top_hits += hits(e.key) as u128;
        }
        if !dry_run && e.zipf_rank != rank {
            file.write_all_at(&rank.to_le_bytes(), toc + e.key as u64 * 64 + 48)?;
        }
    }
    if !dry_run {
        file.sync_data()?;
    }
    let mode = if dry_run {
        "dry-run, unchanged"
    } else {
        "updated in place"
    };
    println!(
        "re-rank ({mode}): {live} live experts ranked, top 10% ({top}) hit share {:.2}%",
        100.0 * top_hits as f64 / total_hits.max(1) as f64
    );
    Ok(())
}

fn next_val<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
    usage: &str,
) -> Result<&'a str, Box<dyn Error>> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}\n{usage}").into())
}

fn parse_layer_spec(spec: &str, max_layers: usize) -> Result<Vec<usize>, Box<dyn Error>> {
    let mut layers = Vec::new();
    for part in spec.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            return Err(format!("empty layer entry in --skip-layers '{spec}'").into());
        }
        if let Some((a, b)) = tok.split_once("..") {
            let start: usize = a
                .trim()
                .parse()
                .map_err(|_| format!("invalid range start '{a}' in --skip-layers '{spec}'"))?;
            let end: usize = b
                .trim()
                .parse()
                .map_err(|_| format!("invalid range end '{b}' in --skip-layers '{spec}'"))?;
            if start >= end {
                return Err(
                    format!("empty or reversed range '{tok}' in --skip-layers '{spec}'").into(),
                );
            }
            if end > max_layers {
                return Err(format!(
                    "layer range '{tok}' exceeds pack layers ({max_layers})"
                )
                .into());
            }
            layers.extend(start..end);
        } else {
            let l: usize = tok
                .parse()
                .map_err(|_| format!("invalid layer index '{tok}' in --skip-layers '{spec}'"))?;
            if l >= max_layers {
                return Err(format!(
                    "layer index {l} out of bounds for pack with {max_layers} layers"
                )
                .into());
            }
            layers.push(l);
        }
    }
    layers.sort_unstable();
    layers.dedup();
    Ok(layers)
}

fn format_layer_ranges(layers: &[usize]) -> String {
    if layers.is_empty() {
        return String::new();
    }
    let mut parts = Vec::new();
    let mut start = layers[0];
    let mut prev = layers[0];
    for &l in &layers[1..] {
        if l == prev + 1 {
            prev = l;
        } else {
            if start == prev {
                parts.push(format!("{start}"));
            } else {
                parts.push(format!("{start}..{}", prev + 1));
            }
            start = l;
            prev = l;
        }
    }
    if start == prev {
        parts.push(format!("{start}"));
    } else {
        parts.push(format!("{start}..{}", prev + 1));
    }
    parts.join(",")
}

fn unvisited_layers(profile: &ReapProfile) -> Vec<usize> {
    let e_per = profile.experts_per_layer;
    (0..profile.layers)
        .filter(|&l| {
            profile.stats[l * e_per..(l + 1) * e_per]
                .iter()
                .all(|s| s.count == 0)
        })
        .collect()
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b)) {
        return ma.dev() == mb.dev() && ma.ino() == mb.ino();
    }
    false
}

struct OwnedTempPath {
    file: fs::File,
    path: PathBuf,
    armed: bool,
}

impl OwnedTempPath {
    /// Exclusively allocate (`O_CREAT | O_EXCL`) a fresh sibling temp path owned by this run.
    fn create_sibling(out: &Path) -> Result<Self, Box<dyn Error>> {
        let name = out
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("reap_out");
        let pid = std::process::id();
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        for attempt in 0u64..4096 {
            let cand = parent.join(format!(".{name}.{pid}.{attempt}.partial"));
            match fs::OpenOptions::new().write(true).create_new(true).open(&cand) {
                Ok(file) => return Ok(Self { file, path: cand, armed: true }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(format!("failed to create temp file {}: {e}", cand.display()).into())
                }
            }
        }
        Err("could not allocate unique temporary file".into())
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn still_owned(&self) -> bool {
        match (self.file.metadata(), fs::symlink_metadata(&self.path)) {
            (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
            _ => false,
        }
    }

    fn persist(mut self, dst: &Path, force: bool) -> Result<(), Box<dyn Error>> {
        if !self.still_owned() {
            return Err("temporary REAP output was replaced during processing".into());
        }
        crate::exl3_pack::publish(&self.path, dst, force).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                format!("output {} already exists (pass --force to overwrite)", dst.display())
            } else {
                format!("failed to publish {}: {e}", dst.display())
            }
        })?;
        self.armed = false;
        Ok(())
    }
}

impl Drop for OwnedTempPath {
    fn drop(&mut self) {
        if self.armed && self.still_owned() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn print_profile_summary(profile: &ReapProfile, metric: ReapMetric) {
    let total = profile.total_experts();
    let total_hits: u64 = profile.stats.iter().map(|s| s.count).sum();
    let zero_hits = profile.stats.iter().filter(|s| s.count == 0).count();
    let (super75, thr75) = profile.super_expert_mask(false);
    let (super100, thr100) = profile.super_expert_mask(true);
    let n_super75 = super75.iter().filter(|&&b| b).count();
    let n_super100 = super100.iter().filter(|&&b| b).count();
    let unvisited = unvisited_layers(profile);

    let mut scores: Vec<f64> = profile
        .stats
        .iter()
        .filter(|s| s.count > 0)
        .map(|s| s.score(metric))
        .collect();
    scores.sort_by(f64::total_cmp);
    let q = |p: f64| -> f64 {
        if scores.is_empty() {
            0.0
        } else {
            let idx = ((scores.len() - 1) as f64 * p).round() as usize;
            scores[idx]
        }
    };

    let topk_note = if profile.top_k > 0 {
        format!(" | top_k={}", profile.top_k)
    } else {
        String::new()
    };
    println!(
        "  Geometry    : {} layers x {} experts ({} total){}",
        profile.layers, profile.experts_per_layer, total, topk_note
    );
    println!(
        "  Calibration : {} tokens | {} expert activations | {} zero-hit experts ({:.2}%)",
        profile.total_tokens,
        total_hits,
        zero_hits,
        100.0 * zero_hits as f64 / total.max(1) as f64
    );
    println!(
        "  Super-exp   : {} in first 75% layers (max_act > {:.4}) | {} across all layers (max_act > {:.4})",
        n_super75, thr75, n_super100, thr100
    );
    println!(
        "  {} score : min={:.4}  p10={:.4}  p25={:.4}  p50={:.4}  p90={:.4}  max={:.4}",
        metric.name(),
        q(0.0),
        q(0.10),
        q(0.25),
        q(0.50),
        q(0.90),
        q(1.0),
    );
    if !unvisited.is_empty() {
        println!(
            "  Unvisited   : {} layer(s) [{}] had 0 activations (pass --skip-layers {} when pruning)",
            unvisited.len(),
            format_layer_ranges(&unvisited),
            format_layer_ranges(&unvisited),
        );
    }
}

#[derive(Debug)]
struct CalibrateArgs {
    traces_dir: Option<PathBuf>,
    engram_dir: Option<PathBuf>,
    model_args: Vec<String>,
    corpus_paths: Vec<PathBuf>,
    episodes: Option<PathBuf>,
    out_path: PathBuf,
    max_tokens: usize,
    chunk_tokens: usize,
    macro_batch_tokens: Option<usize>,
    ram_gib: f64,
    vram_gib: Option<f64>,
    prewarm_vram: bool,
    prewarm_ram: bool,
    force: bool,
}

fn parse_calibrate_args(args: &[String]) -> Result<CalibrateArgs, Box<dyn Error>> {
    let mut traces_dir = None;
    let mut engram_dir = None;
    let mut model_args = Vec::new();
    let mut corpus_paths = Vec::new();
    let mut episodes = None;
    let mut out_path: Option<PathBuf> = None;
    let mut max_tokens: usize = 32_768;
    let mut chunk = None;
    let mut macro_batch_tokens = None;
    let mut ram_gib: f64 = 12.0;
    let mut vram_gib: Option<f64> = None;
    let mut prewarm_vram = false;
    let mut prewarm_ram = false;
    let mut force = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--traces-dir" => {
                let p = next_val(args, &mut i, a, CALIBRATE_USAGE)?;
                if p.trim().is_empty() {
                    return Err("empty path for --traces-dir".into());
                }
                traces_dir = Some(PathBuf::from(p));
            }
            "--episodes" => {
                let path = next_val(args, &mut i, a, CALIBRATE_USAGE)?;
                if path.trim().is_empty() || episodes.replace(PathBuf::from(path)).is_some() {
                    return Err("expected one nonempty --episodes path".into());
                }
            }
            "--corpus" => {
                let p = next_val(args, &mut i, "--corpus", CALIBRATE_USAGE)?;
                if p.trim().is_empty() {
                    return Err("empty path for --corpus".into());
                }
                corpus_paths.push(PathBuf::from(p));
            }
            "--out" => {
                let p = next_val(args, &mut i, "--out", CALIBRATE_USAGE)?;
                if p.trim().is_empty() {
                    return Err("empty path for --out".into());
                }
                out_path = Some(PathBuf::from(p));
            }
            "--max-tokens" => {
                let v = next_val(args, &mut i, "--max-tokens", CALIBRATE_USAGE)?;
                max_tokens = v
                    .parse()
                    .map_err(|_| format!("invalid --max-tokens '{v}'\n{CALIBRATE_USAGE}"))?;
            }
            "--macro-batch-tokens" => {
                let v = next_val(args, &mut i, a, CALIBRATE_USAGE)?;
                macro_batch_tokens = Some(v.parse::<usize>().map_err(|_| {
                    format!("invalid --macro-batch-tokens '{v}'\n{CALIBRATE_USAGE}")
                })?);
            }
            "--chunk" => {
                let v = next_val(args, &mut i, "--chunk", CALIBRATE_USAGE)?;
                chunk = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --chunk '{v}'\n{CALIBRATE_USAGE}"))?,
                );
            }
            "--engram-dir" => {
                engram_dir = Some(PathBuf::from(next_val(
                    args,
                    &mut i,
                    "--engram-dir",
                    CALIBRATE_USAGE,
                )?))
            }
            "--ram-gib" => {
                let v = next_val(args, &mut i, "--ram-gib", CALIBRATE_USAGE)?;
                ram_gib = v
                    .parse()
                    .map_err(|_| format!("invalid --ram-gib '{v}'\n{CALIBRATE_USAGE}"))?;
            }
            "--vram-gib" => {
                let v = next_val(args, &mut i, "--vram-gib", CALIBRATE_USAGE)?;
                let g: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid --vram-gib '{v}'\n{CALIBRATE_USAGE}"))?;
                if !g.is_finite() || g <= 0.0 {
                    return Err(format!("invalid --vram-gib '{v}': must be > 0").into());
                }
                vram_gib = Some(g);
            }
            "--prewarm" => prewarm_vram = true,
            "--prewarm-ram" => {
                prewarm_vram = true;
                prewarm_ram = true;
            }
            "--force" => force = true,
            // Handled via shared CLI helpers:
            "--dense-exl3" | "--no-dense-exl3" | "--no-weight-cache" => {}
            "--weight-cache-dir" | "--weight-cache-max-gib" => {
                let _ = next_val(args, &mut i, a, CALIBRATE_USAGE)?;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag '{other}'\n{CALIBRATE_USAGE}").into());
            }
            pos => {
                if model_args.len() >= 2 {
                    return Err(format!(
                        "unexpected positional argument '{pos}'\n{CALIBRATE_USAGE}"
                    )
                    .into());
                }
                model_args.push(pos.to_string());
            }
        }
        i += 1;
    }

    if model_args.is_empty() {
        return Err(format!("missing <model|checkpoint_dir>\n{CALIBRATE_USAGE}").into());
    }
    if corpus_paths.is_empty() != episodes.is_some() {
        return Err(format!("choose either --corpus or --episodes\n{CALIBRATE_USAGE}").into());
    }
    let out_path =
        out_path.ok_or_else(|| format!("missing required --out <reap.bin>\n{CALIBRATE_USAGE}"))?;
    if max_tokens == 0 {
        return Err("--max-tokens must be > 0".into());
    }
    let chunk_tokens = chunk.unwrap_or(if episodes.is_some() { 32768 } else { 2048 });
    if chunk_tokens == 0 || chunk_tokens > 32768 {
        return Err("--chunk must be in 1..=32768".into());
    }
    if !ram_gib.is_finite() || ram_gib < 0.0 {
        return Err("--ram-gib must be finite and >= 0".into());
    }

    Ok(CalibrateArgs {
        traces_dir,
        engram_dir,
        model_args,
        corpus_paths,
        episodes,
        out_path,
        max_tokens,
        chunk_tokens,
        macro_batch_tokens,
        ram_gib,
        vram_gib,
        prewarm_vram,
        prewarm_ram,
        force,
    })
}

const TRACE_TOKENS: &str = "tokens.u32";

fn prepare_trace_dir(
    dir: &Path,
    pack: &Path,
    corpus: &[PathBuf],
    profile: &Path,
    force: bool,
) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(dir)?;
    let is_trace = |path: &Path| path.file_name().is_some_and(|name| {
        if name == TRACE_TOKENS || episodes::SIDECARS.iter().any(|s| name == *s) {
            return true;
        }
        let bytes = name.as_encoded_bytes();
        bytes.starts_with(b"layer_")
            && bytes.ends_with(b".bin")
            && bytes.len() > b"layer_.bin".len()
            && bytes[b"layer_".len()..bytes.len() - b".bin".len()]
                .iter()
                .all(u8::is_ascii_digit)
    });
    let parent = profile.parent().filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if paths_refer_to_same_file(dir, profile)
        || (is_trace(profile) && paths_refer_to_same_file(parent, dir))
    {
        return Err("REAP profile would overlap the trace output".into());
    }
    let mut stale = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !is_trace(&path) {
            continue;
        }
        if !force {
            return Err(format!("trace {} already exists (pass --force to replace traces)", path.display()).into());
        }
        if !entry.file_type()?.is_file() || paths_refer_to_same_file(&path, pack)
            || paths_refer_to_same_file(&path, profile)
            || corpus.iter().any(|p| paths_refer_to_same_file(&path, p))
        {
            return Err(format!("refusing to remove non-file or aliased trace {}", path.display()).into());
        }
        stale.push(path);
    }
    for path in stale {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn write_trace_tokens(dir: &Path, tokens: &[i32]) -> Result<(), Box<dyn Error>> {
    let path = dir.join(TRACE_TOKENS);
    let tmp = OwnedTempPath::create_sibling(&path)?;
    let mut writer = BufWriter::new(&tmp.file);
    for &token in tokens {
        writer.write_all(&u32::try_from(token)?.to_le_bytes())?;
    }
    writer.flush()?;
    drop(writer);
    // --force already removed stale traces. Never replace a file created since then.
    tmp.persist(&path, false)
}

fn cmd_calibrate(args: &[String]) -> Result<(), Box<dyn Error>> {
    let parsed = parse_calibrate_args(args)?;
    let dense_exl3 = parse_dense_exl3_mode(args)?;
    let (weight_cache_dir, weight_cache_max_gib) = parse_weight_cache_opts(args)?;

    // Create missing parent directories BEFORE alias / existence checks so paths like
    // `new_dir/../input.m3tis` resolve to existing files rather than returning ENOENT.
    if let Some(parent) = parsed.out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let resolved = registry::resolve_model_target_no_build(&parsed.model_args)?;
    let ckpt_dir = resolved.ckpt_dir;
    let pack_path = resolved.pack_path;
    let inputs = parsed
        .corpus_paths
        .iter()
        .chain(&parsed.episodes)
        .cloned()
        .collect::<Vec<_>>();
    validate_calibrate_output_aliases(&parsed.out_path, &pack_path, &inputs)?;
    if parsed.out_path.exists() && !parsed.force {
        return Err(format!(
            "output {} already exists (pass --force to overwrite)",
            parsed.out_path.display()
        )
        .into());
    }

    let arch = m3tis_models::engine::detect_model_arch(&ckpt_dir)?;
    if parsed.traces_dir.is_some()
        && !matches!(
            arch,
            ModelArch::Mistral5
                | ModelArch::Ernie55
                | ModelArch::DeepseekV4
                | ModelArch::Qwen4Exp
                | ModelArch::Glm5Next
                | ModelArch::Inkling2
                | ModelArch::NemotronH
        )
    {
        return Err(format!(
                "--traces-dir supports only Qwen4Exp, GLM-5.3, Inkling-2, Nemotron-H, Mistral 5, ERNIE-5.5 and DeepSeek-V4/V4.1/INTELLECT-4 (found {})",
                arch.as_str()
            )
            .into());
    }
    let tokenizer = BpeTokenizer::from_path(&ckpt_dir)?;
    let mistral5 = (arch == ModelArch::Mistral5)
        .then(|| m3tis_models::mistral5::config::Mistral5Config::from_ckpt_dir(&ckpt_dir))
        .transpose()?;
    let cap = match (arch, &mistral5) {
        (ModelArch::DeepseekV4, _) => parsed.chunk_tokens.min(
            m3tis_models::deepseek_v4::DeepseekV4Config::parse(&fs::read(
                ckpt_dir.join("config.json"),
            )?)?
            .max_positions,
        ),
        (_, Some(cfg)) => parsed.chunk_tokens.min(cfg.max_position_embeddings),
        _ => parsed.chunk_tokens,
    };
    if cap == 0 {
        return Err("zero calibration context".into());
    }
    let mut episodes = episodes::load(&parsed, &tokenizer, cap)?;
    let longest = episodes.iter().map(|e| e.tokens.len()).max().unwrap();
    let prefill_batch = longest.max(256);
    let max_ctx = if arch == ModelArch::DeepseekV4 {
        cap
    } else {
        (prefill_batch + 32).min(32768)
    };
    if let Some(dir) = &parsed.traces_dir {
        prepare_trace_dir(dir, &pack_path, &inputs, &parsed.out_path, parsed.force)?;
    }

    let mut load_opts = LoadOptions {
        engram_dir: parsed.engram_dir,
        dense_exl3,
        weight_cache_dir,
        weight_cache_max_gib,
        vram_gib: parsed.vram_gib,
        ram_gib: parsed.ram_gib,
        max_ctx,
        max_chunk_rows: parsed.chunk_tokens.min(256).max(64),
        prefill_batch,
        ram_policy: EvictionPolicy::TwoQLfu,
        disable_drafter: true,
        drafter_dir: None,
        prefix_cache_slots: 0,
        prefix_cache_dir: None,
        prewarm_vram: parsed.prewarm_vram,
        prewarm_ram: parsed.prewarm_ram,
        ..LoadOptions::default()
    };

    if let Some(cfg) = mistral5
        && episodes.len() > 1
        && parsed.macro_batch_tokens != Some(0)
        && parsed.vram_gib.is_none()
    {
        let total = episodes.iter().map(|ep| ep.tokens.len()).sum::<usize>();
        let target = parsed.macro_batch_tokens.unwrap_or(total).min(total);
        load_opts.vram_headroom_gib = cfg.reap_headroom_gib(target);
    }

    let ctx = CudaContext::new(0)?;
    let mut engine = open_engine(&ctx, &ckpt_dir, &pack_path, &load_opts)?;
    let actual_cap = engine.max_ctx().min(cap);
    if actual_cap == 0 {
        return Err("engine returned zero calibration context".into());
    }
    for episode in &mut episodes {
        episode.limit(actual_cap);
    }
    let chunks: Vec<_> = episodes.iter().map(|e| e.tokens.as_slice()).collect();
    let total_tokens = chunks.iter().map(|c| c.len()).sum::<usize>();
    println!(
        "[m3tis reap calibrate] model={} | pack={} | tokens={} ({} chunks x <= {} tok)",
        ckpt_dir.display(),
        pack_path.display(),
        total_tokens,
        chunks.len(),
        actual_cap
    );

    let ls = engine.load_summary().clone();
    println!(
        "[m3tis reap calibrate] loaded {} in {:.2}s | VRAM slots={} ({}+{}) | RAM slots={} ({}+{})",
        engine.arch().as_str(),
        ls.load_secs,
        ls.vram_slots,
        ls.vram_hot_slots,
        ls.vram_cold_slots,
        ls.ram_slots,
        ls.ram_hot_slots,
        ls.ram_cold_slots
    );

    engine.set_reap_calibration(true)?;
    if let Some(dir) = &parsed.traces_dir {
        engine.set_reap_trace_dir(Some(dir))?;
    }
    let t_cal = Instant::now();
    let mut done_tokens = 0usize;
    let mut done_episodes = 0;
    let mut batch = 0usize;
    let calibration = engine.calibrate_reap_episodes(
        &chunks,
        parsed.macro_batch_tokens,
        &mut |count, tokens, secs| {
            batch += 1;
            done_episodes += count;
            done_tokens += tokens;
            let elapsed = t_cal.elapsed().as_secs_f64().max(1e-6);
            let kind = if count > 1 { "macro-batch" } else { "batch" };
            let unit = if count == 1 { "episode" } else { "episodes" };
            println!(
                "  {kind} {batch}: {count} {unit}, {tokens} tok ({secs:.2}s, {:.0} tok/s | \
                 cumulative {done_episodes}/{} episodes, {done_tokens}/{total_tokens} tok, {:.0} tok/s)",
                tokens as f64 / secs.max(1e-6),
                chunks.len(),
                done_tokens as f64 / elapsed,
            );
        },
    );
    engine.set_reap_trace_dir(None)?;
    calibration?;

    let profile = engine
        .take_reap_profile()
        .ok_or("engine returned no REAP profile after calibration")?;
    if profile.total_tokens != total_tokens as u64 {
        return Err(format!(
            "REAP calibrated {} of {} tokens, refusing to write calibration output",
            profile.total_tokens, total_tokens
        )
        .into());
    }
    if let Some(dir) = &parsed.traces_dir {
        let layers = neurons::trunk_layers(arch, &ckpt_dir, profile.layers)?;
        episodes::save(dir, &episodes, arch, &ckpt_dir, &pack_path, layers)?;
    }
    let tmp = OwnedTempPath::create_sibling(&parsed.out_path)?;
    profile
        .save(tmp.path())
        .map_err(|e| format!("failed to write {}: {e}", tmp.path().display()))?;
    tmp.persist(&parsed.out_path, parsed.force)?;

    println!(
        "[m3tis reap calibrate] saved {} in {:.2}s:",
        parsed.out_path.display(),
        t_cal.elapsed().as_secs_f64()
    );
    print_profile_summary(&profile, ReapMetric::Reap);
    Ok(())
}

#[derive(Debug)]
struct PlanCliFlags {
    ratio: Option<f64>,
    metric: ReapMetric,
    min_live: Option<usize>,
    preserve_super: bool,
    preserve_outliers: bool,
    protect_address_layers: bool,
    dense_prefix: usize,
    skip_layers_spec: Option<String>,
    global: bool,
    allow_unvisited_layers: bool,
    force: bool,
}

fn validate_calibrate_output_aliases(
    out_path: &Path,
    pack_path: &Path,
    corpus_paths: &[PathBuf],
) -> Result<(), Box<dyn Error>> {
    if paths_refer_to_same_file(out_path, pack_path) {
        return Err(
            "refusing to overwrite input pack with REAP profile; choose a distinct --out path"
                .into(),
        );
    }
    for corpus in corpus_paths {
        if paths_refer_to_same_file(out_path, corpus) {
            return Err(format!(
                "refusing to overwrite input corpus {} with REAP profile; choose a distinct --out path",
                corpus.display()
            )
            .into());
        }
    }
    Ok(())
}

fn parse_plan_flags(
    args: &[String],
    allow_prune_only: bool,
    usage: &str,
) -> Result<(Vec<String>, PlanCliFlags), Box<dyn Error>> {
    let mut pos = Vec::new();
    let mut flags = PlanCliFlags {
        ratio: None,
        metric: ReapMetric::Reap,
        min_live: None,
        preserve_super: true,
        preserve_outliers: false,
        protect_address_layers: false,
        dense_prefix: 0,
        skip_layers_spec: None,
        global: false,
        allow_unvisited_layers: false,
        force: false,
    };

    let mut saw_no_preserve_super = false;
    let mut saw_preserve_outliers = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--ratio" => {
                let v = next_val(args, &mut i, "--ratio", usage)?;
                let r: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid --ratio '{v}'\n{usage}"))?;
                if !r.is_finite() || r <= 0.0 || r >= 1.0 {
                    return Err(
                        format!("invalid --ratio '{v}': must be strictly in (0.0, 1.0)").into(),
                    );
                }
                flags.ratio = Some(r);
            }
            "--metric" => {
                let v = next_val(args, &mut i, "--metric", usage)?;
                flags.metric = ReapMetric::parse(v)?;
            }
            "--min-live" => {
                let v = next_val(args, &mut i, "--min-live", usage)?;
                let m: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --min-live '{v}'\n{usage}"))?;
                if m == 0 {
                    return Err("--min-live must be >= 1".into());
                }
                flags.min_live = Some(m);
            }
            "--no-preserve-super" => {
                saw_no_preserve_super = true;
                flags.preserve_super = false;
                flags.preserve_outliers = false;
            }
            "--preserve-outliers" => {
                saw_preserve_outliers = true;
                flags.preserve_super = false;
                flags.preserve_outliers = true;
            }
            "--protect-address-layers" => flags.protect_address_layers = true,
            "--dense-prefix" => {
                let v = next_val(args, &mut i, "--dense-prefix", usage)?;
                flags.dense_prefix = v
                    .parse()
                    .map_err(|_| format!("invalid --dense-prefix '{v}'\n{usage}"))?;
            }
            "--skip-layers" => {
                let v = next_val(args, &mut i, "--skip-layers", usage)?;
                flags.skip_layers_spec = Some(v.to_string());
            }
            "--global" => flags.global = true,
            "--allow-unvisited-layers" if allow_prune_only => flags.allow_unvisited_layers = true,
            "--force" if allow_prune_only => flags.force = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown flag '{other}'\n{usage}").into());
            }
            p => pos.push(p.to_string()),
        }
        i += 1;
    }
    if saw_no_preserve_super && saw_preserve_outliers {
        return Err("cannot specify both --no-preserve-super and --preserve-outliers".into());
    }
    Ok((pos, flags))
}

fn build_plan_opts(
    flags: &PlanCliFlags,
    profile: &ReapProfile,
) -> Result<ReapPlanOpts, Box<dyn Error>> {
    let skip_layers = match &flags.skip_layers_spec {
        Some(spec) => parse_layer_spec(spec, profile.layers)?,
        None => Vec::new(),
    };
    let top_k_floor = profile.top_k as usize;
    let min_live_per_layer = match flags.min_live {
        Some(m) => {
            if top_k_floor > 0 && m < top_k_floor {
                return Err(format!(
                    "--min-live {m} is below the profile's calibrated routing top_k={top_k_floor}"
                )
                .into());
            }
            m
        }
        None => top_k_floor.max(8),
    };
    Ok(ReapPlanOpts {
        ratio: flags.ratio.unwrap_or(0.25),
        metric: flags.metric,
        min_live_per_layer,
        preserve_super_experts: flags.preserve_super,
        preserve_outliers: flags.preserve_outliers,
        protect_address_layers: flags.protect_address_layers,
        dense_prefix: flags.dense_prefix,
        skip_layers,
        global: flags.global,
    })
}

fn cmd_prune(args: &[String]) -> Result<(), Box<dyn Error>> {
    let (pos, flags) = parse_plan_flags(args, true, PRUNE_USAGE)?;
    if pos.len() != 3 {
        return Err(format!("expected <in.m3tis> <reap.bin> <out.m3tis>\n{PRUNE_USAGE}").into());
    }
    if flags.ratio.is_none() {
        return Err(format!("missing required --ratio <0.0..1.0>\n{PRUNE_USAGE}").into());
    }
    let in_path = PathBuf::from(&pos[0]);
    let reap_path = PathBuf::from(&pos[1]);
    let out_path = PathBuf::from(&pos[2]);

    // Create missing parent directories BEFORE alias / existence checks so `new_dir/../input`
    // resolves cleanly and cannot bypass either guard.
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    if paths_refer_to_same_file(&in_path, &out_path) {
        return Err("refusing to overwrite <in.m3tis> in place; choose a distinct <out.m3tis>".into());
    }
    if paths_refer_to_same_file(&reap_path, &out_path) {
        return Err("refusing to overwrite <reap.bin> with pruned pack; choose a distinct <out.m3tis>".into());
    }
    if out_path.exists() && !flags.force {
        return Err(format!(
            "output {} already exists (pass --force to overwrite)",
            out_path.display()
        )
        .into());
    }

    let src_cat = PackCatalog::open(&in_path)?;
    exl3_blocks::reject_carved_source(&in_path, &src_cat)?;
    if src_cat.has_pruned() {
        return Err(
            "input pack is already pruned; prune from the original unpruned pack so --ratio and --min-live are exact"
                .into(),
        );
    }
    let profile = ReapProfile::load(&reap_path)?;
    if src_cat.layers != profile.layers || src_cat.experts_per_layer != profile.experts_per_layer {
        return Err(format!(
            "pack geometry ({}x{}) does not match REAP profile ({}x{})",
            src_cat.layers, src_cat.experts_per_layer, profile.layers, profile.experts_per_layer
        )
        .into());
    }

    let plan_opts = build_plan_opts(&flags, &profile)?;
    let unvisited: Vec<usize> = unvisited_layers(&profile)
        .into_iter()
        .filter(|l| !plan_opts.skip_layers.contains(l))
        .collect();
    if !unvisited.is_empty() && !flags.allow_unvisited_layers {
        let rng = format_layer_ranges(&unvisited);
        return Err(format!(
            "pack layer(s) [{rng}] have 0 calibration activations (e.g. DSpark draft layers); \
             pass --skip-layers {rng} to keep them intact, or --allow-unvisited-layers to prune them anyway"
        )
        .into());
    }

    let plan = profile.build_plan(&plan_opts)?;
    let zipf_ranks = traffic_ranks(&profile, &plan.live_mask, plan_opts.metric);

    let t0 = Instant::now();
    let tmp = OwnedTempPath::create_sibling(&out_path)?;
    PackCatalog::write_pruned_copy(&in_path, tmp.path(), &plan.live_mask, Some(&zipf_ranks))
        .map_err(|e| format!("failed to write pruned pack {}: {e}", tmp.path().display()))?;
    tmp.persist(&out_path, flags.force)?;

    let out_cat = PackCatalog::open(&out_path)?;
    let gib = (1u64 << 30) as f64;
    let in_gib = src_cat.file_bytes as f64 / gib;
    let out_gib = out_cat.file_bytes as f64 / gib;
    let saved_pct = 100.0 * (1.0 - out_cat.file_bytes as f64 / src_cat.file_bytes.max(1) as f64);

    println!(
        "[m3tis reap prune] wrote {} in {:.2}s",
        out_path.display(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  Metric      : {} ({}, ratio={:.1}%, min_live={})",
        plan_opts.metric.name(),
        if plan_opts.global { "global" } else { "uniform per-layer" },
        plan_opts.ratio * 100.0,
        plan_opts.min_live_per_layer,
    );
    println!(
        "  Experts     : {}/{} live ({} pruned, {:.2}%)",
        plan.live_experts,
        plan.total_experts,
        plan.pruned_experts,
        100.0 * plan.pruned_experts as f64 / plan.total_experts.max(1) as f64,
    );
    println!(
        "  Protected   : {} super-experts (thr={:.4}) | {} address-layer experts | {} skipped layers",
        plan.protected_super_experts,
        plan.super_threshold,
        plan.protected_address_experts,
        plan_opts.skip_layers.len(),
    );
    println!(
        "  Pack size   : {:.2} GiB -> {:.2} GiB ({:.1}% smaller) | mask_hash={:016x}",
        in_gib,
        out_gib,
        saved_pct,
        out_cat.pruned_mask_hash(),
    );
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), Box<dyn Error>> {
    let (pos, flags) = parse_plan_flags(args, false, INFO_USAGE)?;
    if pos.len() != 1 {
        return Err(format!("expected <reap.bin>\n{INFO_USAGE}").into());
    }
    let path = PathBuf::from(&pos[0]);
    let profile = ReapProfile::load(&path)?;
    println!("[m3tis reap info] {}", path.display());
    print_profile_summary(&profile, flags.metric);

    if flags.ratio.is_some() {
        let plan_opts = build_plan_opts(&flags, &profile)?;
        let plan = profile.build_plan(&plan_opts)?;
        let min_l = plan.per_layer_live.iter().copied().min().unwrap_or(0);
        let max_l = plan.per_layer_live.iter().copied().max().unwrap_or(0);
        println!(
            "  Plan preview: {}/{} live ({} pruned, {:.2}%) | per-layer live {}..{} | super_prot={} addr_prot={}",
            plan.live_experts,
            plan.total_experts,
            plan.pruned_experts,
            100.0 * plan.pruned_experts as f64 / plan.total_experts.max(1) as f64,
            min_l,
            max_l,
            plan.protected_super_experts,
            plan.protected_address_experts,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn re_rank_only_changes_indexed_rank_bytes() -> Result<(), Box<dyn Error>> {
        use ring::digest::{SHA256, digest};
        let tmp = tempfile::tempdir()?;
        let src = tmp.path().join("src.m3tis");
        let pack = tmp.path().join("pruned.m3tis");
        let profile = tmp.path().join("profile.reap");
        let data = vec![0xa5; 8192];
        let entries: Vec<_> = (0..8)
            .map(|k| {
                let n = if matches!(k, 2 | 6 | 7) { 8192 } else { 4096 };
                (k, [(&data[..n], 3); 3])
            })
            .collect();
        PackCatalog::write_v2(&src, 2, 4, &entries)?;
        PackCatalog::write_pruned_copy(
            &src,
            &pack,
            &[true, false, true, true, true, true, true, true],
            None,
        )?;
        let mut prof = ReapProfile::new(1, 4);
        for (stat, count) in prof.stats.iter_mut().zip([7, 100, 7, 19]) {
            stat.count = count;
        }
        prof.save(&profile)?;
        let args = [
            "re-rank".into(),
            pack.display().to_string(),
            profile.display().to_string(),
        ];
        let before = fs::read(&pack)?;
        let mut dry = args.to_vec();
        dry.push("--dry-run".into());
        run(&dry)?;
        assert_eq!(fs::read(&pack)?, before);
        run(&args)?;
        let after = fs::read(&pack)?;
        let cat = PackCatalog::open(&pack)?;
        let ranks = [2, u32::MAX, 1, 0, 5, 6, 3, 4];
        assert_eq!(
            cat.entries.iter().map(|e| e.zipf_rank).collect::<Vec<_>>(),
            ranks
        );
        let payload = cat.entries[0].components[0].offset as usize;
        assert_eq!(
            digest(&SHA256, &before[payload..]).as_ref(),
            digest(&SHA256, &after[payload..]).as_ref()
        );
        let toc = u64::from_le_bytes(before[16..24].try_into()?) as usize;
        let mut expected = before;
        for (key, rank) in ranks.into_iter().enumerate() {
            let at = toc + key * 64 + 48;
            expected[at..at + 4].copy_from_slice(&rank.to_le_bytes());
        }
        assert_eq!(after, expected);

        ReapProfile::new(2, 3).save(&profile)?;
        assert!(run(&args).is_err());
        assert_eq!(fs::read(&pack)?, after);
        // Same-size V3 profile, including counts that would tie if converted to f64.
        let mut v3 = after.clone();
        v3[..8].copy_from_slice(m3tis_format::MAGIC_V3);
        fs::write(&pack, &v3)?;
        let mut prof = ReapProfile::new(2, 4);
        prof.stats[0].count = u64::MAX;
        prof.stats[6].count = u64::MAX - 1;
        prof.save(&profile)?;
        run(&args)?;
        let cat = PackCatalog::open(&pack)?;
        assert_eq!(cat.entries[0].zipf_rank, 0);
        assert_eq!(cat.entries[6].zipf_rank, 1);

        // Older indexed parsers can read overlapping spans. Never patch payload.
        v3[toc..toc + 8].copy_from_slice(&(toc as u64).to_le_bytes());
        fs::write(&pack, &v3)?;
        assert!(run(&args).unwrap_err().to_string().contains("overlaps"));
        assert_eq!(fs::read(&pack)?, v3);

        let mut v1 = vec![0; (1 + 8 * 3) * 4096];
        v1[..8].copy_from_slice(m3tis_format::MAGIC_V1);
        v1[8..12].copy_from_slice(&2u32.to_le_bytes());
        v1[12..16].copy_from_slice(&4u32.to_le_bytes());
        for stride in v1[16..64].chunks_exact_mut(8) {
            stride.copy_from_slice(&4096u64.to_le_bytes());
        }
        fs::write(&pack, &v1)?;
        PackCatalog::open(&pack)?;
        assert!(run(&args).unwrap_err().to_string().contains("indexed"));
        assert_eq!(fs::read(&pack)?, v1);
        Ok(())
    }

    #[test]
    fn prune_ranks_follow_traffic_not_saliency() -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let path = |name: &str| tmp.path().join(name).display().to_string();
        let data = vec![0xa5; 4096];
        let entries: Vec<_> = (0..4u32).map(|k| (k, [(&data[..], 3u8); 3])).collect();
        PackCatalog::write_v2(Path::new(&path("in.m3tis")), 1, 4, &entries)?;
        // Saliency order is 1, 2, 3, 0. Traffic order is 0, 3, 2, 1.
        let mut profile = ReapProfile::new(1, 4);
        profile.add_tokens(100);
        for (key, (count, saliency)) in [(40, 0.5), (1, 8.0), (5, 4.0), (20, 2.0)].into_iter().enumerate() {
            for _ in 0..count {
                profile.observe(key, 1.0, saliency, saliency);
            }
        }
        assert_eq!(profile.zipf_ranks(ReapMetric::Reap), [3, 0, 1, 2]);
        profile.save(Path::new(&path("prof.reap")))?;

        // REAP saliency still prunes expert 0, the busiest one. The survivors rank by hits.
        run(&[
            "prune".into(), path("in.m3tis"), path("prof.reap"), path("cut.m3tis"), "--ratio".into(), "0.25".into(),
            "--metric".into(), "reap".into(), "--min-live".into(), "1".into(), "--no-preserve-super".into(),
        ])?;
        let cut: Vec<(bool, u32)> = PackCatalog::open(Path::new(&path("cut.m3tis")))?
            .entries.iter().map(|e| (e.is_pruned(), e.zipf_rank)).collect();
        assert_eq!(cut.iter().map(|e| e.0).collect::<Vec<_>>(), [true, false, false, false]);
        assert!(cut[3].1 < cut[2].1 && cut[2].1 < cut[1].1, "{cut:?}");

        // Hits only on experts the plan drops leave no traffic to rank the live ones by.
        assert_eq!(
            traffic_ranks(&ReapProfile::new(1, 4), &[true; 4], ReapMetric::Reap),
            ReapProfile::new(1, 4).zipf_ranks(ReapMetric::Reap)
        );
        let mut dead = ReapProfile::new(1, 4);
        dead.observe(0, 1.0, 1.0, 1.0);
        dead.stats[3].weighted_ean_sum = 9.0;
        assert_eq!(
            traffic_ranks(&dead, &[false, true, true, true], ReapMetric::WeightedEanSum),
            dead.zipf_ranks(ReapMetric::WeightedEanSum)
        );
        assert_eq!(
            traffic_ranks(&dead, &[true; 4], ReapMetric::WeightedEanSum),
            dead.zipf_ranks(ReapMetric::Frequency)
        );
        Ok(())
    }

    #[test]
    fn parse_layer_spec_handles_indices_ranges_and_rejects_bad_inputs() {
        assert_eq!(parse_layer_spec("42..45,0,1,43", 45).unwrap(), vec![0, 1, 42, 43, 44]);
        assert!(parse_layer_spec("5..5", 10).is_err());
        assert!(parse_layer_spec("6..4", 10).is_err());
        assert!(parse_layer_spec("0..11", 10).is_err());
        assert!(parse_layer_spec("10", 10).is_err());
        assert!(parse_layer_spec("", 10).is_err());
        assert_eq!(format_layer_ranges(&[0, 1, 2, 7, 42, 43, 44]), "0..3,7,42..45");
    }

    #[test]
    fn reap_prune_and_info_cli_end_to_end_with_unvisited_guard() {
        let dir = TempDir(std::env::temp_dir().join(format!(
            "m3tis-cli-reap-test-{}",
            std::process::id()
        )));
        fs::create_dir_all(&dir.0).unwrap();

        let in_pack = dir.0.join("in.m3tis");
        let reap_bin = dir.0.join("prof.reap");
        let out_pack = dir.0.join("out.m3tis");

        let payload = vec![0xA5u8; 4096];
        let entries: Vec<(u32, [(&[u8], u8); 3])> = (0..(3 * 16))
            .map(|k| (k as u32, [(&payload[..], 3), (&payload[..], 3), (&payload[..], 3)]))
            .collect();
        PackCatalog::write_v2(&in_pack, 3, 16, &entries).unwrap();

        // Layers 0 and 1 are calibrated; layer 2 is unvisited (simulates DSpark draft layer).
        let mut prof = ReapProfile::new(3, 16);
        prof.add_tokens(100);
        for l in 0..2 {
            for e in 0..16 {
                prof.observe(l * 16 + e, 0.25, (e + 1) as f32, (e + 1) as f32);
            }
        }
        prof.save(&reap_bin).unwrap();

        // Info with plan preview succeeds.
        run(&[
            "info".into(),
            reap_bin.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--skip-layers".into(),
            "2".into(),
        ])
        .unwrap();

        // Prune without --skip-layers 2 fails closed on unvisited layer 2.
        let err = run(&[
            "prune".into(),
            in_pack.to_string_lossy().into(),
            reap_bin.to_string_lossy().into(),
            out_pack.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--min-live".into(),
            "4".into(),
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains("layer(s) [2]") && err.contains("--skip-layers 2"), "{err}");

        // Prune refusing in-place overwrite.
        let err_same = run(&[
            "prune".into(),
            in_pack.to_string_lossy().into(),
            reap_bin.to_string_lossy().into(),
            in_pack.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--skip-layers".into(),
            "2".into(),
            "--force".into(),
        ])
        .unwrap_err()
        .to_string();
        assert!(err_same.contains("in place"), "{err_same}");

        // Prune with --skip-layers 2 succeeds, keeps layer 2 intact, and shrinks pack.
        run(&[
            "prune".into(),
            in_pack.to_string_lossy().into(),
            reap_bin.to_string_lossy().into(),
            out_pack.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--min-live".into(),
            "4".into(),
            "--no-preserve-super".into(),
            "--skip-layers".into(),
            "2".into(),
        ])
        .unwrap();

        let src_cat = PackCatalog::open(&in_pack).unwrap();
        let out_cat = PackCatalog::open(&out_pack).unwrap();
        assert!(out_cat.has_pruned());
        assert_eq!(out_cat.layer_live_count(0), 12);
        assert_eq!(out_cat.layer_live_count(1), 12);
        assert_eq!(out_cat.layer_live_count(2), 16);
        assert!(out_cat.file_bytes < src_cat.file_bytes);

        // S2: re-pruning an already-pruned pack fails closed.
        let repruned_pack = dir.0.join("repruned.m3tis");
        let err_reprune = run(&[
            "prune".into(),
            out_pack.to_string_lossy().into(),
            reap_bin.to_string_lossy().into(),
            repruned_pack.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--min-live".into(),
            "4".into(),
            "--skip-layers".into(),
            "2".into(),
        ])
        .unwrap_err()
        .to_string();
        assert!(err_reprune.contains("already pruned"), "{err_reprune}");

        // S7: overwriting <reap.bin> with pruned pack fails closed even with --force.
        let err_prof_alias = run(&[
            "prune".into(),
            in_pack.to_string_lossy().into(),
            reap_bin.to_string_lossy().into(),
            reap_bin.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--skip-layers".into(),
            "2".into(),
            "--force".into(),
        ])
        .unwrap_err()
        .to_string();
        assert!(err_prof_alias.contains("<reap.bin>"), "{err_prof_alias}");

        // S7: `new_dir/../in.m3tis` and `new_dir/../prof.reap` with initially absent `new_dir`
        // must BOTH fail closed without touching either input!
        let in_len_before = fs::metadata(&in_pack).unwrap().len();
        let prof_len_before = fs::metadata(&reap_bin).unwrap().len();
        let trav_in = dir.0.join("absent_sub_1").join("..").join("in.m3tis");
        let trav_prof = dir.0.join("absent_sub_2").join("..").join("prof.reap");
        assert!(run(&[
            "prune".into(),
            in_pack.to_string_lossy().into(),
            reap_bin.to_string_lossy().into(),
            trav_in.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--skip-layers".into(),
            "2".into(),
        ])
        .is_err());
        assert!(run(&[
            "prune".into(),
            in_pack.to_string_lossy().into(),
            reap_bin.to_string_lossy().into(),
            trav_prof.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--skip-layers".into(),
            "2".into(),
            "--force".into(),
        ])
        .is_err());
        assert_eq!(fs::metadata(&in_pack).unwrap().len(), in_len_before);
        assert_eq!(fs::metadata(&reap_bin).unwrap().len(), prof_len_before);

        // S7: pre-existing colliding temp file is never deleted by OwnedTempPath.
        let decoys = dir.0.join(format!(".fresh_out.m3tis.{}.0.partial", std::process::id()));
        fs::write(&decoys, b"keep-me").unwrap();
        let fresh_out = dir.0.join("fresh_out.m3tis");
        {
            let tmp = OwnedTempPath::create_sibling(&fresh_out).unwrap();
            assert_ne!(tmp.path(), decoys);
            let replaced = tmp.path().to_owned();
            fs::remove_file(&replaced).unwrap();
            fs::write(&replaced, b"other-run").unwrap();
            assert!(tmp.persist(&fresh_out, true).is_err());
            assert_eq!(fs::read(&replaced).unwrap(), b"other-run");
        }
        assert_eq!(fs::read(&decoys).unwrap(), b"keep-me");

        // S15: persist(force=false) must refuse to overwrite an output that appeared after start.
        let raced_out = dir.0.join("raced_out.m3tis");
        let tmp_race = OwnedTempPath::create_sibling(&raced_out).unwrap();
        fs::write(tmp_race.path(), b"loser-bytes").unwrap();
        fs::write(&raced_out, b"winner-bytes").unwrap();
        let race_err = tmp_race.persist(&raced_out, false).unwrap_err().to_string();
        assert!(race_err.contains("already exists"), "{race_err}");
        assert_eq!(fs::read(&raced_out).unwrap(), b"winner-bytes");
        // With force=true, overwrite is explicitly allowed.
        let tmp_force = OwnedTempPath::create_sibling(&raced_out).unwrap();
        fs::write(tmp_force.path(), b"forced-bytes").unwrap();
        tmp_force.persist(&raced_out, true).unwrap();
        assert_eq!(fs::read(&raced_out).unwrap(), b"forced-bytes");

        // S7: calibrate output aliasing input pack or corpus fails closed.
        let corpus_file = dir.0.join("corpus.txt");
        fs::write(&corpus_file, "hello").unwrap();
        assert!(validate_calibrate_output_aliases(&in_pack, &in_pack, &[corpus_file.clone()]).is_err());
        assert!(validate_calibrate_output_aliases(&corpus_file, &in_pack, &[corpus_file.clone()]).is_err());
        validate_calibrate_output_aliases(&reap_bin, &in_pack, &[corpus_file]).unwrap();

        // S4: profile top_k=10 defaults min_live to 10 and rejects explicit --min-live < 10.
        let ernie_prof_path = dir.0.join("ernie_topk10.reap");
        let mut eprof = ReapProfile::new(3, 16).with_top_k(10);
        for l in 0..2 {
            for e in 0..16 {
                eprof.observe(l * 16 + e, 0.2, (e + 1) as f32, 1.0);
            }
        }
        eprof.save(&ernie_prof_path).unwrap();
        let err_below = run(&[
            "prune".into(),
            in_pack.to_string_lossy().into(),
            ernie_prof_path.to_string_lossy().into(),
            repruned_pack.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--min-live".into(),
            "8".into(),
            "--skip-layers".into(),
            "2".into(),
        ])
        .unwrap_err()
        .to_string();
        assert!(err_below.contains("top_k=10"), "{err_below}");

        // Second prune without --force fails closed.
        assert!(run(&[
            "prune".into(),
            in_pack.to_string_lossy().into(),
            reap_bin.to_string_lossy().into(),
            out_pack.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--skip-layers".into(),
            "2".into(),
        ])
        .is_err());

        // Unknown flags fail closed.
        assert!(run(&[
            "prune".into(),
            in_pack.to_string_lossy().into(),
            reap_bin.to_string_lossy().into(),
            out_pack.to_string_lossy().into(),
            "--ratio".into(),
            "0.25".into(),
            "--bogus-flag".into(),
        ])
        .is_err());
    }
}
